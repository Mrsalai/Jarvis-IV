//! Lightweight adaptive acoustic echo canceller (NLMS) operating on 16 kHz mono PCM.
//!
//! The playback thread taps exactly the TTS samples consumed by the audio output device and
//! streams a downsampled 16 kHz reference. EchoCanceller removes the speaker-to-microphone
//! echo from microphone frames before wake-word / VAD / barge-in detection, so Jarvis does
//! not interrupt itself or falsely trigger on its own voice.

use crate::audio::playback::EchoChunk;
use std::collections::VecDeque;

pub const AEC_SAMPLE_RATE: u32 = 16_000;
/// 4096 taps at 16 kHz = 256 ms of echo-path coverage (device buffers, speaker latency,
/// and room reflections).
const FILTER_LEN: usize = 4096;
/// Normalized LMS step size. With double-talk throttling protecting the weights, a larger
/// step is safe and converges the long (256 ms) echo tail much faster.
const MU: f32 = 0.80;
const REGULARIZATION: f32 = 1e-2;
/// Keep adapting/subtracting for 500 ms after the reference stops, covering speaker and
/// room decay tails.
const TAIL_SAMPLES: usize = AEC_SAMPLE_RATE as usize / 2;
const REFERENCE_ENERGY_FLOOR: f32 = 1e-7;
/// Double-talk protection: after a short warm-up, a residual-power jump far above the smoothed
/// single-talk residual indicates near-end speech over playback. Adaptation is then throttled
/// briefly so the user's voice cannot corrupt the learned echo path, while subtraction stays on
/// so the echo and the near-end speech both pass through cleanly.
const DTD_WARMUP_SAMPLES: usize = AEC_SAMPLE_RATE as usize / 4;
const DTD_HOLD_SAMPLES: usize = AEC_SAMPLE_RATE as usize / 20;
/// Residual-to-mic energy ratio should not jump to 3x its recent converged baseline during
/// single-talk speech (both scale together with the reference envelope).
const DTD_RATIO: f32 = 3.0;
/// Ignore small ratios caused by quiet microphone noise floor.
const DTD_ABS_RATIO: f32 = 0.12;
const DTD_FLOOR: f32 = 1e-5;
const DTD_STEP_SCALE: f32 = 0.02;
/// Fast energy envelopes (~12 ms) used for the double-talk ratio.
const ENERGY_EMA_RATE: f32 = 0.004;
/// Slow baseline of the converged residual/mic ratio (~0.5 s).
const RATIO_BASELINE_RATE: f32 = 0.001;

pub struct EchoCanceller {
    weights: Vec<f32>,
    /// Mirrored delay line of length `2 * FILTER_LEN`; newest sample is at `pos`.
    history: Vec<f32>,
    pos: usize,
    tail_remaining: usize,
    processing_frames: u64,
    residual_ema: f32,
    mic_ema: f32,
    ratio_baseline: f32,
    double_talk_hold: usize,
    reference_run: usize,
    norm: f32,
    norm_recalc_counter: u32,
}

impl Default for EchoCanceller {
    fn default() -> Self {
        Self::new()
    }
}

impl EchoCanceller {
    pub fn new() -> Self {
        Self {
            weights: vec![0.0; FILTER_LEN],
            history: vec![0.0; FILTER_LEN * 2],
            pos: 0,
            tail_remaining: 0,
            processing_frames: 0,
            residual_ema: 0.0,
            mic_ema: 0.0,
            ratio_baseline: 0.0,
            double_talk_hold: 0,
            reference_run: 0,
            norm: 0.0,
            norm_recalc_counter: 0,
        }
    }

    pub fn reset(&mut self) {
        self.weights.fill(0.0);
        self.history.fill(0.0);
        self.pos = 0;
        self.tail_remaining = 0;
        self.processing_frames = 0;
        self.residual_ema = 0.0;
        self.mic_ema = 0.0;
        self.ratio_baseline = 0.0;
        self.double_talk_hold = 0;
        self.reference_run = 0;
        self.norm = 0.0;
        self.norm_recalc_counter = 0;
    }

    /// Clears adaptation state but keeps learned filter weights. Called when the user
    /// explicitly interrupts playback so stale echo-tail history is not subtracted from
    /// the next spoken command.
    pub fn reset_history(&mut self) {
        self.history.fill(0.0);
        self.pos = 0;
        self.tail_remaining = 0;
        self.residual_ema = 0.0;
        self.mic_ema = 0.0;
        self.ratio_baseline = 0.0;
        self.double_talk_hold = 0;
        self.reference_run = 0;
        self.norm = 0.0;
        self.norm_recalc_counter = 0;
    }

    /// Returns true once the canceller has accumulated enough reference audio to have
    /// learned a useful echo path (for diagnostics/tests).
    #[cfg(test)]
    pub fn is_converged(&self) -> bool {
        self.processing_frames > FILTER_LEN as u64 && self.weights.iter().any(|w| w.abs() > 1e-3)
    }

    /// Removes predicted echo from `mic` in place using `reference` (same length, 16 kHz).
    /// Returns `true` when filtering was active. When no reference is active and the tail
    /// window has expired, returns `false` without modifying `mic`.
    pub fn process_in_place(&mut self, mic: &mut [f32], reference: &[f32]) -> bool {
        if mic.is_empty() {
            return false;
        }
        let energy: f32 = reference
            .iter()
            .take(mic.len())
            .map(|x| x * x)
            .sum::<f32>();
        let reference_active = energy > REFERENCE_ENERGY_FLOOR * mic.len() as f32;
        if reference_active {
            self.tail_remaining = TAIL_SAMPLES;
        } else if self.tail_remaining == 0 {
            return false;
        } else {
            self.tail_remaining = self.tail_remaining.saturating_sub(mic.len());
        }

        let Self {
            weights,
            history,
            pos,
            processing_frames,
            residual_ema,
            mic_ema,
            ratio_baseline,
            double_talk_hold,
            reference_run,
            norm,
            norm_recalc_counter,
            ..
        } = self;
        for (idx, sample) in mic.iter_mut().enumerate() {
            let mic_sample = *sample;
            let raw_x = reference.get(idx).copied().unwrap_or(0.0);
            let x = if raw_x.is_finite() { raw_x } else { 0.0 };
            // Move backwards through the mirrored ring so history[*pos..*pos + LEN] is
            // [x[n], x[n-1], x[n-2], ...].
            let next_pos = (*pos + FILTER_LEN - 1) & (FILTER_LEN - 1);
            *pos = next_pos;
            let old_x = history.get(next_pos).copied().unwrap_or(0.0);
            if let Some(slot) = history.get_mut(next_pos) {
                *slot = x;
            }
            if let Some(slot) = history.get_mut(next_pos + FILTER_LEN) {
                *slot = x;
            }

            let Some(window) = history.get(next_pos..next_pos + FILTER_LEN) else {
                continue;
            };
            *norm_recalc_counter = norm_recalc_counter.wrapping_add(1);
            let predicted;
            if *norm_recalc_counter >= FILTER_LEN as u32 {
                *norm_recalc_counter = 0;
                let (mut p0, mut p1, mut p2, mut p3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let (mut n0, mut n1, mut n2, mut n3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for (wc, tc) in weights
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(window.as_chunks::<4>().0.iter())
                {
                    let [w0, w1, w2, w3] = *wc;
                    let [t0, t1, t2, t3] = *tc;
                    p0 += w0 * t0;
                    p1 += w1 * t1;
                    p2 += w2 * t2;
                    p3 += w3 * t3;
                    n0 += t0 * t0;
                    n1 += t1 * t1;
                    n2 += t2 * t2;
                    n3 += t3 * t3;
                }
                predicted = (p0 + p1) + (p2 + p3);
                *norm = (n0 + n1) + (n2 + n3);
            } else {
                let (mut p0, mut p1, mut p2, mut p3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for (wc, tc) in weights
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(window.as_chunks::<4>().0.iter())
                {
                    let [w0, w1, w2, w3] = *wc;
                    let [t0, t1, t2, t3] = *tc;
                    p0 += w0 * t0;
                    p1 += w1 * t1;
                    p2 += w2 * t2;
                    p3 += w3 * t3;
                }
                predicted = (p0 + p1) + (p2 + p3);
                *norm = (*norm + x * x - old_x * old_x).max(0.0);
            }
            let norm_val = *norm;
            let residual = *sample - predicted;
            if residual.is_finite() {
                *sample = residual.clamp(-2.0, 2.0);
            } else {
                *sample = 0.0;
            }
            // Freeze adaptation while only subtracting the post-playback tail so a user
            // speaking over silence cannot corrupt the learned echo path.
            if reference_active {
                *reference_run = reference_run.saturating_add(1);
                let residual_power = if residual.is_finite() {
                    (residual * residual).min(1.0)
                } else {
                    0.0
                };
                let mic_power = if mic_sample.is_finite() {
                    (mic_sample * mic_sample).min(1.0)
                } else {
                    0.0
                };
                if mic_power > 0.0 {
                    *mic_ema += (mic_power - *mic_ema) * ENERGY_EMA_RATE;
                }
                if residual.is_finite() {
                    *residual_ema += (residual_power - *residual_ema) * ENERGY_EMA_RATE;
                }
                let ratio_now = *residual_ema / (*mic_ema).max(DTD_FLOOR);
                if *reference_run > DTD_WARMUP_SAMPLES && *mic_ema > DTD_FLOOR {
                    if *ratio_baseline <= 0.0 {
                        *ratio_baseline = ratio_now;
                    } else if ratio_now > *ratio_baseline * DTD_RATIO
                        && ratio_now > DTD_ABS_RATIO
                    {
                        // A sudden rise in residual/mic power ratio means uncorrelated near-end
                        // speech joined the predictable far-end echo.
                        *double_talk_hold = DTD_HOLD_SAMPLES;
                    }
                }
                let double_talk = *double_talk_hold > 0;
                if double_talk {
                    *double_talk_hold -= 1;
                }
                let step = MU * if double_talk { DTD_STEP_SCALE } else { 1.0 }
                    / (norm_val + REGULARIZATION);
                let gain = step * *sample;
                if gain.is_finite() {
                    for (wc, tc) in weights
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(window.as_chunks::<4>().0.iter())
                    {
                        let [w0, w1, w2, w3] = wc;
                        let [t0, t1, t2, t3] = *tc;
                        *w0 += gain * t0;
                        *w1 += gain * t1;
                        *w2 += gain * t2;
                        *w3 += gain * t3;
                    }
                }
                if *reference_run > DTD_WARMUP_SAMPLES && *mic_ema > DTD_FLOOR {
                    if double_talk {
                        // Never let sustained near-end speech raise the single-talk baseline.
                        if ratio_now < *ratio_baseline {
                            *ratio_baseline += (ratio_now - *ratio_baseline) * 0.05;
                        }
                    } else {
                        *ratio_baseline += (ratio_now - *ratio_baseline) * RATIO_BASELINE_RATE;
                    }
                }
            }
        }
        if !reference_active && self.tail_remaining == 0 {
            *reference_run = 0;
            *double_talk_hold = 0;
            *residual_ema = 0.0;
            *mic_ema = 0.0;
            *ratio_baseline = 0.0;
        }
        *processing_frames += mic.len() as u64;
        true
    }
}

/// Non-blocking collector that assembles exactly `len` reference samples per microphone
/// chunk from the playback tap channel, padding with silence when no TTS is playing.
#[derive(Default)]
pub struct EchoReferenceReader {
    pending: VecDeque<f32>,
    block_rx: Option<std::sync::mpsc::Receiver<EchoChunk>>,
}

impl EchoReferenceReader {
    pub fn new(block_rx: std::sync::mpsc::Receiver<EchoChunk>) -> Self {
        Self {
            pending: VecDeque::new(),
            block_rx: Some(block_rx),
        }
    }

    pub fn clear(&mut self) {
        self.pending.clear();
        if let Some(rx) = self.block_rx.as_ref() {
            while rx.try_recv().is_ok() {}
        }
    }

    pub fn fill(&mut self, out: &mut Vec<f32>, len: usize, wait_for_more: bool) {
        out.clear();
        out.reserve(len);
        if let Some(rx) = self.block_rx.as_ref() {
            while let Ok(block) = rx.try_recv() {
                self.pending.extend(block.as_slice().iter().copied());
            }
            let max_pending = FILTER_LEN.max(len * 2);
            if self.pending.len() > max_pending {
                let excess = self.pending.len() - max_pending;
                self.pending.drain(..excess);
            }
            // If playback is active and the reference tap is briefly behind, block via
            // recv_timeout instead of sleeping 200 us (which rounds to 15.6 ms on Windows).
            if wait_for_more && !self.pending.is_empty() && self.pending.len() < len {
                let deadline = std::time::Instant::now() + std::time::Duration::from_millis(3);
                while self.pending.len() < len {
                    let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now())
                    else {
                        break;
                    };
                    if remaining.is_zero() {
                        break;
                    }
                    match rx.recv_timeout(remaining) {
                        Ok(block) => {
                            self.pending.extend(block.as_slice().iter().copied());
                        }
                        Err(_) => break,
                    }
                }
            }
            let take = len.min(self.pending.len());
            out.extend(self.pending.drain(..take));
        }
        if out.len() < len {
            out.resize(len, 0.0);
        }
    }
}
