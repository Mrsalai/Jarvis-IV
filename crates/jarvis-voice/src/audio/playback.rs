use crate::audio::store_f32_atomic;
use cpal::traits::{DeviceTrait, HostTrait};
use rodio::buffer::SamplesBuffer;
use rodio::source::Source;
use rodio::{DeviceSinkBuilder, MixerDeviceSink, Player};
use std::num::NonZeroU16;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::Mutex;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Fixed stack-allocated 16 kHz echo-reference block (zero heap allocations on the
/// real-time audio output thread).
pub struct EchoChunk {
    pub samples: [f32; 128],
    pub len: usize,
}

impl EchoChunk {
    pub fn as_slice(&self) -> &[f32] {
        self.samples.get(..self.len).unwrap_or(&[])
    }
}

/// Interval used by the playback thread to poll for control commands while audio is active.
/// Keeping this small makes barge-in `Stop` commands take effect promptly.
pub const STOP_POLL_INTERVAL_MS: u64 = 5;

/// Duration of each RMS envelope bucket used to drive the output level visualizer.
pub const ENVELOPE_FRAME_MS: u32 = 25;

#[derive(Debug)]
pub enum PlaybackCommand {
    PlaySamples {
        samples: Vec<f32>,
        sample_rate: u32,
        envelope: Vec<f32>,
        generation: u64,
    },
    PlayImmediate {
        samples: Vec<f32>,
        sample_rate: u32,
        envelope: Vec<f32>,
        generation: u64,
    },
    PlayChime {
        samples: Vec<f32>,
        sample_rate: u32,
    },
    Stop,
    SetVolume(f32),
    /// Reopens the output sink, optionally selecting a named device (None = system default).
    ReopenDevice {
        preferred: Option<String>,
    },
    Shutdown,
}

#[derive(Clone)]
pub struct AudioPlayer {
    tx: mpsc::Sender<PlaybackCommand>,
    pending_plays: Arc<AtomicUsize>,
    play_generation: Arc<AtomicU64>,
    state_lock: Arc<Mutex<()>>,
    pub is_speaking: Arc<AtomicBool>,
    device_sample_rate: Arc<AtomicU32>,
    join: Arc<Mutex<Option<JoinHandle<()>>>>,
}

pub fn list_output_devices() -> Vec<String> {
    let host = cpal::default_host();
    let mut names = Vec::new();
    if let Ok(devices) = host.output_devices() {
        for dev in devices {
            if let Ok(desc) = dev.description() {
                let name = desc.name().trim().to_string();
                if !name.is_empty() && !names.contains(&name) {
                    names.push(name);
                }
            }
        }
    }
    names.sort();
    names
}

/// Trims excess near-silence from both ends of a synthesized sentence while preserving
/// configurable lead-in and tail decay windows. Does not apply fades; callers run this
/// before their single DSP edge-fade stage so sentence onsets are not faded twice.
pub fn trim_edge_silence(
    samples: &[f32],
    sample_rate: u32,
    keep_lead_ms: f32,
    keep_tail_ms: f32,
) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    const THRESHOLD: f32 = 0.006;
    let Some(first) = samples.iter().position(|s| s.abs() >= THRESHOLD) else {
        return samples.to_vec();
    };
    let last = samples
        .iter()
        .rposition(|s| s.abs() >= THRESHOLD)
        .unwrap_or(first);
    let sr = sample_rate.max(1) as f32;
    let lead = ((keep_lead_ms.max(0.0) / 1000.0) * sr).round() as usize;
    let tail = ((keep_tail_ms.max(0.0) / 1000.0) * sr).round() as usize;
    let start = first.saturating_sub(lead);
    let end = (last.saturating_add(1).saturating_add(tail)).min(samples.len());
    samples.get(start..end).map(<[f32]>::to_vec).unwrap_or_default()
}

/// Computes a normalized RMS amplitude envelope in `[0.0, 1.0]` in buckets of `chunk_len`
/// samples so visualizers can expand and contract in sync with real speech.
pub fn rms_envelope(samples: &[f32], chunk_len: usize) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let chunk_len = chunk_len.max(1);
    samples
        .chunks(chunk_len)
        .map(|chunk| {
            let rms = crate::audio::rms_level(chunk);
            ((rms * 5.5).powf(0.75)).clamp(0.0, 1.0)
        })
        .collect()
}

/// Computes a normalized RMS amplitude envelope in `[0.0, 1.0]` sampled every `frame_ms`
/// milliseconds so visualizers can expand and contract in sync with real speech.
pub fn compute_rms_envelope(samples: &[f32], sample_rate: u32, frame_ms: u32) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let frame_len = ((sample_rate.max(1) as u64 * frame_ms.max(1) as u64) / 1000).max(1) as usize;
    rms_envelope(samples, frame_len)
}

/// Resamples synthesized PCM to the output device's sample rate in one call.
/// Returns the input unchanged when rates already match (or are invalid).
pub fn resample_for_device(pcm: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if pcm.is_empty() || from_rate == to_rate || from_rate == 0 || to_rate == 0 {
        return pcm.to_vec();
    }
    resample_audio_sinc(pcm, from_rate, to_rate)
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

/// One tap of the Blackman-windowed sinc interpolation kernel.
#[inline]
fn sinc_blackman_tap(x: f64, fc: f64) -> f64 {
    const HALF_WIDTH: f64 = 12.0;
    if x.abs() >= HALF_WIDTH {
        return 0.0;
    }
    let sinc = if x.abs() < 1e-8 {
        fc
    } else {
        let px = std::f64::consts::PI * x;
        (fc * px).sin() / px
    };
    // Symmetric Blackman window centered at x = 0 over [-HALF_WIDTH, +HALF_WIDTH].
    let t = (x + HALF_WIDTH) / (2.0 * HALF_WIDTH);
    let window = 0.42
        - 0.5 * (std::f64::consts::TAU * t).cos()
        + 0.08 * (2.0 * std::f64::consts::TAU * t).cos();
    sinc * window
}

/// Resamples mono PCM audio from `src_rate` to `dst_rate` using a Blackman-windowed sinc
/// filter (`HALF_WIDTH = 12`, 24 taps per output sample) so non-integer rate ratios like
/// Piper's `22,050 Hz -> 48,000 Hz` avoid `rodio`'s unfiltered linear-interpolation imaging.
///
/// The filter is polyphase: windowed-sinc weights are computed once per distinct fractional
/// phase and then reused across every output sample, avoiding millions of trig calls on
/// synthesized speech.
pub fn resample_audio_sinc(samples: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if samples.is_empty() || src_rate == 0 || dst_rate == 0 || src_rate == dst_rate {
        return samples.to_vec();
    }

    const HALF_WIDTH: usize = 12;
    const TAPS: usize = HALF_WIDTH * 2; // offsets -11..=12
    const FIRST_OFFSET: isize = -(HALF_WIDTH as isize - 1);
    const MAX_TABLE_PHASES: u64 = 4096;

    let ratio = dst_rate as f64 / src_rate as f64;
    let out_len = ((samples.len() as f64 * ratio).round() as usize).max(1);
    let fc = ratio.min(1.0) * 0.96;

    // src_pos = i * src_rate / dst_rate = i * step_num / step_den (reduced exact fraction).
    let g = gcd_u64(src_rate as u64, dst_rate as u64);
    let step_num = src_rate as u64 / g;
    let step_den = (dst_rate as u64 / g).max(1);

    // Precompute and cache one pre-normalized f32 24-tap kernel per fractional phase
    // per (src_rate, dst_rate).
    static SINC_TABLE_CACHE: std::sync::OnceLock<
        Mutex<std::collections::HashMap<(u32, u32), Arc<Vec<f32>>>>,
    > = std::sync::OnceLock::new();
    let cached_table: Option<Arc<Vec<f32>>> = if step_den <= MAX_TABLE_PHASES {
        let cache = SINC_TABLE_CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()));
        if let Ok(guard) = cache.lock()
            && let Some(existing) = guard.get(&(src_rate, dst_rate))
        {
            Some(Arc::clone(existing))
        } else {
            let mut table = Vec::with_capacity((step_den as usize) * TAPS);
            let mut row = [0.0f64; TAPS];
            for phase in 0..step_den {
                let frac = phase as f64 / step_den as f64;
                let mut sum = 0.0f64;
                for (tap, slot) in row.iter_mut().enumerate() {
                    let offset = FIRST_OFFSET + tap as isize;
                    let w = sinc_blackman_tap(frac - offset as f64, fc);
                    *slot = w;
                    sum += w;
                }
                let inv = if sum.abs() > 1e-12 { 1.0 / sum } else { 0.0 };
                for &w in &row {
                    table.push((w * inv) as f32);
                }
            }
            let arc = Arc::new(table);
            if let Ok(mut guard) = cache.lock() {
                guard.insert((src_rate, dst_rate), Arc::clone(&arc));
            }
            Some(arc)
        }
    } else {
        None
    };
    let phase_table: &[f32] = cached_table.as_deref().map_or(&[], Vec::as_slice);

    let src_len = samples.len() as isize;
    let mut out = Vec::with_capacity(out_len);
    let mut pos_num: u64 = 0;
    for _ in 0..out_len {
        let center = (pos_num / step_den) as isize;
        let rem = (pos_num % step_den) as usize;
        let first_idx = center + FIRST_OFFSET;

        let y = if !phase_table.is_empty() && first_idx >= 0 && first_idx + (TAPS as isize) <= src_len
        {
            if let (Some(table_row), Some(src)) = (
                phase_table.get(rem * TAPS..(rem + 1) * TAPS),
                samples.get(first_idx as usize..first_idx as usize + TAPS),
            ) {
                let mut acc = 0.0f32;
                for (&s, &tw) in src.iter().zip(table_row.iter()) {
                    if s.is_finite() {
                        acc += s * tw;
                    }
                }
                acc
            } else {
                0.0
            }
        } else {
            let fallback_frac = (rem as f64) / (step_den as f64);
            let mut acc = 0.0f64;
            let mut weight_sum = 0.0f64;
            for tap in 0..TAPS {
                let offset = FIRST_OFFSET + tap as isize;
                let w = if phase_table.is_empty() {
                    sinc_blackman_tap(fallback_frac - offset as f64, fc)
                } else {
                    phase_table
                        .get(rem * TAPS + tap)
                        .copied()
                        .unwrap_or(0.0) as f64
                };
                if w == 0.0 {
                    continue;
                }
                let k = center + offset;
                let sample = if k >= 0
                    && let Some(&s) = samples.get(k as usize)
                {
                    if s.is_finite() { s as f64 } else { 0.0 }
                } else {
                    0.0
                };
                acc += sample * w;
                weight_sum += w;
            }
            if weight_sum.abs() > 1e-12 {
                (acc / weight_sum) as f32
            } else {
                0.0
            }
        };

        out.push(if y.is_finite() {
            y.clamp(-1.0, 1.0)
        } else {
            0.0
        });
        pos_num += step_num;
    }

    out
}

/// Wraps a playback source and forwards its consumed samples, downsampled to 16 kHz, as the
/// acoustic echo-cancellation reference. Because `next()` is driven by rodio's output stream,
/// the reference is timed to actual playback rather than to command enqueueing.
struct EchoTapSource<S: Source<Item = f32>> {
    inner: S,
    tx: mpsc::SyncSender<EchoChunk>,
    volume_bits: Arc<AtomicU32>,
    suppress_when: Option<Arc<AtomicBool>>,
    step: f64,
    phase: f64,
    acc: f32,
    count: u32,
    out: [f32; 128],
    out_len: usize,
}

impl<S: Source<Item = f32>> EchoTapSource<S> {
    fn new(
        inner: S,
        tx: mpsc::SyncSender<EchoChunk>,
        volume_bits: Arc<AtomicU32>,
        sink_rate: u32,
        suppress_when: Option<Arc<AtomicBool>>,
    ) -> Self {
        let rate = sink_rate.max(1);
        Self {
            inner,
            tx,
            volume_bits,
            suppress_when,
            step: rate as f64 / crate::audio::aec::AEC_SAMPLE_RATE as f64,
            phase: 0.0,
            acc: 0.0,
            count: 0,
            out: [0.0f32; 128],
            out_len: 0,
        }
    }

    fn is_suppressed(&self) -> bool {
        self.suppress_when
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Acquire))
    }

    fn flush(&mut self) {
        if self.out_len == 0 {
            return;
        }
        if self.is_suppressed() {
            self.out_len = 0;
            return;
        }
        let block = EchoChunk {
            samples: self.out,
            len: self.out_len,
        };
        self.out_len = 0;
        // Never block the real-time audio thread: if the consumer lags, drop this block.
        let _ = self.tx.try_send(block);
    }

    fn finish_tail(&mut self) {
        if self.count > 0 {
            let vol = crate::audio::load_f32_atomic(&self.volume_bits);
            if let Some(slot) = self.out.get_mut(self.out_len) {
                *slot = (self.acc / self.count as f32) * vol;
                self.out_len += 1;
            }
            self.acc = 0.0;
            self.count = 0;
        }
        self.flush();
    }
}

impl<S: Source<Item = f32>> Drop for EchoTapSource<S> {
    fn drop(&mut self) {
        // If playback is cleared/stopped mid-block, forward samples already consumed by the
        // sink so the reference does not lose the final partial block.
        self.finish_tail();
    }
}

impl<S: Source<Item = f32>> Iterator for EchoTapSource<S> {
    type Item = f32;

    fn next(&mut self) -> Option<f32> {
        let sample = match self.inner.next() {
            Some(sample) => sample,
            None => {
                self.finish_tail();
                return None;
            }
        };
        if self.is_suppressed() {
            self.out_len = 0;
            self.acc = 0.0;
            self.count = 0;
            self.phase = 0.0;
            return Some(sample);
        }
        self.acc += sample;
        self.count += 1;
        self.phase += 1.0;
        let avg = if self.phase >= self.step {
            self.acc / self.count.max(1) as f32
        } else {
            0.0
        };
        let mut vol_cached: Option<f32> = None;
        while self.phase >= self.step {
            let vol = *vol_cached
                .get_or_insert_with(|| crate::audio::load_f32_atomic(&self.volume_bits));
            let out_sample = if self.count > 0 {
                let s = self.acc / self.count as f32;
                self.acc = 0.0;
                self.count = 0;
                s
            } else {
                // Upsampling (< 16 kHz sinks such as 8 kHz Bluetooth HFP).
                avg
            };
            if let Some(slot) = self.out.get_mut(self.out_len) {
                *slot = out_sample * vol;
                self.out_len += 1;
            }
            self.phase -= self.step;
            if self.out_len >= self.out.len() {
                self.flush();
            }
        }
        Some(sample)
    }
}

impl<S: Source<Item = f32>> Source for EchoTapSource<S> {
    fn current_span_len(&self) -> Option<usize> {
        self.inner.current_span_len()
    }
    fn channels(&self) -> rodio::ChannelCount {
        self.inner.channels()
    }
    fn sample_rate(&self) -> rodio::SampleRate {
        self.inner.sample_rate()
    }
    fn total_duration(&self) -> Option<Duration> {
        self.inner.total_duration()
    }
}


/// Opens a mixer sink for the named output device when present, otherwise the system default.
fn open_output_sink(
    preferred: Option<&str>,
    device_lost: Arc<AtomicBool>,
) -> Result<(MixerDeviceSink, String), String> {
    let host = cpal::default_host();
    let wanted = preferred.map(str::trim).filter(|s| !s.is_empty());
    let mut candidates: Vec<cpal::Device> = Vec::new();
    if let Some(name) = wanted
        && let Ok(devices) = host.output_devices()
    {
        let needle = name.to_ascii_lowercase();
        let all: Vec<_> = devices.collect();
        let matched = all
            .iter()
            .find(|d| {
                d.description()
                    .ok()
                    .is_some_and(|desc| desc.name().eq_ignore_ascii_case(name))
            })
            .or_else(|| {
                all.iter().find(|d| {
                    d.description()
                        .ok()
                        .is_some_and(|desc| desc.name().to_ascii_lowercase().contains(&needle))
                })
            });
        if let Some(device) = matched {
            candidates.push(device.clone());
        }
    }
    if let Some(default) = host.default_output_device() {
        candidates.push(default);
    }
    if candidates.is_empty() {
        return match DeviceSinkBuilder::open_default_sink() {
            Ok(sink) => Ok((sink, "Default Output".to_string())),
            Err(err) => Err(format!("open_default_sink failed: {err:?}")),
        };
    }
    let mut last_err = String::from("no audio output device available");
    for device in candidates {
        let name = device
            .description()
            .map(|d| d.name().to_string())
            .unwrap_or_else(|_| "Default Output".to_string());
        let builder = match DeviceSinkBuilder::from_device(device) {
            Ok(builder) => builder,
            Err(err) => {
                last_err = format!("{err:?}");
                continue;
            }
        };
        let lost = Arc::clone(&device_lost);
        let builder = builder.with_error_callback(move |err| {
            tracing::warn!(error = %err, "audio output stream error; reopening output device");
            lost.store(true, Ordering::Release);
        });
        match builder.open_stream() {
            Ok(sink) => return Ok((sink, name)),
            Err(err) => {
                last_err = format!("{err:?}");
            }
        }
    }
    Err(last_err)
}

impl AudioPlayer {
    pub fn spawn(
        initial_volume: f32,
        preferred_device: Option<String>,
        output_level: Arc<AtomicU32>,
    ) -> Result<(Self, mpsc::Receiver<EchoChunk>), String> {
        let (tx, rx) = mpsc::channel::<PlaybackCommand>();
        let (echo_tx, echo_rx) = mpsc::sync_channel::<EchoChunk>(128);
        let pending_plays = Arc::new(AtomicUsize::new(0));
        let play_generation = Arc::new(AtomicU64::new(0));
        let state_lock = Arc::new(Mutex::new(()));
        let is_speaking = Arc::new(AtomicBool::new(false));
        let device_sample_rate = Arc::new(AtomicU32::new(0));
        let initial_volume = if initial_volume.is_finite() {
            initial_volume.clamp(0.0, 1.5)
        } else {
            0.9
        };
        let volume_bits = Arc::new(AtomicU32::new(initial_volume.to_bits()));

        let pending_plays_t = Arc::clone(&pending_plays);
        let play_generation_t = Arc::clone(&play_generation);
        let state_lock_t = Arc::clone(&state_lock);
        let is_speaking_t = Arc::clone(&is_speaking);
        let output_level_t = Arc::clone(&output_level);
        let device_sample_rate_t = Arc::clone(&device_sample_rate);
        let volume_bits_t = Arc::clone(&volume_bits);

        let handle = thread::Builder::new()
            .name("jarvis-audio-playback".to_string())
            .spawn(move || {
                let mut volume = initial_volume;
                let mut preferred: Option<String> = preferred_device;
                let device_lost = Arc::new(AtomicBool::new(false));
                let mut sink: Option<MixerDeviceSink> = None;
                let mut player: Option<Player> = None;
                let mut sink_sample_rate: u32 = 0;
                let mut next_open_attempt = Instant::now();
                let mut active_until: Option<Instant> = None;
                let mut envelope: Vec<f32> = Vec::new();
                let mut envelope_origin: Option<Instant> = None;

                loop {
                    if sink.is_none() && Instant::now() >= next_open_attempt {
                        match open_output_sink(preferred.as_deref(), Arc::clone(&device_lost)) {
                            Ok((new_sink, name)) => {
                                let new_player = Player::connect_new(new_sink.mixer());
                                new_player.set_volume(volume);
                                let sr = new_sink.config().sample_rate().get().max(8_000);
                                sink_sample_rate = sr;
                                device_sample_rate_t.store(sr, Ordering::Release);
                                device_lost.store(false, Ordering::Release);
                                tracing::info!(
                                    sink_sample_rate = sr,
                                    output_device = %name,
                                    "opened audio output device"
                                );
                                player = Some(new_player);
                                sink = Some(new_sink);
                            }
                            Err(err) => {
                                device_sample_rate_t.store(0, Ordering::Release);
                                tracing::warn!(
                                    error = %err,
                                    "audio output device unavailable; retrying shortly"
                                );
                                next_open_attempt = Instant::now() + Duration::from_millis(750);
                            }
                        }
                    }

                    if sink.is_some() && device_lost.swap(false, Ordering::AcqRel) {
                        tracing::warn!("audio output stream was lost; reopening output device");
                        player = None;
                        sink = None;
                        sink_sample_rate = 0;
                        device_sample_rate_t.store(0, Ordering::Release);
                        active_until = None;
                        envelope.clear();
                        envelope_origin = None;
                        store_f32_atomic(&output_level_t, 0.0);
                        if let Ok(_g) = state_lock_t.lock()
                            && pending_plays_t.load(Ordering::Acquire) == 0
                        {
                            is_speaking_t.store(false, Ordering::Release);
                        }
                        next_open_attempt = Instant::now();
                        continue;
                    }

                    let is_idle = match player.as_ref() {
                        Some(p) => {
                            p.empty()
                                && pending_plays_t.load(Ordering::Acquire) == 0
                                && crate::audio::load_f32_atomic(&output_level_t) <= 0.001
                        }
                        None => pending_plays_t.load(Ordering::Acquire) == 0,
                    };
                    let recv_res = if is_idle {
                        store_f32_atomic(&output_level_t, 0.0);
                        rx.recv_timeout(Duration::from_millis(150))
                    } else {
                        rx.recv_timeout(Duration::from_millis(STOP_POLL_INTERVAL_MS))
                    };

                    let mut reopen_pref: Option<Option<String>> = None;

                    match recv_res {
                        Ok(PlaybackCommand::PlaySamples {
                            samples,
                            sample_rate,
                            envelope: prepared_envelope,
                            generation,
                        }) => {
                            let should_play = if let Ok(_g) = state_lock_t.lock() {
                                if generation == play_generation_t.load(Ordering::Acquire)
                                    && player.is_some()
                                    && !samples.is_empty()
                                {
                                    is_speaking_t.store(true, Ordering::Release);
                                    true
                                } else {
                                    false
                                }
                            } else {
                                false
                            };
                            if should_play
                                && let Some(player) = player.as_mut()
                            {
                                let dur_secs = samples.len() as f32 / sample_rate.max(1) as f32;
                                let rms = crate::audio::rms_level(&samples);
                                store_f32_atomic(&output_level_t, (rms * 4.5).clamp(0.0, 1.0));

                                let now = Instant::now();
                                let frames = prepared_envelope;
                                if envelope_origin.is_none()
                                    || active_until.is_none_or(|t| t <= now)
                                {
                                    envelope = frames;
                                    envelope_origin = Some(now);
                                } else {
                                    envelope.extend(frames);
                                }
                                let start = active_until.filter(|t| *t > now).unwrap_or(now);
                                active_until = Some(start + Duration::from_secs_f32(dur_secs));

                                let channels = NonZeroU16::MIN;
                                let (out_samples, out_sr) = if sample_rate != sink_sample_rate {
                                    (
                                        resample_audio_sinc(&samples, sample_rate, sink_sample_rate),
                                        sink_sample_rate,
                                    )
                                } else {
                                    (samples, sample_rate.max(1))
                                };
                                let sr = std::num::NonZeroU32::new(out_sr)
                                    .unwrap_or(std::num::NonZeroU32::MIN);
                                let src = EchoTapSource::new(
                                    SamplesBuffer::new(channels, sr, out_samples),
                                    echo_tx.clone(),
                                    Arc::clone(&volume_bits_t),
                                    sink_sample_rate,
                                    None,
                                );
                                player.append(src);
                                player.set_volume(volume);
                            }
                            pending_plays_t.fetch_sub(1, Ordering::AcqRel);
                        }
                        Ok(PlaybackCommand::PlayImmediate {
                            samples,
                            sample_rate,
                            envelope: prepared_envelope,
                            generation,
                        }) => {
                            let should_play = if let Ok(_g) = state_lock_t.lock() {
                                if generation == play_generation_t.load(Ordering::Acquire)
                                    && player.is_some()
                                    && !samples.is_empty()
                                {
                                    is_speaking_t.store(true, Ordering::Release);
                                    true
                                } else {
                                    false
                                }
                            } else {
                                false
                            };
                            if should_play
                                && let Some(player) = player.as_mut()
                            {
                                if !player.empty() {
                                    player.clear();
                                }
                                player.play();
                                let dur_secs = samples.len() as f32 / sample_rate.max(1) as f32;
                                let rms = crate::audio::rms_level(&samples);
                                store_f32_atomic(&output_level_t, (rms * 4.5).clamp(0.0, 1.0));

                                let now = Instant::now();
                                envelope = prepared_envelope;
                                envelope_origin = Some(now);
                                active_until = Some(now + Duration::from_secs_f32(dur_secs));

                                let channels = NonZeroU16::MIN;
                                let (out_samples, out_sr) = if sample_rate != sink_sample_rate {
                                    (
                                        resample_audio_sinc(&samples, sample_rate, sink_sample_rate),
                                        sink_sample_rate,
                                    )
                                } else {
                                    (samples, sample_rate.max(1))
                                };
                                let sr = std::num::NonZeroU32::new(out_sr)
                                    .unwrap_or(std::num::NonZeroU32::MIN);
                                let src = EchoTapSource::new(
                                    SamplesBuffer::new(channels, sr, out_samples),
                                    echo_tx.clone(),
                                    Arc::clone(&volume_bits_t),
                                    sink_sample_rate,
                                    None,
                                );
                                player.append(src);
                                player.set_volume(volume);
                            }
                            pending_plays_t.fetch_sub(1, Ordering::AcqRel);
                        }
                        Ok(PlaybackCommand::PlayChime {
                            samples,
                            sample_rate,
                        }) => {
                            // Dedicated chime path: pre-scale by TTS volume so it respects
                            // volume/mute. Only tap into AEC when TTS is idle (otherwise two
                            // EchoTapSources interleave sequentially in `echo_tx`).
                            if let Some(sink_ref) = sink.as_ref()
                                && !samples.is_empty()
                                && volume > 0.001
                            {
                                let (out_samples, out_sr) = if sample_rate != sink_sample_rate {
                                    (
                                        resample_audio_sinc(&samples, sample_rate, sink_sample_rate),
                                        sink_sample_rate,
                                    )
                                } else {
                                    (samples, sample_rate.max(1))
                                };
                                let scaled: Vec<f32> = if (volume - 1.0).abs() > 0.01 {
                                    out_samples.into_iter().map(|s| s * volume).collect()
                                } else {
                                    out_samples
                                };
                                let sr = std::num::NonZeroU32::new(out_sr)
                                    .unwrap_or(std::num::NonZeroU32::MIN);
                                let buf = SamplesBuffer::new(NonZeroU16::MIN, sr, scaled);
                                if !is_speaking_t.load(Ordering::Acquire) {
                                    let unity_vol = Arc::new(AtomicU32::new(1.0_f32.to_bits()));
                                    sink_ref.mixer().add(EchoTapSource::new(
                                        buf,
                                        echo_tx.clone(),
                                        unity_vol,
                                        sink_sample_rate,
                                        Some(Arc::clone(&is_speaking_t)),
                                    ));
                                } else {
                                    sink_ref.mixer().add(buf);
                                }
                            }
                        }
                        Ok(PlaybackCommand::Stop) => {
                            if let Some(player) = player.as_mut() {
                                if !player.empty() {
                                    player.clear();
                                }
                                player.play();
                                player.set_volume(volume);
                            }
                            active_until = None;
                            envelope.clear();
                            envelope_origin = None;
                            if let Ok(_g) = state_lock_t.lock()
                                && pending_plays_t.load(Ordering::Acquire) == 0
                            {
                                is_speaking_t.store(false, Ordering::Release);
                            }
                            store_f32_atomic(&output_level_t, 0.0);
                        }
                        Ok(PlaybackCommand::SetVolume(v)) => {
                            if v.is_finite() {
                                volume = v.clamp(0.0, 1.5);
                                store_f32_atomic(&volume_bits_t, volume);
                                if let Some(player) = player.as_ref() {
                                    player.set_volume(volume);
                                }
                            }
                        }
                        Ok(PlaybackCommand::ReopenDevice { preferred: new_pref }) => {
                            reopen_pref = Some(new_pref);
                        }
                        Ok(PlaybackCommand::Shutdown) => break,
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }

                    if let Some(new_pref) = reopen_pref {
                        preferred = new_pref;
                        player = None;
                        sink = None;
                        sink_sample_rate = 0;
                        device_sample_rate_t.store(0, Ordering::Release);
                        device_lost.store(false, Ordering::Release);
                        next_open_attempt = Instant::now();
                        active_until = None;
                        envelope.clear();
                        envelope_origin = None;
                        store_f32_atomic(&output_level_t, 0.0);
                        if let Ok(_g) = state_lock_t.lock()
                            && pending_plays_t.load(Ordering::Acquire) == 0
                        {
                            is_speaking_t.store(false, Ordering::Release);
                        }
                        continue;
                    }

                    if let Some(player_ref) = player.as_ref() {
                        let stalled_past_deadline = active_until.is_some_and(|deadline| {
                            Instant::now() > deadline + Duration::from_secs(2)
                        });
                        if player_ref.empty() || stalled_past_deadline {
                            if stalled_past_deadline && !player_ref.empty() {
                                tracing::warn!(
                                    "audio playback exceeded expected duration; resetting stalled sink"
                                );
                                player_ref.clear();
                                player_ref.play();
                            }
                            if let Ok(_g) = state_lock_t.lock()
                                && pending_plays_t.load(Ordering::Acquire) == 0
                            {
                                is_speaking_t.store(false, Ordering::Release);
                                active_until = None;
                                envelope.clear();
                                envelope_origin = None;
                            }
                            let prev = crate::audio::load_f32_atomic(&output_level_t);
                            store_f32_atomic(&output_level_t, prev * 0.6);
                        } else if is_speaking_t.load(Ordering::Relaxed) {
                            let idx = envelope_origin
                                .map(|o| {
                                    (o.elapsed().as_millis() as usize)
                                        / ENVELOPE_FRAME_MS as usize
                                })
                                .unwrap_or(0);
                            let target = envelope.get(idx).copied().unwrap_or(0.0);
                            let prev = crate::audio::load_f32_atomic(&output_level_t);
                            store_f32_atomic(&output_level_t, prev * 0.35 + target * 0.65);
                        }
                    } else if let Ok(_g) = state_lock_t.lock()
                        && pending_plays_t.load(Ordering::Acquire) == 0
                    {
                        is_speaking_t.store(false, Ordering::Release);
                        active_until = None;
                        envelope.clear();
                        envelope_origin = None;
                        store_f32_atomic(&output_level_t, 0.0);
                    }
                }
            })
            .map_err(|err| format!("failed to spawn audio playback thread: {err}"))?;

        Ok((
            Self {
                tx,
                pending_plays,
                play_generation,
                state_lock,
                is_speaking,
                device_sample_rate,
                join: Arc::new(Mutex::new(Some(handle))),
            },
            echo_rx,
        ))
    }

    /// Returns the sample rate reported by the opened default output sink, or `None` until the
    /// playback thread has opened it (or when no output device is available).
    pub fn device_sample_rate(&self) -> Option<u32> {
        let rate = self.device_sample_rate.load(Ordering::Acquire);
        (rate != 0).then_some(rate)
    }

    /// Requests the playback thread to reopen its sink (named device or system default).
    pub fn reload_device(&self, preferred: Option<String>) {
        let _ = self.tx.send(PlaybackCommand::ReopenDevice { preferred });
    }

    /// Stops the playback thread and joins it cleanly.
    pub fn shutdown(&self) {
        self.stop();
        let _ = self.tx.send(PlaybackCommand::Shutdown);
        if let Ok(mut guard) = self.join.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }

    fn send_with_pending(&self, command: PlaybackCommand, generation: u64) {
        let Ok(_guard) = self.state_lock.lock() else {
            return;
        };
        if generation != self.play_generation.load(Ordering::Acquire) {
            return;
        }
        self.pending_plays.fetch_add(1, Ordering::AcqRel);
        self.is_speaking.store(true, Ordering::Release);
        if self.tx.send(command).is_err()
            && self.pending_plays.fetch_sub(1, Ordering::AcqRel) == 1
        {
            self.is_speaking.store(false, Ordering::Release);
        }
    }

    /// Returns the current playback generation (bumped synchronously on every `stop()`).
    pub fn current_generation(&self) -> u64 {
        self.play_generation.load(Ordering::Acquire)
    }

    /// Generation-stamped variant that discards audio automatically if `stop()` ran
    /// while the caller was trimming/resampling/computing the envelope.
    pub fn play_samples_with_envelope_gen(
        &self,
        samples: Vec<f32>,
        sample_rate: u32,
        envelope: Vec<f32>,
        generation: u64,
    ) {
        if samples.is_empty() || generation != self.play_generation.load(Ordering::Acquire) {
            return;
        }
        self.send_with_pending(
            PlaybackCommand::PlaySamples {
                samples,
                sample_rate,
                envelope,
                generation,
            },
            generation,
        );
    }

    /// Plays a short UI chime directly on the output mixer without interrupting active TTS
    /// or flipping `is_speaking`.
    pub fn play_chime(&self, samples: Vec<f32>, sample_rate: u32) {
        if samples.is_empty() {
            return;
        }
        let _ = self.tx.send(PlaybackCommand::PlayChime {
            samples,
            sample_rate,
        });
    }

    /// Clears any stale queued audio and immediately starts playing `samples` at sample 0,
    /// synchronously marking `is_speaking` before returning so VAD never captures speaker echo.
    pub fn play_samples_immediate(&self, samples: Vec<f32>, sample_rate: u32) {
        if samples.is_empty() {
            return;
        }
        let envelope = compute_rms_envelope(&samples, sample_rate, ENVELOPE_FRAME_MS);
        self.play_samples_immediate_with_envelope(samples, sample_rate, envelope);
    }

    /// Immediate-playback variant for pre-resampled audio with a precomputed RMS envelope.
    pub fn play_samples_immediate_with_envelope(
        &self,
        samples: Vec<f32>,
        sample_rate: u32,
        envelope: Vec<f32>,
    ) {
        if samples.is_empty() {
            return;
        }
        let generation = self.play_generation.load(Ordering::Acquire);
        self.send_with_pending(
            PlaybackCommand::PlayImmediate {
                samples,
                sample_rate,
                envelope,
                generation,
            },
            generation,
        );
    }

    pub fn stop(&self) {
        let _guard = self.state_lock.lock();
        self.play_generation.fetch_add(1, Ordering::AcqRel);
        self.is_speaking.store(false, Ordering::Release);
        let _ = self.tx.send(PlaybackCommand::Stop);
    }

    pub fn set_volume(&self, volume: f32) {
        if volume.is_finite() {
            let _ = self.tx.send(PlaybackCommand::SetVolume(volume.clamp(0.0, 1.5)));
        }
    }
}
