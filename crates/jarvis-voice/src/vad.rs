use crate::audio::rms_level;
use crate::config::VadConfig;
use anyhow::{Context, Result};
use ort::session::Session;
use std::collections::VecDeque;
use std::path::Path;

pub const VAD_CHUNK_SAMPLES: usize = 512; // 32 ms @ 16 kHz
pub const VAD_V5_CONTEXT_SAMPLES: usize = 64; // Required 4 ms context window for Silero VAD v5 (576 samples total)

enum SileroBackend {
    V5 {
        session: Session,
        state: Vec<f32>, // [2, 1, 128]
        context: Box<[f32; VAD_V5_CONTEXT_SAMPLES]>,
    },
    V4 {
        session: Session,
        h: Vec<f32>, // [2, 1, 64]
        c: Vec<f32>, // [2, 1, 64]
    },
    EnergyFallback,
}

pub struct VadDetector {
    backend: SileroBackend,
}

impl VadDetector {
    pub fn load(model_path: &Path) -> Self {
        match Self::try_load_silero(model_path) {
            Ok(det) => det,
            Err(err) => {
                tracing::warn!(error = %err, "failed to load Silero VAD, using energy fallback");
                Self {
                    backend: SileroBackend::EnergyFallback,
                }
            }
        }
    }

    fn try_load_silero(model_path: &Path) -> Result<Self> {
        let session = crate::ort_env::build_tiny_streaming_cpu_session(model_path, Some(1))
            .map_err(|e| anyhow::anyhow!("failed to load Silero VAD {}: {e}", model_path.display()))?;

        let input_names: Vec<String> = session.inputs().iter().map(|i| i.name().to_string()).collect();
        let is_v5 = input_names.iter().any(|n| n == "state");

        tracing::info!(inputs = ?input_names, is_v5, "loaded Silero VAD");

        if is_v5 {
            Ok(Self {
                backend: SileroBackend::V5 {
                    session,
                    state: vec![0.0; 2 * 128],
                    context: Box::new([0.0; VAD_V5_CONTEXT_SAMPLES]),
                },
            })
        } else {
            Ok(Self {
                backend: SileroBackend::V4 {
                    session,
                    h: vec![0.0; 2 * 64],
                    c: vec![0.0; 2 * 64],
                },
            })
        }
    }

    pub fn reset_state(&mut self) {
        match &mut self.backend {
            SileroBackend::V5 { state, context, .. } => {
                state.fill(0.0);
                context.fill(0.0);
            }
            SileroBackend::V4 { h, c, .. } => {
                h.fill(0.0);
                c.fill(0.0);
            }
            SileroBackend::EnergyFallback => {}
        }
    }

    pub fn process_chunk(&mut self, chunk_512: &[f32]) -> Result<f32> {
        match &mut self.backend {
            SileroBackend::V5 {
                session,
                state,
                context,
            } => {
                const TOTAL_LEN: usize = VAD_V5_CONTEXT_SAMPLES + VAD_CHUNK_SAMPLES;
                let mut input_576 = [0.0f32; TOTAL_LEN];
                if let Some(dst) = input_576.get_mut(..VAD_V5_CONTEXT_SAMPLES) {
                    dst.copy_from_slice(&context[..]);
                }
                let copy_len = chunk_512.len().min(VAD_CHUNK_SAMPLES);
                if let (Some(dst), Some(src)) = (
                    input_576.get_mut(VAD_V5_CONTEXT_SAMPLES..VAD_V5_CONTEXT_SAMPLES + copy_len),
                    chunk_512.get(..copy_len),
                ) {
                    dst.copy_from_slice(src);
                }

                let input_t = ort::value::TensorRef::from_array_view((
                    [1usize, TOTAL_LEN],
                    input_576.as_slice(),
                ))?;
                let state_t = ort::value::TensorRef::from_array_view((
                    [2usize, 1usize, 128usize],
                    state.as_slice(),
                ))?;
                let sr_arr = [16_000i64];
                let sr_t = ort::value::TensorRef::from_array_view(([1usize], sr_arr.as_slice()))?;

                let outputs = session.run(ort::inputs![
                    "input" => input_t,
                    "state" => state_t,
                    "sr" => sr_t
                ])?;

                let mut out_iter = outputs.values();
                let out0 = out_iter
                    .next()
                    .context("Silero VAD v5 output[0] missing")?;
                let (_os, prob_data) = out0.try_extract_tensor::<f32>()?;
                let prob = prob_data.first().copied().unwrap_or(0.0);

                let out1 = out_iter
                    .next()
                    .context("Silero VAD v5 output[1] missing")?;
                let (_ss, new_state) = out1.try_extract_tensor::<f32>()?;
                if new_state.len() == state.len() {
                    state.copy_from_slice(new_state);
                }
                if let Some(tail) = input_576.get(VAD_CHUNK_SAMPLES..) {
                    context.copy_from_slice(tail);
                }

                Ok(prob.clamp(0.0, 1.0))
            }
            SileroBackend::V4 { session, h, c } => {
                let mut padded = [0.0f32; VAD_CHUNK_SAMPLES];
                let copy_len = chunk_512.len().min(VAD_CHUNK_SAMPLES);
                if let (Some(dst), Some(src)) = (padded.get_mut(..copy_len), chunk_512.get(..copy_len))
                {
                    dst.copy_from_slice(src);
                }

                let input_t = ort::value::TensorRef::from_array_view((
                    [1usize, VAD_CHUNK_SAMPLES],
                    padded.as_slice(),
                ))?;
                let sr_arr = [16_000i64];
                let sr_t = ort::value::TensorRef::from_array_view(([1usize], sr_arr.as_slice()))?;
                let h_t = ort::value::TensorRef::from_array_view((
                    [2usize, 1usize, 64usize],
                    h.as_slice(),
                ))?;
                let c_t = ort::value::TensorRef::from_array_view((
                    [2usize, 1usize, 64usize],
                    c.as_slice(),
                ))?;

                let outputs = session.run(ort::inputs![
                    "input" => input_t,
                    "sr" => sr_t,
                    "h" => h_t,
                    "c" => c_t
                ])?;

                let mut out_iter = outputs.values();
                let out0 = out_iter
                    .next()
                    .context("Silero VAD v4 output[0] missing")?;
                let (_os, prob_data) = out0.try_extract_tensor::<f32>()?;
                let prob = prob_data.first().copied().unwrap_or(0.0);

                let out1 = out_iter
                    .next()
                    .context("Silero VAD v4 output[1] missing")?;
                let (_hs, new_h) = out1.try_extract_tensor::<f32>()?;
                let out2 = out_iter
                    .next()
                    .context("Silero VAD v4 output[2] missing")?;
                let (_cs, new_c) = out2.try_extract_tensor::<f32>()?;
                if new_h.len() == h.len() {
                    h.copy_from_slice(new_h);
                }
                if new_c.len() == c.len() {
                    c.copy_from_slice(new_c);
                }

                Ok(prob.clamp(0.0, 1.0))
            }
            SileroBackend::EnergyFallback => {
                let rms = rms_level(chunk_512);
                Ok((rms * 18.0).clamp(0.0, 1.0))
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum UtteranceEvent {
    Completed(Vec<f32>),
    TimedOutNoSpeech,
}

pub struct UtteranceRecorder {
    start_threshold: f32,
    continue_threshold: f32,
    silence_chunks_limit: usize,
    max_chunks: usize,
    min_speech_chunks: usize,
    initial_wait_chunks: usize,
    pre_roll_chunks: usize,

    pre_roll: VecDeque<[f32; VAD_CHUNK_SAMPLES]>,
    recorded: Vec<f32>,
    in_speech: bool,
    speech_chunks: usize,
    silence_chunks: usize,
    total_wait_chunks: usize,
    /// True when openWakeWord produced a soft wake candidate during this utterance.
    candidate_seen: bool,
}

impl UtteranceRecorder {
    pub fn new(cfg: &VadConfig) -> Self {
        let ms_per_chunk = 32.0f64;
        let start_threshold = cfg.speech_threshold.clamp(0.10, 0.95);
        // Hysteresis keeps soft trailing syllables alive while preventing low background hum
        // from resetting the end-of-speech silence countdown once the user stops talking.
        let continue_threshold = (start_threshold - 0.15).max(0.10);
        Self {
            start_threshold,
            continue_threshold,
            silence_chunks_limit: ((cfg.silence_ms as f64) / ms_per_chunk).ceil().max(1.0) as usize,
            max_chunks: ((cfg.max_utterance_secs as f64 * 1000.0) / ms_per_chunk).ceil().max(1.0) as usize,
            min_speech_chunks: ((cfg.min_speech_ms as f64) / ms_per_chunk).ceil().max(1.0) as usize,
            initial_wait_chunks: ((cfg.initial_wait_ms as f64) / ms_per_chunk).ceil().max(1.0) as usize,
            pre_roll_chunks: ((cfg.pre_roll_ms as f64) / ms_per_chunk).ceil().max(1.0) as usize,
            pre_roll: VecDeque::new(),
            recorded: Vec::new(),
            in_speech: false,
            speech_chunks: 0,
            silence_chunks: 0,
            total_wait_chunks: 0,
            candidate_seen: false,
        }
    }

    pub fn reset(&mut self) {
        self.pre_roll.clear();
        self.recorded.clear();
        self.in_speech = false;
        self.speech_chunks = 0;
        self.silence_chunks = 0;
        self.total_wait_chunks = 0;
        self.candidate_seen = false;
    }

    /// Records that openWakeWord saw a soft wake-word candidate during this utterance
    /// so the standby Whisper fallback only transcribes candidate utterances, not all noise.
    pub fn mark_candidate(&mut self) {
        self.candidate_seen = true;
    }

    /// True when a soft wake-word candidate occurred during the current utterance.
    pub fn candidate_seen(&self) -> bool {
        self.candidate_seen
    }

    /// Overrides how long the recorder waits for speech to start after a reset.
    /// Used to keep conversational follow-up listening armed longer after a reply.
    pub fn set_initial_wait_ms(&mut self, ms: u64) {
        let ms_per_chunk = 32.0f64;
        self.initial_wait_chunks = ((ms as f64) / ms_per_chunk).ceil().max(1.0) as usize;
    }

    /// True while speech has started and the utterance has not yet completed or timed out.
    pub fn is_recording(&self) -> bool {
        self.in_speech
    }

    /// Number of samples counted as active speech (excludes pre-roll audio).
    pub fn speech_samples(&self) -> usize {
        self.speech_chunks.saturating_mul(VAD_CHUNK_SAMPLES)
    }

    /// Audio captured for the in-progress utterance (used for streaming partial hypotheses).
    pub fn current_audio(&self) -> &[f32] {
        &self.recorded
    }

    /// Resets only the no-speech timeout counter while keeping buffered pre-roll intact.
    pub fn reset_wait_timer(&mut self) {
        self.total_wait_chunks = 0;
    }

    /// Populates the pre-roll ring buffer from trailing audio so speech onset right after
    /// wake/follow-up never clips opening consonants.
    pub fn seed_pre_roll(&mut self, recent: &[f32]) {
        self.pre_roll.clear();
        let max_samples = self.pre_roll_chunks.saturating_mul(VAD_CHUNK_SAMPLES);
        let avail = recent.len().min(max_samples);
        let aligned = avail - (avail % VAD_CHUNK_SAMPLES);
        let start = recent.len().saturating_sub(aligned);
        if let Some(slice) = recent.get(start..) {
            for chunk in slice.as_chunks::<VAD_CHUNK_SAMPLES>().0 {
                self.pre_roll.push_back(*chunk);
            }
        }
    }

    /// Seeds the recorder with already-captured speech audio so transitioning from
    /// standby to active listening mid-sentence never drops what the user said.
    pub fn seed_from_ongoing(&mut self, prior_audio: &[f32]) {
        if prior_audio.is_empty() {
            return;
        }
        self.pre_roll.clear();
        self.recorded.clear();
        self.recorded.extend_from_slice(prior_audio);
        self.in_speech = true;
        self.speech_chunks = (prior_audio.len() / VAD_CHUNK_SAMPLES).max(1);
        self.silence_chunks = 0;
        self.total_wait_chunks = 0;
    }

    pub fn feed(&mut self, chunk: &[f32], speech_prob: f32) -> Option<UtteranceEvent> {
        if !self.in_speech {
            if speech_prob >= self.start_threshold {
                self.in_speech = true;
                self.candidate_seen = false;
                self.speech_chunks = 1;
                self.silence_chunks = 0;
                for prev in self.pre_roll.drain(..) {
                    self.recorded.extend_from_slice(&prev);
                }
                self.recorded.extend_from_slice(chunk);
            } else {
                if self.pre_roll.len() >= self.pre_roll_chunks {
                    self.pre_roll.pop_front();
                }
                let mut arr = [0.0f32; VAD_CHUNK_SAMPLES];
                let copy_len = chunk.len().min(VAD_CHUNK_SAMPLES);
                if let (Some(dst), Some(src)) = (arr.get_mut(..copy_len), chunk.get(..copy_len)) {
                    dst.copy_from_slice(src);
                }
                self.pre_roll.push_back(arr);
                self.total_wait_chunks += 1;
                if self.total_wait_chunks >= self.initial_wait_chunks {
                    self.reset();
                    return Some(UtteranceEvent::TimedOutNoSpeech);
                }
            }
            return None;
        }

        self.recorded.extend_from_slice(chunk);
        // Keep continuation hysteresis active through short intra-word stop-consonant closures
        // (< 128 ms) so words with p/t/k/b/d/g stops are not prematurely cut off.
        let is_active_speech = if self.silence_chunks < 4 {
            speech_prob >= self.continue_threshold
        } else {
            speech_prob >= self.start_threshold
        };
        if is_active_speech {
            self.speech_chunks += 1;
            self.silence_chunks = 0;
        } else {
            self.silence_chunks += 1;
        }

        let current_chunks = self.recorded.len() / VAD_CHUNK_SAMPLES;
        if current_chunks >= self.max_chunks {
            let pcm = std::mem::take(&mut self.recorded);
            self.reset();
            return Some(UtteranceEvent::Completed(pcm));
        }

        if self.silence_chunks >= self.silence_chunks_limit {
            if self.speech_chunks >= self.min_speech_chunks {
                let pcm = std::mem::take(&mut self.recorded);
                self.reset();
                return Some(UtteranceEvent::Completed(pcm));
            }
            // Brief noise burst: charge elapsed chunks to wait timer so repeated clicks
            // cannot keep the recorder alive indefinitely.
            let burst_chunks = self.speech_chunks.saturating_add(self.silence_chunks);
            self.total_wait_chunks = self.total_wait_chunks.saturating_add(burst_chunks);
            self.recorded.clear();
            self.in_speech = false;
            self.candidate_seen = false;
            self.speech_chunks = 0;
            self.silence_chunks = 0;
            if self.total_wait_chunks >= self.initial_wait_chunks {
                self.reset();
                return Some(UtteranceEvent::TimedOutNoSpeech);
            }
        }

        None
    }
}
