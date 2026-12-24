#![allow(
    dead_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unreachable
)]

use crate::config::SttComputeDevice;
use crate::ort_env::{
    ExecutionDevice, build_cpu_session, build_gpu_session, build_openvino_npu_session,
};
use anyhow::{Context, Result};
#[cfg(feature = "candle")]
use candle_core::{Device, IndexOp, Tensor};
#[cfg(feature = "candle")]
use candle_nn::VarBuilder;
#[cfg(feature = "candle")]
use candle_transformers::models::whisper::{self as m, Config, audio};

#[cfg(not(feature = "candle"))]
#[derive(Debug, Clone, serde::Deserialize)]
struct Config {
    num_mel_bins: usize,
    vocab_size: usize,
    #[serde(default)]
    suppress_tokens: Vec<u32>,
}

#[cfg(feature = "candle")]
const SOT_TOKEN: &str = m::SOT_TOKEN;
#[cfg(not(feature = "candle"))]
const SOT_TOKEN: &str = "<|startoftranscript|>";

#[cfg(feature = "candle")]
const EOT_TOKEN: &str = m::EOT_TOKEN;
#[cfg(not(feature = "candle"))]
const EOT_TOKEN: &str = "<|endoftext|>";

#[cfg(feature = "candle")]
const TRANSCRIBE_TOKEN: &str = m::TRANSCRIBE_TOKEN;
#[cfg(not(feature = "candle"))]
const TRANSCRIBE_TOKEN: &str = "<|transcribe|>";

#[cfg(feature = "candle")]
const NO_TIMESTAMPS_TOKEN: &str = m::NO_TIMESTAMPS_TOKEN;
#[cfg(not(feature = "candle"))]
const NO_TIMESTAMPS_TOKEN: &str = "<|notimestamps|>";
use ort::session::{Session, SessionInputValue};
use ort::value::DynValue;
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use tokenizers::Tokenizer;

const SAMPLE_RATE: f64 = 16_000.0;
const N_FFT: usize = 400;
const N_FREQS: usize = N_FFT / 2 + 1;
const HOP_LENGTH: usize = 160;
const MAX_AUDIO_SAMPLES: usize = 16_000 * 30;
const ENCODER_FRAMES: usize = 3000;
const MAX_DECODE_TOKENS: usize = 224;
const ONNX_DECODER_FIXED_LEN: usize = 64;
const MAX_PROMPT_TOKENS: usize = 64;
const MAX_CONSECUTIVE_REPEAT: usize = 6;
const BEGIN_SUPPRESS_SPACE_TOKEN: u32 = 220;

/// Compact context prompt biased toward vocabulary Jarvis expects. Kept short so the
/// fixed-shape ONNX decoder stays in a fast cached shape; custom vocabulary terms are appended.
const ENGLISH_DECODER_PROMPT: &str =
    "Jarvis, Hey Jarvis, sir. Thank you, goodbye. Spotify, Notepad, screenshot.";

fn build_decoder_prompt_tokens(tokenizer: &Tokenizer, prompt: &str) -> Vec<u32> {
    let Some(prev_token) = tokenizer.token_to_id("<|startofprev|>") else {
        return Vec::new();
    };
    let Ok(encoding) = tokenizer.encode(prompt, false) else {
        return Vec::new();
    };
    let ids = encoding.get_ids();
    if ids.is_empty() {
        return Vec::new();
    }
    let mut tokens = Vec::with_capacity(ids.len() + 1);
    tokens.push(prev_token);
    tokens.extend_from_slice(ids);
    tokens
}

fn build_prompt_text(custom_vocabulary: &[String]) -> String {
    let mut prompt = ENGLISH_DECODER_PROMPT.to_string();
    for term in custom_vocabulary {
        let trimmed = term.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Keep the prompt compact: dedupe terms already present in the base prompt.
        if prompt.to_ascii_lowercase().contains(&trimmed.to_ascii_lowercase()) {
            continue;
        }
        prompt.push(' ');
        prompt.push_str(trimmed);
        if !prompt.ends_with('.') && !prompt.ends_with(',') {
            prompt.push(',');
        }
    }
    prompt
}

/// Computes the Slaney-scaled Mel filterbank matrix of shape `[n_mels, n_fft/2 + 1]`
/// flattened row-major, matching OpenAI Whisper's mel filterbank definition.
pub fn build_mel_filters(n_mels: usize, n_fft: usize, sample_rate: f64) -> Vec<f32> {
    let n_freqs = n_fft / 2 + 1;
    let fft_freqs: Vec<f64> = (0..n_freqs)
        .map(|k| k as f64 * (sample_rate / 2.0) / (n_freqs - 1) as f64)
        .collect();

    let min_mel = hz_to_mel_slaney(0.0);
    let max_mel = hz_to_mel_slaney(sample_rate / 2.0);
    let n_pts = n_mels + 2;
    let mel_pts: Vec<f64> = (0..n_pts)
        .map(|i| min_mel + (max_mel - min_mel) * i as f64 / (n_pts - 1) as f64)
        .collect();
    let hz_pts: Vec<f64> = mel_pts.into_iter().map(mel_to_hz_slaney).collect();

    let mut filters = vec![0.0f32; n_mels * n_freqs];
    for i in 0..n_mels {
        let f_left = hz_pts[i];
        let f_center = hz_pts[i + 1];
        let f_right = hz_pts[i + 2];
        let norm = 2.0 / (f_right - f_left).max(1e-12);

        for (k, &f) in fft_freqs.iter().enumerate() {
            let lower = (f - f_left) / (f_center - f_left).max(1e-12);
            let upper = (f_right - f) / (f_right - f_center).max(1e-12);
            let weight = lower.min(upper).max(0.0) * norm;
            filters[i * n_freqs + k] = weight as f32;
        }
    }
    filters
}

fn hz_to_mel_slaney(freq: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if freq >= min_log_hz {
        min_log_mel + (freq / min_log_hz).ln() / logstep
    } else {
        freq / f_sp
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        f_sp * mel
    }
}

/// Common Whisper mishearings of "Jarvis" that should be normalized back to the name.
const JARVIS_NAME_VARIANTS: &[&str] = &[
    "travis", "traves", "trevis", "travys", "travas", "jervis", "jervas", "jervys",
    "jarvas", "jarves", "jarvis", "jarvus", "jarvys", "jarvix", "jarbis", "jarbys",
    "harvis", "garvis", "charvis", "chavis", "javis",
];
const GREETING_WORDS: &[&str] = &[
    "hey", "ok", "okay", "hi", "hello", "yo", "thanks", "thank", "please", "morning",
    "evening", "good", "goodbye", "bye", "goodnight", "night", "later",
];

/// Corrects well-known Whisper misrecognitions of the assistant's name ("Travis", "Jervis",
/// "Channels", ...) while preserving surrounding punctuation and other words. "Channels"/
/// "Channel" is only corrected when used as a vocative (leading or after a greeting) so
/// requests like "open channels" remain untouched.
pub fn normalize_jarvis_transcript(text: &str) -> String {
    if text.trim().is_empty() {
        return text.to_string();
    }
    let mut words: Vec<(usize, usize, String)> = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        if ch.is_alphanumeric() {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            words.push((s, idx, text[s..idx].to_ascii_lowercase()));
        }
    }
    if let Some(s) = start {
        words.push((s, text.len(), text[s..].to_ascii_lowercase()));
    }
    if words.is_empty() {
        return text.to_string();
    }
    let mut replacements: Vec<(usize, usize)> = Vec::new();
    for (index, (start, end, lower)) in words.iter().enumerate() {
        let mut replace = JARVIS_NAME_VARIANTS.contains(&lower.as_str());
        if matches!(lower.as_str(), "channels" | "channel") {
            let leading = index == 0;
            let after_greeting = index > 0
                && GREETING_WORDS.contains(&words[index - 1].2.as_str());
            replace = leading || after_greeting;
        }
        if replace {
            replacements.push((*start, *end));
        }
    }
    if replacements.is_empty() {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    for (start, end) in replacements {
        out.push_str(&text[cursor..start]);
        out.push_str("Jarvis");
        cursor = end;
    }
    out.push_str(&text[cursor..]);
    out
}

pub fn clean_transcript(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    for marker in [
        "[BLANK_AUDIO]",
        "(silence)",
        "[silence]",
        "[Music]",
        "(music)",
        "[music]",
        "[Laughter]",
        "(laughter)",
        "[laughter]",
        "[Applause]",
        "(applause)",
        "[applause]",
        "[inaudible]",
        "\u{266a}",
    ] {
        s = s.replace(marker, " ");
    }
    let collapsed = s.split_whitespace().collect::<Vec<_>>().join(" ");
    normalize_jarvis_transcript(&collapsed)
}

/// Removes DC offset and sub-bass rumble, gates pure silence (returning `None` so Whisper
/// never hallucinates `"you"` on dead air), and gently normalizes quiet laptop microphones.
fn condition_audio_for_whisper(pcm_16k: &[f32]) -> Option<Vec<f32>> {
    if pcm_16k.len() < 1600 {
        return None;
    }
    const ALPHA: f32 = 0.97;
    // Initialize prev_x with the first sample so a mic DC offset never creates a turn-on spike.
    let mut prev_x = if pcm_16k[0].is_finite() {
        pcm_16k[0]
    } else {
        0.0
    };
    let mut prev_y = 0.0f32;
    let mut out = Vec::with_capacity(pcm_16k.len());
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;
    for &x in pcm_16k {
        let xf = if x.is_finite() { x } else { 0.0 };
        let y = ALPHA * (prev_y + xf - prev_x);
        prev_x = xf;
        prev_y = y;
        out.push(y);
        sum_sq += (y as f64) * (y as f64);
        let a = y.abs();
        if a > peak {
            peak = a;
        }
    }
    let rms = (sum_sq / out.len() as f64).sqrt() as f32;
    if rms < 0.0015 && peak < 0.008 {
        return None;
    }
    if peak > 0.0 && peak < 0.65 {
        let gain = (0.85 / peak).min(18.0);
        for s in &mut out {
            *s = (*s * gain).clamp(-1.0, 1.0);
        }
    }
    Some(out)
}

struct WhisperDftTable {
    cos: Vec<f32>, // [N_FREQS * N_FFT]
    sin: Vec<f32>, // [N_FREQS * N_FFT]
}

fn dft_table() -> &'static WhisperDftTable {
    static TABLE: OnceLock<WhisperDftTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut hann = [0.0f64; N_FFT];
        for (n, slot) in hann.iter_mut().enumerate() {
            *slot = 0.5 * (1.0 - (std::f64::consts::TAU * n as f64 / N_FFT as f64).cos());
        }
        let mut cos = Vec::with_capacity(N_FREQS * N_FFT);
        let mut sin = Vec::with_capacity(N_FREQS * N_FFT);
        for k in 0..N_FREQS {
            let freq = std::f64::consts::TAU * k as f64 / N_FFT as f64;
            for (n, &w) in hann.iter().enumerate() {
                let angle = freq * n as f64;
                cos.push((w * angle.cos()) as f32);
                sin.push((-w * angle.sin()) as f32);
            }
        }
        WhisperDftTable { cos, sin }
    })
}

/// Computes OpenAI Whisper's exact 30s `[n_mels, ENCODER_FRAMES]` log-mel spectrogram:
/// reflect-padded `center=True` STFT (`N_FFT=400`, `HOP=160`, periodic Hann window, un-doubled
/// `|X[k]|^2`), clamping to `max - 8.0` and scaling `(v + 4.0) / 4.0`.
fn compute_whisper_log_mel(n_mels: usize, pcm_16k: &[f32], mel_filters: &[f32]) -> Vec<f32> {
    const PAD: usize = N_FFT / 2;
    let copy_len = pcm_16k.len().min(MAX_AUDIO_SAMPLES);
    let active_frames = ((copy_len + PAD) / HOP_LENGTH + 2).min(ENCODER_FRAMES);
    let tbl = dft_table();

    let mut log_spec = vec![-10.0f32; n_mels * ENCODER_FRAMES];
    let mut frame_buf = [0.0f32; N_FFT];
    let mut power = [0.0f32; N_FREQS];
    let mut mmax = -10.0f32;

    for frame_idx in 0..active_frames {
        let base = frame_idx * HOP_LENGTH;
        for (n, dst) in frame_buf.iter_mut().enumerate() {
            let padded_idx = base + n;
            let src = if padded_idx < PAD {
                PAD - padded_idx
            } else if padded_idx < PAD + MAX_AUDIO_SAMPLES {
                padded_idx - PAD
            } else {
                let over = padded_idx - (PAD + MAX_AUDIO_SAMPLES);
                MAX_AUDIO_SAMPLES - 2 - over
            };
            *dst = if src < copy_len { pcm_16k[src] } else { 0.0 };
        }

        for (k, p_slot) in power.iter_mut().enumerate() {
            let row = k * N_FFT;
            let c_row = &tbl.cos[row..row + N_FFT];
            let s_row = &tbl.sin[row..row + N_FFT];
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for i in 0..N_FFT {
                let x = frame_buf[i];
                re += x * c_row[i];
                im += x * s_row[i];
            }
            *p_slot = re * re + im * im;
        }

        for m in 0..n_mels {
            let f_row = &mel_filters[m * N_FREQS..(m + 1) * N_FREQS];
            let mut sum = 0.0f32;
            for k in 0..N_FREQS {
                sum += f_row[k] * power[k];
            }
            let val = sum.max(1e-10).log10();
            log_spec[m * ENCODER_FRAMES + frame_idx] = val;
            if val > mmax {
                mmax = val;
            }
        }
    }

    let floor = mmax - 8.0;
    for v in &mut log_spec {
        *v = (v.max(floor) + 4.0) * 0.25;
    }
    log_spec
}

fn has_short_ngram_repeat(generated: &[u32]) -> bool {
    let n = generated.len();
    for period in 2..=6 {
        if n >= period * 3
            && generated[n - period..] == generated[n - 2 * period..n - period]
            && generated[n - 2 * period..n - period] == generated[n - 3 * period..n - 2 * period]
        {
            return true;
        }
    }
    false
}


/// Selects the next Whisper token from logits, respecting the suppression mask and
/// the first-step leading-space suppression used by Whisper decoders.
fn select_best_token(
    logits: &[f32],
    eot_token: u32,
    suppress_mask: &[bool],
    skip_leading_space: bool,
) -> u32 {
    let mut best_token = eot_token;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if suppress_mask.get(idx).copied().unwrap_or(false) {
            continue;
        }
        if skip_leading_space && idx as u32 == BEGIN_SUPPRESS_SPACE_TOKEN {
            continue;
        }
        if val > best_val {
            best_val = val;
            best_token = idx as u32;
        }
    }
    best_token
}

/// Legacy full-sequence decoder loop: feeds all prompt + generated tokens each step.
fn decode_full_onnx(
    decoder: &mut Session,
    enc_tensor: &ort::value::Tensor<f32>,
    prompt: &[i64],
    eot_token: u32,
    suppress_mask: &[bool],
    cancel: Option<&AtomicBool>,
) -> Result<Vec<u32>> {
    let mut tokens = prompt.to_vec();
    let mut generated: Vec<u32> = Vec::new();
    let mut repeat_count = 0usize;
    let mut last_tok: Option<u32> = None;
    let pad_token = eot_token as i64;
    let mut fixed_len = ONNX_DECODER_FIXED_LEN.max(tokens.len() + 16).next_power_of_two();
    let mut padded_ids = vec![pad_token; fixed_len];
    for step in 0..MAX_DECODE_TOKENS {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            break;
        }
        let real_len = tokens.len();
        if real_len > fixed_len {
            fixed_len = (real_len + 16).next_power_of_two();
            padded_ids.resize(fixed_len, pad_token);
        }
        padded_ids[..real_len].copy_from_slice(&tokens);
        let ids_tensor = ort::value::TensorRef::from_array_view((
            [1usize, fixed_len],
            padded_ids.as_slice(),
        ))
        .map_err(|e| anyhow::anyhow!("failed to build decoder input_ids: {e}"))?;
        let dec_outputs = decoder
            .run(ort::inputs![
                "input_ids" => ids_tensor,
                "encoder_hidden_states" => enc_tensor
            ])
            .map_err(|e| anyhow::anyhow!("Whisper ONNX decoder inference failed: {e}"))?;
        let (logits_shape, logits_data) = dec_outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("failed to extract decoder logits: {e}"))?;
        let vocab_size = *logits_shape.last().unwrap_or(&0) as usize;
        let position_offset = (real_len - 1).saturating_mul(vocab_size);
        if vocab_size == 0 || logits_data.len() < position_offset + vocab_size {
            break;
        }
        let last_logits = &logits_data[position_offset..position_offset + vocab_size];
        let best_token = select_best_token(last_logits, eot_token, suppress_mask, step == 0);
        if best_token == eot_token {
            break;
        }
        if last_tok == Some(best_token) {
            repeat_count += 1;
            if repeat_count >= MAX_CONSECUTIVE_REPEAT {
                break;
            }
        } else {
            last_tok = Some(best_token);
            repeat_count = 0;
        }
        tokens.push(best_token as i64);
        generated.push(best_token);
        if has_short_ngram_repeat(&generated) {
            break;
        }
    }
    Ok(generated)
}

/// Prefills the decoder once with the prompt and captures the present KV-cache tensors.
fn prefill_decoder_kv(
    decoder: &mut Session,
    enc_tensor: &ort::value::Tensor<f32>,
    prompt: &[i64],
) -> Result<(Vec<f32>, HashMap<String, DynValue>)> {
    if prompt.is_empty() {
        anyhow::bail!("Whisper ONNX prefill requires at least one token");
    }
    let prompt_len = prompt.len();
    let ids_tensor = ort::value::TensorRef::from_array_view((
        [1usize, prompt_len],
        prompt,
    ))
    .map_err(|e| anyhow::anyhow!("failed to build prefill input_ids: {e}"))?;
    let outputs = decoder
        .run(ort::inputs![
            "input_ids" => ids_tensor,
            "encoder_hidden_states" => enc_tensor
        ])
        .map_err(|e| anyhow::anyhow!("Whisper ONNX prefill failed: {e}"))?;
    let mut kv: HashMap<String, DynValue> = HashMap::new();
    let mut last_logits: Vec<f32> = Vec::new();
    for (name, value) in outputs {
        if name == "logits" {
            let (shape, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("failed to extract prefill logits: {e}"))?;
            let vocab_size = shape
                .last()
                .copied()
                .unwrap_or(0)
                .max(0) as usize;
            if vocab_size == 0 || data.len() < prompt_len.saturating_mul(vocab_size) {
                anyhow::bail!("Whisper ONNX prefill returned truncated logits");
            }
            let start = (prompt_len - 1) * vocab_size;
            last_logits = data[start..start + vocab_size].to_vec();
        } else if let Some(rest) = name.strip_prefix("present.") {
            kv.insert(format!("past_key_values.{rest}"), value);
        }
    }
    if last_logits.is_empty() {
        anyhow::bail!("Whisper ONNX prefill returned no logits");
    }
    if kv.is_empty() {
        anyhow::bail!("Whisper ONNX prefill returned no KV cache");
    }
    Ok((last_logits, kv))
}

/// Runs one token through the decoder-with-past model, updating the KV cache and
/// returning the next-token logits.
fn decoder_step_with_past(
    past_session: &mut Session,
    kv: &mut HashMap<String, DynValue>,
    token: u32,
) -> Result<Vec<f32>> {
    let only = [token as i64];
    let ids_tensor =
        ort::value::TensorRef::from_array_view(([1usize, 1], only.as_slice()))
            .map_err(|e| anyhow::anyhow!("failed to build cached input_ids: {e}"))?;
    let mut inputs: Vec<(String, SessionInputValue)> = Vec::with_capacity(kv.len() + 1);
    inputs.push((
        "input_ids".to_string(),
        SessionInputValue::from(ids_tensor),
    ));
    for (name, value) in kv.iter() {
        inputs.push((name.clone(), SessionInputValue::from(value)));
    }
    let outputs = past_session
        .run(inputs)
        .map_err(|e| anyhow::anyhow!("Whisper ONNX cached decoder run failed: {e}"))?;
    let mut next_kv: HashMap<String, DynValue> = HashMap::with_capacity(kv.len());
    for (name, value) in kv.drain() {
        if name.contains(".encoder.") {
            next_kv.insert(name, value);
        }
    }
    let mut logits: Vec<f32> = Vec::new();
    for (name, value) in outputs {
        if name == "logits" {
            let (shape, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("failed to extract cached logits: {e}"))?;
            let vocab_size = shape.last().copied().unwrap_or(0).max(0) as usize;
            if vocab_size == 0 || data.len() < vocab_size {
                anyhow::bail!("Whisper ONNX cached decoder returned truncated logits");
            }
            let start = data.len() - vocab_size;
            logits = data[start..].to_vec();
        } else if let Some(rest) = name.strip_prefix("present.") {
            next_kv.insert(format!("past_key_values.{rest}"), value);
        }
    }
    if logits.is_empty() {
        anyhow::bail!("Whisper ONNX cached decoder returned no logits");
    }
    *kv = next_kv;
    Ok(logits)
}

/// KV-cached decoding: one full-prompt prefill, then one-token decoder runs.
fn decode_cached_onnx(
    decoder: &mut Session,
    past_session: &mut Session,
    enc_tensor: &ort::value::Tensor<f32>,
    prompt: &[i64],
    eot_token: u32,
    suppress_mask: &[bool],
    cancel: Option<&AtomicBool>,
) -> Result<Vec<u32>> {
    let (mut logits, mut kv) = prefill_decoder_kv(decoder, enc_tensor, prompt)?;
    let mut generated: Vec<u32> = Vec::new();
    let mut repeat_count = 0usize;
    let mut last_tok: Option<u32> = None;
    for step in 0..MAX_DECODE_TOKENS {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            break;
        }
        let best_token = select_best_token(&logits, eot_token, suppress_mask, step == 0);
        if best_token == eot_token {
            break;
        }
        if last_tok == Some(best_token) {
            repeat_count += 1;
            if repeat_count >= MAX_CONSECUTIVE_REPEAT {
                break;
            }
        } else {
            last_tok = Some(best_token);
            repeat_count = 0;
        }
        generated.push(best_token);
        if has_short_ngram_repeat(&generated) {
            break;
        }
        if step + 1 >= MAX_DECODE_TOKENS {
            break;
        }
        logits = decoder_step_with_past(past_session, &mut kv, best_token)?;
    }
    Ok(generated)
}

enum WhisperBackend {
    Onnx {
        encoder: Session,
        decoder: Session,
        /// Optional decoder-with-past ONNX session for KV-cached token generation.
        decoder_past: Option<Session>,
        encoder_device: ExecutionDevice,
        decoder_device: ExecutionDevice,
        suppress_mask: Vec<bool>,
    },
    #[cfg(feature = "candle")]
    Candle {
        model: Box<m::model::Whisper>,
        device: Device,
        suppress_tokens: Tensor,
    },
}

fn is_quantized_int8_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| {
            let lower = name.to_ascii_lowercase();
            lower.ends_with("_quantized.onnx")
                || lower.ends_with("_int8.onnx")
                || lower.ends_with("_uint8.onnx")
        })
}

/// Returns the ordered device fallback chain for `preference` and `encoder_path`.
/// In `Auto` mode, INT8 quantized models run directly on CPU so OpenVINO NPU and DirectML GPU
/// do not load heavy runtimes or dequantize weights back to FP32 in RAM.
pub(crate) fn select_compute_devices(
    preference: SttComputeDevice,
    encoder_path: &Path,
) -> Vec<ExecutionDevice> {
    if preference == SttComputeDevice::Auto && is_quantized_int8_path(encoder_path) {
        vec![ExecutionDevice::Cpu]
    } else {
        candidate_compute_devices(preference)
    }
}

/// Returns the ordered device fallback chain for the configured Whisper preference.
/// Auto defaults to Intel OpenVINO NPU primary, DirectML GPU secondary, CPU last.
fn candidate_compute_devices(preference: SttComputeDevice) -> Vec<ExecutionDevice> {
    match preference {
        SttComputeDevice::Auto => vec![
            ExecutionDevice::OpenVinoNpu,
            ExecutionDevice::DirectMlGpu,
            ExecutionDevice::Cpu,
        ],
        SttComputeDevice::Npu => vec![ExecutionDevice::OpenVinoNpu, ExecutionDevice::Cpu],
        SttComputeDevice::Gpu => vec![ExecutionDevice::DirectMlGpu, ExecutionDevice::Cpu],
        SttComputeDevice::Cpu => vec![ExecutionDevice::Cpu],
    }
}

/// Resolves Whisper ONNX encoder, decoder, and optional KV-cache decoder files in `onnx_dir`,
/// preferring quantized INT8/FP16 variants to keep RAM usage low while falling back to FP32.
pub fn resolve_whisper_onnx_paths(
    onnx_dir: &Path,
) -> (
    Option<std::path::PathBuf>,
    Option<std::path::PathBuf>,
    Option<std::path::PathBuf>,
) {
    let pick = |candidates: &[&str]| -> Option<std::path::PathBuf> {
        candidates
            .iter()
            .map(|name| onnx_dir.join(name))
            .find(|path| std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() > 0))
    };
    let encoder = pick(&[
        "encoder_model_quantized.onnx",
        "encoder_model_int8.onnx",
        "encoder_model_fp16.onnx",
        "encoder_model.onnx",
    ]);
    let decoder = pick(&[
        "decoder_model_quantized.onnx",
        "decoder_model_int8.onnx",
        "decoder_model_fp16.onnx",
        "decoder_model.onnx",
    ]);
    let decoder_past = pick(&[
        "decoder_with_past_model_quantized.onnx",
        "decoder_with_past_model_int8.onnx",
        "decoder_with_past_model_fp16.onnx",
        "decoder_with_past_model.onnx",
    ]);
    (encoder, decoder, decoder_past)
}

pub struct WhisperStt {
    backend: WhisperBackend,
    tokenizer: Tokenizer,
    config: Config,
    mel_filters: Vec<f32>,
    sot_token: u32,
    eot_token: u32,
    transcribe_token: u32,
    no_timestamps_token: u32,
    language_token: Option<u32>,
    prompt_enabled: bool,
    prompt_tokens: Vec<u32>,
}

impl WhisperStt {
    /// Loads Whisper using the default Auto preference (NPU primary, GPU secondary, CPU last).
    pub fn load(model_dir: &Path, language: &str) -> Result<Self> {
        Self::load_with_device(model_dir, language, SttComputeDevice::Auto)
    }

    pub fn load_with_device(
        model_dir: &Path,
        language: &str,
        compute_device: SttComputeDevice,
    ) -> Result<Self> {
        let config_path = model_dir.join("config.json");
        let tokenizer_path = model_dir.join("tokenizer.json");

        let config_str = std::fs::read_to_string(&config_path)
            .with_context(|| format!("failed to read {}", config_path.display()))?;
        let config: Config = serde_json::from_str(&config_str)
            .with_context(|| format!("failed to parse {}", config_path.display()))?;

        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("failed to load Whisper tokenizer: {e}"))?;

        let mel_filters = build_mel_filters(config.num_mel_bins, N_FFT, SAMPLE_RATE);

        let token_id = |tok: &str| -> Result<u32> {
            tokenizer
                .token_to_id(tok)
                .with_context(|| format!("Whisper tokenizer missing token {tok}"))
        };

        let sot_token = token_id(SOT_TOKEN)?;
        let eot_token = token_id(EOT_TOKEN)?;
        let transcribe_token = token_id(TRANSCRIBE_TOKEN)?;
        let no_timestamps_token = token_id(NO_TIMESTAMPS_TOKEN)?;

        let language_token = if config.vocab_size >= 51865 {
            tokenizer.token_to_id(&format!("<|{language}|>"))
        } else {
            None
        };
        let prompt_enabled = language.trim().to_ascii_lowercase().starts_with("en");
        let prompt_tokens = if prompt_enabled {
            let mut tokens = build_decoder_prompt_tokens(&tokenizer, &build_prompt_text(&[]));
            tokens.truncate(MAX_PROMPT_TOKENS);
            tokens
        } else {
            Vec::new()
        };

        // Prefer ONNX Whisper (OpenVINO NPU encoder + DirectML GPU minimum-power decoder)
        // to keep Whisper off the CPU; prefer quantized ONNX variants to cut RAM usage.
        let onnx_dir = model_dir.join("onnx");
        let (encoder_path, decoder_path, decoder_past_path) =
            resolve_whisper_onnx_paths(&onnx_dir);

        let backend = if let (Some(encoder_path), Some(decoder_path)) =
            (encoder_path.as_deref(), decoder_path.as_deref())
        {
            match Self::load_onnx_backend(
                &config,
                &onnx_dir,
                encoder_path,
                decoder_path,
                decoder_past_path.as_deref(),
                sot_token,
                eot_token,
                transcribe_token,
                no_timestamps_token,
                compute_device,
            ) {
                Ok(onnx_backend) => onnx_backend,
                Err(err) => {
                    #[cfg(feature = "candle")]
                    {
                        tracing::warn!(
                            error = %err,
                            dir = %model_dir.display(),
                            "ONNX Whisper load failed, falling back to Candle CPU"
                        );
                        Self::load_candle_backend(&config, model_dir)?
                    }
                    #[cfg(not(feature = "candle"))]
                    {
                        return Err(err.context(format!(
                            "ONNX Whisper load failed in {} (enable the `candle` feature for CPU safetensors fallback)",
                            model_dir.display()
                        )));
                    }
                }
            }
        } else {
            #[cfg(feature = "candle")]
            {
                tracing::info!(
                    dir = %model_dir.display(),
                    "ONNX Whisper models not present, loading Candle CPU backend"
                );
                Self::load_candle_backend(&config, model_dir)?
            }
            #[cfg(not(feature = "candle"))]
            {
                anyhow::bail!(
                    "Whisper ONNX files not found in {} (enable the `candle` feature for CPU safetensors fallback)",
                    model_dir.display()
                );
            }
        };

        let stt = Self {
            backend,
            tokenizer,
            config,
            mel_filters,
            sot_token,
            eot_token,
            transcribe_token,
            no_timestamps_token,
            language_token,
            prompt_enabled,
            prompt_tokens,
        };

        tracing::info!(
            dir = %model_dir.display(),
            device = %stt.active_device_summary(),
            mel_bins = stt.config.num_mel_bins,
            multilingual = stt.language_token.is_some(),
            "loaded local Whisper STT model"
        );

        Ok(stt)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_onnx_backend(
        config: &Config,
        _onnx_dir: &Path,
        encoder_path: &Path,
        decoder_path: &Path,
        decoder_past_path: Option<&Path>,
        sot_token: u32,
        eot_token: u32,
        transcribe_token: u32,
        no_timestamps_token: u32,
        compute_device: SttComputeDevice,
    ) -> Result<WhisperBackend> {
        let encoder_overrides = [
            ("batch_size", 1),
            ("feature_size", config.num_mel_bins as i64),
            ("encoder_sequence_length", ENCODER_FRAMES as i64),
        ];

        let mut lib_suppress_mask = vec![false; config.vocab_size];
        for &tok in &config.suppress_tokens {
            if let Some(slot) = lib_suppress_mask.get_mut(tok as usize) {
                *slot = true;
            }
        }
        for tok in [sot_token, transcribe_token, no_timestamps_token] {
            if let Some(slot) = lib_suppress_mask.get_mut(tok as usize) {
                *slot = true;
            }
        }
        // Suppress all timestamp tokens (>= no_timestamps_token) since we decode plain text.
        for slot in lib_suppress_mask
            .iter_mut()
            .skip(no_timestamps_token as usize)
        {
            *slot = true;
        }
        if let Some(slot) = lib_suppress_mask.get_mut(eot_token as usize) {
            *slot = false;
        }

        let mut last_err: Option<anyhow::Error> = None;
        for device in select_compute_devices(compute_device, encoder_path) {
            let loaded: Result<(Session, ExecutionDevice, Session, ExecutionDevice)> = match device {
                ExecutionDevice::OpenVinoNpu => {
                    match build_openvino_npu_session(encoder_path, &encoder_overrides) {
                        Ok((encoder, encoder_device)) => {
                            match build_openvino_npu_session(decoder_path, &[]) {
                                Ok((decoder, decoder_device)) => {
                                    Ok((encoder, encoder_device, decoder, decoder_device))
                                }
                                Err(err) => Err(err.context(
                                    "failed to load ONNX Whisper decoder on OpenVINO NPU",
                                )),
                            }
                        }
                        Err(err) => {
                            Err(err.context("failed to load ONNX Whisper encoder on OpenVINO NPU"))
                        }
                    }
                }
                ExecutionDevice::DirectMlGpu => {
                    match build_gpu_session(encoder_path, &encoder_overrides) {
                        Ok((encoder, encoder_device)) => match build_gpu_session(decoder_path, &[]) {
                            Ok((decoder, decoder_device)) => {
                                Ok((encoder, encoder_device, decoder, decoder_device))
                            }
                            Err(err) => Err(err.context(
                                "failed to load ONNX Whisper decoder on DirectML GPU",
                            )),
                        },
                        Err(err) => {
                            Err(err.context("failed to load ONNX Whisper encoder on DirectML GPU"))
                        }
                    }
                }
                ExecutionDevice::Cpu => {
                    match build_cpu_session(encoder_path, Some(4)) {
                        Ok(encoder) => match build_cpu_session(decoder_path, Some(4)) {
                            Ok(decoder) => Ok((
                                encoder,
                                ExecutionDevice::Cpu,
                                decoder,
                                ExecutionDevice::Cpu,
                            )),
                            Err(err) => {
                                Err(err.context("failed to load ONNX Whisper decoder on CPU"))
                            }
                        },
                        Err(err) => Err(err.context("failed to load ONNX Whisper encoder on CPU")),
                    }
                }
            };

            match loaded {
                Ok((encoder, encoder_device, decoder, decoder_device)) => {
                    let decoder_past = decoder_past_path.and_then(|path| {
                        let loaded = match encoder_device {
                            ExecutionDevice::OpenVinoNpu => {
                                build_openvino_npu_session(path, &[]).map(|(s, _)| (s, ExecutionDevice::OpenVinoNpu))
                            }
                            ExecutionDevice::DirectMlGpu => {
                                build_gpu_session(path, &[]).map(|(s, _)| (s, ExecutionDevice::DirectMlGpu))
                            }
                            ExecutionDevice::Cpu => {
                                build_cpu_session(path, Some(4)).map(|s| (s, ExecutionDevice::Cpu))
                            }
                        };
                        match loaded {
                            Ok((session, dev)) => {
                                tracing::info!(
                                    path = %path.display(),
                                    device = %dev.label(),
                                    "loaded Whisper KV-cache decoder"
                                );
                                Some(session)
                            }
                            Err(err) => {
                                tracing::warn!(
                                    error = %err,
                                    path = %path.display(),
                                    "Whisper KV-cache decoder unavailable; using full-sequence decoding"
                                );
                                None
                            }
                        }
                    });
                    tracing::info!(
                        preference = ?compute_device,
                        encoder = %encoder_device.label(),
                        decoder = %decoder_device.label(),
                        kv_cache = decoder_past.is_some(),
                        "selected Whisper ONNX execution devices"
                    );
                    return Ok(WhisperBackend::Onnx {
                        encoder,
                        decoder,
                        decoder_past,
                        encoder_device,
                        decoder_device,
                        suppress_mask: lib_suppress_mask,
                    });
                }
                Err(err) => {
                    tracing::warn!(
                        preference = ?compute_device,
                        requested = %device.label(),
                        error = %err,
                        "Whisper ONNX device unavailable; trying next fallback"
                    );
                    last_err = Some(err);
                }
            }
        }

        match last_err {
            Some(err) => Err(err),
            None => anyhow::bail!("no ONNX Runtime execution device could be selected"),
        }
    }

    #[cfg(feature = "candle")]
    fn load_candle_backend(config: &Config, model_dir: &Path) -> Result<WhisperBackend> {
        let device = Device::Cpu;
        let weights_path = model_dir.join("model.safetensors");
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(
                std::slice::from_ref(&weights_path),
                m::DTYPE,
                &device,
            )
            .with_context(|| format!("failed to load {}", weights_path.display()))?
        };
        let model = Box::new(
            m::model::Whisper::load(&vb, config.clone())
                .context("failed to initialize Candle Whisper model")?,
        );

        let suppress_mask: Vec<f32> = (0..config.vocab_size as u32)
            .map(|i| {
                if config.suppress_tokens.contains(&i) {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
            .collect();
        let suppress_tokens = Tensor::new(suppress_mask, &device)?;

        Ok(WhisperBackend::Candle {
            model,
            device,
            suppress_tokens,
        })
    }

    /// Rebuilds the decoder context prompt with user-defined vocabulary terms (apps,
    /// contacts, projects) without reloading the Whisper weights.
    pub fn set_custom_vocabulary(&mut self, vocabulary: &[String]) {
        if !self.prompt_enabled {
            self.prompt_tokens.clear();
            return;
        }
        let text = build_prompt_text(vocabulary);
        let mut tokens = build_decoder_prompt_tokens(&self.tokenizer, &text);
        tokens.truncate(MAX_PROMPT_TOKENS);
        self.prompt_tokens = tokens;
    }

    /// Returns a human-readable description of the active execution provider(s).
    pub fn active_device_summary(&self) -> String {
        match &self.backend {
            WhisperBackend::Onnx {
                encoder_device,
                decoder_device,
                decoder_past,
                ..
            } => format!(
                "ONNX [encoder: {}, decoder: {}{}]",
                encoder_device.label(),
                decoder_device.label(),
                if decoder_past.is_some() {
                    " + KV cache"
                } else {
                    ""
                }
            ),
            #[cfg(feature = "candle")]
            WhisperBackend::Candle { .. } => "Candle [CPU]".to_string(),
        }
    }

    /// Precompiles/warms the ONNX encoder and decoder shapes so the first real
    /// transcription does not pay compile/allocation latency on the NPU/GPU.
    pub fn warm_up(&mut self) {
        let n_mels = self.config.num_mel_bins;
        let eot = self.eot_token;
        let prefill_len =
            self.prompt_tokens.len() + 2 + if self.language_token.is_some() { 2 } else { 0 };
        let fixed_len = ONNX_DECODER_FIXED_LEN.max(self.prompt_tokens.len() + 16).next_power_of_two();
        #[allow(irrefutable_let_patterns)]
        let WhisperBackend::Onnx {
            encoder,
            decoder,
            decoder_past,
            ..
        } = &mut self.backend
        else {
            return;
        };
        let started = std::time::Instant::now();
        let mel = vec![0.0f32; n_mels * ENCODER_FRAMES];
        let Ok(mel_tensor) =
            ort::value::Tensor::from_array(([1usize, n_mels, ENCODER_FRAMES], mel))
        else {
            return;
        };
        let Ok(enc_outputs) = encoder.run(ort::inputs!["input_features" => mel_tensor]) else {
            return;
        };
        let Ok((enc_shape, enc_data)) = enc_outputs[0].try_extract_tensor::<f32>() else {
            return;
        };
        let enc_dims: Vec<usize> = enc_shape.iter().map(|&d| d as usize).collect();
        let enc_vec: Vec<f32> = enc_data.to_vec();
        drop(enc_outputs);
        let Ok(enc_tensor) = ort::value::Tensor::from_array((enc_dims.as_slice(), enc_vec)) else {
            return;
        };
        if let Some(past_session) = decoder_past.as_mut() {
            let ids = vec![eot as i64; prefill_len.max(1)];
            match prefill_decoder_kv(decoder, &enc_tensor, &ids) {
                Ok((_logits, mut kv)) => match decoder_step_with_past(
                    past_session,
                    &mut kv,
                    eot,
                ) {
                    Ok(_) => tracing::info!(
                        warm_up_ms = started.elapsed().as_millis(),
                        prefill_len,
                        "warmed up Whisper ONNX encoder/KV-cache decoder shapes"
                    ),
                    Err(err) => {
                        tracing::warn!(error = %err, "Whisper ONNX KV-cache warm-up step failed")
                    }
                },
                Err(err) => {
                    tracing::warn!(error = %err, "Whisper ONNX KV-cache prefill warm-up failed")
                }
            }
            return;
        }
        let ids = vec![eot as i64; fixed_len];
        let Ok(ids_tensor) = ort::value::TensorRef::from_array_view((
            [1usize, fixed_len],
            ids.as_slice(),
        )) else {
            return;
        };
        match decoder.run(ort::inputs![
            "input_ids" => ids_tensor,
            "encoder_hidden_states" => &enc_tensor
        ]) {
            Ok(_) => tracing::info!(
                warm_up_ms = started.elapsed().as_millis(),
                fixed_len,
                "warmed up Whisper ONNX encoder/decoder shapes"
            ),
            Err(err) => tracing::warn!(error = %err, "Whisper ONNX warm-up failed"),
        }
    }

    pub fn transcribe(&mut self, pcm_16k: &[f32]) -> Result<String> {
        self.transcribe_cancellable(pcm_16k, None)
    }

    /// Transcribes audio, optionally aborting greedy decoding early between tokens when
    /// `cancel` becomes true (used to preempt in-flight partial hypotheses for final STT).
    pub fn transcribe_cancellable(
        &mut self,
        pcm_16k: &[f32],
        cancel: Option<&AtomicBool>,
    ) -> Result<String> {
        let Some(conditioned) = condition_audio_for_whisper(pcm_16k) else {
            return Ok(String::new());
        };
        let pcm_16k = conditioned.as_slice();

        let mut prompt_tokens =
            Vec::with_capacity(self.prompt_tokens.len() + self.language_token.is_some() as usize + 2);
        prompt_tokens.extend_from_slice(&self.prompt_tokens);
        prompt_tokens.push(self.sot_token);
        if let Some(lang_tok) = self.language_token {
            prompt_tokens.push(lang_tok);
            prompt_tokens.push(self.transcribe_token);
        }
        prompt_tokens.push(self.no_timestamps_token);

        let generated = match &mut self.backend {
            WhisperBackend::Onnx {
                encoder,
                decoder,
                decoder_past,
                suppress_mask,
                ..
            } => {
                let n_mels = self.config.num_mel_bins;
                let mel = compute_whisper_log_mel(n_mels, pcm_16k, &self.mel_filters);
                let mel_tensor =
                    ort::value::Tensor::from_array(([1usize, n_mels, ENCODER_FRAMES], mel))
                        .map_err(|e| anyhow::anyhow!("failed to build encoder input tensor: {e}"))?;

                let enc_started = std::time::Instant::now();
                let enc_outputs = encoder
                    .run(ort::inputs!["input_features" => mel_tensor])
                    .map_err(|e| anyhow::anyhow!("Whisper ONNX encoder inference failed: {e}"))?;
                let (enc_shape, enc_data) = enc_outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("failed to extract encoder hidden states: {e}"))?;
                let enc_dims: Vec<usize> = enc_shape.iter().map(|&d| d as usize).collect();
                let enc_vec: Vec<f32> = enc_data.to_vec();
                drop(enc_outputs);

                let encoder_ms = enc_started.elapsed().as_millis();
                let dec_started = std::time::Instant::now();
                let enc_tensor = ort::value::Tensor::from_array((enc_dims.as_slice(), enc_vec))
                    .map_err(|e| {
                        anyhow::anyhow!("failed to build encoder_hidden_states tensor: {e}")
                    })?;

                let prompt_tokens_len = prompt_tokens.len();
                let prompt_i64: Vec<i64> = prompt_tokens.iter().map(|&t| t as i64).collect();
                let generated = if let Some(past_session) = decoder_past.as_mut() {
                    match decode_cached_onnx(
                        decoder,
                        past_session,
                        &enc_tensor,
                        &prompt_i64,
                        self.eot_token,
                        suppress_mask,
                        cancel,
                    ) {
                        Ok(generated) => generated,
                        Err(err) => {
                            tracing::warn!(
                                error = %err,
                                "Whisper KV-cache decode failed; falling back to full-sequence decode"
                            );
                            decode_full_onnx(
                                decoder,
                                &enc_tensor,
                                &prompt_i64,
                                self.eot_token,
                                suppress_mask,
                                cancel,
                            )?
                        }
                    }
                } else {
                    decode_full_onnx(
                        decoder,
                        &enc_tensor,
                        &prompt_i64,
                        self.eot_token,
                        suppress_mask,
                        cancel,
                    )?
                };

                tracing::debug!(
                    prompt_tokens = self.prompt_tokens.len(),
                    prompt_len = prompt_tokens_len,
                    generated = generated.len(),
                    kv_cache = decoder_past.is_some(),
                    encoder_ms,
                    decoder_ms = dec_started.elapsed().as_millis(),
                    "whisper ONNX transcription complete"
                );
                generated
            }
            #[cfg(feature = "candle")]
            WhisperBackend::Candle {
                model,
                device,
                suppress_tokens,
            } => {
                let sample_len = pcm_16k.len().min(MAX_AUDIO_SAMPLES);
                let mel =
                    audio::pcm_to_mel(&self.config, &pcm_16k[..sample_len], &self.mel_filters);
                let mel_len = mel.len();
                let n_mels = self.config.num_mel_bins;
                let mel_tensor =
                    Tensor::from_vec(mel, (1, n_mels, mel_len / n_mels), device)?;

                model.reset_kv_cache();
                let audio_features = model.encoder.forward(&mel_tensor, true)?;

                let mut tokens = prompt_tokens;
                let mut generated = Vec::new();
                for step in 0..MAX_DECODE_TOKENS {
                    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                        break;
                    }
                    let token_tensor = Tensor::new(tokens.as_slice(), device)?.unsqueeze(0)?;
                    let ys = model
                        .decoder
                        .forward(&token_tensor, &audio_features, step == 0)?;
                    let (_, seq_len, _) = ys.dims3()?;
                    let logits = model
                        .decoder
                        .final_linear(&ys.i((..1, seq_len - 1..))?)?
                        .i(0)?
                        .i(0)?;
                    let logits = logits.broadcast_add(suppress_tokens)?;
                    let logits_vec: Vec<f32> = logits.to_vec1()?;

                    let (next_token, _) = logits_vec
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(i, &v)| (i as u32, v))
                        .unwrap_or((self.eot_token, 0.0));

                    if next_token == self.eot_token {
                        break;
                    }
                    tokens.push(next_token);
                    generated.push(next_token);
                }
                generated
            }
        };

        let decoded = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow::anyhow!("Whisper decode failed: {e}"))?;
        Ok(clean_transcript(&decoded))
    }
}
