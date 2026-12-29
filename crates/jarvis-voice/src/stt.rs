use crate::ort_env::{
    ExecutionDevice, build_cpu_session, build_gpu_session, build_whisper_encoder_cpu_session,
    is_quantized_int8_model,
};
use anyhow::{Context, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SttArch {
    Whisper,
    Moonshine,
    ParakeetTdt,
}

const MOONSHINE_FRAME_SAMPLES: usize = 80; // 5 ms @ 16 kHz

/// Copies `pcm_16k` (capped at `MAX_AUDIO_SAMPLES`) and zero-pads to a multiple of
/// 80 samples (5 ms @ 16 kHz), which Moonshine v2's causal-Conv frontend requires.
pub(crate) fn pad_moonshine_audio(pcm_16k: &[f32]) -> Vec<f32> {
    let take = pcm_16k.len().min(MAX_AUDIO_SAMPLES);
    let rem = take % MOONSHINE_FRAME_SAMPLES;
    let padded_len = if rem == 0 {
        take
    } else {
        take + (MOONSHINE_FRAME_SAMPLES - rem)
    };
    let mut out = Vec::with_capacity(padded_len);
    out.extend_from_slice(pcm_16k.get(..take).unwrap_or(pcm_16k));
    out.resize(padded_len, 0.0);
    out
}

#[derive(Debug, Clone, serde::Deserialize)]
struct Config {
    #[serde(default)]
    num_mel_bins: usize,
    #[serde(default)]
    vocab_size: usize,
    #[serde(default)]
    decoder_attention_heads: usize,
    #[serde(default)]
    d_model: usize,
    #[serde(default)]
    suppress_tokens: Vec<u32>,
    #[serde(default)]
    model_type: String,
    #[serde(default)]
    decoder_start_token_id: Option<u32>,
    #[serde(default)]
    bos_token_id: Option<u32>,
    #[serde(default)]
    eos_token_id: Option<u32>,
    #[serde(default)]
    num_attention_heads: usize,
    #[serde(default)]
    decoder_num_key_value_heads: usize,
    #[serde(default)]
    hidden_size: usize,
    #[serde(default)]
    head_dim: usize,
    #[serde(default)]
    encoder_hidden_size: usize,
    #[serde(default)]
    decoder_layers: usize,
    #[serde(default)]
    decoder_hidden_size: usize,
    #[serde(default)]
    max_tokens_per_step: usize,
}

const SOT_TOKEN: &str = "<|startoftranscript|>";
const EOT_TOKEN: &str = "<|endoftext|>";
const TRANSCRIBE_TOKEN: &str = "<|transcribe|>";
const NO_TIMESTAMPS_TOKEN: &str = "<|notimestamps|>";
use ort::session::{Session, SessionInputValue};
use ort::value::DynValue;
use std::collections::HashMap;
use std::io::Write as _;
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
/// OpenAI Whisper's temperature fallback ladder: retries a low-confidence decode at a
/// slightly higher sampling temperature instead of returning a hallucination or repetition loop.
const FALLBACK_TEMPERATURES: [f32; 3] = [0.0, 0.2, 0.4];
const COMPRESSION_RATIO_THRESHOLD: f32 = 2.4;
const AVG_LOGPROB_THRESHOLD: f32 = -1.0;
const NO_SPEECH_THRESHOLD: f32 = 0.6;

fn build_decoder_prompt_tokens(tokenizer: &Tokenizer, prompt: &str) -> Vec<u32> {
    let Some(prev_token) = tokenizer.token_to_id("<|startofprev|>") else {
        return Vec::new();
    };
    let trimmed = prompt.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    // Whisper's tokenizer expects a leading space before initial-prompt text.
    let Ok(encoding) = tokenizer.encode(format!(" {trimmed}"), false) else {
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
    let mut terms: Vec<&str> = Vec::new();
    for term in custom_vocabulary {
        let trimmed = term.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !terms.iter().any(|t| t.eq_ignore_ascii_case(trimmed)) {
            terms.push(trimmed);
        }
    }
    if terms.is_empty() {
        return String::new();
    }
    format!("Context terms: {}.", terms.join(", "))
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
        let (Some(&f_left), Some(&f_center), Some(&f_right)) = (
            hz_pts.get(i),
            hz_pts.get(i + 1),
            hz_pts.get(i + 2),
        ) else {
            continue;
        };
        let norm = 2.0 / (f_right - f_left).max(1e-12);

        for (k, &f) in fft_freqs.iter().enumerate() {
            let lower = (f - f_left) / (f_center - f_left).max(1e-12);
            let upper = (f_right - f) / (f_right - f_center).max(1e-12);
            let weight = lower.min(upper).max(0.0) * norm;
            if let Some(slot) = filters.get_mut(i * n_freqs + k) {
                *slot = weight as f32;
            }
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
    "traves", "trevis", "travys", "travas", "jervis", "jervas", "jervys",
    "jarvas", "jarves", "jarvis", "jarvus", "jarvys", "jarvix", "jarbis", "jarbys",
    "jablis", "jables", "jabvis", "jarvish", "harvis", "garvis", "charvis",
    "chavis", "javis", "jarviss",
];
/// Mishearings that are only normalized to "Jarvis" in vocative positions (start of the
/// utterance or immediately after a greeting/closing word), so ordinary mentions of these
/// common words are preserved.
const JARVIS_VOCATIVE_VARIANTS: &[&str] = &["channels", "channel", "java", "james", "jams"];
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
        if JARVIS_VOCATIVE_VARIANTS.contains(&lower.as_str()) {
            let leading = index == 0;
            let after_greeting = index > 0
                && words
                    .get(index - 1)
                    .is_some_and(|prev| GREETING_WORDS.contains(&prev.2.as_str()));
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

/// Lightly conditions audio for NVIDIA Parakeet TDT's mel preprocessor (`nemo128.onnx`):
/// DC-blocks and caps at `MAX_AUDIO_SAMPLES`, avoiding aggressive silence trimming so soft
/// leading/trailing consonants are preserved for the bidirectional Conformer encoder.
pub(crate) fn condition_audio_for_parakeet(pcm_16k: &[f32]) -> Option<Vec<f32>> {
    if pcm_16k.len() < 1600 {
        return None;
    }
    let take = pcm_16k.len().min(MAX_AUDIO_SAMPLES);
    let slice = pcm_16k.get(..take).unwrap_or(pcm_16k);
    const ALPHA: f32 = 0.995;
    let mut prev_x = slice
        .first()
        .copied()
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    let mut prev_y = 0.0f32;
    let mut out = Vec::with_capacity(slice.len());
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;

    for &x in slice {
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

    let rms = (sum_sq / slice.len() as f64).sqrt() as f32;
    if rms < 0.0012 && peak < 0.006 {
        return None;
    }
    if peak > 0.98 {
        let gain = 0.98 / peak;
        for s in out.iter_mut() {
            *s *= gain;
        }
    }
    Some(out)
}

/// Parses a NeMo/Parakeet `vocab.txt` (`<piece> <id>` per line) into an ID-indexed
/// vocabulary table plus the `<blk>` blank token ID.
pub(crate) fn parse_parakeet_vocab(text: &str) -> Result<(Vec<String>, usize)> {
    let mut entries: Vec<(usize, String)> = Vec::new();
    let mut max_id = 0usize;
    let mut blank_idx: Option<usize> = None;

    for line in text.lines() {
        let trimmed_end = line.trim_end_matches(['\r', '\n']);
        if trimmed_end.is_empty() {
            continue;
        }
        let Some((piece, id_str)) = trimmed_end.rsplit_once(' ') else {
            continue;
        };
        let Ok(id) = id_str.trim().parse::<usize>() else {
            continue;
        };
        if piece == "<blk>" {
            blank_idx = Some(id);
        }
        if id > max_id {
            max_id = id;
        }
        entries.push((id, piece.to_owned()));
    }
    if entries.is_empty() {
        anyhow::bail!("Parakeet vocab.txt contained no valid entries");
    }
    let mut vocab = vec![String::new(); max_id + 1];
    for (id, piece) in entries {
        if let Some(slot) = vocab.get_mut(id) {
            *slot = piece;
        }
    }
    let resolved_blank = blank_idx.unwrap_or_else(|| vocab.len().saturating_sub(1));
    Ok((vocab, resolved_blank))
}

/// Converts Parakeet SentencePiece token IDs into cleaned English text.
pub(crate) fn detokenize_parakeet(tokens: &[usize], vocab: &[String], blank_idx: usize) -> String {
    let mut raw = String::new();
    for &id in tokens {
        if id == blank_idx {
            continue;
        }
        let Some(piece) = vocab.get(id) else {
            continue;
        };
        if piece == "<blk>" || piece == "<unk>" || piece.is_empty() {
            continue;
        }
        for ch in piece.chars() {
            if ch == '\u{2581}' {
                raw.push(' ');
            } else {
                raw.push(ch);
            }
        }
    }
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::with_capacity(collapsed.len());
    for ch in collapsed.chars() {
        if matches!(ch, '.' | ',' | '?' | '!' | ';' | ':') && out.ends_with(' ') {
            out.pop();
        }
        out.push(ch);
    }
    clean_transcript(&out)
}

/// DC-blocks, trims excess leading/trailing silence (keeping ~100 ms pre / ~120 ms post
/// margin), and avoids aggressive gain amplification so Moonshine v2's raw-audio frontend
/// (`do_normalize = false`) never gets blown-up room noise or long trailing dead air.
pub(crate) fn condition_audio_for_moonshine(pcm_16k: &[f32]) -> Option<Vec<f32>> {
    if pcm_16k.len() < 1600 {
        return None;
    }
    const ALPHA: f32 = 0.995;
    let mut prev_x = pcm_16k
        .first()
        .copied()
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    let mut prev_y = 0.0f32;
    let mut out = Vec::with_capacity(pcm_16k.len());
    let mut sum_sq = 0.0f64;
    let mut active_sq = 0.0f64;
    let mut active_count = 0usize;
    let mut peak = 0.0f32;

    for &x in pcm_16k {
        let xf = if x.is_finite() { x } else { 0.0 };
        let y = ALPHA * (prev_y + xf - prev_x);
        prev_x = xf;
        prev_y = y;
        out.push(y);
        let sq = (y as f64) * (y as f64);
        sum_sq += sq;
        let a = y.abs();
        if a >= 0.004 {
            active_sq += sq;
            active_count += 1;
        }
        if a > peak {
            peak = a;
        }
    }

    let rms = (sum_sq / pcm_16k.len() as f64).sqrt() as f32;
    if rms < 0.0012 && peak < 0.006 {
        return None;
    }
    let active_rms = if active_count >= 160 {
        (active_sq / active_count as f64).sqrt() as f32
    } else {
        rms
    };

    // Trim excess leading/trailing silence using 20 ms (320-sample) frames.
    const FRAME: usize = 320;
    const PRE_MARGIN: usize = 1_600; // 100 ms
    const POST_MARGIN: usize = 1_920; // 120 ms
    let frame_thresh = 0.003_f32.max(active_rms * 0.08);
    let mut first_active: Option<usize> = None;
    let mut last_active: usize = 0;
    for (idx, chunk) in out.chunks(FRAME).enumerate() {
        let f_rms = (chunk.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>()
            / chunk.len().max(1) as f64)
            .sqrt() as f32;
        if f_rms >= frame_thresh {
            let start = idx * FRAME;
            if first_active.is_none() {
                first_active = Some(start);
            }
            last_active = (start + chunk.len()).min(out.len());
        }
    }

    let mut trimmed = if let Some(first) = first_active {
        let start = first.saturating_sub(PRE_MARGIN);
        let end = last_active.saturating_add(POST_MARGIN).min(out.len());
        if end > start && end - start >= 1600 {
            out.get(start..end).unwrap_or(&out).to_vec()
        } else {
            out
        }
    } else {
        out
    };

    // Leave normal microphone levels untouched; only gently lift ultra-quiet speech
    // (never 8x) or scale down clipping peaks.
    let mut gain = 1.0f32;
    if active_rms < 0.02 && active_rms > 1e-4 {
        gain = (0.04 / active_rms).min(2.5);
        if peak > 0.0 && peak * gain > 0.85 {
            gain = 0.85 / peak;
        }
    } else if peak > 0.98 {
        gain = 0.98 / peak;
    }
    if gain.is_finite() && (gain - 1.0).abs() > 0.01 {
        for s in trimmed.iter_mut() {
            *s *= gain;
        }
    }
    Some(trimmed)
}

/// Removes DC offset, gates pure silence (returning `None` so Whisper never hallucinates
/// `"you"` on dead air), linearly normalizes active-speech RMS toward Whisper's training
/// loudness with a peak-safe headroom cap (no waveshaping/limiter distortion), and prepends
/// a short silence pad so Whisper's first STFT frame never clips.
fn condition_audio_for_whisper(pcm_16k: &[f32]) -> Option<Vec<f32>> {
    if pcm_16k.len() < 1600 {
        return None;
    }
    // ~13 Hz single-pole DC blocker: capture already removes sub-bass rumble, so keep the
    // voice fundamental (80-120 Hz) intact here instead of stacking a second ~70 Hz cut.
    const ALPHA: f32 = 0.995;
    let lead_pad = if pcm_16k.len() >= MAX_AUDIO_SAMPLES {
        0
    } else {
        1_600 // 100 ms leading silence
    };
    // Initialize prev_x with the first sample so a mic DC offset never creates a turn-on spike.
    let mut prev_x = pcm_16k
        .first()
        .copied()
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    let mut prev_y = 0.0f32;
    let mut out = Vec::with_capacity(lead_pad + pcm_16k.len());
    out.resize(lead_pad, 0.0);
    let mut sum_sq = 0.0f64;
    let mut active_sq = 0.0f64;
    let mut active_count = 0usize;
    let mut peak = 0.0f32;
    for &x in pcm_16k {
        let xf = if x.is_finite() { x } else { 0.0 };
        let y = ALPHA * (prev_y + xf - prev_x);
        prev_x = xf;
        prev_y = y;
        out.push(y);
        let sq = (y as f64) * (y as f64);
        sum_sq += sq;
        let a = y.abs();
        if a >= 0.004 {
            active_sq += sq;
            active_count += 1;
        }
        if a > peak {
            peak = a;
        }
    }
    let rms = (sum_sq / pcm_16k.len() as f64).sqrt() as f32;
    if rms < 0.0015 && peak < 0.008 {
        return None;
    }
    let active_rms = if active_count >= 160 {
        (active_sq / active_count as f64).sqrt() as f32
    } else {
        rms
    };
    const TARGET_RMS: f32 = 0.09;
    const MAX_PEAK: f32 = 0.98;
    let mut gain = (TARGET_RMS / active_rms.max(1e-4)).clamp(0.5, 8.0);
    if peak > 0.0 && peak * gain > MAX_PEAK {
        gain = MAX_PEAK / peak;
    }
    if gain.is_finite() && (gain - 1.0).abs() > 0.01
        && let Some(tail) = out.get_mut(lead_pad..)
    {
        for s in tail {
            *s *= gain;
        }
    }
    Some(out)
}

struct WhisperFftTable {
    hann: [f32; N_FFT],
    twiddle_25: [[(f32, f32); 25]; 25], // W_25^(n1 * k1)
    twiddle_16: [[(f32, f32); 16]; 16], // W_16^(n2 * k2)
    twiddle_400: [[(f32, f32); 25]; 16], // W_400^(n2 * k1)
}

fn fft_table() -> &'static WhisperFftTable {
    static TABLE: OnceLock<WhisperFftTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut hann = [0.0f32; N_FFT];
        for (n, slot) in hann.iter_mut().enumerate() {
            *slot = (0.5 * (1.0 - (std::f64::consts::TAU * n as f64 / N_FFT as f64).cos())) as f32;
        }
        let mut twiddle_25 = [[(0.0f32, 0.0f32); 25]; 25];
        for (k1, row) in twiddle_25.iter_mut().enumerate() {
            for (n1, cell) in row.iter_mut().enumerate() {
                let angle = -std::f64::consts::TAU * ((n1 * k1) % 25) as f64 / 25.0;
                *cell = (angle.cos() as f32, angle.sin() as f32);
            }
        }
        let mut twiddle_16 = [[(0.0f32, 0.0f32); 16]; 16];
        for (k2, row) in twiddle_16.iter_mut().enumerate() {
            for (n2, cell) in row.iter_mut().enumerate() {
                let angle = -std::f64::consts::TAU * ((n2 * k2) % 16) as f64 / 16.0;
                *cell = (angle.cos() as f32, angle.sin() as f32);
            }
        }
        let mut twiddle_400 = [[(0.0f32, 0.0f32); 25]; 16];
        for (n2, row) in twiddle_400.iter_mut().enumerate() {
            for (k1, cell) in row.iter_mut().enumerate() {
                let angle = -std::f64::consts::TAU * (n2 * k1) as f64 / 400.0;
                *cell = (angle.cos() as f32, angle.sin() as f32);
            }
        }
        WhisperFftTable {
            hann,
            twiddle_25,
            twiddle_16,
            twiddle_400,
        }
    })
}

/// Computes the first `N_FREQS` (201) power spectrum bins of a real `N_FFT` (400)-point
/// windowed signal via mixed-radix `16 x 25` Cooley-Tukey decomposition (~15x fewer ops
/// than naive DFT).
pub(crate) fn whisper_rfft_power(frame: &[f32; N_FFT], power_out: &mut [f32; N_FREQS]) {
    let tbl = fft_table();
    // Step 1: 16 independent 25-point real-input DFTs:
    // z[n2][k1] = sum_{n1=0}^{24} x[16*n1 + n2] * W_25^(n1*k1) * W_400^(n2*k1)
    let mut inter_re = [[0.0f32; 16]; 25];
    let mut inter_im = [[0.0f32; 16]; 25];
    for n2 in 0..16 {
        let mut col = [0.0f32; 25];
        for (n1, slot) in col.iter_mut().enumerate() {
            if let Some(&x) = frame.get(16 * n1 + n2) {
                *slot = x;
            }
        }
        let Some(tw_400_row) = tbl.twiddle_400.get(n2) else {
            continue;
        };
        for k1 in 0..25 {
            let Some(tw_25_row) = tbl.twiddle_25.get(k1) else {
                continue;
            };
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for n1 in 0..25 {
                if let (Some(&x), Some(&(c, s))) = (col.get(n1), tw_25_row.get(n1)) {
                    re += x * c;
                    im += x * s;
                }
            }
            if let (Some(&(tr, ti)), Some(dst_r), Some(dst_i)) = (
                tw_400_row.get(k1),
                inter_re.get_mut(k1).and_then(|r| r.get_mut(n2)),
                inter_im.get_mut(k1).and_then(|r| r.get_mut(n2)),
            ) {
                *dst_r = re * tr - im * ti;
                *dst_i = re * ti + im * tr;
            }
        }
    }
    // Step 2: 25 independent 16-point DFTs across n2, emitting only k = 25*k2 + k1 < 201.
    for k1 in 0..25 {
        let (Some(in_re), Some(in_im)) = (inter_re.get(k1), inter_im.get(k1)) else {
            continue;
        };
        for k2 in 0..9 {
            let k = 25 * k2 + k1;
            if k >= N_FREQS {
                break;
            }
            let Some(tw_16_row) = tbl.twiddle_16.get(k2) else {
                continue;
            };
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for n2 in 0..16 {
                if let (Some(&xr), Some(&xi), Some(&(c, s))) =
                    (in_re.get(n2), in_im.get(n2), tw_16_row.get(n2))
                {
                    re += xr * c - xi * s;
                    im += xr * s + xi * c;
                }
            }
            if let Some(slot) = power_out.get_mut(k) {
                *slot = re * re + im * im;
            }
        }
    }
}

/// Computes OpenAI Whisper's exact 30s `[n_mels, ENCODER_FRAMES]` log-mel spectrogram:
/// reflect-padded `center=True` STFT (`N_FFT=400`, `HOP=160`, periodic Hann window, un-doubled
/// `|X[k]|^2`), clamping to `max - 8.0` and scaling `(v + 4.0) / 4.0`.
fn compute_whisper_log_mel_into(
    n_mels: usize,
    pcm_16k: &[f32],
    mel_filters: &[f32],
    log_spec: &mut Vec<f32>,
) {
    const PAD: usize = N_FFT / 2;
    let copy_len = pcm_16k.len().min(MAX_AUDIO_SAMPLES);
    let active_frames = ((copy_len + PAD) / HOP_LENGTH + 2).min(ENCODER_FRAMES);
    let tbl = fft_table();

    let total_len = n_mels * ENCODER_FRAMES;
    log_spec.clear();
    log_spec.resize(total_len, -10.0f32);
    let mut frame_buf = [0.0f32; N_FFT];
    let mut power = [0.0f32; N_FREQS];
    let mut mmax = -10.0f32;

    // Precompute non-zero frequency-bin ranges for each Slaney mel band (~3-12 bins vs 201).
    let mut mel_bounds: Vec<(usize, usize)> = Vec::with_capacity(n_mels);
    for m in 0..n_mels {
        let Some(f_row) = mel_filters.get(m * N_FREQS..(m + 1) * N_FREQS) else {
            mel_bounds.push((0, 0));
            continue;
        };
        let first = f_row.iter().position(|&w| w != 0.0).unwrap_or(0);
        let last = f_row.iter().rposition(|&w| w != 0.0).map_or(first, |i| i + 1);
        mel_bounds.push((first, last));
    }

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
            let w = tbl.hann.get(n).copied().unwrap_or(0.0);
            *dst = if src < copy_len {
                pcm_16k.get(src).copied().unwrap_or(0.0) * w
            } else {
                0.0
            };
        }

        whisper_rfft_power(&frame_buf, &mut power);

        for (m, &(start, end)) in mel_bounds.iter().enumerate() {
            let mut sum = 0.0f32;
            if start < end
                && let (Some(f_slice), Some(p_slice)) = (
                    mel_filters.get(m * N_FREQS + start..m * N_FREQS + end),
                    power.get(start..end),
                )
            {
                for (&fw, &p) in f_slice.iter().zip(p_slice.iter()) {
                    sum += fw * p;
                }
            }
            let val = sum.max(1e-10).log10();
            if let Some(slot) = log_spec.get_mut(m * ENCODER_FRAMES + frame_idx) {
                *slot = val;
            }
            if val > mmax {
                mmax = val;
            }
        }
    }

    let floor = mmax - 8.0;
    for v in log_spec.iter_mut() {
        *v = (v.max(floor) + 4.0) * 0.25;
    }
}

pub(crate) fn compute_whisper_log_mel(
    n_mels: usize,
    pcm_16k: &[f32],
    mel_filters: &[f32],
) -> Vec<f32> {
    let mut log_spec = Vec::with_capacity(n_mels * ENCODER_FRAMES);
    compute_whisper_log_mel_into(n_mels, pcm_16k, mel_filters, &mut log_spec);
    log_spec
}

fn has_short_ngram_repeat_period(generated: &[u32]) -> Option<usize> {
    let n = generated.len();
    for period in 2..=6 {
        if n >= period * 3
            && let (Some(a), Some(b), Some(c)) = (
                generated.get(n - period..),
                generated.get(n - 2 * period..n - period),
                generated.get(n - 3 * period..n - 2 * period),
            )
            && a == b
            && b == c
        {
            return Some(period);
        }
    }
    None
}

fn has_short_ngram_repeat(generated: &[u32]) -> bool {
    has_short_ngram_repeat_period(generated).is_some()
}

/// Drops repeated trailing n-gram copies so a failed decode can never emit
/// "phrase phrase phrase" even when every temperature retry stays repetitive.
pub(crate) fn trim_repeated_tail(generated: &mut Vec<u32>) {
    if let Some(period) = has_short_ngram_repeat_period(generated) {
        let n = generated.len();
        let keep = n.saturating_sub(period * 2).max(period);
        generated.truncate(keep);
    }
}

#[derive(Debug, Clone, Copy)]
struct TokenPick {
    token: u32,
    logprob: f32,
}

/// Small deterministic PRNG used only for temperature-fallback sampling so repeated
/// transcriptions of the same clip behave predictably.
struct DecodeRng {
    state: u64,
}

impl DecodeRng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

fn decode_rng_from_prompt(prompt: &[i64]) -> DecodeRng {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &tok in prompt {
        hash ^= tok as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    DecodeRng::new(hash)
}

fn token_probability(logits: &[f32], token: usize) -> f32 {
    if token >= logits.len() {
        return 0.0;
    }
    let max_logit = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_logit.is_finite() {
        return 0.0;
    }
    let sum: f64 = logits
        .iter()
        .filter(|v| v.is_finite())
        .map(|&v| ((v - max_logit) as f64).exp())
        .sum();
    let Some(&tok_logit) = logits.get(token) else {
        return 0.0;
    };
    if sum <= 0.0 || !tok_logit.is_finite() {
        return 0.0;
    }
    (((tok_logit - max_logit) as f64).exp() / sum) as f32
}

fn is_suppressed(idx: usize, suppress_mask: &[bool], suppress_blank: bool, eot_token: u32) -> bool {
    if suppress_mask.get(idx).copied().unwrap_or(false) {
        return true;
    }
    suppress_blank && (idx as u32 == eot_token || idx as u32 == BEGIN_SUPPRESS_SPACE_TOKEN)
}

/// Selects the next Whisper token from logits, respecting the suppression mask and the
/// first-step blank suppression used by Whisper decoders. Returns the token together with
/// its log-probability so the caller can detect low-confidence decodes.
fn choose_token(
    logits: &[f32],
    eot_token: u32,
    suppress_mask: &[bool],
    suppress_blank: bool,
    temperature: f32,
    rng: &mut DecodeRng,
) -> TokenPick {
    let mut max_logit = f32::NEG_INFINITY;
    let mut argmax_token = eot_token;
    let mut argmax_logit = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if !val.is_finite() || is_suppressed(idx, suppress_mask, suppress_blank, eot_token) {
            continue;
        }
        if val > max_logit {
            max_logit = val;
        }
        if val > argmax_logit {
            argmax_logit = val;
            argmax_token = idx as u32;
        }
    }
    if !max_logit.is_finite() {
        return TokenPick {
            token: eot_token,
            logprob: 0.0,
        };
    }
    let use_sampling = temperature.is_finite() && temperature > 0.0;
    let temp = temperature as f64;
    const LOG_CUTOFF: f64 = -20.0;
    let mut sum_exp_raw = 0.0f64;
    let mut sum_exp_temp = 0.0f64;
    for (idx, &val) in logits.iter().enumerate() {
        if !val.is_finite() || is_suppressed(idx, suppress_mask, suppress_blank, eot_token) {
            continue;
        }
        let shifted = (val - max_logit) as f64;
        if shifted >= LOG_CUTOFF {
            sum_exp_raw += shifted.exp();
        }
        if use_sampling {
            let scaled = shifted / temp;
            if scaled >= LOG_CUTOFF {
                sum_exp_temp += scaled.exp();
            }
        }
    }
    if sum_exp_raw <= 0.0 {
        return TokenPick {
            token: eot_token,
            logprob: 0.0,
        };
    }
    let log_norm_raw = sum_exp_raw.ln();
    if !use_sampling || sum_exp_temp <= 0.0 {
        let logprob = ((argmax_logit - max_logit) as f64 - log_norm_raw) as f32;
        return TokenPick {
            token: argmax_token,
            logprob,
        };
    }
    let target = rng.next_f32() as f64 * sum_exp_temp;
    let mut acc = 0.0f64;
    let mut chosen = argmax_token;
    let mut chosen_logit = argmax_logit;
    for (idx, &val) in logits.iter().enumerate() {
        if !val.is_finite() || is_suppressed(idx, suppress_mask, suppress_blank, eot_token) {
            continue;
        }
        let scaled = ((val - max_logit) as f64) / temp;
        if scaled < LOG_CUTOFF {
            continue;
        }
        acc += scaled.exp();
        if acc >= target {
            chosen = idx as u32;
            chosen_logit = val;
            break;
        }
    }
    // Use the unscaled log-softmax score so higher/lower sampling temperatures do not
    // distort AVG_LOGPROB_THRESHOLD fallback decisions.
    let chosen_logprob = ((chosen_logit - max_logit) as f64 - log_norm_raw) as f32;
    TokenPick {
        token: chosen,
        logprob: chosen_logprob,
    }
}

/// Gzip compression ratio of decoded text; Whisper uses this to catch repetition loops.
pub(crate) fn compression_ratio(text: &str) -> f32 {
    if text.is_empty() {
        return 0.0;
    }
    let bytes = text.as_bytes();
    let mut encoder = flate2::write::GzEncoder::new(
        Vec::with_capacity(bytes.len() / 2 + 32),
        flate2::Compression::default(),
    );
    if encoder.write_all(bytes).is_err() {
        return 1.0;
    }
    let Ok(compressed) = encoder.finish() else {
        return 1.0;
    };
    bytes.len() as f32 / compressed.len().max(1) as f32
}

struct GenerationState {
    tokens: Vec<u32>,
    sum_logprob: f64,
    logprob_count: usize,
    repeat_count: usize,
    last_tok: Option<u32>,
    hit_repeat: bool,
}

impl GenerationState {
    fn new() -> Self {
        Self {
            tokens: Vec::new(),
            sum_logprob: 0.0,
            logprob_count: 0,
            repeat_count: 0,
            last_tok: None,
            hit_repeat: false,
        }
    }

    /// Records one selected token and returns `true` when decoding should stop.
    fn record(&mut self, pick: TokenPick, eot_token: u32) -> bool {
        self.sum_logprob += pick.logprob as f64;
        self.logprob_count += 1;
        if pick.token == eot_token {
            return true;
        }
        if self.last_tok == Some(pick.token) {
            self.repeat_count += 1;
            if self.repeat_count >= MAX_CONSECUTIVE_REPEAT {
                while self.tokens.last() == Some(&pick.token) {
                    self.tokens.pop();
                }
                self.tokens.push(pick.token);
                self.hit_repeat = true;
                return true;
            }
        } else {
            self.last_tok = Some(pick.token);
            self.repeat_count = 0;
        }
        self.tokens.push(pick.token);
        if has_short_ngram_repeat(&self.tokens) {
            trim_repeated_tail(&mut self.tokens);
            self.hit_repeat = true;
            return true;
        }
        false
    }

    fn into_attempt(self, no_speech_prob: f32) -> DecodeAttempt {
        let avg_logprob = if self.logprob_count > 0 {
            (self.sum_logprob / self.logprob_count as f64) as f32
        } else {
            0.0
        };
        DecodeAttempt {
            tokens: self.tokens,
            avg_logprob,
            no_speech_prob,
            hit_repeat: self.hit_repeat,
        }
    }
}

#[derive(Debug, Clone)]
struct DecodeAttempt {
    tokens: Vec<u32>,
    avg_logprob: f32,
    no_speech_prob: f32,
    hit_repeat: bool,
}

#[derive(Debug, Clone)]
struct DecodeOutcome {
    tokens: Vec<u32>,
    temperature: f32,
    avg_logprob: f32,
    compression_ratio: f32,
    no_speech_prob: f32,
}

impl DecodeOutcome {
    fn empty(temperature: f32) -> Self {
        Self {
            tokens: Vec::new(),
            temperature,
            avg_logprob: 0.0,
            compression_ratio: 0.0,
            no_speech_prob: 0.0,
        }
    }
}

/// Legacy full-sequence decoder loop: feeds all prompt + generated tokens each step.
/// Used when the KV-cache decoder model is unavailable; still tracks confidence so the
/// temperature fallback ladder can retry poor decodes.
#[allow(clippy::too_many_arguments)]
const WHISPER_MAX_TARGET_POSITIONS: usize = 448;

fn decode_full_attempt(
    decoder: &mut Session,
    enc_tensor: &ort::value::DynValue,
    prompt: &[i64],
    eot_token: u32,
    suppress_mask: &[bool],
    suppress_blank: bool,
    max_tokens: usize,
    no_speech_token: Option<u32>,
    sot_index: usize,
    temperature: f32,
    rng: &mut DecodeRng,
    cancel: Option<&AtomicBool>,
) -> Result<Option<DecodeAttempt>> {
    if prompt.is_empty() {
        anyhow::bail!("Whisper ONNX decoder prompt cannot be empty");
    }
    let mut tokens = prompt.to_vec();
    let pad_token = eot_token as i64;
    let mut fixed_len = ONNX_DECODER_FIXED_LEN
        .max(tokens.len() + 16)
        .next_power_of_two()
        .min(WHISPER_MAX_TARGET_POSITIONS);
    let mut padded_ids = vec![pad_token; fixed_len];
    let mut state = GenerationState::new();
    let mut no_speech_prob = 0.0f32;
    for step in 0..max_tokens {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Ok(None);
        }
        let real_len = tokens.len();
        if real_len >= WHISPER_MAX_TARGET_POSITIONS {
            break;
        }
        if real_len > fixed_len {
            fixed_len = (real_len + 16)
                .next_power_of_two()
                .min(WHISPER_MAX_TARGET_POSITIONS);
            padded_ids.resize(fixed_len, pad_token);
        }
        if let Some(dst) = padded_ids.get_mut(..real_len) {
            dst.copy_from_slice(&tokens);
        }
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
        let dec_out0 = dec_outputs
            .values()
            .next()
            .ok_or_else(|| anyhow::anyhow!("Whisper ONNX decoder returned no logits"))?;
        let (logits_shape, logits_data) = dec_out0
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("failed to extract decoder logits: {e}"))?;
        let vocab_size = *logits_shape.last().unwrap_or(&0) as usize;
        let position_offset = real_len.saturating_sub(1).saturating_mul(vocab_size);
        let Some(pos_slice) = logits_data.get(position_offset..position_offset + vocab_size) else {
            break;
        };
        if vocab_size == 0 {
            break;
        }
        if step == 0
            && let Some(tok) = no_speech_token
            && (tok as usize) < vocab_size
            && sot_index < real_len
        {
            let sot_offset = sot_index * vocab_size;
            if let Some(sot_slice) = logits_data.get(sot_offset..sot_offset + vocab_size) {
                no_speech_prob = token_probability(sot_slice, tok as usize);
            }
        }
        let pick = choose_token(
            pos_slice,
            eot_token,
            suppress_mask,
            suppress_blank && step == 0,
            temperature,
            rng,
        );
        if state.record(pick, eot_token) {
            break;
        }
        tokens.push(pick.token as i64);
    }
    Ok(Some(state.into_attempt(no_speech_prob)))
}

/// Prefills the decoder once with the prompt, selects the first token directly from the
/// borrowed logits slice (avoiding a 207 KB copy), captures the present KV-cache tensors,
/// and measures no-speech probability at the SOT position.
#[allow(clippy::too_many_arguments)]
fn prefill_decoder_kv(
    decoder: &mut Session,
    enc_tensor: &ort::value::DynValue,
    prompt: &[i64],
    eot_token: u32,
    suppress_mask: &[bool],
    suppress_blank: bool,
    no_speech_token: Option<u32>,
    sot_index: usize,
    temperature: f32,
    rng: &mut DecodeRng,
) -> Result<(TokenPick, f32, HashMap<String, DynValue>)> {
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
    let mut first_pick: Option<TokenPick> = None;
    let mut no_speech_prob = 0.0f32;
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
            if let Some(tok) = no_speech_token
                && (tok as usize) < vocab_size
                && sot_index < prompt_len
            {
                let sot_offset = sot_index * vocab_size;
                if let Some(sot_slice) = data.get(sot_offset..sot_offset + vocab_size) {
                    no_speech_prob = token_probability(sot_slice, tok as usize);
                }
            }
            let start = prompt_len.saturating_sub(1) * vocab_size;
            let Some(start_slice) = data.get(start..start + vocab_size) else {
                anyhow::bail!("Whisper ONNX prefill returned truncated logits");
            };
            first_pick = Some(choose_token(
                start_slice,
                eot_token,
                suppress_mask,
                suppress_blank,
                temperature,
                rng,
            ));
        } else if let Some(rest) = name.strip_prefix("present.") {
            kv.insert(format!("past_key_values.{rest}"), value);
        }
    }
    let Some(first_pick) = first_pick else {
        anyhow::bail!("Whisper ONNX prefill returned no logits");
    };
    if kv.is_empty() {
        anyhow::bail!("Whisper ONNX prefill returned no KV cache");
    }
    Ok((first_pick, no_speech_prob, kv))
}

/// Runs one token through the decoder-with-past model, updating the KV cache and
/// returning the next token together with its log-probability without copying logits.
#[allow(clippy::too_many_arguments)]
fn decoder_step_with_past(
    past_session: &mut Session,
    kv: &mut HashMap<String, DynValue>,
    token: u32,
    eot_token: u32,
    suppress_mask: &[bool],
    temperature: f32,
    rng: &mut DecodeRng,
) -> Result<TokenPick> {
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
    let mut next_pick: Option<TokenPick> = None;
    let mut updates: Vec<(String, DynValue)> = Vec::with_capacity(outputs.len());
    for (name, value) in outputs {
        if name == "logits" {
            let (shape, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("failed to extract cached logits: {e}"))?;
            let vocab_size = shape.last().copied().unwrap_or(0).max(0) as usize;
            let Some(start_slice) = (vocab_size > 0 && data.len() >= vocab_size)
                .then(|| data.get(data.len() - vocab_size..))
                .flatten()
            else {
                anyhow::bail!("Whisper ONNX cached decoder returned truncated logits");
            };
            next_pick = Some(choose_token(
                start_slice,
                eot_token,
                suppress_mask,
                false,
                temperature,
                rng,
            ));
        } else if let Some(rest) = name.strip_prefix("present.") {
            updates.push((format!("past_key_values.{rest}"), value));
        }
    }
    let Some(next_pick) = next_pick else {
        anyhow::bail!("Whisper ONNX cached decoder returned no logits");
    };
    for (k, v) in updates {
        kv.insert(k, v);
    }
    Ok(next_pick)
}

/// Prefills a merged Whisper decoder (`use_cache_branch = false`) once with the prompt,
/// passing empty `past_key_values.*` placeholders declared by the graph.
#[allow(clippy::too_many_arguments)]
fn prefill_merged_decoder_kv(
    decoder: &mut Session,
    enc_tensor: &ort::value::DynValue,
    prompt: &[i64],
    num_heads: usize,
    head_dim: usize,
    eot_token: u32,
    suppress_mask: &[bool],
    suppress_blank: bool,
    no_speech_token: Option<u32>,
    sot_index: usize,
    temperature: f32,
    rng: &mut DecodeRng,
) -> Result<(TokenPick, f32, HashMap<String, DynValue>)> {
    if prompt.is_empty() {
        anyhow::bail!("Whisper ONNX merged prefill requires at least one token");
    }
    let prompt_len = prompt.len();
    let past_names: Vec<String> = decoder
        .inputs()
        .iter()
        .map(|i| i.name().to_owned())
        .filter(|n| n.starts_with("past_key_values."))
        .collect();
    let ids_tensor = ort::value::TensorRef::from_array_view(([1usize, prompt_len], prompt))
        .map_err(|e| anyhow::anyhow!("failed to build merged prefill input_ids: {e}"))?;
    let use_cache = ort::value::Tensor::from_array(([1usize], vec![false]))
        .map_err(|e| anyhow::anyhow!("failed to build use_cache_branch tensor: {e}"))?;

    let mut inputs: Vec<(String, SessionInputValue)> = Vec::with_capacity(past_names.len() + 3);
    inputs.push(("input_ids".to_owned(), SessionInputValue::from(ids_tensor)));
    inputs.push((
        "encoder_hidden_states".to_owned(),
        SessionInputValue::from(enc_tensor),
    ));
    inputs.push((
        "use_cache_branch".to_owned(),
        SessionInputValue::from(use_cache),
    ));
    for name in &past_names {
        let empty_kv = ort::value::Tensor::from_array((
            [1usize, num_heads.max(1), 0usize, head_dim.max(1)],
            Vec::<f32>::new(),
        ))
        .map_err(|e| anyhow::anyhow!("failed to build empty KV placeholder {name}: {e}"))?;
        inputs.push((name.clone(), SessionInputValue::from(empty_kv)));
    }

    let outputs = decoder
        .run(inputs)
        .map_err(|e| anyhow::anyhow!("Whisper ONNX merged prefill failed: {e}"))?;
    let mut kv: HashMap<String, DynValue> = HashMap::new();
    let mut first_pick: Option<TokenPick> = None;
    let mut no_speech_prob = 0.0f32;
    for (name, value) in outputs {
        if name == "logits" {
            let (shape, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("failed to extract merged prefill logits: {e}"))?;
            let vocab_size = shape.last().copied().unwrap_or(0).max(0) as usize;
            if vocab_size == 0 || data.len() < prompt_len.saturating_mul(vocab_size) {
                anyhow::bail!("Whisper ONNX merged prefill returned truncated logits");
            }
            if let Some(tok) = no_speech_token
                && (tok as usize) < vocab_size
                && sot_index < prompt_len
            {
                let sot_offset = sot_index * vocab_size;
                if let Some(sot_slice) = data.get(sot_offset..sot_offset + vocab_size) {
                    no_speech_prob = token_probability(sot_slice, tok as usize);
                }
            }
            let start = prompt_len.saturating_sub(1) * vocab_size;
            let Some(start_slice) = data.get(start..start + vocab_size) else {
                anyhow::bail!("Whisper ONNX merged prefill returned truncated logits");
            };
            first_pick = Some(choose_token(
                start_slice,
                eot_token,
                suppress_mask,
                suppress_blank,
                temperature,
                rng,
            ));
        } else if let Some(rest) = name.strip_prefix("present.") {
            kv.insert(format!("past_key_values.{rest}"), value);
        }
    }
    let Some(first_pick) = first_pick else {
        anyhow::bail!("Whisper ONNX merged prefill returned no logits");
    };
    if kv.is_empty() {
        anyhow::bail!("Whisper ONNX merged prefill returned no KV cache");
    }
    Ok((first_pick, no_speech_prob, kv))
}

/// Runs one cached token step on a merged Whisper decoder (`use_cache_branch = true`),
/// keeping prefilled encoder KV entries whenever the graph returns a 0-length tensor.
#[allow(clippy::too_many_arguments)]
fn merged_decoder_step_with_past(
    decoder: &mut Session,
    enc_tensor: &ort::value::DynValue,
    kv: &mut HashMap<String, DynValue>,
    token: u32,
    eot_token: u32,
    suppress_mask: &[bool],
    temperature: f32,
    rng: &mut DecodeRng,
) -> Result<TokenPick> {
    let needs_encoder_hidden = decoder
        .inputs()
        .iter()
        .any(|i| i.name() == "encoder_hidden_states");
    let only = [token as i64];
    let ids_tensor = ort::value::TensorRef::from_array_view(([1usize, 1], only.as_slice()))
        .map_err(|e| anyhow::anyhow!("failed to build merged cached input_ids: {e}"))?;
    let use_cache = ort::value::Tensor::from_array(([1usize], vec![true]))
        .map_err(|e| anyhow::anyhow!("failed to build use_cache_branch tensor: {e}"))?;

    let mut inputs: Vec<(String, SessionInputValue)> = Vec::with_capacity(kv.len() + 3);
    inputs.push(("input_ids".to_owned(), SessionInputValue::from(ids_tensor)));
    if needs_encoder_hidden {
        inputs.push((
            "encoder_hidden_states".to_owned(),
            SessionInputValue::from(enc_tensor),
        ));
    }
    inputs.push((
        "use_cache_branch".to_owned(),
        SessionInputValue::from(use_cache),
    ));
    for (name, value) in kv.iter() {
        inputs.push((name.clone(), SessionInputValue::from(value)));
    }
    let outputs = decoder
        .run(inputs)
        .map_err(|e| anyhow::anyhow!("Whisper ONNX merged cached step failed: {e}"))?;
    let mut next_pick: Option<TokenPick> = None;
    let mut updates: Vec<(String, DynValue)> = Vec::with_capacity(outputs.len());
    for (name, value) in outputs {
        if name == "logits" {
            let (shape, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("failed to extract merged cached logits: {e}"))?;
            let vocab_size = shape.last().copied().unwrap_or(0).max(0) as usize;
            let Some(start_slice) = (vocab_size > 0 && data.len() >= vocab_size)
                .then(|| data.get(data.len() - vocab_size..))
                .flatten()
            else {
                anyhow::bail!("Whisper ONNX merged cached decoder returned truncated logits");
            };
            next_pick = Some(choose_token(
                start_slice,
                eot_token,
                suppress_mask,
                false,
                temperature,
                rng,
            ));
        } else if let Some(rest) = name.strip_prefix("present.") {
            let non_empty = value
                .try_extract_tensor::<f32>()
                .map(|(shape, _)| !shape.contains(&0))
                .unwrap_or(true);
            if non_empty {
                updates.push((format!("past_key_values.{rest}"), value));
            }
        }
    }
    let Some(next_pick) = next_pick else {
        anyhow::bail!("Whisper ONNX merged cached decoder returned no logits");
    };
    for (k, v) in updates {
        kv.insert(k, v);
    }
    Ok(next_pick)
}

/// One KV-cached decode attempt on a merged single-file Whisper decoder.
#[allow(clippy::too_many_arguments)]
fn decode_merged_cached_attempt(
    decoder: &mut Session,
    enc_tensor: &ort::value::DynValue,
    prompt: &[i64],
    num_heads: usize,
    head_dim: usize,
    eot_token: u32,
    suppress_mask: &[bool],
    suppress_blank: bool,
    max_tokens: usize,
    no_speech_token: Option<u32>,
    sot_index: usize,
    temperature: f32,
    rng: &mut DecodeRng,
    cancel: Option<&AtomicBool>,
) -> Result<Option<DecodeAttempt>> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Ok(None);
    }
    let (mut pick, no_speech_prob, mut kv) = prefill_merged_decoder_kv(
        decoder,
        enc_tensor,
        prompt,
        num_heads,
        head_dim,
        eot_token,
        suppress_mask,
        suppress_blank,
        no_speech_token,
        sot_index,
        temperature,
        rng,
    )?;
    let mut state = GenerationState::new();
    for step in 0..max_tokens {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Ok(None);
        }
        if state.record(pick, eot_token) {
            break;
        }
        if step + 1 >= max_tokens {
            break;
        }
        pick = merged_decoder_step_with_past(
            decoder,
            enc_tensor,
            &mut kv,
            pick.token,
            eot_token,
            suppress_mask,
            temperature,
            rng,
        )?;
    }
    Ok(Some(state.into_attempt(no_speech_prob)))
}

/// One KV-cached decode attempt at a fixed temperature.
#[allow(clippy::too_many_arguments)]
fn decode_cached_attempt(
    decoder: &mut Session,
    past_session: &mut Session,
    enc_tensor: &ort::value::DynValue,
    prompt: &[i64],
    eot_token: u32,
    suppress_mask: &[bool],
    suppress_blank: bool,
    max_tokens: usize,
    no_speech_token: Option<u32>,
    sot_index: usize,
    temperature: f32,
    rng: &mut DecodeRng,
    cancel: Option<&AtomicBool>,
) -> Result<Option<DecodeAttempt>> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Ok(None);
    }
    let (mut pick, no_speech_prob, mut kv) = prefill_decoder_kv(
        decoder,
        enc_tensor,
        prompt,
        eot_token,
        suppress_mask,
        suppress_blank,
        no_speech_token,
        sot_index,
        temperature,
        rng,
    )?;
    let mut state = GenerationState::new();
    for step in 0..max_tokens {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Ok(None);
        }
        if state.record(pick, eot_token) {
            break;
        }
        if step + 1 >= max_tokens {
            break;
        }
        pick = decoder_step_with_past(
            past_session,
            &mut kv,
            pick.token,
            eot_token,
            suppress_mask,
            temperature,
            rng,
        )?;
    }
    Ok(Some(state.into_attempt(no_speech_prob)))
}

/// Decodes greedily first, then retries at increasing temperatures when the result looks
/// repetitive (compression ratio), low-confidence (average log-probability), or silent
/// (no-speech probability). Reuses one session/KV cache at a time so peak RAM stays flat.
#[allow(clippy::too_many_arguments)]
fn decode_with_fallback(
    decoder: &mut Session,
    mut decoder_past: Option<&mut Session>,
    decoder_is_merged: bool,
    num_heads: usize,
    head_dim: usize,
    enc_tensor: &ort::value::DynValue,
    prompt: &[i64],
    eot_token: u32,
    suppress_mask: &[bool],
    suppress_blank: bool,
    max_tokens: usize,
    temperatures: &[f32],
    no_speech_token: Option<u32>,
    sot_index: usize,
    tokenizer: &Tokenizer,
    cancel: Option<&AtomicBool>,
) -> Result<DecodeOutcome> {
    let mut use_cached = decoder_is_merged || decoder_past.is_some();
    let mut rng = decode_rng_from_prompt(prompt);
    let mut best_outcome: Option<(u8, f32, DecodeOutcome)> = None;
    for &temperature in temperatures {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Ok(DecodeOutcome::empty(temperature));
        }
        let attempt = if use_cached && decoder_is_merged {
            decode_merged_cached_attempt(
                decoder,
                enc_tensor,
                prompt,
                num_heads,
                head_dim,
                eot_token,
                suppress_mask,
                suppress_blank,
                max_tokens,
                no_speech_token,
                sot_index,
                temperature,
                &mut rng,
                cancel,
            )?
        } else if use_cached {
            if let Some(past) = decoder_past.as_deref_mut() {
                match decode_cached_attempt(
                    decoder,
                    past,
                    enc_tensor,
                    prompt,
                    eot_token,
                    suppress_mask,
                    suppress_blank,
                    max_tokens,
                    no_speech_token,
                    sot_index,
                    temperature,
                    &mut rng,
                    cancel,
                ) {
                    Ok(attempt) => attempt,
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            "Whisper KV-cache decode failed; falling back to full-sequence decode"
                        );
                        use_cached = false;
                        decode_full_attempt(
                            decoder,
                            enc_tensor,
                            prompt,
                            eot_token,
                            suppress_mask,
                            suppress_blank,
                            max_tokens,
                            no_speech_token,
                            sot_index,
                            temperature,
                            &mut rng,
                            cancel,
                        )?
                    }
                }
            } else {
                decode_full_attempt(
                    decoder,
                    enc_tensor,
                    prompt,
                    eot_token,
                    suppress_mask,
                    suppress_blank,
                    max_tokens,
                    no_speech_token,
                    sot_index,
                    temperature,
                    &mut rng,
                    cancel,
                )?
            }
        } else {
            decode_full_attempt(
                decoder,
                enc_tensor,
                prompt,
                eot_token,
                suppress_mask,
                suppress_blank,
                max_tokens,
                no_speech_token,
                sot_index,
                temperature,
                &mut rng,
                cancel,
            )?
        };
        let Some(attempt) = attempt else {
            return Ok(DecodeOutcome::empty(temperature));
        };
        let decoded_text = tokenizer
            .decode(&attempt.tokens, true)
            .unwrap_or_default();
        let ratio = compression_ratio(&decoded_text);
        let hit_repeat = attempt.hit_repeat;
        let outcome = DecodeOutcome {
            tokens: attempt.tokens,
            temperature,
            avg_logprob: attempt.avg_logprob,
            compression_ratio: ratio,
            no_speech_prob: attempt.no_speech_prob,
        };
        let silent = outcome.no_speech_prob > NO_SPEECH_THRESHOLD
            && outcome.avg_logprob < AVG_LOGPROB_THRESHOLD;
        tracing::debug!(
            temperature,
            avg_logprob = outcome.avg_logprob,
            compression_ratio = outcome.compression_ratio,
            no_speech_prob = outcome.no_speech_prob,
            tokens = outcome.tokens.len(),
            hit_repeat,
            "whisper decode attempt"
        );
        if silent {
            return Ok(DecodeOutcome {
                tokens: Vec::new(),
                ..outcome
            });
        }
        let clean_repetition =
            !hit_repeat && outcome.compression_ratio <= COMPRESSION_RATIO_THRESHOLD;
        let needs_fallback =
            !clean_repetition || outcome.avg_logprob < AVG_LOGPROB_THRESHOLD;
        if !needs_fallback {
            return Ok(outcome);
        }
        let score = (u8::from(clean_repetition), outcome.avg_logprob);
        let replace = match &best_outcome {
            Some((best_clean, best_lp, _)) => {
                score.0 > *best_clean || (score.0 == *best_clean && score.1 > *best_lp)
            }
            None => true,
        };
        if replace {
            best_outcome = Some((score.0, score.1, outcome));
        }
    }
    Ok(best_outcome
        .map(|(_, _, outcome)| outcome)
        .unwrap_or_else(|| DecodeOutcome::empty(1.0)))
}

enum WhisperBackend {
    Onnx {
        encoder: Session,
        decoder: Session,
        /// Optional decoder-with-past ONNX session for split KV-cached generation.
        decoder_past: Option<Session>,
        /// True when `decoder` is a single merged KV-cache graph (`use_cache_branch` input).
        decoder_is_merged: bool,
        encoder_device: ExecutionDevice,
        decoder_device: ExecutionDevice,
        suppress_mask: Vec<bool>,
    },
    ParakeetTdt {
        preprocessor: Session,
        encoder: Session,
        decoder_joint: Session,
        targets_are_i64: bool,
        target_len_is_i64: bool,
        vocab: Vec<String>,
        blank_idx: usize,
        encoder_hidden_size: usize,
        decoder_layers: usize,
        decoder_hidden_size: usize,
        max_tokens_per_step: usize,
        device: ExecutionDevice,
    },
}

/// Returns the CPU intra-op thread count for Whisper ONNX sessions. Whisper's
/// matmuls scale with all available logical cores (8 logical cores measured ~20%
/// faster end-to-end than 4), capped at 8 to avoid thread-pool contention on
/// high-core machines.
fn optimal_cpu_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4)
}

/// Returns the ordered device fallback chain for the model's ONNX paths.
/// INT8 quantized models always run on CPU (native INT8 kernels, and ORT 1.28's DirectML
/// graph optimizer can access-violate on quantized Whisper graphs). Non-quantized
/// FP32/FP16 models try DirectML GPU with CPU fallback.
pub(crate) fn select_compute_devices(model_paths: &[&Path]) -> Vec<ExecutionDevice> {
    if model_paths.iter().any(|path| is_quantized_int8_model(path)) {
        vec![ExecutionDevice::Cpu]
    } else {
        vec![ExecutionDevice::DirectMlGpu, ExecutionDevice::Cpu]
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
    let merged_decoder = pick(&[
        "decoder_model_merged_quantized.onnx",
        "decoder_model_merged_int8.onnx",
        "decoder_model_merged_fp16.onnx",
        "decoder_model_merged.onnx",
    ]);
    if merged_decoder.is_some() {
        return (encoder, merged_decoder, None);
    }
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

/// Resolves NVIDIA Parakeet TDT ONNX files (`nemo128.onnx`, encoder, decoder_joint)
/// in `onnx_dir`, preferring INT8 quantized weights to keep RAM usage low.
pub fn resolve_parakeet_onnx_paths(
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
    let preprocessor = pick(&["nemo128.onnx", "nemo80.onnx"]);
    let encoder = pick(&[
        "encoder-model.int8.onnx",
        "encoder-model.fp16.onnx",
        "encoder-model.onnx",
        "encoder_model_quantized.onnx",
        "encoder_model.onnx",
    ]);
    let decoder_joint = pick(&[
        "decoder_joint-model.int8.onnx",
        "decoder_joint-model.fp16.onnx",
        "decoder_joint-model.onnx",
        "decoder_joint_model_quantized.onnx",
        "decoder_joint_model.onnx",
    ]);
    (preprocessor, encoder, decoder_joint)
}

pub struct WhisperStt {
    arch: SttArch,
    backend: WhisperBackend,
    tokenizer: Option<Tokenizer>,
    config: Config,
    mel_filters: Vec<f32>,
    sot_token: u32,
    eot_token: u32,
    transcribe_token: u32,
    no_timestamps_token: u32,
    no_speech_token: Option<u32>,
    language_token: Option<u32>,
    prompt_enabled: bool,
    prompt_tokens: Vec<u32>,
}

impl WhisperStt {
    /// Loads Parakeet TDT, Moonshine v2, or Whisper using automatic hardware selection:
    /// INT8 quantized models run on CPU, while non-quantized FP32/FP16 models try DirectML
    /// GPU with CPU fallback.
    pub fn load(model_dir: &Path, language: &str) -> Result<Self> {
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .with_context(|| format!("failed to read {}", config_path.display()))?;
        let config: Config = serde_json::from_str(&config_str)
            .with_context(|| format!("failed to parse {}", config_path.display()))?;

        let model_type_lower = config.model_type.to_ascii_lowercase();
        let arch = if model_type_lower.starts_with("nemo-conformer-tdt") {
            SttArch::ParakeetTdt
        } else if model_type_lower.starts_with("moonshine") {
            SttArch::Moonshine
        } else {
            SttArch::Whisper
        };

        if arch == SttArch::ParakeetTdt {
            let vocab_path = model_dir.join("vocab.txt");
            let vocab_text = std::fs::read_to_string(&vocab_path)
                .with_context(|| format!("failed to read {}", vocab_path.display()))?;
            let (vocab, blank_idx) = parse_parakeet_vocab(&vocab_text)?;
            let onnx_dir = model_dir.join("onnx");
            let (Some(pre_path), Some(enc_path), Some(dec_path)) =
                resolve_parakeet_onnx_paths(&onnx_dir)
            else {
                anyhow::bail!(
                    "Parakeet TDT ONNX files not found in {}",
                    onnx_dir.display()
                );
            };
            let preprocessor = crate::ort_env::build_cpu_session(&pre_path, Some(2))
                .with_context(|| {
                    format!("failed to load Parakeet preprocessor {}", pre_path.display())
                })?;
            let encoder = crate::ort_env::build_cpu_session(&enc_path, Some(optimal_cpu_threads()))
                .with_context(|| {
                    format!("failed to load Parakeet encoder {}", enc_path.display())
                })?;
            let decoder_joint = crate::ort_env::build_cpu_session(&dec_path, Some(2))
                .with_context(|| {
                    format!(
                        "failed to load Parakeet decoder_joint {}",
                        dec_path.display()
                    )
                })?;
            let targets_are_i64 = decoder_joint
                .inputs()
                .iter()
                .find(|i| i.name() == "targets")
                .is_some_and(|i| {
                    matches!(
                        i.dtype(),
                        ort::value::ValueType::Tensor {
                            ty: ort::value::TensorElementType::Int64,
                            ..
                        }
                    )
                });
            let target_len_is_i64 = decoder_joint
                .inputs()
                .iter()
                .find(|i| i.name() == "target_length")
                .is_some_and(|i| {
                    matches!(
                        i.dtype(),
                        ort::value::ValueType::Tensor {
                            ty: ort::value::TensorElementType::Int64,
                            ..
                        }
                    )
                });
            let encoder_hidden_size = if config.encoder_hidden_size > 0 {
                config.encoder_hidden_size
            } else {
                1024
            };
            let decoder_layers = if config.decoder_layers > 0 {
                config.decoder_layers
            } else {
                2
            };
            let decoder_hidden_size = if config.decoder_hidden_size > 0 {
                config.decoder_hidden_size
            } else {
                640
            };
            let max_tokens_per_step = if config.max_tokens_per_step > 0 {
                config.max_tokens_per_step
            } else {
                10
            };
            let stt = Self {
                arch,
                backend: WhisperBackend::ParakeetTdt {
                    preprocessor,
                    encoder,
                    decoder_joint,
                    targets_are_i64,
                    target_len_is_i64,
                    vocab,
                    blank_idx,
                    encoder_hidden_size,
                    decoder_layers,
                    decoder_hidden_size,
                    max_tokens_per_step,
                    device: ExecutionDevice::Cpu,
                },
                tokenizer: None,
                config,
                mel_filters: Vec::new(),
                sot_token: 0,
                eot_token: 0,
                transcribe_token: 0,
                no_timestamps_token: 0,
                no_speech_token: None,
                language_token: None,
                prompt_enabled: false,
                prompt_tokens: Vec::new(),
            };
            tracing::info!(
                dir = %model_dir.display(),
                arch = ?stt.arch,
                device = %stt.active_device_summary(),
                "loaded Parakeet TDT ONNX STT model"
            );
            return Ok(stt);
        }

        let tokenizer_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("failed to load STT tokenizer: {e}"))?;

        let (
            mel_filters,
            sot_token,
            eot_token,
            transcribe_token,
            no_timestamps_token,
            no_speech_token,
            language_token,
            prompt_enabled,
        ) = if arch == SttArch::Moonshine {
            let sot = config
                .decoder_start_token_id
                .or(config.bos_token_id)
                .unwrap_or(1);
            let eot = config.eos_token_id.unwrap_or(2);
            (Vec::new(), sot, eot, sot, sot, None, None, false)
        } else {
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
            // Hugging Face's converted Whisper tokenizers label the no-speech token
            // `<|nocaptions|>` for English-only models and `<|nospeech|>` for multilingual ones.
            let no_speech_token = tokenizer
                .token_to_id("<|nospeech|>")
                .or_else(|| tokenizer.token_to_id("<|nocaptions|>"));

            let norm_lang = {
                let lowered = language.trim().to_ascii_lowercase();
                let base = lowered.split(['-', '_']).next().unwrap_or("");
                match base {
                    "english" => "en".to_owned(),
                    other => other.to_owned(),
                }
            };
            let language_token = if config.vocab_size >= 51865 && !norm_lang.is_empty() {
                tokenizer.token_to_id(&format!("<|{norm_lang}|>"))
            } else {
                None
            };
            let prompt_enabled = norm_lang.starts_with("en");
            (
                mel_filters,
                sot_token,
                eot_token,
                transcribe_token,
                no_timestamps_token,
                no_speech_token,
                language_token,
                prompt_enabled,
            )
        };
        let prompt_tokens = Vec::new();

        // Prefer quantized ONNX variants to keep RAM usage low while falling back to FP32.
        let onnx_dir = model_dir.join("onnx");
        let (encoder_path, decoder_path, decoder_past_path) =
            resolve_whisper_onnx_paths(&onnx_dir);

        let backend = if let (Some(encoder_path), Some(decoder_path)) =
            (encoder_path.as_deref(), decoder_path.as_deref())
        {
            match Self::load_onnx_backend(
                arch,
                &config,
                &tokenizer,
                &onnx_dir,
                encoder_path,
                decoder_path,
                decoder_past_path.as_deref(),
                sot_token,
                eot_token,
                transcribe_token,
                no_timestamps_token,
            ) {
                Ok(onnx_backend) => onnx_backend,
                Err(err) => {
                    return Err(err.context(format!(
                        "ONNX STT load failed in {}",
                        model_dir.display()
                    )));
                }
            }
        } else {
            anyhow::bail!(
                "STT ONNX files not found in {}",
                model_dir.display()
            );
        };

        let stt = Self {
            arch,
            backend,
            tokenizer: Some(tokenizer),
            config,
            mel_filters,
            sot_token,
            eot_token,
            transcribe_token,
            no_timestamps_token,
            no_speech_token,
            language_token,
            prompt_enabled,
            prompt_tokens,
        };

        tracing::info!(
            dir = %model_dir.display(),
            arch = ?stt.arch,
            device = %stt.active_device_summary(),
            mel_bins = stt.config.num_mel_bins,
            multilingual = stt.language_token.is_some(),
            "loaded local ONNX STT model"
        );

        Ok(stt)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_onnx_backend(
        arch: SttArch,
        config: &Config,
        tokenizer: &Tokenizer,
        _onnx_dir: &Path,
        encoder_path: &Path,
        decoder_path: &Path,
        decoder_past_path: Option<&Path>,
        sot_token: u32,
        eot_token: u32,
        transcribe_token: u32,
        no_timestamps_token: u32,
    ) -> Result<WhisperBackend> {
        let mut lib_suppress_mask = vec![false; config.vocab_size];
        if arch == SttArch::Whisper {
            for &tok in &config.suppress_tokens {
                if let Some(slot) = lib_suppress_mask.get_mut(tok as usize) {
                    *slot = true;
                }
            }
            // Fallback when config.json omits suppress_tokens (common for HuggingFace repos):
            // suppress non-speech bracket/symbol tokens Whisper hallucinates on noise.
            if config.suppress_tokens.is_empty() {
                for sym in [
                    "[", "]", "(", ")", "\u{266a}", "\u{266b}", "*", "#", "~", "^", "|", "_", "\\",
                ] {
                    if let Ok(enc) = tokenizer.encode(sym, false) {
                        let ids = enc.get_ids();
                        if let Some(&id0) = ids.first()
                            && ids.len() == 1
                            && let Some(slot) = lib_suppress_mask.get_mut(id0 as usize)
                        {
                            *slot = true;
                        }
                    }
                }
            }
            for tok in [sot_token, transcribe_token, no_timestamps_token] {
                if let Some(slot) = lib_suppress_mask.get_mut(tok as usize) {
                    *slot = true;
                }
            }
            // Suppress all Whisper special/control/timestamp tokens after eot_token so they
            // can never leak into decoded text even when config.json omits suppress_tokens.
            for slot in lib_suppress_mask.iter_mut().skip(eot_token as usize + 1) {
                *slot = true;
            }
            if let Some(slot) = lib_suppress_mask.get_mut(eot_token as usize) {
                *slot = false;
            }
        }

        let cpu_threads = optimal_cpu_threads();
        let model_paths: Vec<&Path> = [Some(encoder_path), Some(decoder_path), decoder_past_path]
            .into_iter()
            .flatten()
            .collect();
        let mut last_err: Option<anyhow::Error> = None;
        for device in select_compute_devices(&model_paths) {
            let loaded: Result<(Session, ExecutionDevice, Session, ExecutionDevice)> = match device {
                ExecutionDevice::DirectMlGpu => {
                    match build_gpu_session(encoder_path) {
                        Ok((encoder, encoder_device)) => match build_gpu_session(decoder_path) {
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
                    let enc_res = if arch == SttArch::Moonshine {
                        build_cpu_session(encoder_path, Some(cpu_threads))
                    } else {
                        build_whisper_encoder_cpu_session(encoder_path, Some(cpu_threads))
                    };
                    match enc_res {
                        Ok(encoder) => match build_cpu_session(decoder_path, Some(cpu_threads)) {
                            Ok(decoder) => Ok((
                                encoder,
                                ExecutionDevice::Cpu,
                                decoder,
                                ExecutionDevice::Cpu,
                            )),
                            Err(err) => {
                                Err(err.context("failed to load ONNX STT decoder on CPU"))
                            }
                        },
                        Err(err) => Err(err.context("failed to load ONNX STT encoder on CPU")),
                    }
                }
            };

            match loaded {
                Ok((encoder, encoder_device, decoder, decoder_device)) => {
                    let decoder_is_merged = decoder
                        .inputs()
                        .iter()
                        .any(|i| i.name() == "use_cache_branch");
                    let decoder_past = if decoder_is_merged {
                        None
                    } else {
                        decoder_past_path.and_then(|path| {
                            let loaded = match decoder_device {
                                ExecutionDevice::DirectMlGpu => build_gpu_session(path),
                                ExecutionDevice::Cpu => build_cpu_session(path, Some(cpu_threads))
                                    .map(|s| (s, ExecutionDevice::Cpu)),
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
                        })
                    };
                    tracing::info!(
                        encoder = %encoder_device.label(),
                        decoder = %decoder_device.label(),
                        kv_cache = decoder_is_merged || decoder_past.is_some(),
                        merged_decoder = decoder_is_merged,
                        "selected Whisper ONNX execution devices"
                    );
                    return Ok(WhisperBackend::Onnx {
                        encoder,
                        decoder,
                        decoder_past,
                        decoder_is_merged,
                        encoder_device,
                        decoder_device,
                        suppress_mask: lib_suppress_mask,
                    });
                }
                Err(err) => {
                    tracing::warn!(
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

    /// Rebuilds the decoder context prompt with user-defined vocabulary terms (apps,
    /// contacts, projects) without reloading the Whisper weights.
    pub fn set_custom_vocabulary(&mut self, vocabulary: &[String]) {
        if !self.prompt_enabled {
            self.prompt_tokens.clear();
            return;
        }
        let text = build_prompt_text(vocabulary);
        if text.is_empty() {
            self.prompt_tokens.clear();
            return;
        }
        let Some(tokenizer) = self.tokenizer.as_ref() else {
            self.prompt_tokens.clear();
            return;
        };
        let mut tokens = build_decoder_prompt_tokens(tokenizer, &text);
        tokens.truncate(MAX_PROMPT_TOKENS);
        self.prompt_tokens = tokens;
    }

    /// Returns a human-readable description of the active execution provider(s).
    pub fn active_device_summary(&self) -> String {
        let prefix = match self.arch {
            SttArch::ParakeetTdt => "Parakeet TDT ONNX",
            SttArch::Moonshine => "Moonshine ONNX",
            SttArch::Whisper => "ONNX",
        };
        match &self.backend {
            WhisperBackend::Onnx {
                encoder_device,
                decoder_device,
                decoder_past,
                decoder_is_merged,
                ..
            } => format!(
                "{prefix} [encoder: {}, decoder: {}{}]",
                encoder_device.label(),
                decoder_device.label(),
                if *decoder_is_merged {
                    " + KV cache (merged)"
                } else if decoder_past.is_some() {
                    " + KV cache"
                } else {
                    ""
                }
            ),
            WhisperBackend::ParakeetTdt { device, .. } => {
                format!("{prefix} [{}]", device.label())
            }
        }
    }

    /// Precompiles/warms the ONNX encoder and decoder shapes so the first real
    /// transcription does not pay compile/allocation latency on the NPU/GPU.
    pub fn warm_up(&mut self) {
        let arch = self.arch;
        let n_mels = self.config.num_mel_bins;
        let (num_heads, head_dim) = if arch == SttArch::Moonshine {
            let q_heads = self
                .config
                .decoder_attention_heads
                .max(self.config.num_attention_heads)
                .max(1);
            let kv_heads = if self.config.decoder_num_key_value_heads > 0 {
                self.config.decoder_num_key_value_heads
            } else {
                q_heads
            };
            let hd = if self.config.head_dim > 0 {
                self.config.head_dim
            } else {
                (self.config.hidden_size.max(self.config.d_model) / q_heads).max(1)
            };
            (kv_heads, hd)
        } else {
            let nh = self.config.decoder_attention_heads.max(1);
            let hd = (self.config.hidden_size.max(self.config.d_model) / nh).max(1);
            (nh, hd)
        };
        let sot = self.sot_token;
        let eot = self.eot_token;
        let prefill_len =
            self.prompt_tokens.len() + 2 + if self.language_token.is_some() { 2 } else { 0 };
        let fixed_len = ONNX_DECODER_FIXED_LEN.max(self.prompt_tokens.len() + 16).next_power_of_two();
        if matches!(self.backend, WhisperBackend::ParakeetTdt { .. }) {
            let started = std::time::Instant::now();
            let silent: Vec<f32> = (0..8_000).map(|i| (i as f32 * 0.1).sin() * 0.02).collect();
            if self.transcribe_cancellable(&silent, None).is_ok() {
                tracing::info!(
                    elapsed_ms = started.elapsed().as_millis(),
                    "warmed up Parakeet TDT ONNX sessions"
                );
            }
            return;
        }
        let WhisperBackend::Onnx {
            encoder,
            decoder,
            decoder_past,
            decoder_is_merged,
            suppress_mask,
            ..
        } = &mut self.backend
        else {
            return;
        };
        let started = std::time::Instant::now();
        if arch == SttArch::Moonshine {
            let pcm = vec![0.0f32; 16_000];
            let Ok(audio_tensor) = ort::value::Tensor::from_array(([1usize, 16_000usize], pcm))
            else {
                return;
            };
            let needs_mask = encoder
                .inputs()
                .iter()
                .any(|i| i.name() == "attention_mask");
            let mut enc_inputs: Vec<(String, SessionInputValue)> = Vec::with_capacity(2);
            enc_inputs.push((
                "input_values".to_owned(),
                SessionInputValue::from(audio_tensor),
            ));
            if needs_mask {
                let mask = vec![1i64; 16_000];
                let Ok(mask_tensor) =
                    ort::value::Tensor::from_array(([1usize, 16_000usize], mask))
                else {
                    return;
                };
                enc_inputs.push((
                    "attention_mask".to_owned(),
                    SessionInputValue::from(mask_tensor),
                ));
            }
            let Ok(enc_outputs) = encoder.run(enc_inputs) else {
                return;
            };
            let Some(enc_tensor) = enc_outputs.into_iter().next().map(|(_, v)| v) else {
                return;
            };
            if *decoder_is_merged {
                let ids = vec![sot as i64];
                let mut rng = DecodeRng::new(1);
                if let Ok((_pick, _ns, mut kv)) = prefill_merged_decoder_kv(
                    decoder,
                    &enc_tensor,
                    &ids,
                    num_heads,
                    head_dim,
                    eot,
                    suppress_mask,
                    false,
                    None,
                    0,
                    0.0,
                    &mut rng,
                ) {
                    let _ = merged_decoder_step_with_past(
                        decoder,
                        &enc_tensor,
                        &mut kv,
                        sot,
                        eot,
                        suppress_mask,
                        0.0,
                        &mut rng,
                    );
                    tracing::info!(
                        warm_up_ms = started.elapsed().as_millis(),
                        "warmed up Moonshine v2 ONNX encoder/merged KV-cache decoder"
                    );
                }
            }
            return;
        }
        let mel = vec![0.0f32; n_mels * ENCODER_FRAMES];
        let Ok(mel_tensor) =
            ort::value::Tensor::from_array(([1usize, n_mels, ENCODER_FRAMES], mel))
        else {
            return;
        };
        let Ok(enc_outputs) = encoder.run(ort::inputs!["input_features" => mel_tensor]) else {
            return;
        };
        let Some(enc_tensor) = enc_outputs.into_iter().next().map(|(_, v)| v) else {
            return;
        };
        if *decoder_is_merged {
            let ids = vec![eot as i64; prefill_len.max(1)];
            let mut rng = DecodeRng::new(1);
            match prefill_merged_decoder_kv(
                decoder,
                &enc_tensor,
                &ids,
                num_heads,
                head_dim,
                eot,
                suppress_mask,
                true,
                None,
                0,
                0.0,
                &mut rng,
            ) {
                Ok((_pick, _no_speech, mut kv)) => match merged_decoder_step_with_past(
                    decoder,
                    &enc_tensor,
                    &mut kv,
                    eot,
                    eot,
                    suppress_mask,
                    0.0,
                    &mut rng,
                ) {
                    Ok(_) => tracing::info!(
                        warm_up_ms = started.elapsed().as_millis(),
                        prefill_len,
                        "warmed up Whisper ONNX encoder/merged KV-cache decoder shapes"
                    ),
                    Err(err) => {
                        tracing::warn!(error = %err, "Whisper ONNX merged KV-cache warm-up step failed")
                    }
                },
                Err(err) => {
                    tracing::warn!(error = %err, "Whisper ONNX merged KV-cache prefill warm-up failed")
                }
            }
            return;
        }
        if let Some(past_session) = decoder_past.as_mut() {
            let ids = vec![eot as i64; prefill_len.max(1)];
            let mut rng = DecodeRng::new(1);
            match prefill_decoder_kv(
                decoder,
                &enc_tensor,
                &ids,
                eot,
                suppress_mask,
                arch != SttArch::Moonshine,
                None,
                0,
                0.0,
                &mut rng,
            ) {
                Ok((_pick, _no_speech, mut kv)) => match decoder_step_with_past(
                    past_session,
                    &mut kv,
                    eot,
                    eot,
                    suppress_mask,
                    0.0,
                    &mut rng,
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
        let conditioned_opt = match self.arch {
            SttArch::ParakeetTdt => condition_audio_for_parakeet(pcm_16k),
            SttArch::Moonshine => condition_audio_for_moonshine(pcm_16k),
            SttArch::Whisper => condition_audio_for_whisper(pcm_16k),
        };
        let Some(conditioned) = conditioned_opt else {
            return Ok(String::new());
        };
        let pcm_16k = conditioned.as_slice();

        if let WhisperBackend::ParakeetTdt {
            preprocessor,
            encoder,
            decoder_joint,
            targets_are_i64,
            target_len_is_i64,
            vocab,
            blank_idx,
            encoder_hidden_size,
            decoder_layers,
            decoder_hidden_size,
            max_tokens_per_step,
            ..
        } = &mut self.backend
        {
            if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return Ok(String::new());
            }
            let total_started = std::time::Instant::now();
            let wav_len = pcm_16k.len();
            let wav_tensor = ort::value::Tensor::from_array(([1usize, wav_len], conditioned))
                .map_err(|e| anyhow::anyhow!("failed to build Parakeet waveforms tensor: {e}"))?;
            let wav_len_tensor =
                ort::value::Tensor::from_array(([1usize], vec![wav_len as i64]))
                    .map_err(|e| anyhow::anyhow!("failed to build Parakeet waveforms_lens: {e}"))?;
            let mut pre_outputs = preprocessor
                .run(ort::inputs![
                    "waveforms" => wav_tensor,
                    "waveforms_lens" => wav_len_tensor
                ])
                .map_err(|e| anyhow::anyhow!("Parakeet preprocessor failed: {e}"))?;
            if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return Ok(String::new());
            }
            let feat_val = pre_outputs
                .remove("features")
                .ok_or_else(|| anyhow::anyhow!("Parakeet preprocessor missing `features` output"))?;
            let (_, feat_len_slice) = pre_outputs
                .get("features_lens")
                .ok_or_else(|| {
                    anyhow::anyhow!("Parakeet preprocessor missing `features_lens` output")
                })?
                .try_extract_tensor::<i64>()
                .map_err(|e| anyhow::anyhow!("failed to extract Parakeet features_lens: {e}"))?;
            let feat_len = feat_len_slice.first().copied().unwrap_or(0);
            drop(pre_outputs);

            let len_tensor = ort::value::Tensor::from_array(([1usize], vec![feat_len]))
                .map_err(|e| anyhow::anyhow!("failed to build Parakeet length: {e}"))?;
            let enc_started = std::time::Instant::now();
            let enc_outputs = encoder
                .run(ort::inputs![
                    "audio_signal" => feat_val,
                    "length" => len_tensor
                ])
                .map_err(|e| anyhow::anyhow!("Parakeet ONNX encoder failed: {e}"))?;
            if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return Ok(String::new());
            }
            let (enc_shape, enc_slice) = enc_outputs
                .get("outputs")
                .ok_or_else(|| anyhow::anyhow!("Parakeet encoder missing `outputs`"))?
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("failed to extract Parakeet encoder outputs: {e}"))?;
            let (_, enc_len_slice) = enc_outputs
                .get("encoded_lengths")
                .ok_or_else(|| anyhow::anyhow!("Parakeet encoder missing `encoded_lengths`"))?
                .try_extract_tensor::<i64>()
                .map_err(|e| anyhow::anyhow!("failed to extract Parakeet encoded_lengths: {e}"))?;
            let hidden = enc_shape
                .get(1)
                .copied()
                .map(|d| d.max(0) as usize)
                .unwrap_or(*encoder_hidden_size);
            let total_frames = enc_shape
                .get(2)
                .copied()
                .map(|d| d.max(0) as usize)
                .unwrap_or(0);
            let enc_len = (enc_len_slice.first().copied().unwrap_or(0).max(0) as usize)
                .min(total_frames);
            // Transpose [1, hidden, total_frames] -> [enc_len, hidden] once so every
            // decode step borrows a contiguous slice via TensorRef with zero allocs.
            let mut enc_by_frame = vec![0.0f32; enc_len.saturating_mul(hidden)];
            for h in 0..hidden {
                let src_base = h * total_frames;
                for t in 0..enc_len {
                    if let (Some(dst), Some(&val)) = (
                        enc_by_frame.get_mut(t * hidden + h),
                        enc_slice.get(src_base + t),
                    ) {
                        *dst = val;
                    }
                }
            }
            drop(enc_outputs);
            let encoder_ms = enc_started.elapsed().as_millis();

            let dec_started = std::time::Instant::now();
            let state_elems = (*decoder_layers) * (*decoder_hidden_size);
            let state_shape = [*decoder_layers, 1usize, *decoder_hidden_size];
            let mut state_1 = vec![0.0f32; state_elems];
            let mut state_2 = vec![0.0f32; state_elems];
            let mut tokens: Vec<usize> = Vec::new();
            let mut prev_token = *blank_idx;
            let vocab_size = vocab.len().max(*blank_idx + 1);
            let mut pos = 0usize;
            let mut emitted = 0usize;
            let target_len_i64 = [1i64];
            let target_len_i32 = [1i32];

            while pos < enc_len {
                if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                    return Ok(String::new());
                }
                let frame_slice = enc_by_frame
                    .get(pos * hidden..(pos + 1) * hidden)
                    .unwrap_or(&[]);
                let enc_frame_tensor =
                    ort::value::TensorRef::from_array_view(([1usize, hidden, 1usize], frame_slice))
                        .map_err(|e| {
                            anyhow::anyhow!("failed to build Parakeet encoder_outputs: {e}")
                        })?;
                let target_i64_buf = [prev_token as i64];
                let target_i32_buf = [prev_token as i32];
                let targets_val: SessionInputValue = if *targets_are_i64 {
                    SessionInputValue::from(
                        ort::value::TensorRef::from_array_view((
                            [1usize, 1usize],
                            target_i64_buf.as_slice(),
                        ))
                        .map_err(|e| anyhow::anyhow!("failed to build targets i64: {e}"))?,
                    )
                } else {
                    SessionInputValue::from(
                        ort::value::TensorRef::from_array_view((
                            [1usize, 1usize],
                            target_i32_buf.as_slice(),
                        ))
                        .map_err(|e| anyhow::anyhow!("failed to build targets i32: {e}"))?,
                    )
                };
                let target_len_val: SessionInputValue = if *target_len_is_i64 {
                    SessionInputValue::from(
                        ort::value::TensorRef::from_array_view((
                            [1usize],
                            target_len_i64.as_slice(),
                        ))
                        .map_err(|e| anyhow::anyhow!("failed to build target_length i64: {e}"))?,
                    )
                } else {
                    SessionInputValue::from(
                        ort::value::TensorRef::from_array_view((
                            [1usize],
                            target_len_i32.as_slice(),
                        ))
                        .map_err(|e| anyhow::anyhow!("failed to build target_length i32: {e}"))?,
                    )
                };
                let s1_tensor =
                    ort::value::TensorRef::from_array_view((state_shape, state_1.as_slice()))
                        .map_err(|e| anyhow::anyhow!("failed to build input_states_1: {e}"))?;
                let s2_tensor =
                    ort::value::TensorRef::from_array_view((state_shape, state_2.as_slice()))
                        .map_err(|e| anyhow::anyhow!("failed to build input_states_2: {e}"))?;

                let dec_inputs = ort::inputs![
                    "encoder_outputs" => enc_frame_tensor,
                    "targets" => targets_val,
                    "target_length" => target_len_val,
                    "input_states_1" => s1_tensor,
                    "input_states_2" => s2_tensor
                ];
                let dec_outputs = decoder_joint
                    .run(dec_inputs)
                    .map_err(|e| anyhow::anyhow!("Parakeet decoder_joint failed: {e}"))?;
                let (_, logits) = dec_outputs
                    .get("outputs")
                    .ok_or_else(|| anyhow::anyhow!("Parakeet decoder_joint missing `outputs`"))?
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("failed to extract Parakeet logits: {e}"))?;

                let token_logits = logits.get(..vocab_size).unwrap_or(logits);
                let dur_logits = logits.get(vocab_size..).unwrap_or(&[]);
                let best_token = token_logits
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| v.is_finite())
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(idx, _)| idx)
                    .unwrap_or(*blank_idx);
                let step = dur_logits
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| v.is_finite())
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);

                if best_token != *blank_idx {
                    if let Some(ns1) = dec_outputs.get("output_states_1")
                        && let Ok((_, ns1_slice)) = ns1.try_extract_tensor::<f32>()
                        && ns1_slice.len() == state_1.len()
                    {
                        state_1.copy_from_slice(ns1_slice);
                    }
                    if let Some(ns2) = dec_outputs.get("output_states_2")
                        && let Ok((_, ns2_slice)) = ns2.try_extract_tensor::<f32>()
                        && ns2_slice.len() == state_2.len()
                    {
                        state_2.copy_from_slice(ns2_slice);
                    }
                    tokens.push(best_token);
                    prev_token = best_token;
                    emitted += 1;
                }

                if step > 0 || best_token == *blank_idx || emitted >= *max_tokens_per_step {
                    pos += if step > 0 { step } else { 1 };
                    emitted = 0;
                }
            }

            let text = detokenize_parakeet(&tokens, vocab, *blank_idx);
            tracing::debug!(
                audio_ms = wav_len / 16,
                enc_frames = enc_len,
                tokens = tokens.len(),
                encoder_ms,
                decoder_ms = dec_started.elapsed().as_millis(),
                total_ms = total_started.elapsed().as_millis(),
                "Parakeet TDT ONNX transcription complete"
            );
            return Ok(text);
        }

        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("STT tokenizer not initialized"))?;

        let mut prompt_tokens = Vec::with_capacity(
            self.prompt_tokens.len() + if self.language_token.is_some() { 4 } else { 2 },
        );
        prompt_tokens.extend_from_slice(&self.prompt_tokens);
        prompt_tokens.push(self.sot_token);
        if let Some(lang_tok) = self.language_token {
            prompt_tokens.push(lang_tok);
            prompt_tokens.push(self.transcribe_token);
        }
        prompt_tokens.push(self.no_timestamps_token);
        let sot_index = prompt_tokens
            .iter()
            .position(|&tok| tok == self.sot_token)
            .unwrap_or(prompt_tokens.len().saturating_sub(1));
        let eot_token = self.eot_token;
        let no_speech_token = self.no_speech_token;

        let generated = match &mut self.backend {
            WhisperBackend::Onnx {
                encoder,
                decoder,
                decoder_past,
                decoder_is_merged,
                suppress_mask,
                ..
            } => {
                if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                    return Ok(String::new());
                }
                if self.arch == SttArch::Moonshine {
                    let padded = pad_moonshine_audio(pcm_16k);
                    let padded_len = padded.len();
                    let audio_tensor =
                        ort::value::Tensor::from_array(([1usize, padded_len], padded)).map_err(
                            |e| anyhow::anyhow!("failed to build Moonshine input_values: {e}"),
                        )?;
                    let needs_mask = encoder
                        .inputs()
                        .iter()
                        .any(|i| i.name() == "attention_mask");
                    let mut enc_inputs: Vec<(String, SessionInputValue)> = Vec::with_capacity(2);
                    enc_inputs.push((
                        "input_values".to_owned(),
                        SessionInputValue::from(audio_tensor),
                    ));
                    if needs_mask {
                        let mask = vec![1i64; padded_len];
                        let mask_tensor =
                            ort::value::Tensor::from_array(([1usize, padded_len], mask)).map_err(
                                |e| anyhow::anyhow!("failed to build Moonshine attention_mask: {e}"),
                            )?;
                        enc_inputs.push((
                            "attention_mask".to_owned(),
                            SessionInputValue::from(mask_tensor),
                        ));
                    }
                    let enc_started = std::time::Instant::now();
                    let enc_outputs = encoder
                        .run(enc_inputs)
                        .map_err(|e| anyhow::anyhow!("Moonshine ONNX encoder failed: {e}"))?;
                    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                        return Ok(String::new());
                    }
                    let enc_tensor = enc_outputs
                        .into_iter()
                        .next()
                        .map(|(_, v)| v)
                        .ok_or_else(|| {
                            anyhow::anyhow!("Moonshine ONNX encoder returned no hidden states")
                        })?;
                    let encoder_ms = enc_started.elapsed().as_millis();
                    let dec_started = std::time::Instant::now();
                    let q_heads = self
                        .config
                        .decoder_attention_heads
                        .max(self.config.num_attention_heads)
                        .max(1);
                    let num_heads = if self.config.decoder_num_key_value_heads > 0 {
                        self.config.decoder_num_key_value_heads
                    } else {
                        q_heads
                    };
                    let head_dim = if self.config.head_dim > 0 {
                        self.config.head_dim
                    } else {
                        (self.config.hidden_size.max(self.config.d_model) / q_heads).max(1)
                    };
                    let prompt_i64 = [self.sot_token as i64];
                    let max_tokens =
                        ((padded_len / 16_000).max(1) * 16).clamp(32, MAX_DECODE_TOKENS);
                    let outcome = decode_with_fallback(
                        decoder,
                        decoder_past.as_mut(),
                        *decoder_is_merged,
                        num_heads,
                        head_dim,
                        &enc_tensor,
                        &prompt_i64,
                        eot_token,
                        suppress_mask,
                        false,
                        max_tokens,
                        &[0.0],
                        None,
                        0,
                        tokenizer,
                        cancel,
                    )?;
                    tracing::debug!(
                        audio_ms = padded_len / 16,
                        generated = outcome.tokens.len(),
                        encoder_ms,
                        decoder_ms = dec_started.elapsed().as_millis(),
                        "moonshine ONNX transcription complete"
                    );
                    outcome.tokens
                } else {
                    let n_mels = self.config.num_mel_bins;
                    let num_heads = self.config.decoder_attention_heads.max(1);
                    let head_dim = (self.config.d_model / num_heads).max(1);
                    let mel = compute_whisper_log_mel(n_mels, pcm_16k, &self.mel_filters);
                    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                        return Ok(String::new());
                    }
                    let mel_tensor =
                        ort::value::Tensor::from_array(([1usize, n_mels, ENCODER_FRAMES], mel))
                            .map_err(|e| {
                                anyhow::anyhow!("failed to build encoder input tensor: {e}")
                            })?;

                    let enc_started = std::time::Instant::now();
                    let enc_outputs = encoder
                        .run(ort::inputs!["input_features" => mel_tensor])
                        .map_err(|e| anyhow::anyhow!("Whisper ONNX encoder inference failed: {e}"))?;
                    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                        return Ok(String::new());
                    }
                    let enc_tensor = enc_outputs
                        .into_iter()
                        .next()
                        .map(|(_, v)| v)
                        .ok_or_else(|| {
                            anyhow::anyhow!("Whisper ONNX encoder returned no hidden states")
                        })?;

                    let encoder_ms = enc_started.elapsed().as_millis();
                    let dec_started = std::time::Instant::now();

                    let prompt_tokens_len = prompt_tokens.len();
                    let prompt_i64: Vec<i64> = prompt_tokens.iter().map(|&t| t as i64).collect();
                    let kv_cache = *decoder_is_merged || decoder_past.is_some();
                    let outcome = decode_with_fallback(
                        decoder,
                        decoder_past.as_mut(),
                        *decoder_is_merged,
                        num_heads,
                        head_dim,
                        &enc_tensor,
                        &prompt_i64,
                        eot_token,
                        suppress_mask,
                        true,
                        MAX_DECODE_TOKENS,
                        &FALLBACK_TEMPERATURES,
                        no_speech_token,
                        sot_index,
                        tokenizer,
                        cancel,
                    )?;

                    tracing::debug!(
                        prompt_tokens = self.prompt_tokens.len(),
                        prompt_len = prompt_tokens_len,
                        generated = outcome.tokens.len(),
                        kv_cache,
                        temperature = outcome.temperature,
                        avg_logprob = outcome.avg_logprob,
                        compression_ratio = outcome.compression_ratio,
                        no_speech_prob = outcome.no_speech_prob,
                        encoder_ms,
                        decoder_ms = dec_started.elapsed().as_millis(),
                        "whisper ONNX transcription complete"
                    );
                    outcome.tokens
                }
            }
            WhisperBackend::ParakeetTdt { .. } => {
                return Ok(String::new());
            }
        };

        let decoded = tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow::anyhow!("Whisper decode failed: {e}"))?;
        Ok(clean_transcript(&decoded))
    }
}
