#![allow(
    dead_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unreachable
)]

use anyhow::{Context, Result, bail};
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;
use uccharan::profile::{PhonemeIdMap, piper_sentences};
use uccharan::{Lang, Options, Phonemizer};

pub const KOKORO_SAMPLE_RATE: u32 = 24_000;
const MAX_KOKORO_TOKENS: usize = 450;
const STYLE_DIM: usize = 256;

#[derive(Debug, Deserialize)]
struct KokoroTokenizerFile {
    model: KokoroTokenizerModel,
}

#[derive(Debug, Deserialize)]
struct KokoroTokenizerModel {
    vocab: HashMap<String, i64>,
}

#[derive(Debug, Deserialize)]
struct PiperConfigFile {
    audio: PiperAudioConfig,
    inference: PiperInferenceConfig,
}

#[derive(Debug, Deserialize)]
struct PiperAudioConfig {
    sample_rate: u32,
}

#[derive(Debug, Deserialize)]
struct PiperInferenceConfig {
    #[serde(default = "default_piper_noise_scale")]
    noise_scale: f32,
    #[serde(default = "default_piper_length_scale")]
    length_scale: f32,
    #[serde(default = "default_piper_noise_w")]
    noise_w: f32,
}

fn default_piper_noise_scale() -> f32 {
    0.667
}

fn default_piper_length_scale() -> f32 {
    1.15
}

fn default_piper_noise_w() -> f32 {
    0.8
}

/// Target active-speech RMS after Piper voice leveling (\~-20 dBFS), matching the
/// loudness normalization recipe recommended for the movie-accurate Jarvis HD model.
const VOICE_TARGET_ACTIVE_RMS: f32 = 0.10;
const VOICE_ACTIVE_RMS_THRESHOLD: f32 = 0.01;
/// Low-pass cutoff that removes high-frequency VITS sizzle/crackle while preserving
/// speech clarity.
const VOICE_LOWPASS_HZ: f64 = 9_500.0;

#[derive(Debug, Clone, Copy, PartialEq)]
struct PiperInferenceScales {
    noise_scale: f32,
    length_scale: f32,
    noise_w: f32,
}

/// Resolves Piper's three inference scales from the voice config and user speed.
///
/// The voice's authored noise settings are respected within safe bounds; the previous code
/// always squashed them to `0.50`/`0.60`, which flattened intonation and could make VITS
/// delivery inconsistent. `length_scale` is divided by the user speed setting.
fn piper_inference_scales(
    noise_scale: f32,
    length_scale: f32,
    noise_w: f32,
    speed: f32,
) -> PiperInferenceScales {
    let speed = if speed.is_finite() {
        speed.clamp(0.6, 1.8)
    } else {
        1.0
    };
    let noise_scale = if noise_scale.is_finite() {
        noise_scale.clamp(0.25, 0.85)
    } else {
        0.667
    };
    let noise_w = if noise_w.is_finite() {
        noise_w.clamp(0.35, 0.95)
    } else {
        0.8
    };
    let length_scale = if length_scale.is_finite() {
        (length_scale / speed).clamp(0.55, 1.85)
    } else {
        (1.10 / speed).clamp(0.55, 1.85)
    };
    PiperInferenceScales {
        noise_scale,
        length_scale,
        noise_w,
    }
}

/// Click-free cosine edge fades used at every synthesized chunk boundary.
fn apply_edge_fades(
    samples: &mut [f32],
    sample_rate: u32,
    fade_in_ms: f32,
    fade_out_ms: f32,
) {
    if samples.is_empty() {
        return;
    }
    let sr = sample_rate.max(1) as f32;
    let len = samples.len();
    let fade_in = ((sr * fade_in_ms.max(0.0) / 1000.0).round() as usize).min(len / 2);
    for (i, s) in samples.iter_mut().take(fade_in).enumerate() {
        let x = (i + 1) as f32 / fade_in.max(1) as f32;
        *s *= 0.5 * (1.0 - (std::f32::consts::PI * x).cos());
    }
    let fade_out = ((sr * fade_out_ms.max(0.0) / 1000.0).round() as usize).min(len / 2);
    for i in 0..fade_out {
        let x = (fade_out - i) as f32 / fade_out.max(1) as f32;
        samples[len - fade_out + i] *= 0.5 * (1.0 - (std::f32::consts::PI * x).cos());
    }
}

/// Applies clean, phase-coherent studio conditioning to synthesized J.A.R.V.I.S. speech:
/// 65 Hz DC/rumble high-pass, 9.5 kHz analog-style low-pass, subtle warmth (+1.0 dB at
/// 180 Hz) and diction clarity (+1.0 dB at 3.0 kHz), active-speech RMS loudness leveling,
/// a transparent soft-knee limiter, and click-free cosine fade-in/fade-out.
pub fn apply_jarvis_voice_dsp(samples: &mut [f32], sample_rate: u32) {
    if samples.is_empty() {
        return;
    }
    let sr = sample_rate.max(8_000) as f64;

    struct Biquad {
        b0: f32,
        b1: f32,
        b2: f32,
        a1: f32,
        a2: f32,
        z1: f32,
        z2: f32,
    }
    impl Biquad {
        fn peaking(sr: f64, freq_hz: f64, q: f64, gain_db: f64) -> Self {
            let a = 10.0f64.powf(gain_db / 40.0);
            let w0 = std::f64::consts::TAU * freq_hz.clamp(20.0, sr * 0.45) / sr;
            let (sin_w0, cos_w0) = w0.sin_cos();
            let alpha = sin_w0 / (2.0 * q);
            let a0 = 1.0 + alpha / a;
            Self {
                b0: ((1.0 + alpha * a) / a0) as f32,
                b1: ((-2.0 * cos_w0) / a0) as f32,
                b2: ((1.0 - alpha * a) / a0) as f32,
                a1: ((-2.0 * cos_w0) / a0) as f32,
                a2: ((1.0 - alpha / a) / a0) as f32,
                z1: 0.0,
                z2: 0.0,
            }
        }
        fn low_pass(sr: f64, freq_hz: f64) -> Self {
            let w0 =
                std::f64::consts::TAU * freq_hz.clamp(20.0, sr * 0.45) / sr;
            let (sin_w0, cos_w0) = w0.sin_cos();
            let q = std::f64::consts::FRAC_1_SQRT_2;
            let alpha = sin_w0 / (2.0 * q);
            let a0 = 1.0 + alpha;
            Self {
                b0: (((1.0 - cos_w0) / 2.0) / a0) as f32,
                b1: ((1.0 - cos_w0) / a0) as f32,
                b2: (((1.0 - cos_w0) / 2.0) / a0) as f32,
                a1: ((-2.0 * cos_w0) / a0) as f32,
                a2: ((1.0 - alpha) / a0) as f32,
                z1: 0.0,
                z2: 0.0,
            }
        }
        #[inline]
        fn process(&mut self, x: f32) -> f32 {
            let y = self.b0 * x + self.z1;
            self.z1 = self.b1 * x - self.a1 * y + self.z2;
            self.z2 = self.b2 * x - self.a2 * y;
            y
        }
    }

    // 1. 65 Hz DC/rumble high-pass (initialized from first sample), analog-style 9.5 kHz
    //    low-pass, and subtle warmth/presence EQ.
    let hp_r = (1.0 - std::f64::consts::TAU * 65.0 / sr).clamp(0.90, 0.999) as f32;
    let mut hp_prev_x = if samples[0].is_finite() { samples[0] } else { 0.0 };
    let mut hp_prev_y = 0.0f32;
    let mut low_pass = Biquad::low_pass(sr, VOICE_LOWPASS_HZ);
    let mut low_eq = Biquad::peaking(sr, 180.0, 0.9, 1.0);
    let mut presence_eq = Biquad::peaking(sr, 3000.0, 1.1, 1.0);

    for s in samples.iter_mut() {
        let x = if s.is_finite() { *s } else { 0.0 };
        let hp = hp_r * (hp_prev_y + x - hp_prev_x);
        hp_prev_x = x;
        hp_prev_y = hp;
        let filtered = low_pass.process(hp);
        *s = presence_eq.process(low_eq.process(filtered));
    }

    // 2. Steady active-speech loudness: normalize RMS of audible samples toward -20 dBFS
    //    with a conservative gain range so quiet speech is not left barely audible.
    let mut active_sum_sq = 0.0f64;
    let mut active_count = 0usize;
    for &s in samples.iter() {
        if s.abs() > VOICE_ACTIVE_RMS_THRESHOLD {
            active_sum_sq += (s as f64) * (s as f64);
            active_count += 1;
        }
    }
    if active_count > 0 {
        let active_rms = (active_sum_sq / active_count as f64).sqrt() as f32;
        if active_rms > 1e-5 {
            let gain = (VOICE_TARGET_ACTIVE_RMS / active_rms).clamp(0.5, 2.5);
            for s in samples.iter_mut() {
                *s *= gain;
            }
        }
    }

    // 3. Transparent soft-knee limiter keeping output cleanly within [-0.98, 0.98].
    for s in samples.iter_mut() {
        let y = *s;
        *s = if y.abs() <= 0.88 {
            y
        } else {
            y.signum() * (0.88 + 0.10 * ((y.abs() - 0.88) / 0.10).tanh())
        }
        .clamp(-0.98, 0.98);
    }

    // 4. Click-free 3 ms cosine fade-in and 6 ms cosine fade-out on chunk boundaries.
    apply_edge_fades(samples, sample_rate, 3.0, 6.0);
}

/// Converts IPA text to Piper VITS phoneme IDs (`^`, pad, each phoneme + pad, `$`).
#[cfg(test)]
pub fn tokenize_piper_ipa(ipa: &str, phoneme_id_map: &HashMap<String, Vec<i64>>) -> Vec<i64> {
    let pad = phoneme_id_map
        .get("_")
        .and_then(|v| v.first().copied())
        .unwrap_or(0);
    let bos = phoneme_id_map
        .get("^")
        .and_then(|v| v.first().copied())
        .unwrap_or(1);
    let eos = phoneme_id_map
        .get("$")
        .and_then(|v| v.first().copied())
        .unwrap_or(2);

    let mut ids = Vec::with_capacity(ipa.len() * 2 + 4);
    ids.push(bos);
    ids.push(pad);

    let mut key_buf = [0u8; 4];
    for ch in ipa.chars() {
        let key = ch.encode_utf8(&mut key_buf);
        let mapped = phoneme_id_map.get(key).or_else(|| {
            let alt = match ch {
                'g' => "\u{0261}", // ɡ
                '\u{0261}' => "g",
                'r' => "\u{0279}", // ɹ
                '\u{0279}' => "r",
                _ => return None,
            };
            phoneme_id_map.get(alt)
        });
        if let Some(vals) = mapped {
            ids.extend_from_slice(vals);
            ids.push(pad);
        }
    }

    ids.push(eos);
    ids
}

/// Cleans LLM markdown responses into natural spoken prose suitable for TTS.
///
/// Prevents `uccharan` from speaking `.` as `"dot"` around quotes, brackets,
/// ellipses, extra spaces, or missing spaces before the next sentence.
pub fn sanitize_for_speech(input: &str) -> String {
    let mut lines_out: Vec<String> = Vec::new();
    let mut in_code_block = false;
    let mut mentioned_code = false;

    for line in input.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            in_code_block = !in_code_block;
            if in_code_block && !mentioned_code {
                lines_out.push("I have placed the code on screen.".to_owned());
                mentioned_code = true;
            }
            continue;
        }
        if in_code_block {
            continue;
        }
        mentioned_code = false;

        let line = trimmed
            .trim_start_matches('#')
            .trim_start_matches("- ")
            .trim_start_matches("* ")
            .trim();
        if line.is_empty() {
            continue;
        }

        // Convert markdown links [label](url) -> label.
        let line = strip_markdown_links(line);
        // Strip inline markdown punctuation and normalize dashes/ellipses/quotes.
        let mut cleaned = String::with_capacity(line.len());
        for c in line.chars() {
            match c {
                '`' | '*' | '_' | '~' | '>' | '|' | '"' | '\u{201C}' | '\u{201D}' => {}
                '\u{2018}' | '\u{2019}' => cleaned.push('\''),
                '\u{2014}' | '\u{2013}' => cleaned.push_str(", "),
                '\u{2026}' => cleaned.push('.'),
                _ => cleaned.push(c),
            }
        }
        let mut normalized = normalize_punctuation_for_speech(&cleaned);
        if !normalized.is_empty() {
            let ends_with_punct = normalized
                .chars()
                .last()
                .is_some_and(|c| matches!(c, '.' | '!' | '?' | ',' | ':' | ';'));
            if !ends_with_punct {
                normalized.push('.');
            }
            lines_out.push(normalized);
        }
    }

    let joined = lines_out
        .join(" ")
        .replace("J.A.R.V.I.S.", "Jarvis")
        .replace("j.a.r.v.i.s.", "Jarvis")
        .replace("J.A.R.V.I.S", "Jarvis")
        .replace("j.a.r.v.i.s", "Jarvis");

    normalize_punctuation_for_speech(&joined)
}

fn normalize_punctuation_for_speech(input: &str) -> String {
    // 1. Collapse repeated dots ("...", "..") into a single period.
    let mut collapsed = String::with_capacity(input.len());
    let mut prev_dot = false;
    for ch in input.chars() {
        if ch == '.' {
            if !prev_dot {
                collapsed.push('.');
                prev_dot = true;
            }
        } else {
            prev_dot = false;
            collapsed.push(ch);
        }
    }

    // 2. Clean punctuation before/after closing quotes or brackets so `uccharan`
    //    never sees a `.` flanked by non-whitespace characters at sentence end.
    let collapsed = collapsed
        .replace(".)", ".")
        .replace(".]", ".")
        .replace(".'", ".")
        .replace("?)", "?")
        .replace("?]", "?")
        .replace("?'", "?")
        .replace("!)", "!")
        .replace("!]", "!")
        .replace("!'", "!")
        .replace(" .", ".")
        .replace(" ,", ",")
        .replace(" ?", "?")
        .replace(" !", "!");

    // 3. Insert a space after terminal punctuation immediately followed by an
    //    uppercase letter (e.g. "Done.Next" -> "Done. Next") while preserving
    //    decimals ("3.14") and lowercase file extensions ("settings.toml").
    let chars: Vec<char> = collapsed.chars().collect();
    let mut spaced = String::with_capacity(collapsed.len() + 8);
    for (idx, &ch) in chars.iter().enumerate() {
        spaced.push(ch);
        if matches!(ch, '.' | '!' | '?')
            && let Some(&next) = chars.get(idx + 1)
            && next.is_ascii_uppercase()
        {
            spaced.push(' ');
        }
    }

    // 4. Drop standalone/leading dot tokens and collapse whitespace.
    let mut tokens: Vec<&str> = Vec::new();
    for tok in spaced.split_whitespace() {
        let stripped = tok.trim_start_matches('.');
        if stripped.is_empty() {
            continue;
        }
        tokens.push(stripped);
    }
    tokens.join(" ")
}

fn strip_markdown_links(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(open_b) = rest.find('[') {
        out.push_str(&rest[..open_b]);
        let after_open = &rest[open_b + 1..];
        if let Some(close_b) = after_open.find("](") {
            let label = &after_open[..close_b];
            let after_mid = &after_open[close_b + 2..];
            if let Some(close_p) = after_mid.find(')') {
                out.push_str(label);
                rest = &after_mid[close_p + 1..];
                continue;
            }
        }
        out.push('[');
        rest = after_open;
    }
    out.push_str(rest);
    out
}

/// Accumulates streaming text deltas and emits complete spoken sentences
/// so TTS can start speaking before Antigravity finishes its entire turn.
#[derive(Default)]
#[derive(Debug)]
pub struct SentenceChunker {
    buf: String,
    min_chars: usize,
    in_code_block: bool,
}

impl SentenceChunker {
    pub fn new(min_chars: usize) -> Self {
        Self {
            buf: String::new(),
            min_chars,
            in_code_block: false,
        }
    }

    pub fn push(&mut self, delta: &str) -> Vec<String> {
        self.buf.push_str(delta);
        let mut ready = Vec::new();

        loop {
            if self.in_code_block {
                if let Some(close_idx) = self.buf.find("```") {
                    self.buf.drain(..close_idx + 3);
                    self.in_code_block = false;
                    ready.push("I have placed the code on screen.".to_string());
                    continue;
                }
                // Keep only the last 2 bytes to catch a partial closing fence while staying O(1) RAM.
                if self.buf.len() > 2 {
                    let mut drain_to = self.buf.len() - 2;
                    while drain_to > 0 && !self.buf.is_char_boundary(drain_to) {
                        drain_to -= 1;
                    }
                    self.buf.drain(..drain_to);
                }
                break;
            }

            if let Some(open_idx) = self.buf.find("```") {
                let prefix = self.buf[..open_idx].trim().to_string();
                self.buf.drain(..open_idx + 3);
                self.in_code_block = true;
                if !prefix.is_empty() {
                    ready.push(prefix);
                }
                continue;
            }

            let Some(split_idx) = self.find_sentence_boundary() else {
                break;
            };
            // Don't split a partial opening fence like "`" or "``" at the tail.
            if self.buf.ends_with("``") || self.buf.ends_with('`') {
                break;
            }
            let chunk = self.buf[..split_idx].trim().to_string();
            self.buf.drain(..split_idx);
            if !chunk.is_empty() {
                ready.push(chunk);
            }
        }

        ready
    }

    pub fn flush(&mut self) -> Option<String> {
        if self.in_code_block {
            self.buf.clear();
            self.in_code_block = false;
            return Some("I have placed the code on screen.".to_string());
        }
        let rest = self.buf.trim().to_string();
        self.buf.clear();
        if rest.is_empty() {
            None
        } else {
            Some(rest)
        }
    }

    fn find_sentence_boundary(&self) -> Option<usize> {
        let bytes = self.buf.as_bytes();
        for (i, ch) in self.buf.char_indices() {
            let end_idx = i + ch.len_utf8();
            if end_idx < self.min_chars {
                continue;
            }
            if ch == '\n' {
                let is_para = bytes.get(end_idx) == Some(&b'\n')
                    || (bytes.get(end_idx) == Some(&b'\r')
                        && bytes.get(end_idx + 1) == Some(&b'\n'));
                if is_para {
                    return Some(end_idx);
                }
                continue;
            }
            if matches!(ch, '.' | '!' | '?') {
                let mut check_idx = end_idx;
                while let Some(&b) = bytes.get(check_idx) {
                    if matches!(b, b'"' | b'\'' | b')' | b']') {
                        check_idx += 1;
                    } else {
                        break;
                    }
                }
                let followed_by_ws = bytes
                    .get(check_idx)
                    .is_some_and(|b| matches!(b, b' ' | b'\n' | b'\r'));
                if !followed_by_ws {
                    continue;
                }
                if ch == '.' && is_abbreviation(&self.buf[..=i]) {
                    continue;
                }
                return Some(check_idx);
            }
        }
        if self.buf.len() >= 56 {
            for (i, ch) in self.buf.char_indices() {
                let end_idx = i + ch.len_utf8();
                if end_idx < 36 {
                    continue;
                }
                if matches!(ch, ',' | ';' | ':') && bytes.get(end_idx) == Some(&b' ') {
                    return Some(end_idx + 1);
                }
            }
        }
        None
    }
}

fn is_abbreviation(prefix: &str) -> bool {
    let word = prefix
        .split_whitespace()
        .last()
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(
        word.as_str(),
        "mr." | "mrs." | "ms." | "dr." | "st." | "prof." | "e.g." | "i.e." | "etc." | "vs." | "j.a.r.v.i.s."
    )
}

pub fn tokenize_ipa_chunks(ipa: &str, vocab: &HashMap<String, i64>) -> Vec<Vec<i64>> {
    let mut ids = Vec::new();
    for ch in ipa.chars() {
        let key = ch.to_string();
        if let Some(&id) = vocab.get(&key) {
            ids.push(id);
        }
    }
    if ids.is_empty() {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    for part in ids.chunks(MAX_KOKORO_TOKENS) {
        let mut wrapped = Vec::with_capacity(part.len() + 2);
        wrapped.push(0);
        wrapped.extend_from_slice(part);
        wrapped.push(0);
        chunks.push(wrapped);
    }
    chunks
}

enum TtsBackend {
    Kokoro {
        session: Session,
        input_ids_name: String,
        style_name: String,
        speed_name: String,
        vocab: HashMap<String, i64>,
        voice_styles: Vec<f32>,
        voice_rows: usize,
    },
    Piper {
        session: Session,
        id_map: PhonemeIdMap,
        sample_rate: u32,
        noise_scale: f32,
        length_scale: f32,
        noise_w: f32,
    },
}

pub struct KokoroTts {
    backend: TtsBackend,
    phonemizer: Phonemizer,
    options: Options,
}

impl KokoroTts {
    pub fn load(onnx_path: &Path, tokenizer_path: &Path, voice_path: &Path) -> Result<Self> {
        let is_piper = tokenizer_path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".onnx.json"))
            || tokenizer_path == voice_path;

        if is_piper {
            let cfg_raw = std::fs::read_to_string(tokenizer_path)
                .with_context(|| format!("failed to read {}", tokenizer_path.display()))?;
            let cfg: PiperConfigFile = serde_json::from_str(&cfg_raw)
                .with_context(|| format!("failed to parse Piper config {}", tokenizer_path.display()))?;
            let id_map = PhonemeIdMap::from_json(&cfg_raw).with_context(|| {
                format!(
                    "Piper config {} missing valid phoneme_id_map",
                    tokenizer_path.display()
                )
            })?;
            let tts_threads = std::thread::available_parallelism()
                .map(|n| n.get().clamp(2, 4))
                .unwrap_or(2);
            let session = crate::ort_env::build_cpu_session(onnx_path, Some(tts_threads)).map_err(|e| {
                anyhow::anyhow!("failed to load Piper TTS {}: {e}", onnx_path.display())
            })?;
            tracing::info!(
                path = %onnx_path.display(),
                sample_rate = cfg.audio.sample_rate,
                symbols = id_map.len(),
                noise_scale = cfg.inference.noise_scale,
                length_scale = cfg.inference.length_scale,
                "loaded Piper J.A.R.V.I.S. British TTS"
            );
            return Ok(Self {
                backend: TtsBackend::Piper {
                    session,
                    id_map,
                    sample_rate: cfg.audio.sample_rate.max(8_000),
                    noise_scale: cfg.inference.noise_scale,
                    length_scale: cfg.inference.length_scale,
                    noise_w: cfg.inference.noise_w,
                },
                phonemizer: Phonemizer::new(),
                options: Options::new(Lang::EnGb),
            });
        }

        let tts_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 4))
            .unwrap_or(2);
        let session = crate::ort_env::build_cpu_session(onnx_path, Some(tts_threads))
            .map_err(|e| anyhow::anyhow!("failed to load Kokoro TTS {}: {e}", onnx_path.display()))?;

        let input_names: Vec<String> = session.inputs().iter().map(|i| i.name().to_string()).collect();
        let input_ids_name = input_names
            .iter()
            .find(|n| n.as_str() == "input_ids" || n.as_str() == "tokens")
            .cloned()
            .unwrap_or_else(|| "input_ids".to_string());
        let style_name = input_names
            .iter()
            .find(|n| n.as_str() == "style")
            .cloned()
            .unwrap_or_else(|| "style".to_string());
        let speed_name = input_names
            .iter()
            .find(|n| n.as_str() == "speed")
            .cloned()
            .unwrap_or_else(|| "speed".to_string());

        let tok_raw = std::fs::read_to_string(tokenizer_path)
            .with_context(|| format!("failed to read {}", tokenizer_path.display()))?;
        let tok: KokoroTokenizerFile = serde_json::from_str(&tok_raw)
            .with_context(|| format!("failed to parse {}", tokenizer_path.display()))?;

        let voice_bytes = std::fs::read(voice_path)
            .with_context(|| format!("failed to read {}", voice_path.display()))?;
        if voice_bytes.len() < STYLE_DIM * 4 {
            bail!("voice style file {} is too small ({} bytes)", voice_path.display(), voice_bytes.len());
        }
        let voice_styles: Vec<f32> = voice_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let voice_rows = voice_styles.len() / STYLE_DIM;

        tracing::info!(
            inputs = ?input_names,
            vocab = tok.model.vocab.len(),
            voice_rows,
            "loaded Kokoro-82M British TTS"
        );

        Ok(Self {
            backend: TtsBackend::Kokoro {
                session,
                input_ids_name,
                style_name,
                speed_name,
                vocab: tok.model.vocab,
                voice_styles,
                voice_rows,
            },
            phonemizer: Phonemizer::new(),
            options: Options::new(Lang::EnGb),
        })
    }

    pub fn sample_rate(&self) -> u32 {
        match &self.backend {
            TtsBackend::Kokoro { .. } => KOKORO_SAMPLE_RATE,
            TtsBackend::Piper { sample_rate, .. } => *sample_rate,
        }
    }

    /// Runs a tiny 1-word synthesis so ONNX Runtime's CPU arena and graph kernels
    /// are warm before the first real spoken reply.
    pub fn warm_up(&mut self) {
        let _ = self.synthesize("Yes.", 1.0);
    }

    /// Synthesizes `text` sentence-by-sentence, invoking `on_chunk(pcm, sample_rate, is_first)`
    /// as soon as each chunk finishes so audio playback begins before the rest of the text is
    /// synthesized. Return `false` from `on_chunk` to abort remaining chunks (e.g. on barge-in).
    pub fn synthesize_streaming<F>(&mut self, text: &str, speed: f32, mut on_chunk: F) -> Result<()>
    where
        F: FnMut(Vec<f32>, u32, bool) -> bool,
    {
        let clean = sanitize_for_speech(text);
        if clean.is_empty() {
            return Ok(());
        }

        let speed_val = speed.clamp(0.6, 1.8);

        match &mut self.backend {
            TtsBackend::Piper {
                session,
                id_map,
                sample_rate,
                noise_scale,
                length_scale,
                noise_w,
            } => {
                let analysed = self.phonemizer.analyze(&clean, &self.options);
                let sentences = piper_sentences(&analysed);
                if sentences.is_empty() {
                    return Ok(());
                }

                let scales =
                    piper_inference_scales(*noise_scale, *length_scale, *noise_w, speed_val);
                let mut emitted = 0usize;

                for line in &sentences {
                    let (ids, missing) = id_map.ids(line);
                    if !missing.is_empty() {
                        tracing::warn!(
                            ?missing,
                            line,
                            "Piper TTS skipped unmapped IPA symbols"
                        );
                    }
                    if ids.len() <= 3 {
                        continue;
                    }
                    let seq_len = ids.len();
                    let input_t = Tensor::from_array(([1usize, seq_len], ids))?;
                    let lengths_arr = [seq_len as i64];
                    let lengths_t = ort::value::TensorRef::from_array_view(([1usize], lengths_arr.as_slice()))?;
                    let scales_arr = [scales.noise_scale, scales.length_scale, scales.noise_w];
                    let scales_t = ort::value::TensorRef::from_array_view(([3usize], scales_arr.as_slice()))?;

                    let outputs = session.run(ort::inputs![
                        "input" => input_t,
                        "input_lengths" => lengths_t,
                        "scales" => scales_t
                    ])?;
                    let (_shape, wav) = outputs[0]
                        .try_extract_tensor::<f32>()
                        .context("failed to extract Piper audio waveform")?;
                    let mut wav_vec = wav.to_vec();
                    if wav_vec.is_empty() {
                        continue;
                    }
                    apply_jarvis_voice_dsp(&mut wav_vec, *sample_rate);
                    let is_first = emitted == 0;
                    emitted += 1;
                    if !on_chunk(wav_vec, *sample_rate, is_first) {
                        return Ok(());
                    }
                }
                Ok(())
            }
            TtsBackend::Kokoro {
                session,
                input_ids_name,
                style_name,
                speed_name,
                vocab,
                voice_styles,
                voice_rows,
            } => {
                let ipa = self.phonemizer.phonemize(&clean, &self.options);
                let chunks = tokenize_ipa_chunks(&ipa, vocab);
                if chunks.is_empty() {
                    return Ok(());
                }

                let mut emitted = 0usize;
                for token_ids in chunks {
                    let seq_len = token_ids.len();
                    let raw_len = seq_len.saturating_sub(2).max(1);
                    let style_row = (raw_len - 1).min(voice_rows.saturating_sub(1));
                    let style_start = style_row * STYLE_DIM;
                    let style_slice = &voice_styles[style_start..style_start + STYLE_DIM];
                    let speed_arr = [speed_val];

                    let ids_t = Tensor::from_array(([1usize, seq_len], token_ids))?;
                    let style_t = ort::value::TensorRef::from_array_view(([1usize, STYLE_DIM], style_slice))?;
                    let speed_t = ort::value::TensorRef::from_array_view(([1usize], speed_arr.as_slice()))?;

                    let outputs = session.run(ort::inputs![
                        input_ids_name.as_str() => ids_t,
                        style_name.as_str() => style_t,
                        speed_name.as_str() => speed_t
                    ])?;

                    let (_shape, wav) = outputs[0]
                        .try_extract_tensor::<f32>()
                        .context("failed to extract Kokoro audio waveform")?;
                    let mut chunk_audio = wav.to_vec();
                    if chunk_audio.is_empty() {
                        continue;
                    }
                    apply_edge_fades(&mut chunk_audio, KOKORO_SAMPLE_RATE, 4.0, 8.0);
                    let is_first = emitted == 0;
                    emitted += 1;
                    if !on_chunk(chunk_audio, KOKORO_SAMPLE_RATE, is_first) {
                        return Ok(());
                    }
                }
                Ok(())
            }
        }
    }

    pub fn synthesize(&mut self, text: &str, speed: f32) -> Result<Vec<f32>> {
        let clean = sanitize_for_speech(text);
        if clean.is_empty() {
            return Ok(Vec::new());
        }

        let speed_val = speed.clamp(0.6, 1.8);

        match &mut self.backend {
            TtsBackend::Piper {
                session,
                id_map,
                sample_rate,
                noise_scale,
                length_scale,
                noise_w,
            } => {
                // Use uccharan's native Piper NFD per-sentence profile for crisp British RP cadence.
                let analysed = self.phonemizer.analyze(&clean, &self.options);
                let sentences = piper_sentences(&analysed);
                if sentences.is_empty() {
                    return Ok(Vec::new());
                }

                let mut full_audio = Vec::new();
                let multi_sentence = sentences.len() > 1;
                let scales =
                    piper_inference_scales(*noise_scale, *length_scale, *noise_w, speed_val);

                for (idx, line) in sentences.iter().enumerate() {
                    let (ids, missing) = id_map.ids(line);
                    if !missing.is_empty() {
                        tracing::warn!(
                            ?missing,
                            line,
                            "Piper TTS skipped unmapped IPA symbols"
                        );
                    }
                    if ids.len() <= 3 {
                        continue;
                    }
                    if idx > 0 && !full_audio.is_empty() {
                        let prev_end = sentences
                            .get(idx - 1)
                            .and_then(|s| s.trim_end().chars().last());
                        let pause_secs = match prev_end {
                            Some('?' | '!') => 0.22f32,
                            _ => 0.18f32,
                        };
                        let gap_samples = (*sample_rate as f32 * pause_secs) as usize;
                        full_audio.resize(full_audio.len() + gap_samples, 0.0);
                    }
                    let seq_len = ids.len();
                    let input_t = Tensor::from_array(([1usize, seq_len], ids))?;
                    let lengths_t = Tensor::from_array(([1usize], vec![seq_len as i64]))?;
                    let scales_t = Tensor::from_array((
                        [3usize],
                        vec![scales.noise_scale, scales.length_scale, scales.noise_w],
                    ))?;

                    let outputs = session.run(ort::inputs![
                        "input" => input_t,
                        "input_lengths" => lengths_t,
                        "scales" => scales_t
                    ])?;
                    let (_shape, wav) = outputs[0]
                        .try_extract_tensor::<f32>()
                        .context("failed to extract Piper audio waveform")?;
                    let start = full_audio.len();
                    full_audio.extend_from_slice(wav);
                    // Fade each sentence edge so VITS boundary discontinuities never click
                    // when sentence audio is concatenated with silence gaps.
                    if multi_sentence {
                        apply_edge_fades(&mut full_audio[start..], *sample_rate, 5.0, 10.0);
                    }
                }

                apply_jarvis_voice_dsp(&mut full_audio, *sample_rate);
                Ok(full_audio)
            }
            TtsBackend::Kokoro {
                session,
                input_ids_name,
                style_name,
                speed_name,
                vocab,
                voice_styles,
                voice_rows,
            } => {
                let ipa = self.phonemizer.phonemize(&clean, &self.options);
                let chunks = tokenize_ipa_chunks(&ipa, vocab);
                if chunks.is_empty() {
                    return Ok(Vec::new());
                }

                let mut full_audio = Vec::new();
                let gap_samples = (KOKORO_SAMPLE_RATE as f32 * 0.08) as usize;

                for (idx, token_ids) in chunks.into_iter().enumerate() {
                    if idx > 0 {
                        full_audio.resize(full_audio.len() + gap_samples, 0.0);
                    }
                    let seq_len = token_ids.len();
                    let raw_len = seq_len.saturating_sub(2).max(1);
                    let style_row = (raw_len - 1).min(voice_rows.saturating_sub(1));
                    let style_start = style_row * STYLE_DIM;
                    let style_vec = voice_styles[style_start..style_start + STYLE_DIM].to_vec();

                    let ids_t = Tensor::from_array(([1usize, seq_len], token_ids))?;
                    let style_t = Tensor::from_array(([1usize, STYLE_DIM], style_vec))?;
                    let speed_t = Tensor::from_array(([1usize], vec![speed_val]))?;

                    let outputs = session.run(ort::inputs![
                        input_ids_name.as_str() => ids_t,
                        style_name.as_str() => style_t,
                        speed_name.as_str() => speed_t
                    ])?;

                    let (_shape, wav) = outputs[0]
                        .try_extract_tensor::<f32>()
                        .context("failed to extract Kokoro audio waveform")?;
                    full_audio.extend_from_slice(wav);
                }

                Ok(full_audio)
            }
        }
    }
}
