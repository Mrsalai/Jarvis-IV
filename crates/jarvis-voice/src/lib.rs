//! Local Windows voice and wake-word crate for J.A.R.V.I.S.
//!
//! Integrates openWakeWord (`hey_jarvis_v0.1.onnx` / `djar_vis.onnx` /
//! `jarvis_v2.onnx`), Silero VAD v5/v4, local Whisper ONNX/NPU STT, and Piper
//! (`jarvis-high.onnx`) / Kokoro 24 kHz TTS with streaming turns, barge-in
//! cancellation, and spoken approval parsing.

pub mod audio;
pub mod config;
pub mod models;
pub mod ort_env;
pub mod stt;
pub mod tts;
pub mod vad;
pub mod wakeword;
pub mod worker;

pub use audio::chimes::ChimeKind;
pub use config::{
    AudioConfig, JarvisVoiceSettings, ModelPaths, SttComputeDevice, SttConfig, TtsConfig,
    VadConfig, WakeWordConfig,
};
pub use models::{
    DownloadEvent, DownloadProgress, ModelDownloadHandle, ModelSpec, build_download_specs,
    embedding_download_specs, ensure_portable_onnxruntime, missing_download_specs,
    spawn_bundle_models, spawn_embedding_download, spawn_model_download, whisper_onnx_repo,
    whisper_slug,
};
pub use tts::SentenceChunker;
pub use wakeword::{
    DEFAULT_GOODBYE_THRESHOLD, is_interrupt_sleep_phrase,
    is_interrupt_sleep_phrase_with_threshold, is_resume_phrase, is_sleep_phrase,
    is_sleep_phrase_with_threshold, is_standby_sleep_phrase,
    is_standby_sleep_phrase_with_threshold,
};
pub use worker::{VoiceCommand, VoiceEvent, VoiceHandle, WakeCallback};

#[cfg(test)]
mod tests;

/// Parses a spoken reply to an approval prompt into `Some(true)` (allow),
/// `Some(false)` (deny), or `None` (ambiguous).
pub fn parse_voice_approval(text: &str) -> Option<bool> {
    let normalized: String = text
        .to_ascii_lowercase()
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '\'' || c == '\u{2019}' {
                if c == '\u{2019}' { '\'' } else { c }
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let cleaned = normalized.as_str();
    if cleaned.is_empty() {
        return None;
    }

    const DENY_PHRASES: &[&str] = &[
        "no",
        "nope",
        "deny",
        "cancel",
        "stop",
        "abort",
        "dont",
        "don't",
        "never mind",
        "nevermind",
        "negative",
    ];
    const ALLOW_PHRASES: &[&str] = &[
        "yes",
        "yeah",
        "yep",
        "allow",
        "approve",
        "confirm",
        "do it",
        "go ahead",
        "proceed",
        "sure",
        "ok",
        "okay",
        "affirmative",
    ];

    let matches_prefix = |phrase: &str| {
        cleaned
            .strip_prefix(phrase)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with(' '))
    };
    if DENY_PHRASES.iter().copied().any(matches_prefix) {
        return Some(false);
    }
    if ALLOW_PHRASES.iter().copied().any(matches_prefix) {
        return Some(true);
    }
    None
}
