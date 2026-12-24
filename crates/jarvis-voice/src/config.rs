//! Settings and local model path resolution for `jarvis-voice`.

use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};

#[cfg(feature = "harness")]
use bevy_ecs::prelude::Resource;
use serde::{Deserialize, Serialize};

/// Default location of pre-downloaded Jarvis models on this machine.
const FALLBACK_MODELS_DIR: &str = r"C:\Users\szala\Documents\progi\Jarvis\dist\Jarvis\models";

/// Settings read from `[jarvis_voice]` in `settings.toml`.
#[cfg_attr(feature = "harness", derive(Resource))]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct JarvisVoiceSettings {
    /// Directory containing `openwakeword/`, `vad/`, `whisper/`, `piper/`, and `kokoro/`.
    pub models_dir: Option<PathBuf>,
    /// Audio device settings.
    pub audio: AudioConfig,
    /// Wake-word detector settings.
    pub wake_word: WakeWordConfig,
    /// Voice activity detection settings.
    pub vad: VadConfig,
    /// Local Whisper STT settings.
    pub stt: SttConfig,
    /// Local Piper / Kokoro TTS settings.
    pub tts: TtsConfig,
    /// Keep listening briefly after a spoken reply for follow-up utterances.
    pub follow_up_enabled: bool,
}

impl Default for JarvisVoiceSettings {
    fn default() -> Self {
        Self {
            models_dir: None,
            audio: AudioConfig::default(),
            wake_word: WakeWordConfig::default(),
            vad: VadConfig::default(),
            stt: SttConfig::default(),
            tts: TtsConfig::default(),
            follow_up_enabled: true,
        }
    }
}

impl JarvisVoiceSettings {
    /// Resolves the effective models directory using settings, `<portable_root>/models`,
    /// `JARVIS_MODELS_DIR`, and the local Jarvis dist folder.
    pub fn resolve_models_dir(&self, portable_root: Option<&Path>) -> PathBuf {
        if let Some(dir) = &self.models_dir
            && !dir.as_os_str().is_empty()
        {
            if dir.is_relative()
                && let Some(root) = portable_root
            {
                return root.join(dir);
            }
            return dir.clone();
        }
        if let Some(root) = portable_root {
            let candidate = root.join("models");
            if candidate.is_dir() {
                return candidate;
            }
        }
        if let Some(env_dir) = std::env::var_os("JARVIS_MODELS_DIR")
            && !env_dir.is_empty()
        {
            return PathBuf::from(env_dir);
        }
        let fallback = PathBuf::from(FALLBACK_MODELS_DIR);
        if fallback.is_dir() {
            return fallback;
        }
        portable_root
            .map(|h| h.join("models"))
            .unwrap_or_else(|| PathBuf::from("models"))
    }

    /// Low-latency adjusted VAD configuration matching the standalone Jarvis app.
    pub fn effective_vad(&self) -> VadConfig {
        let mut vad = self.vad.clone();
        if self.stt.low_latency {
            vad.silence_ms = vad.silence_ms.min(350);
            vad.min_speech_ms = vad.min_speech_ms.min(120);
            vad.pre_roll_ms = vad.pre_roll_ms.min(200);
            vad.follow_up_wait_ms = vad.follow_up_wait_ms.min(3500);
        }
        vad
    }
}

/// Audio device selection settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AudioConfig {
    /// Optional microphone device name substring.
    pub input_device: Option<String>,
    /// Optional speaker device name substring.
    pub output_device: Option<String>,
    /// Automatically re-open streams when the OS default device changes.
    pub auto_switch_devices: bool,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            input_device: None,
            output_device: None,
            auto_switch_devices: true,
        }
    }
}

/// openWakeWord detector configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WakeWordConfig {
    /// Enable wake-word gating.
    pub enabled: bool,
    /// Primary "Hey Jarvis" classifier threshold.
    pub threshold: f32,
    /// Bare "Jarvis" alias classifier threshold.
    pub jarvis_alias_threshold: f32,
    /// Minimum milliseconds between wake triggers.
    pub cooldown_ms: u64,
    /// Consecutive 80 ms frames required above threshold.
    pub consecutive_frames: usize,
}

impl Default for WakeWordConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold: 0.5,
            jarvis_alias_threshold: 0.25,
            cooldown_ms: 2000,
            consecutive_frames: 1,
        }
    }
}

/// Silero VAD configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VadConfig {
    /// Speech probability threshold in `0.0..=1.0`.
    pub speech_threshold: f32,
    /// Trailing silence needed to end an utterance.
    pub silence_ms: u64,
    /// Hard cap on a single utterance length.
    pub max_utterance_secs: u64,
    /// Pre-roll audio retained before speech onset.
    pub pre_roll_ms: u64,
    /// Minimum speech length to emit an utterance.
    pub min_speech_ms: u64,
    /// Timeout waiting for speech after wake word.
    pub initial_wait_ms: u64,
    /// Timeout waiting for follow-up speech after a reply finishes.
    pub follow_up_wait_ms: u64,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            speech_threshold: 0.5,
            silence_ms: 800,
            max_utterance_secs: 20,
            pre_roll_ms: 350,
            min_speech_ms: 200,
            initial_wait_ms: 4500,
            follow_up_wait_ms: 5000,
        }
    }
}

/// Preferred hardware execution provider for Whisper ONNX.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SttComputeDevice {
    /// Intel OpenVINO NPU primary, DirectML GPU secondary, CPU fallback.
    #[default]
    Auto,
    /// Intel OpenVINO NPU primary, CPU fallback.
    Npu,
    /// DirectML GPU primary, CPU fallback.
    Gpu,
    /// CPU only.
    Cpu,
}

/// Local Whisper speech-to-text configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SttConfig {
    /// Hugging Face repo ID mapped to `<models_dir>/whisper/<org>__<name>`.
    pub repo_id: String,
    /// Language code (for example `"en"`).
    pub language: String,
    /// Preferred compute backend for Whisper ONNX.
    pub compute_device: SttComputeDevice,
    /// Tighten VAD timing for faster turn-taking.
    pub low_latency: bool,
    /// Extra proper nouns appended to the Whisper decoder prompt.
    pub custom_vocabulary: Vec<String>,
}

impl Default for SttConfig {
    fn default() -> Self {
        Self {
            repo_id: "openai/whisper-small.en".to_owned(),
            language: "en".to_owned(),
            compute_device: SttComputeDevice::Auto,
            low_latency: false,
            custom_vocabulary: Vec::new(),
        }
    }
}

/// Local TTS configuration (Piper or Kokoro).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TtsConfig {
    /// Speak replies aloud when true.
    pub enabled: bool,
    /// Voice identifier: `"jarvis_piper_high"`, `"bm_daniel"`, or `"bm_george"`.
    pub voice: String,
    /// Playback speaking rate multiplier.
    pub speed: f32,
    /// Output volume in `0.0..=1.5`.
    pub volume: f32,
}

impl Default for TtsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            voice: "jarvis_piper_high".to_owned(),
            speed: 1.05,
            volume: 0.9,
        }
    }
}

/// Resolved local model paths beneath `models_dir`.
#[derive(Debug, Clone)]
pub struct ModelPaths {
    pub mel_onnx: PathBuf,
    pub embedding_onnx: PathBuf,
    pub primary_wake_onnx: PathBuf,
    pub alias_wake_onnx: Option<PathBuf>,
    pub vad_onnx: PathBuf,
    pub whisper_dir: PathBuf,
    pub piper_onnx: PathBuf,
    pub piper_config: PathBuf,
    pub kokoro_onnx: PathBuf,
    pub kokoro_tokenizer: PathBuf,
    pub kokoro_voice: PathBuf,
}

impl ModelPaths {
    /// Resolves all model file paths under `root` for `settings`.
    pub fn resolve(root: &Path, settings: &JarvisVoiceSettings) -> Self {
        let oww = root.join("openwakeword");
        let primary_wake_onnx = {
            let hey = oww.join("hey_jarvis_v0.1.onnx");
            if hey.is_file() {
                hey
            } else {
                oww.join("jarvis_v2.onnx")
            }
        };
        let alias_wake_onnx = ["djar_vis.onnx", "jarvis_v2.onnx"]
            .into_iter()
            .map(|name| oww.join(name))
            .find(|path| path.is_file() && path != &primary_wake_onnx);

        let whisper_dir = {
            let slug = settings.stt.repo_id.replace('/', "__");
            let preferred = root.join("whisper").join(slug);
            if preferred.is_dir() {
                preferred
            } else {
                let small = root.join("whisper").join("openai__whisper-small.en");
                if small.is_dir() {
                    small
                } else {
                    root.join("whisper").join("openai__whisper-base.en")
                }
            }
        };

        let piper_dir = root.join("piper");
        let piper_onnx = piper_dir.join("jarvis-high.onnx");
        let piper_config = piper_dir.join("jarvis-high.onnx.json");

        let kokoro_dir = root.join("kokoro");
        let kokoro_voice_file = if settings.tts.voice == "bm_george" {
            "bm_george.bin"
        } else {
            "bm_daniel.bin"
        };

        Self {
            mel_onnx: oww.join("melspectrogram.onnx"),
            embedding_onnx: oww.join("embedding_model.onnx"),
            primary_wake_onnx,
            alias_wake_onnx,
            vad_onnx: root.join("vad").join("silero_vad.onnx"),
            whisper_dir,
            piper_onnx,
            piper_config,
            kokoro_onnx: kokoro_dir.join("model_quantized.onnx"),
            kokoro_tokenizer: kokoro_dir.join("tokenizer.json"),
            kokoro_voice: kokoro_dir.join("voices").join(kokoro_voice_file),
        }
    }
}

static OPENVINO_CACHE_DIR: OnceLock<RwLock<Option<PathBuf>>> = OnceLock::new();

/// Sets the OpenVINO cache directory used by `ort_env`.
pub fn set_openvino_cache_dir(dir: PathBuf) {
    let cell = OPENVINO_CACHE_DIR.get_or_init(|| RwLock::new(None));
    if let Ok(mut guard) = cell.write() {
        *guard = Some(dir);
    }
}

/// Returns the OpenVINO cache directory.
pub fn openvino_cache_dir() -> PathBuf {
    if let Some(cell) = OPENVINO_CACHE_DIR.get()
        && let Ok(guard) = cell.read()
        && let Some(dir) = guard.as_ref()
    {
        return dir.clone();
    }
    std::env::temp_dir().join("jarvis-openvino-cache")
}
