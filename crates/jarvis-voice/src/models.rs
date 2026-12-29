//! Local voice model catalog, resumable HTTP downloader, and portable bundler.

use std::collections::HashSet;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use crossbeam_channel::{Receiver, Sender, unbounded};
use futures::StreamExt;
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

use crate::config::JarvisVoiceSettings;

/// Official openWakeWord v0.5.1 mel-spectrogram front-end.
pub const OWW_MEL_URL: &str =
    "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/melspectrogram.onnx";
/// Official openWakeWord v0.5.1 embedding model.
pub const OWW_EMBEDDING_URL: &str =
    "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/embedding_model.onnx";
/// Official openWakeWord v0.5.1 "Hey Jarvis" classifier.
pub const OWW_HEY_JARVIS_URL: &str =
    "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/hey_jarvis_v0.1.onnx";
/// Community-trained bare "Jarvis" openWakeWord alias classifier.
pub const OWW_JARVIS_ALIAS_URL: &str =
    "https://raw.githubusercontent.com/fwartner/home-assistant-wakewords-collection/main/en/jarvis/djar_vis.onnx";
/// Silero VAD ONNX model.
pub const SILERO_VAD_URL: &str =
    "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx";
/// Movie-accurate Piper J.A.R.V.I.S. HD ONNX model.
pub const PIPER_JARVIS_MODEL_URL: &str =
    "https://huggingface.co/vishalrao8/piper-jarvis-high/resolve/main/en_GB-jarvis-high.onnx";
/// Piper J.A.R.V.I.S. HD voice config JSON.
pub const PIPER_JARVIS_CONFIG_URL: &str =
    "https://huggingface.co/vishalrao8/piper-jarvis-high/resolve/main/en_GB-jarvis-high.onnx.json";
/// Kokoro 82M quantized British TTS ONNX model.
pub const KOKORO_MODEL_URL: &str =
    "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/onnx/model_quantized.onnx";
/// Kokoro tokenizer JSON.
pub const KOKORO_TOKENIZER_URL: &str =
    "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/tokenizer.json";
/// Kokoro `bm_daniel` voice style embedding.
pub const KOKORO_VOICE_DANIEL_URL: &str =
    "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/voices/bm_daniel.bin";
/// Kokoro `bm_george` voice style embedding.
pub const KOKORO_VOICE_GEORGE_URL: &str =
    "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/voices/bm_george.bin";
/// Optional quantized INT8 sentence embedding model for hybrid semantic memory recall.
pub const EMBEDDING_MODEL_URL: &str =
    "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model_quantized.onnx";
/// Tokenizer for the optional sentence embedding model.
pub const EMBEDDING_TOKENIZER_URL: &str =
    "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/tokenizer.json";

/// One downloadable/bundlable model file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSpec {
    pub label: String,
    pub group: &'static str,
    pub url: String,
    pub dest: PathBuf,
}

/// Snapshot of progress for an active download or bundle operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadProgress {
    pub completed_files: usize,
    pub total_files: usize,
    pub current_label: String,
    pub file_downloaded: u64,
    pub file_total: Option<u64>,
}

/// Events emitted by [`ModelDownloadHandle`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DownloadEvent {
    Started {
        total_files: usize,
    },
    Progress(DownloadProgress),
    FileCompleted {
        label: String,
        completed_files: usize,
        total_files: usize,
    },
    Finished {
        transferred_files: usize,
        target_dir: PathBuf,
    },
    Cancelled,
    Failed(String),
}

/// Background handle for a model download or local bundle copy.
pub struct ModelDownloadHandle {
    rx: Receiver<DownloadEvent>,
    cancel: Arc<AtomicBool>,
    finished: Arc<AtomicBool>,
}

impl ModelDownloadHandle {
    /// Drains all currently queued events without blocking.
    pub fn drain_events(&self) -> Vec<DownloadEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.rx.try_recv() {
            out.push(ev);
        }
        out
    }

    /// Signals the background worker to stop after the current chunk.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    /// Returns `true` once the background worker has exited.
    pub fn is_finished(&self) -> bool {
        self.finished.load(Ordering::SeqCst)
    }
}

/// Converts a Hugging Face repo ID (`openai/whisper-small.en`) into its local directory slug.
pub fn whisper_slug(repo_id: &str) -> String {
    repo_id.trim().replace('/', "__")
}

/// Maps an OpenAI Whisper / Distil-Whisper / Moonshine repo ID to its corresponding ONNX repo.
pub fn whisper_onnx_repo(repo_id: &str) -> Option<String> {
    let trimmed = repo_id.trim();
    if let Some(model_name) = trimmed.strip_prefix("openai/whisper-")
        && !model_name.is_empty()
    {
        return Some(format!("onnx-community/whisper-{model_name}"));
    }
    if trimmed.starts_with("distil-whisper/distil-")
        || trimmed.starts_with("onnx-community/whisper-")
        || trimmed.starts_with("onnx-community/distil-")
        || trimmed.starts_with("Workmind/moonshine-")
        || trimmed.starts_with("Immortalizer/moonshine-")
        || trimmed.starts_with("onnx-community/moonshine-")
        || trimmed.starts_with("istupakov/parakeet-")
    {
        return Some(trimmed.to_owned());
    }
    None
}

/// Builds the full list of model files managed by the Setup Wizard.
pub fn build_download_specs(
    models_dir: &Path,
    settings: &JarvisVoiceSettings,
    include_kokoro: bool,
) -> Vec<ModelSpec> {
    let oww_dir = models_dir.join("openwakeword");
    let vad_dir = models_dir.join("vad");
    let piper_dir = models_dir.join("piper");
    let kokoro_dir = models_dir.join("kokoro");
    let repo = settings.stt.repo_id.trim();
    let whisper_repo = if repo.is_empty() {
        "istupakov/parakeet-tdt-0.6b-v2-onnx"
    } else {
        repo
    };
    let whisper_dir = models_dir.join("whisper").join(whisper_slug(whisper_repo));
    let stt_name = if whisper_repo.to_ascii_lowercase().contains("parakeet") {
        "Parakeet TDT"
    } else if whisper_repo.to_ascii_lowercase().contains("moonshine") {
        "Moonshine"
    } else {
        "Whisper"
    };

    let mut specs = vec![
        ModelSpec {
            label: "Wake Word Mel-Spectrogram".to_owned(),
            group: "Wake Word",
            url: OWW_MEL_URL.to_owned(),
            dest: oww_dir.join("melspectrogram.onnx"),
        },
        ModelSpec {
            label: "Wake Word Embedding Model".to_owned(),
            group: "Wake Word",
            url: OWW_EMBEDDING_URL.to_owned(),
            dest: oww_dir.join("embedding_model.onnx"),
        },
        ModelSpec {
            label: "Hey Jarvis Wake Word".to_owned(),
            group: "Wake Word",
            url: OWW_HEY_JARVIS_URL.to_owned(),
            dest: oww_dir.join("hey_jarvis_v0.1.onnx"),
        },
        ModelSpec {
            label: "Jarvis Alias Wake Word (djar_vis)".to_owned(),
            group: "Wake Word",
            url: OWW_JARVIS_ALIAS_URL.to_owned(),
            dest: oww_dir.join("djar_vis.onnx"),
        },
        ModelSpec {
            label: "Silero VAD".to_owned(),
            group: "Voice Activity (VAD)",
            url: SILERO_VAD_URL.to_owned(),
            dest: vad_dir.join("silero_vad.onnx"),
        },
    ];

    if whisper_repo == "istupakov/parakeet-tdt-0.6b-v2-onnx" {
        let onnx_dir = whisper_dir.join("onnx");
        specs.push(ModelSpec {
            label: "Parakeet TDT Config".to_owned(),
            group: "Speech Recognition (STT)",
            url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/main/config.json".to_owned(),
            dest: whisper_dir.join("config.json"),
        });
        specs.push(ModelSpec {
            label: "Parakeet TDT Vocab".to_owned(),
            group: "Speech Recognition (STT)",
            url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/main/vocab.txt".to_owned(),
            dest: whisper_dir.join("vocab.txt"),
        });
        specs.push(ModelSpec {
            label: "Parakeet TDT Preprocessor (nemo128.onnx)".to_owned(),
            group: "Speech Recognition (STT)",
            url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/main/nemo128.onnx".to_owned(),
            dest: onnx_dir.join("nemo128.onnx"),
        });
        specs.push(ModelSpec {
            label: "Parakeet TDT ONNX Encoder (INT8)".to_owned(),
            group: "Speech Recognition (STT)",
            url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/main/encoder-model.int8.onnx".to_owned(),
            dest: onnx_dir.join("encoder-model.int8.onnx"),
        });
        specs.push(ModelSpec {
            label: "Parakeet TDT ONNX Decoder/Joint (INT8)".to_owned(),
            group: "Speech Recognition (STT)",
            url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/main/decoder_joint-model.int8.onnx".to_owned(),
            dest: onnx_dir.join("decoder_joint-model.int8.onnx"),
        });
    } else if whisper_repo == "Immortalizer/moonshine-streaming-medium-onnx" {
        let onnx_dir = whisper_dir.join("onnx");
        specs.push(ModelSpec {
            label: "Moonshine Config".to_owned(),
            group: "Speech Recognition (STT)",
            url: "https://huggingface.co/Mazino0/moonshine-streaming-medium-onnx/resolve/main/config.json".to_owned(),
            dest: whisper_dir.join("config.json"),
        });
        specs.push(ModelSpec {
            label: "Moonshine Tokenizer".to_owned(),
            group: "Speech Recognition (STT)",
            url: "https://huggingface.co/Immortalizer/moonshine-streaming-medium-onnx/resolve/main/tokenizer.json".to_owned(),
            dest: whisper_dir.join("tokenizer.json"),
        });
        specs.push(ModelSpec {
            label: "Moonshine ONNX Encoder (Immortalizer/moonshine-streaming-medium-onnx)".to_owned(),
            group: "Speech Recognition (STT)",
            url: "https://huggingface.co/Immortalizer/moonshine-streaming-medium-onnx/resolve/main/encoder_model_quantized.onnx".to_owned(),
            dest: onnx_dir.join("encoder_model_quantized.onnx"),
        });
        specs.push(ModelSpec {
            label: "Moonshine ONNX Merged Decoder (Immortalizer/moonshine-streaming-medium-onnx)".to_owned(),
            group: "Speech Recognition (STT)",
            url: "https://huggingface.co/Immortalizer/moonshine-streaming-medium-onnx/resolve/main/decoder_model_merged_quantized.onnx".to_owned(),
            dest: onnx_dir.join("decoder_model_merged_quantized.onnx"),
        });
    } else {
        specs.push(ModelSpec {
            label: format!("{stt_name} Config"),
            group: "Speech Recognition (STT)",
            url: format!("https://huggingface.co/{whisper_repo}/resolve/main/config.json"),
            dest: whisper_dir.join("config.json"),
        });
        specs.push(ModelSpec {
            label: format!("{stt_name} Tokenizer"),
            group: "Speech Recognition (STT)",
            url: format!("https://huggingface.co/{whisper_repo}/resolve/main/tokenizer.json"),
            dest: whisper_dir.join("tokenizer.json"),
        });
        if let Some(onnx_repo) = whisper_onnx_repo(whisper_repo) {
            let onnx_dir = whisper_dir.join("onnx");
            specs.push(ModelSpec {
                label: format!("{stt_name} ONNX Encoder ({onnx_repo})"),
                group: "Speech Recognition (STT)",
                url: format!(
                    "https://huggingface.co/{onnx_repo}/resolve/main/onnx/encoder_model_quantized.onnx"
                ),
                dest: onnx_dir.join("encoder_model_quantized.onnx"),
            });
            specs.push(ModelSpec {
                label: format!("{stt_name} ONNX Merged Decoder ({onnx_repo})"),
                group: "Speech Recognition (STT)",
                url: format!(
                    "https://huggingface.co/{onnx_repo}/resolve/main/onnx/decoder_model_merged_quantized.onnx"
                ),
                dest: onnx_dir.join("decoder_model_merged_quantized.onnx"),
            });
        } else {
            specs.push(ModelSpec {
                label: format!("{stt_name} Weights ({whisper_repo})"),
                group: "Speech Recognition (STT)",
                url: format!("https://huggingface.co/{whisper_repo}/resolve/main/model.safetensors"),
                dest: whisper_dir.join("model.safetensors"),
            });
        }
    }

    specs.push(ModelSpec {
        label: "Piper JARVIS High Voice (ONNX)".to_owned(),
        group: "British Voice (TTS)",
        url: PIPER_JARVIS_MODEL_URL.to_owned(),
        dest: piper_dir.join("jarvis-high.onnx"),
    });
    specs.push(ModelSpec {
        label: "Piper JARVIS High Voice Config".to_owned(),
        group: "British Voice (TTS)",
        url: PIPER_JARVIS_CONFIG_URL.to_owned(),
        dest: piper_dir.join("jarvis-high.onnx.json"),
    });

    if include_kokoro {
        specs.push(ModelSpec {
            label: "Kokoro TTS Model (Quantized)".to_owned(),
            group: "British Voice (TTS)",
            url: KOKORO_MODEL_URL.to_owned(),
            dest: kokoro_dir.join("model_quantized.onnx"),
        });
        specs.push(ModelSpec {
            label: "Kokoro Tokenizer".to_owned(),
            group: "British Voice (TTS)",
            url: KOKORO_TOKENIZER_URL.to_owned(),
            dest: kokoro_dir.join("tokenizer.json"),
        });
        specs.push(ModelSpec {
            label: "Kokoro Voice (bm_daniel)".to_owned(),
            group: "British Voice (TTS)",
            url: KOKORO_VOICE_DANIEL_URL.to_owned(),
            dest: kokoro_dir.join("voices").join("bm_daniel.bin"),
        });
        specs.push(ModelSpec {
            label: "Kokoro Voice (bm_george)".to_owned(),
            group: "British Voice (TTS)",
            url: KOKORO_VOICE_GEORGE_URL.to_owned(),
            dest: kokoro_dir.join("voices").join("bm_george.bin"),
        });
    }

    specs
}

/// Returns only the specs whose destination files are missing or empty.
pub fn missing_download_specs(
    models_dir: &Path,
    settings: &JarvisVoiceSettings,
    include_kokoro: bool,
) -> Vec<ModelSpec> {
    build_download_specs(models_dir, settings, include_kokoro)
        .into_iter()
        .filter(|spec| !file_present(&spec.dest))
        .collect()
}

/// Ensures `onnxruntime.dll` is copied beside `jarvis.exe` (inside `home_root`) on Windows
/// if a system or WinML copy is available.
pub fn ensure_portable_onnxruntime(home_root: &Path) -> Option<String> {
    #[cfg(target_os = "windows")]
    {
        let dest = home_root.join("onnxruntime.dll");
        if file_present(&dest) {
            return None;
        }
        let src = crate::ort_env::onnxruntime_dll_path()?;
        let same_file = src == dest
            || std::fs::canonicalize(&src)
                .ok()
                .zip(std::fs::canonicalize(&dest).ok())
                .is_some_and(|(a, b)| a == b);
        if same_file {
            return None;
        }
        let _ = std::fs::create_dir_all(home_root);
        match std::fs::copy(&src, &dest) {
            Ok(_) => {
                // Copy sibling runtime DLLs (e.g. DirectML / providers shared) when present.
                if let Some(src_dir) = src.parent() {
                    for sibling in ["onnxruntime_providers_shared.dll", "DirectML.dll"] {
                        let sib_src = src_dir.join(sibling);
                        let sib_dst = home_root.join(sibling);
                        if sib_src.is_file() && !file_present(&sib_dst) {
                            let _ = std::fs::copy(&sib_src, &sib_dst);
                        }
                    }
                }
                Some(format!(
                    "Bundled onnxruntime.dll from {} into {}",
                    src.display(),
                    dest.display()
                ))
            }
            Err(err) => Some(format!(
                "Could not bundle onnxruntime.dll from {}: {err}",
                src.display()
            )),
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = home_root;
        None
    }
}

/// Returns the downloadable model specs for the optional local semantic embedding model.
pub fn embedding_download_specs(models_dir: &Path) -> Vec<ModelSpec> {
    let emb_dir = models_dir.join("embeddings").join("all-MiniLM-L6-v2");
    vec![
        ModelSpec {
            label: "Semantic Memory Model (all-MiniLM-L6-v2 INT8)".to_owned(),
            group: "Memory Embeddings",
            url: EMBEDDING_MODEL_URL.to_owned(),
            dest: emb_dir.join("model_quantized.onnx"),
        },
        ModelSpec {
            label: "Semantic Memory Tokenizer".to_owned(),
            group: "Memory Embeddings",
            url: EMBEDDING_TOKENIZER_URL.to_owned(),
            dest: emb_dir.join("tokenizer.json"),
        },
    ]
}

/// Spawns a background thread that downloads the optional local semantic embedding model
/// (`all-MiniLM-L6-v2` INT8 + tokenizer) into `models_dir/embeddings/all-MiniLM-L6-v2/`.
pub fn spawn_embedding_download(models_dir: PathBuf) -> ModelDownloadHandle {
    let (tx, rx) = unbounded();
    let cancel = Arc::new(AtomicBool::new(false));
    let finished = Arc::new(AtomicBool::new(false));

    let cancel_bg = Arc::clone(&cancel);
    let finished_bg = Arc::clone(&finished);
    let tx_bg = tx.clone();

    let spawn_res = std::thread::Builder::new()
        .name("jarvis-embedding-download".to_owned())
        .spawn(move || {
            let outcome = run_specs_download_worker(
                &models_dir,
                embedding_download_specs(&models_dir),
                &cancel_bg,
                &tx_bg,
            );
            if let Err(err) = outcome {
                if cancel_bg.load(Ordering::SeqCst) {
                    let _ = tx_bg.send(DownloadEvent::Cancelled);
                } else {
                    let _ = tx_bg.send(DownloadEvent::Failed(format!("{err:#}")));
                }
            }
            finished_bg.store(true, Ordering::SeqCst);
        });

    if let Err(err) = spawn_res {
        let _ = tx.send(DownloadEvent::Failed(format!(
            "failed to spawn embedding download thread: {err}"
        )));
        finished.store(true, Ordering::SeqCst);
    }

    ModelDownloadHandle {
        rx,
        cancel,
        finished,
    }
}

fn run_specs_download_worker(
    models_dir: &Path,
    all_specs: Vec<ModelSpec>,
    cancel: &AtomicBool,
    tx: &Sender<DownloadEvent>,
) -> Result<()> {
    let missing: Vec<ModelSpec> = all_specs
        .into_iter()
        .filter(|spec| !file_present(&spec.dest))
        .collect();
    if missing.is_empty() {
        let _ = tx.send(DownloadEvent::Finished {
            transferred_files: 0,
            target_dir: models_dir.to_path_buf(),
        });
        return Ok(());
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("failed to create download runtime")?;

    rt.block_on(async move {
        let client = reqwest::Client::builder()
            .user_agent("jarvis-standalone/0.1")
            .connect_timeout(Duration::from_secs(20))
            .read_timeout(Duration::from_secs(90))
            .build()
            .context("failed to build HTTP client for model downloads")?;

        let total_files = missing.len();
        let _ = tx.send(DownloadEvent::Started { total_files });

        for (idx, spec) in missing.iter().enumerate() {
            if cancel.load(Ordering::SeqCst) {
                let _ = tx.send(DownloadEvent::Cancelled);
                return Ok(());
            }
            download_one_file(&client, spec, idx, total_files, cancel, tx).await?;
            let _ = tx.send(DownloadEvent::FileCompleted {
                label: spec.label.clone(),
                completed_files: idx + 1,
                total_files,
            });
        }

        let _ = tx.send(DownloadEvent::Finished {
            transferred_files: total_files,
            target_dir: models_dir.to_path_buf(),
        });
        Ok(())
    })
}

/// Spawns a background thread that sequentially downloads all missing voice models into `models_dir`.
pub fn spawn_model_download(
    models_dir: PathBuf,
    settings: JarvisVoiceSettings,
    include_kokoro: bool,
) -> ModelDownloadHandle {
    let (tx, rx) = unbounded();
    let cancel = Arc::new(AtomicBool::new(false));
    let finished = Arc::new(AtomicBool::new(false));

    let cancel_bg = Arc::clone(&cancel);
    let finished_bg = Arc::clone(&finished);
    let tx_bg = tx.clone();

    let spawn_res = std::thread::Builder::new()
        .name("jarvis-model-download".to_owned())
        .spawn(move || {
            let outcome =
                run_download_worker(&models_dir, &settings, include_kokoro, &cancel_bg, &tx_bg);
            if let Err(err) = outcome {
                if cancel_bg.load(Ordering::SeqCst) {
                    let _ = tx_bg.send(DownloadEvent::Cancelled);
                } else {
                    let _ = tx_bg.send(DownloadEvent::Failed(format!("{err:#}")));
                }
            }
            finished_bg.store(true, Ordering::SeqCst);
        });

    if let Err(err) = spawn_res {
        let _ = tx.send(DownloadEvent::Failed(format!(
            "failed to spawn model download thread: {err}"
        )));
        finished.store(true, Ordering::SeqCst);
    }

    ModelDownloadHandle {
        rx,
        cancel,
        finished,
    }
}

/// Spawns a background thread that bundles existing model files from `source_dir` into `target_dir`.
pub fn spawn_bundle_models(
    source_dir: PathBuf,
    target_dir: PathBuf,
    settings: JarvisVoiceSettings,
    include_kokoro: bool,
) -> ModelDownloadHandle {
    let (tx, rx) = unbounded();
    let cancel = Arc::new(AtomicBool::new(false));
    let finished = Arc::new(AtomicBool::new(false));

    let cancel_bg = Arc::clone(&cancel);
    let finished_bg = Arc::clone(&finished);
    let tx_bg = tx.clone();

    let spawn_res = std::thread::Builder::new()
        .name("jarvis-model-bundle".to_owned())
        .spawn(move || {
            let outcome = run_bundle_worker(
                &source_dir,
                &target_dir,
                &settings,
                include_kokoro,
                &cancel_bg,
                &tx_bg,
            );
            if let Err(err) = outcome {
                if cancel_bg.load(Ordering::SeqCst) {
                    let _ = tx_bg.send(DownloadEvent::Cancelled);
                } else {
                    let _ = tx_bg.send(DownloadEvent::Failed(format!("{err:#}")));
                }
            }
            finished_bg.store(true, Ordering::SeqCst);
        });

    if let Err(err) = spawn_res {
        let _ = tx.send(DownloadEvent::Failed(format!(
            "failed to spawn model bundle thread: {err}"
        )));
        finished.store(true, Ordering::SeqCst);
    }

    ModelDownloadHandle {
        rx,
        cancel,
        finished,
    }
}

fn run_download_worker(
    models_dir: &Path,
    settings: &JarvisVoiceSettings,
    include_kokoro: bool,
    cancel: &AtomicBool,
    tx: &Sender<DownloadEvent>,
) -> Result<()> {
    let specs = build_download_specs(models_dir, settings, include_kokoro);
    run_specs_download_worker(models_dir, specs, cancel, tx)
}

async fn download_one_file(
    client: &reqwest::Client,
    spec: &ModelSpec,
    completed_files: usize,
    total_files: usize,
    cancel: &AtomicBool,
    tx: &Sender<DownloadEvent>,
) -> Result<()> {
    if file_present(&spec.dest) {
        return Ok(());
    }

    if let Some(parent) = spec.dest.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }

    let part_path = partial_download_path(&spec.dest);
    let part_etag_path = part_path.with_extension("part.etag");

    for attempt in 0..2 {
        if cancel.load(Ordering::SeqCst) {
            bail!("download cancelled");
        }

        let existing = std::fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
        let mut request = client.get(&spec.url);
        if existing > 0 && attempt == 0 {
            request = request.header(reqwest::header::RANGE, format!("bytes={existing}-"));
            if let Ok(saved_etag) = std::fs::read_to_string(&part_etag_path) {
                let etag = saved_etag.trim();
                if !etag.is_empty() {
                    request = request.header(reqwest::header::IF_RANGE, etag);
                }
            }
        }

        let response = request
            .send()
            .await
            .with_context(|| format!("failed to fetch {} from {}", spec.label, spec.url))?;

        let status = response.status();
        let status_code = status.as_u16();
        let (start_offset, append) = if status_code == 206 && existing > 0 && attempt == 0 {
            let expected_prefix = format!("bytes {existing}-");
            let range_ok = response
                .headers()
                .get(reqwest::header::CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v.trim().to_ascii_lowercase().starts_with(&expected_prefix));
            if !range_ok {
                let _ = tokio::fs::remove_file(&part_path).await;
                let _ = tokio::fs::remove_file(&part_etag_path).await;
                continue;
            }
            (existing, true)
        } else if status_code == 200 {
            if let Some(etag) = response
                .headers()
                .get(reqwest::header::ETAG)
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let _ = std::fs::write(&part_etag_path, format!("{etag}\n"));
            } else {
                let _ = tokio::fs::remove_file(&part_etag_path).await;
            }
            (0u64, false)
        } else if status_code == 416 && existing > 0 && attempt == 0 {
            let _ = tokio::fs::remove_file(&part_path).await;
            let _ = tokio::fs::remove_file(&part_etag_path).await;
            continue;
        } else {
            bail!(
                "download failed for {} (HTTP {}) from {}",
                spec.label,
                status,
                spec.url
            );
        };

        let expected_sha256 = expected_sha256_from_headers(response.headers());
        let total = response
            .content_length()
            .map(|remaining| remaining.saturating_add(start_offset));

        let mut file = if append {
            tokio::fs::OpenOptions::new()
                .append(true)
                .open(&part_path)
                .await
                .with_context(|| format!("failed to open partial file {}", part_path.display()))?
        } else {
            tokio::fs::File::create(&part_path)
                .await
                .with_context(|| format!("failed to create temp file {}", part_path.display()))?
        };

        let mut downloaded = start_offset;
        let mut last_reported = start_offset;
        let _ = tx.send(DownloadEvent::Progress(DownloadProgress {
            completed_files,
            total_files,
            current_label: spec.label.clone(),
            file_downloaded: downloaded,
            file_total: total,
        }));

        let mut hasher = if !append { Some(Sha256::new()) } else { None };
        let mut body = response.bytes_stream();
        let mut stream_retry = false;
        while let Some(chunk_res) = body.next().await {
            if cancel.load(Ordering::SeqCst) {
                drop(file);
                bail!("download cancelled");
            }
            let chunk = match chunk_res {
                Ok(c) => c,
                Err(err) => {
                    if attempt == 0 {
                        tracing::warn!(
                            error = %err,
                            label = %spec.label,
                            "transient stream error during model download; retrying"
                        );
                        stream_retry = true;
                        break;
                    }
                    return Err(err).with_context(|| {
                        format!("stream error while downloading {}", spec.label)
                    });
                }
            };
            if let Some(h) = hasher.as_mut() {
                h.update(&chunk);
            }
            file.write_all(&chunk)
                .await
                .with_context(|| format!("failed writing {}", part_path.display()))?;
            downloaded = downloaded.saturating_add(chunk.len() as u64);

            if downloaded.saturating_sub(last_reported) >= 128 * 1024 || total == Some(downloaded) {
                last_reported = downloaded;
                let _ = tx.send(DownloadEvent::Progress(DownloadProgress {
                    completed_files,
                    total_files,
                    current_label: spec.label.clone(),
                    file_downloaded: downloaded,
                    file_total: total,
                }));
            }
        }
        file.flush().await?;
        drop(file);
        if stream_retry {
            continue;
        }

        if downloaded == 0 {
            let _ = tokio::fs::remove_file(&part_path).await;
            bail!("download returned 0 bytes for {}", spec.label);
        }

        if let Some(expected_len) = total
            && downloaded != expected_len
        {
            if attempt == 0 {
                continue;
            }
            bail!(
                "incomplete download for {}: expected {expected_len} bytes, got {downloaded} bytes",
                spec.label
            );
        }

        let hash = if let Some(h) = hasher {
            let digest = h.finalize();
            let mut hex = String::with_capacity(digest.len() * 2);
            for byte in digest {
                use std::fmt::Write as _;
                let _ = write!(hex, "{byte:02x}");
            }
            hex
        } else {
            let part_for_hash = part_path.clone();
            tokio::task::spawn_blocking(move || hash_file_sha256(&part_for_hash))
                .await
                .map_err(|err| anyhow::anyhow!("checksum task failed: {err}"))??
        };

        if let Some(expected) = expected_sha256.as_deref()
            && hash != expected
        {
            let _ = tokio::fs::remove_file(&part_path).await;
            let _ = tokio::fs::remove_file(&part_etag_path).await;
            if append && attempt == 0 {
                continue;
            }
            bail!(
                "checksum mismatch for {}: expected {expected}, got {hash}",
                spec.label
            );
        }

        if spec.dest.exists() {
            let _ = tokio::fs::remove_file(&spec.dest).await;
        }
        tokio::fs::rename(&part_path, &spec.dest)
            .await
            .with_context(|| format!("failed moving {} into place", spec.dest.display()))?;
        let _ = tokio::fs::remove_file(&part_etag_path).await;
        if let Err(err) = write_recorded_sha256(&spec.dest, &hash) {
            tracing::warn!(error = %err, dest = %spec.dest.display(), "failed writing sha256 sidecar");
        }

        let _ = tx.send(DownloadEvent::Progress(DownloadProgress {
            completed_files,
            total_files,
            current_label: spec.label.clone(),
            file_downloaded: downloaded,
            file_total: total.or(Some(downloaded)),
        }));
        return Ok(());
    }

    bail!("download failed for {} after retry", spec.label)
}

fn run_bundle_worker(
    source_dir: &Path,
    target_dir: &Path,
    settings: &JarvisVoiceSettings,
    include_kokoro: bool,
    cancel: &AtomicBool,
    tx: &Sender<DownloadEvent>,
) -> Result<()> {
    if !source_dir.is_dir() {
        bail!(
            "selected models folder does not exist: {}",
            source_dir.display()
        );
    }

    let mut pairs: Vec<(String, PathBuf, PathBuf)> = Vec::new();
    let mut seen_rel: HashSet<PathBuf> = HashSet::new();

    for spec in build_download_specs(target_dir, settings, include_kokoro) {
        if let Ok(rel) = spec.dest.strip_prefix(target_dir) {
            let src = source_dir.join(rel);
            if file_present(&src) && seen_rel.insert(rel.to_path_buf()) {
                pairs.push((spec.label, src, spec.dest));
            }
        }
    }

    // Also include extra local model files under known subdirectories (excluding cache/part).
    for subdir in ["openwakeword", "vad", "whisper", "piper", "kokoro", "embeddings"] {
        let sub_path = source_dir.join(subdir);
        if sub_path.is_dir() {
            collect_extra_model_files(&sub_path, source_dir, target_dir, &mut seen_rel, &mut pairs);
        }
    }

    if pairs.is_empty() {
        bail!(
            "no voice model files found under {}",
            source_dir.display()
        );
    }

    let total_files = pairs.len();
    let _ = tx.send(DownloadEvent::Started { total_files });
    let mut copy_buf = vec![0u8; 512 * 1024];

    for (idx, (label, src, dest)) in pairs.iter().enumerate() {
        if cancel.load(Ordering::SeqCst) {
            let _ = tx.send(DownloadEvent::Cancelled);
            return Ok(());
        }
        let same_file = src == dest
            || std::fs::canonicalize(src)
                .ok()
                .zip(std::fs::canonicalize(dest).ok())
                .is_some_and(|(a, b)| a == b);
        if same_file {
            let _ = tx.send(DownloadEvent::FileCompleted {
                label: label.clone(),
                completed_files: idx + 1,
                total_files,
            });
            continue;
        }
        copy_one_file(label, src, dest, idx, total_files, cancel, tx, &mut copy_buf)?;
        let _ = tx.send(DownloadEvent::FileCompleted {
            label: label.clone(),
            completed_files: idx + 1,
            total_files,
        });
    }

    let _ = tx.send(DownloadEvent::Finished {
        transferred_files: total_files,
        target_dir: target_dir.to_path_buf(),
    });
    Ok(())
}

fn collect_extra_model_files(
    dir: &Path,
    source_root: &Path,
    target_root: &Path,
    seen_rel: &mut HashSet<PathBuf>,
    out: &mut Vec<(String, PathBuf, PathBuf)>,
) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if path.is_dir() {
            if name.eq_ignore_ascii_case("openvino_cache") {
                continue;
            }
            collect_extra_model_files(&path, source_root, target_root, seen_rel, out);
        } else if path.is_file() {
            let lower = name.to_ascii_lowercase();
            if lower.ends_with(".part") || lower.ends_with(".sha256") {
                continue;
            }
            let wanted = lower.ends_with(".onnx")
                || lower.ends_with(".json")
                || lower.ends_with(".bin")
                || lower.ends_with(".txt");
            if !wanted {
                continue;
            }
            if let Ok(rel) = path.strip_prefix(source_root)
                && seen_rel.insert(rel.to_path_buf())
            {
                out.push((rel.display().to_string(), path.clone(), target_root.join(rel)));
            }
        }
    }
}

fn copy_one_file(
    label: &str,
    src: &Path,
    dest: &Path,
    completed_files: usize,
    total_files: usize,
    cancel: &AtomicBool,
    tx: &Sender<DownloadEvent>,
    buf: &mut [u8],
) -> Result<()> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    let total = std::fs::metadata(src).ok().map(|m| m.len());
    let part_path = partial_download_path(dest);
    let mut input = std::fs::File::open(src)
        .with_context(|| format!("failed to open source model {}", src.display()))?;
    let mut output = std::fs::File::create(&part_path)
        .with_context(|| format!("failed to create temp file {}", part_path.display()))?;

    let copy_res = (|| -> Result<()> {
        let mut copied = 0u64;
        let mut last_reported = 0u64;
        loop {
            if cancel.load(Ordering::SeqCst) {
                bail!("bundle cancelled");
            }
            let read = input
                .read(buf)
                .with_context(|| format!("failed reading {}", src.display()))?;
            if read == 0 {
                break;
            }
            if let Some(slice) = buf.get(..read) {
                output
                    .write_all(slice)
                    .with_context(|| format!("failed writing {}", part_path.display()))?;
            }
            copied = copied.saturating_add(read as u64);
            if copied.saturating_sub(last_reported) >= 256 * 1024 || total == Some(copied) {
                last_reported = copied;
                let _ = tx.send(DownloadEvent::Progress(DownloadProgress {
                    completed_files,
                    total_files,
                    current_label: label.to_owned(),
                    file_downloaded: copied,
                    file_total: total,
                }));
            }
        }
        output.flush()?;
        Ok(())
    })();
    drop(output);
    drop(input);
    if let Err(err) = copy_res {
        let _ = std::fs::remove_file(&part_path);
        return Err(err);
    }

    if dest.exists() {
        let _ = std::fs::remove_file(dest);
    }
    if let Err(err) = std::fs::rename(&part_path, dest) {
        let _ = std::fs::remove_file(&part_path);
        return Err(err).with_context(|| format!("failed moving {} into place", dest.display()));
    }
    Ok(())
}

fn file_present(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() > 0)
}

fn partial_download_path(dest: &Path) -> PathBuf {
    let name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model");
    dest.with_file_name(format!("{name}.part"))
}

fn checksum_sidecar_path(dest: &Path) -> PathBuf {
    let name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model");
    dest.with_file_name(format!("{name}.sha256"))
}

fn write_recorded_sha256(dest: &Path, hash: &str) -> Result<()> {
    let sidecar = checksum_sidecar_path(dest);
    std::fs::write(&sidecar, format!("{hash}\n"))
        .with_context(|| format!("failed to write checksum sidecar {}", sidecar.display()))
}

fn hash_file_sha256(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path)
        .with_context(|| format!("failed to open {} for hashing", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let read = file
            .read(&mut buf)
            .with_context(|| format!("failed reading {} while hashing", path.display()))?;
        if read == 0 {
            break;
        }
        if let Some(slice) = buf.get(..read) {
            hasher.update(slice);
        }
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    Ok(hex)
}

pub(crate) fn expected_sha256_from_headers(
    headers: &reqwest::header::HeaderMap,
) -> Option<String> {
    let value = headers.get("x-checksum-sha256")?.to_str().ok()?;
    let cleaned = value.trim().trim_matches('"').trim().to_ascii_lowercase();
    if cleaned.len() == 64 && cleaned.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(cleaned)
    } else {
        None
    }
}
