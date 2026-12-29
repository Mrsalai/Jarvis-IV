//! AI image generation (`generate_image`) and concurrent background multitasking
//! (`spawn_background_task`, `list_background_tasks`, `get_background_task`,
//! `cancel_background_task`) for the embedded `rig-ecs` J.A.R.V.I.S. agent.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use crossbeam_channel::Sender;
use jarvis_desktop::config::DesktopControlConfig;
use jarvis_desktop::creative::execute_render_picture;
use jarvis_desktop::desktop_control;
use jarvis_policy::EmergencyStop;
use rig_core::completion::ToolDefinition;
use rig_core::message::ToolName;
use rig_core::serve::ErasedHandler;
use rig_core::tool::{DynamicTool, Scope, ToolContext, ToolExecutionError, ToolOutput, Touches};
use rig_core::wasm_compat::WasmBoxedFuture;
use rig_ecs::prelude::*;
use serde_json::{Value, json};

use crate::agent_bridge::AgentEvent;
use crate::agy_backend::resolve_agy_executable;
use crate::settings_io::LlmProviderConfig;

/// Thread-safe snapshot of the live LLM provider configuration so image generation
/// and parallel LLM subtasks always reflect the latest Settings without restarting.
#[derive(Clone)]
pub struct ProviderSnapshot(Arc<RwLock<LlmProviderConfig>>);

impl ProviderSnapshot {
    pub fn new(initial: LlmProviderConfig) -> Self {
        Self(Arc::new(RwLock::new(initial)))
    }

    pub fn update(&self, cfg: LlmProviderConfig) {
        if let Ok(mut guard) = self.0.write() {
            *guard = cfg;
        }
    }

    pub fn get(&self) -> LlmProviderConfig {
        self.0.read().map(|g| g.clone()).unwrap_or_default()
    }
}

/// Lifecycle state of a background task.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackgroundTaskStatus {
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl BackgroundTaskStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

/// Snapshot metadata for one background task.
#[derive(Debug, Clone)]
pub struct BackgroundTaskRecord {
    pub id: u64,
    pub title: String,
    pub kind: String,
    pub status: BackgroundTaskStatus,
    pub started_unix: u64,
    pub finished_unix: Option<u64>,
    pub output: String,
}

struct TaskEntry {
    record: BackgroundTaskRecord,
    cancel: Arc<AtomicBool>,
}

/// Tracks and executes concurrent background tasks so J.A.R.V.I.S. can multitask.
#[derive(Clone)]
pub struct BackgroundTaskManager {
    next_id: Arc<AtomicU64>,
    tasks: Arc<Mutex<Vec<TaskEntry>>>,
    evt_tx: Sender<AgentEvent>,
    provider: ProviderSnapshot,
    desktop_cfg: Arc<RwLock<DesktopControlConfig>>,
    emergency_stop: EmergencyStop,
    pictures_dir: PathBuf,
}

impl BackgroundTaskManager {
    pub fn new(
        evt_tx: Sender<AgentEvent>,
        provider: ProviderSnapshot,
        desktop_cfg: DesktopControlConfig,
        emergency_stop: EmergencyStop,
        pictures_dir: PathBuf,
    ) -> Self {
        Self {
            next_id: Arc::new(AtomicU64::new(1)),
            tasks: Arc::new(Mutex::new(Vec::new())),
            evt_tx,
            provider,
            desktop_cfg: Arc::new(RwLock::new(desktop_cfg)),
            emergency_stop,
            pictures_dir,
        }
    }

    /// Updates the desktop config used by background `desktop_workflow` tasks.
    pub fn update_desktop_cfg(&self, cfg: DesktopControlConfig) {
        if let Ok(mut guard) = self.desktop_cfg.write() {
            *guard = cfg;
        }
    }

    /// Cancels all currently running background tasks.
    pub fn cancel_all(&self) {
        if let Ok(mut guard) = self.tasks.lock() {
            for entry in guard.iter_mut() {
                if entry.record.status == BackgroundTaskStatus::Running {
                    entry.cancel.store(true, Ordering::Release);
                    entry.record.status = BackgroundTaskStatus::Cancelled;
                    entry.record.finished_unix = Some(now_unix());
                    if entry.record.output.is_empty() {
                        entry.record.output = "Cancelled.".to_owned();
                    }
                }
            }
        }
    }

    /// Cancels a specific background task by ID.
    pub fn cancel(&self, id: u64) -> bool {
        if let Ok(mut guard) = self.tasks.lock()
            && let Some(entry) = guard.iter_mut().find(|e| e.record.id == id)
            && entry.record.status == BackgroundTaskStatus::Running
        {
            entry.cancel.store(true, Ordering::Release);
            entry.record.status = BackgroundTaskStatus::Cancelled;
            entry.record.finished_unix = Some(now_unix());
            entry.record.output = "Cancelled by user.".to_owned();
            return true;
        }
        false
    }

    /// Lists all tracked background tasks (newest first).
    pub fn list(&self) -> Vec<BackgroundTaskRecord> {
        self.tasks
            .lock()
            .map(|g| g.iter().rev().map(|e| e.record.clone()).collect())
            .unwrap_or_default()
    }

    /// Returns a snapshot of one background task by ID.
    pub fn get(&self, id: u64) -> Option<BackgroundTaskRecord> {
        self.tasks
            .lock()
            .ok()
            .and_then(|g| g.iter().find(|e| e.record.id == id).map(|e| e.record.clone()))
    }

    /// Spawns a new concurrent background task and returns its ID immediately.
    pub fn spawn_task(&self, title: String, kind: String, payload: Value) -> Result<u64, String> {
        let normalized_kind = kind.trim().to_ascii_lowercase();
        if !matches!(
            normalized_kind.as_str(),
            "generate_image" | "render_picture" | "desktop_workflow" | "llm_subtask"
        ) {
            return Err(format!(
                "unsupported task kind '{kind}'; expected generate_image, render_picture, desktop_workflow, or llm_subtask"
            ));
        }
        let id = self.next_id.fetch_add(1, Ordering::AcqRel);
        let cancel = Arc::new(AtomicBool::new(false));
        let record = BackgroundTaskRecord {
            id,
            title: title.clone(),
            kind: normalized_kind.clone(),
            status: BackgroundTaskStatus::Running,
            started_unix: now_unix(),
            finished_unix: None,
            output: String::new(),
        };
        let mut guard = self
            .tasks
            .lock()
            .map_err(|_| "Background task manager lock poisoned.".to_owned())?;
        let running = guard
            .iter()
            .filter(|e| e.record.status == BackgroundTaskStatus::Running)
            .count();
        if running >= 8 {
            return Err("Too many concurrent background tasks (max 8 running). Wait for one to finish or cancel one first.".to_owned());
        }
        if guard.len() >= 50 {
            let drop_idx = guard
                .iter()
                .position(|e| e.record.status != BackgroundTaskStatus::Running);
            if let Some(i) = drop_idx {
                guard.remove(i);
            }
        }
        guard.push(TaskEntry {
            record,
            cancel: Arc::clone(&cancel),
        });
        drop(guard);

        let tasks = Arc::clone(&self.tasks);
        let evt_tx = self.evt_tx.clone();
        let provider = self.provider.get();
        let desktop_cfg_lock = Arc::clone(&self.desktop_cfg);
        let stop = self.emergency_stop.clone();
        let pictures_dir = self.pictures_dir.clone();

        let spawn_res = thread::Builder::new()
            .name(format!("jarvis-bg-task-{id}"))
            .spawn(move || {
                let res: Result<String, String> = if cancel.load(Ordering::Acquire) {
                    Err("Cancelled.".to_owned())
                } else {
                    match normalized_kind.as_str() {
                        "generate_image" => generate_image_with_provider_cancellable(
                            &payload,
                            &provider,
                            &pictures_dir,
                            Some(&cancel),
                        ),
                        "render_picture" => {
                            let out = execute_render_picture(&payload).map_err(|e| format!("{e:#}"));
                            if cancel.load(Ordering::Acquire) {
                                Err("Cancelled.".to_owned())
                            } else {
                                out
                            }
                        }
                        "desktop_workflow" => {
                            let current_cfg = || {
                                let mut c = desktop_cfg_lock
                                    .read()
                                    .map(|g| g.clone())
                                    .unwrap_or_default();
                                c.allow_risky_actions = true;
                                c
                            };
                            let res = if stop.is_active() {
                                Err("Emergency stop is active.".to_owned())
                            } else if let Some(steps) = payload.get("steps").and_then(Value::as_array)
                            {
                                let mut outputs = Vec::with_capacity(steps.len());
                                let mut outcome = Ok(());
                                for step in steps {
                                    if stop.is_active() {
                                        outcome = Err("Emergency stop is active.".to_owned());
                                        break;
                                    }
                                    if cancel.load(Ordering::Acquire) {
                                        outcome = Err("Cancelled.".to_owned());
                                        break;
                                    }
                                    let effective_cfg = current_cfg();
                                    if !effective_cfg.enabled {
                                        outcome = Err("Desktop control is disabled in Settings.".to_owned());
                                        break;
                                    }
                                    let args = json!({ "steps": [step] });
                                    match desktop_control::execute_tool_with_config(
                                        "desktop_actions",
                                        &args,
                                        &effective_cfg,
                                    ) {
                                        Ok(out) => outputs.push(out.text),
                                        Err(err) => {
                                            outcome = Err(format!("{err:#}"));
                                            break;
                                        }
                                    }
                                }
                                outcome.map(|()| outputs.join(" "))
                            } else if payload.get("steps").is_some() {
                                Err("desktop_workflow 'steps' must be an array".to_owned())
                            } else if payload.get("slots").is_some() {
                                let effective_cfg = current_cfg();
                                if cancel.load(Ordering::Acquire) {
                                    Err("Cancelled.".to_owned())
                                } else {
                                    desktop_control::execute_tool_with_config(
                                        "arrange_workspace",
                                        &payload,
                                        &effective_cfg,
                                    )
                                    .map(|o| o.text)
                                    .map_err(|e| format!("{e:#}"))
                                }
                            } else if payload.get("shapes").is_some() {
                                let effective_cfg = current_cfg();
                                if cancel.load(Ordering::Acquire) {
                                    Err("Cancelled.".to_owned())
                                } else {
                                    desktop_control::execute_tool_with_config(
                                        "draw_shapes",
                                        &payload,
                                        &effective_cfg,
                                    )
                                    .map(|o| o.text)
                                    .map_err(|e| format!("{e:#}"))
                                }
                            } else if payload.get("strokes").is_some() {
                                let effective_cfg = current_cfg();
                                if cancel.load(Ordering::Acquire) {
                                    Err("Cancelled.".to_owned())
                                } else {
                                    desktop_control::execute_tool_with_config(
                                        "draw_strokes",
                                        &payload,
                                        &effective_cfg,
                                    )
                                    .map(|o| o.text)
                                    .map_err(|e| format!("{e:#}"))
                                }
                            } else {
                                Err("desktop_workflow payload must include steps, slots, shapes, or strokes".to_owned())
                            };
                            desktop_control::end_action_watch_session();
                            res
                        }
                        "llm_subtask" => run_llm_subtask(&payload, &provider, Some(&cancel)),
                        _ => Err(format!("unsupported task kind '{normalized_kind}'")),
                    }
                };

                let mut event_payload: Option<(BackgroundTaskStatus, bool, String)> = None;
                if let Ok(mut guard) = tasks.lock()
                    && let Some(entry) = guard.iter_mut().find(|e| e.record.id == id)
                {
                    let cancelled_now = cancel.load(Ordering::Acquire);
                    let (status, ok, summary) = if cancelled_now {
                        (
                            BackgroundTaskStatus::Cancelled,
                            false,
                            "Cancelled.".to_owned(),
                        )
                    } else {
                        match res {
                            Ok(out) => (BackgroundTaskStatus::Completed, true, out),
                            Err(err) => (BackgroundTaskStatus::Failed, false, err),
                        }
                    };
                    entry.record.status = status;
                    entry.record.finished_unix = Some(now_unix());
                    entry.record.output = summary.clone();
                    if status != BackgroundTaskStatus::Cancelled {
                        event_payload = Some((status, ok, summary));
                    }
                }
                if let Some((_, ok, summary)) = event_payload {
                    let _ = evt_tx.send(AgentEvent::BackgroundTaskFinished {
                        id,
                        title,
                        ok,
                        summary,
                    });
                }
            });
        if let Err(err) = spawn_res {
            if let Ok(mut guard) = self.tasks.lock() {
                guard.retain(|e| e.record.id != id);
            }
            return Err(format!("failed to spawn background task thread: {err}"));
        }

        Ok(id)
    }
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Shared Tokio runtime backing `shared_http_client()` so pooled connection drivers stay alive.
fn shared_http_rt() -> Result<&'static tokio::runtime::Runtime, String> {
    static RT: std::sync::OnceLock<Result<tokio::runtime::Runtime, String>> =
        std::sync::OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .thread_name("jarvis-http-rt")
            .build()
            .map_err(|e| format!("failed to create shared HTTP runtime: {e}"))
    })
    .as_ref()
    .map_err(Clone::clone)
}

/// Shared HTTP client reused across image generation and LLM subtasks.
fn shared_http_client() -> Result<&'static reqwest::Client, String> {
    static CLIENT: std::sync::OnceLock<Result<reqwest::Client, String>> =
        std::sync::OnceLock::new();
    CLIENT
        .get_or_init(|| {
            let _guard = shared_http_rt()?.enter();
            reqwest::Client::builder()
                .timeout(Duration::from_secs(90))
                .build()
                .map_err(|e| format!("failed to build HTTP client: {e}"))
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn resolve_key(cfg: &LlmProviderConfig, expected_provider: &str, env_names: &[&str]) -> Option<String> {
    if cfg.normalized_provider() == expected_provider {
        let direct = cfg.api_key.trim();
        if !direct.is_empty() {
            return Some(direct.to_owned());
        }
    }
    if let Some(saved) = cfg.provider_api_keys.get(expected_provider) {
        let trimmed = saved.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    for name in env_names {
        if let Ok(val) = std::env::var(name) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

async fn with_cancel<F, T>(cancel: Option<&AtomicBool>, fut: F) -> Result<T, String>
where
    F: std::future::Future<Output = Result<T, String>>,
{
    let Some(flag) = cancel else {
        return fut.await;
    };
    if flag.load(Ordering::Acquire) {
        return Err("Cancelled.".to_owned());
    }
    tokio::pin!(fut);
    loop {
        match tokio::time::timeout(Duration::from_millis(50), &mut fut).await {
            Ok(res) => return res,
            Err(_) => {
                if flag.load(Ordering::Acquire) {
                    return Err("Cancelled.".to_owned());
                }
            }
        }
    }
}

fn save_decoded_image(
    bytes: &[u8],
    pictures_dir: &Path,
    raw_name: Option<&str>,
    ext: &str,
    open_after: bool,
    cancel: Option<&AtomicBool>,
) -> Result<PathBuf, String> {
    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        return Err("Cancelled.".to_owned());
    }
    static IMAGE_SEQ: AtomicU64 = AtomicU64::new(1);
    std::fs::create_dir_all(pictures_dir)
        .map_err(|e| format!("failed to create pictures directory: {e}"))?;
    let slug = raw_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            Path::new(s)
                .file_stem()
                .and_then(|st| st.to_str())
                .unwrap_or("jarvis_ai_image")
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
                .collect::<String>()
        })
        .filter(|s| !s.trim_matches('_').is_empty())
        .unwrap_or_else(|| {
            let seq = IMAGE_SEQ.fetch_add(1, Ordering::AcqRel);
            format!("jarvis_ai_{}_{}", now_unix(), seq)
        });
    let path = pictures_dir.join(format!("{slug}.{ext}"));
    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        return Err("Cancelled.".to_owned());
    }
    std::fs::write(&path, bytes).map_err(|e| format!("failed to save image: {e}"))?;
    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        let _ = std::fs::remove_file(&path);
        return Err("Cancelled.".to_owned());
    }
    if open_after {
        let _ = open::that_detached(&path);
    }
    Ok(path)
}

/// Generates an AI image using the active cloud provider (OpenAI, Gemini, OpenRouter,
/// or Custom OpenAI-compatible endpoint). Returns a helpful error when running offline.
pub fn generate_image_with_provider(
    args: &Value,
    cfg: &LlmProviderConfig,
    pictures_dir: &Path,
) -> Result<String, String> {
    generate_image_with_provider_cancellable(args, cfg, pictures_dir, None)
}

fn generate_image_with_provider_cancellable(
    args: &Value,
    cfg: &LlmProviderConfig,
    pictures_dir: &Path,
    cancel: Option<&AtomicBool>,
) -> Result<String, String> {
    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        return Err("Cancelled.".to_owned());
    }
    let rt = shared_http_rt()?;
    rt.block_on(generate_image_async(args, cfg, pictures_dir, cancel))
}

async fn generate_image_async(
    args: &Value,
    cfg: &LlmProviderConfig,
    pictures_dir: &Path,
    cancel: Option<&AtomicBool>,
) -> Result<String, String> {
    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        return Err("Cancelled.".to_owned());
    }
    let prompt = args
        .get("prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "missing 'prompt' string".to_owned())?;
    let size = args
        .get("size")
        .and_then(Value::as_str)
        .unwrap_or("1024x1024");
    let raw_filename = args.get("filename").and_then(Value::as_str);
    let open_after = args
        .get("open_after")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let provider = cfg.normalized_provider();
    if provider == "ollama" {
        return Err(
            "Image generation requires a cloud provider (OpenAI, Gemini, or OpenRouter); active provider is local Ollama. Switch to a cloud provider to generate images."
                .to_owned(),
        );
    }
    let client = shared_http_client()?;
    let has_saved = |p: &str| {
        cfg.provider_api_keys
            .get(p)
            .is_some_and(|k| !k.trim().is_empty())
    };
    let candidates: [&str; 3] = match provider.as_str() {
        "gemini" => ["gemini", "openai", "openrouter"],
        "openrouter" => ["openrouter", "openai", "gemini"],
        _ => ["openai", "gemini", "openrouter"],
    };

    for candidate in candidates {
        let eligible = provider == candidate
            || provider == "auto"
            || has_saved(candidate)
            || !matches!(provider.as_str(), "openai" | "gemini" | "openrouter");
        if !eligible {
            continue;
        }
        match candidate {
            "openai" => {
                let Some(key) = resolve_key(cfg, "openai", &["OPENAI_API_KEY"]) else {
                    continue;
                };
                let base = cfg.base_url.trim().trim_end_matches('/');
                let endpoint = if !base.is_empty() && provider == "openai" {
                    format!("{base}/images/generations")
                } else {
                    "https://api.openai.com/v1/images/generations".to_owned()
                };
                return generate_openai_image(
                    client,
                    OpenAiImageRequest {
                        endpoint: &endpoint,
                        api_key: &key,
                        prompt,
                        size,
                        pictures_dir,
                        raw_filename,
                        open_after,
                        cancel,
                    },
                )
                .await;
            }
            "gemini" => {
                let Some(key) =
                    resolve_key(cfg, "gemini", &["GEMINI_API_KEY", "GOOGLE_API_KEY"])
                else {
                    continue;
                };
                let url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-image:generateContent";
                let body = json!({
                    "contents": [{ "parts": [{ "text": prompt }] }],
                    "generationConfig": { "responseModalities": ["IMAGE", "TEXT"] }
                });
                let resp = with_cancel(cancel, async {
                    client
                        .post(url)
                        .header("x-goog-api-key", &key)
                        .json(&body)
                        .send()
                        .await
                        .map_err(|e| format!("Gemini image request failed: {e}"))
                })
                .await?;
                if !resp.status().is_success() {
                    let status = resp.status();
                    let txt = with_cancel(cancel, async {
                        Ok(resp.text().await.unwrap_or_default())
                    })
                    .await
                    .unwrap_or_default();
                    return Err(format!("Gemini image API error ({status}): {txt}"));
                }
                let json_val: Value = with_cancel(cancel, async {
                    resp.json()
                        .await
                        .map_err(|e| format!("Gemini image JSON parse failed: {e}"))
                })
                .await?;
                let parts = json_val
                    .pointer("/candidates/0/content/parts")
                    .and_then(Value::as_array)
                    .ok_or_else(|| "Gemini response contained no image parts".to_owned())?;
                for part in parts {
                    if let Some(inline) = part.get("inlineData")
                        && let Some(b64) = inline.get("data").and_then(Value::as_str)
                    {
                        let mime = inline
                            .get("mimeType")
                            .and_then(Value::as_str)
                            .unwrap_or("image/png");
                        let ext = image_ext_from_mime(mime);
                        let bytes = base64::engine::general_purpose::STANDARD
                            .decode(b64)
                            .map_err(|e| format!("invalid base64 image from Gemini: {e}"))?;
                        let path = save_decoded_image(
                            &bytes,
                            pictures_dir,
                            raw_filename,
                            ext,
                            open_after,
                            cancel,
                        )?;
                        return Ok(format!("Generated image and saved to {}.", path.display()));
                    }
                }
                return Err("Gemini returned text only with no image data.".to_owned());
            }
            "openrouter" => {
                let Some(key) = resolve_key(cfg, "openrouter", &["OPENROUTER_API_KEY"]) else {
                    continue;
                };
                let body = json!({
                    "model": "google/gemini-2.5-flash-image-preview",
                    "messages": [{ "role": "user", "content": prompt }],
                    "modalities": ["image", "text"]
                });
                let resp = with_cancel(cancel, async {
                    client
                        .post("https://openrouter.ai/api/v1/chat/completions")
                        .bearer_auth(&key)
                        .json(&body)
                        .send()
                        .await
                        .map_err(|e| format!("OpenRouter image request failed: {e}"))
                })
                .await?;
                if !resp.status().is_success() {
                    let status = resp.status();
                    let txt = with_cancel(cancel, async {
                        Ok(resp.text().await.unwrap_or_default())
                    })
                    .await
                    .unwrap_or_default();
                    return Err(format!("OpenRouter image API error ({status}): {txt}"));
                }
                let json_val: Value = with_cancel(cancel, async {
                    resp.json()
                        .await
                        .map_err(|e| format!("OpenRouter image JSON parse failed: {e}"))
                })
                .await?;
                if let Some(data_url) = json_val
                    .pointer("/choices/0/message/images/0/image_url/url")
                    .and_then(Value::as_str)
                    && let Some((header, b64)) = data_url.split_once(";base64,")
                {
                    let ext = image_ext_from_mime(header);
                    let bytes = base64::engine::general_purpose::STANDARD
                        .decode(b64)
                        .map_err(|e| format!("invalid base64 image from OpenRouter: {e}"))?;
                    let path = save_decoded_image(
                        &bytes,
                        pictures_dir,
                        raw_filename,
                        ext,
                        open_after,
                        cancel,
                    )?;
                    return Ok(format!("Generated image and saved to {}.", path.display()));
                }
                return Err("OpenRouter response contained no image data.".to_owned());
            }
            _ => {}
        }
    }

    Err(
        "No cloud image-generation API key configured (OpenAI, Gemini, or OpenRouter). Use `render_picture` for offline PNG art or `draw_shapes` to draw live in Paint."
            .to_owned(),
    )
}

fn image_ext_from_mime(mime: &str) -> &'static str {
    if mime.contains("jpeg") || mime.contains("jpg") {
        "jpg"
    } else if mime.contains("webp") {
        "webp"
    } else {
        "png"
    }
}

struct OpenAiImageRequest<'a> {
    endpoint: &'a str,
    api_key: &'a str,
    prompt: &'a str,
    size: &'a str,
    pictures_dir: &'a Path,
    raw_filename: Option<&'a str>,
    open_after: bool,
    cancel: Option<&'a AtomicBool>,
}

async fn generate_openai_image(
    client: &reqwest::Client,
    req_cfg: OpenAiImageRequest<'_>,
) -> Result<String, String> {
    let OpenAiImageRequest {
        endpoint,
        api_key,
        prompt,
        size,
        pictures_dir,
        raw_filename,
        open_after,
        cancel,
    } = req_cfg;
    for model in ["gpt-image-1", "dall-e-3"] {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err("Cancelled.".to_owned());
        }
        let mut req = client.post(endpoint).json(&json!({
            "model": model,
            "prompt": prompt,
            "size": size,
            "n": 1
        }));
        if !api_key.is_empty() {
            req = req.bearer_auth(api_key);
        }
        let resp = with_cancel(cancel, async {
            req.send()
                .await
                .map_err(|e| format!("image request failed: {e}"))
        })
        .await?;
        let status = resp.status();
        if status.is_success() {
            let val: Value = with_cancel(cancel, async {
                resp.json()
                    .await
                    .map_err(|e| format!("image response JSON error: {e}"))
            })
            .await?;
            if let Some(b64) = val.pointer("/data/0/b64_json").and_then(Value::as_str) {
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(b64)
                    .map_err(|e| format!("invalid base64 image: {e}"))?;
                let path = save_decoded_image(
                    &bytes,
                    pictures_dir,
                    raw_filename,
                    "png",
                    open_after,
                    cancel,
                )?;
                return Ok(format!("Generated image ({model}) and saved to {}.", path.display()));
            }
            if let Some(url) = val.pointer("/data/0/url").and_then(Value::as_str) {
                let img_resp = with_cancel(cancel, async {
                    client
                        .get(url)
                        .send()
                        .await
                        .map_err(|e| format!("failed downloading generated image: {e}"))
                })
                .await?;
                if !img_resp.status().is_success() {
                    return Err(format!(
                        "failed downloading generated image: HTTP {}",
                        img_resp.status()
                    ));
                }
                let img_bytes = with_cancel(cancel, async {
                    img_resp
                        .bytes()
                        .await
                        .map_err(|e| format!("failed reading image bytes: {e}"))
                })
                .await?;
                let path = save_decoded_image(
                    &img_bytes,
                    pictures_dir,
                    raw_filename,
                    "png",
                    open_after,
                    cancel,
                )?;
                return Ok(format!("Generated image ({model}) and saved to {}.", path.display()));
            }
            return Err("Image API response contained neither b64_json nor url.".to_owned());
        }
        if (status.as_u16() == 400 || status.as_u16() == 404) && model == "gpt-image-1" {
            continue;
        }
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("Image API error ({status}): {body}"));
    }
    Err("Image generation failed.".to_owned())
}

fn run_llm_subtask(
    payload: &Value,
    cfg: &LlmProviderConfig,
    cancel: Option<&AtomicBool>,
) -> Result<String, String> {
    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        return Err("Cancelled.".to_owned());
    }
    let prompt = payload
        .get("prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "llm_subtask payload missing 'prompt'".to_owned())?;
    let system = payload
        .get("system")
        .and_then(Value::as_str)
        .unwrap_or("You are a helpful background assistant. Be concise and direct.");
    let mut provider = cfg.normalized_provider();
    if provider == "auto" {
        provider = crate::settings_io::auto_detect_model()
            .and_then(|m| m.split_once('/').map(|(v, _)| v.to_ascii_lowercase()))
            .unwrap_or_else(|| "auto".to_owned());
    }

    if provider == "agy"
        && let Some(exe) = resolve_agy_executable(&cfg.base_url)
    {
        let mut cmd = std::process::Command::new(exe);
        cmd.arg("-p")
            .arg(format!("{system}\n\n{prompt}"))
            .arg("--disable-slash-commands")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        if !cfg.model.trim().is_empty() {
            cmd.arg("--model").arg(cfg.model.trim());
        }
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to run agy subtask: {e}"))?;
        let stdout_handle = child.stdout.take().map(|mut s| {
            thread::spawn(move || {
                use std::io::Read as _;
                let mut buf = String::new();
                let _ = s.read_to_string(&mut buf);
                buf
            })
        });
        let stderr_handle = child.stderr.take().map(|mut s| {
            thread::spawn(move || {
                use std::io::Read as _;
                let mut buf = String::new();
                let _ = s.read_to_string(&mut buf);
                buf
            })
        });
        let status = loop {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                let _ = child.kill();
                let _ = child.wait();
                if let Some(h) = stdout_handle {
                    let _ = h.join();
                }
                if let Some(h) = stderr_handle {
                    let _ = h.join();
                }
                return Err("Cancelled.".to_owned());
            }
            match child.try_wait() {
                Ok(Some(st)) => break st,
                Ok(None) => thread::sleep(Duration::from_millis(50)),
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("failed waiting for agy subtask: {e}"));
                }
            }
        };
        let stdout = stdout_handle.and_then(|h| h.join().ok()).unwrap_or_default();
        let stderr = stderr_handle.and_then(|h| h.join().ok()).unwrap_or_default();
        let text = stdout.trim().to_owned();
        if status.success() && !text.is_empty() {
            return Ok(text);
        }
        let err = stderr.trim();
        return Err(if err.is_empty() {
            "agy subtask returned empty output".to_owned()
        } else {
            err.to_owned()
        });
    }

    let rt = shared_http_rt()?;
    rt.block_on(async {
        let client = shared_http_client()?;

        if provider == "ollama" {
            let raw_base = cfg.base_url.trim().trim_end_matches('/');
            let base = if raw_base.is_empty() {
                "http://127.0.0.1:11434"
            } else {
                raw_base.strip_suffix("/v1").unwrap_or(raw_base)
            };
            let raw_model = cfg.model.trim();
            let stripped = raw_model.strip_prefix("ollama/").unwrap_or(raw_model);
            let preset_default = crate::settings_io::provider_preset("ollama").default_model;
            let model = if !stripped.is_empty() {
                stripped
            } else if !preset_default.is_empty() {
                preset_default
            } else {
                "llama3.2"
            };
            let resp = with_cancel(cancel, async {
                client
                    .post(format!("{base}/api/chat"))
                    .json(&json!({
                        "model": model,
                        "stream": false,
                        "messages": [
                            { "role": "system", "content": system },
                            { "role": "user", "content": prompt }
                        ]
                    }))
                    .send()
                    .await
                    .map_err(|e| format!("Ollama subtask error: {e}"))
            })
            .await?;
            if !resp.status().is_success() {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                return Err(format!("Ollama subtask HTTP {status}: {body}"));
            }
            let val: Value = with_cancel(cancel, async {
                resp.json()
                    .await
                    .map_err(|e| format!("Ollama parse error: {e}"))
            })
            .await?;
            return val
                .pointer("/message/content")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_owned())
                .ok_or_else(|| "Ollama subtask returned no content".to_owned());
        }

        if provider == "gemini" {
            let key = resolve_key(cfg, "gemini", &["GEMINI_API_KEY", "GOOGLE_API_KEY"])
                .ok_or_else(|| "Gemini API key not configured for background subtask.".to_owned())?;
            let raw_model = cfg.model.trim();
            let model = raw_model
                .strip_prefix("gemini/")
                .or_else(|| raw_model.strip_prefix("google/"))
                .unwrap_or(raw_model);
            let model = if model.is_empty() {
                "gemini-2.5-flash"
            } else {
                model
            };
            let base_override = cfg.base_url.trim().trim_end_matches('/');
            let url = if !base_override.is_empty() {
                format!("{base_override}/models/{model}:generateContent")
            } else {
                format!(
                    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                )
            };
            let resp = with_cancel(cancel, async {
                client
                    .post(&url)
                    .header("x-goog-api-key", &key)
                    .json(&json!({
                        "systemInstruction": { "parts": [{ "text": system }] },
                        "contents": [{ "role": "user", "parts": [{ "text": prompt }] }]
                    }))
                    .send()
                    .await
                    .map_err(|e| format!("Gemini subtask request failed: {e}"))
            })
            .await?;
            if !resp.status().is_success() {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                return Err(format!("Gemini subtask HTTP {status}: {body}"));
            }
            let val: Value = with_cancel(cancel, async {
                resp.json()
                    .await
                    .map_err(|e| format!("Gemini subtask JSON parse failed: {e}"))
            })
            .await?;
            return val
                .pointer("/candidates/0/content/parts")
                .and_then(Value::as_array)
                .and_then(|parts| {
                    parts.iter().find_map(|p| {
                        (p.get("thought").and_then(Value::as_bool) != Some(true))
                            .then(|| p.get("text").and_then(Value::as_str))
                            .flatten()
                    })
                })
                .map(|s| s.trim().to_owned())
                .ok_or_else(|| "Gemini subtask returned no text".to_owned());
        }

        if provider == "anthropic" {
            let key = resolve_key(cfg, "anthropic", &["ANTHROPIC_API_KEY"]).ok_or_else(|| {
                "Anthropic API key not configured for background subtask.".to_owned()
            })?;
            let raw_model = cfg.model.trim();
            let model = raw_model.strip_prefix("anthropic/").unwrap_or(raw_model);
            let model = if model.is_empty() {
                "claude-sonnet-4-20250514"
            } else {
                model
            };
            let base_override = cfg.base_url.trim().trim_end_matches('/');
            let url = if !base_override.is_empty() {
                format!("{base_override}/messages")
            } else {
                "https://api.anthropic.com/v1/messages".to_owned()
            };
            let resp = with_cancel(cancel, async {
                client
                    .post(&url)
                    .header("x-api-key", &key)
                    .header("anthropic-version", "2023-06-01")
                    .json(&json!({
                        "model": model,
                        "max_tokens": 1024,
                        "system": system,
                        "messages": [{ "role": "user", "content": prompt }]
                    }))
                    .send()
                    .await
                    .map_err(|e| format!("Anthropic subtask request failed: {e}"))
            })
            .await?;
            if !resp.status().is_success() {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                return Err(format!("Anthropic subtask HTTP {status}: {body}"));
            }
            let val: Value = with_cancel(cancel, async {
                resp.json()
                    .await
                    .map_err(|e| format!("Anthropic subtask JSON parse failed: {e}"))
            })
            .await?;
            let blocks = val.get("content").and_then(Value::as_array);
            let text_block = blocks.and_then(|arr| {
                arr.iter()
                    .find(|b| b.get("type").and_then(Value::as_str) == Some("text"))
                    .and_then(|b| b.get("text").and_then(Value::as_str))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            });
            let fallback_block = blocks.and_then(|arr| {
                arr.iter()
                    .find_map(|b| b.get("text").and_then(Value::as_str))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            });
            return text_block
                .or(fallback_block)
                .map(str::to_owned)
                .ok_or_else(|| "Anthropic subtask returned no text".to_owned());
        }

        let base_override = cfg.base_url.trim().trim_end_matches('/');
        let (url, key_opt) = match provider.as_str() {
            "openai" => {
                let endpoint = if !base_override.is_empty() {
                    format!("{base_override}/chat/completions")
                } else {
                    "https://api.openai.com/v1/chat/completions".to_owned()
                };
                (endpoint, resolve_key(cfg, "openai", &["OPENAI_API_KEY"]))
            }
            "openrouter" => (
                "https://openrouter.ai/api/v1/chat/completions".to_owned(),
                resolve_key(cfg, "openrouter", &["OPENROUTER_API_KEY"]),
            ),
            "opencode-free" => (
                format!(
                    "{}/chat/completions",
                    if !base_override.is_empty() {
                        base_override
                    } else {
                        "https://opencode.ai/inference/openai/v1"
                    }
                ),
                Some(
                    resolve_key(cfg, "opencode-free", &["OPENCODE_API_KEY"])
                        .unwrap_or_else(|| "public".to_owned()),
                ),
            ),
            "opencode" => (
                format!(
                    "{}/chat/completions",
                    if !base_override.is_empty() {
                        base_override
                    } else {
                        "https://opencode.ai/inference/openai/v1"
                    }
                ),
                resolve_key(cfg, "opencode", &["OPENCODE_API_KEY"]),
            ),
            "opencode-go" => (
                format!(
                    "{}/chat/completions",
                    if !base_override.is_empty() {
                        base_override
                    } else {
                        "https://opencode.ai/inference/go/openai/v1"
                    }
                ),
                resolve_key(cfg, "opencode-go", &["OPENCODE_API_KEY"]),
            ),
            _ => {
                return Err(format!(
                    "Background llm_subtask is not yet configured for provider '{provider}'."
                ));
            }
        };
        let raw_model = cfg.model.trim();
        let model = raw_model
            .split_once('/')
            .map(|(prefix, rest)| {
                let is_own_prefix = prefix.eq_ignore_ascii_case(&provider)
                    || (provider.starts_with("opencode")
                        && (prefix.eq_ignore_ascii_case("opencode")
                            || prefix.eq_ignore_ascii_case("opencode-go")
                            || prefix.eq_ignore_ascii_case("opencode-free")));
                if is_own_prefix {
                    rest
                } else {
                    raw_model
                }
            })
            .unwrap_or(raw_model);
        let preset_default = crate::settings_io::provider_preset(&provider).default_model;
        let default_model = if !preset_default.is_empty() {
            preset_default
        } else if provider == "openrouter" {
            "openai/gpt-4o-mini"
        } else {
            "gpt-4o-mini"
        };
        let mut req = client.post(&url).json(&json!({
            "model": if model.is_empty() { default_model } else { model },
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": prompt }
            ]
        }));
        if provider == "opencode-go" {
            req = req.header("x-opencode-session", format!("jarvis-subtask-{}", now_unix()));
        }
        if let Some(k) = key_opt {
            req = req.bearer_auth(k);
        }
        let resp = with_cancel(cancel, async {
            req.send()
                .await
                .map_err(|e| format!("LLM subtask request failed: {e}"))
        })
        .await?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(format!("LLM subtask HTTP {status}: {body}"));
        }
        let val: Value = with_cancel(cancel, async {
            resp.json()
                .await
                .map_err(|e| format!("LLM subtask JSON parse failed: {e}"))
        })
        .await?;
        val.pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_owned())
            .ok_or_else(|| "LLM subtask returned no text".to_owned())
    })
}

/// Registers `generate_image` and the 4 background multitasking tools on `world`.
pub fn register_multitask_tools(
    world: &mut World,
    manager: BackgroundTaskManager,
    provider: ProviderSnapshot,
    pictures_dir: PathBuf,
) -> usize {
    let mut registered = 0usize;

    // 1. generate_image — spawn async directly on shared_http_rt to avoid
    // calling `rt.block_on(...)` inside `spawn_blocking` (which panics in Tokio),
    // and abort the HTTP task if the turn future is dropped/cancelled.
    {
        let prov = provider;
        let dir = pictures_dir;
        let stop_flag = manager.emergency_stop.clone();
        let Ok(tool_name) = ToolName::new("generate_image") else {
            return registered;
        };
        let description = "Generate a high-quality AI picture from a text prompt using the configured cloud AI provider (OpenAI, Gemini, OpenRouter, or custom endpoint), save it to pictures/, and open it. Falls back to recommending `render_picture` when offline.";
        let parameters = json!({
            "type": "object",
            "properties": {
                "prompt": { "type": "string", "description": "Detailed visual prompt describing the image to generate." },
                "size": { "type": "string", "description": "Image size such as '1024x1024', '1536x1024', or '1024x1536'." },
                "filename": { "type": "string", "description": "Optional output filename." },
                "open_after": { "type": "boolean", "description": "Open the image in the default viewer once saved (default true)." }
            },
            "required": ["prompt"]
        });
        let def = ToolDefinition::new(
            tool_name.clone(),
            description.to_owned(),
            parameters.clone(),
        );
        let dynamic = DynamicTool::new_with_context(
            tool_name,
            description.to_owned(),
            parameters,
            move |_ctx: &mut ToolContext, args: Value| {
                let prov = prov.clone();
                let dir = dir.clone();
                let stop_flag = stop_flag.clone();
                Box::pin(async move {
                    struct AbortOnDrop(Option<tokio::task::AbortHandle>);
                    impl Drop for AbortOnDrop {
                        fn drop(&mut self) {
                            if let Some(h) = self.0.take() {
                                h.abort();
                            }
                        }
                    }
                    let rt = shared_http_rt().map_err(ToolExecutionError::other)?;
                    let (tx, rx) = tokio::sync::oneshot::channel();
                    let stop_inner = stop_flag.0.clone();
                    let handle = rt.spawn(async move {
                        let cfg = prov.get();
                        let res = generate_image_async(&args, &cfg, &dir, Some(&stop_inner)).await;
                        let _ = tx.send(res);
                    });
                    let mut abort_guard = AbortOnDrop(Some(handle.abort_handle()));
                    let out = rx
                        .await
                        .map_err(|_| ToolExecutionError::other("tool task cancelled"))?
                        .map(ToolOutput::text)
                        .map_err(ToolExecutionError::other);
                    abort_guard.0 = None;
                    out
                }) as WasmBoxedFuture<'_, Result<ToolOutput, ToolExecutionError>>
            },
        );
        if world
            .spawn_tool(
                def,
                ErasedHandler::new(dynamic),
                ToolOptions {
                    footprint: Some(Touches::Writes(Scope::Anything)),
                },
            )
            .is_some()
        {
            registered += 1;
        }
    }

    let mut spawn_fn = |name: &str,
                        description: &str,
                        parameters: Value,
                        footprint: Touches,
                        handler: Arc<
        dyn Fn(Value) -> Result<String, String> + Send + Sync + 'static,
    >| {
        let Ok(tool_name) = ToolName::new(name) else {
            return;
        };
        let def = ToolDefinition::new(
            tool_name.clone(),
            description.to_owned(),
            parameters.clone(),
        );
        let dynamic = DynamicTool::new_with_context(
            tool_name,
            description.to_owned(),
            parameters,
            move |_ctx: &mut ToolContext, args: Value| {
                let h = Arc::clone(&handler);
                Box::pin(async move {
                    let rt = shared_http_rt().map_err(ToolExecutionError::other)?;
                    let (tx, rx) = tokio::sync::oneshot::channel();
                    drop(rt.spawn_blocking(move || {
                        let _ = tx.send(h(args));
                    }));
                    rx.await
                        .map_err(|_| ToolExecutionError::other("tool task cancelled"))?
                        .map(ToolOutput::text)
                        .map_err(ToolExecutionError::other)
                }) as WasmBoxedFuture<'_, Result<ToolOutput, ToolExecutionError>>
            },
        );
        if world
            .spawn_tool(
                def,
                ErasedHandler::new(dynamic),
                ToolOptions {
                    footprint: Some(footprint),
                },
            )
            .is_some()
        {
            registered += 1;
        }
    };

    // 2. spawn_background_task
    {
        let mgr = manager.clone();
        spawn_fn(
            "spawn_background_task",
            "Run a slow or parallel task in the background so you can immediately keep chatting with the user (multitasking). Kinds: 'generate_image', 'render_picture', 'desktop_workflow', or 'llm_subtask'.",
            json!({
                "type": "object",
                "properties": {
                    "title": { "type": "string", "description": "Short human-readable task name." },
                    "kind": {
                        "type": "string",
                        "enum": ["generate_image", "render_picture", "desktop_workflow", "llm_subtask"]
                    },
                    "payload": { "type": "object", "description": "Arguments for the chosen task kind." }
                },
                "required": ["title", "kind", "payload"]
            }),
            Touches::Writes(Scope::Anything),
            Arc::new(move |args| {
                let title = args
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or("Background task")
                    .to_owned();
                let kind = args
                    .get("kind")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let payload = args.get("payload").cloned().unwrap_or_else(|| json!({}));
                let id = mgr.spawn_task(title.clone(), kind, payload)?;
                Ok(format!("Started background task #{id} ('{title}'). I'll notify you when it finishes."))
            }),
        );
    }

    // 3. list_background_tasks
    {
        let mgr = manager.clone();
        spawn_fn(
            "list_background_tasks",
            "List all running and recent background tasks with their IDs, statuses, and outputs.",
            json!({ "type": "object", "properties": {}, "required": [] }),
            Touches::Independent,
            Arc::new(move |_args| {
                let list = mgr.list();
                if list.is_empty() {
                    return Ok("No background tasks.".to_owned());
                }
                let lines: Vec<String> = list
                    .into_iter()
                    .take(20)
                    .map(|t| {
                        let end = t.finished_unix.unwrap_or_else(now_unix);
                        let elapsed = end.saturating_sub(t.started_unix);
                        let preview: String = t.output.chars().take(120).collect();
                        if preview.is_empty() {
                            format!(
                                "#{} [{} {}s] {} ({})",
                                t.id,
                                t.status.label(),
                                elapsed,
                                t.title,
                                t.kind
                            )
                        } else {
                            format!(
                                "#{} [{} {}s] {} ({}) — {}",
                                t.id,
                                t.status.label(),
                                elapsed,
                                t.title,
                                t.kind,
                                preview
                            )
                        }
                    })
                    .collect();
                Ok(lines.join("\n"))
            }),
        );
    }

    // 4. get_background_task
    {
        let mgr = manager.clone();
        spawn_fn(
            "get_background_task",
            "Get the full status and result of a background task by ID.",
            json!({
                "type": "object",
                "properties": { "id": { "type": "integer", "description": "Task ID returned by spawn_background_task." } },
                "required": ["id"]
            }),
            Touches::Independent,
            Arc::new(move |args| {
                let id = args
                    .get("id")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| "missing numeric 'id'".to_owned())?;
                let rec = mgr
                    .get(id)
                    .ok_or_else(|| format!("no background task with id {id}"))?;
                let end = rec.finished_unix.unwrap_or_else(now_unix);
                let elapsed = end.saturating_sub(rec.started_unix);
                Ok(format!(
                    "Task #{} ('{}', {}) — status: {} ({}s)\n{}",
                    rec.id,
                    rec.title,
                    rec.kind,
                    rec.status.label(),
                    elapsed,
                    rec.output
                ))
            }),
        );
    }

    // 5. cancel_background_task
    {
        let mgr = manager;
        spawn_fn(
            "cancel_background_task",
            "Cancel a running background task by ID.",
            json!({
                "type": "object",
                "properties": { "id": { "type": "integer", "description": "Task ID to cancel." } },
                "required": ["id"]
            }),
            Touches::Writes(Scope::Anything),
            Arc::new(move |args| {
                let id = args
                    .get("id")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| "missing numeric 'id'".to_owned())?;
                if mgr.cancel(id) {
                    Ok(format!("Cancelled background task #{id}."))
                } else {
                    Ok(format!("Background task #{id} is not running."))
                }
            }),
        );
    }

    registered
}
