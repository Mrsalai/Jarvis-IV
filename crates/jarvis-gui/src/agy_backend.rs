//! Antigravity CLI (`agy`) LLM backend for J.A.R.V.I.S.
//!
//! Uses the user's existing signed-in Antigravity subscription (`agy login`)
//! by spawning `agy -p ... --output-format stream-json --disable-slash-commands`
//! and streaming `text_delta` fragments back to the UI/voice pipeline.

use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use crossbeam_channel::Sender;
use serde_json::Value;

use crate::agent_bridge::AgentEvent;

/// Parsed events emitted by `agy --output-format stream-json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgyStreamEvent {
    Init {
        conversation_id: String,
    },
    TextDelta(String),
    ToolActivity {
        name: String,
        state: String,
    },
    Result {
        conversation_id: Option<String>,
        status: String,
        response: Option<String>,
        error: Option<String>,
    },
}

/// Resolves the `agy` executable path from a custom override, `PATH`, or the
/// default Windows install location (`%LOCALAPPDATA%\agy\bin\agy.exe`).
pub fn resolve_agy_executable(custom_path: &str) -> Option<PathBuf> {
    let trimmed = custom_path.trim();
    if !trimmed.is_empty() {
        let candidate = Path::new(trimmed);
        if candidate.is_file() {
            return Some(candidate.to_path_buf());
        }
    }

    let exe_name = if cfg!(target_os = "windows") {
        "agy.exe"
    } else {
        "agy"
    };

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
            let candidate = PathBuf::from(local_app_data)
                .join("agy")
                .join("bin")
                .join("agy.exe");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    None
}

/// Parses a single NDJSON line from `agy --output-format stream-json`.
pub fn parse_agy_stream_line(line: &str) -> Option<AgyStreamEvent> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let val: Value = serde_json::from_str(trimmed).ok()?;
    match val.get("event").and_then(Value::as_str)? {
        "init" => {
            let cid = val
                .get("conversation_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())?;
            Some(AgyStreamEvent::Init {
                conversation_id: cid.to_owned(),
            })
        }
        "step_update" => {
            let step = val.get("step_update")?;
            let step_type = step.get("step_type").and_then(Value::as_str)?;
            if step_type == "agent_response" {
                let delta = step
                    .get("text_delta")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())?;
                return Some(AgyStreamEvent::TextDelta(delta.to_owned()));
            }
            if step_type == "user_input" {
                return None;
            }
            let name = step
                .get("tool_name")
                .or_else(|| step.get("name"))
                .and_then(Value::as_str)
                .unwrap_or(step_type)
                .to_owned();
            let state = step
                .get("state")
                .and_then(Value::as_str)
                .unwrap_or("ACTIVE")
                .to_owned();
            Some(AgyStreamEvent::ToolActivity { name, state })
        }
        "result" => {
            let result = val.get("result")?;
            let conversation_id = result
                .get("conversation_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let status = result
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("UNKNOWN")
                .to_owned();
            let response = result
                .get("response")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let error = result
                .get("error")
                .and_then(Value::as_str)
                .map(str::to_owned);
            Some(AgyStreamEvent::Result {
                conversation_id,
                status,
                response,
                error,
            })
        }
        _ => None,
    }
}

/// Parses tab-separated model lines emitted by `agy models`.
pub fn parse_agy_models_output(stdout: &str) -> Vec<String> {
    let mut models = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        let Some((id, _label)) = trimmed.split_once('\t') else {
            continue;
        };
        let id = id.trim();
        if !id.is_empty() && !models.iter().any(|existing: &String| existing == id) {
            models.push(id.to_owned());
        }
    }
    models
}

/// Runs `agy models` and returns the available model IDs for the signed-in account.
pub fn fetch_agy_models(custom_path: &str) -> Result<Vec<String>, String> {
    let exe = resolve_agy_executable(custom_path).ok_or_else(|| {
        "Antigravity CLI (`agy`) not found. Install it or set the path to agy.exe in Base URL."
            .to_owned()
    })?;
    let mut cmd = Command::new(&exe);
    cmd.arg("models")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let output = cmd
        .output()
        .map_err(|err| format!("Failed to run `agy models`: {err}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let models = parse_agy_models_output(&stdout);
    if !models.is_empty() {
        return Ok(models);
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let msg = stderr.trim();
    if msg.is_empty() {
        Err("`agy models` returned no models. Run `agy login` if needed.".to_owned())
    } else {
        Err(format!("`agy models` failed: {msg}"))
    }
}

/// Manages multi-turn conversations against the local `agy` CLI.
pub struct AgyBackend {
    exe: PathBuf,
    model: String,
    persona_prompt: String,
    conversation_id: Arc<Mutex<Option<String>>>,
    active_child: Arc<Mutex<Option<(u64, Child)>>>,
    cancelled: Arc<Mutex<Arc<AtomicBool>>>,
    turn_seq: Arc<AtomicU64>,
}

impl AgyBackend {
    pub fn new(exe: PathBuf, model: String, persona_prompt: String) -> Self {
        Self {
            exe,
            model,
            persona_prompt,
            conversation_id: Arc::new(Mutex::new(None)),
            active_child: Arc::new(Mutex::new(None)),
            cancelled: Arc::new(Mutex::new(Arc::new(AtomicBool::new(false)))),
            turn_seq: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Updates the system prompt sent on subsequent `agy` turns.
    pub fn set_persona_prompt(&mut self, prompt: String) {
        self.persona_prompt = prompt;
    }

    /// Resets the active `agy` conversation ID and cancels any in-flight turn.
    pub fn reset_conversation(&self) {
        self.cancel();
        self.turn_seq.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut guard) = self.conversation_id.lock() {
            *guard = None;
        }
    }

    /// Terminates any in-flight `agy` turn.
    pub fn cancel(&self) {
        if let Ok(guard) = self.cancelled.lock() {
            guard.store(true, Ordering::Release);
        }
        if let Ok(mut guard) = self.active_child.lock()
            && let Some((_, mut child)) = guard.take()
        {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    /// Sends a user prompt to `agy` on a background thread and streams
    /// [`AgentEvent`] updates back over `evt_tx`.
    pub fn send_message(&self, text: String, evt_tx: Sender<AgentEvent>) {
        self.cancel();
        let turn_id = self.turn_seq.fetch_add(1, Ordering::AcqRel).saturating_add(1);
        let cancelled = Arc::new(AtomicBool::new(false));
        if let Ok(mut guard) = self.cancelled.lock() {
            *guard = Arc::clone(&cancelled);
        }

        let exe = self.exe.clone();
        let model = self.model.clone();
        let persona_prompt = self.persona_prompt.clone();
        let conversation_id = Arc::clone(&self.conversation_id);
        let active_child = Arc::clone(&self.active_child);
        let turn_seq = Arc::clone(&self.turn_seq);

        let _ = thread::Builder::new()
            .name("jarvis-agy-turn".to_owned())
            .spawn(move || {
                let existing_conv = conversation_id.lock().ok().and_then(|g| g.clone());
                let prompt = if existing_conv.is_none() && !persona_prompt.is_empty() {
                    format!("{persona_prompt}\n\nUser: {text}")
                } else {
                    text
                };

                let mut cmd = Command::new(&exe);
                cmd.arg("-p")
                    .arg(&prompt)
                    .arg("--output-format")
                    .arg("stream-json")
                    .arg("--disable-slash-commands");
                if !model.trim().is_empty() {
                    cmd.arg("--model").arg(model.trim());
                }
                if let Some(cid) = existing_conv.as_deref() {
                    cmd.arg("--conversation").arg(cid);
                }
                cmd.stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped());

                #[cfg(target_os = "windows")]
                {
                    use std::os::windows::process::CommandExt;
                    // CREATE_NO_WINDOW prevents a console flash when running from the tray/HUD.
                    cmd.creation_flags(0x0800_0000);
                }

                let mut child = match cmd.spawn() {
                    Ok(c) => c,
                    Err(err) => {
                        let _ = evt_tx.send(AgentEvent::Error(format!(
                            "Failed to launch Antigravity CLI ({}): {err}",
                            exe.display()
                        )));
                        let _ = evt_tx.send(AgentEvent::TurnFinished);
                        return;
                    }
                };

                let stdout = child.stdout.take();
                let stderr = child.stderr.take();
                let stderr_handle = stderr.map(|mut err_stream| {
                    thread::Builder::new()
                        .name("jarvis-agy-stderr".to_owned())
                        .spawn(move || {
                            let mut err_buf = String::new();
                            let _ = err_stream.read_to_string(&mut err_buf);
                            err_buf
                        })
                        .ok()
                });
                if let Ok(mut guard) = active_child.lock() {
                    if cancelled.load(Ordering::Acquire)
                        || turn_seq.load(Ordering::Acquire) != turn_id
                    {
                        drop(guard);
                        let _ = child.kill();
                        let _ = child.wait();
                        if let Some(Some(handle)) = stderr_handle {
                            let _ = handle.join();
                        }
                        return;
                    }
                    if let Some((_, mut prev)) = guard.replace((turn_id, child)) {
                        let _ = prev.kill();
                        let _ = prev.wait();
                    }
                }

                let mut emitted_any_delta = false;
                let mut emitted_error = false;
                if let Some(out) = stdout {
                    for line in BufReader::new(out).lines().map_while(Result::ok) {
                        if cancelled.load(Ordering::Acquire) {
                            break;
                        }
                        match parse_agy_stream_line(&line) {
                            Some(AgyStreamEvent::Init {
                                conversation_id: cid,
                            }) => {
                                if !cancelled.load(Ordering::Acquire)
                                    && turn_seq.load(Ordering::Acquire) == turn_id
                                    && let Ok(mut guard) = conversation_id.lock()
                                {
                                    *guard = Some(cid);
                                }
                            }
                            Some(AgyStreamEvent::TextDelta(delta)) => {
                                emitted_any_delta = true;
                                let _ = evt_tx.send(AgentEvent::TextDelta(delta));
                            }
                            Some(AgyStreamEvent::ToolActivity { name, state }) => {
                                if state.eq_ignore_ascii_case("ACTIVE") {
                                    let _ = evt_tx.send(AgentEvent::ToolStarted {
                                        name,
                                        args: String::new(),
                                    });
                                } else if state.eq_ignore_ascii_case("DONE") {
                                    let _ = evt_tx.send(AgentEvent::ToolFinished {
                                        name,
                                        ok: true,
                                        summary: "completed".to_owned(),
                                    });
                                }
                            }
                            Some(AgyStreamEvent::Result {
                                conversation_id: cid,
                                status,
                                response,
                                error,
                            }) => {
                                if !cancelled.load(Ordering::Acquire)
                                    && turn_seq.load(Ordering::Acquire) == turn_id
                                    && let Some(c) = cid
                                    && let Ok(mut guard) = conversation_id.lock()
                                {
                                    *guard = Some(c);
                                }
                                if status.eq_ignore_ascii_case("SUCCESS") {
                                    if !emitted_any_delta
                                        && let Some(resp) =
                                            response.filter(|s| !s.trim().is_empty())
                                    {
                                        let _ = evt_tx.send(AgentEvent::TextDelta(resp));
                                    }
                                } else {
                                    emitted_error = true;
                                    let _ = evt_tx.send(AgentEvent::Error(error.unwrap_or_else(
                                        || format!("Antigravity CLI returned status: {status}"),
                                    )));
                                }
                            }
                            None => {}
                        }
                    }
                }

                let exit_ok = active_child
                    .lock()
                    .ok()
                    .and_then(|mut g| {
                        if g.as_ref().is_some_and(|(id, _)| *id == turn_id) {
                            g.take().map(|(_, c)| c)
                        } else {
                            None
                        }
                    })
                    .and_then(|mut c| c.wait().ok())
                    .is_some_and(|s| s.success());

                if !cancelled.load(Ordering::Acquire) {
                    let err_buf = stderr_handle
                        .flatten()
                        .and_then(|h| h.join().ok())
                        .unwrap_or_default();
                    if !exit_ok && !emitted_error {
                        let msg = err_buf.trim();
                        if msg.is_empty() {
                            let _ = evt_tx.send(AgentEvent::Error(
                                "Antigravity CLI exited with an error. Run `agy login` if needed."
                                    .to_owned(),
                            ));
                        } else {
                            let _ = evt_tx.send(AgentEvent::Error(format!(
                                "Antigravity CLI error: {msg}"
                            )));
                        }
                    }
                    let _ = evt_tx.send(AgentEvent::TurnFinished);
                }
            });
    }
}
