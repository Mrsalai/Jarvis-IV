//! Adapts `desktop_control` tool specifications into `rig-ecs` tools.

use std::sync::{Arc, OnceLock, RwLock};

use jarvis_policy::EmergencyStop;
use rig_core::completion::ToolDefinition;
use rig_core::message::{ImageMediaType, ToolName, ToolResultContent};
use rig_core::serve::ErasedHandler;
use rig_core::tool::{DynamicTool, Scope, ToolContext, ToolExecutionError, ToolOutput, Touches};
use rig_core::wasm_compat::WasmBoxedFuture;
use rig_ecs::prelude::*;
use serde_json::Value;

use crate::config::DesktopControlConfig;
use crate::desktop_control;

/// Number of desktop tools registered when enabled.
pub const DESKTOP_TOOL_COUNT: usize = 42;

/// Registers every tool from [`desktop_control::tool_definitions_mcp`] on `world`
/// using a live-updatable shared configuration.
///
/// Returns the number of tools successfully registered.
pub fn register_desktop_tools_shared(
    world: &mut World,
    cfg: Arc<RwLock<DesktopControlConfig>>,
    emergency_stop: EmergencyStop,
) -> usize {
    if let Ok(guard) = cfg.read() {
        crate::config::set_cursor_mode(guard.cursor_mode);
        desktop_control::set_interrupt_keybind(&guard.interrupt_keybind);
    }
    let mut registered = 0usize;

    for def in desktop_control::tool_definitions_mcp() {
        let Some(name_str) = def.get("name").and_then(Value::as_str) else {
            continue;
        };
        let Ok(tool_name) = ToolName::new(name_str) else {
            continue;
        };
        let description = def
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let parameters = def
            .get("inputSchema")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({ "type": "object" }));

        let definition = ToolDefinition::new(tool_name.clone(), description.clone(), parameters.clone());
        let exec_name = name_str.to_owned();
        let exec_cfg = Arc::clone(&cfg);
        let exec_stop = emergency_stop.clone();

        let dynamic = DynamicTool::new_with_context(
            tool_name,
            description,
            parameters,
            move |_ctx: &mut ToolContext, args: Value| {
                let name = exec_name.clone();
                let cfg = Arc::clone(&exec_cfg);
                let stop = exec_stop.clone();
                Box::pin(async move { run_desktop_tool(name, args, cfg, stop).await })
                    as WasmBoxedFuture<'_, Result<ToolOutput, ToolExecutionError>>
            },
        );

        let footprint = tool_footprint(name_str);
        let options = ToolOptions {
            footprint: Some(footprint),
        };
        if world
            .spawn_tool(definition, ErasedHandler::new(dynamic), options)
            .is_some()
        {
            registered = registered.saturating_add(1);
        }
    }

    registered
}

fn tool_footprint(name: &str) -> Touches {
    if desktop_control::is_read_only_safe_tool(name) {
        Touches::Independent
    } else {
        Touches::Writes(Scope::Anything)
    }
}

/// Cached background worker pool for desktop tool execution. Reusing worker
/// threads avoids paying OS thread spawn latency on every mouse/keyboard/tool call.
type DesktopToolJob = Box<dyn FnOnce() + Send + 'static>;

struct DesktopToolPool {
    sender: std::sync::mpsc::Sender<DesktopToolJob>,
}

impl DesktopToolPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<DesktopToolPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let worker_count = std::thread::available_parallelism()
                .map(|n| n.get().clamp(2, 4))
                .unwrap_or(2);
            let (tx, rx) = std::sync::mpsc::channel::<DesktopToolJob>();
            let receiver = Arc::new(std::sync::Mutex::new(rx));
            for idx in 0..worker_count {
                let worker_rx = Arc::clone(&receiver);
                let spawn = std::thread::Builder::new()
                    .name(format!("jarvis-desktop-tool-{idx}"))
                    .spawn(move || loop {
                        let job = match worker_rx.lock() {
                            Ok(guard) => guard.recv(),
                            Err(_) => break,
                        };
                        match job {
                            Ok(job) => job(),
                            Err(_) => break,
                        }
                    });
                if spawn.is_err() {
                    break;
                }
            }
            Self { sender: tx }
        })
    }

    fn submit(&self, job: DesktopToolJob) -> Result<(), String> {
        self.sender
            .send(job)
            .map_err(|_| "desktop tool worker pool unavailable".to_owned())
    }
}

async fn run_desktop_tool(
    name: String,
    args: Value,
    cfg: Arc<RwLock<DesktopControlConfig>>,
    emergency_stop: EmergencyStop,
) -> Result<ToolOutput, ToolExecutionError> {
    if emergency_stop.is_active() {
        if !desktop_control::emergency_stop_requested() {
            desktop_control::request_emergency_stop();
        }
    } else if desktop_control::emergency_stop_requested() {
        desktop_control::clear_emergency_stop();
    }

    struct OneshotState<T> {
        value: Option<T>,
        waker: Option<std::task::Waker>,
    }

    struct OneshotFuture<T>(Arc<std::sync::Mutex<OneshotState<T>>>);

    impl<T> std::future::Future for OneshotFuture<T> {
        type Output = Option<T>;

        fn poll(
            self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Self::Output> {
            match self.0.lock() {
                Ok(mut guard) => {
                    if let Some(value) = guard.value.take() {
                        std::task::Poll::Ready(Some(value))
                    } else {
                        guard.waker = Some(cx.waker().clone());
                        std::task::Poll::Pending
                    }
                }
                Err(_) => std::task::Poll::Ready(None),
            }
        }
    }

    type ToolOutcome = Result<desktop_control::ToolExecutionOutput, ToolExecutionError>;
    let call_generation = desktop_control::action_cancel_generation();
    let state: Arc<std::sync::Mutex<OneshotState<ToolOutcome>>> =
        Arc::new(std::sync::Mutex::new(OneshotState {
            value: None,
            waker: None,
        }));
    let tx = Arc::clone(&state);
    let job: DesktopToolJob = Box::new(move || {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if desktop_control::action_cancel_generation() != call_generation {
                return Err(ToolExecutionError::other("Desktop tool call was cancelled."));
            }
            let mut effective_cfg = match cfg.read() {
                Ok(g) => g.clone(),
                Err(_) => {
                    return Err(ToolExecutionError::other(
                        "Desktop control configuration is unavailable (lock poisoned).",
                    ));
                }
            };
            // Risky-action gating is handled upstream in `jarvis-policy` via `Stage::Gate`.
            // When a call reaches execution, it was already allowed or explicitly approved.
            effective_cfg.allow_risky_actions = true;
            desktop_control::execute_tool_with_config_cancelled(
                &name,
                &args,
                &effective_cfg,
                call_generation,
            )
            .map_err(|err| ToolExecutionError::other(format!("{err:#}")))
        }))
        .unwrap_or_else(|_| Err(ToolExecutionError::other("desktop tool worker panicked")));
        if let Ok(mut guard) = tx.lock() {
            guard.value = Some(outcome);
            if let Some(waker) = guard.waker.take() {
                waker.wake();
            }
        }
    });
    DesktopToolPool::global()
        .submit(job)
        .map_err(ToolExecutionError::other)?;

    let result = OneshotFuture(state)
        .await
        .ok_or_else(|| ToolExecutionError::other("desktop tool worker exited without responding"))??;

    if let Some(b64) = result.image_base64 {
        let media_type = match result.image_mime {
            Some("image/png") => ImageMediaType::PNG,
            Some("image/webp") => ImageMediaType::WEBP,
            Some("image/gif") => ImageMediaType::GIF,
            _ => ImageMediaType::JPEG,
        };
        ToolOutput::content(vec![
            ToolResultContent::text(result.text),
            ToolResultContent::image_base64(b64, Some(media_type), None),
        ])
    } else {
        Ok(ToolOutput::text(result.text))
    }
}
