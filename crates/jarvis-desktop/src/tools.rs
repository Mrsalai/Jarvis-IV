//! Adapts `desktop_control` tool specifications into `rig-ecs` tools.

use std::sync::{Arc, RwLock};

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
pub const DESKTOP_TOOL_COUNT: usize = 38;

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

/// Registers every tool from [`desktop_control::tool_definitions_mcp`] on `world`.
///
/// Returns the number of tools successfully registered.
pub fn register_desktop_tools(
    world: &mut World,
    cfg: DesktopControlConfig,
    emergency_stop: EmergencyStop,
) -> usize {
    register_desktop_tools_shared(world, Arc::new(RwLock::new(cfg)), emergency_stop)
}

fn tool_footprint(name: &str) -> Touches {
    match name {
        "list_windows"
        | "list_elements"
        | "find_element"
        | "capture_screen"
        | "get_system_status"
        | "list_monitors"
        | "find_files"
        | "list_timers"
        | "get_clipboard" => Touches::Independent,
        _ => Touches::Writes(Scope::Anything),
    }
}

async fn run_desktop_tool(
    name: String,
    args: Value,
    cfg: Arc<RwLock<DesktopControlConfig>>,
    emergency_stop: EmergencyStop,
) -> Result<ToolOutput, ToolExecutionError> {
    if emergency_stop.is_active() {
        desktop_control::request_emergency_stop();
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

    let state = Arc::new(std::sync::Mutex::new(OneshotState {
        value: None,
        waker: None,
    }));
    let tx = Arc::clone(&state);
    std::thread::Builder::new()
        .name("jarvis-desktop-tool".to_owned())
        .spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut effective_cfg = cfg
                    .read()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                // Risky-action gating is handled upstream in `jarvis-policy` via `Stage::Gate`.
                // When a call reaches execution, it was already allowed or explicitly approved.
                effective_cfg.allow_risky_actions = true;
                desktop_control::execute_tool_with_config(&name, &args, &effective_cfg)
                    .map_err(|err| ToolExecutionError::other(format!("{err:#}")))
            }))
            .unwrap_or_else(|_| Err(ToolExecutionError::other("desktop tool thread panicked")));
            if let Ok(mut guard) = tx.lock() {
                guard.value = Some(outcome);
                if let Some(waker) = guard.waker.take() {
                    waker.wake();
                }
            }
        })
        .map_err(|err| ToolExecutionError::other(format!("failed to spawn tool thread: {err}")))?;

    let result = OneshotFuture(state)
        .await
        .ok_or_else(|| ToolExecutionError::other("desktop tool thread exited without responding"))??;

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
