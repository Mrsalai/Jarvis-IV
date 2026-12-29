//! Minimal stdio JSON-RPC 2.0 MCP server exposing `jarvis-desktop` tools.
//!
//! Invoked via `jarvis.exe --mcp-desktop` so external MCP clients (such as `agy`)
//! can call JARVIS native Windows tools gated by `jarvis-policy`.

use std::io::{BufRead, Write};

use jarvis_desktop::config::DesktopControlConfig;
use jarvis_desktop::desktop_control;
use jarvis_policy::{
    ActionTier, JarvisPolicySettings, app_list_refusal, classify_tool_call, is_auto_allowed,
};
use serde_json::{Map, Value, json};

/// Runs the blocking stdio JSON-RPC 2.0 MCP server loop until EOF.
pub fn run_stdio_mcp_server(home: &crate::settings_io::PortableHome) -> std::io::Result<()> {
    desktop_control::ensure_dpi_aware();
    let settings_path = home.settings();
    let mut last_mtime = std::fs::metadata(&settings_path)
        .ok()
        .and_then(|m| m.modified().ok());
    let mut gui_cfg = crate::settings_io::load_gui_config(home);
    jarvis_desktop::set_cursor_mode(gui_cfg.desktop.cursor_mode);

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();

    for line in stdin.lock().lines() {
        let raw = line?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(req) = serde_json::from_str::<Value>(trimmed) else {
            let err = json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32700, "message": "Parse error" }
            });
            writeln!(out, "{err}")?;
            out.flush()?;
            continue;
        };

        let Some(req_obj) = req.as_object() else {
            let err = json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32600, "message": "Invalid Request" }
            });
            writeln!(out, "{err}")?;
            out.flush()?;
            continue;
        };

        let id = req_obj.get("id").cloned();
        let Some(method) = req_obj.get("method").and_then(Value::as_str) else {
            if let Some(id_val) = id {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": id_val,
                    "error": { "code": -32600, "message": "Invalid Request: missing method" }
                });
                writeln!(out, "{err}")?;
                out.flush()?;
            }
            continue;
        };
        let params = req_obj.get("params").cloned().unwrap_or_else(|| json!({}));

        let Some(id_val) = id else {
            // Notification (e.g. notifications/initialized); no response required.
            continue;
        };

        // Reload settings.toml when modified so policy changes apply live.
        let current_mtime = std::fs::metadata(&settings_path)
            .ok()
            .and_then(|m| m.modified().ok());
        if current_mtime != last_mtime {
            last_mtime = current_mtime;
            gui_cfg = crate::settings_io::load_gui_config(home);
            jarvis_desktop::set_cursor_mode(gui_cfg.desktop.cursor_mode);
        }
        let cfg = &gui_cfg.desktop;
        let policy = &gui_cfg.policy;

        let response = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {
                        "tools": {}
                    },
                    "serverInfo": {
                        "name": "jarvis-desktop",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }
            }),
            "ping" => json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "result": {}
            }),
            "tools/list" => {
                let tools = if cfg.enabled {
                    desktop_control::tool_definitions_mcp()
                } else {
                    Vec::new()
                };
                json!({
                    "jsonrpc": "2.0",
                    "id": id_val,
                    "result": {
                        "tools": tools
                    }
                })
            }
            "tools/call" => handle_tools_call(id_val, &params, home, &gui_cfg, cfg, policy),
            _ => json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "error": {
                    "code": -32601,
                    "message": format!("Method not found: {method}")
                }
            }),
        };

        writeln!(out, "{response}")?;
        out.flush()?;
    }

    Ok(())
}

fn handle_tools_call(
    id: Value,
    params: &Value,
    home: &crate::settings_io::PortableHome,
    gui_cfg: &crate::settings_io::JarvisGuiConfig,
    cfg: &DesktopControlConfig,
    policy: &JarvisPolicySettings,
) -> Value {
    let Some(name) = params.get("name").and_then(Value::as_str) else {
        return json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32602, "message": "Missing tool name" }
        });
    };
    let args = match params.get("arguments") {
        None | Some(Value::Null) => json!({}),
        Some(obj) if obj.is_object() => obj.clone(),
        Some(_) => {
            return json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32602, "message": "Tool arguments must be a JSON object" }
            });
        }
    };
    let args_map: Map<String, Value> = args.as_object().cloned().unwrap_or_default();

    if !cfg.enabled {
        return tool_error_result(id, "Desktop control is disabled in Settings.".to_owned());
    }
    if let Some(refusal) = app_list_refusal(name, &args_map, policy) {
        return tool_error_result(id, refusal);
    }

    let (tier, reason) = classify_tool_call(name, &args_map, policy);
    if tier != ActionTier::Safe && home.emergency_stop_flag().exists() {
        return tool_error_result(
            id,
            "Emergency stop is active in J.A.R.V.I.S. Clear emergency stop to re-enable desktop actions."
                .to_owned(),
        );
    }
    if gui_cfg.llm.confirm_cloud_uploads
        && let Some((label, desc)) = crate::settings_io::describe_cloud_tool_call(name, &args_map)
    {
        return tool_error_result(
            id,
            format!(
                "Blocked by Very Safe cloud-upload guard ({label}): {desc} Switch out of Very Safe mode or run this action from the J.A.R.V.I.S. Control Center to approve it."
            ),
        );
    }
    let is_compound = matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "desktop_actions" | "spawn_background_task"
    );
    let auto_allowed = !is_compound && is_auto_allowed(name, policy);
    if tier == ActionTier::Risky && !policy.allow_risky_actions && !auto_allowed {
        let msg = reason.unwrap_or_else(|| format!("Tool `{name}` requires approval."));
        return tool_error_result(
            id,
            format!("Blocked by jarvis-policy (Risky action): {msg}"),
        );
    }

    let mut effective_cfg = cfg.clone();
    // Policy already verified Risky/auto_allow_tools above.
    effective_cfg.allow_risky_actions = true;
    desktop_control::set_cloud_screenshot_guard(gui_cfg.llm.confirm_cloud_uploads);
    let exec_res = desktop_control::execute_tool_with_config(name, &args, &effective_cfg);
    desktop_control::end_action_watch_session();
    match exec_res {
        Ok(output) => {
            let mut content = vec![json!({
                "type": "text",
                "text": output.text
            })];
            if let Some(b64) = output.image_base64 {
                content.push(json!({
                    "type": "image",
                    "data": b64,
                    "mimeType": output.image_mime.unwrap_or("image/jpeg")
                }));
            }
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "content": content,
                    "isError": false
                }
            })
        }
        Err(err) => tool_error_result(id, format!("{err:#}")),
    }
}

fn tool_error_result(id: Value, message: String) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": {
            "content": [{ "type": "text", "text": message }],
            "isError": true
        }
    })
}
