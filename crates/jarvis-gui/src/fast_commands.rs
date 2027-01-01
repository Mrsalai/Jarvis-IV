//! Zero-LLM local fast-path for high-confidence media, app launch, and window focus commands.
//!
//! Runs deterministic actions directly in `< 50 ms` without consuming LLM tokens or waiting
//! for a remote round-trip. Any ambiguous, compound, or failing request falls through cleanly
//! to the normal LLM agent.

use jarvis_desktop::config::DesktopControlConfig;
use jarvis_desktop::desktop_control;
use jarvis_policy::{ActionTier, EmergencyStop, JarvisPolicySettings, app_list_refusal, classify_tool_call};
use serde_json::json;

/// A deterministic desktop command executable locally without an LLM round-trip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FastCommand {
    /// Send a Windows media or volume key action.
    Media {
        action: &'static str,
        steps: i32,
        reply: &'static str,
    },
    /// Launch a desktop application by name.
    LaunchApp { target: String },
    /// Bring a visible window matching `query` to the foreground.
    FocusWindow { query: String },
    /// Execute a deterministic tool call directly. When `use_foreground_title`
    /// is true, `title_query` is populated from the current foreground window.
    Tool {
        tool: &'static str,
        args: serde_json::Value,
        use_foreground_title: bool,
        reply: &'static str,
    },
}

fn normalize_command(raw: &str) -> String {
    let mut s = raw
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    loop {
        let mut stripped_any = false;
        for prefix in ["hey jarvis,", "hey jarvis ", "jarvis,", "jarvis ", "please "] {
            if let Some(rest) = s.strip_prefix(prefix) {
                s = rest.trim().to_owned();
                stripped_any = true;
            }
        }
        if !stripped_any {
            break;
        }
    }
    while let Some(stripped) = s.strip_suffix('.').or_else(|| s.strip_suffix('!')) {
        s = stripped.trim().to_owned();
    }
    s
}

/// Parses a user prompt into a high-confidence [`FastCommand`], or `None` if it should go to the LLM.
pub fn parse_fast_command(raw: &str) -> Option<FastCommand> {
    if raw.contains('?') {
        return None;
    }
    let normalized = normalize_command(raw);
    if normalized.is_empty() {
        return None;
    }
    for connector in [" and ", " then ", " after ", " before ", " with ", " in ", " on "] {
        if normalized.contains(connector) {
            return None;
        }
    }

    match normalized.as_str() {
        "pause" | "play" | "resume" | "pause music" | "resume music" | "play pause"
        | "pause the music" | "resume the music" => {
            return Some(FastCommand::Media {
                action: "play_pause",
                steps: 1,
                reply: "Done, sir.",
            });
        }
        "next" | "next song" | "next track" | "skip" | "skip song" | "skip track" => {
            return Some(FastCommand::Media {
                action: "next",
                steps: 1,
                reply: "Skipped to the next track.",
            });
        }
        "previous" | "previous song" | "previous track" => {
            return Some(FastCommand::Media {
                action: "previous",
                steps: 1,
                reply: "Back to the previous track.",
            });
        }
        "mute" | "unmute" | "mute audio" | "mute volume" | "unmute audio" => {
            return Some(FastCommand::Media {
                action: "mute",
                steps: 1,
                reply: "Audio toggled, sir.",
            });
        }
        "volume up" | "turn up the volume" | "turn up volume" | "louder" => {
            return Some(FastCommand::Media {
                action: "volume_up",
                steps: 5,
                reply: "Turned the volume up.",
            });
        }
        "volume down" | "turn down the volume" | "turn down volume" | "quieter" | "softer" => {
            return Some(FastCommand::Media {
                action: "volume_down",
                steps: 5,
                reply: "Turned the volume down.",
            });
        }
        "minimize" | "minimize window" | "minimize this window" => {
            return Some(FastCommand::Tool {
                tool: "minimize_window",
                args: json!({ "include_screenshot": false }),
                use_foreground_title: true,
                reply: "Window minimized, sir.",
            });
        }
        "maximize" | "maximize window" | "maximize this window" => {
            return Some(FastCommand::Tool {
                tool: "maximize_window",
                args: json!({ "include_screenshot": false }),
                use_foreground_title: true,
                reply: "Window maximized, sir.",
            });
        }
        "snap left" | "snap window left" => {
            return Some(FastCommand::Tool {
                tool: "snap_window",
                args: json!({ "edge": "left", "include_screenshot": false }),
                use_foreground_title: true,
                reply: "Snapped left, sir.",
            });
        }
        "snap right" | "snap window right" => {
            return Some(FastCommand::Tool {
                tool: "snap_window",
                args: json!({ "edge": "right", "include_screenshot": false }),
                use_foreground_title: true,
                reply: "Snapped right, sir.",
            });
        }
        "snap top left" => {
            return Some(FastCommand::Tool {
                tool: "snap_window",
                args: json!({ "edge": "top_left", "include_screenshot": false }),
                use_foreground_title: true,
                reply: "Snapped to the top left.",
            });
        }
        "snap top right" => {
            return Some(FastCommand::Tool {
                tool: "snap_window",
                args: json!({ "edge": "top_right", "include_screenshot": false }),
                use_foreground_title: true,
                reply: "Snapped to the top right.",
            });
        }
        "snap bottom left" => {
            return Some(FastCommand::Tool {
                tool: "snap_window",
                args: json!({ "edge": "bottom_left", "include_screenshot": false }),
                use_foreground_title: true,
                reply: "Snapped to the bottom left.",
            });
        }
        "snap bottom right" => {
            return Some(FastCommand::Tool {
                tool: "snap_window",
                args: json!({ "edge": "bottom_right", "include_screenshot": false }),
                use_foreground_title: true,
                reply: "Snapped to the bottom right.",
            });
        }
        "center window" | "center this window" => {
            return Some(FastCommand::Tool {
                tool: "snap_window",
                args: json!({ "edge": "center", "include_screenshot": false }),
                use_foreground_title: true,
                reply: "Window centered, sir.",
            });
        }
        "move window to next monitor" | "move to next monitor" | "move to other monitor" => {
            return Some(FastCommand::Tool {
                tool: "move_window_to_monitor",
                args: json!({ "direction": "next", "include_screenshot": false }),
                use_foreground_title: true,
                reply: "Moved to the next monitor.",
            });
        }
        "move window to previous monitor" | "move to previous monitor" => {
            return Some(FastCommand::Tool {
                tool: "move_window_to_monitor",
                args: json!({ "direction": "previous", "include_screenshot": false }),
                use_foreground_title: true,
                reply: "Moved to the previous monitor.",
            });
        }
        "hide other windows" | "focus mode" => {
            return Some(FastCommand::Tool {
                tool: "hide_other_windows",
                args: json!({ "include_screenshot": false }),
                use_foreground_title: false,
                reply: "Other windows minimized, sir.",
            });
        }
        "scroll down" => {
            return Some(FastCommand::Tool {
                tool: "mouse_scroll",
                args: json!({ "delta": -5, "include_screenshot": false }),
                use_foreground_title: false,
                reply: "Scrolled down.",
            });
        }
        "scroll up" => {
            return Some(FastCommand::Tool {
                tool: "mouse_scroll",
                args: json!({ "delta": 5, "include_screenshot": false }),
                use_foreground_title: false,
                reply: "Scrolled up.",
            });
        }
        "go back" | "navigate back" => {
            return Some(FastCommand::Tool {
                tool: "keyboard_press",
                args: json!({ "combo": "Alt+Left", "include_screenshot": false }),
                use_foreground_title: false,
                reply: "Going back.",
            });
        }
        "go forward" | "navigate forward" => {
            return Some(FastCommand::Tool {
                tool: "keyboard_press",
                args: json!({ "combo": "Alt+Right", "include_screenshot": false }),
                use_foreground_title: false,
                reply: "Going forward.",
            });
        }
        "refresh" | "reload" | "refresh page" | "reload page" => {
            return Some(FastCommand::Tool {
                tool: "keyboard_press",
                args: json!({ "combo": "Ctrl+R", "include_screenshot": false }),
                use_foreground_title: false,
                reply: "Refreshed, sir.",
            });
        }
        "new tab" | "open new tab" => {
            return Some(FastCommand::Tool {
                tool: "keyboard_press",
                args: json!({ "combo": "Ctrl+T", "include_screenshot": false }),
                use_foreground_title: false,
                reply: "Opened a new tab.",
            });
        }
        "undo" => {
            return Some(FastCommand::Tool {
                tool: "keyboard_press",
                args: json!({ "combo": "Ctrl+Z", "include_screenshot": false }),
                use_foreground_title: false,
                reply: "Undone, sir.",
            });
        }
        _ => {}
    }

    for prefix in ["open ", "launch "] {
        if let Some(target) = normalized.strip_prefix(prefix) {
            let target = target.trim();
            if !target.is_empty()
                && !target.contains(" to ")
                && target.split_whitespace().count() <= 3
            {
                return Some(FastCommand::LaunchApp {
                    target: target.to_owned(),
                });
            }
        }
    }

    for prefix in ["switch to ", "focus "] {
        if let Some(query) = normalized.strip_prefix(prefix) {
            let query = query.trim();
            if !query.is_empty() && query.split_whitespace().count() <= 3 {
                return Some(FastCommand::FocusWindow {
                    query: query.to_owned(),
                });
            }
        }
    }

    None
}

/// Attempts to execute `text` locally via [`parse_fast_command`], respecting `jarvis-policy`
/// and `EmergencyStop`. Returns `None` whenever the prompt should fall through to the LLM.
pub fn try_execute_fast_command(
    text: &str,
    cfg: &DesktopControlConfig,
    policy: &JarvisPolicySettings,
    emergency_stop: &EmergencyStop,
) -> Option<(String, String)> {
    let cmd = parse_fast_command(text)?;
    if !cfg.enabled || emergency_stop.is_active() {
        return None;
    }

    let (tool_name, args, reply) = match cmd {
        FastCommand::Media {
            action,
            steps,
            reply,
        } => (
            "system_media_control",
            json!({
                "action": action,
                "steps": steps,
                "include_screenshot": false
            }),
            reply.to_owned(),
        ),
        FastCommand::LaunchApp { target } => (
            "launch_app",
            json!({
                "target": target,
                "include_screenshot": false
            }),
            format!("Opening {target}, sir."),
        ),
        FastCommand::FocusWindow { query } => (
            "focus_window",
            json!({
                "title_query": query,
                "include_screenshot": false
            }),
            format!("Switched to {query}, sir."),
        ),
        FastCommand::Tool {
            tool,
            mut args,
            use_foreground_title,
            reply,
        } => {
            if use_foreground_title {
                let title = desktop_control::foreground_window_title()?;
                if title.trim().is_empty() {
                    return None;
                }
                if let Some(obj) = args.as_object_mut() {
                    obj.insert("title_query".to_owned(), json!(title));
                }
            }
            (tool, args, reply.to_owned())
        }
    };

    let args_map = args.as_object().cloned().unwrap_or_default();
    if app_list_refusal(tool_name, &args_map, policy).is_some() {
        return None;
    }
    let (tier, _) = classify_tool_call(tool_name, &args_map, policy);
    if tier == ActionTier::Risky && !policy.allow_risky_actions {
        return None;
    }

    let mut effective_cfg = cfg.clone();
    effective_cfg.allow_risky_actions = true;
    let res = desktop_control::execute_tool_with_config(tool_name, &args, &effective_cfg);
    desktop_control::end_action_watch_session();
    match res {
        Ok(_) => Some((tool_name.to_owned(), reply)),
        Err(_) => None,
    }
}
