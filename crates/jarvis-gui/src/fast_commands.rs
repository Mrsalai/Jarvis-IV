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
