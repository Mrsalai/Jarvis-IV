//! Tiered safety policy and emergency stop for J.A.R.V.I.S. tools.
//!
//! Classifies tool calls into [`ActionTier::Safe`], [`ActionTier::Reversible`],
//! and [`ActionTier::Risky`]. While [`EmergencyStop`] is active, all non-safe
//! calls are refused immediately.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[cfg(test)]
mod tests;

/// Plugin identifier recorded in gate decisions and approval reasons.
pub const ORIGIN: &str = "jarvis-policy";

/// Risk classification of a tool call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ActionTier {
    /// Read-only inspection calls that always proceed.
    Safe,
    /// Reversible desktop or UI actions blocked only by emergency stop or app lists.
    Reversible,
    /// High-impact or destructive actions requiring approval by default.
    Risky,
}

/// Settings read from `[jarvis_policy]` in `settings.toml`.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct JarvisPolicySettings {
    /// Allow risky actions without asking for approval.
    pub allow_risky_actions: bool,
    /// Additional tool names treated as [`ActionTier::Risky`].
    pub extra_tier2_tools: Vec<String>,
    /// Additional tool names treated as [`ActionTier::Safe`].
    pub auto_allow_tools: Vec<String>,
    /// If non-empty, targeted app/window names must match an entry.
    pub app_allowlist: Vec<String>,
    /// Targeted app/window names that are always refused.
    pub app_denylist: Vec<String>,
}

/// Process-shared emergency stop flag checked by policy gates and desktop tools.
#[derive(Clone, Default, Debug)]
pub struct EmergencyStop(pub Arc<AtomicBool>);

impl EmergencyStop {
    /// Returns true while emergency stop is engaged.
    pub fn is_active(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    /// Engages emergency stop.
    pub fn trigger(&self) {
        self.0.store(true, Ordering::Release);
    }

    /// Clears emergency stop.
    pub fn clear(&self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Returns true if `name` is explicitly listed in `settings.auto_allow_tools`
/// and NOT listed in `settings.extra_tier2_tools`.
///
/// NOTE: Auto-allow only skips interactive confirmation prompts for non-compound
/// calls — it never bypasses [`EmergencyStop`] or inner-step inspection of
/// `desktop_actions` / `spawn_background_task`.
pub fn is_auto_allowed(name: &str, settings: &JarvisPolicySettings) -> bool {
    let normalized_name = name.trim().to_ascii_lowercase();
    if settings
        .extra_tier2_tools
        .iter()
        .any(|entry| entry.trim().eq_ignore_ascii_case(&normalized_name))
    {
        return false;
    }
    settings
        .auto_allow_tools
        .iter()
        .any(|entry| entry.trim().eq_ignore_ascii_case(&normalized_name))
}

/// Classifies a tool call and returns an optional human-readable risk reason.
pub fn classify_tool_call(
    name: &str,
    args: &Map<String, Value>,
    settings: &JarvisPolicySettings,
) -> (ActionTier, Option<String>) {
    let normalized_name = name.trim().to_ascii_lowercase();
    let name = normalized_name.as_str();

    if settings
        .extra_tier2_tools
        .iter()
        .any(|entry| entry.trim().eq_ignore_ascii_case(name))
    {
        return (
            ActionTier::Risky,
            Some(format!("Tool `{name}` requires confirmation.")),
        );
    }

    if matches!(
        name,
        "list_windows"
            | "list_elements"
            | "find_element"
            | "capture_screen"
            | "get_system_status"
            | "list_monitors"
            | "find_files"
            | "list_timers"
            | "get_clipboard"
            | "get_now_playing"
            | "list_background_tasks"
            | "get_background_task"
            | "recall_memories"
    ) {
        return (ActionTier::Safe, None);
    }

    match name {
        "close_window" => (
            ActionTier::Risky,
            Some(describe_target(name, "Close window", args)),
        ),
        "hide_other_windows" => (
            ActionTier::Risky,
            Some("Hide all other open windows.".to_owned()),
        ),
        "shell" => (
            ActionTier::Risky,
            Some("Run a shell command on this PC.".to_owned()),
        ),
        "delete" => (
            ActionTier::Risky,
            Some("Delete a file from disk.".to_owned()),
        ),
        "system_power" => (
            ActionTier::Risky,
            Some("Perform a system power action (lock screen or turn off display).".to_owned()),
        ),
        "keyboard_press" => {
            if let Some(chord) = dangerous_key_chord(args) {
                (
                    ActionTier::Risky,
                    Some(format!("Send sensitive shortcut `{chord}`.")),
                )
            } else {
                (ActionTier::Reversible, None)
            }
        }
        "desktop_actions" => {
            if let Some(steps) = args.get("steps").and_then(Value::as_array) {
                for step in steps {
                    let Some(step_obj) = step.as_object() else {
                        continue;
                    };
                    let Some(action) = step_obj.get("action").and_then(Value::as_str) else {
                        continue;
                    };
                    let (tier, reason) = classify_tool_call(action, step_obj, settings);
                    if tier == ActionTier::Risky {
                        return (ActionTier::Risky, reason);
                    }
                }
            }
            (ActionTier::Reversible, None)
        }
        "spawn_background_task" => {
            if let Some(payload) = args.get("payload").and_then(Value::as_object) {
                let kind = args
                    .get("kind")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase();
                match kind.as_str() {
                    "generate_image" | "render_picture" => {
                        return classify_tool_call(&kind, payload, settings);
                    }
                    "desktop_workflow" => {
                        for (key, tool_name) in [
                            ("steps", "desktop_actions"),
                            ("slots", "arrange_workspace"),
                            ("shapes", "draw_shapes"),
                            ("strokes", "draw_strokes"),
                        ] {
                            if payload.contains_key(key) {
                                let (tier, reason) = classify_tool_call(tool_name, payload, settings);
                                if tier == ActionTier::Risky {
                                    return (ActionTier::Risky, reason);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            (ActionTier::Reversible, None)
        }
        _ => (ActionTier::Reversible, None),
    }
}

/// Checks whether `args` target a denied or non-allowlisted app or window.
pub fn app_list_refusal(
    name: &str,
    args: &Map<String, Value>,
    settings: &JarvisPolicySettings,
) -> Option<String> {
    let normalized_name = name.trim().to_ascii_lowercase();
    let name = normalized_name.as_str();
    if name == "desktop_actions" {
        if let Some(steps) = args.get("steps").and_then(Value::as_array) {
            for step in steps {
                let Some(step_obj) = step.as_object() else {
                    continue;
                };
                let Some(action) = step_obj.get("action").and_then(Value::as_str) else {
                    continue;
                };
                if let Some(refusal) = app_list_refusal(action, step_obj, settings) {
                    return Some(refusal);
                }
            }
        }
        return None;
    }

    if name == "arrange_workspace" {
        if let Some(slots) = args.get("slots").and_then(Value::as_array) {
            for slot in slots {
                if let Some(slot_obj) = slot.as_object()
                    && let Some(app) = first_non_empty(slot_obj, &["app", "target", "title_query"])
                {
                    let mut sub = Map::new();
                    sub.insert("target".to_owned(), Value::String(app.to_owned()));
                    if let Some(refusal) = app_list_refusal("launch_app", &sub, settings) {
                        return Some(refusal);
                    }
                }
            }
        }
        return None;
    }

    if name == "spawn_background_task" {
        let kind = args
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if kind == "desktop_workflow"
            && let Some(payload) = args.get("payload").and_then(Value::as_object)
        {
            if payload.contains_key("steps")
                && let Some(refusal) = app_list_refusal("desktop_actions", payload, settings)
            {
                return Some(refusal);
            }
            if payload.contains_key("slots")
                && let Some(refusal) = app_list_refusal("arrange_workspace", payload, settings)
            {
                return Some(refusal);
            }
        }
        return None;
    }

    if !matches!(
        name,
        "launch_app"
            | "focus_window"
            | "close_window"
            | "snap_window"
            | "maximize_window"
            | "minimize_window"
            | "resize_window"
            | "move_window_to_monitor"
            | "hide_other_windows"
            | "list_elements"
            | "find_element"
            | "click_element"
            | "set_text"
            | "select_menu_item"
    ) {
        return None;
    }
    let target = targeted_app_for_tool(name, args)?;
    let normalized = target.trim().trim_matches('"');
    let lower = normalized.to_ascii_lowercase();
    if name == "launch_app"
        && (lower.starts_with("http://")
            || lower.starts_with("https://")
            || lower.starts_with("www.")
            || lower.starts_with("mailto:"))
    {
        return None;
    }

    if let Some(blocked) = settings
        .app_denylist
        .iter()
        .find(|item| !item.trim().is_empty() && lower.contains(&item.trim().to_ascii_lowercase()))
    {
        return Some(format!(
            "Target `{target}` is blocked by jarvis_policy.app_denylist (`{blocked}`)."
        ));
    }

    let has_allowlist_entries = settings
        .app_allowlist
        .iter()
        .any(|item| !item.trim().is_empty());
    if has_allowlist_entries
        && !settings
            .app_allowlist
            .iter()
            .any(|item| !item.trim().is_empty() && lower.contains(&item.trim().to_ascii_lowercase()))
    {
        return Some(format!(
            "Target `{target}` is not permitted by jarvis_policy.app_allowlist."
        ));
    }

    None
}

fn targeted_app_for_tool<'a>(name: &str, args: &'a Map<String, Value>) -> Option<&'a str> {
    if matches!(
        name,
        "list_elements" | "find_element" | "click_element" | "set_text" | "select_menu_item"
    ) {
        return first_non_empty(args, &["window"]);
    }
    if name == "launch_app" {
        return first_non_empty(args, &["target", "app", "application", "name", "command"]);
    }
    if matches!(
        name,
        "focus_window"
            | "close_window"
            | "snap_window"
            | "maximize_window"
            | "minimize_window"
            | "resize_window"
            | "move_window_to_monitor"
            | "hide_other_windows"
    ) {
        return first_non_empty(args, &["title_query", "query", "title"]);
    }
    first_non_empty(
        args,
        &[
            "window",
            "target",
            "title_query",
            "app",
            "application",
            "name",
            "title",
            "query",
            "command",
        ],
    )
}

fn first_non_empty<'a>(args: &'a Map<String, Value>, keys: &[&str]) -> Option<&'a str> {
    for key in keys {
        if let Some(value) = args.get(*key).and_then(Value::as_str) {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
    }
    None
}

fn describe_target(name: &str, action: &str, args: &Map<String, Value>) -> String {
    match targeted_app_for_tool(name, args) {
        Some(target) => format!("{action} `{target}`?"),
        None => format!("{action}?"),
    }
}

fn canonical_key_token(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "control" | "ctrl" | "lctrl" | "rctrl" | "lcontrol" | "rcontrol" => "ctrl".to_owned(),
        "alt" | "lalt" | "ralt" | "menu" => "alt".to_owned(),
        "shift" | "lshift" | "rshift" => "shift".to_owned(),
        "win" | "lwin" | "rwin" | "meta" | "cmd" | "super" => "win".to_owned(),
        "delete" | "del" => "del".to_owned(),
        "escape" | "esc" => "esc".to_owned(),
        other => other.to_owned(),
    }
}

fn dangerous_key_chord(args: &Map<String, Value>) -> Option<String> {
    let raw = args
        .get("combo")
        .or_else(|| args.get("keys"))
        .or_else(|| args.get("key"))
        .or_else(|| args.get("chord"))?;

    let mut tokens: Vec<String> = match raw {
        Value::String(s) => s
            .split(|c: char| c == '+' || c.is_whitespace())
            .filter(|part| !part.is_empty())
            .map(canonical_key_token)
            .collect(),
        Value::Array(items) => items
            .iter()
            .filter_map(Value::as_str)
            .flat_map(|item| item.split(|c: char| c == '+' || c.is_whitespace()))
            .filter(|part| !part.is_empty())
            .map(canonical_key_token)
            .collect(),
        _ => return None,
    };
    tokens.sort();
    tokens.dedup();

    let has = |k: &str| tokens.iter().any(|t| t == k);

    if has("ctrl") && has("alt") && has("del") {
        return Some("ctrl+alt+del".to_owned());
    }
    if has("ctrl") && has("shift") && has("esc") {
        return Some("ctrl+shift+esc".to_owned());
    }
    if has("alt") && has("f4") {
        return Some("alt+f4".to_owned());
    }
    if has("ctrl") && has("w") {
        return Some("ctrl+w".to_owned());
    }
    if has("ctrl") && has("f4") {
        return Some("ctrl+f4".to_owned());
    }
    if has("win") && has("d") {
        return Some("win+d".to_owned());
    }
    if has("win") && has("m") {
        return Some("win+m".to_owned());
    }
    if has("win") && has("l") {
        return Some("win+l".to_owned());
    }
    if has("win") && has("r") {
        return Some("win+r".to_owned());
    }
    if has("win") && has("x") {
        return Some("win+x".to_owned());
    }
    if has("shift") && has("del") {
        return Some("shift+del".to_owned());
    }
    None
}
