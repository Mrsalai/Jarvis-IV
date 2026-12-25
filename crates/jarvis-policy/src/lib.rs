//! Tiered `Stage::Gate` safety policy and emergency stop for J.A.R.V.I.S. tools.
//!
//! Classifies tool calls into [`ActionTier::Safe`], [`ActionTier::Reversible`],
//! and [`ActionTier::Risky`]. Risky actions are held for user approval through
//! `rig_basics::approval::ApprovalPlugin` unless
//! [`JarvisPolicySettings::allow_risky_actions`] is enabled. While
//! [`EmergencyStop`] is active, all non-safe calls are refused immediately.
//!
//! ```no_run
//! use jarvis_policy::JarvisPolicyPlugin;
//! use rig_harness::prelude::*;
//!
//! let mut app = App::new();
//! app.add_plugins(JarvisPolicyPlugin);
//! ```

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(feature = "harness")]
use bevy_app::prelude::*;
#[cfg(feature = "harness")]
use bevy_ecs::prelude::*;
#[cfg(feature = "harness")]
use rig_basics::approval::{ApprovalPlugin, Approved, NeedsApproval};
#[cfg(feature = "harness")]
use rig_harness::prelude::*;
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
#[cfg_attr(feature = "harness", derive(Resource))]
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
#[cfg_attr(feature = "harness", derive(Resource))]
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

/// Gate system set running before `ApprovalSystems`.
#[cfg(feature = "harness")]
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct JarvisPolicySystems;

/// Enforces tiered tool approvals, app lists, and emergency stop in `Stage::Gate`.
#[cfg(feature = "harness")]
#[derive(Default)]
pub struct JarvisPolicyPlugin;

#[cfg(feature = "harness")]
impl Plugin for JarvisPolicyPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<ApprovalPlugin>() {
            rig_harness::load::<ApprovalPlugin>(app, "rig-basics", ORIGIN);
        }
        app.add_setting::<JarvisPolicySettings>("jarvis_policy")
            .init_resource::<EmergencyStop>()
            .configure_sets(
                AgentPass,
                JarvisPolicySystems
                    .in_set(Stage::Gate)
                    .after(GateSystems::FromRecord)
                    .before(GateSystems::After),
            )
            .add_systems(
                AgentPass,
                gate_desktop_and_risky_calls.in_set(JarvisPolicySystems),
            )
            .add_command(
                "jarvis-stop",
                "Engage JARVIS emergency stop and cancel active turns",
                stop_command,
            )
            .add_command(
                "jarvis-resume",
                "Clear JARVIS emergency stop",
                resume_command,
            );
    }
}

/// Classifies a tool call and returns an optional human-readable risk reason.
pub fn classify_tool_call(
    name: &str,
    args: &Map<String, Value>,
    settings: &JarvisPolicySettings,
) -> (ActionTier, Option<String>) {
    if settings
        .auto_allow_tools
        .iter()
        .any(|entry| entry.eq_ignore_ascii_case(name))
    {
        return (ActionTier::Safe, None);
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
            | "remember_fact"
            | "recall_memories"
            | "read"
            | "list"
            | "search"
    ) {
        return (ActionTier::Safe, None);
    }

    if settings
        .extra_tier2_tools
        .iter()
        .any(|entry| entry.eq_ignore_ascii_case(name))
    {
        return (
            ActionTier::Risky,
            Some(format!("Tool `{name}` requires confirmation.")),
        );
    }

    match name {
        "close_window" => (
            ActionTier::Risky,
            Some(describe_target("Close window", args)),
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
        _ => (ActionTier::Reversible, None),
    }
}

/// Checks whether `args` target a denied or non-allowlisted app or window.
pub fn app_list_refusal(
    name: &str,
    args: &Map<String, Value>,
    settings: &JarvisPolicySettings,
) -> Option<String> {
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
    let lower = target.to_ascii_lowercase();
    if name == "launch_app" && (lower.starts_with("http://") || lower.starts_with("https://")) {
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
        return args
            .get("window")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
    }
    targeted_app(args)
}

fn targeted_app(args: &Map<String, Value>) -> Option<&str> {
    for key in [
        "window",
        "target",
        "title_query",
        "app",
        "application",
        "name",
        "title",
        "query",
        "command",
    ] {
        if let Some(value) = args.get(key).and_then(Value::as_str) {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
    }
    None
}

fn describe_target(action: &str, args: &Map<String, Value>) -> String {
    match targeted_app(args) {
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

#[cfg(feature = "harness")]
fn gate_desktop_and_risky_calls(
    mut calls: Query<
        (Entity, &ToolRequest, &mut Decision),
        (ReadyToStart, ToolCalls, Without<Approved>),
    >,
    settings: Res<JarvisPolicySettings>,
    emergency_stop: Res<EmergencyStop>,
    mut commands: Commands,
) {
    for (call, request, mut decision) in &mut calls {
        if decision.is_decided() {
            continue;
        }
        let name = request.call.function.name.as_str();
        let args = &request.call.function.arguments;
        let (tier, reason) = classify_tool_call(name, args, &settings);

        if emergency_stop.is_active() && tier != ActionTier::Safe {
            decision.decide(
                Decider::plugin(ORIGIN),
                Outcome::refused(
                    "Emergency stop is active. Run /jarvis-resume to re-enable actions.",
                ),
            );
            continue;
        }

        if let Some(refusal) = app_list_refusal(name, args, &settings) {
            decision.decide(Decider::plugin(ORIGIN), Outcome::refused(refusal));
            continue;
        }

        if tier == ActionTier::Risky && !settings.allow_risky_actions {
            let text = reason.unwrap_or_else(|| format!("Approve `{name}`?"));
            commands
                .entity(call)
                .queue(NeedsApproval::add(ORIGIN, text));
        }
    }
}

#[cfg(feature = "harness")]
fn stop_command(
    In(args): In<NoArgs>,
    emergency_stop: Res<EmergencyStop>,
    turns: Query<Entity, With<ActiveTurn>>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    emergency_stop.trigger();
    for agent in &turns {
        commands.trigger(StopTurn::new(agent));
    }
    notices.write(Notice::info(
        args.agent,
        "JARVIS emergency stop engaged. Run /jarvis-resume to re-enable.",
    ));
}

#[cfg(feature = "harness")]
fn resume_command(In(args): In<NoArgs>, emergency_stop: Res<EmergencyStop>, mut notices: MessageWriter<Notice>) {
    emergency_stop.clear();
    notices.write(Notice::info(args.agent, "JARVIS emergency stop cleared."));
}
