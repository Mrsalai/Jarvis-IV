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

#[cfg(all(test, feature = "harness"))]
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
        _ => (ActionTier::Reversible, None),
    }
}

/// Checks whether `args` target a denied or non-allowlisted app or window.
pub fn app_list_refusal(
    name: &str,
    args: &Map<String, Value>,
    settings: &JarvisPolicySettings,
) -> Option<String> {
    if !matches!(name, "launch_app" | "focus_window" | "close_window") {
        return None;
    }
    let target = targeted_app(args)?;
    let lower = target.to_ascii_lowercase();

    if let Some(blocked) = settings
        .app_denylist
        .iter()
        .find(|item| !item.trim().is_empty() && lower.contains(&item.trim().to_ascii_lowercase()))
    {
        return Some(format!(
            "Target `{target}` is blocked by jarvis_policy.app_denylist (`{blocked}`)."
        ));
    }

    if !settings.app_allowlist.is_empty()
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

fn targeted_app(args: &Map<String, Value>) -> Option<&str> {
    for key in ["app", "application", "name", "title", "window", "command"] {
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

fn dangerous_key_chord(args: &Map<String, Value>) -> Option<String> {
    let raw = args
        .get("keys")
        .or_else(|| args.get("key"))
        .or_else(|| args.get("chord"))?;

    let normalized = match raw {
        Value::String(s) => s.to_ascii_lowercase().replace(' ', ""),
        Value::Array(items) => items
            .iter()
            .filter_map(Value::as_str)
            .map(|item| item.trim().to_ascii_lowercase())
            .collect::<Vec<_>>()
            .join("+"),
        _ => return None,
    };

    const DANGEROUS: &[&str] = &[
        "alt+f4",
        "win+l",
        "super+l",
        "ctrl+alt+delete",
        "ctrl+alt+del",
        "shift+delete",
        "shift+del",
    ];
    for chord in DANGEROUS {
        if normalized.contains(chord) {
            return Some((*chord).to_owned());
        }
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
