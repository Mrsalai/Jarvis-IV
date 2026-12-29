//! Embedded lean `rig-ecs` LLM agent bridge for portable `jarvis.exe`.
//!
//! Runs a headless Bevy `rig-ecs` app on a dedicated thread with the 24 native
//! Windows PC-control tools, JARVIS persona prompt, portable `skills/` loader,
//! and tiered safety policy gate. Zero coding-harness, TUI, or syntax
//! highlighting crates are pulled in.

use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use bevy_app::{App, TaskPoolPlugin, Update};
use bevy_ecs::message::MessageReader;
use bevy_ecs::prelude::*;
use crossbeam_channel::{Receiver, Sender, unbounded};
use jarvis_desktop::config::DesktopControlConfig;
use jarvis_desktop::desktop_control;
use jarvis_persona::{JarvisPersonaSettings, VoiceMode};
use jarvis_policy::{ActionTier, EmergencyStop, JarvisPolicySettings, app_list_refusal, classify_tool_call};
use rig_core::catalog::ModelSpec;
use rig_core::providers::registry::{ConnectOptions, ProviderId};
use rig_core::streaming::StreamEvent;
use rig_ecs::model::Models;
use rig_ecs::prelude::*;
use rig_ecs::session_log::SessionStore;
use rig_memory::MemoryStore;

use crate::agy_backend::{AgyBackend, resolve_agy_executable};
use crate::memory::SharedMemory;
use crate::settings_io::{
    JarvisGuiConfig, LlmProviderConfig, MemoryConfig, PortableHome, ReasoningStrength,
    auto_detect_model, load_gui_config, load_skills_prompt, provider_preset,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ActiveBackend {
    #[default]
    Disconnected,
    Rig,
    Agy,
}

/// Filters a list of OpenCode model IDs down to free models (`*-free` or `big-pickle`),
/// falling back to the original list if none match, then sorting and deduplicating.
pub fn filter_opencode_free_models(ids: Vec<String>) -> Vec<String> {
    let mut free: Vec<String> = ids
        .iter()
        .filter(|id| {
            let trimmed = id.trim();
            trimmed.to_ascii_lowercase().ends_with("-free")
                || trimmed.eq_ignore_ascii_case("big-pickle")
        })
        .cloned()
        .collect();
    let mut out = if free.is_empty() { ids } else { std::mem::take(&mut free) };
    out.sort();
    out.dedup();
    out
}

/// Commands sent from the Iced UI thread to the embedded Rig agent thread.
#[derive(Debug, Clone)]
pub enum AgentCommand {
    /// Send a user prompt (typed or spoken) to the main JARVIS agent.
    SendMessage {
        text: String,
        turn_id: u64,
        is_voice: bool,
    },
    /// Cancel the active agent turn (for barge-in or emergency stop).
    StopTurn,
    /// Reset conversation history on both embedded `rig-ecs` and `agy` backends.
    ResetConversation,
    /// Answer the currently open Tier-2 approval prompt.
    AnswerAsk(bool),
    /// Engage or clear `EmergencyStop`.
    SetEmergencyStop(bool),
    /// Apply LLM provider connection settings live without restarting.
    ConfigureProvider(LlmProviderConfig),
    /// Update reasoning strength live without restarting or reconnecting.
    UpdateReasoningStrength(ReasoningStrength),
    /// Update safety policy settings live without restarting.
    UpdatePolicy(JarvisPolicySettings),
    /// Update cloud-upload confirmation flag live without restarting `AgyBackend`.
    UpdateCloudConfirm(bool),
    /// Update desktop-control policy/config live without restarting the agent.
    UpdateDesktop(DesktopControlConfig),
    /// Update persona settings live without restarting.
    UpdatePersona(JarvisPersonaSettings),
    /// Reload custom skills Markdown prompt live without restarting.
    ReloadSkills(String),
    /// Update cross-session memory configuration live without restarting.
    UpdateMemoryConfig(MemoryConfig),
    /// Stop the agent thread cleanly.
    Shutdown,
}

/// Events streamed back from the embedded Rig agent thread to the Iced UI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentEvent {
    /// Active LLM model connected (for example `"openai/gpt-4o"`).
    Connected(String),
    /// Informational status update.
    Status(String),
    /// Streaming text fragment from the assistant turn.
    TextDelta { text: String, turn_id: u64 },
    /// A tool call began executing.
    ToolStarted {
        name: String,
        args: String,
        turn_id: u64,
    },
    /// A tool call finished, failed, or was refused.
    ToolFinished {
        name: String,
        ok: bool,
        summary: String,
        turn_id: u64,
        was_started: bool,
    },
    /// The active assistant turn finished.
    TurnFinished { turn_id: u64 },
    /// A Tier-2 action requires user confirmation.
    AskPrompt { title: String, body: String },
    /// An open approval prompt was resolved/dismissed.
    AskCleared,
    /// A new or reinforced cross-session memory entry was learned.
    MemoryLearned(String),
    /// Cross-session memories changed (e.g. forgotten via tool or auto-learn).
    MemoryChanged,
    /// A concurrent background task finished (completed or failed).
    BackgroundTaskFinished {
        id: u64,
        title: String,
        ok: bool,
        summary: String,
    },
    /// Notice-level error from the agent runtime.
    Error(String),
}

/// Live handle to the embedded Rig agent thread.
pub struct AgentHandle {
    cmd_tx: Sender<AgentCommand>,
    evt_rx: Receiver<AgentEvent>,
    memory: SharedMemory,
    thread: Option<JoinHandle<()>>,
}

impl AgentHandle {
    /// Returns a thread-safe handle to the shared cross-session memory store.
    pub fn memory(&self) -> SharedMemory {
        self.memory.clone()
    }

    /// Sends a command to the embedded agent without blocking.
    pub fn send(&self, cmd: AgentCommand) {
        let _ = self.cmd_tx.send(cmd);
    }

    /// Drains all pending events from the embedded agent.
    pub fn drain_events(&self) -> Vec<AgentEvent> {
        let mut out = Vec::new();
        while let Ok(evt) = self.evt_rx.try_recv() {
            out.push(evt);
        }
        out
    }

    /// Gracefully stops and joins the agent thread.
    pub fn shutdown(&mut self) {
        let _ = self.cmd_tx.send(AgentCommand::Shutdown);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for AgentHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[derive(Resource)]
struct BridgeChannels {
    evt_tx: Sender<AgentEvent>,
}

#[derive(Resource, Default)]
struct BridgeState {
    last_model: Option<String>,
    was_active: bool,
    current_turn_id: u64,
    active_backend: ActiveBackend,
    pending_approvals: std::collections::VecDeque<(Entity, Entity, String, String)>,
}

#[derive(Resource, Default)]
struct CloudBoundaryState {
    is_cloud: bool,
    confirm_cloud_uploads: bool,
    destination: String,
}

#[derive(Resource)]
struct PersonaPromptConfig {
    settings: JarvisPersonaSettings,
    voice_mode: VoiceMode,
}

#[derive(Resource, Default, Clone, Copy)]
struct ReasoningStrengthResource(ReasoningStrength);

#[derive(Resource)]
struct PolicyConfig(JarvisPolicySettings);

#[derive(Resource)]
struct SkillsPrompt(String);

#[derive(Resource, Clone)]
struct SharedMemoryResource(SharedMemory);

#[derive(Resource, Clone)]
struct MemoryConfigResource(MemoryConfig);

#[derive(Resource, Default)]
struct LatestUserQuery(String);

#[derive(Resource, Clone)]
struct SharedEmergencyStop(EmergencyStop);

#[derive(Resource, Clone)]
struct DesktopConfigResource(Arc<RwLock<DesktopControlConfig>>);

#[derive(Resource, Default)]
struct DesktopToolsState {
    registered: bool,
}

#[derive(Component)]
struct ApprovedByUser;

#[derive(Component)]
struct ApprovalHold;

/// Spawns the embedded lean `rig-ecs` LLM + desktop & memory agent on a background thread.
pub fn spawn_agent_bridge(home: PortableHome) -> Result<AgentHandle, String> {
    let (cmd_tx, cmd_rx) = unbounded::<AgentCommand>();
    let (evt_tx, evt_rx) = unbounded::<AgentEvent>();
    let initial_cfg = load_gui_config(&home);
    let shared_memory = SharedMemory::load_with_embeddings(
        home.memory_db_file(),
        Some(home.memory_file()),
        Some(home.embedding_model_dir()),
        initial_cfg.memory.max_entries,
    );
    let thread_memory = shared_memory.clone();

    let thread = thread::Builder::new()
        .name("jarvis-agent-bridge".to_owned())
        .spawn(move || run_agent_loop(home, initial_cfg, cmd_rx, evt_tx, thread_memory))
        .map_err(|err| format!("failed to spawn agent thread: {err}"))?;

    Ok(AgentHandle {
        cmd_tx,
        evt_rx,
        memory: shared_memory,
        thread: Some(thread),
    })
}

fn compose_full_prompt(
    base: &str,
    skills_prompt: &str,
    memory: &SharedMemory,
    mem_cfg: &MemoryConfig,
    latest_query: &str,
    desktop_cfg: Option<&DesktopControlConfig>,
    confirm_cloud: bool,
) -> String {
    let mut parts = vec![base.to_owned()];
    if mem_cfg.enabled && mem_cfg.auto_learn {
        parts.push(
            "You have cross-session memory tools (remember_fact, recall_memories, forget_memory). Proactively call remember_fact when the user shares a lasting personal fact, preference, workflow, or correction, and forget_memory if they ask you to forget something."
                .to_owned(),
        );
    }
    if !skills_prompt.is_empty() {
        parts.push(skills_prompt.to_owned());
    }
    if mem_cfg.enabled {
        let mem_block = memory.format_prompt_context(latest_query, 1600);
        if !mem_block.is_empty() {
            parts.push(mem_block);
        }
    }
    if let Some(cfg) = desktop_cfg
        && cfg.enabled
        && !confirm_cloud
    {
        let ctx = desktop_control::desktop_context_summary_filtered(10, &cfg.app_denylist);
        if !ctx.is_empty() {
            parts.push(ctx);
        }
    }
    parts.join("\n\n")
}

/// Returns true when a user prompt is visual or targets desktop UI so attaching a fresh
/// Turn-1 screenshot eliminates an extra `capture_screen` LLM round-trip.
pub fn prompt_benefits_from_turn1_screenshot(text: &str) -> bool {
    let lower = text.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    for non_visual in [
        "what song",
        "which song",
        "recognize song",
        "set a timer",
        "set timer",
        "cancel timer",
    ] {
        if lower.contains(non_visual) {
            return false;
        }
    }
    const CUES: &[&str] = &[
        "on my screen",
        "on the screen",
        "this screen",
        "my screen",
        "this window",
        "this page",
        "what is this",
        "what's this",
        "what do you see",
        "look at",
        "screenshot",
        "read this",
        "summarize this",
        "explain this",
        "translate this",
        "click",
        "scroll",
        "drag",
        "send an email",
        "send email",
        "compose",
        "go to ",
        "launch ",
        "switch to ",
        "focus ",
        "minimize",
        "maximize",
        "snap ",
        "arrange ",
        "draw ",
    ];
    if CUES.iter().any(|cue| lower.contains(cue)) {
        return true;
    }
    // Generic verbs ("write", "type", "open", "close", "reply", "message") only benefit from
    // a screenshot when paired with explicit UI/window/screen context.
    const AMBIGUOUS_VERBS: &[&str] = &["type ", "write ", "reply ", "message ", "open ", "close "];
    const UI_CONTEXT: &[&str] = &[
        "screen",
        "window",
        "page",
        "tab",
        "button",
        "browser",
        "desktop",
        "field",
        "box",
        "dialog",
        "popup",
        "menu",
        "in paint",
        "in notepad",
        "in chrome",
        "in edge",
        "in discord",
        "in slack",
        "in code",
        "in vscode",
    ];
    AMBIGUOUS_VERBS.iter().any(|v| lower.contains(v))
        && UI_CONTEXT.iter().any(|ctx| lower.contains(ctx))
}

/// Trims oldest entries from `history` down to roughly `max_messages`, always cutting on a
/// plain `Message::User` boundary (without `ToolResult`) so tool-call/result pairs stay intact.
pub fn trim_old_chat_history(
    history: &mut Vec<Arc<rig_core::completion::Message>>,
    max_messages: usize,
) -> usize {
    use rig_core::completion::Message;
    use rig_core::message::UserContent;

    if max_messages == 0 || history.len() <= max_messages {
        return 0;
    }
    let start = history.len().saturating_sub(max_messages);
    let cut = history
        .iter()
        .enumerate()
        .skip(start)
        .find_map(|(idx, msg)| match msg.as_ref() {
            Message::User { content }
                if !content
                    .iter()
                    .any(|item| matches!(item, UserContent::ToolResult(_))) =>
            {
                Some(idx)
            }
            _ => None,
        });
    if let Some(idx) = cut
        && idx > 0
    {
        history.drain(..idx);
        return idx;
    }
    0
}

/// Replaces older image entries (both tool-result screenshots and direct user image attachments)
/// in `history` with a compact text placeholder, keeping only the newest `max_keep` images to
/// reduce token usage and latency.
pub fn prune_old_screenshots(
    history: &mut [Arc<rig_core::completion::Message>],
    max_keep: usize,
) -> usize {
    use rig_core::completion::Message;
    use rig_core::message::{ToolResultContent, UserContent};

    let mut kept = 0usize;
    let mut pruned = 0usize;
    for msg_arc in history.iter_mut().rev() {
        let needs_edit = matches!(
            msg_arc.as_ref(),
            Message::User { content }
                if content.iter().any(|item| match item {
                    UserContent::Image(_) => true,
                    UserContent::ToolResult(tr) => tr
                        .content
                        .iter()
                        .any(|c| matches!(c, ToolResultContent::Image(_))),
                    _ => false,
                })
        );
        if !needs_edit {
            continue;
        }
        let mut msg_clone = (**msg_arc).clone();
        let mut changed = false;
        if let Message::User { content } = &mut msg_clone {
            for item in content.iter_mut().rev() {
                match item {
                    UserContent::Image(_) => {
                        if kept < max_keep {
                            kept += 1;
                        } else {
                            *item = UserContent::text(
                                "[Earlier screenshot omitted to save tokens.]",
                            );
                            pruned += 1;
                            changed = true;
                        }
                    }
                    UserContent::ToolResult(tr) => {
                        for c in tr.content.iter_mut().rev() {
                            if matches!(c, ToolResultContent::Image(_)) {
                                if kept < max_keep {
                                    kept += 1;
                                } else {
                                    *c = ToolResultContent::text(
                                        "[Earlier screenshot omitted to save tokens.]",
                                    );
                                    pruned += 1;
                                    changed = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if changed {
            *msg_arc = Arc::new(msg_clone);
        }
    }
    pruned
}

fn run_agent_loop(
    home: PortableHome,
    cfg: JarvisGuiConfig,
    cmd_rx: Receiver<AgentCommand>,
    evt_tx: Sender<AgentEvent>,
    shared_memory: SharedMemory,
) {
    home.ensure_dirs();
    let pictures_dir = home.root().join("pictures");
    jarvis_desktop::config::set_audit_logs_dir(home.logs_dir());
    jarvis_desktop::config::set_pictures_dir(pictures_dir.clone());

    jarvis_desktop::set_cursor_mode(cfg.desktop.cursor_mode);
    let provider_snapshot = crate::multitask::ProviderSnapshot::new(cfg.llm.clone());
    let desktop_cfg = Arc::new(RwLock::new(cfg.desktop.clone()));
    let skills_prompt = load_skills_prompt(&home.skills_dir());
    let mut persona_prompt = compose_full_prompt(
        jarvis_persona::select_prompt_for_capabilities(
            &cfg.persona,
            VoiceMode(true),
            cfg.desktop.enabled,
        ),
        &skills_prompt,
        &shared_memory,
        &cfg.memory,
        "",
        Some(&cfg.desktop),
        cfg.llm.confirm_cloud_uploads,
    );
    let mut agy_backend: Option<AgyBackend> = None;
    let emergency_stop = EmergencyStop::default();

    let mut app = App::new();
    app.insert_resource(SessionStore::new(MemoryStore::default()))
        .insert_resource(BridgeChannels {
            evt_tx: evt_tx.clone(),
        })
        .init_resource::<BridgeState>()
        .init_resource::<CloudBoundaryState>()
        .insert_resource(PersonaPromptConfig {
            settings: cfg.persona.clone(),
            voice_mode: VoiceMode(true),
        })
        .insert_resource(PolicyConfig(cfg.policy.clone()))
        .insert_resource(ReasoningStrengthResource(cfg.llm.reasoning_strength))
        .insert_resource(SkillsPrompt(skills_prompt))
        .insert_resource(SharedMemoryResource(shared_memory.clone()))
        .insert_resource(MemoryConfigResource(cfg.memory.clone()))
        .init_resource::<LatestUserQuery>()
        .init_resource::<DesktopToolsState>()
        .insert_resource(SharedEmergencyStop(emergency_stop.clone()))
        .insert_resource(DesktopConfigResource(Arc::clone(&desktop_cfg)))
        .add_plugins((TaskPoolPlugin::default(), AgentPlugin))
        .add_systems(
            AgentPass,
            (
                apply_jarvis_persona.in_set(PrepareSystems::Compose),
                gate_tool_calls
                    .in_set(Stage::Gate)
                    .after(GateSystems::FromRecord)
                    .before(GateSystems::After),
            ),
        )
        .add_systems(
            Update,
            (
                forward_stream_deltas,
                forward_notices,
                observe_tool_activity,
                observe_agent_state,
            )
                .chain()
                .after(AgentLoop),
        );

    let tool_count = if cfg.desktop.enabled {
        desktop_control::ensure_dpi_aware();
        jarvis_desktop::register_desktop_tools_shared(
            app.world_mut(),
            Arc::clone(&desktop_cfg),
            emergency_stop.clone(),
        )
    } else {
        0
    };
    if tool_count > 0
        && let Some(mut state) = app.world_mut().get_resource_mut::<DesktopToolsState>()
    {
        state.registered = true;
    }
    let _memory_tool_count =
        crate::memory::register_memory_tools(app.world_mut(), shared_memory, evt_tx.clone());
    let bg_manager = crate::multitask::BackgroundTaskManager::new(
        evt_tx.clone(),
        provider_snapshot.clone(),
        cfg.desktop.clone(),
        emergency_stop.clone(),
        pictures_dir,
    );
    let _multitask_tool_count = crate::multitask::register_multitask_tools(
        app.world_mut(),
        bg_manager.clone(),
        provider_snapshot.clone(),
        home.root().join("pictures"),
    );

    let agent = spawn_root(app.world_mut(), Name::new("jarvis")).id();

    app.finish();
    app.cleanup();

    apply_llm_config(
        app.world_mut(),
        agent,
        &cfg.llm,
        cfg.default_model.as_deref(),
        &evt_tx,
        true,
        &mut agy_backend,
        &persona_prompt,
    );

    let _ = evt_tx.send(AgentEvent::Status(format!(
        "Embedded J.A.R.V.I.S. agent online with {tool_count} Windows PC-control tools."
    )));

    let mut fast_poll_ticks: u8 = 0;
    loop {
        while let Ok(cmd) = cmd_rx.try_recv() {
            if matches!(
                cmd,
                AgentCommand::SendMessage { .. } | AgentCommand::AnswerAsk(_)
            ) {
                fast_poll_ticks = 4;
            }
            if !handle_command(
                cmd,
                app.world_mut(),
                agent,
                &emergency_stop,
                &evt_tx,
                &mut agy_backend,
                &mut persona_prompt,
                &bg_manager,
                &provider_snapshot,
            ) {
                return;
            }
        }

        if emergency_stop.is_active() {
            if !desktop_control::emergency_stop_requested() {
                desktop_control::request_emergency_stop();
            }
        } else if desktop_control::emergency_stop_requested() {
            desktop_control::clear_emergency_stop();
        }

        app.update();

        let (turn_active, has_approvals) = app
            .world()
            .get_resource::<BridgeState>()
            .map_or((false, false), |s| {
                (s.was_active, !s.pending_approvals.is_empty())
            });
        let wait = if has_approvals {
            Duration::from_millis(50)
        } else if fast_poll_ticks > 0 {
            fast_poll_ticks = fast_poll_ticks.saturating_sub(1);
            Duration::from_millis(4)
        } else if turn_active {
            Duration::from_millis(16)
        } else {
            Duration::from_millis(250)
        };
        match cmd_rx.recv_timeout(wait) {
            Ok(cmd) => {
                if matches!(
                    cmd,
                    AgentCommand::SendMessage { .. } | AgentCommand::AnswerAsk(_)
                ) {
                    fast_poll_ticks = 4;
                }
                if !handle_command(
                    cmd,
                    app.world_mut(),
                    agent,
                    &emergency_stop,
                    &evt_tx,
                    &mut agy_backend,
                    &mut persona_prompt,
                    &bg_manager,
                    &provider_snapshot,
                ) {
                    return;
                }
            }
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => return,
        }
    }
}

pub(crate) fn ensure_catalog_model(models: &mut Models, reference: &str) {
    if models.0.catalog().resolve(reference).is_ok() {
        return;
    }
    let Some((vendor_part, raw_model)) = reference.split_once('/') else {
        return;
    };
    let vendor = vendor_part.trim().to_ascii_lowercase();
    let model = raw_model.trim();
    if model.is_empty() {
        return;
    }
    let Some(provider_id) = ProviderId::catalog(&vendor) else {
        return;
    };
    let mut spec = ModelSpec::new(provider_id, model).with_tools(true);
    spec.input.image = true;
    models.0.catalog_mut().insert(spec);
}

fn apply_llm_config(
    world: &mut World,
    agent: Entity,
    llm: &LlmProviderConfig,
    fallback_default: Option<&str>,
    evt_tx: &Sender<AgentEvent>,
    is_startup: bool,
    agy_backend: &mut Option<AgyBackend>,
    persona_prompt: &str,
) {
    if let Some(mut res) = world.get_resource_mut::<ReasoningStrengthResource>() {
        res.0 = llm.reasoning_strength;
    }
    let target_model = llm
        .effective_model_ref()
        .or_else(|| fallback_default.map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned))
        .or_else(|| auto_detect_model().map(str::to_owned));

    let normalized_provider = llm.normalized_provider();
    let is_agy = normalized_provider == "agy"
        || target_model
            .as_deref()
            .is_some_and(|m| m.starts_with("agy/"));
    if is_agy {
        if let Some(prev) = agy_backend.take() {
            prev.cancel();
        }
        let raw_model = target_model
            .as_deref()
            .map(|m| m.strip_prefix("agy/").unwrap_or(m).trim())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| provider_preset("agy").default_model)
            .to_owned();
        let base_url = llm.base_url.trim();
        match resolve_agy_executable(base_url) {
            Some(exe) => {
                *agy_backend = Some(AgyBackend::new(
                    exe,
                    raw_model.clone(),
                    persona_prompt.to_owned(),
                ));
                let reference = format!("agy/{raw_model}");
                if let Some(mut state) = world.get_resource_mut::<BridgeState>() {
                    state.last_model = Some(reference.clone());
                    state.active_backend = ActiveBackend::Agy;
                }
                if let Some(mut boundary) = world.get_resource_mut::<CloudBoundaryState>() {
                    boundary.is_cloud = true;
                    boundary.confirm_cloud_uploads = llm.confirm_cloud_uploads;
                    boundary.destination = reference.clone();
                    desktop_control::set_cloud_screenshot_guard(
                        boundary.is_cloud && boundary.confirm_cloud_uploads,
                    );
                }
                let _ = evt_tx.send(AgentEvent::Connected(reference));
                let _ = evt_tx.send(AgentEvent::Status(
                    "Connected via Antigravity CLI (using your signed-in subscription).".to_owned(),
                ));
            }
            None => {
                if let Some(mut state) = world.get_resource_mut::<BridgeState>() {
                    state.active_backend = ActiveBackend::Disconnected;
                }
                let _ = evt_tx.send(AgentEvent::Error(
                    "Antigravity CLI (`agy`) not found. Install it or set the path to agy.exe in Base URL, then run `agy login`.".to_owned(),
                ));
            }
        }
        return;
    }

    if let Some(prev) = agy_backend.take() {
        prev.cancel();
    }
    let is_opencode_free = normalized_provider == "opencode-free"
        || target_model
            .as_deref()
            .is_some_and(|m| m.starts_with("opencode-free/"));
    let target_model = if is_opencode_free {
        let raw = target_model.as_deref().unwrap_or("");
        let bare = raw
            .strip_prefix("opencode-free/")
            .or_else(|| raw.strip_prefix("opencode/"))
            .unwrap_or(raw)
            .trim();
        let chosen = if bare.is_empty() {
            provider_preset("opencode-free").default_model
        } else {
            bare
        };
        Some(format!("opencode/{chosen}"))
    } else {
        target_model
    };
    let vendor_from_model = target_model
        .as_deref()
        .and_then(|m| m.split_once('/').map(|(v, _)| v.to_ascii_lowercase()));
    let vendor = if is_opencode_free {
        Some("opencode".to_owned())
    } else if normalized_provider != "auto" {
        Some(normalized_provider)
    } else {
        vendor_from_model
    };

    let api_key = llm.api_key.trim();
    let base_url = llm.base_url.trim();
    if let Some(vendor_name) = vendor.as_deref() {
        let mut opts = ConnectOptions::new();
        if !api_key.is_empty() {
            opts = opts.api_key(api_key.to_owned());
        } else if is_opencode_free {
            let env_key = std::env::var("OPENCODE_API_KEY")
                .ok()
                .map(|v| v.trim().to_owned())
                .filter(|v| !v.is_empty());
            opts = opts.api_key(env_key.unwrap_or_else(|| "public".to_owned()));
        }
        if !base_url.is_empty() {
            opts = opts.base_url(base_url.to_owned());
        }
        let selections: Vec<ProviderId> = ProviderId::vendor_selections(vendor_name).collect();
        if let Some(mut models) = world.get_resource_mut::<Models>() {
            if !selections.is_empty() {
                for vendor_id in selections {
                    models.0.provide(vendor_id, opts.clone());
                }
            } else if let Some(vendor_id) = ProviderId::catalog(vendor_name) {
                models.0.provide(vendor_id, opts);
            }
        }
    }

    let Some(model_id) = target_model else {
        if let Some(mut state) = world.get_resource_mut::<BridgeState>() {
            state.active_backend = ActiveBackend::Disconnected;
        }
        let _ = evt_tx.send(AgentEvent::Status(
            "No LLM provider configured. Open Settings -> LLM Provider to connect.".to_owned(),
        ));
        return;
    };

    if let Some(mut models) = world.get_resource_mut::<Models>() {
        ensure_catalog_model(&mut models, &model_id);
    }

    let connect_result = world
        .get_resource::<Models>()
        .map(|models| models.connect(&model_id));

    match connect_result {
        Some(Ok(conn)) => {
            let reference = conn.spec.reference();
            if is_startup {
                if let Ok(mut entity_mut) = world.get_entity_mut(agent) {
                    entity_mut.insert(ModelChoice(reference.clone()));
                }
            } else {
                world.trigger(SetModel {
                    entity: agent,
                    model: reference.clone(),
                    kind: ChoiceKind::ByUser,
                });
            }
            let model_changed = world
                .get_resource::<BridgeState>()
                .and_then(|s| s.last_model.as_deref())
                .is_some_and(|prev| prev != reference);
            if let Some(mut state) = world.get_resource_mut::<BridgeState>() {
                state.last_model = Some(reference.clone());
                state.active_backend = ActiveBackend::Rig;
            }
            if !is_startup && model_changed {
                if let Some(mut conv) = world.get_mut::<Conversation>(agent) {
                    *conv = Conversation::default();
                }
                if let Some(mut q) = world.get_resource_mut::<LatestUserQuery>() {
                    q.0.clear();
                }
                desktop_control::reset_screenshot_cache();
            }
            if let Some(mut boundary) = world.get_resource_mut::<CloudBoundaryState>() {
                boundary.is_cloud = llm.boundary(Some(&reference))
                    == crate::settings_io::ExecutionBoundary::Cloud;
                boundary.confirm_cloud_uploads = llm.confirm_cloud_uploads;
                boundary.destination = reference.clone();
                desktop_control::set_cloud_screenshot_guard(
                    boundary.is_cloud && boundary.confirm_cloud_uploads,
                );
            }
            let _ = evt_tx.send(AgentEvent::Connected(reference));
        }
        Some(Err(err)) => {
            if let Some(mut state) = world.get_resource_mut::<BridgeState>() {
                state.active_backend = ActiveBackend::Disconnected;
            }
            let _ = evt_tx.send(AgentEvent::Error(format!(
                "Cannot connect to {model_id}: {err}"
            )));
        }
        None => {
            if let Some(mut state) = world.get_resource_mut::<BridgeState>() {
                state.active_backend = ActiveBackend::Disconnected;
            }
            let _ = evt_tx.send(AgentEvent::Error(
                "Models registry unavailable in embedded agent.".to_owned(),
            ));
        }
    }
}

fn handle_command(
    cmd: AgentCommand,
    world: &mut World,
    agent: Entity,
    emergency_stop: &EmergencyStop,
    evt_tx: &Sender<AgentEvent>,
    agy_backend: &mut Option<AgyBackend>,
    persona_prompt: &mut String,
    bg_manager: &crate::multitask::BackgroundTaskManager,
    provider_snapshot: &crate::multitask::ProviderSnapshot,
) -> bool {
    match cmd {
        AgentCommand::Shutdown => {
            desktop_control::cancel_paused_actions();
            desktop_control::end_action_watch_session();
            bg_manager.cancel_all();
            if let Some(backend) = agy_backend.take() {
                backend.cancel();
            }
            false
        }
        AgentCommand::SendMessage {
            text,
            turn_id,
            is_voice,
        } => {
            if let Some(mut q) = world.get_resource_mut::<LatestUserQuery>() {
                q.0 = text.clone();
            }
            let mem_cfg = world
                .get_resource::<MemoryConfigResource>()
                .map(|r| r.0.clone())
                .unwrap_or_default();
            if mem_cfg.enabled
                && mem_cfg.auto_learn
                && let Some(mem_res) = world.get_resource::<SharedMemoryResource>()
            {
                let outcome = mem_res.0.learn_from_user_message(&text);
                for entry in outcome.learned {
                    let _ = evt_tx.send(AgentEvent::MemoryLearned(entry.content));
                }
                if outcome.forgotten > 0 {
                    let _ = evt_tx.send(AgentEvent::MemoryChanged);
                    let _ = evt_tx.send(AgentEvent::Status(format!(
                        "Forgot {} memory item(s).",
                        outcome.forgotten
                    )));
                }
            }
            if let (Some(desktop_res), Some(policy_res)) = (
                world.get_resource::<DesktopConfigResource>(),
                world.get_resource::<PolicyConfig>(),
            ) && let Ok(desktop_cfg) = desktop_res.0.read()
                && let Some((tool_name, reply)) = crate::fast_commands::try_execute_fast_command(
                    &text,
                    &desktop_cfg,
                    &policy_res.0,
                    emergency_stop,
                )
            {
                let _ = evt_tx.send(AgentEvent::ToolStarted {
                    name: tool_name.clone(),
                    args: String::new(),
                    turn_id,
                });
                let _ = evt_tx.send(AgentEvent::ToolFinished {
                    name: tool_name,
                    ok: true,
                    summary: reply.clone(),
                    turn_id,
                    was_started: true,
                });
                let _ = evt_tx.send(AgentEvent::TextDelta {
                    text: reply,
                    turn_id,
                });
                let _ = evt_tx.send(AgentEvent::TurnFinished { turn_id });
                return true;
            }
            let active_backend = world
                .get_resource::<BridgeState>()
                .map_or(ActiveBackend::Disconnected, |s| s.active_backend);
            match active_backend {
                ActiveBackend::Agy => {
                    if let Some(backend) = agy_backend.as_mut() {
                        if !backend.has_conversation()
                            && let (Some(persona), Some(skills), Some(mem_res)) = (
                                world.get_resource::<PersonaPromptConfig>(),
                                world.get_resource::<SkillsPrompt>(),
                                world.get_resource::<SharedMemoryResource>(),
                            )
                        {
                            let confirm_cloud = world
                                .get_resource::<CloudBoundaryState>()
                                .is_some_and(|b| b.confirm_cloud_uploads);
                            let desktop_cfg = world
                                .get_resource::<DesktopConfigResource>()
                                .and_then(|r| r.0.read().ok().map(|g| g.clone()));
                            let desktop_enabled = desktop_cfg.as_ref().is_none_or(|c| c.enabled);
                            let base = jarvis_persona::select_prompt_for_capabilities(
                                &persona.settings,
                                persona.voice_mode,
                                desktop_enabled,
                            );
                            let updated = compose_full_prompt(
                                base,
                                &skills.0,
                                &mem_res.0,
                                &mem_cfg,
                                &text,
                                desktop_cfg.as_ref(),
                                confirm_cloud,
                            );
                            *persona_prompt = updated.clone();
                            backend.set_persona_prompt(updated);
                        }
                        backend.send_message(text, turn_id, evt_tx.clone());
                    } else {
                        let _ = evt_tx.send(AgentEvent::Error(
                            "Antigravity CLI backend is not connected.".to_owned(),
                        ));
                        let _ = evt_tx.send(AgentEvent::TurnFinished { turn_id });
                    }
                }
                ActiveBackend::Rig => {
                    if let Some(mut state) = world.get_resource_mut::<BridgeState>() {
                        state.current_turn_id = turn_id;
                    }
                    let confirm_cloud = world
                        .get_resource::<CloudBoundaryState>()
                        .is_some_and(|b| b.is_cloud && b.confirm_cloud_uploads);
                    desktop_control::set_cloud_screenshot_guard(confirm_cloud);
                    let desktop_cfg = world
                        .get_resource::<DesktopConfigResource>()
                        .and_then(|r| r.0.read().ok().map(|g| g.clone()));
                    // Append dynamic per-turn context (active window, style hint, & relevant memories)
                    // to the outgoing user message so the system prompt prefix stays static for KV caching.
                    let mut user_text = text.clone();
                    if !is_voice
                        && world
                            .get_resource::<PersonaPromptConfig>()
                            .is_some_and(|p| p.settings.voice_concise)
                    {
                        user_text.push_str(
                            "\n\n[Note: typed in Control Center — brief markdown/code formatting is fine.]",
                        );
                    }
                    if let Some(cfg) = desktop_cfg.as_ref()
                        && cfg.enabled
                        && !confirm_cloud
                    {
                        let ctx = desktop_control::desktop_context_summary_filtered(
                            10,
                            &cfg.app_denylist,
                        );
                        if !ctx.is_empty() {
                            user_text.push_str("\n\n");
                            user_text.push_str(&ctx);
                        }
                    }
                    if mem_cfg.enabled
                        && let Some(mem_res) = world.get_resource::<SharedMemoryResource>()
                    {
                        let mem_block = mem_res.0.format_prompt_context(&text, 1200);
                        if !mem_block.is_empty() {
                            user_text.push_str("\n\n");
                            user_text.push_str(&mem_block);
                        }
                    }
                    let attach_screen = !confirm_cloud
                        && !emergency_stop.is_active()
                        && prompt_benefits_from_turn1_screenshot(&text)
                        && desktop_cfg
                            .as_ref()
                            .is_some_and(|c| c.enabled && c.auto_screenshot_after_action);
                    if attach_screen
                        && let Some(cfg) = desktop_cfg
                        && let Ok((jpeg, img_w, img_h, screen_w, screen_h)) =
                            desktop_control::capture_screen_jpeg(if cfg.screenshot_max_width > 0 {
                                cfg.screenshot_max_width.min(1280)
                            } else {
                                1280
                            })
                    {
                        use base64::Engine as _;
                        use rig_core::message::{ImageMediaType, UserContent};
                        use rig_ecs::inbox::{Attachment, MessagePart};

                        let b64 = base64::engine::general_purpose::STANDARD.encode(&jpeg);
                        user_text.push_str(&format!(
                            "\n[Current screen attached ({img_w}x{img_h}); use image pixel coordinates (x: 0..{img_w}, y: 0..{img_h}) directly from the top/left ruler.]"
                        ));
                        let mut incoming = Incoming::new(user_text, DeliveryMode::Steer);
                        incoming.parts.push(MessagePart::Attachment(Attachment {
                            label: format!("screen_{screen_w}x{screen_h}.jpg"),
                            content: UserContent::image_base64(
                                b64,
                                Some(ImageMediaType::JPEG),
                                None,
                            ),
                        }));
                        world.spawn((incoming, ForAgent(agent)));
                    } else {
                        world.spawn((Incoming::new(user_text, DeliveryMode::Steer), ForAgent(agent)));
                    }
                }
                ActiveBackend::Disconnected => {
                    let _ = evt_tx.send(AgentEvent::Error(
                        "No LLM provider connected. Open Settings -> LLM Provider to connect."
                            .to_owned(),
                    ));
                    let _ = evt_tx.send(AgentEvent::TurnFinished { turn_id });
                }
            }
            true
        }
        AgentCommand::StopTurn => {
            desktop_control::cancel_paused_actions();
            desktop_control::end_action_watch_session();
            if let Some(backend) = agy_backend.as_ref() {
                backend.cancel();
            }
            clear_pending_approvals(world, evt_tx);
            if let Some(mut state) = world.get_resource_mut::<BridgeState>() {
                state.was_active = false;
                state.current_turn_id = 0;
            }
            world.trigger(StopTurn::new(agent));
            true
        }
        AgentCommand::ResetConversation => {
            desktop_control::cancel_paused_actions();
            desktop_control::end_action_watch_session();
            desktop_control::reset_screenshot_cache();
            if let Some(backend) = agy_backend.as_ref() {
                backend.reset_conversation();
            }
            clear_pending_approvals(world, evt_tx);
            if let Some(mut state) = world.get_resource_mut::<BridgeState>() {
                state.was_active = false;
                state.current_turn_id = 0;
            }
            world.trigger(StopTurn::new(agent));
            if let Some(mut conv) = world.get_mut::<Conversation>(agent) {
                *conv = Conversation::default();
            }
            if let Some(mut q) = world.get_resource_mut::<LatestUserQuery>() {
                q.0.clear();
            }
            world.insert_resource(SessionStore::new(MemoryStore::default()));
            true
        }
        AgentCommand::AnswerAsk(allow) => {
            answer_open_ask(world, allow);
            true
        }
        AgentCommand::SetEmergencyStop(active) => {
            if active {
                desktop_control::request_emergency_stop();
                desktop_control::cancel_paused_actions();
                desktop_control::end_action_watch_session();
                bg_manager.cancel_all();
                if let Some(backend) = agy_backend.as_ref() {
                    backend.cancel();
                }
                emergency_stop.trigger();
                clear_pending_approvals(world, evt_tx);
                world.trigger(StopTurn::new(agent));
            } else {
                emergency_stop.clear();
                desktop_control::clear_emergency_stop();
            }
            true
        }
        AgentCommand::ConfigureProvider(llm) => {
            provider_snapshot.update(llm.clone());
            apply_llm_config(
                world,
                agent,
                &llm,
                None,
                evt_tx,
                false,
                agy_backend,
                persona_prompt,
            );
            true
        }
        AgentCommand::UpdateReasoningStrength(strength) => {
            if let Some(mut res) = world.get_resource_mut::<ReasoningStrengthResource>() {
                res.0 = strength;
            }
            true
        }
        AgentCommand::UpdatePolicy(policy) => {
            if let Some(mut res) = world.get_resource_mut::<PolicyConfig>() {
                res.0 = policy;
            }
            true
        }
        AgentCommand::UpdateCloudConfirm(confirm) => {
            if let Some(mut res) = world.get_resource_mut::<CloudBoundaryState>() {
                res.confirm_cloud_uploads = confirm;
                desktop_control::set_cloud_screenshot_guard(res.is_cloud && confirm);
            }
            true
        }
        AgentCommand::UpdateDesktop(desktop) => {
            if let Some(res) = world.get_resource::<DesktopConfigResource>()
                && let Ok(mut guard) = res.0.write()
            {
                *guard = desktop.clone();
            }
            jarvis_desktop::config::set_cursor_mode(desktop.cursor_mode);
            desktop_control::set_interrupt_keybind(&desktop.interrupt_keybind);
            bg_manager.update_desktop_cfg(desktop.clone());
            let already_registered = world
                .get_resource::<DesktopToolsState>()
                .is_some_and(|s| s.registered);
            if desktop.enabled && !already_registered {
                desktop_control::ensure_dpi_aware();
                let desktop_arc = world
                    .get_resource::<DesktopConfigResource>()
                    .map(|r| Arc::clone(&r.0));
                if let Some(arc) = desktop_arc {
                    let count = jarvis_desktop::register_desktop_tools_shared(
                        world,
                        arc,
                        emergency_stop.clone(),
                    );
                    if let Some(mut state) = world.get_resource_mut::<DesktopToolsState>() {
                        state.registered = count > 0;
                    }
                    let _ = evt_tx.send(AgentEvent::Status(format!(
                        "Desktop control enabled live ({count} tools)."
                    )));
                }
            }
            true
        }
        AgentCommand::UpdatePersona(settings) => {
            if let Some(mut persona) = world.get_resource_mut::<PersonaPromptConfig>() {
                persona.settings = settings;
            }
            if agy_backend.is_some()
                && let (Some(persona), Some(skills), Some(mem_res), Some(mem_cfg)) = (
                    world.get_resource::<PersonaPromptConfig>(),
                    world.get_resource::<SkillsPrompt>(),
                    world.get_resource::<SharedMemoryResource>(),
                    world.get_resource::<MemoryConfigResource>(),
                )
            {
                let confirm_cloud = world
                    .get_resource::<CloudBoundaryState>()
                    .is_some_and(|b| b.confirm_cloud_uploads);
                let desktop_cfg = world
                    .get_resource::<DesktopConfigResource>()
                    .and_then(|r| r.0.read().ok().map(|g| g.clone()));
                let desktop_enabled = desktop_cfg.as_ref().is_none_or(|c| c.enabled);
                let base = jarvis_persona::select_prompt_for_capabilities(
                    &persona.settings,
                    persona.voice_mode,
                    desktop_enabled,
                );
                let query = world
                    .get_resource::<LatestUserQuery>()
                    .map_or("", |q| q.0.as_str());
                let updated = compose_full_prompt(
                    base,
                    &skills.0,
                    &mem_res.0,
                    &mem_cfg.0,
                    query,
                    desktop_cfg.as_ref(),
                    confirm_cloud,
                );
                *persona_prompt = updated.clone();
                if let Some(backend) = agy_backend.as_mut() {
                    backend.set_persona_prompt(updated);
                }
            }
            true
        }
        AgentCommand::ReloadSkills(skills_prompt) => {
            if let Some(mut res) = world.get_resource_mut::<SkillsPrompt>() {
                res.0 = skills_prompt.clone();
            }
            if agy_backend.is_some()
                && let (Some(persona), Some(mem_res), Some(mem_cfg)) = (
                    world.get_resource::<PersonaPromptConfig>(),
                    world.get_resource::<SharedMemoryResource>(),
                    world.get_resource::<MemoryConfigResource>(),
                )
            {
                let confirm_cloud = world
                    .get_resource::<CloudBoundaryState>()
                    .is_some_and(|b| b.confirm_cloud_uploads);
                let desktop_cfg = world
                    .get_resource::<DesktopConfigResource>()
                    .and_then(|r| r.0.read().ok().map(|g| g.clone()));
                let desktop_enabled = desktop_cfg.as_ref().is_none_or(|c| c.enabled);
                let base = jarvis_persona::select_prompt_for_capabilities(
                    &persona.settings,
                    persona.voice_mode,
                    desktop_enabled,
                );
                let query = world
                    .get_resource::<LatestUserQuery>()
                    .map_or("", |q| q.0.as_str());
                let updated = compose_full_prompt(
                    base,
                    &skills_prompt,
                    &mem_res.0,
                    &mem_cfg.0,
                    query,
                    desktop_cfg.as_ref(),
                    confirm_cloud,
                );
                *persona_prompt = updated.clone();
                if let Some(backend) = agy_backend.as_mut() {
                    backend.set_persona_prompt(updated);
                }
            }
            let _ = evt_tx.send(AgentEvent::Status("Skills reloaded.".to_owned()));
            true
        }
        AgentCommand::UpdateMemoryConfig(mem_cfg) => {
            if let Some(mem_res) = world.get_resource::<SharedMemoryResource>() {
                mem_res.0.set_max_entries(mem_cfg.max_entries);
            }
            if let Some(mut res) = world.get_resource_mut::<MemoryConfigResource>() {
                res.0 = mem_cfg;
            }
            true
        }
    }
}

fn clear_pending_approvals(world: &mut World, evt_tx: &Sender<AgentEvent>) {
    let drained: Vec<_> = world
        .resource_mut::<BridgeState>()
        .pending_approvals
        .drain(..)
        .collect();
    if drained.is_empty() {
        return;
    }
    for (_, hold_entity, _, _) in drained {
        if world.get_entity(hold_entity).is_ok() {
            world.despawn(hold_entity);
        }
    }
    let _ = evt_tx.send(AgentEvent::AskCleared);
}

fn answer_open_ask(world: &mut World, allow: bool) {
    let pending = world
        .resource_mut::<BridgeState>()
        .pending_approvals
        .pop_front();
    let Some((tool_entity, hold_entity, _, _)) = pending else {
        return;
    };

    if allow {
        if let Ok(mut entity_mut) = world.get_entity_mut(tool_entity) {
            entity_mut.insert(ApprovedByUser);
        }
    } else if let Some(mut decision) = world.get_mut::<Decision>(tool_entity)
        && !decision.is_decided()
    {
        decision.decide(Decider::Person, Outcome::refused("Denied by user."));
    }

    if world.get_entity(hold_entity).is_ok() {
        world.despawn(hold_entity);
    }

    let next_prompt = world
        .resource::<BridgeState>()
        .pending_approvals
        .front()
        .map(|(_, _, title, body)| (title.clone(), body.clone()));
    let evt_tx = &world.resource::<BridgeChannels>().evt_tx;
    if let Some((title, body)) = next_prompt {
        let _ = evt_tx.send(AgentEvent::AskPrompt { title, body });
    } else {
        let _ = evt_tx.send(AgentEvent::AskCleared);
    }
}

fn apply_jarvis_persona(
    mut calls: Query<&mut ModelRequest, (Added<Admitted>, Or<(With<TurnCall>, With<SideCall>)>)>,
    persona: Res<PersonaPromptConfig>,
    skills: Res<SkillsPrompt>,
    mem_cfg: Res<MemoryConfigResource>,
    desktop_cfg: Option<Res<DesktopConfigResource>>,
    latest_query: Res<LatestUserQuery>,
    reasoning: Res<ReasoningStrengthResource>,
    state: Res<BridgeState>,
) {
    if calls.is_empty() {
        return;
    }
    let desktop_enabled = desktop_cfg
        .as_deref()
        .and_then(|r| r.0.read().ok().map(|g| g.enabled))
        .unwrap_or(true);
    // Keep the system prompt 100% static across turns so provider KV prompt caching hits.
    let base = jarvis_persona::select_prompt_for_capabilities(
        &persona.settings,
        persona.voice_mode,
        desktop_enabled,
    );
    let mut parts = vec![base.to_owned()];
    if mem_cfg.0.enabled && mem_cfg.0.auto_learn {
        parts.push(
            "You have cross-session memory tools (remember_fact, recall_memories, forget_memory). Proactively call remember_fact when the user shares a lasting personal fact, preference, workflow, or correction, and forget_memory if they ask you to forget something."
                .to_owned(),
        );
    }
    if !skills.0.is_empty() {
        parts.push(skills.0.clone());
    }
    let combined = parts.join("\n\n");
    let use_short_cache = state
        .last_model
        .as_deref()
        .is_some_and(|m| m.starts_with("anthropic/") || m.starts_with("openrouter/"));
    for mut call in &mut calls {
        if let Some(prompt) = &mut call.prompt
            && prompt.role.is_empty()
        {
            prompt.role = combined.clone();
        }
        // In rig-ecs PrepareSystems::Compose, the real history lives in `call.history`
        // (and `call.request.chat_history` is empty until `Adapted::start()` runs).
        let mut msgs = call
            .history
            .take()
            .map(|h| h.into_messages())
            .unwrap_or_else(|| std::mem::take(&mut call.request_mut().chat_history));
        let desired_reasoning = reasoning.0.resolve_for_turn(&latest_query.0, &msgs);
        if call.request.options.reasoning != desired_reasoning {
            call.request_mut().options.reasoning = desired_reasoning;
        }
        if use_short_cache && call.request.options.cache.is_none() {
            call.request_mut().options.cache =
                Some(rig_core::completion::options::CacheRetention::Short);
        }
        if msgs.len() > 20 {
            let _ = trim_old_chat_history(&mut msgs, 20);
        }
        if msgs.len() > 1 {
            let _ = prune_old_screenshots(&mut msgs, 1);
        }
        call.request_mut().chat_history = msgs;
    }
}

fn gate_tool_calls(
    mut calls: Query<
        (Entity, &ToolRequest, &mut Decision),
        (ReadyToStart, ToolCalls, Without<ApprovedByUser>),
    >,
    policy: Res<PolicyConfig>,
    cloud_boundary: Res<CloudBoundaryState>,
    mem_cfg: Res<MemoryConfigResource>,
    emergency_stop: Res<SharedEmergencyStop>,
    mut state: ResMut<BridgeState>,
    channels: Res<BridgeChannels>,
    mut commands: Commands,
) {
    for (call, request, mut decision) in &mut calls {
        if decision.is_decided() {
            continue;
        }
        let name = request.call.function.name.as_str();
        let args = &request.call.function.arguments;
        let (tier, reason) = classify_tool_call(name, args, &policy.0);

        if !mem_cfg.0.enabled
            && matches!(name, "remember_fact" | "recall_memories" | "forget_memory")
        {
            decision.decide(
                Decider::plugin(jarvis_policy::ORIGIN),
                Outcome::refused(
                    "Cross-session memory is disabled in Settings -> Memory.".to_owned(),
                ),
            );
            continue;
        }

        if emergency_stop.0.is_active() && tier != ActionTier::Safe {
            let reason =
                "Emergency stop is active. Clear emergency stop to re-enable actions.".to_owned();
            decision.decide(
                Decider::plugin(jarvis_policy::ORIGIN),
                Outcome::refused(reason),
            );
            continue;
        }

        if let Some(refusal) = app_list_refusal(name, args, &policy.0) {
            decision.decide(
                Decider::plugin(jarvis_policy::ORIGIN),
                Outcome::refused(refusal),
            );
            continue;
        }

        let is_external_cloud_tool = matches!(name, "recognize_song" | "generate_image")
            || (name == "spawn_background_task"
                && args
                    .get("kind")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|k| {
                        k.trim().eq_ignore_ascii_case("generate_image")
                            || (cloud_boundary.is_cloud
                                && k.trim().eq_ignore_ascii_case("llm_subtask"))
                    }));
        let cloud_prompt = if cloud_boundary.confirm_cloud_uploads
            && (cloud_boundary.is_cloud || is_external_cloud_tool)
        {
            crate::settings_io::describe_cloud_tool_call(name, args)
        } else {
            None
        };
        let is_compound = matches!(
            name.trim().to_ascii_lowercase().as_str(),
            "desktop_actions" | "spawn_background_task"
        );
        let needs_risky_confirm = tier == ActionTier::Risky
            && !policy.0.allow_risky_actions
            && !(!is_compound && jarvis_policy::is_auto_allowed(name, &policy.0));

        if cloud_prompt.is_some() || needs_risky_confirm {
            if state
                .pending_approvals
                .iter()
                .any(|(held, ..)| *held == call)
            {
                continue;
            }
            let is_bg_image_gen = name == "spawn_background_task"
                && args
                    .get("kind")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|k| k.trim().eq_ignore_ascii_case("generate_image"));
            let effective_dest = if name == "recognize_song" {
                "AudD"
            } else if name == "generate_image" || is_bg_image_gen {
                "Cloud Image API"
            } else if !cloud_boundary.is_cloud && is_external_cloud_tool {
                "Cloud Service"
            } else {
                cloud_boundary.destination.as_str()
            };
            let (title, body) = match (cloud_prompt, needs_risky_confirm) {
                (Some((label, desc)), true) => (
                    format!("Confirm {name} + Cloud Upload: {label}"),
                    format!(
                        "{}\n\nDestination: {effective_dest} (Cloud)\nLeaving this PC: {desc}",
                        reason.unwrap_or_else(|| format!("Approve `{name}`?")),
                    ),
                ),
                (Some((label, desc)), false) => (
                    format!("Cloud Upload: {label}"),
                    format!(
                        "Destination: {effective_dest} (Cloud)\nLeaving this PC: {desc}",
                    ),
                ),
                (None, true) => (
                    format!("Confirm {name}"),
                    reason.unwrap_or_else(|| format!("Approve `{name}`?")),
                ),
                (None, false) => continue,
            };
            let hold = commands.spawn((HoldOf(call), ApprovalHold)).id();
            state
                .pending_approvals
                .push_back((call, hold, title.clone(), body.clone()));
            if state.pending_approvals.len() == 1 {
                let _ = channels.evt_tx.send(AgentEvent::AskPrompt { title, body });
            }
        }
    }
}

fn forward_stream_deltas(
    mut deltas: MessageReader<StreamDelta>,
    state: Res<BridgeState>,
    channels: Res<BridgeChannels>,
) {
    let turn_id = state.current_turn_id;
    for delta in deltas.read() {
        if let StreamEvent::Text { text, .. } = &delta.event {
            let _ = channels.evt_tx.send(AgentEvent::TextDelta {
                text: text.clone(),
                turn_id,
            });
        }
    }
}

fn forward_notices(mut notices: MessageReader<Notice>, channels: Res<BridgeChannels>) {
    for notice in notices.read() {
        if notice.level == NoticeLevel::Error {
            let _ = channels.evt_tx.send(AgentEvent::Error(notice.text.clone()));
        } else {
            let _ = channels
                .evt_tx
                .send(AgentEvent::Status(notice.text.clone()));
        }
    }
}

fn format_tool_args_compact(args: &serde_json::Map<String, serde_json::Value>) -> String {
    if args.is_empty() {
        return String::new();
    }
    let raw = serde_json::to_string(args).unwrap_or_default();
    if raw.chars().count() <= 180 {
        raw
    } else {
        let mut s: String = raw.chars().take(179).collect();
        s.push('…');
        s
    }
}

fn observe_tool_activity(
    started: Query<&ToolRequest, (Added<Started>, ToolCalls)>,
    settled: Query<(&ToolRequest, Option<&Outcome>, Option<&Started>), (Added<Settled>, ToolCalls)>,
    memory: Res<SharedMemoryResource>,
    mem_cfg: Res<MemoryConfigResource>,
    state: Res<BridgeState>,
    channels: Res<BridgeChannels>,
) {
    let turn_id = state.current_turn_id;
    for req in &started {
        let name = req.call.function.name.as_str().to_owned();
        let args = format_tool_args_compact(&req.call.function.arguments);
        let _ = channels
            .evt_tx
            .send(AgentEvent::ToolStarted { name, args, turn_id });
    }
    for (req, outcome, started_marker) in &settled {
        let name = req.call.function.name.as_str().to_owned();
        let (ok, summary) = match outcome {
            Some(Outcome(Ok(_))) => (true, "completed".to_owned()),
            Some(Outcome(Err(report))) => (false, report.to_string()),
            None => (false, "cancelled / interrupted".to_owned()),
        };
        if ok && mem_cfg.0.enabled && mem_cfg.0.auto_learn
            && let Some(habit) =
                memory
                    .0
                    .learn_from_tool_usage(&name, &req.call.function.arguments, true)
        {
            let _ = channels
                .evt_tx
                .send(AgentEvent::MemoryLearned(habit.content));
        }
        let _ = channels.evt_tx.send(AgentEvent::ToolFinished {
            name,
            ok,
            summary,
            turn_id,
            was_started: started_marker.is_some(),
        });
    }
}

fn observe_agent_state(
    roots: Query<Entity, (With<Agent>, Without<SpawnedBy>)>,
    models: Query<&Connection>,
    turns: Query<Entity, With<ActiveTurn>>,
    approval_holds: Query<(), With<ApprovalHold>>,
    mut state: ResMut<BridgeState>,
    channels: Res<BridgeChannels>,
) {
    let before_front = state
        .pending_approvals
        .front()
        .map(|(_, _, title, body)| (title.clone(), body.clone()));
    let pending_before = state.pending_approvals.len();
    state
        .pending_approvals
        .retain(|(_, hold, _, _)| approval_holds.get(*hold).is_ok());
    if state.pending_approvals.len() != pending_before {
        let pending_after = state.pending_approvals.len();
        let after_front = state
            .pending_approvals
            .front()
            .map(|(_, _, title, body)| (title.clone(), body.clone()));
        if pending_after == 0 || after_front != before_front {
            if let Some((title, body)) = after_front {
                let _ = channels
                    .evt_tx
                    .send(AgentEvent::AskPrompt { title, body });
            } else {
                let _ = channels.evt_tx.send(AgentEvent::AskCleared);
            }
        }
    }
    if let Some(agent_entity) = roots.iter().next() {
        if let Ok(conn) = models.get(agent_entity) {
            let label = conn.spec.reference();
            if state.last_model.as_deref() != Some(label.as_str()) {
                state.last_model = Some(label.clone());
                let _ = channels.evt_tx.send(AgentEvent::Connected(label));
            }
        }
        let is_active = turns.contains(agent_entity);
        if state.was_active && !is_active {
            desktop_control::end_action_watch_session();
            let turn_id = state.current_turn_id;
            let _ = channels.evt_tx.send(AgentEvent::TurnFinished { turn_id });
        }
        state.was_active = is_active;
    }
}

/// Fetches available model IDs from the currently selected provider.
pub async fn fetch_provider_models(
    provider: String,
    api_key: String,
    base_url: String,
) -> Result<Vec<String>, String> {
    let mut normalized = provider.trim().to_ascii_lowercase();
    if normalized.is_empty() || normalized == "auto" {
        if let Some(detected) = auto_detect_model()
            && let Some((vendor, _)) = detected.split_once('/')
        {
            normalized = vendor.to_ascii_lowercase();
        } else {
            return Err("Select a specific provider first to fetch its models.".to_owned());
        }
    }

    let trimmed_base = base_url.trim().to_owned();
    let resolve_key = |env_var: &str| -> Result<String, String> {
        let k = api_key.trim();
        if !k.is_empty() {
            return Ok(k.to_owned());
        }
        if !env_var.is_empty()
            && let Ok(val) = std::env::var(env_var)
            && !val.trim().is_empty()
        {
            return Ok(val.trim().to_owned());
        }
        Err(format!(
            "API key required for `{normalized}` (paste it above or set {env_var})."
        ))
    };

    if normalized == "agy" {
        return tokio::task::spawn_blocking(move || {
            crate::agy_backend::fetch_agy_models(&trimmed_base)
        })
        .await
        .map_err(|err| format!("Failed joining `agy models` task: {err}"))?;
    }

    let mut ids: Vec<String> = match normalized.as_str() {
        "openai" => {
            let key = resolve_key("OPENAI_API_KEY")?;
            let mut cfg = rig_core::providers::openai::OpenAIConfig::new(key);
            if !trimmed_base.is_empty() {
                cfg = cfg.with_base_url(trimmed_base);
            }
            let client = cfg.client();
            let list = client
                .list_models()
                .await
                .map_err(|err| format!("Failed to fetch OpenAI models: {err}"))?;
            list.data.into_iter().map(|m| m.id).collect()
        }
        "gemini" => {
            let key = resolve_key("GEMINI_API_KEY")?;
            let mut cfg = rig_core::providers::gemini::GeminiConfig::new(key);
            if !trimmed_base.is_empty() {
                cfg = cfg.with_base_url(trimmed_base);
            }
            let client = cfg.client();
            let list = client
                .list_models()
                .await
                .map_err(|err| format!("Failed to fetch Gemini models: {err}"))?;
            list.data
                .into_iter()
                .map(|m| m.id.strip_prefix("models/").unwrap_or(&m.id).to_owned())
                .collect()
        }
        "anthropic" => {
            let key = resolve_key("ANTHROPIC_API_KEY")?;
            let mut cfg = rig_core::providers::anthropic::AnthropicConfig::new(key);
            if !trimmed_base.is_empty() {
                cfg = cfg.with_base_url(trimmed_base);
            }
            let client = cfg.client();
            let list = client
                .list_models()
                .await
                .map_err(|err| format!("Failed to fetch Anthropic models: {err}"))?;
            list.data.into_iter().map(|m| m.id).collect()
        }
        "openrouter" => {
            let key = resolve_key("OPENROUTER_API_KEY")?;
            let mut cfg = rig_core::providers::openai::OpenAIConfig::with_key(
                &rig_core::providers::openai::wire::OPENROUTER,
                key,
            );
            if !trimmed_base.is_empty() {
                cfg = cfg.with_base_url(trimmed_base);
            }
            let client = cfg.client();
            let list = client
                .list_models()
                .await
                .map_err(|err| format!("Failed to fetch OpenRouter models: {err}"))?;
            list.data.into_iter().map(|m| m.id).collect()
        }
        "opencode-free" => {
            let key = {
                let k = api_key.trim();
                if !k.is_empty() {
                    k.to_owned()
                } else {
                    std::env::var("OPENCODE_API_KEY")
                        .ok()
                        .map(|v| v.trim().to_owned())
                        .filter(|v| !v.is_empty())
                        .unwrap_or_else(|| "public".to_owned())
                }
            };
            let mut cfg = rig_core::providers::openai::OpenAIConfig::with_key(
                &rig_core::providers::openai::wire::OPENCODE,
                key,
            );
            if !trimmed_base.is_empty() {
                cfg = cfg.with_base_url(trimmed_base);
            }
            let client = cfg.client();
            let list = client
                .list_models()
                .await
                .map_err(|err| format!("Failed to fetch OpenCode Free models: {err}"))?;
            filter_opencode_free_models(list.data.into_iter().map(|m| m.id).collect())
        }
        "opencode" => {
            let key = resolve_key("OPENCODE_API_KEY")?;
            let mut cfg = rig_core::providers::openai::OpenAIConfig::with_key(
                &rig_core::providers::openai::wire::OPENCODE,
                key,
            );
            if !trimmed_base.is_empty() {
                cfg = cfg.with_base_url(trimmed_base);
            }
            let client = cfg.client();
            let list = client
                .list_models()
                .await
                .map_err(|err| format!("Failed to fetch OpenCode Zen models: {err}"))?;
            list.data.into_iter().map(|m| m.id).collect()
        }
        "opencode-go" => {
            let key = resolve_key("OPENCODE_API_KEY")?;
            let mut cfg = rig_core::providers::openai::OpenAIConfig::with_key(
                &rig_core::providers::openai::wire::OPENCODE_GO,
                key,
            );
            if !trimmed_base.is_empty() {
                cfg = cfg.with_base_url(trimmed_base);
            }
            let client = cfg.client();
            let list = client
                .list_models()
                .await
                .map_err(|err| format!("Failed to fetch OpenCode Go models: {err}"))?;
            list.data.into_iter().map(|m| m.id).collect()
        }
        "ollama" => {
            let mut cfg = rig_core::providers::ollama::OllamaConfig::new();
            if !trimmed_base.is_empty() {
                let root = trimmed_base
                    .trim_end_matches('/')
                    .strip_suffix("/v1")
                    .unwrap_or(trimmed_base.trim_end_matches('/'));
                cfg = cfg.with_base_url(root);
            }
            let client = cfg.client();
            let list = client
                .list_models()
                .await
                .map_err(|err| format!("Failed to fetch Ollama models: {err}"))?;
            list.data.into_iter().map(|m| m.id).collect()
        }
        other => return Err(format!("Model fetching is not supported for provider `{other}`.")),
    };

    ids.sort();
    ids.dedup();
    if ids.is_empty() {
        Err("Provider returned no models.".to_owned())
    } else {
        Ok(ids)
    }
}
