//! Embedded lean `rig-ecs` LLM agent bridge for portable `jarvis.exe`.
//!
//! Runs a headless Bevy `rig-ecs` app on a dedicated thread with the 24 native
//! Windows PC-control tools, JARVIS persona prompt, portable `skills/` loader,
//! and tiered safety policy gate. Zero coding-harness, TUI, or syntax
//! highlighting crates are pulled in.

use std::thread::{self, JoinHandle};
use std::time::Duration;

use bevy_app::{App, TaskPoolPlugin, Update};
use bevy_ecs::message::MessageReader;
use bevy_ecs::prelude::*;
use crossbeam_channel::{Receiver, Sender, unbounded};
use jarvis_desktop::desktop_control;
use jarvis_persona::{JarvisPersonaSettings, VoiceMode, select_prompt};
use jarvis_policy::{ActionTier, EmergencyStop, JarvisPolicySettings, app_list_refusal, classify_tool_call};
use rig_core::providers::registry::{ConnectOptions, ProviderId};
use rig_core::streaming::StreamEvent;
use rig_ecs::model::Models;
use rig_ecs::prelude::*;
use rig_ecs::session_log::SessionStore;
use rig_memory::MemoryStore;

use crate::agy_backend::{AgyBackend, resolve_agy_executable};
use crate::memory::SharedMemory;
use crate::settings_io::{
    LlmProviderConfig, MemoryConfig, PortableHome, auto_detect_model, load_gui_config,
    load_skills_prompt, provider_preset,
};

/// Commands sent from the Iced UI thread to the embedded Rig agent thread.
#[derive(Debug, Clone)]
pub enum AgentCommand {
    /// Send a user prompt (typed or spoken) to the main JARVIS agent.
    SendMessage(String),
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
    /// Update safety policy settings live without restarting.
    UpdatePolicy(JarvisPolicySettings),
    /// Update cloud-upload confirmation flag live without restarting `AgyBackend`.
    UpdateCloudConfirm(bool),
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
    TextDelta(String),
    /// A tool call began executing.
    ToolStarted { name: String, args: String },
    /// A tool call finished, failed, or was refused.
    ToolFinished {
        name: String,
        ok: bool,
        summary: String,
    },
    /// The active assistant turn finished.
    TurnFinished,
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
        .spawn(move || run_agent_loop(home, cmd_rx, evt_tx, thread_memory))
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
    parts.join("\n\n")
}

fn run_agent_loop(
    home: PortableHome,
    cmd_rx: Receiver<AgentCommand>,
    evt_tx: Sender<AgentEvent>,
    shared_memory: SharedMemory,
) {
    home.ensure_dirs();
    let pictures_dir = home.root().join("pictures");
    jarvis_desktop::config::set_audit_logs_dir(home.logs_dir());
    jarvis_desktop::config::set_pictures_dir(pictures_dir.clone());

    let cfg = load_gui_config(&home);
    let provider_snapshot = crate::multitask::ProviderSnapshot::new(cfg.llm.clone());
    let skills_prompt = load_skills_prompt(&home.skills_dir());
    let mut persona_prompt = compose_full_prompt(
        select_prompt(&cfg.persona, VoiceMode(true)),
        &skills_prompt,
        &shared_memory,
        &cfg.memory,
        "",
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
        .insert_resource(SkillsPrompt(skills_prompt))
        .insert_resource(SharedMemoryResource(shared_memory.clone()))
        .insert_resource(MemoryConfigResource(cfg.memory.clone()))
        .init_resource::<LatestUserQuery>()
        .insert_resource(SharedEmergencyStop(emergency_stop.clone()))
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
        jarvis_desktop::register_desktop_tools(
            app.world_mut(),
            cfg.desktop.clone(),
            emergency_stop.clone(),
        )
    } else {
        0
    };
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

    loop {
        while let Ok(cmd) = cmd_rx.try_recv() {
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
            desktop_control::request_emergency_stop();
        } else if desktop_control::emergency_stop_requested() {
            desktop_control::clear_emergency_stop();
        }

        app.update();

        let idle_timeout = app
            .world()
            .get_resource::<BridgeState>()
            .is_some_and(|s| !s.was_active && s.pending_approvals.is_empty());
        let wait = if idle_timeout {
            Duration::from_millis(250)
        } else {
            Duration::from_millis(25)
        };
        match cmd_rx.recv_timeout(wait) {
            Ok(cmd) => {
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
                }
                if let Some(mut boundary) = world.get_resource_mut::<CloudBoundaryState>() {
                    boundary.is_cloud = true;
                    boundary.confirm_cloud_uploads = llm.confirm_cloud_uploads;
                    boundary.destination = reference.clone();
                }
                let _ = evt_tx.send(AgentEvent::Connected(reference));
                let _ = evt_tx.send(AgentEvent::Status(
                    "Connected via Antigravity CLI (using your signed-in subscription).".to_owned(),
                ));
            }
            None => {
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
    let vendor_from_model = target_model
        .as_deref()
        .and_then(|m| m.split_once('/').map(|(v, _)| v.to_ascii_lowercase()));
    let vendor = if normalized_provider != "auto" {
        Some(normalized_provider)
    } else {
        vendor_from_model
    };

    let api_key = llm.api_key.trim();
    let base_url = llm.base_url.trim();
    if let Some(vendor_name) = vendor.as_deref()
        && (!api_key.is_empty() || !base_url.is_empty())
    {
        let mut opts = ConnectOptions::new();
        if !api_key.is_empty() {
            opts = opts.api_key(api_key.to_owned());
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
        let _ = evt_tx.send(AgentEvent::Status(
            "No LLM provider configured. Open Settings -> LLM Provider to connect.".to_owned(),
        ));
        return;
    };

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
            if let Some(mut state) = world.get_resource_mut::<BridgeState>() {
                state.last_model = Some(reference.clone());
            }
            if let Some(mut boundary) = world.get_resource_mut::<CloudBoundaryState>() {
                boundary.is_cloud = llm.boundary(Some(&reference))
                    == crate::settings_io::ExecutionBoundary::Cloud;
                boundary.confirm_cloud_uploads = llm.confirm_cloud_uploads;
                boundary.destination = reference.clone();
            }
            let _ = evt_tx.send(AgentEvent::Connected(reference));
        }
        Some(Err(err)) => {
            let _ = evt_tx.send(AgentEvent::Error(format!(
                "Cannot connect to {model_id}: {err}"
            )));
        }
        None => {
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
            bg_manager.cancel_all();
            if let Some(backend) = agy_backend.take() {
                backend.cancel();
            }
            false
        }
        AgentCommand::SendMessage(text) => {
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
                    let _ = evt_tx.send(AgentEvent::Status(format!(
                        "Forgot {} memory item(s).",
                        outcome.forgotten
                    )));
                }
            }
            if let Some(backend) = agy_backend.as_mut() {
                if let (Some(persona), Some(skills), Some(mem_res)) = (
                    world.get_resource::<PersonaPromptConfig>(),
                    world.get_resource::<SkillsPrompt>(),
                    world.get_resource::<SharedMemoryResource>(),
                ) {
                    let base = select_prompt(&persona.settings, persona.voice_mode);
                    let updated =
                        compose_full_prompt(base, &skills.0, &mem_res.0, &mem_cfg, &text);
                    *persona_prompt = updated.clone();
                    backend.set_persona_prompt(updated);
                }
                backend.send_message(text, evt_tx.clone());
            } else {
                world.spawn((Incoming::new(text, DeliveryMode::Steer), ForAgent(agent)));
            }
            true
        }
        AgentCommand::StopTurn => {
            if let Some(backend) = agy_backend.as_ref() {
                backend.cancel();
            }
            clear_pending_approvals(world, evt_tx);
            world.trigger(StopTurn::new(agent));
            true
        }
        AgentCommand::ResetConversation => {
            if let Some(backend) = agy_backend.as_ref() {
                backend.reset_conversation();
            }
            clear_pending_approvals(world, evt_tx);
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
                bg_manager.cancel_all();
                if let Some(backend) = agy_backend.as_ref() {
                    backend.cancel();
                }
                emergency_stop.trigger();
                desktop_control::request_emergency_stop();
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
        AgentCommand::UpdatePolicy(policy) => {
            if let Some(mut res) = world.get_resource_mut::<PolicyConfig>() {
                res.0 = policy;
            }
            true
        }
        AgentCommand::UpdateCloudConfirm(confirm) => {
            if let Some(mut res) = world.get_resource_mut::<CloudBoundaryState>() {
                res.confirm_cloud_uploads = confirm;
            }
            true
        }
        AgentCommand::UpdatePersona(settings) => {
            if let Some(mut persona) = world.get_resource_mut::<PersonaPromptConfig>() {
                persona.settings = settings;
            }
            if let (Some(persona), Some(skills), Some(mem_res), Some(mem_cfg)) = (
                world.get_resource::<PersonaPromptConfig>(),
                world.get_resource::<SkillsPrompt>(),
                world.get_resource::<SharedMemoryResource>(),
                world.get_resource::<MemoryConfigResource>(),
            ) {
                let base = select_prompt(&persona.settings, persona.voice_mode);
                let query = world
                    .get_resource::<LatestUserQuery>()
                    .map_or("", |q| q.0.as_str());
                let updated =
                    compose_full_prompt(base, &skills.0, &mem_res.0, &mem_cfg.0, query);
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
            if let (Some(persona), Some(mem_res), Some(mem_cfg)) = (
                world.get_resource::<PersonaPromptConfig>(),
                world.get_resource::<SharedMemoryResource>(),
                world.get_resource::<MemoryConfigResource>(),
            ) {
                let base = select_prompt(&persona.settings, persona.voice_mode);
                let query = world
                    .get_resource::<LatestUserQuery>()
                    .map_or("", |q| q.0.as_str());
                *persona_prompt =
                    compose_full_prompt(base, &skills_prompt, &mem_res.0, &mem_cfg.0, query);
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
    memory: Res<SharedMemoryResource>,
    mem_cfg: Res<MemoryConfigResource>,
    latest_query: Res<LatestUserQuery>,
) {
    if calls.is_empty() {
        return;
    }
    let base = select_prompt(&persona.settings, persona.voice_mode);
    let combined = compose_full_prompt(base, &skills.0, &memory.0, &mem_cfg.0, &latest_query.0);
    for mut call in &mut calls {
        if let Some(prompt) = &mut call.prompt
            && prompt.role.is_empty()
        {
            prompt.role = combined.clone();
        }
    }
}

fn gate_tool_calls(
    mut calls: Query<
        (Entity, &ToolRequest, &mut Decision),
        (ReadyToStart, ToolCalls, Without<ApprovedByUser>),
    >,
    policy: Res<PolicyConfig>,
    cloud_boundary: Res<CloudBoundaryState>,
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

        if cloud_boundary.is_cloud
            && cloud_boundary.confirm_cloud_uploads
            && let Some((label, desc)) = crate::settings_io::describe_cloud_tool_context(name)
        {
            if state
                .pending_approvals
                .iter()
                .any(|(held, ..)| *held == call)
            {
                continue;
            }
            let title = format!("Cloud Upload: {label}");
            let body = format!(
                "Destination: {} (Cloud)\nLeaving this PC: {desc}",
                cloud_boundary.destination
            );
            let hold = commands.spawn((HoldOf(call), ApprovalHold)).id();
            state
                .pending_approvals
                .push_back((call, hold, title.clone(), body.clone()));
            if state.pending_approvals.len() == 1 {
                let _ = channels.evt_tx.send(AgentEvent::AskPrompt { title, body });
            }
            continue;
        }

        if tier == ActionTier::Risky && !policy.0.allow_risky_actions {
            if state
                .pending_approvals
                .iter()
                .any(|(held, ..)| *held == call)
            {
                continue;
            }
            let title = format!("Confirm {name}");
            let body = reason.unwrap_or_else(|| format!("Approve `{name}`?"));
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

fn forward_stream_deltas(mut deltas: MessageReader<StreamDelta>, channels: Res<BridgeChannels>) {
    for delta in deltas.read() {
        if let StreamEvent::Text { text, .. } = &delta.event {
            let _ = channels.evt_tx.send(AgentEvent::TextDelta(text.clone()));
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
    settled: Query<(&ToolRequest, Option<&Outcome>), (Added<Settled>, ToolCalls)>,
    memory: Res<SharedMemoryResource>,
    mem_cfg: Res<MemoryConfigResource>,
    channels: Res<BridgeChannels>,
) {
    for req in &started {
        let name = req.call.function.name.as_str().to_owned();
        let args = format_tool_args_compact(&req.call.function.arguments);
        let _ = channels
            .evt_tx
            .send(AgentEvent::ToolStarted { name, args });
    }
    for (req, outcome) in &settled {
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
        });
    }
}

fn observe_agent_state(
    roots: Query<Entity, (With<Agent>, Without<SpawnedBy>)>,
    models: Query<&Connection>,
    turns: Query<Entity, With<ActiveTurn>>,
    mut state: ResMut<BridgeState>,
    channels: Res<BridgeChannels>,
) {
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
            let _ = channels.evt_tx.send(AgentEvent::TurnFinished);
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
        return crate::agy_backend::fetch_agy_models(&trimmed_base);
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
