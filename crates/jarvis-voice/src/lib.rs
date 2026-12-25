//! Local Windows voice and wake-word plugin for `rig-harness`.
//!
//! Integrates openWakeWord (`hey_jarvis_v0.1.onnx` / `djar_vis.onnx` /
//! `jarvis_v2.onnx`), Silero VAD v5/v4, local Whisper ONNX/NPU STT, and Piper
//! (`jarvis-high.onnx`) / Kokoro 24 kHz TTS with `rig-ecs` streaming turns,
//! barge-in cancellation, and spoken `Ask` approvals.
//!
//! ```no_run
//! use jarvis_voice::JarvisVoicePlugin;
//! use rig_harness::prelude::*;
//!
//! let mut app = App::new();
//! app.add_plugins(JarvisVoicePlugin);
//! ```

pub mod audio;
pub mod config;
pub mod models;
pub mod ort_env;
pub mod stt;
pub mod tts;
pub mod vad;
pub mod wakeword;
pub mod worker;

pub use audio::chimes::ChimeKind;

#[cfg(feature = "harness")]
use bevy_app::OnAppExitSystems;
#[cfg(feature = "harness")]
use bevy_app::prelude::*;
#[cfg(feature = "harness")]
use bevy_ecs::message::MessageReader;
#[cfg(feature = "harness")]
use bevy_ecs::prelude::*;
#[cfg(feature = "harness")]
use jarvis_persona::VoiceMode;
#[cfg(feature = "harness")]
use jarvis_policy::EmergencyStop;
#[cfg(feature = "harness")]
use rig_basics::approval::{ALLOW, DENY};
#[cfg(feature = "harness")]
use rig_basics::models::FirstPickPlugin;
#[cfg(feature = "harness")]
use rig_core::streaming::StreamEvent;
#[cfg(feature = "harness")]
use rig_harness::ask::{Answer, Answerer, Ask, AskSystems};
#[cfg(feature = "harness")]
use rig_harness::prelude::*;
#[cfg(feature = "harness")]
use rig_harness::run::{KeepRunning, RunPlugin};

pub use config::{
    AudioConfig, JarvisVoiceSettings, ModelPaths, SttComputeDevice, SttConfig, TtsConfig,
    VadConfig, WakeWordConfig,
};
pub use models::{
    DownloadEvent, DownloadProgress, ModelDownloadHandle, ModelSpec, build_download_specs,
    embedding_download_specs, ensure_portable_onnxruntime, missing_download_specs,
    spawn_bundle_models, spawn_embedding_download, spawn_model_download, whisper_onnx_repo,
    whisper_slug,
};
pub use tts::SentenceChunker;
pub use wakeword::{is_interrupt_sleep_phrase, is_sleep_phrase, is_standby_sleep_phrase};
pub use worker::{VoiceCommand, VoiceEvent, VoiceHandle, WakeCallback};

#[cfg(test)]
mod tests;

/// Front flag name for headless local voice mode (`rig --voice`).
pub const FRONT: &str = "voice";
/// Flag enabling local voice alongside another front (`rig --with-voice`).
pub const WITH_VOICE_FLAG: &str = "with-voice";
/// Origin identifier for decisions and logs.
pub const ORIGIN: &str = "jarvis-voice";

/// Marker resource inserted when local voice mode is active.
#[cfg(feature = "harness")]
#[derive(Resource, Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoiceActive(pub bool);

/// Event queue used to drive voice handling from the worker thread or tests.
#[cfg(feature = "harness")]
#[derive(Resource, Default, Debug)]
pub struct VoiceEventQueue(pub Vec<VoiceEvent>);

/// Sentence chunker state for streaming LLM replies directly to TTS.
#[cfg(feature = "harness")]
#[derive(Resource, Debug)]
pub struct VoiceSpeechBuffer(pub SentenceChunker);

#[cfg(feature = "harness")]
impl Default for VoiceSpeechBuffer {
    fn default() -> Self {
        Self(SentenceChunker::new(48))
    }
}

/// Currently spoken approval question waiting for a verbal yes/no.
#[cfg(feature = "harness")]
#[derive(Resource, Default, Debug, Clone, Copy)]
pub struct PendingVoiceAsk {
    /// Open `Ask` entity that was spoken aloud.
    pub entity: Option<Entity>,
}

/// Buffered yes/no answer from speech, consumed in `Stage::Gate` after `AskSystems`.
#[cfg(feature = "harness")]
#[derive(Resource, Default, Debug)]
pub struct PendingVoiceAnswer(pub Option<(Entity, bool)>);

/// Stores the live worker handle in a Bevy resource.
#[cfg(feature = "harness")]
#[derive(Resource)]
pub struct VoiceWorkerResource(pub VoiceHandle);

/// Adds local wake-word, STT, TTS, barge-in, and spoken approvals to Rig.
#[cfg(feature = "harness")]
#[derive(Default)]
pub struct JarvisVoicePlugin;

#[cfg(feature = "harness")]
impl Plugin for JarvisVoicePlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<RunPlugin>() {
            app.add_plugins(RunPlugin);
        }
        if !app.is_plugin_added::<FirstPickPlugin>() {
            rig_harness::load::<FirstPickPlugin>(app, "rig-basics", ORIGIN);
        }
        app.add_setting::<JarvisVoiceSettings>("jarvis_voice")
            .init_resource::<VoiceActive>()
            .init_resource::<VoiceEventQueue>()
            .init_resource::<VoiceSpeechBuffer>()
            .init_resource::<PendingVoiceAsk>()
            .init_resource::<PendingVoiceAnswer>()
            .add_front(
                Front::new(FRONT)
                    .on_flag(FRONT, "Run JARVIS with local wake-word and voice"),
            )
            .add_flag(Flag::new(
                WITH_VOICE_FLAG,
                "Enable local wake-word and voice alongside the active front",
            ))
            .add_command(
                "voice",
                "Control JARVIS voice: status, mute, unmute, listen, stop, tts <piper|kokoro>",
                voice_command,
            )
            .configure_sets(
                AgentPass,
                VoiceGateSystems
                    .in_set(Stage::Gate)
                    .after(AskSystems)
                    .before(rig_basics::print::PrintSystems),
            )
            .add_systems(
                Update,
                (
                    poll_voice_worker,
                    process_voice_events,
                    detect_open_asks_for_voice,
                )
                    .chain()
                    .before(AgentLoop)
                    .run_if(voice_active),
            )
            .add_systems(
                Update,
                drain_stream_deltas_for_tts
                    .after(AgentLoop)
                    .run_if(voice_active),
            )
            .add_systems(
                AgentPass,
                answer_pending_voice_ask
                    .in_set(VoiceGateSystems)
                    .run_if(voice_active),
            )
            .add_systems(Last, shutdown_voice_worker.in_set(OnAppExitSystems));
    }

    fn finish(&self, app: &mut App) {
        let invoked = app.world().get_resource::<Invoked>().cloned();
        let runs_voice_front = app.runs_front(FRONT);
        let with_voice = invoked
            .as_ref()
            .is_some_and(|inv| inv.flag(WITH_VOICE_FLAG));
        if !runs_voice_front && !with_voice {
            return;
        }

        app.insert_resource(VoiceActive(true));
        if app.world().contains_resource::<VoiceMode>() {
            app.insert_resource(VoiceMode(true));
        }

        // Voice front answers `Ask` prompts verbally and stays alive while idle.
        app.world_mut()
            .spawn((Name::new("jarvis-voice-answerer"), Answerer { agent: None }));
        if runs_voice_front {
            app.world_mut()
                .spawn((Name::new("jarvis-voice-keep-running"), KeepRunning));
        }

        let settings = app
            .world()
            .get_resource::<JarvisVoiceSettings>()
            .cloned()
            .unwrap_or_default();
        let rig_home = app
            .world()
            .get_resource::<RigHome>()
            .map(|h| h.0.root().to_path_buf());
        let models_root = settings.resolve_models_dir(rig_home.as_deref());
        let wake = app
            .world()
            .get_resource::<Wake>()
            .cloned()
            .unwrap_or_default();

        let wake_cb: WakeCallback = std::sync::Arc::new(move || wake.wake());

        match worker::spawn_voice_worker(settings, models_root, Some(wake_cb)) {
            Ok(handle) => {
                app.insert_resource(VoiceWorkerResource(handle));
            }
            Err(err) => {
                eprintln!("[JARVIS voice] failed to start voice engine: {err}");
            }
        }
    }
}

#[cfg(feature = "harness")]
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct VoiceGateSystems;

#[cfg(feature = "harness")]
fn voice_active(active: Res<VoiceActive>) -> bool {
    active.0
}

/// Parses a spoken reply to an approval prompt into `Some(true)` (allow),
/// `Some(false)` (deny), or `None` (ambiguous).
pub fn parse_voice_approval(text: &str) -> Option<bool> {
    let normalized: String = text
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '\'' { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let cleaned = normalized.as_str();
    if cleaned.is_empty() {
        return None;
    }

    const DENY_PHRASES: &[&str] = &[
        "no",
        "nope",
        "deny",
        "cancel",
        "stop",
        "abort",
        "dont",
        "don't",
        "never mind",
        "nevermind",
        "negative",
    ];
    const ALLOW_PHRASES: &[&str] = &[
        "yes",
        "yeah",
        "yep",
        "allow",
        "approve",
        "confirm",
        "do it",
        "go ahead",
        "proceed",
        "sure",
        "ok",
        "okay",
        "affirmative",
    ];

    if DENY_PHRASES
        .iter()
        .any(|phrase| cleaned == *phrase || cleaned.starts_with(&format!("{phrase} ")))
    {
        return Some(false);
    }
    if ALLOW_PHRASES
        .iter()
        .any(|phrase| cleaned == *phrase || cleaned.starts_with(&format!("{phrase} ")))
    {
        return Some(true);
    }
    None
}

#[cfg(feature = "harness")]
fn poll_voice_worker(
    worker: Option<Res<VoiceWorkerResource>>,
    mut queue: ResMut<VoiceEventQueue>,
) {
    if let Some(worker) = worker {
        queue.0.extend(worker.0.drain_events());
    }
}

#[cfg(feature = "harness")]
fn process_voice_events(
    mut queue: ResMut<VoiceEventQueue>,
    mut speech: ResMut<VoiceSpeechBuffer>,
    mut pending_ask: ResMut<PendingVoiceAsk>,
    mut pending_answer: ResMut<PendingVoiceAnswer>,
    mut asks: Query<(&Ask, Has<Started>, Option<&mut Decision>), (Without<Outcome>, Without<Settled>)>,
    worker: Option<Res<VoiceWorkerResource>>,
    emergency_stop: Option<Res<EmergencyStop>>,
    main: MainAgentQuery,
    turns: Query<Entity, With<ActiveTurn>>,
    mut commands: Commands,
) {
    let events: Vec<VoiceEvent> = queue.0.drain(..).collect();
    if events.is_empty() {
        return;
    }

    let main_agent = main_agent(&main);

    for event in events {
        match event {
            VoiceEvent::Status(msg) => {
                eprintln!("[JARVIS] {msg}");
            }
            VoiceEvent::Warning(msg) => {
                eprintln!("[JARVIS warn] {msg}");
            }
            VoiceEvent::Wake { label, score_pct } => {
                eprintln!("[JARVIS] Wake detected: {label} ({score_pct}%)");
            }
            VoiceEvent::WakePrompt => {}
            VoiceEvent::Sleep(_) => {}
            VoiceEvent::Speaking(_) => {}
            VoiceEvent::Listening(_) => {}
            VoiceEvent::BargeIn { label } => {
                eprintln!("[JARVIS] Barge-in ({label})");
                speech.0 = SentenceChunker::new(48);
                if let Some(agent) = main_agent
                    && turns.contains(agent)
                {
                    commands.trigger(StopTurn::new(agent));
                }
                if let Some(w) = worker.as_ref() {
                    w.0.send(VoiceCommand::StopSpeaking);
                }
            }
            VoiceEvent::Utterance(text) => {
                eprintln!("[YOU] {text}");
                if let Some(ask_entity) = pending_ask.entity {
                    match parse_voice_approval(&text) {
                        Some(allow) => {
                            pending_ask.entity = None;
                            if let Ok((ask, started, decision)) = asks.get_mut(ask_entity) {
                                let choice_id = if allow {
                                    ask.choices
                                        .iter()
                                        .find(|c| c.id == ALLOW || c.id == "yes")
                                        .map_or(ALLOW, |c| c.id.as_str())
                                } else {
                                    ask.choices
                                        .iter()
                                        .find(|c| c.id == DENY || c.id == "no")
                                        .map_or(DENY, |c| c.id.as_str())
                                };
                                let answer = Answer::choice(choice_id).outcome();
                                if started {
                                    commands.entity(ask_entity).insert(answer);
                                } else if let Some(mut decision) = decision {
                                    if !decision.is_decided() {
                                        decision.decide(Decider::Person, answer);
                                    }
                                } else {
                                    pending_answer.0 = Some((ask_entity, allow));
                                }
                            } else {
                                pending_answer.0 = Some((ask_entity, allow));
                            }
                            continue;
                        }
                        None => {
                            if let Some(w) = worker.as_ref() {
                                w.0.send(VoiceCommand::Speak(
                                    "Please say yes to allow or no to deny, sir.".to_owned(),
                                ));
                                w.0.send(VoiceCommand::ListenNow { timeout_ms: 6000 });
                            }
                            continue;
                        }
                    }
                }

                if let Some(stop) = emergency_stop.as_ref() {
                    let lower = text.trim().to_ascii_lowercase();
                    if lower == "emergency stop" || lower == "stop everything" {
                        stop.trigger();
                        if let Some(agent) = main_agent {
                            commands.trigger(StopTurn::new(agent));
                        }
                        if let Some(w) = worker.as_ref() {
                            w.0.send(VoiceCommand::StopSpeaking);
                            w.0.send(VoiceCommand::Speak("Emergency stop engaged.".to_owned()));
                        }
                        continue;
                    }
                }

                if let Some(agent) = main_agent {
                    commands.spawn((Incoming::new(text, DeliveryMode::Steer), ForAgent(agent)));
                }
            }
        }
    }
}

#[cfg(feature = "harness")]
fn drain_stream_deltas_for_tts(
    mut deltas: MessageReader<StreamDelta>,
    mut speech: ResMut<VoiceSpeechBuffer>,
    worker: Option<Res<VoiceWorkerResource>>,
    main: MainAgentQuery,
    turns: Query<Entity, With<ActiveTurn>>,
    mut was_active: Local<bool>,
) {
    let main_agent = main_agent(&main);
    let is_active = main_agent.is_some_and(|agent| turns.contains(agent));

    for delta in deltas.read() {
        if delta.agent != main_agent {
            continue;
        }
        if let StreamEvent::Text { text, .. } = &delta.event {
            let sentences = speech.0.push(text);
            if let Some(w) = worker.as_ref() {
                for sentence in sentences {
                    w.0.send(VoiceCommand::Speak(sentence));
                }
            }
        }
    }

    if *was_active && !is_active {
        if let Some(tail) = speech.0.flush()
            && let Some(w) = worker.as_ref()
        {
            w.0.send(VoiceCommand::Speak(tail));
        }
        if let Some(w) = worker.as_ref() {
            w.0.send(VoiceCommand::TurnFinished { expect_reply: false });
        }
    }
    *was_active = is_active;
}

#[cfg(feature = "harness")]
fn detect_open_asks_for_voice(
    asks: Query<(Entity, &Ask), (PluginEffects, Without<Outcome>, Without<Settled>)>,
    mut pending: ResMut<PendingVoiceAsk>,
    pending_answer: Res<PendingVoiceAnswer>,
    worker: Option<Res<VoiceWorkerResource>>,
) {
    if let Some(current) = pending.entity {
        if asks.get(current).is_ok() {
            return;
        }
        pending.entity = None;
    }

    let already_answered = pending_answer.0.map(|(entity, _)| entity);
    if let Some((entity, ask)) = asks
        .iter()
        .find(|(entity, _)| Some(*entity) != already_answered)
    {
        pending.entity = Some(entity);
        if let Some(w) = worker.as_ref() {
            w.0.send(VoiceCommand::Speak(format!(
                "{} Say yes to allow or no to deny.",
                ask.title
            )));
            w.0.send(VoiceCommand::ListenNow { timeout_ms: 8000 });
        }
    }
}

#[cfg(feature = "harness")]
fn answer_pending_voice_ask(
    mut pending_answer: ResMut<PendingVoiceAnswer>,
    mut asks: Query<(&Ask, &mut Decision), (PluginEffects, Without<Outcome>, Without<Settled>)>,
) {
    let Some((entity, allow)) = pending_answer.0.take() else {
        return;
    };
    let Ok((ask, mut decision)) = asks.get_mut(entity) else {
        return;
    };
    if decision.is_decided() {
        return;
    }
    let choice_id = if allow {
        ask.choices
            .iter()
            .find(|c| c.id == ALLOW || c.id == "yes")
            .map_or(ALLOW, |c| c.id.as_str())
    } else {
        ask.choices
            .iter()
            .find(|c| c.id == DENY || c.id == "no")
            .map_or(DENY, |c| c.id.as_str())
    };
    decision.decide(Decider::Person, Answer::choice(choice_id).outcome());
}

#[cfg(feature = "harness")]
fn voice_command(
    In(cmd): In<CommandArgs>,
    worker: Option<Res<VoiceWorkerResource>>,
    mut active: ResMut<VoiceActive>,
    mut notices: MessageWriter<Notice>,
) {
    let args = cmd.args.trim();
    let reply = match args {
        "" | "status" => match worker.as_ref() {
            Some(w) => format!(
                "voice active (muted: {}, speaking: {})",
                w.0.is_muted(),
                w.0.is_speaking()
            ),
            None => format!("voice inactive (flag: {})", active.0),
        },
        "mute" => {
            if let Some(w) = worker.as_ref() {
                w.0.send(VoiceCommand::SetMuted(true));
                "Microphone muted.".to_owned()
            } else {
                "Voice engine is not running.".to_owned()
            }
        }
        "unmute" => {
            if let Some(w) = worker.as_ref() {
                w.0.send(VoiceCommand::SetMuted(false));
                "Microphone unmuted.".to_owned()
            } else {
                "Voice engine is not running.".to_owned()
            }
        }
        "listen" => {
            if let Some(w) = worker.as_ref() {
                active.0 = true;
                w.0.send(VoiceCommand::ListenNow { timeout_ms: 8000 });
                "Listening now.".to_owned()
            } else {
                "Voice engine is not running.".to_owned()
            }
        }
        "stop" => {
            if let Some(w) = worker.as_ref() {
                w.0.send(VoiceCommand::StopSpeaking);
                "Stopped speech playback.".to_owned()
            } else {
                "Voice engine is not running.".to_owned()
            }
        }
        "tts piper" => {
            if let Some(w) = worker.as_ref() {
                w.0.send(VoiceCommand::SetVoice("jarvis_piper_high".to_owned()));
                "Switching TTS voice to Piper JARVIS.".to_owned()
            } else {
                "Voice engine is not running.".to_owned()
            }
        }
        "tts kokoro" => {
            if let Some(w) = worker.as_ref() {
                w.0.send(VoiceCommand::SetVoice("bm_daniel".to_owned()));
                "Switching TTS voice to Kokoro (bm_daniel).".to_owned()
            } else {
                "Voice engine is not running.".to_owned()
            }
        }
        other => format!(
            "Unknown `/voice` subcommand `{other}`. Use: status, mute, unmute, listen, stop, tts piper, tts kokoro."
        ),
    };
    notices.write(Notice::info(cmd.agent, reply));
}

#[cfg(feature = "harness")]
fn shutdown_voice_worker(worker: Option<Res<VoiceWorkerResource>>) {
    if let Some(w) = worker {
        w.0.send(VoiceCommand::Shutdown);
    }
}
