//! Background local voice worker bridging audio capture, AEC, openWakeWord,
//! Silero VAD, Whisper ONNX/NPU STT, and Piper/Kokoro TTS into `rig-ecs`.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender, unbounded};

/// Optional callback invoked when the voice worker emits a new event.
pub type WakeCallback = Arc<dyn Fn() + Send + Sync>;

use crate::audio::aec::{EchoCanceller, EchoReferenceReader};
use crate::audio::capture::AudioCapture;
use crate::audio::playback::AudioPlayer;
use crate::config::{JarvisVoiceSettings, ModelPaths};
use crate::stt::WhisperStt;
use crate::tts::KokoroTts;
use crate::vad::{UtteranceEvent, UtteranceRecorder, VAD_CHUNK_SAMPLES, VadDetector};
use crate::wakeword::{
    CHUNK_SAMPLES, WakePhraseMatch, WakeWordDetector, is_interrupt_sleep_phrase_with_threshold,
    is_resume_phrase, is_sleep_phrase_with_threshold, is_standby_sleep_phrase_with_threshold,
    match_wake_phrase,
};

/// Commands sent from Bevy ECS systems to the voice worker.
#[derive(Debug, Clone)]
pub enum VoiceCommand {
    /// Queue a sentence for immediate local TTS synthesis and playback.
    Speak(String),
    /// Clear queued speech and stop current audio playback.
    StopSpeaking,
    /// Mark that the active assistant turn finished; `expect_reply` forces
    /// follow-up listening even when general follow-up listening is disabled.
    TurnFinished { expect_reply: bool },
    /// Enter active listening immediately without requiring a wake word.
    ListenNow { timeout_ms: u64 },
    /// Exit active listening without stopping unrelated audio playback.
    CancelListening,
    /// Stop active speech, cancel listening/follow-up, and return to standby.
    GoToStandby,
    /// Sensitivity threshold for goodbye / sleep phrase matching (`goodbye_threshold`).
    SetGoodbyeThreshold(f32),
    /// Tells the voice worker whether desktop actions are currently paused so
    /// saying "resume" / "carry on" hands-free emits [`VoiceEvent::Resume`].
    SetPaused(bool),
    /// Tells the voice worker whether the HUD or an active turn is visible so
    /// natural goodbye/dismissal phrases are transcribed without requiring "Jarvis" first.
    SetHudActive(bool),
    /// Update follow-up listening live without restarting the voice worker.
    SetFollowUp(bool),
    /// Mute or unmute microphone processing.
    SetMuted(bool),
    /// Switch TTS backend between Piper and Kokoro voice identifiers.
    SetVoice(String),
    /// Update TTS speaking speed live (`0.6..=1.8`).
    SetTtsSpeed(f32),
    /// Update TTS output volume live (`0.0..=1.5`).
    SetTtsVolume(f32),
    /// Play a short procedural Stark-style earcon immediately.
    PlayChime(crate::audio::chimes::ChimeKind),
    /// Shut down worker threads and close audio streams.
    Shutdown,
}

/// Events emitted by the voice worker back to Bevy ECS systems.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceEvent {
    /// Informational status change (model loaded, device active, standby).
    Status(String),
    /// Recoverable error or missing model warning.
    Warning(String),
    /// Wake word fired (`label`, `score_percent`).
    Wake { label: String, score_pct: u8 },
    /// User spoke the wake word alone and paused, so the UI may speak a wake acknowledgement.
    WakePrompt,
    /// User spoke a closing/sleep phrase (e.g. "goodbye", "thank you").
    Sleep(String),
    /// User interrupted active playback/turn via wake word barge-in.
    BargeIn { label: String },
    /// Transcribed user utterance ready for `MainAgent` or an open `Ask`.
    Utterance(String),
    /// Intermediate partial transcript emitted during active listening for live captions.
    PartialUtterance(String),
    /// User spoke a resume phrase while paused.
    Resume,
    /// Current speaking state changed.
    Speaking(bool),
    /// Active listening state changed (for example after a wake word or follow-up prompt).
    Listening(bool),
}

/// Live handle stored as a Bevy `Resource` when the voice worker is running.
pub struct VoiceHandle {
    cmd_tx: Sender<VoiceCommand>,
    tts_tx: Sender<TtsJob>,
    evt_rx: Receiver<VoiceEvent>,
    player: crate::audio::playback::AudioPlayer,
    muted: Arc<AtomicBool>,
    speaking: Arc<AtomicBool>,
    listening: Arc<AtomicBool>,
    tts_pending: Arc<AtomicUsize>,
    tts_enabled: bool,
    tts_active_gen: Arc<AtomicU64>,
    input_level: Arc<AtomicU32>,
    output_level: Arc<AtomicU32>,
    tts_generation: Arc<AtomicU64>,
    audio_thread: Option<JoinHandle<()>>,
    tts_thread: Option<JoinHandle<()>>,
}

impl VoiceHandle {
    /// Sends a command to the voice worker without blocking.
    pub fn send(&self, cmd: VoiceCommand) {
        match &cmd {
            VoiceCommand::Speak(text) => {
                if !self.tts_enabled {
                    return;
                }
                let generation = self.tts_generation.load(Ordering::Acquire);
                self.tts_active_gen.store(generation, Ordering::Release);
                // Increment before send so the TTS thread can never pop and drop
                // the job before we record it as pending.
                self.tts_pending.fetch_add(1, Ordering::AcqRel);
                if self
                    .tts_tx
                    .send(TtsJob::Speak {
                        text: text.clone(),
                        generation,
                    })
                    .is_err()
                {
                    self.tts_pending.fetch_sub(1, Ordering::AcqRel);
                }
            }
            VoiceCommand::StopSpeaking | VoiceCommand::GoToStandby => {
                self.tts_generation.fetch_add(1, Ordering::AcqRel);
                self.player.stop();
                let _ = self.cmd_tx.send(cmd);
            }
            VoiceCommand::SetMuted(muted) => {
                self.muted.store(*muted, Ordering::Release);
                let _ = self.cmd_tx.send(cmd);
            }
            VoiceCommand::SetVoice(voice) => {
                let _ = self.tts_tx.send(TtsJob::SwitchVoice(voice.clone()));
            }
            VoiceCommand::SetTtsSpeed(speed) => {
                let _ = self.tts_tx.send(TtsJob::SetSpeed(*speed));
            }
            VoiceCommand::SetTtsVolume(vol) => {
                self.player.set_volume(*vol);
            }
            VoiceCommand::PlayChime(kind) => {
                let samples = crate::audio::chimes::render_chime(*kind);
                self.player
                    .play_chime(samples, crate::audio::chimes::CHIME_SAMPLE_RATE);
            }
            VoiceCommand::Shutdown => {
                self.tts_generation.fetch_add(1, Ordering::AcqRel);
                self.player.stop();
                let _ = self.tts_tx.send(TtsJob::Shutdown);
                let _ = self.cmd_tx.send(cmd);
            }
            VoiceCommand::TurnFinished { .. }
            | VoiceCommand::ListenNow { .. }
            | VoiceCommand::CancelListening
            | VoiceCommand::SetFollowUp(_)
            | VoiceCommand::SetGoodbyeThreshold(_)
            | VoiceCommand::SetPaused(_)
            | VoiceCommand::SetHudActive(_) => {
                let _ = self.cmd_tx.send(cmd);
            }
        }
    }

    /// Drains all pending events from the worker.
    pub fn drain_events(&self) -> Vec<VoiceEvent> {
        let mut out = Vec::new();
        while let Ok(evt) = self.evt_rx.try_recv() {
            out.push(evt);
        }
        out
    }

    /// Returns whether the microphone is currently muted.
    pub fn is_muted(&self) -> bool {
        self.muted.load(Ordering::Acquire)
    }

    /// Returns whether TTS audio is currently playing or actively synthesizing the current generation.
    pub fn is_speaking(&self) -> bool {
        self.speaking.load(Ordering::Acquire)
            || (self.tts_pending.load(Ordering::Acquire) > 0
                && self.tts_active_gen.load(Ordering::Acquire)
                    == self.tts_generation.load(Ordering::Acquire))
    }

    /// Returns whether the voice worker is actively listening for an utterance.
    pub fn is_listening(&self) -> bool {
        self.listening.load(Ordering::Acquire)
    }

    /// Returns the latest normalized microphone input level in `0.0..=1.0`.
    pub fn input_level(&self) -> f32 {
        let bits = self.input_level.load(Ordering::Relaxed);
        let val = f32::from_bits(bits);
        if val.is_finite() {
            val.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Returns the latest normalized TTS playback output level in `0.0..=1.0`.
    pub fn output_level(&self) -> f32 {
        let bits = self.output_level.load(Ordering::Relaxed);
        let val = f32::from_bits(bits);
        if val.is_finite() {
            val.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Stops background threads gracefully.
    pub fn shutdown(&mut self) {
        self.send(VoiceCommand::Shutdown);
        if let Some(handle) = self.audio_thread.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.tts_thread.take() {
            let _ = handle.join();
        }
        self.player.shutdown();
    }
}

impl Drop for VoiceHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

enum TtsJob {
    Speak { text: String, generation: u64 },
    SwitchVoice(String),
    SetSpeed(f32),
    Shutdown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ListenState {
    Standby,
    Listening,
}

/// Time to wait after an openWakeWord trigger before speaking a wake greeting,
/// giving the user room to continue directly into a command (e.g. "Jarvis open a notepad").
#[cfg(test)]
pub(crate) const WAKE_PROMPT_GRACE_MS: u64 = 550;

/// Tracks whether a spoken wake acknowledgement should be emitted after a wake-word trigger.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WakePromptState {
    Idle,
    GraceWindow { deadline: Instant },
    AwaitingTranscript,
}

/// Defers the wake greeting until either the grace window expires with no speech or a
/// transcript arrives without a command.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WakePromptController {
    state: WakePromptState,
}

impl WakePromptController {
    pub(crate) fn new() -> Self {
        Self {
            state: WakePromptState::Idle,
        }
    }

    pub(crate) fn arm_grace(&mut self, now: Instant, grace: Duration) {
        self.state = WakePromptState::GraceWindow {
            deadline: now + grace,
        };
    }

    pub(crate) fn arm_awaiting_transcript(&mut self) {
        self.state = WakePromptState::AwaitingTranscript;
    }

    pub(crate) fn cancel(&mut self) {
        self.state = WakePromptState::Idle;
    }

    pub(crate) fn on_recording_progress(
        &mut self,
        is_recording: bool,
        recorded_samples: usize,
        min_speech_samples: usize,
    ) {
        if matches!(self.state, WakePromptState::GraceWindow { .. })
            && is_recording
            && recorded_samples >= min_speech_samples
        {
            self.state = WakePromptState::AwaitingTranscript;
        }
    }

    pub(crate) fn poll_grace_expired(&mut self, now: Instant, is_recording: bool) -> bool {
        if let WakePromptState::GraceWindow { deadline } = self.state
            && !is_recording
            && now >= deadline
        {
            self.state = WakePromptState::Idle;
            return true;
        }
        false
    }

    pub(crate) fn take_awaiting_transcript(&mut self) -> bool {
        if matches!(self.state, WakePromptState::AwaitingTranscript) {
            self.state = WakePromptState::Idle;
            true
        } else {
            false
        }
    }
}

fn standby_wake_label(text: &str) -> String {
    if text.to_lowercase().contains("hey") {
        "Hey Jarvis".to_owned()
    } else {
        "Jarvis".to_owned()
    }
}

/// Starts the local audio, wake-word, VAD, Whisper STT, and Piper/Kokoro TTS threads.
pub fn spawn_voice_worker(
    settings: JarvisVoiceSettings,
    models_root: PathBuf,
    wake: Option<WakeCallback>,
) -> Result<VoiceHandle, String> {
    let paths = ModelPaths::resolve(&models_root, &settings);

    let (cmd_tx, cmd_rx) = unbounded::<VoiceCommand>();
    let (tts_tx, tts_rx) = unbounded::<TtsJob>();
    let (evt_tx, evt_rx) = unbounded::<VoiceEvent>();

    let muted = Arc::new(AtomicBool::new(false));
    let listening = Arc::new(AtomicBool::new(false));
    let tts_pending = Arc::new(AtomicUsize::new(0));
    let tts_enabled = settings.tts.enabled;
    let tts_active_gen = Arc::new(AtomicU64::new(0));
    let output_level = Arc::new(AtomicU32::new(0));
    let input_level = Arc::new(AtomicU32::new(0));
    let tts_generation = Arc::new(AtomicU64::new(0));

    let (player, echo_rx) = AudioPlayer::spawn(
        settings.tts.volume,
        settings.audio.output_device.clone(),
        Arc::clone(&output_level),
    )?;
    let speaking = Arc::clone(&player.is_speaking);

    let tts_player = player.clone();
    let tts_evt_tx = evt_tx.clone();
    let tts_wake = wake.clone();
    let tts_gen = Arc::clone(&tts_generation);
    let tts_pending_t = Arc::clone(&tts_pending);
    let tts_settings = settings.clone();
    let tts_root = models_root.clone();

    let tts_thread = thread::Builder::new()
        .name("jarvis-voice-tts".to_owned())
        .spawn(move || {
            run_tts_loop(
                tts_settings,
                tts_root,
                tts_rx,
                tts_player,
                tts_gen,
                tts_pending_t,
                tts_evt_tx,
                tts_wake,
            );
        })
        .map_err(|err| format!("failed to spawn TTS thread: {err}"))?;

    let audio_muted = Arc::clone(&muted);
    let audio_listening = Arc::clone(&listening);
    let audio_tts_pending = Arc::clone(&tts_pending);
    let audio_tts_active_gen = Arc::clone(&tts_active_gen);
    let audio_input_level = Arc::clone(&input_level);
    let audio_evt_tx = evt_tx;
    let audio_wake = wake;
    let audio_player = player.clone();
    let handle_player = player;
    let audio_tts_gen = Arc::clone(&tts_generation);
    let audio_settings = settings;
    let audio_paths = paths;

    let audio_thread = thread::Builder::new()
        .name("jarvis-voice-audio".to_owned())
        .spawn(move || {
            run_audio_loop(
                audio_settings,
                audio_paths,
                cmd_rx,
                echo_rx,
                audio_player,
                audio_tts_gen,
                audio_tts_pending,
                audio_tts_active_gen,
                audio_muted,
                audio_listening,
                audio_input_level,
                audio_evt_tx,
                audio_wake,
            );
        })
        .map_err(|err| format!("failed to spawn audio thread: {err}"))?;

    Ok(VoiceHandle {
        cmd_tx,
        tts_tx,
        evt_rx,
        player: handle_player,
        muted,
        speaking,
        listening,
        tts_pending,
        tts_enabled,
        tts_active_gen,
        input_level,
        output_level,
        tts_generation,
        audio_thread: Some(audio_thread),
        tts_thread: Some(tts_thread),
    })
}

fn emit(tx: &Sender<VoiceEvent>, wake: &Option<WakeCallback>, event: VoiceEvent) {
    let _ = tx.send(event);
    if let Some(cb) = wake {
        cb();
    }
}

fn set_listen_state(
    state: &mut ListenState,
    last_emitted: &mut bool,
    listening_flag: &AtomicBool,
    next: ListenState,
    tx: &Sender<VoiceEvent>,
    wake: &Option<WakeCallback>,
) {
    *state = next;
    let listening = *state == ListenState::Listening;
    listening_flag.store(listening, Ordering::Release);
    if listening != *last_emitted {
        *last_emitted = listening;
        emit(tx, wake, VoiceEvent::Listening(listening));
    }
}

fn load_tts_engine(
    settings: &JarvisVoiceSettings,
    models_root: &std::path::Path,
    voice: &str,
) -> Result<KokoroTts, String> {
    let mut tmp_settings = settings.clone();
    tmp_settings.tts.voice = voice.to_owned();
    let paths = ModelPaths::resolve(models_root, &tmp_settings);
    let wants_kokoro = voice == "bm_daniel" || voice == "bm_george";

    if !wants_kokoro && paths.piper_onnx.is_file() && paths.piper_config.is_file() {
        return KokoroTts::load(&paths.piper_onnx, &paths.piper_config, &paths.piper_config)
            .map_err(|err| format!("failed to load Piper TTS: {err:#}"));
    }

    if paths.kokoro_onnx.is_file()
        && paths.kokoro_tokenizer.is_file()
        && paths.kokoro_voice.is_file()
    {
        return KokoroTts::load(
            &paths.kokoro_onnx,
            &paths.kokoro_tokenizer,
            &paths.kokoro_voice,
        )
        .map_err(|err| format!("failed to load Kokoro TTS: {err:#}"));
    }

    Err(format!(
        "no TTS models found under {} (checked Piper and Kokoro)",
        models_root.display()
    ))
}

fn run_tts_loop(
    settings: JarvisVoiceSettings,
    models_root: PathBuf,
    rx: Receiver<TtsJob>,
    player: AudioPlayer,
    generation: Arc<AtomicU64>,
    tts_pending: Arc<AtomicUsize>,
    evt_tx: Sender<VoiceEvent>,
    wake: Option<WakeCallback>,
) {
    struct PendingGuard<'a>(&'a AtomicUsize);
    impl Drop for PendingGuard<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }
    if !settings.tts.enabled {
        emit(
            &evt_tx,
            &wake,
            VoiceEvent::Status("TTS disabled in settings.".to_owned()),
        );
    }

    let mut engine = if settings.tts.enabled {
        match load_tts_engine(&settings, &models_root, &settings.tts.voice) {
            Ok(tts) => {
                let mut tts = tts;
                tts.warm_up();
                emit(
                    &evt_tx,
                    &wake,
                    VoiceEvent::Status(format!(
                        "Loaded TTS voice `{}` ({} Hz).",
                        settings.tts.voice,
                        tts.sample_rate()
                    )),
                );
                Some(tts)
            }
            Err(err) => {
                emit(&evt_tx, &wake, VoiceEvent::Warning(err));
                None
            }
        }
    } else {
        None
    };

    let mut speed = settings.tts.speed;
    let mut active_voice = settings.tts.voice.clone();
    let mut last_used = Instant::now();
    const TTS_IDLE_UNLOAD: Duration = Duration::from_secs(300);

    loop {
        let job = match rx.recv_timeout(Duration::from_secs(30)) {
            Ok(job) => job,
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                if engine.is_some()
                    && !player.is_speaking.load(Ordering::Acquire)
                    && last_used.elapsed() >= TTS_IDLE_UNLOAD
                {
                    engine = None;
                    tracing::info!("unloaded idle TTS engine to free RAM");
                }
                continue;
            }
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
        };
        match job {
            TtsJob::Shutdown => break,
            TtsJob::SetSpeed(s) => {
                if s.is_finite() {
                    speed = s.clamp(0.6, 1.8);
                }
            }
            TtsJob::SwitchVoice(voice) => {
                if !settings.tts.enabled {
                    active_voice = voice;
                    continue;
                }
                match load_tts_engine(&settings, &models_root, &voice) {
                    Ok(mut tts) => {
                        tts.warm_up();
                        active_voice = voice.clone();
                        engine = Some(tts);
                        last_used = Instant::now();
                        emit(
                            &evt_tx,
                            &wake,
                            VoiceEvent::Status(format!("Switched TTS voice to `{voice}`.")),
                        );
                    }
                    Err(err) => emit(&evt_tx, &wake, VoiceEvent::Warning(err)),
                }
            }
            TtsJob::Speak {
                text,
                generation: job_gen,
            } => {
                let _pending_guard = PendingGuard(&tts_pending);
                if !settings.tts.enabled || job_gen != generation.load(Ordering::Acquire) {
                    continue;
                }
                if engine.is_none() {
                    match load_tts_engine(&settings, &models_root, &active_voice) {
                        Ok(mut tts) => {
                            tts.warm_up();
                            engine = Some(tts);
                            tracing::info!(voice = %active_voice, "reloaded TTS engine on demand");
                        }
                        Err(err) => {
                            emit(&evt_tx, &wake, VoiceEvent::Warning(err));
                            continue;
                        }
                    }
                }
                last_used = Instant::now();
                let Some(tts) = engine.as_mut() else {
                    continue;
                };
                if let Err(err) =
                    tts.synthesize_streaming(&text, speed, |chunk, sr, _is_first| {
                        let play_gen = player.current_generation();
                        if job_gen != generation.load(Ordering::Acquire) {
                            return false;
                        }
                        if chunk.is_empty() {
                            return true;
                        }
                        let (out_pcm, out_sr) = match player.device_sample_rate() {
                            Some(target_sr) if target_sr > 0 && target_sr != sr => (
                                crate::audio::playback::resample_for_device(
                                    &chunk, sr, target_sr,
                                ),
                                target_sr,
                            ),
                            _ => (chunk, sr),
                        };
                        let env = crate::audio::playback::compute_rms_envelope(
                            &out_pcm,
                            out_sr,
                            crate::audio::playback::ENVELOPE_FRAME_MS,
                        );
                        player.play_samples_with_envelope_gen(out_pcm, out_sr, env, play_gen);
                        job_gen == generation.load(Ordering::Acquire)
                    })
                {
                    emit(
                        &evt_tx,
                        &wake,
                        VoiceEvent::Warning(format!("TTS synthesis failed: {err:#}")),
                    );
                }
            }
        }
    }
}

enum SttJob {
    Shutdown,
    SoftVerify {
        clip: Vec<f32>,
        label: String,
        score_pct: u8,
        epoch: u64,
    },
    StandbyPeek {
        clip: Vec<f32>,
        epoch: u64,
    },
    StandbyFinal {
        audio: Vec<f32>,
        already_woke_visually: bool,
        epoch: u64,
    },
    BargeInPeek {
        clip: Vec<f32>,
        epoch: u64,
    },
    BargeInFinal {
        audio: Vec<f32>,
        epoch: u64,
    },
    ListenPeek {
        clip: Vec<f32>,
        epoch: u64,
    },
    ListenUtterance {
        audio: Vec<f32>,
        was_awaiting_wake_prompt: bool,
        epoch: u64,
    },
}

enum SttResult {
    SoftVerify {
        text: String,
        label: String,
        score_pct: u8,
        epoch: u64,
    },
    StandbyPeek {
        text: String,
        epoch: u64,
    },
    StandbyFinal {
        text: String,
        already_woke_visually: bool,
        epoch: u64,
    },
    BargeInPeek {
        text: String,
        epoch: u64,
    },
    BargeInFinal {
        text: String,
        epoch: u64,
    },
    ListenPeek {
        text: String,
        epoch: u64,
    },
    ListenUtterance {
        text: Result<String, String>,
        was_awaiting_wake_prompt: bool,
        epoch: u64,
    },
}

fn next_stt_job(hi: &Receiver<SttJob>, lo: &Receiver<SttJob>) -> Option<SttJob> {
    if let Ok(job) = hi.try_recv() {
        return Some(job);
    }
    if let Ok(job) = lo.try_recv() {
        return Some(job);
    }
    let mut sel = crossbeam_channel::Select::new();
    let hi_idx = sel.recv(hi);
    let lo_idx = sel.recv(lo);
    let oper = sel.select();
    match oper.index() {
        idx if idx == hi_idx => oper.recv(hi).ok(),
        idx if idx == lo_idx => oper.recv(lo).ok(),
        _ => None,
    }
}

fn run_audio_loop(
    settings: JarvisVoiceSettings,
    paths: ModelPaths,
    cmd_rx: Receiver<VoiceCommand>,
    echo_rx: mpsc::Receiver<crate::audio::playback::EchoChunk>,
    player: AudioPlayer,
    tts_generation: Arc<AtomicU64>,
    tts_pending: Arc<AtomicUsize>,
    tts_active_gen: Arc<AtomicU64>,
    muted: Arc<AtomicBool>,
    listening_flag: Arc<AtomicBool>,
    input_level: Arc<AtomicU32>,
    evt_tx: Sender<VoiceEvent>,
    wake: Option<WakeCallback>,
) {
    // Load, warm, and run Whisper on a dedicated STT thread so wake-word
    // detection and microphone capture never block on transcription.
    let (stt_hi_tx, stt_hi_rx) = unbounded::<SttJob>();
    let (stt_lo_tx, stt_lo_rx) = unbounded::<SttJob>();
    let (stt_res_tx, stt_res_rx) = unbounded::<SttResult>();
    let stt_ready = Arc::new(AtomicBool::new(false));
    let stt_busy = Arc::new(AtomicBool::new(false));
    // Separate cancel flags: `peek_cancel` only preempts speculative peek/verify jobs,
    // so standby noise can never abort an active `ListenUtterance` / final job.
    let peek_cancel = Arc::new(AtomicBool::new(false));
    let final_cancel = Arc::new(AtomicBool::new(false));
    let wake_epoch = Arc::new(AtomicU64::new(0));

    let whisper_dir = paths.whisper_dir.clone();
    let stt_language = settings.stt.language.clone();
    let stt_vocabulary = settings.stt.custom_vocabulary.clone();
    let stt_evt_tx = evt_tx.clone();
    let stt_wake = wake.clone();
    let stt_ready_t = Arc::clone(&stt_ready);
    let stt_busy_t = Arc::clone(&stt_busy);
    let peek_cancel_t = Arc::clone(&peek_cancel);
    let final_cancel_t = Arc::clone(&final_cancel);
    let wake_epoch_t = Arc::clone(&wake_epoch);
    let stt_thread = thread::Builder::new()
        .name("jarvis-voice-stt".to_owned())
        .spawn(move || {
            if !whisper_dir.is_dir() {
                emit(
                    &stt_evt_tx,
                    &stt_wake,
                    VoiceEvent::Warning(format!(
                        "Whisper model directory not found at {}.",
                        whisper_dir.display()
                    )),
                );
                return;
            }
            let mut engine = match WhisperStt::load(&whisper_dir, &stt_language) {
                Ok(mut engine) => {
                    if !stt_vocabulary.is_empty() {
                        engine.set_custom_vocabulary(&stt_vocabulary);
                    }
                    emit(
                        &stt_evt_tx,
                        &stt_wake,
                        VoiceEvent::Status(format!(
                            "Loaded Whisper STT on {}.",
                            engine.active_device_summary()
                        )),
                    );
                    engine.warm_up();
                    stt_ready_t.store(true, Ordering::Release);
                    engine
                }
                Err(err) => {
                    emit(
                        &stt_evt_tx,
                        &stt_wake,
                        VoiceEvent::Warning(format!("Whisper STT load failed: {err:#}")),
                    );
                    return;
                }
            };

            while let Some(job) = next_stt_job(&stt_hi_rx, &stt_lo_rx) {
                if matches!(job, SttJob::Shutdown) {
                    break;
                }
                stt_busy_t.store(true, Ordering::Release);
                match job {
                    SttJob::Shutdown => break,
                    SttJob::SoftVerify {
                        clip,
                        label,
                        score_pct,
                        epoch,
                    } => {
                        peek_cancel_t.store(false, Ordering::SeqCst);
                        if epoch == wake_epoch_t.load(Ordering::SeqCst) && stt_hi_rx.is_empty()
                            && let Ok(raw) =
                                engine.transcribe_cancellable(&clip, Some(&peek_cancel_t))
                            && !peek_cancel_t.load(Ordering::SeqCst)
                            && epoch == wake_epoch_t.load(Ordering::SeqCst)
                            && stt_hi_rx.is_empty()
                        {
                            let text = raw.trim();
                            if !text.is_empty() {
                                let _ = stt_res_tx.send(SttResult::SoftVerify {
                                    text: text.to_owned(),
                                    label,
                                    score_pct,
                                    epoch,
                                });
                            }
                        }
                    }
                    SttJob::StandbyPeek { clip, epoch } => {
                        peek_cancel_t.store(false, Ordering::SeqCst);
                        if epoch == wake_epoch_t.load(Ordering::SeqCst) && stt_hi_rx.is_empty()
                            && let Ok(raw) =
                                engine.transcribe_cancellable(&clip, Some(&peek_cancel_t))
                            && !peek_cancel_t.load(Ordering::SeqCst)
                            && epoch == wake_epoch_t.load(Ordering::SeqCst)
                            && stt_hi_rx.is_empty()
                        {
                            let text = raw.trim();
                            if !text.is_empty() {
                                let _ = stt_res_tx.send(SttResult::StandbyPeek {
                                    text: text.to_owned(),
                                    epoch,
                                });
                            }
                        }
                    }
                    SttJob::BargeInPeek { clip, epoch } => {
                        peek_cancel_t.store(false, Ordering::SeqCst);
                        if epoch == wake_epoch_t.load(Ordering::SeqCst) && stt_hi_rx.is_empty()
                            && let Ok(raw) =
                                engine.transcribe_cancellable(&clip, Some(&peek_cancel_t))
                            && !peek_cancel_t.load(Ordering::SeqCst)
                            && epoch == wake_epoch_t.load(Ordering::SeqCst)
                            && stt_hi_rx.is_empty()
                        {
                            let text = raw.trim();
                            if !text.is_empty() {
                                let _ = stt_res_tx.send(SttResult::BargeInPeek {
                                    text: text.to_owned(),
                                    epoch,
                                });
                            }
                        }
                    }
                    SttJob::ListenPeek { clip, epoch } => {
                        peek_cancel_t.store(false, Ordering::SeqCst);
                        if epoch == wake_epoch_t.load(Ordering::SeqCst) && stt_hi_rx.is_empty()
                            && let Ok(raw) =
                                engine.transcribe_cancellable(&clip, Some(&peek_cancel_t))
                            && !peek_cancel_t.load(Ordering::SeqCst)
                            && epoch == wake_epoch_t.load(Ordering::SeqCst)
                            && stt_hi_rx.is_empty()
                        {
                            let text = raw.trim();
                            if !text.is_empty() {
                                let _ = stt_res_tx.send(SttResult::ListenPeek {
                                    text: text.to_owned(),
                                    epoch,
                                });
                            }
                        }
                    }
                    SttJob::StandbyFinal {
                        audio,
                        already_woke_visually,
                        epoch,
                    } => {
                        final_cancel_t.store(false, Ordering::SeqCst);
                        if epoch == wake_epoch_t.load(Ordering::SeqCst) {
                            if let Ok(raw) =
                                engine.transcribe_cancellable(&audio, Some(&final_cancel_t))
                                && !final_cancel_t.load(Ordering::SeqCst)
                                && epoch == wake_epoch_t.load(Ordering::SeqCst)
                            {
                                let text = raw.trim();
                                if !text.is_empty() || already_woke_visually {
                                    let _ = stt_res_tx.send(SttResult::StandbyFinal {
                                        text: text.to_owned(),
                                        already_woke_visually,
                                        epoch,
                                    });
                                }
                            } else if already_woke_visually
                                && epoch == wake_epoch_t.load(Ordering::SeqCst)
                            {
                                let _ = stt_res_tx.send(SttResult::StandbyFinal {
                                    text: String::new(),
                                    already_woke_visually,
                                    epoch,
                                });
                            }
                        }
                    }
                    SttJob::BargeInFinal { audio, epoch } => {
                        final_cancel_t.store(false, Ordering::SeqCst);
                        if epoch == wake_epoch_t.load(Ordering::SeqCst)
                            && let Ok(raw) =
                                engine.transcribe_cancellable(&audio, Some(&final_cancel_t))
                            && !final_cancel_t.load(Ordering::SeqCst)
                            && epoch == wake_epoch_t.load(Ordering::SeqCst)
                        {
                            let text = raw.trim();
                            if !text.is_empty() {
                                let _ = stt_res_tx.send(SttResult::BargeInFinal {
                                    text: text.to_owned(),
                                    epoch,
                                });
                            }
                        }
                    }
                    SttJob::ListenUtterance {
                        audio,
                        was_awaiting_wake_prompt,
                        epoch,
                    } => {
                        final_cancel_t.store(false, Ordering::SeqCst);
                        if epoch == wake_epoch_t.load(Ordering::SeqCst) {
                            let text = engine
                                .transcribe_cancellable(&audio, Some(&final_cancel_t))
                                .map_err(|err| format!("{err:#}"));
                            if !final_cancel_t.load(Ordering::SeqCst)
                                && epoch == wake_epoch_t.load(Ordering::SeqCst)
                            {
                                let _ = stt_res_tx.send(SttResult::ListenUtterance {
                                    text,
                                    was_awaiting_wake_prompt,
                                    epoch,
                                });
                            }
                        }
                    }
                }
                stt_busy_t.store(false, Ordering::Release);
            }
        });

    let mut wake_detector = if settings.wake_word.enabled
        && paths.mel_onnx.is_file()
        && paths.embedding_onnx.is_file()
        && paths.primary_wake_onnx.is_file()
    {
        let alias = paths
            .alias_wake_onnx
            .as_deref()
            .map(|p| (p, "Jarvis", settings.wake_word.jarvis_alias_threshold));
        match WakeWordDetector::load_with_alias(
            &paths.mel_onnx,
            &paths.embedding_onnx,
            &paths.primary_wake_onnx,
            "Hey Jarvis",
            settings.wake_word.threshold,
            alias,
            settings.wake_word.cooldown_ms,
            settings.wake_word.consecutive_frames,
        ) {
            Ok(det) => {
                emit(
                    &evt_tx,
                    &wake,
                    VoiceEvent::Status("Loaded openWakeWord detector (Hey Jarvis / Jarvis).".to_owned()),
                );
                Some(det)
            }
            Err(err) => {
                emit(
                    &evt_tx,
                    &wake,
                    VoiceEvent::Warning(format!("Wake-word load failed: {err:#}")),
                );
                None
            }
        }
    } else {
        if settings.wake_word.enabled {
            emit(
                &evt_tx,
                &wake,
                VoiceEvent::Warning(format!(
                    "openWakeWord models missing near {}; wake word inactive.",
                    paths.primary_wake_onnx.display()
                )),
            );
        }
        None
    };

    let mut vad = VadDetector::load(&paths.vad_onnx);
    let vad_cfg = settings.effective_vad();
    let wake_prompt_grace =
        Duration::from_millis(settings.wake_word.prompt_delay_ms.clamp(200, 1500));
    let mut standby_vad_cfg = vad_cfg.clone();
    standby_vad_cfg.silence_ms = vad_cfg.silence_ms.min(350);
    standby_vad_cfg.min_speech_ms = vad_cfg.min_speech_ms.min(180);
    standby_vad_cfg.pre_roll_ms = vad_cfg.pre_roll_ms.max(300);
    standby_vad_cfg.max_utterance_secs = vad_cfg.max_utterance_secs.min(12);
    standby_vad_cfg.initial_wait_ms = 60_000;
    let mut barge_in_vad_cfg = vad_cfg.clone();
    barge_in_vad_cfg.speech_threshold = vad_cfg.speech_threshold.max(0.58);
    barge_in_vad_cfg.silence_ms = 280;
    barge_in_vad_cfg.min_speech_ms = 160;
    barge_in_vad_cfg.pre_roll_ms = 250;
    barge_in_vad_cfg.max_utterance_secs = 3;
    barge_in_vad_cfg.initial_wait_ms = 60_000;
    let mut recorder = UtteranceRecorder::new(&vad_cfg);
    let mut standby_recorder = UtteranceRecorder::new(&standby_vad_cfg);
    let mut barge_in_recorder = UtteranceRecorder::new(&barge_in_vad_cfg);
    let standby_pre_roll_samples = ((standby_vad_cfg.pre_roll_ms as usize) * 16).max(VAD_CHUNK_SAMPLES);
    let listen_pre_roll_samples = ((vad_cfg.pre_roll_ms as usize) * 16).max(VAD_CHUNK_SAMPLES);
    let barge_in_pre_roll_samples =
        ((barge_in_vad_cfg.pre_roll_ms as usize) * 16).max(VAD_CHUNK_SAMPLES);
    let mut standby_peeks_done: u8 = 0;
    let mut standby_visual_wake_emitted = false;
    let mut last_listen_peek_len: usize = 0;
    let mut paused_mode = false;
    let mut barge_in_peeks_done: u8 = 0;
    let mut wake_prompt = WakePromptController::new();
    let mut last_wake_at: Option<Instant> = None;
    let mut last_soft_verify_at: Option<Instant> = None;
    let mut soft_verify_armed = true;
    let mut soft_candidate_absent_since: Option<Instant> = None;
    let wake_cooldown = Duration::from_millis(settings.wake_word.cooldown_ms);
    let mut goodbye_threshold = settings.wake_word.goodbye_threshold;
    let mut hud_active = false;
    let min_speech_samples = ((vad_cfg.min_speech_ms as usize) * 16).max(VAD_CHUNK_SAMPLES);

    let (mic_tx, mut mic_rx) = tokio::sync::mpsc::channel::<Vec<f32>>(
        crate::audio::capture::AUDIO_CHANNEL_DEPTH,
    );
    let (recycle_tx, recycle_rx) = crossbeam_channel::bounded::<Vec<f32>>(16);
    for _ in 0..8 {
        let _ = recycle_tx.try_send(Vec::with_capacity(1024));
    }
    let mut capture = match AudioCapture::start(
        settings.audio.input_device.as_deref(),
        mic_tx,
        recycle_rx.clone(),
        Arc::clone(&muted),
        Arc::clone(&input_level),
    ) {
        Ok((cap, device_name)) => {
            emit(
                &evt_tx,
                &wake,
                VoiceEvent::Status(format!("Listening on microphone `{device_name}`.")),
            );
            Some(cap)
        }
        Err(err) => {
            emit(
                &evt_tx,
                &wake,
                VoiceEvent::Warning(format!("Microphone unavailable: {err:#}")),
            );
            None
        }
    };
    let mut last_mic_err_reported = capture.is_none();
    let mut last_capture_retry = Instant::now();
    let default_input_dirty = Arc::new(AtomicBool::new(false));
    let default_output_dirty = Arc::new(AtomicBool::new(false));
    let endpoint_dirty = Arc::new(AtomicBool::new(false));
    let mut last_device_change_at: Option<Instant> = None;
    let mut _device_watcher = if settings.audio.auto_switch_devices {
        let in_dirty = Arc::clone(&default_input_dirty);
        let out_dirty = Arc::clone(&default_output_dirty);
        let ep_dirty = Arc::clone(&endpoint_dirty);
        crate::audio::device_watch::AudioDeviceWatcher::start(move |kind| {
            use crate::audio::device_watch::AudioDeviceChangeKind;
            match kind {
                AudioDeviceChangeKind::DefaultInput => in_dirty.store(true, Ordering::Release),
                AudioDeviceChangeKind::DefaultOutput => out_dirty.store(true, Ordering::Release),
                AudioDeviceChangeKind::EndpointChanged => ep_dirty.store(true, Ordering::Release),
            }
        })
    } else {
        None
    };

    let mut aec = EchoCanceller::new();
    let mut echo_reader = EchoReferenceReader::new(echo_rx);
    let mut echo_buf = Vec::<f32>::new();
    let mut wake_buf = VecDeque::<f32>::with_capacity(CHUNK_SAMPLES * 2);
    let mut vad_buf = VecDeque::<f32>::with_capacity(VAD_CHUNK_SAMPLES * 2);
    let mut barge_in_vad_buf = VecDeque::<f32>::with_capacity(VAD_CHUNK_SAMPLES * 2);
    let mut recent_audio = VecDeque::<f32>::with_capacity(24_000);
    let mut wake_chunk = [0.0f32; CHUNK_SAMPLES];
    let mut vad_chunk = [0.0f32; VAD_CHUNK_SAMPLES];

    let mut state = ListenState::Standby;
    let mut last_listening_emitted = false;
    let mut last_speaking = false;
    let mut arm_follow_up_after_speech = false;
    let mut follow_up_enabled = settings.follow_up_enabled;
    let mut follow_up_deadline: Option<Instant> = None;

    emit(
        &evt_tx,
        &wake,
        VoiceEvent::Status("JARVIS standby: say \"Hey Jarvis\" or \"Jarvis\".".to_owned()),
    );

    loop {
        while let Ok(res) = stt_res_rx.try_recv() {
            let cur_speaking = last_speaking || player.is_speaking.load(Ordering::Acquire);
            match res {
                SttResult::SoftVerify {
                    text,
                    label,
                    score_pct,
                    epoch,
                } => {
                    if epoch != wake_epoch.load(Ordering::Acquire)
                        || state != ListenState::Standby
                        || cur_speaking
                    {
                        continue;
                    }
                    let text = text.trim();
                    if is_standby_sleep_phrase_with_threshold(text, goodbye_threshold) {
                        wake_epoch.fetch_add(1, Ordering::SeqCst);
                        peek_cancel.store(true, Ordering::SeqCst);
                        if let Some(det) = wake_detector.as_mut() {
                            det.reset();
                        }
                        wake_buf.clear();
                        vad_buf.clear();
                        standby_recorder.reset();
                        standby_peeks_done = 0;
                        standby_visual_wake_emitted = false;
                        recorder.reset();
                        wake_prompt.cancel();
                        emit(&evt_tx, &wake, VoiceEvent::Sleep(text.to_owned()));
                        continue;
                    }
                    if let Some(wake_match) = match_wake_phrase(text)
                        && !matches!(
                            &wake_match,
                            WakePhraseMatch::WakeWithCommand(cmd) if is_interrupt_sleep_phrase_with_threshold(cmd, goodbye_threshold)
                        )
                    {
                        wake_epoch.fetch_add(1, Ordering::SeqCst);
                        peek_cancel.store(true, Ordering::SeqCst);
                        let now = Instant::now();
                        last_wake_at = Some(now);
                        if let Some(det) = wake_detector.as_mut() {
                            det.mark_triggered();
                        }
                        let prior_audio = standby_recorder
                            .is_recording()
                            .then(|| standby_recorder.current_audio().to_vec());
                        standby_recorder.reset();
                        standby_peeks_done = 0;
                        standby_visual_wake_emitted = false;
                        arm_follow_up_after_speech = false;
                        if let Some(prior) = prior_audio {
                            // User is still talking after "Hey Jarvis"; carry the buffered
                            // audio and warm Silero VAD state straight into Listening so no
                            // opening syllables are clipped.
                            wake_prompt.arm_awaiting_transcript();
                            emit(&evt_tx, &wake, VoiceEvent::Wake { label, score_pct });
                            set_listen_state(
                                &mut state,
                                &mut last_listening_emitted,
                                &listening_flag,
                                ListenState::Listening,
                                &evt_tx,
                                &wake,
                            );
                            recorder.reset();
                            recorder.set_initial_wait_ms(vad_cfg.initial_wait_ms);
                            recorder.seed_from_ongoing(&prior);
                            last_listen_peek_len = prior.len();
                            follow_up_deadline =
                                Some(now + Duration::from_millis(vad_cfg.initial_wait_ms));
                        } else {
                            vad_buf.clear();
                            vad.reset_state();
                            if let WakePhraseMatch::WakeWithCommand(cmd) = wake_match
                                && !cmd.trim().is_empty()
                            {
                                emit(&evt_tx, &wake, VoiceEvent::Wake { label, score_pct });
                                emit(&evt_tx, &wake, VoiceEvent::Utterance(cmd));
                            } else {
                                wake_prompt.arm_grace(now, wake_prompt_grace);
                                emit(&evt_tx, &wake, VoiceEvent::Wake { label, score_pct });
                                set_listen_state(
                                    &mut state,
                                    &mut last_listening_emitted,
                                    &listening_flag,
                                    ListenState::Listening,
                                    &evt_tx,
                                    &wake,
                                );
                                recorder.reset();
                                last_listen_peek_len = 0;
                                recorder.set_initial_wait_ms(vad_cfg.initial_wait_ms);
                                follow_up_deadline =
                                    Some(now + Duration::from_millis(vad_cfg.initial_wait_ms));
                            }
                        }
                    }
                }
                SttResult::StandbyPeek { text, epoch } => {
                    if epoch != wake_epoch.load(Ordering::Acquire)
                        || state != ListenState::Standby
                    {
                        continue;
                    }
                    let text = text.trim();
                    let sleep_hit = is_standby_sleep_phrase_with_threshold(text, goodbye_threshold)
                        || (hud_active && is_sleep_phrase_with_threshold(text, goodbye_threshold));
                    if sleep_hit {
                        wake_epoch.fetch_add(1, Ordering::SeqCst);
                        peek_cancel.store(true, Ordering::SeqCst);
                        tts_generation.fetch_add(1, Ordering::AcqRel);
                        player.stop();
                        echo_reader.clear();
                        aec.reset_history();
                        arm_follow_up_after_speech = false;
                        follow_up_deadline = None;
                        barge_in_recorder.reset();
                        barge_in_vad_buf.clear();
                        barge_in_peeks_done = 0;
                        if let Some(det) = wake_detector.as_mut() {
                            det.reset();
                        }
                        wake_buf.clear();
                        vad_buf.clear();
                        standby_recorder.reset();
                        standby_peeks_done = 0;
                        standby_visual_wake_emitted = false;
                        recorder.reset();
                        last_listen_peek_len = 0;
                        wake_prompt.cancel();
                        vad.reset_state();
                        emit(&evt_tx, &wake, VoiceEvent::Sleep(text.to_owned()));
                        continue;
                    }
                    if cur_speaking || !settings.wake_word.enabled {
                        continue;
                    }
                    let cooldown_ok = last_wake_at.is_none_or(|t| t.elapsed() >= wake_cooldown);
                    if cooldown_ok
                        && let Some(peek_match) = match_wake_phrase(text)
                    {
                        let is_sleep = matches!(
                            &peek_match,
                            WakePhraseMatch::WakeWithCommand(cmd) if is_interrupt_sleep_phrase_with_threshold(cmd, goodbye_threshold)
                        );
                        if !is_sleep && !standby_visual_wake_emitted {
                            standby_visual_wake_emitted = true;
                            emit(
                                &evt_tx,
                                &wake,
                                VoiceEvent::Wake {
                                    label: standby_wake_label(text),
                                    score_pct: 100,
                                },
                            );
                        }
                    }
                }
                SttResult::ListenPeek { text, epoch } => {
                    if epoch != wake_epoch.load(Ordering::Acquire)
                        || state != ListenState::Listening
                    {
                        continue;
                    }
                    let text = text.trim();
                    if is_sleep_phrase_with_threshold(text, goodbye_threshold) {
                        wake_epoch.fetch_add(1, Ordering::SeqCst);
                        peek_cancel.store(true, Ordering::SeqCst);
                        if let Some(det) = wake_detector.as_mut() {
                            det.reset();
                        }
                        wake_buf.clear();
                        vad_buf.clear();
                        recorder.reset();
                        last_listen_peek_len = 0;
                        wake_prompt.cancel();
                        vad.reset_state();
                        set_listen_state(
                            &mut state,
                            &mut last_listening_emitted,
                            &listening_flag,
                            ListenState::Standby,
                            &evt_tx,
                            &wake,
                        );
                        emit(&evt_tx, &wake, VoiceEvent::Sleep(text.to_owned()));
                        continue;
                    }
                    let partial_text = match match_wake_phrase(text) {
                        Some(WakePhraseMatch::WakeOnly) => String::new(),
                        Some(WakePhraseMatch::WakeWithCommand(cmd)) => cmd,
                        None => text.to_owned(),
                    };
                    if !partial_text.trim().is_empty() {
                        emit(&evt_tx, &wake, VoiceEvent::PartialUtterance(partial_text));
                    }
                }
                SttResult::StandbyFinal {
                    text,
                    already_woke_visually,
                    epoch,
                } => {
                    if epoch != wake_epoch.load(Ordering::Acquire)
                        || state != ListenState::Standby
                    {
                        if already_woke_visually && state == ListenState::Standby {
                            emit(&evt_tx, &wake, VoiceEvent::Listening(false));
                        }
                        continue;
                    }
                    let text = text.trim();
                    let wake_match = match_wake_phrase(text);
                    if paused_mode
                        && (is_resume_phrase(text)
                            || matches!(
                                &wake_match,
                                Some(WakePhraseMatch::WakeWithCommand(cmd)) if is_resume_phrase(cmd)
                            ))
                    {
                        paused_mode = false;
                        wake_epoch.fetch_add(1, Ordering::SeqCst);
                        peek_cancel.store(true, Ordering::SeqCst);
                        final_cancel.store(true, Ordering::SeqCst);
                        vad.reset_state();
                        wake_buf.clear();
                        vad_buf.clear();
                        if let Some(det) = wake_detector.as_mut() {
                            det.reset();
                        }
                        if already_woke_visually {
                            last_listening_emitted = false;
                            listening_flag.store(false, Ordering::Release);
                            emit(&evt_tx, &wake, VoiceEvent::Listening(false));
                        }
                        standby_recorder.reset();
                        standby_peeks_done = 0;
                        standby_visual_wake_emitted = false;
                        emit(&evt_tx, &wake, VoiceEvent::Resume);
                        continue;
                    }
                    let sleep_hit = is_standby_sleep_phrase_with_threshold(text, goodbye_threshold)
                        || (hud_active && is_sleep_phrase_with_threshold(text, goodbye_threshold))
                        || matches!(
                            &wake_match,
                            Some(WakePhraseMatch::WakeWithCommand(cmd)) if is_interrupt_sleep_phrase_with_threshold(cmd, goodbye_threshold)
                        );
                    if sleep_hit {
                        wake_epoch.fetch_add(1, Ordering::SeqCst);
                        peek_cancel.store(true, Ordering::SeqCst);
                        final_cancel.store(true, Ordering::SeqCst);
                        tts_generation.fetch_add(1, Ordering::AcqRel);
                        player.stop();
                        echo_reader.clear();
                        aec.reset_history();
                        arm_follow_up_after_speech = false;
                        follow_up_deadline = None;
                        barge_in_recorder.reset();
                        barge_in_vad_buf.clear();
                        barge_in_peeks_done = 0;
                        if let Some(det) = wake_detector.as_mut() {
                            det.reset();
                        }
                        wake_buf.clear();
                        vad_buf.clear();
                        standby_recorder.reset();
                        standby_peeks_done = 0;
                        standby_visual_wake_emitted = false;
                        recorder.reset();
                        vad.reset_state();
                        wake_prompt.cancel();
                        emit(&evt_tx, &wake, VoiceEvent::Sleep(text.to_owned()));
                        continue;
                    }
                    if cur_speaking || !settings.wake_word.enabled {
                        if already_woke_visually {
                            emit(&evt_tx, &wake, VoiceEvent::Listening(false));
                        }
                        continue;
                    }
                    let cooldown_ok = last_wake_at.is_none_or(|t| t.elapsed() >= wake_cooldown);
                    if !cooldown_ok || wake_match.is_none() {
                        if already_woke_visually {
                            emit(&evt_tx, &wake, VoiceEvent::Listening(false));
                        }
                        continue;
                    }
                    if let Some(wake_match) = wake_match {
                        wake_epoch.fetch_add(1, Ordering::SeqCst);
                        peek_cancel.store(true, Ordering::SeqCst);
                        final_cancel.store(true, Ordering::SeqCst);
                        let label = standby_wake_label(text);
                        let now = Instant::now();
                        last_wake_at = Some(now);
                        if let Some(det) = wake_detector.as_mut() {
                            det.reset();
                        }
                        wake_buf.clear();
                        vad_buf.clear();
                        standby_recorder.reset();
                        standby_peeks_done = 0;
                        standby_visual_wake_emitted = false;
                        barge_in_peeks_done = 0;
                        recorder.reset();
                        vad.reset_state();
                        wake_prompt.cancel();
                        match wake_match {
                            WakePhraseMatch::WakeWithCommand(cmd) => {
                                if !already_woke_visually {
                                    emit(
                                        &evt_tx,
                                        &wake,
                                        VoiceEvent::Wake {
                                            label,
                                            score_pct: 100,
                                        },
                                    );
                                }
                                if !cmd.trim().is_empty() {
                                    emit(&evt_tx, &wake, VoiceEvent::Utterance(cmd));
                                }
                            }
                            WakePhraseMatch::WakeOnly => {
                                if !already_woke_visually {
                                    emit(
                                        &evt_tx,
                                        &wake,
                                        VoiceEvent::Wake {
                                            label,
                                            score_pct: 100,
                                        },
                                    );
                                }
                                emit(&evt_tx, &wake, VoiceEvent::WakePrompt);
                                set_listen_state(
                                    &mut state,
                                    &mut last_listening_emitted,
                                    &listening_flag,
                                    ListenState::Listening,
                                    &evt_tx,
                                    &wake,
                                );
                                recorder.set_initial_wait_ms(vad_cfg.initial_wait_ms);
                                follow_up_deadline =
                                    Some(now + Duration::from_millis(vad_cfg.initial_wait_ms));
                            }
                        }
                    }
                }
                SttResult::BargeInPeek { text, epoch } => {
                    if epoch != wake_epoch.load(Ordering::Acquire)
                        || (!cur_speaking && !hud_active)
                    {
                        continue;
                    }
                    let text = text.trim();
                    let sleep_hit = is_interrupt_sleep_phrase_with_threshold(text, goodbye_threshold)
                        || (!cur_speaking
                            && hud_active
                            && is_sleep_phrase_with_threshold(text, goodbye_threshold))
                        || matches!(
                            match_wake_phrase(text),
                            Some(WakePhraseMatch::WakeWithCommand(ref cmd)) if is_interrupt_sleep_phrase_with_threshold(cmd, goodbye_threshold)
                        );
                    if sleep_hit {
                        wake_epoch.fetch_add(1, Ordering::SeqCst);
                        peek_cancel.store(true, Ordering::SeqCst);
                        final_cancel.store(true, Ordering::SeqCst);
                        if let Some(det) = wake_detector.as_mut() {
                            det.reset();
                        }
                        tts_generation.fetch_add(1, Ordering::AcqRel);
                        player.stop();
                        echo_reader.clear();
                        aec.reset_history();
                        arm_follow_up_after_speech = false;
                        follow_up_deadline = None;
                        barge_in_recorder.reset();
                        barge_in_vad_buf.clear();
                        vad.reset_state();
                        barge_in_peeks_done = 0;
                        wake_buf.clear();
                        vad_buf.clear();
                        standby_recorder.reset();
                        standby_peeks_done = 0;
                        standby_visual_wake_emitted = false;
                        recorder.reset();
                        wake_prompt.cancel();
                        set_listen_state(
                            &mut state,
                            &mut last_listening_emitted,
                            &listening_flag,
                            ListenState::Standby,
                            &evt_tx,
                            &wake,
                        );
                        emit(&evt_tx, &wake, VoiceEvent::Sleep(text.to_owned()));
                    }
                }
                SttResult::BargeInFinal { text, epoch } => {
                    if epoch != wake_epoch.load(Ordering::Acquire)
                        || (!cur_speaking && !hud_active && !paused_mode)
                    {
                        continue;
                    }
                    let text = text.trim();
                    let wake_match = match_wake_phrase(text);
                    if paused_mode
                        && (is_resume_phrase(text)
                            || matches!(
                                &wake_match,
                                Some(WakePhraseMatch::WakeWithCommand(cmd)) if is_resume_phrase(cmd)
                            ))
                    {
                        paused_mode = false;
                        wake_epoch.fetch_add(1, Ordering::SeqCst);
                        peek_cancel.store(true, Ordering::SeqCst);
                        final_cancel.store(true, Ordering::SeqCst);
                        vad.reset_state();
                        wake_buf.clear();
                        vad_buf.clear();
                        if let Some(det) = wake_detector.as_mut() {
                            det.reset();
                        }
                        barge_in_recorder.reset();
                        barge_in_vad_buf.clear();
                        barge_in_peeks_done = 0;
                        standby_recorder.reset();
                        standby_peeks_done = 0;
                        standby_visual_wake_emitted = false;
                        emit(&evt_tx, &wake, VoiceEvent::Resume);
                        continue;
                    }
                    let sleep_hit = is_interrupt_sleep_phrase_with_threshold(text, goodbye_threshold)
                        || (!cur_speaking
                            && hud_active
                            && is_sleep_phrase_with_threshold(text, goodbye_threshold))
                        || matches!(
                            &wake_match,
                            Some(WakePhraseMatch::WakeWithCommand(cmd)) if is_interrupt_sleep_phrase_with_threshold(cmd, goodbye_threshold)
                        );
                    if sleep_hit {
                        wake_epoch.fetch_add(1, Ordering::SeqCst);
                        peek_cancel.store(true, Ordering::SeqCst);
                        final_cancel.store(true, Ordering::SeqCst);
                        if let Some(det) = wake_detector.as_mut() {
                            det.reset();
                        }
                        tts_generation.fetch_add(1, Ordering::AcqRel);
                        player.stop();
                        echo_reader.clear();
                        aec.reset_history();
                        arm_follow_up_after_speech = false;
                        follow_up_deadline = None;
                        barge_in_recorder.reset();
                        barge_in_vad_buf.clear();
                        barge_in_peeks_done = 0;
                        vad.reset_state();
                        wake_buf.clear();
                        vad_buf.clear();
                        standby_recorder.reset();
                        standby_peeks_done = 0;
                        standby_visual_wake_emitted = false;
                        recorder.reset();
                        wake_prompt.cancel();
                        set_listen_state(
                            &mut state,
                            &mut last_listening_emitted,
                            &listening_flag,
                            ListenState::Standby,
                            &evt_tx,
                            &wake,
                        );
                        emit(&evt_tx, &wake, VoiceEvent::Sleep(text.to_owned()));
                        continue;
                    }
                    if !cur_speaking {
                        continue;
                    }
                    if let Some(wake_match) = wake_match {
                        wake_epoch.fetch_add(1, Ordering::SeqCst);
                        peek_cancel.store(true, Ordering::SeqCst);
                        final_cancel.store(true, Ordering::SeqCst);
                        if let Some(det) = wake_detector.as_mut() {
                            det.reset();
                        }
                        let now = Instant::now();
                        last_wake_at = Some(now);
                        tts_generation.fetch_add(1, Ordering::AcqRel);
                        player.stop();
                        echo_reader.clear();
                        aec.reset_history();
                        arm_follow_up_after_speech = false;
                        follow_up_deadline = None;
                        barge_in_recorder.reset();
                        barge_in_vad_buf.clear();
                        barge_in_peeks_done = 0;
                        vad.reset_state();
                        wake_buf.clear();
                        vad_buf.clear();
                        standby_recorder.reset();
                        standby_peeks_done = 0;
                        standby_visual_wake_emitted = false;
                        recorder.reset();
                        wake_prompt.cancel();
                        last_speaking = false;
                        emit(&evt_tx, &wake, VoiceEvent::Speaking(false));
                        emit(
                            &evt_tx,
                            &wake,
                            VoiceEvent::BargeIn {
                                label: standby_wake_label(text),
                            },
                        );
                        match wake_match {
                            WakePhraseMatch::WakeWithCommand(cmd) if !cmd.trim().is_empty() => {
                                set_listen_state(
                                    &mut state,
                                    &mut last_listening_emitted,
                                    &listening_flag,
                                    ListenState::Standby,
                                    &evt_tx,
                                    &wake,
                                );
                                emit(&evt_tx, &wake, VoiceEvent::Utterance(cmd));
                            }
                            _ => {
                                set_listen_state(
                                    &mut state,
                                    &mut last_listening_emitted,
                                    &listening_flag,
                                    ListenState::Listening,
                                    &evt_tx,
                                    &wake,
                                );
                                recorder.set_initial_wait_ms(vad_cfg.initial_wait_ms);
                                follow_up_deadline =
                                    Some(now + Duration::from_millis(vad_cfg.initial_wait_ms));
                            }
                        }
                    }
                }
                SttResult::ListenUtterance {
                    text,
                    was_awaiting_wake_prompt,
                    epoch,
                } => {
                    if epoch != wake_epoch.load(Ordering::Acquire) {
                        continue;
                    }
                    match text {
                        Ok(raw) => {
                            let text = raw.trim();
                            let mut re_prompt = |state: &mut ListenState,
                                             last_listening_emitted: &mut bool,
                                             recorder: &mut UtteranceRecorder,
                                             follow_up_deadline: &mut Option<Instant>| {
                                set_listen_state(
                                    state,
                                    last_listening_emitted,
                                    &listening_flag,
                                    ListenState::Listening,
                                    &evt_tx,
                                    &wake,
                                );
                                recorder.reset();
                                recorder.set_initial_wait_ms(vad_cfg.initial_wait_ms);
                                vad.reset_state();
                                vad_buf.clear();
                                last_listen_peek_len = 0;
                                *follow_up_deadline = Some(
                                    Instant::now()
                                        + Duration::from_millis(vad_cfg.initial_wait_ms),
                                );
                                emit(&evt_tx, &wake, VoiceEvent::WakePrompt);
                            };
                            if text.is_empty() {
                                if was_awaiting_wake_prompt {
                                    re_prompt(
                                        &mut state,
                                        &mut last_listening_emitted,
                                        &mut recorder,
                                        &mut follow_up_deadline,
                                    );
                                }
                                continue;
                            }
                            let cleaned = match match_wake_phrase(text) {
                                Some(WakePhraseMatch::WakeOnly) => {
                                    if was_awaiting_wake_prompt {
                                        re_prompt(
                                            &mut state,
                                            &mut last_listening_emitted,
                                            &mut recorder,
                                            &mut follow_up_deadline,
                                        );
                                    }
                                    continue;
                                }
                                Some(WakePhraseMatch::WakeWithCommand(cmd)) => cmd,
                                None => text.to_owned(),
                            };
                            if paused_mode
                                && (is_resume_phrase(text) || is_resume_phrase(&cleaned))
                            {
                                paused_mode = false;
                                wake_prompt.cancel();
                                emit(&evt_tx, &wake, VoiceEvent::Resume);
                                continue;
                            }
                            if is_sleep_phrase_with_threshold(text, goodbye_threshold)
                                || is_sleep_phrase_with_threshold(&cleaned, goodbye_threshold)
                            {
                                wake_prompt.cancel();
                                emit(&evt_tx, &wake, VoiceEvent::Sleep(text.to_owned()));
                                continue;
                            }
                            if !cleaned.trim().is_empty() {
                                emit(&evt_tx, &wake, VoiceEvent::Utterance(cleaned));
                            } else if was_awaiting_wake_prompt {
                                re_prompt(
                                    &mut state,
                                    &mut last_listening_emitted,
                                    &mut recorder,
                                    &mut follow_up_deadline,
                                );
                            }
                        }
                        Err(err) => emit(
                            &evt_tx,
                            &wake,
                            VoiceEvent::Warning(format!("STT failed: {err}")),
                        ),
                    }
                }
            }
        }

        let mut should_shutdown = false;
        loop {
            let cmd = match cmd_rx.try_recv() {
                Ok(cmd) => cmd,
                Err(crossbeam_channel::TryRecvError::Empty) => break,
                Err(crossbeam_channel::TryRecvError::Disconnected) => {
                    should_shutdown = true;
                    break;
                }
            };
            match cmd {
                VoiceCommand::Shutdown => {
                    should_shutdown = true;
                    break;
                }
                VoiceCommand::StopSpeaking => {
                    wake_epoch.fetch_add(1, Ordering::SeqCst);
                    peek_cancel.store(true, Ordering::SeqCst);
                    final_cancel.store(true, Ordering::SeqCst);
                    player.stop();
                    echo_reader.clear();
                    aec.reset_history();
                    arm_follow_up_after_speech = false;
                    if state != ListenState::Listening {
                        wake_prompt.cancel();
                    }
                    standby_recorder.reset();
                    standby_peeks_done = 0;
                    standby_visual_wake_emitted = false;
                }
                VoiceCommand::GoToStandby => {
                    wake_epoch.fetch_add(1, Ordering::SeqCst);
                    peek_cancel.store(true, Ordering::SeqCst);
                    final_cancel.store(true, Ordering::SeqCst);
                    player.stop();
                    echo_reader.clear();
                    aec.reset_history();
                    arm_follow_up_after_speech = false;
                    follow_up_deadline = None;
                    wake_prompt.cancel();
                    standby_recorder.reset();
                    standby_peeks_done = 0;
                    standby_visual_wake_emitted = false;
                    barge_in_recorder.reset();
                    barge_in_vad_buf.clear();
                    barge_in_peeks_done = 0;
                    recorder.reset();
                    vad.reset_state();
                    vad_buf.clear();
                    wake_buf.clear();
                    recent_audio.clear();
                    if let Some(det) = wake_detector.as_mut() {
                        det.reset();
                    }
                    set_listen_state(
                        &mut state,
                        &mut last_listening_emitted,
                        &listening_flag,
                        ListenState::Standby,
                        &evt_tx,
                        &wake,
                    );
                }
                VoiceCommand::CancelListening => {
                    wake_epoch.fetch_add(1, Ordering::SeqCst);
                    peek_cancel.store(true, Ordering::SeqCst);
                    final_cancel.store(true, Ordering::SeqCst);
                    arm_follow_up_after_speech = false;
                    follow_up_deadline = None;
                    wake_prompt.cancel();
                    standby_recorder.reset();
                    standby_peeks_done = 0;
                    standby_visual_wake_emitted = false;
                    recorder.reset();
                    vad.reset_state();
                    vad_buf.clear();
                    wake_buf.clear();
                    if let Some(det) = wake_detector.as_mut() {
                        det.reset();
                    }
                    set_listen_state(
                        &mut state,
                        &mut last_listening_emitted,
                        &listening_flag,
                        ListenState::Standby,
                        &evt_tx,
                        &wake,
                    );
                }
                VoiceCommand::SetFollowUp(enabled) => {
                    follow_up_enabled = enabled;
                }
                VoiceCommand::SetGoodbyeThreshold(threshold) => {
                    goodbye_threshold = threshold;
                }
                VoiceCommand::SetPaused(paused) => {
                    paused_mode = paused;
                }
                VoiceCommand::SetHudActive(active) => {
                    hud_active = active;
                }
                VoiceCommand::TurnFinished { expect_reply } => {
                    wake_prompt.cancel();
                    standby_recorder.reset();
                    standby_peeks_done = 0;
                    standby_visual_wake_emitted = false;
                    if expect_reply || follow_up_enabled {
                        let pending_same_gen = tts_pending.load(Ordering::Acquire) > 0
                            && tts_active_gen.load(Ordering::Acquire)
                                == tts_generation.load(Ordering::Acquire);
                        let tts_active = player.is_speaking.load(Ordering::Acquire)
                            || pending_same_gen;
                        if settings.tts.enabled && tts_active {
                            arm_follow_up_after_speech = true;
                        } else {
                            // No active or queued TTS playback to trigger the after-speech edge.
                            set_listen_state(
                                &mut state,
                                &mut last_listening_emitted,
                                &listening_flag,
                                ListenState::Listening,
                                &evt_tx,
                                &wake,
                            );
                            recorder.reset();
                            recorder.set_initial_wait_ms(vad_cfg.follow_up_wait_ms);
                            vad.reset_state();
                            follow_up_deadline = Some(
                                Instant::now() + Duration::from_millis(vad_cfg.follow_up_wait_ms),
                            );
                            arm_follow_up_after_speech = false;
                        }
                    }
                }
                VoiceCommand::ListenNow { timeout_ms } => {
                    wake_epoch.fetch_add(1, Ordering::SeqCst);
                    peek_cancel.store(true, Ordering::SeqCst);
                    final_cancel.store(true, Ordering::SeqCst);
                    wake_prompt.cancel();
                    standby_recorder.reset();
                    standby_peeks_done = 0;
                    standby_visual_wake_emitted = false;
                    wake_buf.clear();
                    if let Some(det) = wake_detector.as_mut() {
                        det.reset();
                    }
                    set_listen_state(
                        &mut state,
                        &mut last_listening_emitted,
                        &listening_flag,
                        ListenState::Listening,
                        &evt_tx,
                        &wake,
                    );
                    recorder.reset();
                    recorder.set_initial_wait_ms(timeout_ms);
                    vad.reset_state();
                    follow_up_deadline = Some(Instant::now() + Duration::from_millis(timeout_ms));
                    arm_follow_up_after_speech = false;
                }
                VoiceCommand::SetMuted(is_muted) => {
                    muted.store(is_muted, Ordering::Release);
                    if is_muted {
                        wake_epoch.fetch_add(1, Ordering::SeqCst);
                        peek_cancel.store(true, Ordering::SeqCst);
                        final_cancel.store(true, Ordering::SeqCst);
                        wake_prompt.cancel();
                        standby_recorder.reset();
                        standby_peeks_done = 0;
                        standby_visual_wake_emitted = false;
                        wake_buf.clear();
                        vad_buf.clear();
                        barge_in_vad_buf.clear();
                        recent_audio.clear();
                        echo_reader.clear();
                        aec.reset_history();
                        if let Some(det) = wake_detector.as_mut() {
                            det.reset();
                        }
                        follow_up_deadline = None;
                        set_listen_state(
                            &mut state,
                            &mut last_listening_emitted,
                            &listening_flag,
                            ListenState::Standby,
                            &evt_tx,
                            &wake,
                        );
                        recorder.reset();
                        vad.reset_state();
                        arm_follow_up_after_speech = false;
                    } else {
                        echo_reader.clear();
                        aec.reset_history();
                    }
                }
                VoiceCommand::Speak(_)
                | VoiceCommand::SetVoice(_)
                | VoiceCommand::SetTtsSpeed(_)
                | VoiceCommand::SetTtsVolume(_)
                | VoiceCommand::PlayChime(_) => {}
            }
        }
        if should_shutdown {
            wake_epoch.fetch_add(1, Ordering::SeqCst);
            let _ = stt_hi_tx.send(SttJob::Shutdown);
            peek_cancel.store(true, Ordering::SeqCst);
            final_cancel.store(true, Ordering::SeqCst);
            if let Ok(h) = stt_thread {
                let _ = h.join();
            }
            return;
        }

        if default_input_dirty.load(Ordering::Acquire)
            || default_output_dirty.load(Ordering::Acquire)
            || endpoint_dirty.load(Ordering::Acquire)
        {
            let now = Instant::now();
            if last_device_change_at.is_none() {
                last_device_change_at = Some(now);
            }
            if last_device_change_at
                .is_some_and(|t| now.duration_since(t) >= Duration::from_millis(300))
            {
                last_device_change_at = None;
                let def_in = default_input_dirty.swap(false, Ordering::AcqRel);
                let def_out = default_output_dirty.swap(false, Ordering::AcqRel);
                let ep_changed = endpoint_dirty.swap(false, Ordering::AcqRel);

                let reload_out = (def_out && settings.audio.output_device.is_none())
                    || (ep_changed
                        && settings.audio.output_device.is_some()
                        && player.device_sample_rate().is_none());
                let reload_in = (def_in && settings.audio.input_device.is_none())
                    || (ep_changed
                        && settings.audio.input_device.is_some()
                        && capture.is_none());

                if reload_out {
                    player.reload_device(settings.audio.output_device.clone());
                    aec.reset();
                    echo_reader.clear();
                }
                if reload_in {
                    drop(capture.take());
                    aec.reset();
                    echo_reader.clear();
                    last_capture_retry = now.checked_sub(Duration::from_secs(2)).unwrap_or(now);
                }
            }
        }

        let playback_active = player.is_speaking.load(Ordering::Acquire);
        let pending_same_gen = tts_pending.load(Ordering::Acquire) > 0
            && tts_active_gen.load(Ordering::Acquire) == tts_generation.load(Ordering::Acquire);
        let is_speaking = playback_active || (last_speaking && pending_same_gen);
        if is_speaking != last_speaking {
            last_speaking = is_speaking;
            barge_in_recorder.reset();
            barge_in_vad_buf.clear();
            vad.reset_state();
            barge_in_peeks_done = 0;
            emit(&evt_tx, &wake, VoiceEvent::Speaking(is_speaking));
            if is_speaking {
                wake_prompt.cancel();
                standby_recorder.reset();
                standby_peeks_done = 0;
                standby_visual_wake_emitted = false;
            } else {
                let should_listen =
                    !pending_same_gen && (arm_follow_up_after_speech || state == ListenState::Listening);
                if should_listen {
                    arm_follow_up_after_speech = false;
                    // The UI moved to Speaking while audio played; force a fresh
                    // Listening notification now that playback has finished.
                    last_listening_emitted = false;
                    set_listen_state(
                        &mut state,
                        &mut last_listening_emitted,
                        &listening_flag,
                        ListenState::Listening,
                        &evt_tx,
                        &wake,
                    );
                    recorder.reset();
                    recorder.set_initial_wait_ms(vad_cfg.follow_up_wait_ms);
                    vad.reset_state();
                    follow_up_deadline =
                        Some(Instant::now() + Duration::from_millis(vad_cfg.follow_up_wait_ms));
                }
            }
        }
        if arm_follow_up_after_speech && !is_speaking && !pending_same_gen {
            arm_follow_up_after_speech = false;
            last_listening_emitted = false;
            set_listen_state(
                &mut state,
                &mut last_listening_emitted,
                &listening_flag,
                ListenState::Listening,
                &evt_tx,
                &wake,
            );
            recorder.reset();
            recorder.set_initial_wait_ms(vad_cfg.follow_up_wait_ms);
            vad.reset_state();
            follow_up_deadline =
                Some(Instant::now() + Duration::from_millis(vad_cfg.follow_up_wait_ms));
        }

        if !is_speaking && state == ListenState::Listening {
            if wake_prompt.poll_grace_expired(Instant::now(), recorder.is_recording()) {
                emit(&evt_tx, &wake, VoiceEvent::WakePrompt);
                recorder.reset_wait_timer();
                follow_up_deadline =
                    Some(Instant::now() + Duration::from_millis(vad_cfg.initial_wait_ms));
            }
            if !recorder.is_recording()
                && follow_up_deadline.is_some_and(|deadline| Instant::now() >= deadline)
            {
                wake_prompt.cancel();
                set_listen_state(
                    &mut state,
                    &mut last_listening_emitted,
                    &listening_flag,
                    ListenState::Standby,
                    &evt_tx,
                    &wake,
                );
                follow_up_deadline = None;
                recorder.reset();
                vad.reset_state();
            }
        }

        let needs_capture_retry = capture.is_none()
            || capture.as_ref().is_some_and(AudioCapture::had_error);
        if needs_capture_retry && last_capture_retry.elapsed() >= Duration::from_secs(2) {
            last_capture_retry = Instant::now();
            drop(capture.take());
            let (new_mic_tx, new_mic_rx) = tokio::sync::mpsc::channel::<Vec<f32>>(
                crate::audio::capture::AUDIO_CHANNEL_DEPTH,
            );
            mic_rx = new_mic_rx;
            match AudioCapture::start(
                settings.audio.input_device.as_deref(),
                new_mic_tx,
                recycle_rx.clone(),
                Arc::clone(&muted),
                Arc::clone(&input_level),
            ) {
                Ok((cap, device_name)) => {
                    capture = Some(cap);
                    last_mic_err_reported = false;
                    emit(
                        &evt_tx,
                        &wake,
                        VoiceEvent::Status(format!("Reconnected microphone `{device_name}`.")),
                    );
                }
                Err(err) => {
                    if !last_mic_err_reported {
                        last_mic_err_reported = true;
                        emit(
                            &evt_tx,
                            &wake,
                            VoiceEvent::Warning(format!("Microphone reconnect failed: {err:#}")),
                        );
                    }
                }
            }
        }

        let mut samples = match mic_rx.try_recv() {
            Ok(chunk) => chunk,
            Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                thread::sleep(Duration::from_millis(8));
                continue;
            }
            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                // Keep the audio loop alive if mic capture is absent/disconnected so we
                // continue handling VoiceCommands, TTS speaking events, and retry every 2s.
                thread::sleep(Duration::from_millis(8));
                continue;
            }
        };

        if muted.load(Ordering::Acquire) || samples.is_empty() {
            let _ = recycle_tx.try_send(samples);
            continue;
        }

        echo_reader.fill(&mut echo_buf, samples.len(), is_speaking);
        aec.process_in_place(&mut samples, &echo_buf);
        let new_len = recent_audio.len() + samples.len();
        if new_len > 24_000 {
            recent_audio.drain(..new_len - 24_000);
        }
        recent_audio.extend(samples.iter().copied());

        let mut woke_this_iteration = false;
        let mut skip_samples_for_listen = false;
        // Disable openWakeWord while actively listening for a command (when not speaking)
        // so mentioning "Jarvis" mid-utterance never wipes the in-progress recording.
        let run_wake_detector = wake_detector.is_some()
            && (state == ListenState::Standby || is_speaking);
        if run_wake_detector {
            wake_buf.extend(samples.iter().copied());
        } else if !wake_buf.is_empty() {
            wake_buf.clear();
        }
        while run_wake_detector && wake_buf.len() >= CHUNK_SAMPLES {
            for (dst, src) in wake_chunk.iter_mut().zip(wake_buf.drain(..CHUNK_SAMPLES)) {
                *dst = src;
            }
            let Some(detector) = wake_detector.as_mut() else {
                continue;
            };
            let result = if is_speaking {
                detector.process_samples_barge_in(&wake_chunk)
            } else {
                detector.process_samples(&wake_chunk)
            };
            if let Ok(Some(event)) = result {
                wake_epoch.fetch_add(1, Ordering::SeqCst);
                peek_cancel.store(true, Ordering::SeqCst);
                final_cancel.store(true, Ordering::SeqCst);
                let score_pct = (event.score.clamp(0.0, 1.0) * 100.0).round() as u8;
                let now = Instant::now();
                last_wake_at = Some(now);
                let prior_audio = (!is_speaking && standby_recorder.is_recording())
                    .then(|| standby_recorder.current_audio().to_vec());
                standby_recorder.reset();
                standby_peeks_done = 0;
                standby_visual_wake_emitted = false;
                if is_speaking {
                    wake_prompt.arm_grace(now, wake_prompt_grace);
                    vad_buf.clear();
                    tts_generation.fetch_add(1, Ordering::AcqRel);
                    player.stop();
                    last_speaking = false;
                    emit(&evt_tx, &wake, VoiceEvent::Speaking(false));
                    echo_reader.clear();
                    aec.reset_history();
                    wake_buf.clear();
                    emit(
                        &evt_tx,
                        &wake,
                        VoiceEvent::BargeIn {
                            label: event.label.clone(),
                        },
                    );
                    set_listen_state(
                        &mut state,
                        &mut last_listening_emitted,
                        &listening_flag,
                        ListenState::Listening,
                        &evt_tx,
                        &wake,
                    );
                    recorder.reset();
                    last_listen_peek_len = 0;
                    recorder.set_initial_wait_ms(vad_cfg.initial_wait_ms);
                    vad.reset_state();
                    skip_samples_for_listen = true;
                } else {
                    // Visual-only wake: do not play a chime here so we never flip
                    // `player.is_speaking` or interrupt the user's speech mid-sentence.
                    emit(
                        &evt_tx,
                        &wake,
                        VoiceEvent::Wake {
                            label: event.label.clone(),
                            score_pct,
                        },
                    );
                    set_listen_state(
                        &mut state,
                        &mut last_listening_emitted,
                        &listening_flag,
                        ListenState::Listening,
                        &evt_tx,
                        &wake,
                    );
                    recorder.reset();
                    recorder.set_initial_wait_ms(vad_cfg.initial_wait_ms);
                    if let Some(prior) = prior_audio {
                        // Carry ongoing standby speech and warm Silero VAD state straight
                        // into Listening so immediate post-wake commands never clip.
                        recorder.seed_from_ongoing(&prior);
                        last_listen_peek_len = prior.len();
                        wake_prompt.arm_awaiting_transcript();
                    } else {
                        let pre_len = recent_audio.len().saturating_sub(samples.len());
                        let start = pre_len.saturating_sub(listen_pre_roll_samples);
                        let tail: Vec<f32> = recent_audio
                            .iter()
                            .skip(start)
                            .take(pre_len.saturating_sub(start))
                            .copied()
                            .collect();
                        recorder.seed_pre_roll(&tail);
                        last_listen_peek_len = 0;
                        wake_prompt.arm_grace(now, wake_prompt_grace);
                    }
                }
                follow_up_deadline =
                    Some(now + Duration::from_millis(vad_cfg.initial_wait_ms));
                arm_follow_up_after_speech = false;
                woke_this_iteration = true;
                break;
            }
        }
        if skip_samples_for_listen {
            let _ = recycle_tx.try_send(samples);
            continue;
        }
        if is_speaking {
            // Listen for "goodbye" / stop / wake-word barge-in on the background STT thread.
            if stt_ready.load(Ordering::Acquire) {
                barge_in_vad_buf.extend(samples.iter().copied());
                while barge_in_vad_buf.len() >= VAD_CHUNK_SAMPLES {
                    for (dst, src) in vad_chunk
                        .iter_mut()
                        .zip(barge_in_vad_buf.drain(..VAD_CHUNK_SAMPLES))
                    {
                        *dst = src;
                    }
                    let prob = vad.process_chunk(&vad_chunk).unwrap_or(0.0);
                    match barge_in_recorder.feed(&vad_chunk, prob) {
                        None => {
                            if !barge_in_recorder.is_recording() {
                                barge_in_peeks_done = 0;
                            } else if barge_in_peeks_done == 0
                                && !stt_busy.load(Ordering::Acquire)
                                && barge_in_recorder.current_audio().len()
                                    >= barge_in_pre_roll_samples + 8_000
                            {
                                barge_in_peeks_done = 1;
                                let partial = barge_in_recorder.current_audio();
                                if crate::audio::rms_level(partial) >= 0.004 {
                                    let _ = stt_lo_tx.send(SttJob::BargeInPeek {
                                        clip: partial.to_vec(),
                                        epoch: wake_epoch.load(Ordering::Acquire),
                                    });
                                }
                            }
                        }
                        Some(UtteranceEvent::TimedOutNoSpeech) => {
                            barge_in_peeks_done = 0;
                            vad.reset_state();
                        }
                        Some(UtteranceEvent::Completed(audio)) => {
                            barge_in_peeks_done = 0;
                            vad.reset_state();
                            if crate::audio::rms_level(&audio) < 0.004 {
                                continue;
                            }
                            let _ = stt_hi_tx.send(SttJob::BargeInFinal {
                                audio,
                                epoch: wake_epoch.load(Ordering::SeqCst),
                            });
                            peek_cancel.store(true, Ordering::SeqCst);
                        }
                    }
                }
            }
            let _ = recycle_tx.try_send(samples);
            continue;
        }

        let now_loop = Instant::now();
        let soft_candidate = if state == ListenState::Standby {
            wake_detector
                .as_ref()
                .and_then(|detector| detector.soft_candidate())
        } else {
            None
        };
        // Re-arm only after the candidate has stayed absent briefly so a latched or
        // flickering wake score cannot queue Whisper verifications continuously.
        if soft_candidate.is_some() {
            soft_candidate_absent_since = None;
        } else if state != ListenState::Standby {
            soft_verify_armed = true;
            soft_candidate_absent_since = None;
        } else {
            let since = *soft_candidate_absent_since.get_or_insert(now_loop);
            if now_loop.duration_since(since) >= Duration::from_millis(800) {
                soft_verify_armed = true;
            }
        }

        // Stage 2: Whisper-verify soft openWakeWord candidates off the audio thread.
        // This only runs for genuine near-threshold wake scores, never for plain noise.
        if !woke_this_iteration
            && state == ListenState::Standby
            && stt_ready.load(Ordering::Acquire)
            && !stt_busy.load(Ordering::Acquire)
            && soft_verify_armed
            && last_soft_verify_at
                .is_none_or(|t| t.elapsed() >= Duration::from_millis(150))
            && recent_audio.len() >= 6_400
            && let Some((cand_label, cand_score)) = soft_candidate.as_ref()
        {
            last_soft_verify_at = Some(Instant::now());
            let skip = recent_audio.len().saturating_sub(22_400);
            let clip: Vec<f32> = recent_audio.iter().skip(skip).copied().collect();
            if crate::audio::rms_level(&clip) >= 0.002 {
                soft_verify_armed = false;
                let _ = stt_lo_tx.send(SttJob::SoftVerify {
                    clip,
                    label: cand_label.clone(),
                    score_pct: (cand_score.clamp(0.0, 1.0) * 100.0).round() as u8,
                    epoch: wake_epoch.load(Ordering::Acquire),
                });
            }
        }

        if state == ListenState::Standby {
            if (settings.wake_word.enabled || hud_active || paused_mode)
                && stt_ready.load(Ordering::Acquire)
            {
                let soft_candidate_present = soft_candidate.is_some();
                vad_buf.extend(samples.iter().copied());
                while vad_buf.len() >= VAD_CHUNK_SAMPLES {
                    for (dst, src) in vad_chunk.iter_mut().zip(vad_buf.drain(..VAD_CHUNK_SAMPLES)) {
                        *dst = src;
                    }
                    let prob = vad.process_chunk(&vad_chunk).unwrap_or(0.0);
                    let candidate_before = standby_recorder.candidate_seen();
                    match standby_recorder.feed(&vad_chunk, prob) {
                        None => {
                            if !standby_recorder.is_recording() {
                                standby_peeks_done = 0;
                                if standby_visual_wake_emitted {
                                    standby_visual_wake_emitted = false;
                                    last_listening_emitted = false;
                                    listening_flag.store(false, Ordering::Release);
                                    emit(&evt_tx, &wake, VoiceEvent::Listening(false));
                                }
                            } else {
                                if soft_candidate_present {
                                    standby_recorder.mark_candidate();
                                }
                                if (standby_recorder.candidate_seen() || hud_active)
                                    && !standby_visual_wake_emitted
                                    && standby_peeks_done < 1
                                    && !stt_busy.load(Ordering::Acquire)
                                {
                                    let target = standby_pre_roll_samples + 6_400;
                                    let partial = standby_recorder.current_audio();
                                    if partial.len() >= target {
                                        standby_peeks_done = standby_peeks_done.saturating_add(1);
                                        let peek_start = partial.len().saturating_sub(40_000);
                                        let peek_slice =
                                            partial.get(peek_start..).unwrap_or(partial);
                                        if crate::audio::rms_level(peek_slice) >= 0.001 {
                                            let _ = stt_lo_tx.send(SttJob::StandbyPeek {
                                                clip: peek_slice.to_vec(),
                                                epoch: wake_epoch.load(Ordering::Acquire),
                                            });
                                        }
                                    }
                                }
                            }
                        }
                        Some(UtteranceEvent::TimedOutNoSpeech) => {
                            standby_peeks_done = 0;
                            if standby_visual_wake_emitted {
                                standby_visual_wake_emitted = false;
                                last_listening_emitted = false;
                                listening_flag.store(false, Ordering::Release);
                                emit(&evt_tx, &wake, VoiceEvent::Listening(false));
                            }
                            vad.reset_state();
                        }
                        Some(UtteranceEvent::Completed(audio)) => {
                            let candidate_heard = candidate_before || soft_candidate_present;
                            let already_woke_visually = standby_visual_wake_emitted;
                            standby_peeks_done = 0;
                            standby_visual_wake_emitted = false;
                            vad.reset_state();
                            // Background speech/TV with no openWakeWord candidate must
                            // never invoke STT when idle; allow it while the HUD/turn is active.
                            if (!candidate_heard && !hud_active && !paused_mode)
                                || crate::audio::rms_level(&audio) < 0.001
                            {
                                if already_woke_visually {
                                    last_listening_emitted = false;
                                    listening_flag.store(false, Ordering::Release);
                                    emit(&evt_tx, &wake, VoiceEvent::Listening(false));
                                }
                                continue;
                            }
                            let _ = stt_hi_tx.send(SttJob::StandbyFinal {
                                audio,
                                already_woke_visually,
                                epoch: wake_epoch.load(Ordering::SeqCst),
                            });
                            peek_cancel.store(true, Ordering::SeqCst);
                        }
                    }
                }
            }
            let _ = recycle_tx.try_send(samples);
            continue;
        }

        vad_buf.extend(samples.iter().copied());
        while vad_buf.len() >= VAD_CHUNK_SAMPLES {
            for (dst, src) in vad_chunk.iter_mut().zip(vad_buf.drain(..VAD_CHUNK_SAMPLES)) {
                *dst = src;
            }
            let prob = vad.process_chunk(&vad_chunk).unwrap_or(0.0);
            let event = recorder.feed(&vad_chunk, prob);
            wake_prompt.on_recording_progress(
                recorder.is_recording(),
                recorder.speech_samples(),
                min_speech_samples,
            );
            match event {
                None => {
                    if !recorder.is_recording() {
                        last_listen_peek_len = 0;
                    } else if !stt_busy.load(Ordering::Acquire) {
                        let partial = recorder.current_audio();
                        if partial.len() < last_listen_peek_len {
                            last_listen_peek_len = 0;
                        }
                        let first_target = listen_pre_roll_samples + 8_000;
                        let should_peek = if last_listen_peek_len == 0 {
                            partial.len() >= first_target
                        } else {
                            partial.len().saturating_sub(last_listen_peek_len) >= 12_000
                        };
                        if should_peek {
                            last_listen_peek_len = partial.len();
                            let start = partial.len().saturating_sub(48_000);
                            let clip_slice = partial.get(start..).unwrap_or(partial);
                            if crate::audio::rms_level(clip_slice) >= 0.001 {
                                let _ = stt_lo_tx.send(SttJob::ListenPeek {
                                    clip: clip_slice.to_vec(),
                                    epoch: wake_epoch.load(Ordering::Acquire),
                                });
                            }
                        }
                    }
                }
                Some(UtteranceEvent::TimedOutNoSpeech) => {
                    last_listen_peek_len = 0;
                    wake_prompt.cancel();
                    set_listen_state(
                        &mut state,
                        &mut last_listening_emitted,
                        &listening_flag,
                        ListenState::Standby,
                        &evt_tx,
                        &wake,
                    );
                    follow_up_deadline = None;
                    vad.reset_state();
                    vad_buf.clear();
                    break;
                }
                Some(UtteranceEvent::Completed(audio)) => {
                    last_listen_peek_len = 0;
                    let was_awaiting_wake_prompt = wake_prompt.take_awaiting_transcript();
                    set_listen_state(
                        &mut state,
                        &mut last_listening_emitted,
                        &listening_flag,
                        ListenState::Standby,
                        &evt_tx,
                        &wake,
                    );
                    follow_up_deadline = None;
                    vad.reset_state();
                    vad_buf.clear();
                    let _ = stt_hi_tx.send(SttJob::ListenUtterance {
                        audio,
                        was_awaiting_wake_prompt,
                        epoch: wake_epoch.load(Ordering::SeqCst),
                    });
                    peek_cancel.store(true, Ordering::SeqCst);
                }
            }
        }
        let _ = recycle_tx.try_send(samples);
    }
}
