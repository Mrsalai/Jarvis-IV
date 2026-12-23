//! Background local voice worker bridging audio capture, AEC, openWakeWord,
//! Silero VAD, Whisper ONNX/NPU STT, and Piper/Kokoro TTS into `rig-ecs`.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender, unbounded};

/// Optional callback invoked when the voice worker emits a new event.
pub type WakeCallback = Arc<dyn Fn() + Send + Sync>;

use crate::audio::aec::{EchoCanceller, EchoReferenceReader};
use crate::audio::capture::AudioCapture;
use crate::audio::playback::AudioPlayer;
use crate::config::{JarvisVoiceSettings, ModelPaths, set_openvino_cache_dir};
use crate::stt::WhisperStt;
use crate::tts::KokoroTts;
use crate::vad::{UtteranceEvent, UtteranceRecorder, VAD_CHUNK_SAMPLES, VadDetector};
use crate::wakeword::{CHUNK_SAMPLES, WakePhraseMatch, WakeWordDetector, match_wake_phrase};

/// Commands sent from Bevy ECS systems to the voice worker.
#[derive(Debug, Clone)]
pub enum VoiceCommand {
    /// Queue a sentence for immediate local TTS synthesis and playback.
    Speak(String),
    /// Clear queued speech and stop current audio playback.
    StopSpeaking,
    /// Mark that the active assistant turn finished; arm follow-up listening if configured.
    TurnFinished,
    /// Enter active listening immediately without requiring a wake word.
    ListenNow { timeout_ms: u64 },
    /// Mute or unmute microphone processing.
    SetMuted(bool),
    /// Switch TTS backend between Piper and Kokoro voice identifiers.
    SetVoice(String),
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
    /// User interrupted active playback/turn via wake word barge-in.
    BargeIn { label: String },
    /// Transcribed user utterance ready for `MainAgent` or an open `Ask`.
    Utterance(String),
    /// Current speaking state changed.
    Speaking(bool),
}

/// Live handle stored as a Bevy `Resource` when the voice worker is running.
pub struct VoiceHandle {
    cmd_tx: Sender<VoiceCommand>,
    tts_tx: Sender<TtsJob>,
    evt_rx: Receiver<VoiceEvent>,
    muted: Arc<AtomicBool>,
    speaking: Arc<AtomicBool>,
    tts_generation: Arc<AtomicU64>,
    audio_thread: Option<JoinHandle<()>>,
    tts_thread: Option<JoinHandle<()>>,
}

impl VoiceHandle {
    /// Sends a command to the voice worker without blocking.
    pub fn send(&self, cmd: VoiceCommand) {
        match &cmd {
            VoiceCommand::Speak(text) => {
                let generation = self.tts_generation.load(Ordering::Acquire);
                let _ = self.tts_tx.send(TtsJob::Speak {
                    text: text.clone(),
                    generation,
                });
            }
            VoiceCommand::StopSpeaking => {
                self.tts_generation.fetch_add(1, Ordering::AcqRel);
                let _ = self.cmd_tx.send(cmd);
            }
            VoiceCommand::SetMuted(muted) => {
                self.muted.store(*muted, Ordering::Release);
                let _ = self.cmd_tx.send(cmd);
            }
            VoiceCommand::SetVoice(voice) => {
                let _ = self.tts_tx.send(TtsJob::SwitchVoice(voice.clone()));
            }
            VoiceCommand::Shutdown => {
                self.tts_generation.fetch_add(1, Ordering::AcqRel);
                let _ = self.tts_tx.send(TtsJob::Shutdown);
                let _ = self.cmd_tx.send(cmd);
            }
            VoiceCommand::TurnFinished | VoiceCommand::ListenNow { .. } => {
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

    /// Returns whether TTS audio is currently playing.
    pub fn is_speaking(&self) -> bool {
        self.speaking.load(Ordering::Acquire)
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
    Shutdown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ListenState {
    Standby,
    Listening,
}

/// Starts the local audio, wake-word, VAD, Whisper STT, and Piper/Kokoro TTS threads.
pub fn spawn_voice_worker(
    settings: JarvisVoiceSettings,
    models_root: PathBuf,
    wake: Option<WakeCallback>,
) -> Result<VoiceHandle, String> {
    set_openvino_cache_dir(models_root.join("openvino_cache"));
    let paths = ModelPaths::resolve(&models_root, &settings);

    let (cmd_tx, cmd_rx) = unbounded::<VoiceCommand>();
    let (tts_tx, tts_rx) = unbounded::<TtsJob>();
    let (evt_tx, evt_rx) = unbounded::<VoiceEvent>();

    let muted = Arc::new(AtomicBool::new(false));
    let output_level = Arc::new(AtomicU32::new(0));
    let input_level = Arc::new(AtomicU32::new(0));
    let dropped_frames = Arc::new(AtomicU64::new(0));
    let tts_generation = Arc::new(AtomicU64::new(0));

    let (player, echo_rx) = AudioPlayer::spawn(settings.tts.volume, Arc::clone(&output_level));
    let speaking = Arc::clone(&player.is_speaking);

    let tts_player = player.clone();
    let tts_evt_tx = evt_tx.clone();
    let tts_wake = wake.clone();
    let tts_gen = Arc::clone(&tts_generation);
    let tts_settings = settings.clone();
    let tts_root = models_root.clone();
    let tts_paths = paths.clone();

    let tts_thread = thread::Builder::new()
        .name("jarvis-voice-tts".to_owned())
        .spawn(move || {
            run_tts_loop(
                tts_settings,
                tts_root,
                tts_paths,
                tts_rx,
                tts_player,
                tts_gen,
                tts_evt_tx,
                tts_wake,
            );
        })
        .map_err(|err| format!("failed to spawn TTS thread: {err}"))?;

    let audio_muted = Arc::clone(&muted);
    let audio_evt_tx = evt_tx;
    let audio_wake = wake;
    let audio_player = player;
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
                audio_muted,
                input_level,
                dropped_frames,
                audio_evt_tx,
                audio_wake,
            );
        })
        .map_err(|err| format!("failed to spawn audio thread: {err}"))?;

    Ok(VoiceHandle {
        cmd_tx,
        tts_tx,
        evt_rx,
        muted,
        speaking,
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

#[allow(clippy::too_many_arguments)]
fn run_tts_loop(
    settings: JarvisVoiceSettings,
    models_root: PathBuf,
    _paths: ModelPaths,
    rx: Receiver<TtsJob>,
    player: AudioPlayer,
    generation: Arc<AtomicU64>,
    evt_tx: Sender<VoiceEvent>,
    wake: Option<WakeCallback>,
) {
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

    let speed = settings.tts.speed;

    while let Ok(job) = rx.recv() {
        match job {
            TtsJob::Shutdown => break,
            TtsJob::SwitchVoice(voice) => match load_tts_engine(&settings, &models_root, &voice) {
                Ok(tts) => {
                    engine = Some(tts);
                    emit(
                        &evt_tx,
                        &wake,
                        VoiceEvent::Status(format!("Switched TTS voice to `{voice}`.")),
                    );
                }
                Err(err) => emit(&evt_tx, &wake, VoiceEvent::Warning(err)),
            },
            TtsJob::Speak {
                text,
                generation: job_gen,
            } => {
                if !settings.tts.enabled || job_gen != generation.load(Ordering::Acquire) {
                    continue;
                }
                let Some(tts) = engine.as_mut() else {
                    continue;
                };
                match tts.synthesize(&text, speed) {
                    Ok(samples) if !samples.is_empty() => {
                        if job_gen == generation.load(Ordering::Acquire) {
                            player.play_samples(samples, tts.sample_rate());
                        }
                    }
                    Ok(_) => {}
                    Err(err) => emit(
                        &evt_tx,
                        &wake,
                        VoiceEvent::Warning(format!("TTS synthesis failed: {err:#}")),
                    ),
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_audio_loop(
    settings: JarvisVoiceSettings,
    paths: ModelPaths,
    cmd_rx: Receiver<VoiceCommand>,
    echo_rx: mpsc::Receiver<Vec<f32>>,
    player: AudioPlayer,
    muted: Arc<AtomicBool>,
    input_level: Arc<AtomicU32>,
    dropped_frames: Arc<AtomicU64>,
    evt_tx: Sender<VoiceEvent>,
    wake: Option<WakeCallback>,
) {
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
        emit(
            &evt_tx,
            &wake,
            VoiceEvent::Warning(format!(
                "openWakeWord models missing near {}; wake word inactive.",
                paths.primary_wake_onnx.display()
            )),
        );
        None
    };

    let mut vad = VadDetector::load(&paths.vad_onnx);
    let vad_cfg = settings.effective_vad();
    let mut recorder = UtteranceRecorder::new(&vad_cfg);

    let mut stt = if paths.whisper_dir.is_dir() {
        match WhisperStt::load_with_device(
            &paths.whisper_dir,
            &settings.stt.language,
            settings.stt.compute_device,
        ) {
            Ok(mut engine) => {
                if !settings.stt.custom_vocabulary.is_empty() {
                    engine.set_custom_vocabulary(&settings.stt.custom_vocabulary);
                }
                emit(
                    &evt_tx,
                    &wake,
                    VoiceEvent::Status(format!(
                        "Loaded Whisper STT on {}.",
                        engine.active_device_summary()
                    )),
                );
                engine.warm_up();
                Some(engine)
            }
            Err(err) => {
                emit(
                    &evt_tx,
                    &wake,
                    VoiceEvent::Warning(format!("Whisper STT load failed: {err:#}")),
                );
                None
            }
        }
    } else {
        emit(
            &evt_tx,
            &wake,
            VoiceEvent::Warning(format!(
                "Whisper model directory not found at {}.",
                paths.whisper_dir.display()
            )),
        );
        None
    };

    let (mic_tx, mut mic_rx) = tokio::sync::mpsc::channel::<Vec<f32>>(
        crate::audio::capture::AUDIO_CHANNEL_DEPTH,
    );
    let _capture = match AudioCapture::start(
        settings.audio.input_device.as_deref(),
        mic_tx,
        Arc::clone(&muted),
        input_level,
        dropped_frames,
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

    let mut aec = EchoCanceller::new();
    let mut echo_reader = EchoReferenceReader::new(echo_rx);
    let mut echo_buf = Vec::<f32>::new();
    let mut wake_buf = VecDeque::<f32>::with_capacity(CHUNK_SAMPLES * 2);
    let mut vad_buf = VecDeque::<f32>::with_capacity(VAD_CHUNK_SAMPLES * 2);

    let mut state = ListenState::Standby;
    let mut last_speaking = false;
    let mut arm_follow_up_after_speech = false;
    let mut follow_up_deadline: Option<Instant> = None;

    emit(
        &evt_tx,
        &wake,
        VoiceEvent::Status("JARVIS standby: say \"Hey Jarvis\" or \"Jarvis\".".to_owned()),
    );

    loop {
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                VoiceCommand::Shutdown => return,
                VoiceCommand::StopSpeaking => {
                    player.stop();
                    arm_follow_up_after_speech = false;
                }
                VoiceCommand::TurnFinished => {
                    if settings.follow_up_enabled {
                        arm_follow_up_after_speech = true;
                    }
                }
                VoiceCommand::ListenNow { timeout_ms } => {
                    state = ListenState::Listening;
                    recorder.reset();
                    recorder.set_initial_wait_ms(timeout_ms);
                    vad.reset_state();
                    follow_up_deadline = Some(Instant::now() + Duration::from_millis(timeout_ms));
                    arm_follow_up_after_speech = false;
                }
                VoiceCommand::SetMuted(is_muted) => {
                    muted.store(is_muted, Ordering::Release);
                    if is_muted {
                        state = ListenState::Standby;
                        recorder.reset();
                        vad.reset_state();
                        arm_follow_up_after_speech = false;
                    }
                }
                VoiceCommand::Speak(_) | VoiceCommand::SetVoice(_) => {}
            }
        }

        let is_speaking = player.is_speaking.load(Ordering::Acquire);
        if is_speaking != last_speaking {
            last_speaking = is_speaking;
            emit(&evt_tx, &wake, VoiceEvent::Speaking(is_speaking));
            if !is_speaking && arm_follow_up_after_speech {
                arm_follow_up_after_speech = false;
                state = ListenState::Listening;
                recorder.reset();
                recorder.set_initial_wait_ms(vad_cfg.follow_up_wait_ms);
                vad.reset_state();
                follow_up_deadline =
                    Some(Instant::now() + Duration::from_millis(vad_cfg.follow_up_wait_ms));
            }
        }

        if state == ListenState::Listening
            && !recorder.is_recording()
            && follow_up_deadline.is_some_and(|deadline| Instant::now() >= deadline)
        {
            state = ListenState::Standby;
            follow_up_deadline = None;
            recorder.reset();
            vad.reset_state();
        }

        let mut samples = match mic_rx.try_recv() {
            Ok(chunk) => chunk,
            Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                thread::sleep(Duration::from_millis(8));
                continue;
            }
            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
        };

        if muted.load(Ordering::Acquire) || samples.is_empty() {
            continue;
        }

        echo_reader.fill(&mut echo_buf, samples.len());
        aec.process_in_place(&mut samples, &echo_buf);

        wake_buf.extend(samples.iter().copied());
        while wake_buf.len() >= CHUNK_SAMPLES {
            let chunk: Vec<f32> = wake_buf.drain(..CHUNK_SAMPLES).collect();
            let Some(detector) = wake_detector.as_mut() else {
                continue;
            };
            let result = if is_speaking {
                detector.process_samples_barge_in(&chunk)
            } else {
                detector.process_samples(&chunk)
            };
            if let Ok(Some(event)) = result {
                let score_pct = (event.score.clamp(0.0, 1.0) * 100.0).round() as u8;
                if is_speaking {
                    player.stop();
                    emit(
                        &evt_tx,
                        &wake,
                        VoiceEvent::BargeIn {
                            label: event.label.clone(),
                        },
                    );
                } else {
                    emit(
                        &evt_tx,
                        &wake,
                        VoiceEvent::Wake {
                            label: event.label.clone(),
                            score_pct,
                        },
                    );
                }
                state = ListenState::Listening;
                recorder.reset();
                recorder.set_initial_wait_ms(vad_cfg.initial_wait_ms);
                vad.reset_state();
                follow_up_deadline =
                    Some(Instant::now() + Duration::from_millis(vad_cfg.initial_wait_ms));
                arm_follow_up_after_speech = false;
            }
        }

        if state != ListenState::Listening || is_speaking {
            continue;
        }

        vad_buf.extend(samples.iter().copied());
        while vad_buf.len() >= VAD_CHUNK_SAMPLES {
            let chunk: Vec<f32> = vad_buf.drain(..VAD_CHUNK_SAMPLES).collect();
            let prob = vad.process_chunk(&chunk).unwrap_or(0.0);
            match recorder.feed(&chunk, prob) {
                None => {}
                Some(UtteranceEvent::TimedOutNoSpeech) => {
                    state = ListenState::Standby;
                    follow_up_deadline = None;
                    vad.reset_state();
                }
                Some(UtteranceEvent::Completed(audio)) => {
                    state = ListenState::Standby;
                    follow_up_deadline = None;
                    vad.reset_state();
                    let Some(engine) = stt.as_mut() else {
                        continue;
                    };
                    match engine.transcribe(&audio) {
                        Ok(raw) => {
                            let text = raw.trim();
                            if text.is_empty() {
                                continue;
                            }
                            let cleaned = match match_wake_phrase(text) {
                                Some(WakePhraseMatch::WakeOnly) => continue,
                                Some(WakePhraseMatch::WakeWithCommand(cmd)) => cmd,
                                None => text.to_owned(),
                            };
                            if !cleaned.trim().is_empty() {
                                emit(&evt_tx, &wake, VoiceEvent::Utterance(cleaned));
                            }
                        }
                        Err(err) => emit(
                            &evt_tx,
                            &wake,
                            VoiceEvent::Warning(format!("STT failed: {err:#}")),
                        ),
                    }
                }
            }
        }
    }
}
