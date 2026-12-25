#[cfg(feature = "harness")]
use rig_harness::prelude::*;

use super::*;
use crate::wakeword::{WakePhraseMatch, match_wake_phrase};

#[cfg(feature = "harness")]
#[test]
fn stages_are_ordered() {
    rig_defaults_test_support::assert_stages_ordered(JarvisVoicePlugin);
}

#[test]
fn wake_phrase_matching_handles_command_and_fuzzy_typos() {
    assert_eq!(
        match_wake_phrase("Jarvis"),
        Some(WakePhraseMatch::WakeOnly)
    );
    assert_eq!(
        match_wake_phrase("Jarvis."),
        Some(WakePhraseMatch::WakeOnly)
    );
    assert_eq!(
        match_wake_phrase("Hey Jarvis"),
        Some(WakePhraseMatch::WakeOnly)
    );
    assert_eq!(
        match_wake_phrase("Jarvis open a notepad"),
        Some(WakePhraseMatch::WakeWithCommand("open a notepad".to_owned()))
    );
    assert_eq!(
        match_wake_phrase("Jarvis, open a notepad"),
        Some(WakePhraseMatch::WakeWithCommand("open a notepad".to_owned()))
    );
    assert_eq!(
        match_wake_phrase("Jarvus open notepad"),
        Some(WakePhraseMatch::WakeWithCommand("open notepad".to_owned()))
    );
    assert_eq!(
        match_wake_phrase("Javis, open notepad"),
        Some(WakePhraseMatch::WakeWithCommand("open notepad".to_owned()))
    );
    assert_eq!(
        match_wake_phrase("Hey Jarvis, open Notepad"),
        Some(WakePhraseMatch::WakeWithCommand("open Notepad".to_owned()))
    );
    assert_eq!(
        match_wake_phrase("hey jarvus open spotify"),
        Some(WakePhraseMatch::WakeWithCommand("open spotify".to_owned()))
    );
    assert_eq!(
        match_wake_phrase("Open Notepad, Jarvis"),
        Some(WakePhraseMatch::WakeWithCommand("Open Notepad".to_owned()))
    );
    assert_eq!(
        match_wake_phrase("Can you check my battery, Jarvis?"),
        Some(WakePhraseMatch::WakeWithCommand(
            "Can you check my battery".to_owned()
        ))
    );
    assert_eq!(
        match_wake_phrase("Okay hey Jarvis"),
        Some(WakePhraseMatch::WakeOnly)
    );
    assert_eq!(
        match_wake_phrase("Turn off the display Jarvis please"),
        Some(WakePhraseMatch::WakeWithCommand(
            "Turn off the display please".to_owned()
        ))
    );
    assert!(match_wake_phrase("Jarvis's").is_some());
    for non_wake in ["service", "nervous", "harvest", "surface", "travis"] {
        assert_eq!(
            match_wake_phrase(non_wake),
            None,
            "{non_wake} must not trigger wake word"
        );
    }
    assert_eq!(match_wake_phrase("what is the weather today"), None);
}

#[test]
fn sleep_phrase_matching_handles_natural_closings() {
    for phrase in [
        "goodbye",
        "Good bye!",
        "Goodbye, Jarvis.",
        "hey jarvis goodbye",
        "okay, thank you",
        "thanks a lot",
        "thank you so much",
        "bye for now",
        "no, that's all, thanks",
        "good night",
        "stop listening",
        "all done thanks",
        "never mind",
    ] {
        assert!(is_sleep_phrase(phrase), "{phrase:?} should be a sleep phrase");
    }
    for phrase in [
        "thank you for opening notepad",
        "goodbye world settings",
        "open spotify",
        "what is the weather today",
        "say goodbye",
        "what does goodbye mean",
        "I think goodbye.",
        "goodbye everyone",
        "thank, goodbye",
        "all good",
        "bye",
        "stop",
    ] {
        assert!(
            !is_sleep_phrase(phrase),
            "{phrase:?} must not be a sleep phrase"
        );
    }
    assert_eq!(WakeWordConfig::default().prompt_delay_ms, 550);
}

#[test]
fn wake_prompt_controller_fires_after_grace_when_silent() {
    let mut ctrl = worker::WakePromptController::new();
    let start = std::time::Instant::now();
    let grace = std::time::Duration::from_millis(worker::WAKE_PROMPT_GRACE_MS);

    ctrl.arm_grace(start, grace);
    assert!(!ctrl.poll_grace_expired(start + std::time::Duration::from_millis(300), false));
    assert!(ctrl.poll_grace_expired(start + grace, false));
    assert!(!ctrl.poll_grace_expired(start + grace + std::time::Duration::from_secs(1), false));
}

#[test]
fn wake_prompt_controller_suppresses_greeting_when_speech_starts() {
    let mut ctrl = worker::WakePromptController::new();
    let start = std::time::Instant::now();
    let grace = std::time::Duration::from_millis(worker::WAKE_PROMPT_GRACE_MS);
    let min_samples = 3200;

    ctrl.arm_grace(start, grace);
    // Brief sub-threshold noise does not suppress the prompt.
    ctrl.on_recording_progress(true, 512, min_samples);
    assert!(!ctrl.poll_grace_expired(start + grace, true));
    assert!(ctrl.poll_grace_expired(start + grace, false));

    // Real speech reaching min_speech_samples suppresses the prompt and awaits transcript.
    ctrl.arm_grace(start, grace);
    ctrl.on_recording_progress(true, min_samples, min_samples);
    assert!(!ctrl.poll_grace_expired(start + grace, false));
    assert!(ctrl.take_awaiting_transcript());
    assert!(!ctrl.take_awaiting_transcript());
}

#[test]
fn wake_prompt_controller_awaiting_transcript_triggers_on_wake_only() {
    let mut ctrl = worker::WakePromptController::new();
    let start = std::time::Instant::now();
    ctrl.arm_awaiting_transcript();
    assert!(!ctrl.poll_grace_expired(start + std::time::Duration::from_secs(5), false));
    assert!(ctrl.take_awaiting_transcript());
    assert!(!ctrl.take_awaiting_transcript());
}

#[test]
fn sentence_chunker_splits_streamed_text() {
    let mut chunker = SentenceChunker::new(10);
    let mut emitted = Vec::new();
    emitted.extend(chunker.push("Good evening, sir. "));
    emitted.extend(chunker.push("All systems are operational."));
    if let Some(rest) = chunker.flush() {
        emitted.push(rest);
    }
    assert_eq!(emitted.len(), 2);
}

#[test]
fn parse_voice_approval_classifies_yes_no_and_ambiguous() {
    assert_eq!(parse_voice_approval("Yes, go ahead!"), Some(true));
    assert_eq!(parse_voice_approval("Okay"), Some(true));
    assert_eq!(parse_voice_approval("No, cancel that."), Some(false));
    assert_eq!(parse_voice_approval("don't do it"), Some(false));
    assert_eq!(parse_voice_approval("maybe later"), None);
}

#[cfg(feature = "harness")]
#[test]
fn voice_events_deliver_utterance_and_resolve_ask() {
    let mut app = App::new();
    app.add_plugins((AgentPlugin, rig_harness::ask::AskPlugin, CurrentAgentPlugin))
        .add_plugins(JarvisVoicePlugin);
    app.insert_resource(VoiceActive(true));

    let agent = spawn_root(app.world_mut(), Name::new("jarvis")).id();

    app.world_mut()
        .resource_mut::<VoiceEventQueue>()
        .0
        .push(VoiceEvent::Utterance("what windows are open".to_owned()));
    app.update();

    let delivered = app
        .world_mut()
        .query::<&Incoming>()
        .iter(app.world())
        .any(|msg| msg.text() == "what windows are open")
        || app.world().get::<Conversation>(agent).is_some_and(|conv| {
            conv.messages()
                .iter()
                .any(|msg| format!("{msg:?}").contains("what windows are open"))
        });
    assert!(delivered);

    let ask = app
        .world_mut()
        .spawn((Ask::yes_no("Close Notepad?"), ForAgent(agent)))
        .id();
    app.update();

    app.world_mut()
        .resource_mut::<VoiceEventQueue>()
        .0
        .push(VoiceEvent::Utterance("yes".to_owned()));
    app.update();

    let pending_ask_after = app.world().resource::<PendingVoiceAsk>().entity;
    let pending_ans_after = app.world().resource::<PendingVoiceAnswer>().0;
    let outcome_after = app.world().get::<Outcome>(ask).cloned();
    let decision_after = app.world().get::<Decision>(ask).map(Decision::is_decided);
    let resolved = outcome_after
        .as_ref()
        .is_some_and(|o| Answer::of(o).is_some_and(|a| a.is("yes")))
        || decision_after == Some(true);
    assert!(
        resolved,
        "pending_ask={pending_ask_after:?} pending_ans={pending_ans_after:?} outcome={outcome_after:?} decision={decision_after:?}"
    );
}

#[cfg(feature = "harness")]
#[test]
fn barge_in_clears_speech_buffer_and_stops_active_turn() {
    let mut app = App::new();
    app.add_plugins((AgentPlugin, rig_harness::ask::AskPlugin, CurrentAgentPlugin))
        .add_plugins(JarvisVoicePlugin);
    app.insert_resource(VoiceActive(true));
    app.world_mut()
        .resource_mut::<VoiceSpeechBuffer>()
        .0
        .push("partial sentence without punctuation");

    let _agent = spawn_root(app.world_mut(), Name::new("jarvis")).id();

    app.world_mut()
        .resource_mut::<VoiceEventQueue>()
        .0
        .push(VoiceEvent::BargeIn {
            label: "Jarvis".to_owned(),
        });
    app.update();

    assert!(
        app.world_mut()
            .resource_mut::<VoiceSpeechBuffer>()
            .0
            .flush()
            .is_none()
    );
}

#[test]
fn whisper_slug_and_onnx_repo_mapping() {
    assert_eq!(whisper_slug("openai/whisper-small.en"), "openai__whisper-small.en");
    assert_eq!(
        whisper_onnx_repo("openai/whisper-small.en").as_deref(),
        Some("onnx-community/whisper-small.en")
    );
    assert_eq!(
        whisper_onnx_repo("distil-whisper/distil-small.en").as_deref(),
        Some("onnx-community/distil-small.en")
    );
    assert_eq!(
        whisper_onnx_repo("onnx-community/whisper-base.en").as_deref(),
        Some("onnx-community/whisper-base.en")
    );
    assert_eq!(whisper_onnx_repo("custom/my-whisper"), None);
}

#[test]
fn build_download_specs_handles_kokoro_and_missing_files() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("jarvis-voice-specs-{nanos}"));
    let _ = std::fs::create_dir_all(&dir);

    let settings = JarvisVoiceSettings::default();
    let without_kokoro = build_download_specs(&dir, &settings, false);
    let with_kokoro = build_download_specs(&dir, &settings, true);
    assert_eq!(without_kokoro.len(), 12);
    assert_eq!(with_kokoro.len(), 16);

    assert!(without_kokoro.iter().any(|s| s.dest.ends_with("melspectrogram.onnx")));
    assert!(without_kokoro.iter().any(|s| s.dest.ends_with("embedding_model.onnx")));
    assert!(without_kokoro.iter().any(|s| s.dest.ends_with("hey_jarvis_v0.1.onnx")));
    assert!(without_kokoro.iter().any(|s| s.dest.ends_with("djar_vis.onnx")));
    assert!(without_kokoro.iter().any(|s| s.dest.ends_with("silero_vad.onnx")));
    assert!(without_kokoro.iter().any(|s| s.dest.ends_with("encoder_model_quantized.onnx")));
    assert!(without_kokoro.iter().any(|s| s.dest.ends_with("decoder_model_quantized.onnx")));
    assert!(without_kokoro.iter().any(|s| s.dest.ends_with("decoder_with_past_model_quantized.onnx")));
    assert!(without_kokoro.iter().any(|s| s.dest.ends_with("jarvis-high.onnx")));
    assert!(without_kokoro.iter().any(|s| s.dest.ends_with("jarvis-high.onnx.json")));
    assert!(with_kokoro.iter().any(|s| s.dest.ends_with("model_quantized.onnx")));
    assert!(with_kokoro.iter().any(|s| s.dest.ends_with("bm_daniel.bin")));
    assert!(with_kokoro.iter().any(|s| s.dest.ends_with("bm_george.bin")));

    let mut custom = settings.clone();
    custom.stt.repo_id = "custom/my-whisper".to_owned();
    let custom_specs = build_download_specs(&dir, &custom, false);
    assert!(custom_specs.iter().any(|s| s.dest.ends_with("model.safetensors")));

    // Non-empty existing files are skipped by missing_download_specs; empty files are not.
    let vad_path = dir.join("vad").join("silero_vad.onnx");
    let mel_path = dir.join("openwakeword").join("melspectrogram.onnx");
    if let Some(p) = vad_path.parent() {
        let _ = std::fs::create_dir_all(p);
    }
    if let Some(p) = mel_path.parent() {
        let _ = std::fs::create_dir_all(p);
    }
    let _ = std::fs::write(&vad_path, b"vad-bytes");
    let _ = std::fs::write(&mel_path, b"");

    let missing = missing_download_specs(&dir, &settings, false);
    assert_eq!(missing.len(), 11);
    assert!(!missing.iter().any(|s| s.dest == vad_path));
    assert!(missing.iter().any(|s| s.dest == mel_path));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn resolve_whisper_onnx_paths_prefers_quantized_and_falls_back_to_fp32() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("jarvis-whisper-resolve-{nanos}"));
    let _ = std::fs::create_dir_all(&dir);

    let fp32_enc = dir.join("encoder_model.onnx");
    let fp32_dec = dir.join("decoder_model.onnx");
    let fp32_past = dir.join("decoder_with_past_model.onnx");
    let _ = std::fs::write(&fp32_enc, b"enc");
    let _ = std::fs::write(&fp32_dec, b"dec");
    let _ = std::fs::write(&fp32_past, b"past");

    assert_eq!(
        stt::resolve_whisper_onnx_paths(&dir),
        (Some(fp32_enc), Some(fp32_dec), Some(fp32_past))
    );

    let q_enc = dir.join("encoder_model_quantized.onnx");
    let q_dec = dir.join("decoder_model_quantized.onnx");
    let q_past = dir.join("decoder_with_past_model_quantized.onnx");
    let _ = std::fs::write(&q_enc, b"q-enc");
    let _ = std::fs::write(&q_dec, b"q-dec");
    let _ = std::fs::write(&q_past, b"q-past");

    assert_eq!(
        stt::resolve_whisper_onnx_paths(&dir),
        (Some(q_enc), Some(q_dec), Some(q_past))
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn select_compute_devices_prefers_cpu_for_quantized_auto() {
    use crate::ort_env::ExecutionDevice;

    let q_path = std::path::Path::new("encoder_model_quantized.onnx");
    let int8_path = std::path::Path::new("encoder_model_int8.onnx");
    let fp32_path = std::path::Path::new("encoder_model.onnx");

    assert_eq!(
        stt::select_compute_devices(SttComputeDevice::Auto, q_path),
        vec![ExecutionDevice::Cpu]
    );
    assert_eq!(
        stt::select_compute_devices(SttComputeDevice::Auto, int8_path),
        vec![ExecutionDevice::Cpu]
    );
    assert_eq!(
        stt::select_compute_devices(SttComputeDevice::Auto, fp32_path),
        vec![ExecutionDevice::DirectMlGpu, ExecutionDevice::Cpu]
    );
    let legacy: SttConfig =
        serde_json::from_str(r#"{"compute_device":"npu"}"#).unwrap_or_default();
    assert_eq!(legacy.compute_device, SttComputeDevice::Auto);
}

#[test]
fn spawn_bundle_models_copies_files_and_emits_finished() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let src = std::env::temp_dir().join(format!("jarvis-bundle-src-{nanos}"));
    let dst = std::env::temp_dir().join(format!("jarvis-bundle-dst-{nanos}"));
    let _ = std::fs::create_dir_all(src.join("vad"));
    let _ = std::fs::create_dir_all(src.join("openwakeword"));
    let _ = std::fs::write(src.join("vad").join("silero_vad.onnx"), b"vad-data");
    let _ = std::fs::write(
        src.join("openwakeword").join("melspectrogram.onnx"),
        b"mel-data",
    );

    let handle = spawn_bundle_models(
        src.clone(),
        dst.clone(),
        JarvisVoiceSettings::default(),
        false,
    );
    let mut finished_ev = None;
    for _ in 0..200 {
        for ev in handle.drain_events() {
            if matches!(ev, DownloadEvent::Finished { .. } | DownloadEvent::Failed(_)) {
                finished_ev = Some(ev);
            }
        }
        if finished_ev.is_some() && handle.is_finished() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }

    assert!(
        matches!(finished_ev, Some(DownloadEvent::Finished { transferred_files: 2, .. })),
        "unexpected bundle outcome: {finished_ev:?}"
    );
    assert_eq!(
        std::fs::read(dst.join("vad").join("silero_vad.onnx")).ok().as_deref(),
        Some(b"vad-data".as_slice())
    );
    assert_eq!(
        std::fs::read(dst.join("openwakeword").join("melspectrogram.onnx"))
            .ok()
            .as_deref(),
        Some(b"mel-data".as_slice())
    );

    let _ = std::fs::remove_dir_all(&src);
    let _ = std::fs::remove_dir_all(&dst);
}

#[test]
fn expected_sha256_from_headers_only_trusts_explicit_header() {
    let fake_hash = "8ed1f950daa2c7ef93c61125a7e3df5399b9f058907152c72b156a4405d391c1";
    let mut headers = reqwest::header::HeaderMap::new();
    if let Ok(val) = reqwest::header::HeaderValue::from_str(&format!("\"{fake_hash}\"")) {
        headers.insert("etag", val);
    }
    if let Ok(val) = reqwest::header::HeaderValue::from_str(&format!("\"{fake_hash}\"")) {
        headers.insert("x-linked-etag", val);
    }

    assert_eq!(models::expected_sha256_from_headers(&headers), None);

    let explicit_hash = "695836adae236d456605813b548bdab33df8924587e2252d7eba01cdfeb015b3";
    if let Ok(val) = reqwest::header::HeaderValue::from_str(explicit_hash) {
        headers.insert("x-checksum-sha256", val);
    }
    assert_eq!(
        models::expected_sha256_from_headers(&headers).as_deref(),
        Some(explicit_hash)
    );
}

#[test]
fn sanitize_for_speech_never_causes_uccharan_to_say_dot() {
    use uccharan::profile::piper_sentences;
    use uccharan::{Lang, Options, Phonemizer};

    let cases = [
        "All systems operational, sir.",
        "He said \"Hello.\"",
        "All set (done.)",
        "Wait... really?",
        "Done . ",
        "First.Second",
    ];
    let phonemizer = Phonemizer::new();
    let opts = Options::new(Lang::EnGb);

    for raw in cases {
        let clean = tts::sanitize_for_speech(raw);
        let analysed = phonemizer.analyze(&clean, &opts);
        let lines = piper_sentences(&analysed);
        let joined = lines.join(" ");
        assert!(
            !joined.contains("dɒt"),
            "input {raw:?} -> clean {clean:?} -> ipa {joined:?} unexpectedly spoke 'dot'"
        );
    }

    assert_eq!(tts::sanitize_for_speech("He said \"Hello.\""), "He said Hello.");
    assert_eq!(tts::sanitize_for_speech("All set (done.)"), "All set (done.");
    assert_eq!(tts::sanitize_for_speech("First.Second"), "First. Second.");
    assert_eq!(tts::sanitize_for_speech("Done . "), "Done.");
}

#[test]
fn sentence_chunker_handles_fenced_code_blocks_and_crlf() {
    let mut chunker = SentenceChunker::new(8);
    let mut emitted = Vec::new();
    emitted.extend(chunker.push("Here is a snippet. ```rust\nfn main() { println!(\"hi\"); }\n\nlet x = 1. "));
    emitted.extend(chunker.push("``` All done.\r\n\r\nNext line."));
    if let Some(tail) = chunker.flush() {
        emitted.push(tail);
    }
    assert!(emitted.iter().any(|s| s == "I have placed the code on screen."));
    assert!(
        !emitted.iter().any(|s| s.contains("fn main")),
        "code block contents must not be emitted verbatim: {emitted:?}"
    );
    assert!(emitted.iter().any(|s| s.contains("All done.")));
    assert!(emitted.iter().any(|s| s.contains("Next line.")));
}

#[test]
fn model_paths_resolve_ignores_empty_repo_id() {
    let dir = std::env::temp_dir().join(format!(
        "jarvis-model-paths-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let whisper_root = dir.join("whisper");
    let _ = std::fs::create_dir_all(&whisper_root);

    let mut settings = JarvisVoiceSettings::default();
    settings.stt.repo_id = "   ".to_owned();
    let paths = ModelPaths::resolve(&dir, &settings);
    assert_ne!(
        paths.whisper_dir, whisper_root,
        "empty repo_id must not resolve to the whisper root directory"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sleep_phrase_catches_whisper_goodbye_variants() {
    for phrase in [
        "goodbye",
        "good bye",
        "goodbye now",
        "all right goodbye",
        "that will be all",
        "stop talking",
        "be quiet",
        "cancel that",
    ] {
        assert!(
            is_sleep_phrase(phrase),
            "expected `{phrase}` to be recognized as a sleep phrase"
        );
    }
    assert!(!is_sleep_phrase("stop spotify"));
    assert!(!is_sleep_phrase("what does stop mean"));
    for non_sleep in [
        "what does goodbye mean",
        "open notepad",
        "tell me about good buys",
        "good buy",
        "good by",
        "good boy",
        "good vibes",
        "bye now",
    ] {
        assert!(
            !is_sleep_phrase(non_sleep),
            "expected `{non_sleep}` NOT to be recognized as a sleep phrase"
        );
    }

    // Interrupt & standby checks must ignore bare "thank you"/"thanks" hallucinations.
    assert!(is_interrupt_sleep_phrase("goodbye"));
    assert!(is_interrupt_sleep_phrase("stop talking"));
    assert!(!is_interrupt_sleep_phrase("thank you"));
    assert!(!is_interrupt_sleep_phrase("thanks"));

    assert!(is_standby_sleep_phrase("goodbye jarvis"));
    assert!(is_standby_sleep_phrase("stop listening"));
    assert!(!is_standby_sleep_phrase("goodbye"));
    assert!(!is_standby_sleep_phrase("thank you"));
}

#[test]
fn utterance_recorder_preserves_pre_roll_and_bridges_short_closures() {
    use crate::vad::{VAD_CHUNK_SAMPLES, UtteranceRecorder};

    let cfg = VadConfig {
        speech_threshold: 0.5,
        silence_ms: 96, // 3 chunks
        min_speech_ms: 64, // 2 chunks
        pre_roll_ms: 64, // 2 chunks
        initial_wait_ms: 2000,
        ..VadConfig::default()
    };
    let mut rec = UtteranceRecorder::new(&cfg);
    let pre = vec![0.25f32; VAD_CHUNK_SAMPLES * 2];
    rec.seed_pre_roll(&pre);

    let speech = vec![0.5f32; VAD_CHUNK_SAMPLES];
    assert!(rec.feed(&speech, 0.9).is_none());
    assert!(rec.is_recording());
    // Pre-roll (2 chunks) + speech (1 chunk) = 3 chunks.
    assert_eq!(rec.current_audio().len(), VAD_CHUNK_SAMPLES * 3);

    // A 2-chunk (64 ms) dip below start_threshold but above continue_threshold (0.35)
    // must bridge the intra-word stop-consonant closure rather than ending the utterance.
    assert!(rec.feed(&speech, 0.4).is_none());
    assert!(rec.feed(&speech, 0.4).is_none());
    assert!(rec.is_recording());
}

#[test]
fn chimes_render_non_empty_finite_samples() {
    use crate::audio::chimes::{ChimeKind, render_chime};

    for kind in [
        ChimeKind::Wake,
        ChimeKind::Captured,
        ChimeKind::Sleep,
        ChimeKind::Approval,
        ChimeKind::EmergencyStop,
    ] {
        let pcm = render_chime(kind);
        assert!(!pcm.is_empty(), "{kind:?} chime must not be empty");
        assert!(
            pcm.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
            "{kind:?} chime samples must stay finite within [-1.0, 1.0]"
        );
    }
}
