use super::*;
use crate::wakeword::{WakePhraseMatch, match_wake_phrase};

#[test]
fn resume_phrases_are_recognized() {
    for phrase in [
        "resume",
        "Resume.",
        "Jarvis, resume",
        "okay Jarvis continue",
        "carry on",
        "keep going",
        "continue actions",
        "unpause",
    ] {
        assert!(is_resume_phrase(phrase), "{phrase:?} should resume actions");
    }
    for phrase in [
        "resume the game",
        "what does resume mean",
        "open resume.pdf",
        "continue writing the essay about quantum mechanics please",
    ] {
        assert!(!is_resume_phrase(phrase), "{phrase:?} should not resume");
    }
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
        match_wake_phrase("Hejaris"),
        Some(WakePhraseMatch::WakeOnly)
    );
    assert_eq!(
        match_wake_phrase("Hejaris, what time is it"),
        Some(WakePhraseMatch::WakeWithCommand("what time is it".to_owned()))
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
fn goodbye_sensitivity_threshold_and_natural_closings() {
    for phrase in [
        "goodbye for now then",
        "have a good night",
        "see you soon",
        "that's all for now",
        "we're done",
        "I'm done",
        "thanks for your help",
        "talk later",
        "Jarvis, bye bye",
    ] {
        assert!(
            is_sleep_phrase(phrase),
            "{phrase:?} should be recognized as a closing phrase"
        );
    }

    // Bare "bye" relies on standby's addressee rule, while "Jarvis, bye" is explicit.
    assert!(!is_standby_sleep_phrase("bye"));
    assert!(is_standby_sleep_phrase("Jarvis, bye"));
    assert!(!is_interrupt_sleep_phrase("thanks"));
    assert!(is_interrupt_sleep_phrase("Jarvis, bye"));

    // Lower sensitivity tolerates ASR misspellings; default/strict does not.
    assert!(!is_sleep_phrase_with_threshold("gudbye", 0.90));
    assert!(is_sleep_phrase_with_threshold("gudbye", 0.60));
    assert!(is_sleep_phrase_with_threshold("goodbye", 0.99));
    assert_eq!(
        WakeWordConfig::default().goodbye_threshold,
        DEFAULT_GOODBYE_THRESHOLD
    );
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

#[test]
fn whisper_slug_and_onnx_repo_mapping() {
    assert_eq!(whisper_slug("openai/whisper-small.en"), "openai__whisper-small.en");
    assert_eq!(
        whisper_onnx_repo("openai/whisper-small.en").as_deref(),
        Some("onnx-community/whisper-small.en")
    );
    assert_eq!(
        whisper_onnx_repo("distil-whisper/distil-small.en").as_deref(),
        Some("distil-whisper/distil-small.en")
    );
    assert_eq!(
        whisper_onnx_repo("distil-whisper/distil-medium.en").as_deref(),
        Some("distil-whisper/distil-medium.en")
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
    assert!(without_kokoro.iter().any(|s| s.dest.ends_with("nemo128.onnx")));
    assert!(without_kokoro.iter().any(|s| s.dest.ends_with("encoder-model.int8.onnx")));
    assert!(without_kokoro.iter().any(|s| s.dest.ends_with("decoder_joint-model.int8.onnx")));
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
        (Some(q_enc.clone()), Some(q_dec), Some(q_past))
    );

    let merged_dec = dir.join("decoder_model_merged_quantized.onnx");
    let _ = std::fs::write(&merged_dec, b"q-merged");

    assert_eq!(
        stt::resolve_whisper_onnx_paths(&dir),
        (Some(q_enc), Some(merged_dec), None)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn select_compute_devices_keeps_quantized_models_on_cpu() {
    use crate::ort_env::ExecutionDevice;

    let q_path = std::path::Path::new("encoder_model_quantized.onnx");
    let dot_q_path = std::path::Path::new("encoder-model.int8.onnx");
    let int8_path = std::path::Path::new("decoder_model_int8.onnx");
    let uint8_path = std::path::Path::new("encoder_model_uint8.onnx");
    let fp32_enc = std::path::Path::new("encoder_model.onnx");
    let fp32_dec = std::path::Path::new("decoder_model.onnx");

    for quantized in [q_path, dot_q_path, int8_path, uint8_path] {
        assert_eq!(
            stt::select_compute_devices(&[quantized]),
            vec![ExecutionDevice::Cpu]
        );
    }
    assert_eq!(
        stt::select_compute_devices(&[fp32_enc, fp32_dec]),
        vec![ExecutionDevice::DirectMlGpu, ExecutionDevice::Cpu]
    );
    assert_eq!(
        stt::select_compute_devices(&[fp32_enc, q_path]),
        vec![ExecutionDevice::Cpu]
    );
}

#[test]
fn legacy_compute_device_setting_is_ignored_and_not_serialized() {
    let legacy: SttConfig = serde_json::from_str(
        r#"{"compute_device":"gpu","repo_id":"openai/whisper-small.en","language":"en"}"#,
    )
    .unwrap_or_default();
    assert_eq!(legacy.repo_id, "openai/whisper-small.en");
    let serialized = serde_json::to_string(&legacy).unwrap_or_default();
    assert!(!serialized.contains("compute_device"));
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
        "goodby",
        "good by",
        "goodbye now",
        "all right goodbye",
        "bye",
        "bye bye",
        "bye now",
        "see you later",
        "goodnight",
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
        "I think goodbye.",
        "open notepad",
        "tell me about good buys",
        "good buy",
        "good boy",
        "good vibes",
    ] {
        assert!(
            !is_sleep_phrase(non_sleep),
            "expected `{non_sleep}` NOT to be recognized as a sleep phrase"
        );
    }

    // Interrupt & standby checks must ignore bare "thank you"/"thanks" hallucinations
    // while reliably catching explicit farewells even without "jarvis".
    for phrase in [
        "goodbye",
        "good bye",
        "goodbye now",
        "goodby",
        "bye bye",
        "dismiss",
        "never mind",
        "stop talking",
    ] {
        assert!(
            is_interrupt_sleep_phrase(phrase),
            "expected `{phrase}` to be recognized as an interrupt sleep phrase"
        );
    }
    for non_interrupt in ["thank you", "thanks", "bye", "good boy", "good buy"] {
        assert!(
            !is_interrupt_sleep_phrase(non_interrupt),
            "expected `{non_interrupt}` NOT to be an interrupt sleep phrase"
        );
    }

    for phrase in [
        "goodbye",
        "good bye",
        "goodby",
        "bye bye",
        "goodnight",
        "goodbye jarvis",
        "bye jarvis",
        "stop listening",
    ] {
        assert!(
            is_standby_sleep_phrase(phrase),
            "expected `{phrase}` to be recognized as a standby sleep phrase"
        );
    }
    for non_standby in ["thank you", "thanks", "bye", "good boy", "good buy"] {
        assert!(
            !is_standby_sleep_phrase(non_standby),
            "expected `{non_standby}` NOT to be a standby sleep phrase"
        );
    }
}

#[test]
fn follow_up_listening_defaults_to_false() {
    assert!(!JarvisVoiceSettings::default().follow_up_enabled);
}

#[test]
fn voice_dsp_warms_low_mids_and_chunker_keeps_short_clauses_fluid() {
    use crate::audio::playback::trim_edge_silence;
    use crate::tts::apply_jarvis_voice_dsp;

    let sr = 22_050u32;
    let gen_rms = |freq_hz: f32| -> f32 {
        let mut buf: Vec<f32> = (0..sr)
            .map(|i| 0.25 * (std::f32::consts::TAU * freq_hz * i as f32 / sr as f32).sin())
            .collect();
        apply_jarvis_voice_dsp(&mut buf, sr);
        assert!(buf.iter().all(|s| s.is_finite() && s.abs() <= 0.98));
        crate::audio::rms_level(&buf)
    };
    let warm_rms = gen_rms(165.0);
    let mid_rms = gen_rms(2_600.0);
    assert!(
        warm_rms > mid_rms,
        "expected 165 Hz warmth ({warm_rms}) > 2.6 kHz dip ({mid_rms})"
    );

    let mut chunker = SentenceChunker::new(10);
    let early = chunker.push("Well, sir, Notepad is open.");
    assert!(
        early.is_empty(),
        "short comma clause must stay intact until sentence end, got {early:?}"
    );
    assert_eq!(
        chunker.flush().as_deref(),
        Some("Well, sir, Notepad is open.")
    );

    let mut padded = vec![0.0f32; 4_000];
    padded.extend((0..1_000).map(|i| 0.2 * (i as f32 * 0.1).sin()));
    padded.extend(vec![0.0f32; 6_000]);
    let trimmed = trim_edge_silence(&padded, 22_050, 8.0, 45.0);
    assert!(trimmed.len() < 3_000 && trimmed.len() >= 1_000);

    let spoken = crate::tts::sanitize_for_speech("J.A.R.V.I.S. is online.");
    assert!(spoken.contains("Jarvis"), "got {spoken:?}");
    assert!(!spoken.contains("J. A. R."), "acronym was letter-spaced: {spoken:?}");
    assert!(crate::wakeword::is_resume_phrase("resume now"));
    assert!(crate::wakeword::is_resume_phrase("go ahead then"));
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
    assert_eq!(rec.speech_samples(), VAD_CHUNK_SAMPLES);

    // A 2-chunk (64 ms) dip below start_threshold but above continue_threshold (0.35)
    // must bridge the intra-word stop-consonant closure rather than ending the utterance.
    assert!(rec.feed(&speech, 0.4).is_none());
    assert!(rec.feed(&speech, 0.4).is_none());
    assert!(rec.is_recording());
}

#[test]
fn utterance_recorder_tracks_and_clears_wake_candidate_flag() {
    use crate::vad::{UtteranceEvent, UtteranceRecorder, VAD_CHUNK_SAMPLES};

    let cfg = VadConfig {
        speech_threshold: 0.5,
        silence_ms: 32,
        min_speech_ms: 32,
        pre_roll_ms: 32,
        initial_wait_ms: 32,
        ..VadConfig::default()
    };
    let mut rec = UtteranceRecorder::new(&cfg);
    rec.mark_candidate();
    assert!(rec.candidate_seen());
    rec.reset();
    assert!(!rec.candidate_seen());

    let speech = vec![0.5f32; VAD_CHUNK_SAMPLES];
    rec.mark_candidate();
    assert!(rec.feed(&speech, 0.9).is_none());
    // A new speech onset clears any stale candidate flag until marked again.
    assert!(!rec.candidate_seen());
    rec.mark_candidate();
    let silence = vec![0.0f32; VAD_CHUNK_SAMPLES];
    assert!(matches!(
        rec.feed(&silence, 0.0),
        Some(UtteranceEvent::Completed(_))
    ));
    assert!(!rec.candidate_seen());

    // Brief sub-minimum noise bursts also clear the flag.
    let mut rec = UtteranceRecorder::new(&VadConfig {
        min_speech_ms: 64,
        initial_wait_ms: 2000,
        ..cfg
    });
    rec.mark_candidate();
    assert!(rec.feed(&speech, 0.9).is_none());
    assert!(rec.feed(&silence, 0.0).is_none());
    assert!(!rec.is_recording());
    assert!(!rec.candidate_seen());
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

#[test]
fn jarvis_name_normalization_handles_vocative_mishearings() {
    use crate::stt::{clean_transcript, normalize_jarvis_transcript};

    assert_eq!(
        normalize_jarvis_transcript("Hey Jablis, open Notepad"),
        "Hey Jarvis, open Notepad"
    );
    assert_eq!(
        normalize_jarvis_transcript("Java, open Notepad"),
        "Jarvis, open Notepad"
    );
    assert_eq!(
        normalize_jarvis_transcript("Nothing. Goodbye, James."),
        "Nothing. Goodbye, Jarvis."
    );
    // Ordinary mentions of Java/James/channels must not be rewritten unless vocative.
    assert_eq!(
        normalize_jarvis_transcript("Open Java and email James"),
        "Open Java and email James"
    );
    assert_eq!(
        normalize_jarvis_transcript("Open channels"),
        "Open channels"
    );
    assert_eq!(
        clean_transcript("[BLANK_AUDIO] Thanks Jablis."),
        "Thanks Jarvis."
    );
}

#[test]
fn stt_repetition_guard_trims_looped_ngrams() {
    use crate::stt::trim_repeated_tail;

    let mut tokens = vec![10, 11, 12, 10, 11, 12, 10, 11, 12];
    trim_repeated_tail(&mut tokens);
    assert_eq!(tokens, vec![10, 11, 12]);

    let mut normal = vec![1, 2, 3, 4];
    trim_repeated_tail(&mut normal);
    assert_eq!(normal, vec![1, 2, 3, 4]);
}

#[test]
fn stt_compression_ratio_flags_loops_not_speech() {
    use crate::stt::compression_ratio;

    assert!(
        compression_ratio(
            "I'm glad to be here. I'm glad to be here. I'm glad to be here. I'm glad to be here. \
             I'm glad to be here. I'm glad to be here. I'm glad to be here. I'm glad to be here."
        ) > 2.4
    );
    assert!(compression_ratio("Open the settings page and enable dark mode.") < 2.4);
}

#[test]
fn whisper_rfft_power_matches_reference_dft() {
    let mut frame = [0.0f32; 400];
    for (n, slot) in frame.iter_mut().enumerate() {
        let t = n as f32 / 400.0;
        *slot = (std::f32::consts::TAU * 7.0 * t).sin() * 0.6
            + (std::f32::consts::TAU * 31.0 * t).cos() * 0.35
            + 0.1 * (t * 13.0).sin();
    }
    let mut fft_power = [0.0f32; 201];
    crate::stt::whisper_rfft_power(&frame, &mut fft_power);

    let mut max_err = 0.0f32;
    for (k, &got) in fft_power.iter().enumerate() {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        let freq = std::f64::consts::TAU * k as f64 / 400.0;
        for (n, &x) in frame.iter().enumerate() {
            let angle = freq * n as f64;
            re += f64::from(x) * angle.cos();
            im -= f64::from(x) * angle.sin();
        }
        let expected = (re * re + im * im) as f32;
        let err = (got - expected).abs();
        if err > max_err {
            max_err = err;
        }
    }
    assert!(max_err < 1e-2, "mixed-radix FFT power max error too high: {max_err}");
}

#[test]
fn rms_level_handles_nan_and_chunker_handles_trailing_inline_backtick() {
    assert_eq!(crate::audio::rms_level(&[f32::NAN, f32::INFINITY]), 0.0);
    let r = crate::audio::rms_level(&[0.5, f32::NAN, -0.5]);
    assert!((r - 0.5).abs() < 1e-5, "expected 0.5 ignoring NaN, got {r}");

    let mut chunker = SentenceChunker::new(8);
    let emitted = chunker.push("Hello sir. Here is `code`");
    assert_eq!(emitted, vec!["Hello sir.".to_owned()]);
}

#[test]
fn sentence_chunker_emits_first_long_clause_early_for_low_latency() {
    let mut chunker = SentenceChunker::new(10);
    let first = chunker.push("Checking your active workspace now, and pulling up the latest logs");
    assert_eq!(first, vec!["Checking your active workspace now,".to_owned()]);

    // Subsequent chunks use the normal higher thresholds for smooth prosody.
    let second = chunker.push(" before reporting back, and verifying all status checks");
    assert!(
        second.is_empty(),
        "second clause should wait for normal threshold, got {second:?}"
    );
    let rest = chunker.flush().unwrap_or_default();
    assert!(rest.contains("pulling up the latest logs"));
}

#[test]
fn model_paths_resolve_returns_configured_dir_when_none_exist() {
    let mut settings = JarvisVoiceSettings::default();
    settings.stt.repo_id = "openai/whisper-medium.en".to_owned();
    let dir = std::env::temp_dir().join("jarvis_nonexistent_models_dir_test");
    let _ = std::fs::remove_dir_all(&dir);
    let paths = ModelPaths::resolve(&dir, &settings);
    assert!(
        paths.whisper_dir.ends_with("openai__whisper-medium.en"),
        "expected configured whisper dir when missing, got {}",
        paths.whisper_dir.display()
    );
}

#[test]
fn parakeet_tdt_repo_mapping_and_download_specs() {
    assert_eq!(
        whisper_onnx_repo("istupakov/parakeet-tdt-0.6b-v2-onnx").as_deref(),
        Some("istupakov/parakeet-tdt-0.6b-v2-onnx")
    );
    let settings = JarvisVoiceSettings::default();
    assert_eq!(settings.stt.repo_id, "istupakov/parakeet-tdt-0.6b-v2-onnx");

    let specs = build_download_specs(std::path::Path::new("models"), &settings, false);
    let stt_specs: Vec<_> = specs
        .iter()
        .filter(|s| s.group == "Speech Recognition (STT)")
        .collect();
    assert_eq!(stt_specs.len(), 5);
    assert!(stt_specs.iter().all(|s| s.label.starts_with("Parakeet TDT")));
    assert!(stt_specs.iter().any(|s| {
        s.url == "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/main/config.json"
            && s.dest.ends_with("config.json")
    }));
    assert!(stt_specs.iter().any(|s| {
        s.url == "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/main/vocab.txt"
            && s.dest.ends_with("vocab.txt")
    }));
    assert!(stt_specs.iter().any(|s| {
        s.url == "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/main/nemo128.onnx"
            && s.dest.ends_with("nemo128.onnx")
    }));
    assert!(stt_specs.iter().any(|s| {
        s.url == "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/main/encoder-model.int8.onnx"
            && s.dest.ends_with("encoder-model.int8.onnx")
    }));
    assert!(stt_specs.iter().any(|s| {
        s.url == "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/main/decoder_joint-model.int8.onnx"
            && s.dest.ends_with("decoder_joint-model.int8.onnx")
    }));
}

#[test]
fn parakeet_vocab_detokenize_and_resolve_paths() {
    use crate::stt::{detokenize_parakeet, parse_parakeet_vocab, resolve_parakeet_onnx_paths};

    let sample = "<unk> 0\n\u{2581}Hello 1\n, 2\n\u{2581}Jarvis 3\n. 4\n<blk> 5\n";
    let parsed = parse_parakeet_vocab(sample);
    assert!(parsed.is_ok());
    if let Ok((vocab, blank_idx)) = parsed {
        assert_eq!(blank_idx, 5);
        let text = detokenize_parakeet(&[5, 1, 2, 0, 3, 4, 5], &vocab, blank_idx);
        assert_eq!(text, "Hello, Jarvis.");
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("jarvis-parakeet-paths-{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join("nemo128.onnx"), b"a");
    let _ = std::fs::write(dir.join("encoder-model.int8.onnx"), b"b");
    let _ = std::fs::write(dir.join("decoder_joint-model.int8.onnx"), b"c");
    let (pre, enc, dec) = resolve_parakeet_onnx_paths(&dir);
    assert!(pre.is_some());
    assert!(enc.is_some());
    assert!(dec.is_some());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn moonshine_v2_repo_mapping_and_download_specs() {
    assert_eq!(
        whisper_onnx_repo("Immortalizer/moonshine-streaming-medium-onnx").as_deref(),
        Some("Immortalizer/moonshine-streaming-medium-onnx")
    );
    assert_eq!(
        whisper_onnx_repo("Workmind/moonshine-streaming-small-ONNX").as_deref(),
        Some("Workmind/moonshine-streaming-small-ONNX")
    );
    assert_eq!(
        whisper_onnx_repo("onnx-community/moonshine-base-ONNX").as_deref(),
        Some("onnx-community/moonshine-base-ONNX")
    );

    let mut settings = JarvisVoiceSettings::default();
    settings.stt.repo_id = "Immortalizer/moonshine-streaming-medium-onnx".to_owned();
    let dir = std::env::temp_dir().join("jarvis_moonshine_specs_test");
    let specs = build_download_specs(&dir, &settings, false);
    let stt_specs: Vec<_> = specs
        .iter()
        .filter(|s| s.group == "Speech Recognition (STT)")
        .collect();
    assert_eq!(stt_specs.len(), 4);
    assert!(stt_specs.iter().all(|s| s.label.starts_with("Moonshine")));
    assert!(stt_specs.iter().any(|s| {
        s.url == "https://huggingface.co/Mazino0/moonshine-streaming-medium-onnx/resolve/main/config.json"
            && s.dest.ends_with("config.json")
    }));
    assert!(stt_specs.iter().any(|s| {
        s.url == "https://huggingface.co/Immortalizer/moonshine-streaming-medium-onnx/resolve/main/tokenizer.json"
            && s.dest.ends_with("tokenizer.json")
    }));
    assert!(stt_specs.iter().any(|s| {
        s.url == "https://huggingface.co/Immortalizer/moonshine-streaming-medium-onnx/resolve/main/encoder_model_quantized.onnx"
            && s.dest.ends_with("encoder_model_quantized.onnx")
    }));
    assert!(stt_specs.iter().any(|s| {
        s.url == "https://huggingface.co/Immortalizer/moonshine-streaming-medium-onnx/resolve/main/decoder_model_merged_quantized.onnx"
            && s.dest.ends_with("decoder_model_merged_quantized.onnx")
    }));
}

#[test]
fn condition_audio_for_moonshine_trims_trailing_silence_without_overboosting() {
    use crate::stt::condition_audio_for_moonshine;

    let dead_air = vec![0.0f32; 8_000];
    assert!(condition_audio_for_moonshine(&dead_air).is_none());

    let mut pcm = vec![0.0f32; 4_800]; // 300 ms leading silence
    for i in 0..8_000 {
        pcm.push((i as f32 * 0.08).sin() * 0.12); // 500 ms normal speech
    }
    pcm.resize(pcm.len() + 12_800, 0.0); // 800 ms trailing silence
    let orig_len = pcm.len();

    let out = condition_audio_for_moonshine(&pcm);
    assert!(out.is_some());
    if let Some(trimmed) = out {
        assert!(
            trimmed.len() < orig_len - 8_000,
            "expected excess silence to be trimmed, got {} vs {orig_len}",
            trimmed.len()
        );
        let peak = trimmed.iter().fold(0.0f32, |acc, &s| acc.max(s.abs()));
        assert!(
            peak < 0.25,
            "normal speech must not be boosted aggressively, peak={peak}"
        );
    }
}

#[test]
fn pad_moonshine_audio_aligns_to_80_sample_frames() {
    use crate::stt::pad_moonshine_audio;

    let exact = vec![0.25f32; 160];
    let exact_out = pad_moonshine_audio(&exact);
    assert_eq!(exact_out.len(), 160);
    assert_eq!(exact_out, exact);

    let unaligned = vec![0.5f32; 100];
    let padded = pad_moonshine_audio(&unaligned);
    assert_eq!(padded.len(), 160);
    assert_eq!(padded.get(..100), Some(unaligned.as_slice()));
    assert!(padded.get(100..).is_some_and(|tail| tail.iter().all(|&s| s == 0.0)));
}
