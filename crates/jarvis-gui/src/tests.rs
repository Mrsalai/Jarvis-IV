use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(label: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("jarvis-gui-test-{label}-{pid}-{id}"));
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::create_dir_all(&dir);
        Self(dir)
    }

    fn path(&self) -> PathBuf {
        self.0.clone()
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp_home(label: &str) -> TempDirGuard {
    TempDirGuard::new(label)
}

#[test]
fn wizard_step_navigation_bounds() {
    assert_eq!(WizardStep::Welcome.prev(), WizardStep::Welcome);
    assert_eq!(WizardStep::Welcome.next(), WizardStep::Models);
    assert_eq!(WizardStep::Models.next(), WizardStep::AudioVoice);
    assert_eq!(WizardStep::AudioVoice.next(), WizardStep::SafetyDesktop);
    assert_eq!(WizardStep::SafetyDesktop.next(), WizardStep::Finish);
    assert_eq!(WizardStep::Finish.next(), WizardStep::Finish);
    assert_eq!(WizardStep::Finish.prev(), WizardStep::SafetyDesktop);
    assert_eq!(WizardStep::total(), 5);
}

#[test]
fn settings_io_round_trip_writes_and_reads_jarvis_config() {
    let dir = temp_home("roundtrip");
    let home = PortableHome::at(dir.path());

    assert!(!is_jarvis_configured(&home));

    let mut cfg = JarvisGuiConfig::default_for(&home);
    cfg.default_model = Some("openai/gpt-4o".to_owned());
    cfg.voice.tts.voice = "bm_daniel".to_owned();
    cfg.voice.tts.speed = 1.15;
    cfg.voice.wake_word.threshold = 0.62;
    cfg.policy.allow_risky_actions = true;
    cfg.policy.app_denylist = vec!["regedit".to_owned()];
    cfg.desktop.screenshot_max_width = 1280;
    cfg.desktop.cursor_mode = jarvis_desktop::CursorMode::Separate;
    cfg.persona.voice_concise = false;
    cfg.hud.auto_hide_seconds = 25;
    assert_eq!(crate::settings_io::HudConfig::default().dismiss_keybind, "Escape");
    cfg.hud.dismiss_keybind = "F9".to_owned();

    // Unconfigured wizard saves must keep `configured = false`.
    cfg.configured = false;
    let draft = save_gui_config(&home, &cfg);
    assert!(draft.is_ok(), "draft save failed: {draft:?}");
    assert!(!is_jarvis_configured(&home));
    assert!(!load_gui_config(&home).configured);

    cfg.configured = true;
    let saved = save_gui_config(&home, &cfg);
    assert!(saved.is_ok(), "save failed: {saved:?}");
    assert!(is_jarvis_configured(&home));
    assert!(home.skills_dir().is_dir());
    assert!(home.logs_dir().is_dir());

    let loaded = load_gui_config(&home);
    assert!(loaded.configured);
    assert_eq!(loaded.default_model.as_deref(), Some("openai/gpt-4o"));
    assert_eq!(loaded.voice.tts.voice, "bm_daniel");
    assert_eq!(loaded.policy.app_denylist, vec!["regedit".to_owned()]);
    assert!(loaded.policy.allow_risky_actions);
    assert_eq!(loaded.desktop.screenshot_max_width, 1280);
    assert_eq!(loaded.desktop.cursor_mode, jarvis_desktop::CursorMode::Separate);
    assert!(!loaded.persona.voice_concise);
    assert_eq!(loaded.hud.auto_hide_seconds, 25);
    assert_eq!(loaded.hud.dismiss_keybind, "F9");
}

#[test]
fn skills_loader_reads_top_level_and_nested_skill_files() {
    let dir = temp_home("skills");
    let home = PortableHome::at(dir.path());
    home.ensure_dirs();

    let _ = std::fs::write(home.skills_dir().join("notes.md"), "Keep notes concise.");
    let nested = home.skills_dir().join("calendar");
    let _ = std::fs::create_dir_all(&nested);
    let _ = std::fs::write(nested.join("SKILL.md"), "Prefer 30-minute meetings.");

    let loaded = load_skills_prompt(&home.skills_dir());
    assert!(loaded.contains("Available Skills:"));
    assert!(loaded.contains("### Skill: notes"));
    assert!(loaded.contains("Keep notes concise."));
    assert!(loaded.contains("### Skill: calendar"));
    assert!(loaded.contains("Prefer 30-minute meetings."));
    assert!(!loaded.contains("J.A.R.V.I.S. Skills"));
}

#[test]
fn model_health_detects_missing_and_present_models() {
    let dir = temp_home("health");
    let settings = jarvis_voice::JarvisVoiceSettings::default();

    let empty_health = ModelHealth::inspect(&dir.path(), &settings);
    assert!(!empty_health.all_required_present());

    let oww = dir.path().join("openwakeword");
    let vad = dir.path().join("vad");
    let whisper = dir
        .path()
        .join("whisper")
        .join(jarvis_voice::whisper_slug(&settings.stt.repo_id));
    let whisper_onnx = whisper.join("onnx");
    let piper = dir.path().join("piper");
    for folder in [&oww, &vad, &whisper, &whisper_onnx, &piper] {
        let _ = std::fs::create_dir_all(folder);
    }
    for file in [
        oww.join("melspectrogram.onnx"),
        oww.join("embedding_model.onnx"),
        oww.join("hey_jarvis_v0.1.onnx"),
        vad.join("silero_vad.onnx"),
        whisper.join("config.json"),
        whisper.join("tokenizer.json"),
        piper.join("jarvis-high.onnx"),
        piper.join("jarvis-high.onnx.json"),
    ] {
        let _ = std::fs::write(file, b"ok");
    }

    // Missing Whisper ONNX encoder/decoder weights must fail the Whisper check.
    let missing_weights = ModelHealth::inspect(&dir.path(), &settings);
    assert!(!missing_weights.all_required_present());

    let _ = std::fs::write(whisper_onnx.join("encoder_model.onnx"), b"enc");
    let _ = std::fs::write(whisper_onnx.join("decoder_model.onnx"), b"dec");

    let ok_health = ModelHealth::inspect(&dir.path(), &settings);
    assert!(ok_health.all_required_present());
}

#[test]
fn floating_hud_curves_stay_in_expected_bounds() {
    for phase in [
        ReactorPhase::Standby,
        ReactorPhase::Listening,
        ReactorPhase::Thinking,
        ReactorPhase::Speaking,
        ReactorPhase::Paused,
        ReactorPhase::Muted,
        ReactorPhase::Error,
        ReactorPhase::EmergencyStop,
    ] {
        assert!(
            (speaking_scale_factor(phase, 0.0) - 1.0).abs() < 1e-5,
            "all phases must share the same resting size"
        );
    }
    assert!((speaking_scale_factor(ReactorPhase::Standby, 1.0) - 1.0).abs() < 1e-5);
    assert!((speaking_scale_factor(ReactorPhase::Speaking, 1.0) - 1.30).abs() < 1e-5);
    assert!((speaking_scale_factor(ReactorPhase::Listening, 1.0) - 1.30).abs() < 1e-5);
    assert!((orb_open_ease_back(0.0) - 0.0).abs() < 1e-5);
    assert!((orb_open_ease_back(1.0) - 1.0).abs() < 1e-5);
    assert!((orb_reveal_alpha(0.0) - 0.0).abs() < 1e-5);
    assert!((orb_reveal_alpha(1.0) - 1.0).abs() < 1e-5);
    assert!(orb_presence_radius_factor(0.5, true) > 0.5);
    assert!(orb_presence_radius_factor(0.5, false) > 0.5);
}

#[test]
fn orb_expands_and_contracts_with_user_voice_and_jarvis_speech() {
    use crate::floating_orb::OrbAnimState;

    // Quiet standby rests at the baseline size.
    let mut idle = OrbAnimState::new(ReactorPhase::Standby);
    for _ in 0..60 {
        idle.update(1.0 / 60.0, ReactorPhase::Standby, 0.0, 0.0);
    }
    assert!((orb_voice_scale(idle.voice_active, idle.voice_pulse) - 1.0).abs() < 1e-4);

    // User voice while the HUD is open in standby expands the orb.
    let mut user = OrbAnimState::new(ReactorPhase::Standby);
    for _ in 0..30 {
        user.update(1.0 / 60.0, ReactorPhase::Standby, 0.5, 0.0);
    }
    assert!(orb_voice_scale(user.voice_active, user.voice_pulse) > 1.08);

    // Quiet pauses while listening contract below the baseline.
    let mut listening = OrbAnimState::new(ReactorPhase::Listening);
    for _ in 0..120 {
        listening.update(1.0 / 60.0, ReactorPhase::Listening, 0.0, 0.0);
    }
    assert!(orb_voice_scale(listening.voice_active, listening.voice_pulse) < 0.98);

    // Jarvis TTS still drives expansion from the output level.
    let mut speaking = OrbAnimState::new(ReactorPhase::Speaking);
    for _ in 0..30 {
        speaking.update(1.0 / 60.0, ReactorPhase::Speaking, 0.0, 0.5);
    }
    assert!(orb_voice_scale(speaking.voice_active, speaking.voice_pulse) > 1.08);
}

#[test]
fn hud_placement_round_trip() {
    let dir = temp_home("hud-placement");
    let home = PortableHome::at(dir.path());

    assert_eq!(load_hud_placement(&home), HudPlacement::default());
    let saved = HudPlacement {
        x: Some(120.0),
        y: Some(240.0),
    };
    assert!(save_hud_placement(&home, saved).is_ok());
    assert_eq!(load_hud_placement(&home), saved);

    // Simulate an app restart: a fresh PortableHome reads the same saved position.
    let restarted_home = PortableHome::at(dir.path());
    let restored = load_hud_placement(&restarted_home);
    assert_eq!(restored.point(), saved.point());
    assert_eq!(
        restored.point().map(|p| (p.x, p.y)),
        Some((120.0, 240.0))
    );
}

#[test]
fn wake_greeter_varies_replies_without_consecutive_repeats() {
    assert!(WAKE_ACKNOWLEDGEMENTS.len() >= 5);
    assert!(ACTION_ACKNOWLEDGEMENTS.len() >= 5);
    let mut greeter = WakeGreeter::new();
    let mut previous: Option<&str> = None;
    let mut seen = std::collections::HashSet::new();
    for _ in 0..200 {
        let reply = greeter.next_reply();
        assert!(WAKE_ACKNOWLEDGEMENTS.contains(&reply));
        if let Some(prev) = previous {
            assert_ne!(prev, reply, "wake reply repeated consecutively: {reply}");
        }
        seen.insert(reply);
        previous = Some(reply);
    }
    assert!(seen.len() > 1, "wake greeter should rotate between replies");

    let mut prev_ack: Option<&str> = None;
    let mut seen_acks = std::collections::HashSet::new();
    for _ in 0..200 {
        let ack = greeter.next_action_ack();
        assert!(ACTION_ACKNOWLEDGEMENTS.contains(&ack));
        if let Some(prev) = prev_ack {
            assert_ne!(prev, ack, "action ack repeated consecutively: {ack}");
        }
        seen_acks.insert(ack);
        prev_ack = Some(ack);
    }
    assert!(seen_acks.len() > 1, "wake greeter should rotate between action acks");
}

#[test]
fn sleep_phrases_are_recognized_with_common_variants() {
    for phrase in [
        "goodbye",
        "Good bye!",
        "Goodbye, Jarvis.",
        "thank you",
        "Thank you, Jarvis!",
        "thanks",
        "THANKS JARVIS",
        "that's all",
        "go to sleep",
    ] {
        assert!(
            jarvis_voice::is_sleep_phrase(phrase),
            "{phrase:?} should be a sleep phrase"
        );
    }
    for phrase in [
        "thank you for opening notepad",
        "goodbye world settings",
        "what is the weather",
        "open spotify",
    ] {
        assert!(
            !jarvis_voice::is_sleep_phrase(phrase),
            "{phrase:?} must not be a sleep phrase"
        );
    }
}

#[test]
fn follow_up_detection_recognizes_questions_and_reply_prompts() {
    for reply in [
        "Would you like me to open Notepad?",
        "Done. Anything else?",
        "Shall I proceed",
        "Please confirm the folder path",
        "Let me know which monitor you want to use",
        "Say yes to allow or no to deny",
        "What would you like me to do next",
    ] {
        assert!(
            reply_expects_follow_up(reply),
            "{reply:?} should expect a follow-up"
        );
    }
    for reply in [
        "Opening Notepad now.",
        "The weather is sunny and 22 degrees.",
        "All systems operational, sir.",
        "See https://example.com/search?q=rust for details.",
    ] {
        assert!(
            !reply_expects_follow_up(reply),
            "{reply:?} should not expect a follow-up"
        );
    }
}

#[test]
fn agent_bridge_starts_and_shuts_down_cleanly() {
    let dir = temp_home("agent-bridge");
    let home = PortableHome::at(dir.path());

    let started = spawn_agent_bridge(home);
    assert!(started.is_ok(), "bridge failed: {:?}", started.err());
    if let Ok(mut handle) = started {
        handle.send(AgentCommand::SetEmergencyStop(true));
        handle.send(AgentCommand::SetEmergencyStop(false));
        handle.shutdown();
    }
}

#[test]
fn llm_provider_config_effective_model_ref_and_round_trip() {
    let auto_empty = LlmProviderConfig::default();
    assert_eq!(auto_empty.normalized_provider(), "auto");
    assert_eq!(auto_empty.effective_model_ref(), None);

    let auto_explicit = LlmProviderConfig {
        provider: "auto".to_owned(),
        model: "openai/gpt-4o-mini".to_owned(),
        api_key: String::new(),
        base_url: String::new(),
        ..LlmProviderConfig::default()
    };
    assert_eq!(
        auto_explicit.effective_model_ref().as_deref(),
        Some("openai/gpt-4o-mini")
    );

    let provider_default = LlmProviderConfig {
        provider: "gemini".to_owned(),
        model: String::new(),
        api_key: "test-key".to_owned(),
        base_url: String::new(),
        ..LlmProviderConfig::default()
    };
    assert_eq!(
        provider_default.effective_model_ref().as_deref(),
        Some("gemini/gemini-2.5-flash")
    );

    let provider_custom = LlmProviderConfig {
        provider: "ollama".to_owned(),
        model: "qwen2.5:7b".to_owned(),
        api_key: String::new(),
        base_url: "http://localhost:11434/v1".to_owned(),
        ..LlmProviderConfig::default()
    };
    assert_eq!(
        provider_custom.effective_model_ref().as_deref(),
        Some("ollama/qwen2.5:7b")
    );

    let openrouter_cfg = LlmProviderConfig {
        provider: "openrouter".to_owned(),
        model: "anthropic/claude-sonnet-4".to_owned(),
        api_key: "or-key".to_owned(),
        base_url: String::new(),
        ..LlmProviderConfig::default()
    };
    assert_eq!(
        openrouter_cfg.effective_model_ref().as_deref(),
        Some("openrouter/anthropic/claude-sonnet-4")
    );

    let dir = temp_home("llm-roundtrip");
    let home = PortableHome::at(dir.path());
    let mut cfg = JarvisGuiConfig::default_for(&home);
    cfg.llm = LlmProviderConfig {
        provider: "openai".to_owned(),
        model: "gpt-4o".to_owned(),
        api_key: "sk-test-123".to_owned(),
        base_url: "https://example.invalid/v1".to_owned(),
        ..LlmProviderConfig::default()
    };
    assert!(save_gui_config(&home, &cfg).is_ok());

    let loaded = load_gui_config(&home);
    assert_eq!(loaded.llm.provider, "openai");
    assert_eq!(loaded.llm.model, "gpt-4o");
    assert_eq!(loaded.llm.api_key, "sk-test-123");
    assert_eq!(loaded.llm.base_url, "https://example.invalid/v1");
    assert_eq!(loaded.default_model.as_deref(), Some("openai/gpt-4o"));
}

#[test]
fn provider_api_keys_are_saved_per_provider_and_legacy_key_migrates() {
    let dir = temp_home("provider-keys");
    let home = PortableHome::at(dir.path());
    let mut cfg = JarvisGuiConfig::default_for(&home);
    cfg.llm.provider = "openai".to_owned();
    cfg.llm.model = "gpt-4o".to_owned();
    cfg.llm.api_key = "sk-openai".to_owned();
    assert!(cfg.llm.remember_api_key("openai", "sk-openai"));
    assert!(!cfg.llm.remember_api_key("openai", "sk-openai"));
    assert!(cfg.llm.remember_api_key("openrouter", "sk-or"));
    assert_eq!(cfg.llm.api_key_for_provider("openrouter"), "sk-or");
    assert_eq!(cfg.llm.api_key_for_provider("openai"), "sk-openai");
    assert!(save_gui_config(&home, &cfg).is_ok());

    let loaded = load_gui_config(&home);
    assert_eq!(loaded.llm.api_key_for_provider("openai"), "sk-openai");
    assert_eq!(loaded.llm.api_key_for_provider("openrouter"), "sk-or");

    // A legacy settings file with only [llm].api_key seeds the active provider entry.
    let legacy_dir = temp_home("provider-keys-legacy");
    let legacy_home = PortableHome::at(legacy_dir.path());
    legacy_home.ensure_dirs();
    let legacy = r#"
configured = true

[llm]
provider = "anthropic"
model = "claude-sonnet-4-20250514"
api_key = "sk-ant"
"#;
    assert!(std::fs::write(legacy_home.settings(), legacy).is_ok());
    let migrated = load_gui_config(&legacy_home);
    assert_eq!(migrated.llm.api_key_for_provider("anthropic"), "sk-ant");
}

#[test]
fn load_gui_config_handles_auto_provider_and_unknown_hud_fields() {
    let dir = temp_home("auto-provider-hud-unknown");
    let home = PortableHome::at(dir.path());
    home.ensure_dirs();
    let toml_text = r#"
configured = true

[model]
default = "openai/gpt-4o"

[llm]
provider = "auto"
model = ""

[jarvis_hud]
auto_hide_seconds = 15
some_future_field = true
"#;
    assert!(std::fs::write(home.settings(), toml_text).is_ok());

    let loaded = load_gui_config(&home);
    assert!(loaded.configured);
    assert_eq!(loaded.llm.provider, "openai");
    assert_eq!(loaded.llm.model, "gpt-4o");
    assert_eq!(loaded.hud.auto_hide_seconds, 15);
    assert_eq!(
        loaded.llm.effective_model_ref().as_deref(),
        Some("openai/gpt-4o")
    );
}

#[test]
fn agy_stream_json_parser_handles_init_deltas_and_result() {
    use crate::agy_backend::{AgyStreamEvent, parse_agy_stream_line};

    assert_eq!(
        parse_agy_stream_line(r#"{"event":"init","conversation_id":"conv-123"}"#),
        Some(AgyStreamEvent::Init {
            conversation_id: "conv-123".to_owned(),
        })
    );
    assert_eq!(
        parse_agy_stream_line(
            r#"{"event":"step_update","step_update":{"step_type":"agent_response","text_delta":"Hello sir."}}"#
        ),
        Some(AgyStreamEvent::TextDelta("Hello sir.".to_owned()))
    );
    assert_eq!(
        parse_agy_stream_line(
            r#"{"event":"step_update","step_update":{"step_type":"user_input"}}"#
        ),
        None
    );
    assert_eq!(
        parse_agy_stream_line(
            r#"{"event":"result","result":{"conversation_id":"conv-123","status":"SUCCESS","response":"Hello sir.\n"}}"#
        ),
        Some(AgyStreamEvent::Result {
            conversation_id: Some("conv-123".to_owned()),
            status: "SUCCESS".to_owned(),
            response: Some("Hello sir.\n".to_owned()),
            error: None,
        })
    );
    assert_eq!(parse_agy_stream_line("not json"), None);
}

#[test]
fn agy_provider_preset_and_effective_model_ref() {
    let preset = provider_preset("agy");
    assert_eq!(preset.id, "agy");
    assert_eq!(preset.env_var, "");

    let cfg = LlmProviderConfig {
        provider: "agy".to_owned(),
        model: String::new(),
        api_key: String::new(),
        base_url: String::new(),
        ..LlmProviderConfig::default()
    };
    assert_eq!(
        cfg.effective_model_ref().as_deref(),
        Some("agy/gemini-helium-low")
    );
}

#[test]
fn opencode_presets_and_effective_model_refs() {
    let zen = provider_preset("opencode");
    assert_eq!(zen.id, "opencode");
    assert_eq!(zen.env_var, "OPENCODE_API_KEY");

    let go = provider_preset("opencode-go");
    assert_eq!(go.id, "opencode-go");
    assert_eq!(go.env_var, "OPENCODE_API_KEY");

    let zen_cfg = LlmProviderConfig {
        provider: "opencode".to_owned(),
        model: String::new(),
        api_key: String::new(),
        base_url: String::new(),
        ..LlmProviderConfig::default()
    };
    assert_eq!(
        zen_cfg.effective_model_ref().as_deref(),
        Some("opencode/deepseek-v4.1-flash-free")
    );

    let go_cfg = LlmProviderConfig {
        provider: "opencode-go".to_owned(),
        model: String::new(),
        api_key: String::new(),
        base_url: String::new(),
        ..LlmProviderConfig::default()
    };
    assert_eq!(
        go_cfg.effective_model_ref().as_deref(),
        Some("opencode-go/claude-haiku-5-5")
    );
}

#[test]
fn opencode_free_preset_and_effective_model_refs() {
    use crate::settings_io::ExecutionBoundary;

    let preset = provider_preset("opencode-free");
    assert_eq!(preset.id, "opencode-free");
    assert_eq!(preset.label, "OpenCode Free");
    assert_eq!(preset.env_var, "OPENCODE_API_KEY");
    assert_eq!(preset.default_model, "deepseek-v4.1-flash-free");

    let default_cfg = LlmProviderConfig {
        provider: "opencode-free".to_owned(),
        ..LlmProviderConfig::default()
    };
    assert_eq!(
        default_cfg.effective_model_ref().as_deref(),
        Some("opencode-free/deepseek-v4.1-flash-free")
    );
    assert_eq!(default_cfg.boundary(None), ExecutionBoundary::Cloud);

    let bare_cfg = LlmProviderConfig {
        provider: "opencode-free".to_owned(),
        model: "big-pickle".to_owned(),
        ..LlmProviderConfig::default()
    };
    assert_eq!(
        bare_cfg.effective_model_ref().as_deref(),
        Some("opencode-free/big-pickle")
    );

    let prefixed_cfg = LlmProviderConfig {
        provider: "opencode-free".to_owned(),
        model: "opencode/mimo-v2.6-flash-free".to_owned(),
        ..LlmProviderConfig::default()
    };
    assert_eq!(
        prefixed_cfg.effective_model_ref().as_deref(),
        Some("opencode-free/mimo-v2.6-flash-free")
    );
}

#[test]
fn filter_opencode_free_models_keeps_only_free_ids() {
    use crate::agent_bridge::filter_opencode_free_models;

    let ids = vec![
        "claude-opus-4-6".to_owned(),
        "big-pickle".to_owned(),
        "deepseek-v4.1-flash-free".to_owned(),
        "mimo-v2.6-flash-free".to_owned(),
        "deepseek-v4.1-flash-free".to_owned(),
        "gpt-5.4".to_owned(),
    ];
    assert_eq!(
        filter_opencode_free_models(ids),
        vec![
            "big-pickle".to_owned(),
            "deepseek-v4.1-flash-free".to_owned(),
            "mimo-v2.6-flash-free".to_owned(),
        ]
    );

    let fallback = vec!["glm-5.3".to_owned(), "claude-haiku-5-5".to_owned()];
    assert_eq!(
        filter_opencode_free_models(fallback),
        vec!["claude-haiku-5-5".to_owned(), "glm-5.3".to_owned()]
    );
}

#[test]
fn agy_models_output_parser_extracts_model_ids() {
    use crate::agy_backend::parse_agy_models_output;

    let sample = "Fetching available models...\n\
gemini-helium-low\tGemini Helium (Low)\n\
gemini-4-neon-medium\tGemini Neon (Medium)\n\
gemini-helium-low\tGemini Helium (Low)\n";
    let parsed = parse_agy_models_output(sample);
    assert_eq!(
        parsed,
        vec![
            "gemini-helium-low".to_owned(),
            "gemini-4-neon-medium".to_owned()
        ]
    );
}

#[test]
fn execution_boundary_distinguishes_local_and_cloud_providers() {
    use crate::settings_io::ExecutionBoundary;

    let ollama_local = LlmProviderConfig {
        provider: "ollama".to_owned(),
        base_url: "http://localhost:11434/v1".to_owned(),
        ..LlmProviderConfig::default()
    };
    assert_eq!(ollama_local.boundary(None), ExecutionBoundary::Local);

    let loopback_custom = LlmProviderConfig {
        provider: "openai".to_owned(),
        base_url: "http://127.0.0.1:8080/v1".to_owned(),
        ..LlmProviderConfig::default()
    };
    assert_eq!(loopback_custom.boundary(None), ExecutionBoundary::Local);

    let openai_cloud = LlmProviderConfig {
        provider: "openai".to_owned(),
        ..LlmProviderConfig::default()
    };
    assert_eq!(openai_cloud.boundary(None), ExecutionBoundary::Cloud);

    let agy_cloud = LlmProviderConfig {
        provider: "agy".to_owned(),
        ..LlmProviderConfig::default()
    };
    assert_eq!(agy_cloud.boundary(None), ExecutionBoundary::Cloud);
    assert!(LlmProviderConfig::default().confirm_cloud_uploads);
}

#[test]
fn cloud_tool_context_flags_desktop_inspection_tools() {
    use crate::settings_io::describe_cloud_tool_context;

    assert!(describe_cloud_tool_context("capture_screen").is_some());
    assert!(describe_cloud_tool_context("list_windows").is_some());
    assert!(describe_cloud_tool_context("list_elements").is_some());
    assert!(describe_cloud_tool_context("find_element").is_some());
    assert!(describe_cloud_tool_context("generate_image").is_some());
    assert!(describe_cloud_tool_context("mouse_click").is_none());
    let mut spawn_img = serde_json::Map::new();
    spawn_img.insert("kind".to_owned(), serde_json::json!("Generate_Image"));
    assert!(crate::settings_io::describe_cloud_tool_call("spawn_background_task", &spawn_img).is_some());
    let mut spawn_local = serde_json::Map::new();
    spawn_local.insert("kind".to_owned(), serde_json::json!("render_picture"));
    assert!(crate::settings_io::describe_cloud_tool_call("spawn_background_task", &spawn_local).is_none());
}

#[test]
fn agy_stream_json_parser_handles_tool_activity_steps() {
    use crate::agy_backend::{AgyStreamEvent, parse_agy_stream_line};

    assert_eq!(
        parse_agy_stream_line(
            r#"{"event":"step_update","step_update":{"step_type":"tool_call","tool_name":"list_windows","state":"ACTIVE"}}"#
        ),
        Some(AgyStreamEvent::ToolActivity {
            name: "list_windows".to_owned(),
            state: "ACTIVE".to_owned(),
        })
    );
    assert_eq!(
        parse_agy_stream_line(
            r#"{"event":"step_update","step_update":{"step_type":"tool_call","tool_name":"list_windows","state":"DONE"}}"#
        ),
        Some(AgyStreamEvent::ToolActivity {
            name: "list_windows".to_owned(),
            state: "DONE".to_owned(),
        })
    );
}

#[test]
fn hud_caption_tail_collapses_whitespace_and_keeps_latest_chars() {
    use crate::floating_hud::format_hud_caption_tail;

    assert_eq!(
        format_hud_caption_tail("Hello   \n  world!", 40),
        "Hello world!"
    );
    let long = format_hud_caption_tail("one two three four five six", 12);
    assert!(long.starts_with('…'));
    assert!(long.ends_with("five six"));
    assert_eq!(long.chars().count(), 12);
    assert_eq!(format_hud_caption_tail("hello", 0), "");
    assert_eq!(format_hud_caption_tail("hello", 1), "…");
    assert_eq!(format_hud_caption_tail("x", 1), "x");
}

#[test]
fn safety_presets_apply_and_detect_round_trip() {
    use crate::settings_io::SafetyPreset;

    let dir = temp_home("safety-presets");
    let home = PortableHome::at(dir.path());
    let mut cfg = JarvisGuiConfig::default_for(&home);

    for preset in SafetyPreset::ALL {
        preset.apply(&mut cfg);
        assert_eq!(
            SafetyPreset::detect(
                cfg.policy.allow_risky_actions,
                cfg.llm.confirm_cloud_uploads,
            ),
            Some(*preset)
        );
        assert_eq!(cfg.desktop.allow_risky_actions, cfg.policy.allow_risky_actions);
    }

    assert_eq!(
        SafetyPreset::detect(true, true),
        None,
        "custom mixed combination should not falsely match a preset"
    );
}

#[test]
fn cloud_context_describes_clipboard_and_find_files() {
    assert!(crate::settings_io::describe_cloud_tool_context("get_clipboard").is_some());
    assert!(crate::settings_io::describe_cloud_tool_context("find_files").is_some());
}

#[test]
fn system_status_and_timer_crud_work() {
    let status = jarvis_desktop::system_tools::get_system_status_summary();
    assert!(!status.is_empty());

    let timer_res = jarvis_desktop::system_tools::set_timer("tea-unit-test", 120);
    assert!(timer_res.is_ok(), "set_timer should succeed");
    if let Ok(timer) = timer_res {
        let listed = jarvis_desktop::system_tools::list_timers();
        assert!(listed.iter().any(|(id, label, _)| *id == timer.id && label == "tea-unit-test"));
        let cancelled = jarvis_desktop::system_tools::cancel_timer("tea-unit-test");
        assert!(cancelled >= 1);
    }
}

#[test]
fn chat_history_round_trip_and_caps_at_100() {
    let dir = temp_home("chat-history");
    let home = PortableHome::at(dir.path());
    home.ensure_dirs();

    let entries: Vec<(String, String)> = (0..120)
        .map(|i| ("You".to_owned(), format!("msg-{i}")))
        .collect();
    crate::settings_io::save_chat_history(&home, &entries);
    let loaded = crate::settings_io::load_chat_history(&home);
    assert_eq!(loaded.len(), 100);
    assert_eq!(loaded.first().map(|(_, m)| m.as_str()), Some("msg-20"));
    assert_eq!(loaded.last().map(|(_, m)| m.as_str()), Some("msg-119"));
}

#[test]
fn list_skill_names_finds_top_level_and_nested_skills() {
    let dir = temp_home("skill-names");
    let nested = dir.path().join("beta");
    let _ = std::fs::create_dir_all(&nested);
    let _ = std::fs::write(dir.path().join("README.md"), "# ignore me");
    let _ = std::fs::write(dir.path().join("alpha.md"), "alpha skill");
    let _ = std::fs::write(nested.join("SKILL.md"), "beta skill");

    let names = crate::settings_io::list_skill_names(&dir.path());
    assert_eq!(names, vec!["alpha".to_owned(), "beta".to_owned()]);
}

#[test]
fn memory_persists_across_reloads_and_deduplicates() {
    use crate::memory::{MemoryCategory, MemorySource, SharedMemory};

    let dir = temp_home("memory-persist");
    let path = dir.path().join("memory").join("jarvis.db");

    let mem = SharedMemory::load(path.clone(), 50);
    let first = mem.upsert(
        MemoryCategory::Fact,
        Some("user.name"),
        "User's name is Alex.",
        MemorySource::Manual,
        false,
    );
    assert!(first.is_ok());
    let second = mem.upsert(
        MemoryCategory::Fact,
        Some("user.name"),
        "User's name is Alex.",
        MemorySource::Manual,
        true,
    );
    assert!(second.is_ok());
    assert_eq!(mem.len(), 1);
    assert_eq!(second.ok().map(|e| e.reinforcements), Some(2));

    let reloaded = SharedMemory::load(path, 50);
    let entries = reloaded.snapshot_entries();
    assert_eq!(entries.len(), 1);
    assert!(entries.first().is_some_and(|e| e.pinned));
    assert_eq!(
        reloaded.toggle_pin(entries.first().map_or(0, |e| e.id)),
        Some(false)
    );
    assert_eq!(reloaded.forget("Alex"), 1);
    assert!(reloaded.is_empty());
}

#[test]
fn memory_auto_learn_extracts_preferences_facts_corrections_and_blocks_secrets() {
    use crate::memory::SharedMemory;

    let dir = temp_home("memory-autolearn");
    let path = dir.path().join("memory").join("jarvis.db");
    let mem = SharedMemory::load(path, 50);

    let outcome = mem.learn_from_user_message(
        "My name is Faiza. I prefer dark mode. Remember my target is v1.2.",
    );
    assert_eq!(outcome.learned.len(), 3);
    assert_eq!(mem.len(), 3);
    let entries = mem.snapshot_entries();
    assert!(
        entries.iter().any(|e| e.content.contains("my target is v1.2")),
        "expected 'remember my' to preserve 'my ' and not split on decimal dot: {entries:?}"
    );

    let secret_outcome = mem.learn_from_user_message(
        "My API key is sk-1234567890abcdef1234567890abcdef please remember that.",
    );
    assert!(secret_outcome.learned.is_empty());
    assert_eq!(mem.len(), 3);

    let forget_outcome = mem.learn_from_user_message("Forget my dark mode");
    assert!(forget_outcome.forgotten >= 1);
    assert_eq!(mem.len(), 2);
}

#[test]
fn memory_habit_learning_promotes_repeated_tool_actions() {
    use crate::memory::{MemoryCategory, SharedMemory};

    let dir = temp_home("memory-habit");
    let path = dir.path().join("memory").join("jarvis.db");
    let mem = SharedMemory::load(path.clone(), 50);

    let mut args = serde_json::Map::new();
    args.insert("target".to_owned(), serde_json::json!("spotify"));

    assert!(mem.learn_from_tool_usage("launch_app", &args, true).is_none());
    assert!(mem.learn_from_tool_usage("launch_app", &args, true).is_none());
    let promoted = mem.learn_from_tool_usage("launch_app", &args, true);
    assert!(promoted.is_some_and(|e| e.category == MemoryCategory::Habit));
    // Subsequent calls must not re-emit promotion notification.
    assert!(mem.learn_from_tool_usage("launch_app", &args, true).is_none());

    let reloaded = SharedMemory::load(path, 50);
    assert_eq!(reloaded.len(), 1);
}

#[test]
fn memory_prompt_context_respects_budget_and_prioritizes_pinned() {
    use crate::memory::{MemoryCategory, MemorySource, SharedMemory};

    let dir = temp_home("memory-prompt");
    let path = dir.path().join("memory").join("jarvis.db");
    let mem = SharedMemory::load(path, 50);

    let _ = mem.upsert(
        MemoryCategory::Fact,
        None,
        "Pinned user rule: always keep answers super brief.",
        MemorySource::Manual,
        true,
    );
    let _ = mem.upsert(
        MemoryCategory::Preference,
        None,
        "User likes quiet lo-fi music while coding in Rust.",
        MemorySource::AutoLearned,
        false,
    );

    let block = mem.format_prompt_context("coding in Rust", 220);
    assert!(block.contains("Pinned user rule"));
    assert!(block.chars().count() <= 220);
}

#[test]
fn memory_fts5_stemmed_recall_and_legacy_json_migration() {
    use crate::memory::{
        MemoryCategory, MemorySource, SharedMemory, cosine_similarity, decode_embedding,
        encode_embedding,
    };

    let dir = temp_home("memory-fts5-migration");
    let db_path = dir.path().join("jarvis.db");
    let legacy_path = dir.path().join("memories.json");

    let legacy_json = r#"{
        "version": 1,
        "next_id": 2,
        "entries": [{
            "id": 1,
            "category": "preference",
            "key": "editor",
            "content": "User writes Rust code in VS Code.",
            "source": "manual",
            "confidence": 1.0,
            "reinforcements": 2,
            "pinned": false,
            "created_unix": 1000,
            "updated_unix": 1000
        }],
        "habits": []
    }"#;
    let _ = std::fs::write(&legacy_path, legacy_json);

    let mem = SharedMemory::load_with_embeddings(db_path.clone(), Some(legacy_path), None, 50);
    assert_eq!(mem.len(), 1);
    let _ = mem.upsert(
        MemoryCategory::Fact,
        None,
        "User enjoys drinking espresso in the morning.",
        MemorySource::AutoLearned,
        false,
    );

    // Stemmed FTS5 recall: "coding" should match "code".
    let hits = mem.recall("coding", 1);
    assert!(hits.first().is_some_and(|e| e.content.contains("VS Code")));

    // Embedding BLOB encode/decode + cosine math.
    let v1 = vec![0.6f32, 0.8f32, 0.0f32];
    let round_tripped = decode_embedding(&encode_embedding(&v1));
    assert!((cosine_similarity(&v1, &round_tripped) - 1.0).abs() < 1e-5);
}

#[test]
fn hud_caption_alpha_holds_then_fades_out() {
    use crate::floating_hud::{HUD_CAPTION_FADE_SECS, HUD_CAPTION_HOLD_SECS, hud_caption_alpha};

    assert!((hud_caption_alpha(0.0) - 1.0).abs() < 1e-6);
    assert!((hud_caption_alpha(HUD_CAPTION_HOLD_SECS) - 1.0).abs() < 1e-6);
    let mid = hud_caption_alpha(HUD_CAPTION_HOLD_SECS + HUD_CAPTION_FADE_SECS * 0.5);
    assert!(mid > 0.4 && mid < 0.6);
    assert!(hud_caption_alpha(HUD_CAPTION_HOLD_SECS + HUD_CAPTION_FADE_SECS).abs() < 1e-6);
    assert!(hud_caption_alpha(HUD_CAPTION_HOLD_SECS + HUD_CAPTION_FADE_SECS + 10.0).abs() < 1e-6);
}

#[test]
fn desktop_action_confirmation_helpers_work() {
    use crate::app::{format_desktop_confirmation, is_desktop_action_tool, is_pc_tool};

    assert!(is_desktop_action_tool("launch_app"));
    assert!(is_desktop_action_tool("snap_window"));
    assert!(is_desktop_action_tool("click_element"));
    assert!(!is_desktop_action_tool("list_windows"));
    assert!(!is_desktop_action_tool("capture_screen"));

    assert!(is_pc_tool("launch_app"));
    assert!(is_pc_tool("capture_screen"));
    assert!(is_pc_tool("list_windows"));
    assert!(!is_pc_tool("remember_fact"));

    assert_eq!(
        format_desktop_confirmation("launch_app", true, "OK: Opened Notepad."),
        "Done, sir. Opened Notepad."
    );
    assert_eq!(
        format_desktop_confirmation("launch_app", false, "permission denied"),
        "I couldn't complete that desktop action, sir."
    );
    assert_eq!(
        format_desktop_confirmation("launch_app", true, ""),
        "App launched, sir."
    );
    assert_eq!(
        format_desktop_confirmation("snap_window", true, "{\"ok\":true}"),
        "Window updated, sir."
    );
}

#[test]
fn background_task_manager_renders_picture_concurrently() {
    use crate::multitask::{BackgroundTaskManager, ProviderSnapshot};

    let dir = temp_home("bg-task");
    let prev_pictures = jarvis_desktop::config::pictures_dir();
    jarvis_desktop::config::set_pictures_dir(dir.path());

    let (tx, rx) = crossbeam_channel::unbounded();
    let mgr = BackgroundTaskManager::new(
        tx,
        ProviderSnapshot::new(crate::settings_io::LlmProviderConfig::default()),
        jarvis_desktop::config::DesktopControlConfig::default(),
        jarvis_policy::EmergencyStop::default(),
        dir.path(),
    );

    let id = mgr
        .spawn_task(
            "Test art".to_owned(),
            "render_picture".to_owned(),
            serde_json::json!({
                "width": 128,
                "height": 128,
                "filename": "bg_test",
                "open_after": false,
                "layers": [{ "type": "circle", "cx": 64, "cy": 64, "r": 40, "fill": "#00D4FF" }]
            }),
        )
        .ok();
    assert!(id.is_some());

    let evt = rx.recv_timeout(std::time::Duration::from_secs(5)).ok();
    assert!(matches!(
        evt,
        Some(AgentEvent::BackgroundTaskFinished { ok: true, .. })
    ));
    assert!(dir.path().join("bg_test.png").is_file());
    jarvis_desktop::config::set_pictures_dir(prev_pictures);
}

#[test]
fn load_gui_config_recovers_from_bak_and_preserves_corrupt_file() {
    let dir = temp_home("settings-bak-corrupt");
    let home = PortableHome::at(dir.path());
    home.ensure_dirs();

    // Missing settings.toml should fall back to settings.toml.bak.
    let mut cfg = JarvisGuiConfig::default_for(&home);
    cfg.configured = true;
    cfg.default_model = Some("openai/gpt-4o-mini".to_owned());
    assert!(save_gui_config(&home, &cfg).is_ok());
    let settings_path = home.settings();
    let backup_path = settings_path.with_file_name("settings.toml.bak");
    assert!(std::fs::rename(&settings_path, &backup_path).is_ok());

    assert!(is_jarvis_configured(&home));
    let recovered = load_gui_config(&home);
    assert!(recovered.configured);
    assert_eq!(
        recovered.default_model.as_deref(),
        Some("openai/gpt-4o-mini")
    );

    // Corrupt settings.toml should be copied to settings.toml.corrupt and return defaults.
    assert!(std::fs::write(&settings_path, "this is = [not valid toml").is_ok());
    let fallback = load_gui_config(&home);
    assert!(!fallback.configured);
    assert!(settings_path.with_file_name("settings.toml.corrupt").is_file());
}

#[test]
fn parakeet_model_label_round_trip() {
    use crate::wizard::{parse_whisper_model, whisper_model_label};

    let repo = "istupakov/parakeet-tdt-0.6b-v2-onnx";
    let label = whisper_model_label(repo);
    assert_eq!(label, "NVIDIA Parakeet TDT 0.6B v2 (ONNX — 646 MB)");
    assert_eq!(parse_whisper_model(label), repo);
}

#[test]
fn ensure_catalog_model_registers_uncataloged_openrouter_model() {
    use crate::agent_bridge::ensure_catalog_model;
    use rig_ecs::model::Models;

    let mut models = Models::default();
    let reference = "openrouter/deepseek/deepseek-v4.1-flash-1214";
    ensure_catalog_model(&mut models, reference);
    let resolved = models.0.catalog().resolve(reference);
    assert!(resolved.is_ok());
    if let Ok(found) = resolved {
        assert!(found.spec.tools);
        assert!(found.spec.input.image);
    }

    ensure_catalog_model(&mut models, "unknownvendor/foo");
    assert!(models.0.catalog().resolve("unknownvendor/foo").is_err());
}

#[test]
fn fast_commands_parse_and_reject_compound_or_questions() {
    use crate::fast_commands::{FastCommand, parse_fast_command};

    assert_eq!(
        parse_fast_command("Jarvis, please pause music!"),
        Some(FastCommand::Media {
            action: "play_pause",
            steps: 1,
            reply: "Done, sir.",
        })
    );
    assert_eq!(
        parse_fast_command("Hey Jarvis skip track."),
        Some(FastCommand::Media {
            action: "next",
            steps: 1,
            reply: "Skipped to the next track.",
        })
    );
    assert_eq!(
        parse_fast_command("volume up"),
        Some(FastCommand::Media {
            action: "volume_up",
            steps: 5,
            reply: "Turned the volume up.",
        })
    );
    assert_eq!(
        parse_fast_command("open notepad"),
        Some(FastCommand::LaunchApp {
            target: "notepad".to_owned(),
        })
    );
    assert_eq!(
        parse_fast_command("switch to chrome"),
        Some(FastCommand::FocusWindow {
            query: "chrome".to_owned(),
        })
    );

    assert!(parse_fast_command("open chrome and search for cats").is_none());
    assert!(parse_fast_command("what song is playing?").is_none());
    assert!(parse_fast_command("open notepad then write hello").is_none());
    assert!(parse_fast_command("focus").is_none());
    assert!(parse_fast_command("minimize and open chrome").is_none());
    assert!(parse_fast_command("scroll down then click").is_none());

    assert!(matches!(
        parse_fast_command("minimize this window"),
        Some(FastCommand::Tool {
            tool: "minimize_window",
            use_foreground_title: true,
            ..
        })
    ));
    assert!(matches!(
        parse_fast_command("maximize window"),
        Some(FastCommand::Tool {
            tool: "maximize_window",
            use_foreground_title: true,
            ..
        })
    ));
    assert!(matches!(
        parse_fast_command("snap left"),
        Some(FastCommand::Tool {
            tool: "snap_window",
            use_foreground_title: true,
            ..
        })
    ));
    assert!(matches!(
        parse_fast_command("scroll down"),
        Some(FastCommand::Tool {
            tool: "mouse_scroll",
            use_foreground_title: false,
            ..
        })
    ));
    assert!(matches!(
        parse_fast_command("refresh page"),
        Some(FastCommand::Tool {
            tool: "keyboard_press",
            use_foreground_title: false,
            ..
        })
    ));
    assert!(matches!(
        parse_fast_command("new tab"),
        Some(FastCommand::Tool {
            tool: "keyboard_press",
            use_foreground_title: false,
            ..
        })
    ));
    assert!(matches!(
        parse_fast_command("undo"),
        Some(FastCommand::Tool {
            tool: "keyboard_press",
            use_foreground_title: false,
            ..
        })
    ));
    assert!(matches!(
        parse_fast_command("move to next monitor"),
        Some(FastCommand::Tool {
            tool: "move_window_to_monitor",
            use_foreground_title: true,
            ..
        })
    ));
    assert!(matches!(
        parse_fast_command("focus mode"),
        Some(FastCommand::Tool {
            tool: "hide_other_windows",
            use_foreground_title: false,
            ..
        })
    ));
}

#[test]
fn prune_old_screenshots_keeps_latest_two_images() {
    use crate::agent_bridge::prune_old_screenshots;
    use rig_core::completion::Message;
    use rig_core::message::{CallId, ImageMediaType, ToolName, ToolResult, ToolResultContent, UserContent};
    use std::sync::Arc;

    let make_img_msg = |idx: u32| -> Arc<Message> {
        let img = ToolResultContent::image_base64(
            format!("b64-{idx}"),
            Some(ImageMediaType::JPEG),
            None,
        );
        let Ok(name) = ToolName::new("capture_screen") else {
            return Arc::new(Message::user("fallback"));
        };
        let tr = ToolResult {
            call: CallId::from_wire(format!("call-{idx}")),
            name,
            content: vec![ToolResultContent::text(format!("shot-{idx}")), img],
            is_error: false,
        };
        Arc::new(Message::User {
            content: vec![UserContent::ToolResult(tr)],
        })
    };

    let mut history = vec![make_img_msg(1), make_img_msg(2), make_img_msg(3)];
    let pruned = prune_old_screenshots(&mut history, 2);
    assert_eq!(pruned, 1);

    let count_images = |m: &Message| -> usize {
        match m {
            Message::User { content } => content
                .iter()
                .filter_map(|item| match item {
                    UserContent::ToolResult(tr) => Some(
                        tr.content
                            .iter()
                            .filter(|c| matches!(c, ToolResultContent::Image(_)))
                            .count(),
                    ),
                    _ => None,
                })
                .sum(),
            _ => 0,
        }
    };

    assert_eq!(history.first().map(|m| count_images(m)), Some(0));
    assert_eq!(history.get(1).map(|m| count_images(m)), Some(1));
    assert_eq!(history.get(2).map(|m| count_images(m)), Some(1));
}

#[test]
fn short_single_words_do_not_fuzzy_match_sleep_phrases() {
    assert!(!jarvis_voice::is_sleep_phrase_with_threshold("Good.", 0.60));
    assert!(!jarvis_voice::is_standby_sleep_phrase_with_threshold("Good.", 0.60));
    assert!(!jarvis_voice::is_interrupt_sleep_phrase_with_threshold("Good.", 0.60));
    assert!(jarvis_voice::is_sleep_phrase_with_threshold("goodbye", 0.60));
    assert!(jarvis_voice::is_sleep_phrase_with_threshold("goodby", 0.60));
}

#[test]
fn turn1_screenshot_detection_and_direct_image_pruning() {
    use crate::agent_bridge::{prompt_benefits_from_turn1_screenshot, prune_old_screenshots};
    use rig_core::completion::Message;
    use rig_core::message::{ImageMediaType, UserContent};
    use std::sync::Arc;

    assert!(prompt_benefits_from_turn1_screenshot(
        "Open Steam and go to my library"
    ));
    assert!(prompt_benefits_from_turn1_screenshot("What is on my screen?"));
    assert!(prompt_benefits_from_turn1_screenshot("Click the play button"));
    assert!(prompt_benefits_from_turn1_screenshot("Send an email to Alex"));
    assert!(!prompt_benefits_from_turn1_screenshot("What song is playing?"));
    assert!(!prompt_benefits_from_turn1_screenshot("Set a timer for 5 minutes"));
    assert!(!prompt_benefits_from_turn1_screenshot("What is the capital of France?"));
    assert!(!prompt_benefits_from_turn1_screenshot("Remember that I prefer dark mode"));

    let make_direct_img = |idx: u32| -> Arc<Message> {
        Arc::new(Message::User {
            content: vec![
                UserContent::text(format!("prompt-{idx}")),
                UserContent::image_base64(
                    format!("direct-b64-{idx}"),
                    Some(ImageMediaType::JPEG),
                    None,
                ),
            ],
        })
    };
    let mut history = vec![make_direct_img(1), make_direct_img(2), make_direct_img(3)];
    assert_eq!(prune_old_screenshots(&mut history, 2), 1);

    let count_direct_images = |m: &Message| -> usize {
        match m {
            Message::User { content } => content
                .iter()
                .filter(|item| matches!(item, UserContent::Image(_)))
                .count(),
            _ => 0,
        }
    };
    assert_eq!(history.first().map(|m| count_direct_images(m)), Some(0));
    assert_eq!(history.get(1).map(|m| count_direct_images(m)), Some(1));
    assert_eq!(history.get(2).map(|m| count_direct_images(m)), Some(1));
}

#[test]
fn reasoning_strength_mapping_and_serde_round_trip() {
    use crate::settings_io::{LlmProviderConfig, ReasoningStrength};
    use rig_core::completion::Reasoning;
    use rig_core::completion::options::Effort;

    assert_eq!(ReasoningStrength::Auto.to_rig_reasoning(), None);
    assert_eq!(
        ReasoningStrength::Off.to_rig_reasoning(),
        Some(Reasoning::Off)
    );
    assert_eq!(
        ReasoningStrength::Minimal.to_rig_reasoning(),
        Some(Reasoning::Effort(Effort::Minimal))
    );
    assert_eq!(
        ReasoningStrength::Low.to_rig_reasoning(),
        Some(Reasoning::Effort(Effort::Low))
    );
    assert_eq!(
        ReasoningStrength::Medium.to_rig_reasoning(),
        Some(Reasoning::Effort(Effort::Medium))
    );
    assert_eq!(
        ReasoningStrength::High.to_rig_reasoning(),
        Some(Reasoning::Effort(Effort::High))
    );

    let cfg: LlmProviderConfig = toml::from_str("").unwrap_or_default();
    assert_eq!(cfg.reasoning_strength, ReasoningStrength::Auto);

    let cfg_low = LlmProviderConfig {
        reasoning_strength: ReasoningStrength::Low,
        ..LlmProviderConfig::default()
    };
    let serialized = toml::to_string(&cfg_low).unwrap_or_default();
    assert!(serialized.contains("reasoning_strength = \"low\""));
    let parsed: LlmProviderConfig = toml::from_str(&serialized).unwrap_or_default();
    assert_eq!(parsed.reasoning_strength, ReasoningStrength::Low);
}

#[test]
fn trim_old_chat_history_cuts_on_plain_user_boundary() {
    use crate::agent_bridge::{prune_old_screenshots, trim_old_chat_history};
    use rig_core::completion::Message;
    use rig_core::message::{CallId, ImageMediaType, ToolName, ToolResult, ToolResultContent, UserContent};
    use std::sync::Arc;

    let Ok(tool_name) = ToolName::new("capture_screen") else {
        return;
    };
    let make_tool_result = |idx: u32| -> Arc<Message> {
        let tr = ToolResult {
            call: CallId::from_wire(format!("c-{idx}")),
            name: tool_name.clone(),
            content: vec![ToolResultContent::image_base64(
                format!("b64-{idx}"),
                Some(ImageMediaType::JPEG),
                None,
            )],
            is_error: false,
        };
        Arc::new(Message::User {
            content: vec![UserContent::ToolResult(tr)],
        })
    };

    let mut history = vec![
        Arc::new(Message::user("old prompt 1")),
        make_tool_result(1),
        Arc::new(Message::user("old prompt 2")),
        make_tool_result(2),
        Arc::new(Message::user("keep prompt 3")),
        make_tool_result(3),
    ];

    let trimmed = trim_old_chat_history(&mut history, 3);
    assert_eq!(trimmed, 4);
    assert_eq!(history.len(), 2);

    let mut img_hist = vec![make_tool_result(1), make_tool_result(2), make_tool_result(3)];
    assert_eq!(prune_old_screenshots(&mut img_hist, 1), 2);
}

#[test]
fn adaptive_reasoning_picks_effort_from_complexity_and_tool_state() {
    use crate::settings_io::{LlmProviderConfig, ReasoningStrength};
    use rig_core::completion::{Message, Reasoning};
    use rig_core::completion::options::Effort;
    use rig_core::message::{CallId, ToolName, ToolResult, ToolResultContent, UserContent};
    use std::sync::Arc;

    let cfg_adaptive = LlmProviderConfig {
        reasoning_strength: ReasoningStrength::Adaptive,
        ..LlmProviderConfig::default()
    };
    let serialized = toml::to_string(&cfg_adaptive).unwrap_or_default();
    assert!(serialized.contains("reasoning_strength = \"adaptive\""));
    let parsed: LlmProviderConfig = toml::from_str(&serialized).unwrap_or_default();
    assert_eq!(parsed.reasoning_strength, ReasoningStrength::Adaptive);

    assert_eq!(
        ReasoningStrength::Adaptive.resolve_for_turn("Open Steam", &[]),
        Some(Reasoning::Off)
    );
    assert_eq!(
        ReasoningStrength::Adaptive.resolve_for_turn("What time is it?", &[]),
        Some(Reasoning::Off)
    );
    assert_eq!(
        ReasoningStrength::Adaptive
            .resolve_for_turn("Open Steam, go to my library and pick me a game", &[]),
        Some(Reasoning::Effort(Effort::Low))
    );
    assert_eq!(
        ReasoningStrength::Adaptive
            .resolve_for_turn("Explain how async Rust executors work", &[]),
        Some(Reasoning::Effort(Effort::Medium))
    );
    let long_prompt = "Please design the overall architecture for a distributed event streaming \
        service in Rust with durable write ahead logs, automatic partition rebalancing, \
        backpressure propagation, zero copy serialization, graceful shutdown, and comprehensive \
        integration testing across multiple availability zones.";
    assert_eq!(
        ReasoningStrength::Adaptive.resolve_for_turn(long_prompt, &[]),
        Some(Reasoning::Effort(Effort::High))
    );

    let Ok(tool_name) = ToolName::new("click_element") else {
        return;
    };
    let ok_hist = vec![Arc::new(Message::User {
        content: vec![UserContent::ToolResult(ToolResult {
            call: CallId::from_wire("ok-1"),
            name: tool_name.clone(),
            content: vec![ToolResultContent::text("ok")],
            is_error: false,
        })],
    })];
    assert_eq!(
        ReasoningStrength::Adaptive.resolve_for_turn("Open Steam", &ok_hist),
        Some(Reasoning::Effort(Effort::Low))
    );

    let err_hist = vec![Arc::new(Message::User {
        content: vec![UserContent::ToolResult(ToolResult {
            call: CallId::from_wire("err-1"),
            name: tool_name,
            content: vec![ToolResultContent::text("not found")],
            is_error: true,
        })],
    })];
    assert_eq!(
        ReasoningStrength::Adaptive.resolve_for_turn("Open Steam", &err_hist),
        Some(Reasoning::Effort(Effort::Low))
    );
}
