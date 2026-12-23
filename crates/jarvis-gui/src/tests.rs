use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use super::*;

fn temp_home(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("jarvis-gui-test-{label}-{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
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
    let home = PortableHome::at(dir.clone());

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

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn skills_loader_reads_top_level_and_nested_skill_files() {
    let dir = temp_home("skills");
    let home = PortableHome::at(dir.clone());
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

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn model_health_detects_missing_and_present_models() {
    let dir = temp_home("health");
    let settings = jarvis_voice::JarvisVoiceSettings::default();

    let empty_health = ModelHealth::inspect(&dir, &settings);
    assert!(!empty_health.all_required_present());

    let oww = dir.join("openwakeword");
    let vad = dir.join("vad");
    let whisper = dir.join("whisper").join("openai__whisper-small.en");
    let whisper_onnx = whisper.join("onnx");
    let piper = dir.join("piper");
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
    let missing_weights = ModelHealth::inspect(&dir, &settings);
    assert!(!missing_weights.all_required_present());

    let _ = std::fs::write(whisper_onnx.join("encoder_model.onnx"), b"enc");
    let _ = std::fs::write(whisper_onnx.join("decoder_model.onnx"), b"dec");

    let ok_health = ModelHealth::inspect(&dir, &settings);
    assert!(ok_health.all_required_present());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn floating_hud_curves_stay_in_expected_bounds() {
    assert!((speaking_scale_factor(ReactorPhase::Standby, 1.0) - 1.0).abs() < 1e-5);
    assert!((speaking_scale_factor(ReactorPhase::Speaking, 0.0) - 0.82).abs() < 1e-5);
    assert!((speaking_scale_factor(ReactorPhase::Speaking, 1.0) - 1.18).abs() < 1e-5);
    assert!((orb_open_ease_back(0.0) - 0.0).abs() < 1e-5);
    assert!((orb_open_ease_back(1.0) - 1.0).abs() < 1e-5);
    assert!((orb_reveal_alpha(0.0) - 0.0).abs() < 1e-5);
    assert!((orb_reveal_alpha(1.0) - 1.0).abs() < 1e-5);
    assert!(orb_presence_radius_factor(0.5, true) > 0.5);
    assert!(orb_presence_radius_factor(0.5, false) > 0.5);
}

#[test]
fn hud_placement_round_trip() {
    let dir = temp_home("hud-placement");
    let home = PortableHome::at(dir.clone());

    assert_eq!(load_hud_placement(&home), HudPlacement::default());
    let saved = HudPlacement {
        x: Some(120.0),
        y: Some(240.0),
    };
    assert!(save_hud_placement(&home, saved).is_ok());
    assert_eq!(load_hud_placement(&home), saved);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn agent_bridge_starts_and_shuts_down_cleanly() {
    let dir = temp_home("agent-bridge");
    let home = PortableHome::at(dir.clone());

    let started = spawn_agent_bridge(home);
    assert!(started.is_ok(), "bridge failed: {:?}", started.err());
    if let Ok(mut handle) = started {
        handle.send(AgentCommand::SetEmergencyStop(true));
        handle.send(AgentCommand::SetEmergencyStop(false));
        handle.shutdown();
    }

    let _ = std::fs::remove_dir_all(&dir);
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
    };
    assert_eq!(
        openrouter_cfg.effective_model_ref().as_deref(),
        Some("openrouter/anthropic/claude-sonnet-4")
    );

    let dir = temp_home("llm-roundtrip");
    let home = PortableHome::at(dir.clone());
    let mut cfg = JarvisGuiConfig::default_for(&home);
    cfg.llm = LlmProviderConfig {
        provider: "openai".to_owned(),
        model: "gpt-4o".to_owned(),
        api_key: "sk-test-123".to_owned(),
        base_url: "https://example.invalid/v1".to_owned(),
    };
    assert!(save_gui_config(&home, &cfg).is_ok());

    let loaded = load_gui_config(&home);
    assert_eq!(loaded.llm.provider, "openai");
    assert_eq!(loaded.llm.model, "gpt-4o");
    assert_eq!(loaded.llm.api_key, "sk-test-123");
    assert_eq!(loaded.llm.base_url, "https://example.invalid/v1");
    assert_eq!(loaded.default_model.as_deref(), Some("openai/gpt-4o"));

    let _ = std::fs::remove_dir_all(&dir);
}
