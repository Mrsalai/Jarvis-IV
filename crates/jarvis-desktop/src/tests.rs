#[cfg(feature = "harness")]
use rig_core::message::ToolName;
#[cfg(feature = "harness")]
use rig_harness::prelude::*;

use super::*;

#[cfg(feature = "harness")]
#[test]
fn stages_are_ordered() {
    rig_defaults_test_support::assert_stages_ordered(JarvisDesktopPlugin);
}

#[cfg(feature = "harness")]
#[test]
fn registers_all_desktop_tools_with_valid_schemas() {
    let mut app = App::new();
    app.add_plugins(AgentPlugin)
        .add_plugins(JarvisDesktopPlugin);

    let defs: Vec<String> = app
        .world_mut()
        .query::<&ToolDef>()
        .iter(app.world())
        .map(|def| def.0.name.as_str().to_owned())
        .collect();

    assert_eq!(defs.len(), DESKTOP_TOOL_COUNT);
    for required in [
        "list_windows",
        "focus_window",
        "capture_screen",
        "click_element",
        "set_text",
        "launch_app",
        "keyboard_press",
        "undo_last_action",
    ] {
        let expected = ToolName::new(required).ok();
        assert!(
            expected
                .as_ref()
                .is_some_and(|name| defs.iter().any(|d| d == name.as_str())),
            "missing tool `{required}`"
        );
    }
}

#[test]
fn app_and_url_policy_helpers_enforce_lists() {
    let cfg = DesktopControlConfig {
        app_allowlist: vec!["notepad".to_owned()],
        app_denylist: vec!["cmd".to_owned()],
        url_allowlist: vec!["example.com".to_owned()],
        url_denylist: vec!["evil.example.com".to_owned()],
        ..DesktopControlConfig::default()
    };

    assert!(desktop_control::check_app_policy("Notepad", &cfg).is_ok());
    assert!(desktop_control::check_app_policy("cmd.exe", &cfg).is_err());
    assert!(desktop_control::check_app_policy("Calculator", &cfg).is_err());
    assert!(desktop_control::check_url_policy("https://example.com/docs", &cfg).is_ok());
    assert!(desktop_control::check_url_policy("https://evil.example.com", &cfg).is_err());
}

#[test]
fn parse_key_combo_recognizes_standard_chords() {
    assert_eq!(
        desktop_control::parse_key_combo("Ctrl+C").ok(),
        Some(vec![0x11, 0x43])
    );
    assert_eq!(
        desktop_control::parse_key_combo("Alt+Tab").ok(),
        Some(vec![0x12, 0x09])
    );
    assert!(desktop_control::is_destructive_key_combo("Alt+F4"));
    assert!(!desktop_control::is_destructive_key_combo("Ctrl+C"));
}

#[cfg(target_os = "windows")]
#[test]
fn list_windows_does_not_panic() {
    let _windows = desktop_control::list_windows();
}
