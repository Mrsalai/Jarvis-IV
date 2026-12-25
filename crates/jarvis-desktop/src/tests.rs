use super::*;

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
    assert!(desktop_control::check_url_policy("https://evil.example.com./x", &cfg).is_err());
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
    assert_eq!(
        desktop_control::parse_key_combo("Escape").ok(),
        Some(vec![0x1B])
    );
    assert_eq!(
        desktop_control::parse_key_combo("Pause").ok(),
        Some(vec![0x13])
    );
    assert!(desktop_control::is_destructive_key_combo("Alt+F4"));
    assert!(desktop_control::is_destructive_key_combo("Win+D"));
    assert!(desktop_control::is_destructive_key_combo("Win+M"));
    assert!(!desktop_control::is_destructive_key_combo("Ctrl+C"));
}

#[test]
fn interrupt_keybind_defaults_to_escape_and_updates() {
    assert_eq!(DesktopControlConfig::default().interrupt_keybind, "Escape");
    desktop_control::set_interrupt_keybind("Ctrl+Shift+Esc");
    assert_eq!(desktop_control::interrupt_keybind(), "Ctrl+Shift+Esc");
    desktop_control::set_interrupt_keybind("");
    assert_eq!(desktop_control::interrupt_keybind(), "");
    desktop_control::set_interrupt_keybind("NotARealKey");
    assert_eq!(desktop_control::interrupt_keybind(), "");
    desktop_control::set_interrupt_keybind("Escape");
    assert_eq!(desktop_control::interrupt_keybind(), "Escape");
}

#[cfg(target_os = "windows")]
#[test]
fn pause_gate_blocks_until_cleared_and_emergency_overrides_it() {
    use std::time::{Duration, Instant};

    desktop_control::clear_emergency_stop();
    desktop_control::clear_pause();
    desktop_control::request_pause("test cursor moved");
    assert!(desktop_control::is_paused());
    assert_eq!(
        desktop_control::pause_reason().as_deref(),
        Some("test cursor moved")
    );

    let started = Instant::now();
    let handle = std::thread::spawn(|| {
        std::thread::sleep(Duration::from_millis(60));
        desktop_control::clear_pause();
    });
    assert!(desktop_control::wait_if_paused().is_ok());
    let _ = handle.join();
    assert!(started.elapsed() >= Duration::from_millis(40));
    assert!(!desktop_control::is_paused());
    assert!(desktop_control::pause_reason().is_none());

    desktop_control::request_pause("manual");
    desktop_control::request_pause("second reason");
    assert_eq!(
        desktop_control::pause_reason().as_deref(),
        Some("manual"),
        "a second pause request must keep the original reason"
    );
    let cancel_handle = std::thread::spawn(|| {
        std::thread::sleep(Duration::from_millis(40));
        desktop_control::cancel_paused_actions();
    });
    assert!(desktop_control::wait_if_paused().is_err());
    let _ = cancel_handle.join();
    assert!(!desktop_control::is_paused());

    desktop_control::request_pause("manual");
    desktop_control::request_emergency_stop();
    assert!(!desktop_control::is_paused());
    assert!(desktop_control::wait_if_paused().is_err());
    desktop_control::clear_emergency_stop();
    desktop_control::clear_pause();
}

#[test]
fn list_windows_does_not_panic() {
    let _windows = desktop_control::list_windows();
}

#[test]
fn tool_count_matches_mcp_definitions() {
    assert_eq!(desktop_control::tool_definitions_mcp().len(), DESKTOP_TOOL_COUNT);
}

static PICTURES_DIR_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn creative_shape_to_strokes_and_render_picture_work() {
    let _guard = PICTURES_DIR_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let map = creative::CanvasMapping {
        x: 100.0,
        y: 200.0,
        width: 500.0,
        height: 400.0,
        normalized: true,
    };
    let star = serde_json::json!({ "type": "star", "cx": 0.5, "cy": 0.5, "outer_r": 0.4, "points": 5 });
    let strokes = creative::shape_to_strokes(&star, Some(&map)).ok();
    assert!(
        strokes
            .as_ref()
            .is_some_and(|s| s.len() == 1 && s.first().is_some_and(|pts| pts.len() == 11))
    );

    let dir = std::env::temp_dir().join("jarvis_creative_test");
    let _ = std::fs::remove_dir_all(&dir);
    config::set_pictures_dir(dir.clone());
    let out = creative::execute_render_picture(&serde_json::json!({
        "width": 256,
        "height": 256,
        "normalized": true,
        "filename": "test_orb",
        "open_after": false,
        "background": { "top": "#07111F", "bottom": "#02060D" },
        "layers": [
            { "type": "circle", "cx": 0.5, "cy": 0.5, "r": 0.35, "fill": "#00D4FF", "opacity": 0.6 },
            { "type": "star", "cx": 0.5, "cy": 0.5, "outer_r": 0.2, "fill": "#F59E0B", "stroke": "#FFFFFF", "stroke_width": 2.0 }
        ]
    }));
    assert!(out.is_ok(), "render_picture failed: {out:?}");
    let png = dir.join("test_orb.png");
    assert!(png.is_file());
    assert!(std::fs::metadata(&png).map(|m| m.len()).unwrap_or(0) > 500);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn url_backslash_bypass_and_file_uri_are_blocked() {
    let cfg = DesktopControlConfig {
        url_allowlist: vec!["example.com".to_owned()],
        url_denylist: vec!["evil.com".to_owned()],
        ..DesktopControlConfig::default()
    };
    assert!(desktop_control::check_url_policy("https://evil.com\\@example.com", &cfg).is_err());
    assert!(!desktop_control::looks_like_url("file:///C:/Windows/System32/cmd.exe"));
    assert!(!desktop_control::looks_like_url("shell:AppsFolder"));
    assert!(desktop_control::looks_like_url("https://example.com"));
    assert!(desktop_control::looks_like_url("www.example.com"));
}

#[test]
fn rounded_rect_and_short_hex_and_reserved_filenames() {
    let _guard = PICTURES_DIR_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let rr = serde_json::json!({
        "type": "rounded_rect",
        "x": 0.0,
        "y": 0.0,
        "width": 100.0,
        "height": 60.0,
        "radius": 10.0
    });
    let strokes = creative::shape_to_strokes(&rr, None).ok();
    assert!(
        strokes
            .as_ref()
            .is_some_and(|s| s.len() == 1 && s.first().is_some_and(|pts| pts.len() > 5)),
        "rounded_rect should emit curved corner points"
    );

    let dir = std::env::temp_dir().join("jarvis_creative_reserved_test");
    let _ = std::fs::remove_dir_all(&dir);
    config::set_pictures_dir(dir.clone());
    let out = creative::execute_render_picture(&serde_json::json!({
        "width": 128,
        "height": 128,
        "filename": "CON",
        "open_after": false,
        "background": "#012",
        "layers": [
            { "type": "rect", "x": 10.0, "y": 10.0, "width": 80.0, "height": 80.0, "fill": "#0fc8" }
        ]
    }));
    assert!(out.is_ok(), "reserved name + short hex should render cleanly: {out:?}");
    assert!(dir.join("_CON.png").is_file());

    let bad = creative::execute_render_picture(&serde_json::json!({
        "width": 64,
        "height": 64,
        "filename": "bad",
        "open_after": false,
        "layers": [{ "type": "circle", "fill": "#fff" }]
    }));
    assert!(bad.is_err(), "all-invalid layers should return an error");
    let _ = std::fs::remove_dir_all(&dir);
}
