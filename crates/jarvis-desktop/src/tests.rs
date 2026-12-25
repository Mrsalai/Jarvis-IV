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
    assert!(desktop_control::is_destructive_key_combo("Win+D"));
    assert!(desktop_control::is_destructive_key_combo("Win+M"));
    assert!(!desktop_control::is_destructive_key_combo("Ctrl+C"));
}

#[cfg(target_os = "windows")]
#[test]
fn list_windows_does_not_panic() {
    let _windows = desktop_control::list_windows();
}

#[test]
fn tool_count_matches_mcp_definitions() {
    assert_eq!(desktop_control::tool_definitions_mcp().len(), DESKTOP_TOOL_COUNT);
}

#[test]
fn creative_shape_to_strokes_and_render_picture_work() {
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
