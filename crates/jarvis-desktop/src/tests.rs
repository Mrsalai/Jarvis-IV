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
        scale_x: 1.0,
        scale_y: 1.0,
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

#[test]
fn song_recognition_wav_header_and_rms() {
    assert_eq!(song_recognition::compute_pcm16_rms(&[]), 0.0);
    assert_eq!(song_recognition::compute_pcm16_rms(&[0, 0, 0]), 0.0);
    let rms = song_recognition::compute_pcm16_rms(&[16_384, -16_384]);
    assert!((rms - 0.5).abs() < 0.01, "expected rms near 0.5, got {rms}");

    let samples = [0i16, 1000, -1000, 32767];
    let wav = song_recognition::encode_wav_pcm16_mono(&samples, 16_000);
    assert_eq!(wav.len(), 44 + samples.len() * 2);
    assert_eq!(wav.get(0..4), Some(b"RIFF".as_slice()));
    assert_eq!(wav.get(8..12), Some(b"WAVE".as_slice()));
    assert_eq!(wav.get(12..16), Some(b"fmt ".as_slice()));
    assert_eq!(wav.get(36..40), Some(b"data".as_slice()));
}

#[test]
fn song_recognition_parses_audd_responses() {
    let matched_json = r#"{
        "status": "success",
        "result": {
            "artist": "Daft Punk",
            "title": "Instant Crush",
            "album": "Random Access Memories",
            "release_date": "2013-05-17",
            "song_link": "https://lis.tn/InstantCrush"
        }
    }"#;
    let parsed_match = song_recognition::parse_audd_response(matched_json).ok();
    assert_eq!(
        parsed_match,
        Some(song_recognition::AuddOutcome::Matched(
            song_recognition::RecognizedSong {
                title: "Instant Crush".to_owned(),
                artist: "Daft Punk".to_owned(),
                album: Some("Random Access Memories".to_owned()),
                release_date: Some("2013-05-17".to_owned()),
                song_link: Some("https://lis.tn/InstantCrush".to_owned()),
            }
        ))
    );

    let no_match_json = r#"{"status": "success", "result": null}"#;
    assert_eq!(
        song_recognition::parse_audd_response(no_match_json).ok(),
        Some(song_recognition::AuddOutcome::NoMatch)
    );

    let err_json = r#"{
        "status": "error",
        "error": {
            "error_code": 901,
            "error_message": "Recognition failed: api_token limit reached"
        }
    }"#;
    assert_eq!(
        song_recognition::parse_audd_response(err_json).ok(),
        Some(song_recognition::AuddOutcome::ApiError {
            code: Some(901),
            message: "Recognition failed: api_token limit reached".to_owned(),
        })
    );
}

#[test]
fn song_recognition_token_and_formatting() {
    let cfg_with_key = DesktopControlConfig {
        audd_api_key: Some("  custom-token-123  ".to_owned()),
        ..DesktopControlConfig::default()
    };
    assert_eq!(
        song_recognition::resolve_audd_token(&cfg_with_key),
        ("custom-token-123".to_owned(), false)
    );

    let smtc = song_recognition::MediaSessionInfo {
        title: "One More Time".to_owned(),
        artist: Some("Daft Punk".to_owned()),
        album: Some("Discovery".to_owned()),
        is_playing: true,
    };
    let audd_match = song_recognition::AuddOutcome::Matched(song_recognition::RecognizedSong {
        title: "Harder, Better, Faster, Stronger".to_owned(),
        artist: "Daft Punk".to_owned(),
        album: Some("Discovery".to_owned()),
        release_date: Some("2001-03-12".to_owned()),
        song_link: None,
    });
    let match_text = song_recognition::format_recognition_result(
        Some(&audd_match),
        None,
        Some(&smtc),
        true,
        6.0,
        false,
    );
    assert!(match_text.contains("Harder, Better, Faster, Stronger"));
    assert!(match_text.contains("Daft Punk"));

    let fallback_text = song_recognition::format_recognition_result(
        Some(&song_recognition::AuddOutcome::NoMatch),
        None,
        Some(&smtc),
        true,
        6.0,
        false,
    );
    assert!(fallback_text.contains("One More Time"));
    assert!(fallback_text.contains("Windows media info"));

    let silence_text = song_recognition::format_recognition_result(
        None,
        None,
        None,
        false,
        6.0,
        false,
    );
    assert!(silence_text.contains("No audible desktop audio"));
}

#[test]
fn smart_auto_screenshot_fingerprint_and_policy() {
    let w = 64u32;
    let h = 36u32;
    let black = vec![0u8; (w * h * 3) as usize];
    let fp_a = desktop_control::compute_screen_fingerprint(&black, w, h);
    let fp_b = desktop_control::compute_screen_fingerprint(&black, w, h);
    assert!(!fp_a.is_empty());
    assert!(!desktop_control::screens_differ(&fp_a, &fp_b));

    let mut single_noise = fp_a.clone();
    if let Some(p) = single_noise.first_mut() {
        *p = 200;
    }
    assert!(
        !desktop_control::screens_differ(&fp_a, &single_noise),
        "single-point flicker should not trigger a new screenshot"
    );

    let mut changed = fp_a.clone();
    if let Some(p) = changed.get_mut(0) {
        *p = 100;
    }
    if let Some(p) = changed.get_mut(1) {
        *p = 100;
    }
    assert!(desktop_control::screens_differ(&fp_a, &changed));
    assert!(desktop_control::screens_differ(&fp_a, &[]));
    assert!(desktop_control::compute_screen_fingerprint(&[0, 1], 4, 4).is_empty());

    assert!(desktop_control::should_auto_screenshot_tool("desktop_actions"));
    assert!(desktop_control::should_auto_screenshot_tool("mouse_click"));
    assert!(desktop_control::should_auto_screenshot_tool("launch_app"));
    assert!(!desktop_control::should_auto_screenshot_tool("capture_screen"));
    assert!(!desktop_control::should_auto_screenshot_tool("list_windows"));
    assert!(!desktop_control::should_auto_screenshot_tool("recognize_song"));

    assert!(DesktopControlConfig::default().auto_screenshot_after_action);
    let parsed: DesktopControlConfig = serde_json::from_str("{}").unwrap_or_default();
    assert!(parsed.auto_screenshot_after_action);
}

#[test]
fn som_overlay_and_window_crop_and_context_work() {
    let mut rgb = vec![0u8; 200 * 120 * 3];
    let region = desktop_control::ScreenRect {
        x: 0,
        y: 0,
        width: 200,
        height: 120,
    };
    let el = ui_automation::UiElement {
        name: "Play".to_owned(),
        control_type: "button".to_owned(),
        automation_id: String::new(),
        window_title: "Player".to_owned(),
        x: 40,
        y: 40,
        width: 20,
        height: 20,
        is_password: false,
        enabled: true,
        patterns: Vec::new(),
    };
    let doc_wrapper = ui_automation::UiElement {
        name: "RootWebArea".to_owned(),
        control_type: "document".to_owned(),
        automation_id: String::new(),
        window_title: "Browser".to_owned(),
        x: 0,
        y: 0,
        width: 200,
        height: 120,
        is_password: false,
        enabled: true,
        patterns: Vec::new(),
    };
    let chrome_close = ui_automation::UiElement {
        name: "Close".to_owned(),
        control_type: "button".to_owned(),
        automation_id: String::new(),
        window_title: "Browser".to_owned(),
        x: 180,
        y: 0,
        width: 20,
        height: 20,
        is_password: false,
        enabled: true,
        patterns: Vec::new(),
    };
    let legend = desktop_control::draw_som_overlay(
        &mut rgb,
        200,
        120,
        region,
        &[doc_wrapper, chrome_close, el],
        24,
    );
    assert!(legend.contains("[1] button \"Play\" (50,50)"));
    assert!(!legend.contains("RootWebArea"));
    assert!(!legend.contains("Close"));
    assert!(rgb.iter().any(|&b| b != 0), "overlay should draw visible badge pixels");

    let mut ruler_rgb = vec![0u8; 640 * 400 * 3];
    let big_region = desktop_control::ScreenRect {
        x: 0,
        y: 0,
        width: 1280,
        height: 800,
    };
    desktop_control::draw_coordinate_ruler(&mut ruler_rgb, 640, 400, big_region);
    assert!(ruler_rgb.iter().any(|&b| b != 0), "ruler should draw edge ticks and labels");

    let mut marker_rgb = vec![0u8; 200 * 120 * 3];
    desktop_control::draw_click_marker(&mut marker_rgb, 200, 120, region, 100, 60);
    assert!(marker_rgb.iter().any(|&b| b != 0), "click marker should draw crosshair pixels");

    // Out-of-bounds marker must be ignored safely.
    let mut oob_rgb = vec![0u8; 200 * 120 * 3];
    desktop_control::draw_click_marker(&mut oob_rgb, 200, 120, region, 9999, 9999);
    assert!(oob_rgb.iter().all(|&b| b == 0));

    assert!(desktop_control::should_crop_auto_screenshot_to_window("click_element"));
    assert!(desktop_control::should_crop_auto_screenshot_to_window("keyboard_type"));
    assert!(!desktop_control::should_crop_auto_screenshot_to_window("launch_app"));

    let _ctx = desktop_control::desktop_context_summary(5);
}

#[test]
fn screenshot_resolution_is_80_percent_and_clicks_scale_back() {
    assert_eq!(
        desktop_control::scale_dimensions_percent(1920, 1080, 80),
        (1536, 864)
    );
    assert_eq!(
        desktop_control::scale_dimensions_percent(2560, 1440, 80),
        (2048, 1152)
    );
    assert_eq!(
        desktop_control::scale_dimensions_percent(1366, 768, 80),
        (1093, 614)
    );

    let geom = desktop_control::ScreenshotGeometry {
        img_w: 1536,
        img_h: 864,
        region: desktop_control::ScreenRect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        },
    };
    assert_eq!(
        desktop_control::map_screenshot_point(100, 200, geom),
        (125, 250)
    );
    assert_eq!(
        desktop_control::map_screenshot_point(768, 432, geom),
        (960, 540)
    );
}

#[cfg(target_os = "windows")]
#[test]
fn screenshots_use_smallest_webp_or_jpeg_encoding() {
    let width = 96u32;
    let height = 64u32;
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            rgb.push(((x * 2) % 255) as u8);
            rgb.push(((y * 4) % 255) as u8);
            rgb.push((((x + y) * 3) % 255) as u8);
        }
    }
    let encoded = desktop_control::encode_rgb_screenshot(rgb.clone(), width, height, 65);
    let Ok((bytes, mime, w, h)) = encoded else {
        assert!(encoded.is_ok(), "encoding failed: {encoded:?}");
        return;
    };
    assert_eq!((w, h), (width, height));
    let valid_webp = mime == "image/webp" && bytes.starts_with(b"RIFF");
    let valid_jpeg = mime == "image/jpeg" && bytes.starts_with(&[0xFF, 0xD8]);
    assert!(valid_webp || valid_jpeg, "unexpected mime/magic: {mime}");
    assert!(bytes.len() < rgb.len());
}

#[test]
fn map_screenshot_point_scales_image_and_cropped_coords() {
    let full = desktop_control::ScreenshotGeometry {
        img_w: 1280,
        img_h: 800,
        region: desktop_control::ScreenRect {
            x: 0,
            y: 0,
            width: 2560,
            height: 1600,
        },
    };
    assert_eq!(desktop_control::map_screenshot_point(140, 35, full), (280, 70));
    assert_eq!(
        desktop_control::map_screenshot_point(2000, 900, full),
        (2000, 900)
    );

    let crop = desktop_control::ScreenshotGeometry {
        img_w: 500,
        img_h: 300,
        region: desktop_control::ScreenRect {
            x: 200,
            y: 100,
            width: 1000,
            height: 600,
        },
    };
    assert_eq!(desktop_control::map_screenshot_point(100, 50, crop), (400, 200));
}

#[test]
fn app_index_parses_deduplicates_and_matches_apps() {
    let parsed_array = app_index::parse_start_apps_json(
        r#"[
            {"Name":"Visual Studio Code","AppID":"Microsoft.VisualStudioCode"},
            {"Name":"Spotify","AppID":"SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify"}
        ]"#,
    );
    assert_eq!(parsed_array.len(), 2);
    assert_eq!(
        parsed_array.first().map(|a| a.target.as_str()),
        Some("shell:AppsFolder\\Microsoft.VisualStudioCode")
    );

    let parsed_single = app_index::parse_start_apps_json(
        r#"{"Name":"Discord","AppID":"com.squirrel.Discord.Discord"}"#,
    );
    assert_eq!(parsed_single.len(), 1);

    let mut all = app_index::builtin_windows_apps();
    all.extend(parsed_array);
    all.extend(parsed_single);
    let deduped = app_index::deduplicate_and_sort_apps(all);

    assert_eq!(
        app_index::find_best_mapped_app(&deduped, "Paint").map(|a| a.target),
        Some("mspaint.exe".to_owned())
    );
    assert_eq!(
        app_index::find_best_mapped_app(&deduped, "Calculator").map(|a| a.target),
        Some("calc.exe".to_owned())
    );
    assert_eq!(
        app_index::find_best_mapped_app(&deduped, "visual studio code").map(|a| a.name),
        Some("Visual Studio Code".to_owned())
    );
}

#[test]
fn dxgi_crop_and_scale_bgra_to_rgb_swaps_channels_and_validates_bounds() {
    // 2x2 BGRA image:
    // (0,0) = blue (B=255, G=0, R=0, A=255)
    // (1,0) = green (B=0, G=255, R=0, A=255)
    // (0,1) = red (B=0, G=0, R=255, A=255)
    // (1,1) = white (B=255, G=255, R=255, A=255)
    let bgra = vec![
        255, 0, 0, 255, // (0,0) blue
        0, 255, 0, 255, // (1,0) green
        0, 0, 255, 255, // (0,1) red
        255, 255, 255, 255, // (1,1) white
    ];

    // 1:1 full copy
    let rgb = crate::dxgi_capture::crop_and_scale_bgra_to_rgb(&bgra, 2, 2, 0, 0, 2, 2, 2, 2)
        .unwrap_or_default();
    assert_eq!(
        rgb,
        vec![
            0, 0, 255, // red/green/blue swapped -> blue
            0, 255, 0, // green
            255, 0, 0, // red
            255, 255, 255, // white
        ]
    );

    // 1:1 crop bottom-left pixel (red)
    let cropped = crate::dxgi_capture::crop_and_scale_bgra_to_rgb(&bgra, 2, 2, 0, 1, 1, 1, 1, 1)
        .unwrap_or_default();
    assert_eq!(cropped, vec![255, 0, 0]);

    // 2x downscale to 1x1
    let scaled = crate::dxgi_capture::crop_and_scale_bgra_to_rgb(&bgra, 2, 2, 0, 0, 2, 2, 1, 1)
        .unwrap_or_default();
    assert_eq!(scaled.len(), 3);

    // Out-of-bounds crop rejected
    assert!(crate::dxgi_capture::crop_and_scale_bgra_to_rgb(&bgra, 2, 2, 1, 1, 2, 2, 2, 2).is_err());
    // Buffer too small rejected
    assert!(crate::dxgi_capture::crop_and_scale_bgra_to_rgb(&[0u8; 4], 2, 2, 0, 0, 2, 2, 2, 2).is_err());
}

#[test]
fn warm_turn1_screenshot_cache_invalidates_cleanly() {
    desktop_control::store_warm_screenshot_for_test(vec![1, 2, 3], "image/jpeg", 10, 10, 20, 20);
    assert!(desktop_control::has_warm_screenshot_for_test());

    desktop_control::invalidate_warm_screenshot();
    assert!(!desktop_control::has_warm_screenshot_for_test());

    desktop_control::store_warm_screenshot_for_test(vec![4, 5, 6], "image/webp", 10, 10, 20, 20);
    assert!(desktop_control::has_warm_screenshot_for_test());

    desktop_control::reset_screenshot_cache();
    assert!(!desktop_control::has_warm_screenshot_for_test());
}
