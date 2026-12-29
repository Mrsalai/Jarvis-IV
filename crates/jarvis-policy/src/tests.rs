use serde_json::json;

use super::*;

#[test]
fn classifies_safe_reversible_and_risky_calls() {
    let settings = JarvisPolicySettings::default();
    let empty = Map::new();

    assert_eq!(
        classify_tool_call("list_windows", &empty, &settings).0,
        ActionTier::Safe
    );
    assert_eq!(
        classify_tool_call("capture_screen", &empty, &settings).0,
        ActionTier::Safe
    );
    assert_eq!(
        classify_tool_call("remember_fact", &empty, &settings).0,
        ActionTier::Reversible
    );
    assert_eq!(
        classify_tool_call("recall_memories", &empty, &settings).0,
        ActionTier::Safe
    );
    assert_eq!(
        classify_tool_call("recognize_song", &empty, &settings).0,
        ActionTier::Reversible
    );
    assert_eq!(
        classify_tool_call("get_now_playing", &empty, &settings).0,
        ActionTier::Safe
    );
    assert_eq!(
        classify_tool_call("forget_memory", &empty, &settings).0,
        ActionTier::Reversible
    );
    assert_eq!(
        classify_tool_call("focus_window", &empty, &settings).0,
        ActionTier::Reversible
    );
    assert_eq!(
        classify_tool_call("close_window", &empty, &settings).0,
        ActionTier::Risky
    );
    assert_eq!(
        classify_tool_call("shell", &empty, &settings).0,
        ActionTier::Risky
    );

    let mut alt_f4 = Map::new();
    alt_f4.insert("keys".to_owned(), json!("Alt+F4"));
    assert_eq!(
        classify_tool_call("keyboard_press", &alt_f4, &settings).0,
        ActionTier::Risky
    );

    let mut safe_key = Map::new();
    safe_key.insert("keys".to_owned(), json!("Ctrl+C"));
    assert_eq!(
        classify_tool_call("keyboard_press", &safe_key, &settings).0,
        ActionTier::Reversible
    );

    let custom = JarvisPolicySettings {
        auto_allow_tools: vec!["shell".to_owned()],
        extra_tier2_tools: vec!["launch_app".to_owned()],
        ..JarvisPolicySettings::default()
    };
    // `auto_allow_tools` skips interactive confirmation via `is_auto_allowed`,
    // without downgrading the inherent ActionTier (so EmergencyStop still blocks it).
    assert!(is_auto_allowed("shell", &custom));
    assert_eq!(
        classify_tool_call("shell", &empty, &custom).0,
        ActionTier::Risky
    );
    assert_eq!(
        classify_tool_call("launch_app", &empty, &custom).0,
        ActionTier::Risky
    );

    let mut mailto = Map::new();
    mailto.insert("target".to_owned(), json!("mailto:test@example.com"));
    let allow_only_notepad = JarvisPolicySettings {
        app_allowlist: vec!["notepad".to_owned()],
        ..JarvisPolicySettings::default()
    };
    assert!(app_list_refusal("launch_app", &mailto, &allow_only_notepad).is_none());
}

#[test]
fn nested_kinds_and_tool_names_are_normalized_before_policy_checks() {
    let settings = JarvisPolicySettings {
        app_denylist: vec!["regedit".to_owned()],
        ..JarvisPolicySettings::default()
    };
    let workflow = json!({
        "kind": " Desktop_Workflow ",
        "payload": {
            "steps": [{ "action": "CLOSE_WINDOW", "title_query": "regedit" }]
        }
    });
    let map = workflow.as_object().cloned().unwrap_or_default();
    assert_eq!(
        classify_tool_call("spawn_background_task", &map, &settings).0,
        ActionTier::Risky
    );
    assert!(app_list_refusal("Launch_App", &json!({"target":"regedit"}).as_object().cloned().unwrap_or_default(), &settings).is_some());

    let slots = json!({
        "kind": "Desktop_Workflow",
        "payload": {
            "slots": [{ "app": "regedit" }]
        }
    });
    let slots_map = slots.as_object().cloned().unwrap_or_default();
    assert!(app_list_refusal("spawn_background_task", &slots_map, &settings).is_some());
}

#[test]
fn app_allowlist_and_denylist_filter_targets() {
    let settings = JarvisPolicySettings {
        app_allowlist: vec!["notepad".to_owned(), "code".to_owned()],
        app_denylist: vec!["powershell".to_owned()],
        ..JarvisPolicySettings::default()
    };

    let mut allowed = Map::new();
    allowed.insert("app".to_owned(), json!("Notepad"));
    assert!(app_list_refusal("launch_app", &allowed, &settings).is_none());

    let mut denied = Map::new();
    denied.insert("app".to_owned(), json!("PowerShell"));
    assert!(app_list_refusal("launch_app", &denied, &settings).is_some());

    let mut unlisted = Map::new();
    unlisted.insert("app".to_owned(), json!("Calculator"));
    assert!(app_list_refusal("launch_app", &unlisted, &settings).is_some());
}

#[test]
fn dangerous_combo_aliases_and_order_are_gated() {
    let settings = JarvisPolicySettings::default();
    for combo in [
        "Alt+F4",
        "F4+LAlt",
        "menu+f4",
        "Meta+L",
        "Ctrl+W",
        "Control+F4",
        "LShift+Delete",
        "RControl+Shift+Escape",
    ] {
        let mut args = Map::new();
        args.insert("combo".to_owned(), json!(combo));
        assert_eq!(
            classify_tool_call("keyboard_press", &args, &settings).0,
            ActionTier::Risky,
            "expected {combo} to be Risky"
        );
    }

    let mut safe_args = Map::new();
    safe_args.insert("combo".to_owned(), json!("Ctrl+C"));
    assert_eq!(
        classify_tool_call("keyboard_press", &safe_args, &settings).0,
        ActionTier::Reversible
    );
}

#[test]
fn target_title_query_and_whitespace_allowlist_handled() {
    let settings = JarvisPolicySettings {
        app_allowlist: vec!["   ".to_owned()],
        app_denylist: vec!["powershell".to_owned()],
        ..JarvisPolicySettings::default()
    };

    let mut ok = Map::new();
    ok.insert("target".to_owned(), json!("notepad"));
    assert!(app_list_refusal("launch_app", &ok, &settings).is_none());

    let mut denied_window = Map::new();
    denied_window.insert("title_query".to_owned(), json!("Windows PowerShell"));
    assert!(app_list_refusal("snap_window", &denied_window, &settings).is_some());
}

#[test]
fn desktop_actions_batch_propagates_risk_and_denylist() {
    let settings = JarvisPolicySettings {
        app_denylist: vec!["powershell".to_owned()],
        ..JarvisPolicySettings::default()
    };

    let mut risky_batch = Map::new();
    risky_batch.insert(
        "steps".to_owned(),
        json!([
            { "action": "focus_window", "title_query": "Notepad" },
            { "action": "keyboard_press", "combo": "F4+Alt" }
        ]),
    );
    assert_eq!(
        classify_tool_call("desktop_actions", &risky_batch, &settings).0,
        ActionTier::Risky
    );

    let mut denied_batch = Map::new();
    denied_batch.insert(
        "steps".to_owned(),
        json!([
            { "action": "launch_app", "target": "powershell" }
        ]),
    );
    assert!(app_list_refusal("desktop_actions", &denied_batch, &settings).is_some());
}

#[test]
fn uia_tools_check_window_not_query_and_forget_memory_is_not_safe() {
    let settings = JarvisPolicySettings {
        app_denylist: vec!["1password".to_owned()],
        app_allowlist: vec!["notepad".to_owned()],
        ..JarvisPolicySettings::default()
    };

    let mut denied_uia = Map::new();
    denied_uia.insert("window".to_owned(), json!("1Password"));
    denied_uia.insert("query".to_owned(), json!("Reveal"));
    assert!(app_list_refusal("click_element", &denied_uia, &settings).is_some());

    let mut allowed_uia = Map::new();
    allowed_uia.insert("window".to_owned(), json!("Notepad"));
    allowed_uia.insert("query".to_owned(), json!("File"));
    assert!(app_list_refusal("click_element", &allowed_uia, &settings).is_none());

    assert_ne!(
        classify_tool_call("forget_memory", &Map::new(), &settings).0,
        ActionTier::Safe
    );
}

#[test]
fn creative_and_multitask_tools_respect_policy() {
    let settings = JarvisPolicySettings {
        app_denylist: vec!["powershell".to_owned()],
        ..JarvisPolicySettings::default()
    };

    assert_eq!(
        classify_tool_call("list_background_tasks", &Map::new(), &settings).0,
        ActionTier::Safe
    );
    assert_eq!(
        classify_tool_call("get_background_task", &Map::new(), &settings).0,
        ActionTier::Safe
    );
    for tool in [
        "draw_shapes",
        "draw_strokes",
        "render_picture",
        "generate_image",
        "arrange_workspace",
        "spawn_background_task",
    ] {
        assert_eq!(
            classify_tool_call(tool, &Map::new(), &settings).0,
            ActionTier::Reversible,
            "{tool} should be Reversible"
        );
    }

    let mut arrange = Map::new();
    arrange.insert(
        "slots".to_owned(),
        json!([{ "app": "Windows PowerShell", "layout": "left" }]),
    );
    assert!(app_list_refusal("arrange_workspace", &arrange, &settings).is_some());
}

#[test]
fn new_system_tools_have_expected_safety_tiers() {
    let settings = JarvisPolicySettings::default();
    let empty = Map::new();
    for safe in [
        "get_system_status",
        "list_monitors",
        "find_files",
        "list_timers",
        "get_clipboard",
    ] {
        assert_eq!(
            classify_tool_call(safe, &empty, &settings).0,
            ActionTier::Safe,
            "{safe} should be Safe"
        );
    }
    assert_eq!(
        classify_tool_call("system_power", &empty, &settings).0,
        ActionTier::Risky
    );
}

#[test]
fn policy_blocks_background_escalation_param_spoofing_and_extra_tier2_safe_tools() {
    let settings = JarvisPolicySettings {
        app_allowlist: vec!["notepad".to_owned()],
        app_denylist: vec!["powershell".to_owned()],
        extra_tier2_tools: vec!["capture_screen".to_owned()],
        ..JarvisPolicySettings::default()
    };

    // extra_tier2_tools must elevate hardcoded Safe tools.
    assert_eq!(
        classify_tool_call("capture_screen", &Map::new(), &settings).0,
        ActionTier::Risky
    );

    // Win+D and Win+M minimize all windows and must be Risky.
    for combo in ["Win+D", "Win+M"] {
        let mut args = Map::new();
        args.insert("combo".to_owned(), json!(combo));
        assert_eq!(
            classify_tool_call("keyboard_press", &args, &settings).0,
            ActionTier::Risky,
            "{combo} should be Risky"
        );
    }

    // spawn_background_task(desktop_workflow) must propagate Risky tier.
    let mut bg_risky = Map::new();
    bg_risky.insert("kind".to_owned(), json!("desktop_workflow"));
    bg_risky.insert(
        "payload".to_owned(),
        json!({ "steps": [{ "action": "keyboard_press", "combo": "Alt+F4" }] }),
    );
    assert_eq!(
        classify_tool_call("spawn_background_task", &bg_risky, &settings).0,
        ActionTier::Risky
    );

    // Parameter precedence spoofing must not bypass denylist/allowlist.
    let mut spoof_launch = Map::new();
    spoof_launch.insert("window".to_owned(), json!("notepad"));
    spoof_launch.insert("target".to_owned(), json!("powershell"));
    assert!(app_list_refusal("launch_app", &spoof_launch, &settings).is_some());

    let mut spoof_close = Map::new();
    spoof_close.insert("window".to_owned(), json!("notepad"));
    spoof_close.insert("title_query".to_owned(), json!("Windows PowerShell"));
    assert!(app_list_refusal("close_window", &spoof_close, &settings).is_some());
    let (_, reason) = classify_tool_call("close_window", &spoof_close, &settings);
    assert!(reason.is_some_and(|r| r.contains("Windows PowerShell")));

    // Quote-wrapped URLs and www. prefixes must be treated consistently as URLs.
    let mut www = Map::new();
    www.insert("target".to_owned(), json!("\"www.example.com\""));
    assert!(app_list_refusal("launch_app", &www, &settings).is_none());
}

#[test]
fn trims_tool_lists_and_prevents_workflow_multikey_smuggling() {
    let settings = JarvisPolicySettings {
        auto_allow_tools: vec!["  focus_window  ".to_owned()],
        extra_tier2_tools: vec!["  capture_screen ".to_owned(), "arrange_workspace".to_owned()],
        app_denylist: vec!["regedit".to_owned()],
        ..JarvisPolicySettings::default()
    };

    assert!(is_auto_allowed("focus_window", &settings));
    assert_eq!(
        classify_tool_call("focus_window", &Map::new(), &settings).0,
        ActionTier::Reversible
    );
    assert_eq!(
        classify_tool_call("capture_screen", &Map::new(), &settings).0,
        ActionTier::Risky
    );

    // Benign `steps` must not shadow risky or denied `slots` in the same payload.
    let smuggled = json!({
        "kind": "desktop_workflow",
        "payload": {
            "steps": [{ "action": "list_windows" }],
            "slots": [{ "target": "regedit", "layout": "left" }]
        }
    });
    let smuggled_map = smuggled.as_object().cloned().unwrap_or_default();
    assert_eq!(
        classify_tool_call("spawn_background_task", &smuggled_map, &settings).0,
        ActionTier::Risky
    );
    assert!(app_list_refusal("spawn_background_task", &smuggled_map, &settings).is_some());
}
