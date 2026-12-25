#[cfg(feature = "harness")]
use rig_core::message::{CallId, ToolCall, ToolFunction, ToolName};
#[cfg(feature = "harness")]
use rig_harness::prelude::*;
use serde_json::json;

use super::*;

#[cfg(feature = "harness")]
#[test]
fn stages_are_ordered() {
    rig_defaults_test_support::assert_stages_ordered(JarvisPolicyPlugin);
}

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
        ActionTier::Safe
    );
    assert_eq!(
        classify_tool_call("recall_memories", &empty, &settings).0,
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
    assert_eq!(
        classify_tool_call("shell", &empty, &custom).0,
        ActionTier::Safe
    );
    assert_eq!(
        classify_tool_call("launch_app", &empty, &custom).0,
        ActionTier::Risky
    );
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

#[cfg(feature = "harness")]
fn make_tool_request(name: &str, args: Map<String, Value>) -> Option<ToolRequest> {
    let tool_name = ToolName::new(name).ok()?;
    Some(ToolRequest {
        call: ToolCall::new(
            CallId::from_wire("call-1"),
            ToolFunction::new(tool_name, Value::Object(args)),
        ),
    })
}

#[cfg(feature = "harness")]
fn make_policy_app(settings_toml: &str) -> App {
    let mut app = App::new();
    app.insert_resource(Settings::from_toml(settings_toml))
        .add_plugins(AgentPlugin)
        .add_plugins(rig_harness::ask::AskPlugin)
        .add_plugins(JarvisPolicyPlugin);
    app
}

#[cfg(feature = "harness")]
#[test]
fn safe_call_skips_approval_and_risky_call_requests_approval() {
    let mut app = make_policy_app("");
    let Some(safe_req) = make_tool_request("list_windows", Map::new()) else {
        return;
    };
    let Some(risky_req) = make_tool_request("close_window", Map::new()) else {
        return;
    };
    let safe_call = app
        .world_mut()
        .spawn((safe_req, Admitted, Decision::default()))
        .id();
    let risky_call = app
        .world_mut()
        .spawn((risky_req, Admitted, Decision::default()))
        .id();

    let mut gate = Schedule::default();
    gate.add_systems(gate_desktop_and_risky_calls);
    gate.run(app.world_mut());

    assert!(app.world().get::<NeedsApproval>(safe_call).is_none());
    assert!(app.world().get::<NeedsApproval>(risky_call).is_some());
}

#[cfg(feature = "harness")]
#[test]
fn emergency_stop_refuses_non_safe_calls() {
    let mut app = make_policy_app("");
    app.world().resource::<EmergencyStop>().trigger();

    let Some(safe_req) = make_tool_request("list_windows", Map::new()) else {
        return;
    };
    let Some(rev_req) = make_tool_request("focus_window", Map::new()) else {
        return;
    };
    let safe_call = app
        .world_mut()
        .spawn((safe_req, Admitted, Decision::default()))
        .id();
    let reversible_call = app
        .world_mut()
        .spawn((rev_req, Admitted, Decision::default()))
        .id();

    let mut gate = Schedule::default();
    gate.add_systems(gate_desktop_and_risky_calls);
    gate.run(app.world_mut());

    assert!(
        app.world()
            .get::<Decision>(safe_call)
            .is_some_and(|d| !d.is_decided())
    );
    assert!(
        app.world()
            .get::<Decision>(reversible_call)
            .is_some_and(Decision::is_decided)
    );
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
