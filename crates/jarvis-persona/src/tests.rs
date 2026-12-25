#[cfg(feature = "harness")]
use rig_core::completion::{CompletionRequest, SystemPrompt as PromptData};
#[cfg(feature = "harness")]
use rig_harness::prelude::*;

use super::*;

#[cfg(feature = "harness")]
#[test]
fn stages_are_ordered_replacing_default_prompt() {
    rig_defaults_test_support::assert_stages_ordered_replacing::<
        rig_basics::prompt::DefaultPromptPlugin,
        _,
    >(JarvisPersonaPlugin);
}

#[test]
fn select_prompt_respects_voice_mode_and_override() {
    let settings = JarvisPersonaSettings::default();
    assert_eq!(
        select_prompt(&settings, VoiceMode(true)),
        JARVIS_VOICE_SYSTEM_PROMPT
    );
    assert_eq!(
        select_prompt(&settings, VoiceMode(false)),
        JARVIS_TEXT_SYSTEM_PROMPT
    );

    let non_concise = JarvisPersonaSettings {
        system_prompt: None,
        voice_concise: false,
    };
    assert_eq!(
        select_prompt(&non_concise, VoiceMode(true)),
        JARVIS_TEXT_SYSTEM_PROMPT
    );

    let custom = JarvisPersonaSettings {
        system_prompt: Some("Custom butler prompt.".to_owned()),
        voice_concise: true,
    };
    assert_eq!(
        select_prompt(&custom, VoiceMode(true)),
        "Custom butler prompt."
    );
}

#[cfg(feature = "harness")]
fn make_app(settings_toml: &str, voice: bool) -> App {
    let mut app = App::new();
    app.insert_resource(Settings::from_toml(settings_toml))
        .add_plugins(AgentPlugin)
        .add_plugins(JarvisPersonaPlugin);
    app.insert_resource(VoiceMode(voice));
    app
}

#[cfg(feature = "harness")]
fn test_model_request(role: &str) -> ModelRequest {
    let mut req = ModelRequest::new(CompletionRequest::new("hello"));
    req.prompt = Some(PromptData {
        role: role.to_owned(),
        sections: Vec::new(),
    });
    req
}

#[cfg(feature = "harness")]
#[test]
fn injects_voice_prompt_when_role_is_empty() {
    let mut app = make_app("", true);
    let call = app
        .world_mut()
        .spawn((test_model_request(""), TurnCall, Admitted))
        .id();
    app.world_mut().run_schedule(AgentPass);
    let role = app
        .world()
        .get::<ModelRequest>(call)
        .and_then(|req| req.prompt.as_ref())
        .map(|prompt| prompt.role.as_str());
    assert_eq!(role, Some(JARVIS_VOICE_SYSTEM_PROMPT));
}

#[cfg(feature = "harness")]
#[test]
fn preserves_existing_role() {
    let mut app = make_app("", true);
    let call = app
        .world_mut()
        .spawn((test_model_request("Agent override"), TurnCall, Admitted))
        .id();
    app.world_mut().run_schedule(AgentPass);
    let role = app
        .world()
        .get::<ModelRequest>(call)
        .and_then(|req| req.prompt.as_ref())
        .map(|prompt| prompt.role.as_str());
    assert_eq!(role, Some("Agent override"));
}
