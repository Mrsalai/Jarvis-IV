use super::*;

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
