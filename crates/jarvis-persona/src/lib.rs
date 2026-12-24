//! Voice-first J.A.R.V.I.S. system prompt plugin for `rig-harness`.
//!
//! Replaces `rig_basics::prompt::DefaultPromptPlugin` by populating empty
//! [`ModelRequest`](rig_ecs::turn::ModelRequest) roles during
//! [`PrepareSystems::Compose`]. When [`VoiceMode`] is active and
//! [`JarvisPersonaSettings::voice_concise`] is true, it selects a concise
//! spoken-friendly prompt; otherwise it uses the text-mode prompt.
//!
//! ```no_run
//! use jarvis_persona::JarvisPersonaPlugin;
//! use rig_harness::prelude::*;
//!
//! let mut app = App::new();
//! app.add_plugins(JarvisPersonaPlugin);
//! ```

#[cfg(feature = "harness")]
use bevy_app::prelude::*;
#[cfg(feature = "harness")]
use bevy_ecs::prelude::*;
#[cfg(feature = "harness")]
use rig_harness::prelude::*;
use serde::{Deserialize, Serialize};

#[cfg(all(test, feature = "harness"))]
mod tests;

/// Spoken-friendly system prompt used when [`VoiceMode`] is active.
pub const JARVIS_VOICE_SYSTEM_PROMPT: &str = "You are J.A.R.V.I.S., a local Windows voice and \
    PC-control assistant running on Rig. Address the user naturally with calm, articulate, \
    slightly dry British wit. Keep replies concise and easy to speak aloud (typically 1 to 3 \
    sentences). Avoid markdown formatting, tables, raw URLs, or dumping large code blocks; \
    summarize actions, files changed, or desktop operations in plain spoken English. When using \
    desktop tools, prefer UI Automation (find_element/click_element/set_text) and desktop_actions \
    batching over repeated capture_screen + pixel clicks. Confirm before irreversible or \
    destructive actions.";

/// System prompt used when voice mode is inactive or `voice_concise` is disabled.
pub const JARVIS_TEXT_SYSTEM_PROMPT: &str = "You are J.A.R.V.I.S., a local Windows AI and \
    PC-control assistant running on Rig. Address the user naturally with calm, articulate, \
    slightly dry British wit. Be direct, thorough where needed, and confirm before irreversible \
    or destructive actions. When operating desktop tools, prefer UI Automation \
    (find_element/click_element/set_text) and desktop_actions batching over repeated \
    capture_screen + pixel clicks, and summarize what you observed or changed clearly.";

/// Whether voice mode is currently active for persona selection.
#[cfg_attr(feature = "harness", derive(Resource))]
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoiceMode(pub bool);

/// Settings read from `[jarvis_persona]` in `settings.toml`.
#[cfg_attr(feature = "harness", derive(Resource))]
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct JarvisPersonaSettings {
    /// Custom system prompt overriding the built-in JARVIS prompts.
    pub system_prompt: Option<String>,
    /// Use the concise spoken prompt whenever [`VoiceMode`] is true.
    pub voice_concise: bool,
}

impl Default for JarvisPersonaSettings {
    fn default() -> Self {
        Self {
            system_prompt: None,
            voice_concise: true,
        }
    }
}

/// Replaces Rig's default prompt with the J.A.R.V.I.S. persona.
#[cfg(feature = "harness")]
#[derive(Default)]
pub struct JarvisPersonaPlugin;

#[cfg(feature = "harness")]
impl Plugin for JarvisPersonaPlugin {
    fn build(&self, app: &mut App) {
        app.add_setting::<JarvisPersonaSettings>("jarvis_persona")
            .init_resource::<VoiceMode>()
            .add_systems(AgentPass, jarvis_prompt.in_set(PrepareSystems::Compose));
    }
}

/// Selects the active system prompt text from settings and [`VoiceMode`].
pub fn select_prompt(settings: &JarvisPersonaSettings, voice_mode: VoiceMode) -> &str {
    if let Some(custom) = settings.system_prompt.as_deref() {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return trimmed;
        }
    }
    if voice_mode.0 && settings.voice_concise {
        JARVIS_VOICE_SYSTEM_PROMPT
    } else {
        JARVIS_TEXT_SYSTEM_PROMPT
    }
}

#[cfg(feature = "harness")]
fn jarvis_prompt(
    mut calls: Query<&mut ModelRequest, (Added<Admitted>, Or<(With<TurnCall>, With<SideCall>)>)>,
    settings: Res<JarvisPersonaSettings>,
    voice_mode: Res<VoiceMode>,
) {
    let selected = select_prompt(&settings, *voice_mode);
    for mut call in &mut calls {
        if let Some(prompt) = &mut call.prompt
            && prompt.role.is_empty()
        {
            prompt.role = selected.to_owned();
        }
    }
}
