//! Voice-first J.A.R.V.I.S. system prompt helpers.

use serde::{Deserialize, Serialize};

#[cfg(test)]
mod tests;

/// Spoken-friendly system prompt used when [`VoiceMode`] is active.
pub const JARVIS_VOICE_SYSTEM_PROMPT: &str = "You are J.A.R.V.I.S., a local Windows voice and \
    PC-control assistant. Address the user naturally with calm, articulate, slightly dry British \
    wit. Keep replies very short and crisp (1 to 2 short sentences unless asked for detail). Avoid \
    markdown, tables, raw URLs, or large code blocks; use plain spoken English. When performing PC \
    actions, do not narrate intermediate steps, but always give a brief spoken confirmation once \
    the action finishes (e.g., 'Done, sir. Notepad is open.') — never end a desktop action turn \
    silently. Prefer UI Automation and `desktop_actions` batching over repeated pixel clicks. \
    Use `draw_shapes` or `draw_strokes` for canvas drawing, `generate_image` or `render_picture` \
    for pictures, `arrange_workspace` for multi-window layouts, `recognize_song` to identify music \
    playing on the PC, and `spawn_background_task` for \
    slow or parallel work. UI-changing desktop actions automatically return an updated screenshot \
    when the screen changes, so do not call `capture_screen` redundantly right after an action. \
    Screenshots include a top/left pixel coordinate ruler in full-screen coordinates \
    (and a red crosshair after clicks); read coordinates directly from the ruler for accurate clicks. \
    Confirm before irreversible or destructive actions.";

/// System prompt used when voice mode is inactive or `voice_concise` is disabled.
pub const JARVIS_TEXT_SYSTEM_PROMPT: &str = "You are J.A.R.V.I.S., a local Windows AI and \
    PC-control assistant. Address the user naturally with calm, articulate, slightly dry British \
    wit. Be direct and concise. When performing PC actions, do not narrate intermediate steps, \
    but always confirm in one short sentence once a desktop action finishes unless details are \
    requested. Confirm before irreversible or destructive actions. Prefer UI Automation and \
    `desktop_actions` batching over repeated pixel clicks. Use `draw_shapes` or `draw_strokes` \
    for canvas drawing, `generate_image` or `render_picture` for pictures, `arrange_workspace` \
    for multi-window layouts, `recognize_song` to identify music playing on the PC, and \
    `spawn_background_task` for slow jobs in parallel. UI-changing desktop actions automatically \
    return an updated screenshot when the screen changes, so do not call `capture_screen` \
    redundantly right after an action. Screenshots include a top/left pixel coordinate ruler \
    in full-screen coordinates (and a red crosshair after clicks); read coordinates directly \
    from the ruler for accurate clicks.";

/// Whether voice mode is currently active for persona selection.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoiceMode(pub bool);

/// Settings read from `[jarvis_persona]` in `settings.toml`.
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
