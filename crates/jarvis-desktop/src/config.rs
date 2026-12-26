//! Settings and audit-log path configuration for `jarvis-desktop`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{OnceLock, RwLock};

use serde::{Deserialize, Serialize};

/// Controls whether AI mouse actions move the user's real cursor directly or use
/// a separate cyan AI cursor indicator and restore the user's cursor afterward.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CursorMode {
    /// Move and click directly with the user's physical cursor.
    #[default]
    Shared,
    /// Show a separate cyan AI cursor overlay and restore the user's cursor after clicks/drags/scrolls.
    Separate,
}

/// Settings read from `[jarvis_desktop]` in `settings.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DesktopControlConfig {
    /// Register and allow desktop control tools when true.
    pub enabled: bool,
    /// Maximum width in pixels for captured screenshots.
    pub screenshot_max_width: u32,
    /// Automatically attach a compact screenshot after UI-changing desktop actions when the screen changes.
    pub auto_screenshot_after_action: bool,
    /// Default desktop-audio listen duration in seconds for song recognition.
    pub listen_seconds: u32,
    /// Optional AudD API key for desktop song recognition.
    /// Falls back to `AUDD_API_KEY` env var, then AudD's trial `"test"` token.
    pub audd_api_key: Option<String>,
    /// Allows destructive desktop actions inside the tool executor itself.
    /// Pair with `[jarvis_policy] allow_risky_actions` for gate confirmation.
    pub allow_risky_actions: bool,
    /// Whether AI mouse actions share the user's cursor or use a separate AI cursor.
    pub cursor_mode: CursorMode,
    /// Key or `+`-separated shortcut that pauses active desktop actions (e.g. `"Escape"`, `"F12"`, `"Pause"`).
    /// Empty string disables the keybind.
    pub interrupt_keybind: String,
    /// If non-empty, only matching application/window names may be launched or targeted.
    pub app_allowlist: Vec<String>,
    /// Applications/windows that may never be launched or targeted.
    pub app_denylist: Vec<String>,
    /// If non-empty, only matching URL hosts may be opened.
    pub url_allowlist: Vec<String>,
    /// URL hosts that may never be opened.
    pub url_denylist: Vec<String>,
}

impl Default for DesktopControlConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            screenshot_max_width: 1024,
            auto_screenshot_after_action: true,
            listen_seconds: 6,
            audd_api_key: None,
            allow_risky_actions: false,
            cursor_mode: CursorMode::Shared,
            interrupt_keybind: "Escape".to_owned(),
            app_allowlist: Vec::new(),
            app_denylist: Vec::new(),
            url_allowlist: Vec::new(),
            url_denylist: Vec::new(),
        }
    }
}

static CURSOR_MODE: AtomicU8 = AtomicU8::new(0);

/// Sets the process-wide AI cursor mode immediately without restarting the agent.
pub fn set_cursor_mode(mode: CursorMode) {
    let val = match mode {
        CursorMode::Shared => 0,
        CursorMode::Separate => 1,
    };
    CURSOR_MODE.store(val, Ordering::SeqCst);
}

/// Returns the currently active process-wide AI cursor mode.
pub fn cursor_mode() -> CursorMode {
    match CURSOR_MODE.load(Ordering::SeqCst) {
        1 => CursorMode::Separate,
        _ => CursorMode::Shared,
    }
}

static AUDIT_LOGS_DIR: OnceLock<RwLock<Option<PathBuf>>> = OnceLock::new();

/// Sets the directory where `desktop_actions.jsonl` is appended.
pub fn set_audit_logs_dir(dir: PathBuf) {
    let cell = AUDIT_LOGS_DIR.get_or_init(|| RwLock::new(None));
    if let Ok(mut guard) = cell.write() {
        *guard = Some(dir);
    }
}

/// Directory holding `desktop_actions.jsonl`.
pub fn audit_logs_dir() -> PathBuf {
    if let Some(cell) = AUDIT_LOGS_DIR.get()
        && let Ok(guard) = cell.read()
        && let Some(dir) = guard.as_ref()
    {
        return dir.clone();
    }
    std::env::temp_dir().join("jarvis-desktop-logs")
}

static PICTURES_DIR: OnceLock<RwLock<Option<PathBuf>>> = OnceLock::new();

/// Sets the directory where rendered or AI-generated pictures are saved.
pub fn set_pictures_dir(dir: PathBuf) {
    let cell = PICTURES_DIR.get_or_init(|| RwLock::new(None));
    if let Ok(mut guard) = cell.write() {
        *guard = Some(dir);
    }
}

/// Directory holding rendered or AI-generated pictures.
pub fn pictures_dir() -> PathBuf {
    if let Some(cell) = PICTURES_DIR.get()
        && let Ok(guard) = cell.read()
        && let Some(dir) = guard.as_ref()
    {
        return dir.clone();
    }
    if let Some(profile) = std::env::var_os("USERPROFILE") {
        return PathBuf::from(profile).join("Pictures").join("JARVIS");
    }
    std::env::temp_dir().join("jarvis-pictures")
}
