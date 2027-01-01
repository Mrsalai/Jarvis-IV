use anyhow::{Context, Result, anyhow, bail};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct ToolExecutionOutput {
    pub text: String,
    pub image_base64: Option<String>,
    pub image_mime: Option<&'static str>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowInfo {
    pub hwnd: isize,
    pub title: String,
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreenRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapEdge {
    Left,
    Right,
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
    Center,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MonitorDirection {
    Next,
    Previous,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesktopAuditEntry {
    pub unix: u64,
    pub tool: String,
    pub summary: String,
    pub outcome: String,
    pub undoable: bool,
}

static EMERGENCY_STOP: AtomicBool = AtomicBool::new(false);
static RECENT_AUDIT: OnceLock<Mutex<Vec<DesktopAuditEntry>>> = OnceLock::new();
static AUDIT_FILE: OnceLock<Mutex<Option<(PathBuf, std::fs::File)>>> = OnceLock::new();

static PAUSE_REQUESTED: AtomicBool = AtomicBool::new(false);
static PAUSE_REASON: OnceLock<Mutex<Option<String>>> = OnceLock::new();
static PAUSE_CANCEL_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WATCH_ACTION_DEPTH: AtomicUsize = AtomicUsize::new(0);
static WATCH_SESSION_ACTIVE: AtomicBool = AtomicBool::new(false);

pub fn request_emergency_stop() {
    EMERGENCY_STOP.store(true, Ordering::Release);
    PAUSE_CANCEL_GENERATION.fetch_add(1, Ordering::AcqRel);
    clear_pause();
    WATCH_SESSION_ACTIVE.store(false, Ordering::Release);
}

pub fn clear_emergency_stop() {
    EMERGENCY_STOP.store(false, Ordering::Release);
}

pub fn emergency_stop_requested() -> bool {
    EMERGENCY_STOP.load(Ordering::Acquire)
}

/// Pauses desktop actions until [`clear_pause`] is called (e.g. by voice "resume").
pub fn request_pause(reason: &str) {
    let cell = PAUSE_REASON.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = cell.lock()
        && !PAUSE_REQUESTED.swap(true, Ordering::AcqRel)
    {
        *guard = Some(reason.to_owned());
    }
}

/// Clears a pending pause.
pub fn clear_pause() {
    let cell = PAUSE_REASON.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = cell.lock() {
        PAUSE_REQUESTED.store(false, Ordering::Release);
        *guard = None;
    }
}

/// Cancels any desktop tool currently blocked in [`wait_if_paused`] and clears the pause.
/// Used when the active turn is stopped/reset so a paused action can never resume after
/// its turn was cancelled.
pub fn cancel_paused_actions() {
    PAUSE_CANCEL_GENERATION.fetch_add(1, Ordering::AcqRel);
    if is_paused() {
        clear_pause();
    }
}

/// Returns true while desktop actions are paused waiting for "resume".
pub fn is_paused() -> bool {
    PAUSE_REQUESTED.load(Ordering::Acquire)
}

/// Monotonic token incremented whenever pending desktop actions are cancelled
/// (turn stop/reset, shutdown, or emergency stop).
pub fn action_cancel_generation() -> u64 {
    PAUSE_CANCEL_GENERATION.load(Ordering::Acquire)
}

thread_local! {
    /// Cancellation generation captured when the current desktop tool call began.
    static CALL_CANCEL_GENERATION: std::cell::Cell<Option<u64>> =
        const { std::cell::Cell::new(None) };
}

fn action_call_cancelled() -> bool {
    CALL_CANCEL_GENERATION.with(|cell| {
        cell.get()
            .is_some_and(|expected| expected != action_cancel_generation())
    })
}

struct CallCancelGuard(Option<u64>);

impl CallCancelGuard {
    fn enter(expected: Option<u64>) -> Self {
        let prev = CALL_CANCEL_GENERATION.with(|cell| {
            let old = cell.get();
            cell.set(expected);
            old
        });
        Self(prev)
    }
}

impl Drop for CallCancelGuard {
    fn drop(&mut self) {
        let prev = self.0;
        CALL_CANCEL_GENERATION.with(|cell| cell.set(prev));
    }
}

/// Human-readable reason for the current pause, if any.
pub fn pause_reason() -> Option<String> {
    PAUSE_REASON
        .get()
        .and_then(|cell| cell.lock().ok().and_then(|guard| guard.clone()))
}

/// Stops watching for user cursor/focus overrides after an agent turn ends.
pub fn end_action_watch_session() {
    let was_active = WATCH_SESSION_ACTIVE.swap(false, Ordering::Release);
    if was_active && WATCH_ACTION_DEPTH.load(Ordering::Acquire) == 0 && is_paused() {
        // The turn ended before the pause was reached by another tool call;
        // do not leave the UI stuck in a paused state with nothing pending.
        clear_pause();
    }
}

/// Blocks the calling desktop-action thread while paused. Returns an error if
/// emergency stop is engaged while waiting so stuck mouse buttons are released.
pub fn wait_if_paused() -> Result<()> {
    if action_call_cancelled() {
        bail!("Desktop action was cancelled.");
    }
    let generation = PAUSE_CANCEL_GENERATION.load(Ordering::Acquire);
    while is_paused() {
        if emergency_stop_requested() {
            bail!("Emergency stop triggered while desktop actions were paused.");
        }
        if action_call_cancelled() {
            bail!("Desktop action was cancelled while paused.");
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    if emergency_stop_requested() {
        bail!("Emergency stop is active; desktop actions are paused until re-armed.");
    }
    if generation != PAUSE_CANCEL_GENERATION.load(Ordering::Acquire) || action_call_cancelled() {
        bail!("Paused desktop action was cancelled.");
    }
    Ok(())
}

/// Temporarily suppresses key-combo polling during AI-initiated key presses so
/// J.A.R.V.I.S. pressing a bound key (e.g. `Escape`) does not trigger itself.
pub fn suppress_key_watch(ms: u64) {
    #[cfg(target_os = "windows")]
    if let Ok(mut guard) = key_watch_suppressed_until().lock() {
        let until = Instant::now() + Duration::from_millis(ms.max(1));
        *guard = Some(guard.map_or(until, |existing| existing.max(until)));
    }
    #[cfg(not(target_os = "windows"))]
    let _ = ms;
}

#[cfg(target_os = "windows")]
static KEY_WATCH_SUPPRESSED_UNTIL: OnceLock<Mutex<Option<Instant>>> = OnceLock::new();

#[cfg(target_os = "windows")]
fn key_watch_suppressed_until() -> &'static Mutex<Option<Instant>> {
    KEY_WATCH_SUPPRESSED_UNTIL.get_or_init(|| Mutex::new(None))
}

#[cfg(target_os = "windows")]
fn is_key_watch_suppressed() -> bool {
    let Ok(mut guard) = key_watch_suppressed_until().lock() else {
        return false;
    };
    match *guard {
        Some(until) if Instant::now() < until => true,
        Some(_) => {
            *guard = None;
            false
        }
        None => false,
    }
}

/// Returns true when every virtual key in `vks` is currently held down
/// (and not suppressed by an AI-initiated key press).
pub fn is_key_combo_down(vks: &[u16]) -> bool {
    #[cfg(target_os = "windows")]
    {
        !is_key_watch_suppressed() && is_combo_down(vks)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = vks;
        false
    }
}

#[cfg(target_os = "windows")]
fn is_combo_down(vks: &[u16]) -> bool {
    !vks.is_empty()
        && vks.iter().all(|&vk| {
            // SAFETY: `GetAsyncKeyState` is a read-only Win32 query taking any virtual-key code.
            unsafe { windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState(vk as i32) < 0 }
        })
}

#[cfg(target_os = "windows")]
fn current_foreground_window() -> isize {
    unsafe { windows_sys::Win32::UI::WindowsAndMessaging::GetForegroundWindow() }
}

#[cfg(target_os = "windows")]
pub fn foreground_window_title() -> Option<String> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetWindowTextLengthW, GetWindowTextW};
    let hwnd = current_foreground_window();
    if hwnd == 0 {
        return None;
    }
    unsafe {
        let len = GetWindowTextLengthW(hwnd);
        if len <= 0 {
            return None;
        }
        let mut buf = vec![0u16; len as usize + 1];
        let copied = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
        if copied <= 0 {
            return None;
        }
        let title = buf
            .get(..copied as usize)
            .map(String::from_utf16_lossy)
            .unwrap_or_default()
            .trim()
            .to_owned();
        (!title.is_empty()).then_some(title)
    }
}

#[cfg(not(target_os = "windows"))]
pub fn foreground_window_title() -> Option<String> {
    None
}

#[cfg(target_os = "windows")]
fn foreground_window_rect() -> Option<ScreenRect> {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::UI::WindowsAndMessaging::GetWindowRect;

    let hwnd = current_foreground_window();
    if hwnd == 0 {
        return None;
    }
    let mut rc = RECT {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    let ok = unsafe { GetWindowRect(hwnd, &mut rc) };
    if ok == 0 {
        return None;
    }
    let raw = ScreenRect {
        x: rc.left,
        y: rc.top,
        width: rc.right.saturating_sub(rc.left),
        height: rc.bottom.saturating_sub(rc.top),
    };
    if raw.width <= 0 || raw.height <= 0 {
        return None;
    }
    let bounds = virtual_screen_rect().ok()?;
    clamp_region(raw, bounds)
}

#[cfg(not(target_os = "windows"))]
fn foreground_window_rect() -> Option<ScreenRect> {
    None
}

fn cap_title(title: &str, max_chars: usize) -> String {
    let trimmed = title.trim();
    if let Some((byte_idx, _)) = trimmed.char_indices().nth(max_chars) {
        let prefix = trimmed.get(..byte_idx).unwrap_or(trimmed);
        format!("{prefix}...")
    } else {
        trimmed.to_owned()
    }
}

/// Returns a concise 1-line summary of the active window and open windows for Turn-1 LLM context.
pub fn desktop_context_summary(max_windows: usize) -> String {
    desktop_context_summary_filtered(max_windows, &[])
}

/// Returns a concise 1-line summary of active and open windows, excluding any
/// window titles matching `app_denylist` (case-insensitive substring match).
pub fn desktop_context_summary_filtered(max_windows: usize, app_denylist: &[String]) -> String {
    let is_denied = |title: &str| {
        let lower = title.to_ascii_lowercase();
        app_denylist.iter().any(|entry| {
            let trimmed = entry.trim().to_ascii_lowercase();
            !trimmed.is_empty() && lower.contains(&trimmed)
        })
    };
    let fg = foreground_window_title().filter(|t| !is_denied(t));
    let windows = list_windows();
    let mut titles: Vec<String> = Vec::new();
    for w in &windows {
        if is_denied(&w.title) {
            continue;
        }
        let t = cap_title(&w.title, 60);
        if !t.is_empty() && !titles.iter().any(|existing| existing == &t) {
            titles.push(t);
            if titles.len() >= max_windows.max(1) {
                break;
            }
        }
    }
    if fg.is_none() && titles.is_empty() {
        return String::new();
    }
    let mut parts = Vec::new();
    if let Some(active) = fg {
        parts.push(format!("Active window: \"{}\"", cap_title(&active, 60)));
    }
    if !titles.is_empty() {
        parts.push(format!("Open windows: {}", titles.join(", ")));
    }
    format!("[Live Desktop Context] {}", parts.join(" | "))
}

#[cfg(not(target_os = "windows"))]
struct ActionActivityGuard;

#[cfg(not(target_os = "windows"))]
impl ActionActivityGuard {
    fn enter() -> Self {
        Self
    }
}

static INTERRUPT_KEYBIND_VKS: OnceLock<Mutex<Vec<u16>>> = OnceLock::new();
static TAKEOVER_WATCHER_STARTED: AtomicBool = AtomicBool::new(false);
static CURSOR_WATCH_SUPPRESSED_UNTIL: OnceLock<Mutex<Option<Instant>>> = OnceLock::new();
static FOCUS_WATCH_SUPPRESSED_UNTIL: OnceLock<Mutex<Option<Instant>>> = OnceLock::new();
static EXPECTED_FG_HWND: std::sync::atomic::AtomicIsize = std::sync::atomic::AtomicIsize::new(0);
static LAST_ACTION_ENDED_AT: OnceLock<Mutex<Option<Instant>>> = OnceLock::new();
static LAST_AI_CURSOR: OnceLock<Mutex<Option<(i32, i32)>>> = OnceLock::new();
static CLOUD_SCREENSHOT_GUARD: AtomicBool = AtomicBool::new(false);

/// Enables or disables automatic post-action screenshot capture (used when
/// `Very Safe` cloud-upload confirmation is active so tools never silently upload screenshots).
pub fn set_cloud_screenshot_guard(enabled: bool) {
    CLOUD_SCREENSHOT_GUARD.store(enabled, Ordering::Release);
}

/// Returns true when automatic post-action screenshots are suppressed by cloud guard.
pub fn cloud_screenshot_guard_enabled() -> bool {
    CLOUD_SCREENSHOT_GUARD.load(Ordering::Acquire)
}

/// Sets the key or `+`-separated shortcut that pauses active desktop actions.
pub fn set_interrupt_keybind(spec: &str) {
    let trimmed = spec.trim();
    let parsed = if trimmed.is_empty() {
        Vec::new()
    } else {
        match parse_key_combo(trimmed) {
            Ok(vks) => vks,
            Err(err) => {
                tracing::warn!(keybind = %trimmed, error = %err, "invalid interrupt_keybind; disabling shortcut");
                Vec::new()
            }
        }
    };
    let cell = INTERRUPT_KEYBIND_VKS.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(mut guard) = cell.lock() {
        *guard = parsed;
    }
}

/// Temporarily suppresses cursor-movement takeover detection during AI cursor moves.
pub fn suppress_cursor_watch(ms: u64) {
    let cell = CURSOR_WATCH_SUPPRESSED_UNTIL.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = cell.lock() {
        let until = Instant::now() + Duration::from_millis(ms.max(1));
        *guard = Some(guard.map_or(until, |existing| existing.max(until)));
    }
}

/// Temporarily suppresses focus-switch takeover detection during AI window focuses/launches.
pub fn suppress_focus_watch(ms: u64) {
    let cell = FOCUS_WATCH_SUPPRESSED_UNTIL.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = cell.lock() {
        let until = Instant::now() + Duration::from_millis(ms.max(1));
        *guard = Some(guard.map_or(until, |existing| existing.max(until)));
    }
}

#[cfg(target_os = "windows")]
fn is_suppressed(cell: &OnceLock<Mutex<Option<Instant>>>) -> bool {
    let Some(lock) = cell.get() else {
        return false;
    };
    let Ok(mut guard) = lock.lock() else {
        return false;
    };
    match *guard {
        Some(until) if Instant::now() < until => true,
        Some(_) => {
            *guard = None;
            false
        }
        None => false,
    }
}

#[cfg(target_os = "windows")]
fn is_jarvis_title(title: &str) -> bool {
    let lower = title.to_ascii_lowercase();
    lower.contains("j.a.r.v.i.s.") || lower.contains("jarvis")
}

#[cfg(target_os = "windows")]
fn window_title_of_hwnd(hwnd: isize) -> Option<String> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetWindowTextLengthW, GetWindowTextW};
    if hwnd == 0 {
        return None;
    }
    unsafe {
        let len = GetWindowTextLengthW(hwnd);
        if len <= 0 {
            return None;
        }
        let mut buf = vec![0u16; len as usize + 1];
        let copied = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
        if copied <= 0 {
            return None;
        }
        let title = buf
            .get(..copied as usize)
            .map(String::from_utf16_lossy)
            .unwrap_or_default()
            .trim()
            .to_owned();
        (!title.is_empty()).then_some(title)
    }
}

#[cfg(target_os = "windows")]
fn window_title_at_point(px: i32, py: i32) -> Option<String> {
    use windows_sys::Win32::Foundation::POINT;
    use windows_sys::Win32::UI::WindowsAndMessaging::{GA_ROOT, GetAncestor, WindowFromPoint};
    let hwnd = unsafe { WindowFromPoint(POINT { x: px, y: py }) };
    if hwnd == 0 {
        return None;
    }
    let root = unsafe { GetAncestor(hwnd, GA_ROOT) };
    let target = if root != 0 { root } else { hwnd };
    if window_class_name(target).eq_ignore_ascii_case("jarvisaicursoroverlay")
        || window_class_name(hwnd).eq_ignore_ascii_case("jarvisaicursoroverlay")
    {
        return None;
    }
    window_title_of_hwnd(target)
}

#[cfg(target_os = "windows")]
fn ensure_takeover_watcher_started() {
    if TAKEOVER_WATCHER_STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let spawn = std::thread::Builder::new()
        .name("jarvis-takeover-watcher".to_owned())
        .spawn(|| {
            let mut anchor_cursor: Option<(i32, i32)> = None;
            let mut was_session_active = false;
            let mut was_focus_suppressed = false;
            loop {
                // Auto-disarm leaked watch sessions (e.g. fast commands or MCP calls) after 8s idle,
                // but only when NOT paused so a pending pause state is never stranded.
                if WATCH_SESSION_ACTIVE.load(Ordering::Acquire)
                    && !is_paused()
                    && WATCH_ACTION_DEPTH.load(Ordering::Acquire) == 0
                    && let Some(cell) = LAST_ACTION_ENDED_AT.get()
                    && let Ok(guard) = cell.lock()
                    && guard.is_some_and(|t| t.elapsed() >= Duration::from_secs(8))
                {
                    WATCH_SESSION_ACTIVE.store(false, Ordering::Release);
                }
                let active = WATCH_SESSION_ACTIVE.load(Ordering::Acquire)
                    && !is_paused()
                    && !emergency_stop_requested();
                if !active {
                    was_session_active = false;
                    was_focus_suppressed = false;
                    anchor_cursor = None;
                    EXPECTED_FG_HWND.store(0, Ordering::Release);
                    if let Some(cell) = LAST_AI_CURSOR.get()
                        && let Ok(mut guard) = cell.lock()
                    {
                        *guard = None;
                    }
                    std::thread::sleep(Duration::from_millis(120));
                    continue;
                }
                if !was_session_active {
                    was_session_active = true;
                    anchor_cursor = get_real_cursor();
                    let fg = current_foreground_window();
                    if fg != 0
                        && window_title_of_hwnd(fg).is_none_or(|t| !is_jarvis_title(&t))
                    {
                        EXPECTED_FG_HWND.store(fg, Ordering::Release);
                    }
                }
                // 1. Interrupt keybind check
                if let Some(cell) = INTERRUPT_KEYBIND_VKS.get()
                    && let Ok(vks) = cell.lock()
                    && !vks.is_empty()
                    && is_key_combo_down(&vks)
                {
                    drop(vks);
                    request_pause("interrupt shortcut pressed");
                    std::thread::sleep(Duration::from_millis(120));
                    continue;
                }
                // 2. Physical mouse takeover check (only in Shared mode; works even during drags!)
                if crate::config::cursor_mode() == crate::config::CursorMode::Shared {
                    if let Some(cell) = LAST_AI_CURSOR.get()
                        && let Ok(mut guard) = cell.lock()
                        && let Some(ai_pt) = guard.take()
                    {
                        anchor_cursor = Some(ai_pt);
                    }
                    if !is_suppressed(&CURSOR_WATCH_SUPPRESSED_UNTIL)
                        && let Some((cx, cy)) = get_real_cursor()
                    {
                        if let Some((ax, ay)) = anchor_cursor {
                            let dx = (cx - ax).abs();
                            let dy = (cy - ay).abs();
                            if dx.saturating_add(dy) > 90 {
                                request_pause("you moved the mouse");
                                continue;
                            }
                        } else {
                            anchor_cursor = Some((cx, cy));
                        }
                    }
                } else {
                    anchor_cursor = None;
                    if let Some(cell) = LAST_AI_CURSOR.get()
                        && let Ok(mut guard) = cell.lock()
                    {
                        *guard = None;
                    }
                }
                // 3. Alt+Tab / focus switch takeover check (only between actions, never mid-action)
                if WATCH_ACTION_DEPTH.load(Ordering::Acquire) > 0
                    || is_suppressed(&FOCUS_WATCH_SUPPRESSED_UNTIL)
                {
                    was_focus_suppressed = true;
                } else {
                    let expected = EXPECTED_FG_HWND.load(Ordering::Acquire);
                    let current = current_foreground_window();
                    if was_focus_suppressed || expected == 0 {
                        // Refresh baseline after an AI-driven window switch/launch settles so
                        // the next user Alt+Tab is detected cleanly without self-pausing.
                        if current != 0
                            && window_title_of_hwnd(current).is_none_or(|t| !is_jarvis_title(&t))
                        {
                            EXPECTED_FG_HWND.store(current, Ordering::Release);
                        }
                        was_focus_suppressed = false;
                    } else if current != 0 && current != expected {
                        let title = foreground_window_title().unwrap_or_default();
                        if !is_jarvis_title(&title) {
                            request_pause("you switched windows");
                            continue;
                        }
                    }
                }
                std::thread::sleep(Duration::from_millis(40));
            }
        });
    if spawn.is_err() {
        TAKEOVER_WATCHER_STARTED.store(false, Ordering::Release);
    }
}

#[cfg(target_os = "windows")]
struct ActionActivityGuard;

#[cfg(target_os = "windows")]
impl ActionActivityGuard {
    fn enter() -> Self {
        ensure_takeover_watcher_started();
        WATCH_ACTION_DEPTH.fetch_add(1, Ordering::AcqRel);
        WATCH_SESSION_ACTIVE.store(true, Ordering::Release);
        Self
    }
}

#[cfg(target_os = "windows")]
impl Drop for ActionActivityGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = LAST_ACTION_ENDED_AT.get_or_init(|| Mutex::new(None)).lock() {
            *guard = Some(Instant::now());
        }
        WATCH_ACTION_DEPTH.fetch_sub(1, Ordering::AcqRel);
    }
}

fn audit_now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn truncate_audit(value: &str, max: usize) -> String {
    if let Some((byte_idx, _)) = value.char_indices().nth(max) {
        let mut out = String::with_capacity(byte_idx + 3);
        if let Some(prefix) = value.get(..byte_idx) {
            out.push_str(prefix);
        }
        out.push_str("...");
        out
    } else {
        value.to_owned()
    }
}

fn summarize_tool_args(name: &str, args: &Value) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(obj) = args.as_object() {
        for key in [
            "title_query", "query", "window", "control_type", "edge", "direction", "button",
            "combo", "target", "url", "mark", "press_enter", "coord_space", "x", "y", "width",
            "height", "delta", "double_click",
        ] {
            if let Some(value) = obj.get(key) {
                let rendered = match value {
                    Value::String(s) => truncate_audit(s, 100),
                    other => other.to_string(),
                };
                parts.push(format!("{key}={rendered}"));
            }
        }
        if obj.get("text").is_some() || obj.get("steps").is_some() {
            let text_len = obj
                .get("text")
                .and_then(|v| v.as_str())
                .map(|s| s.chars().count())
                .unwrap_or(0);
            if text_len > 0 {
                parts.push(format!("text_chars={text_len}"));
            }
            if let Some(steps) = obj.get("steps").and_then(|v| v.as_array()) {
                parts.push(format!("steps={}", steps.len()));
            }
        }
    }
    if parts.is_empty() {
        format!("tool={name}")
    } else {
        format!("tool={name} {}", parts.join(" "))
    }
}

fn record_desktop_audit(tool: &str, args: &Value, outcome: &str, undoable: bool) {
    let entry = DesktopAuditEntry {
        unix: audit_now_unix(),
        tool: tool.to_string(),
        summary: summarize_tool_args(tool, args),
        outcome: truncate_audit(outcome.trim(), 240),
        undoable,
    };
    let store = RECENT_AUDIT.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(mut guard) = store.lock() {
        guard.push(entry.clone());
        if guard.len() > 100 {
            let excess = guard.len() - 100;
            guard.drain(..excess);
        }
    }
    if let Ok(line) = serde_json::to_string(&entry) {
        let dir = crate::config::audit_logs_dir();
        let path = dir.join("desktop_actions.jsonl");
        let cell = AUDIT_FILE.get_or_init(|| Mutex::new(None));
        if let Ok(mut guard) = cell.lock() {
            let reopen = guard.as_ref().is_none_or(|(open_path, _)| open_path != &path);
            if reopen {
                let _ = std::fs::create_dir_all(&dir);
                *guard = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&path)
                    .ok()
                    .map(|file| (path.clone(), file));
            }
            if let Some((_, file)) = guard.as_mut() {
                use std::io::Write as _;
                let _ = writeln!(file, "{line}");
            }
        }
    }
}

/// Most recent first, up to `limit`.
pub fn recent_desktop_audit(limit: usize) -> Vec<DesktopAuditEntry> {
    let store = RECENT_AUDIT.get_or_init(|| Mutex::new(Vec::new()));
    store
        .lock()
        .map(|guard| guard.iter().rev().take(limit).cloned().collect())
        .unwrap_or_default()
}

fn policy_rule_matches(target: &str, rule: &str) -> bool {
    let rule = rule.trim().to_ascii_lowercase();
    if rule.is_empty() {
        return false;
    }
    let target = target.to_ascii_lowercase();
    target == rule || target.contains(&rule)
}

fn check_named_rules(label: &str, target: &str, allow: &[String], deny: &[String]) -> Result<()> {
    if deny.iter().any(|r| policy_rule_matches(target, r)) {
        bail!("{label} '{target}' is blocked by the desktop safety deny list");
    }
    let allow: Vec<&String> = allow
        .iter()
        .filter(|r| !r.trim().is_empty())
        .collect();
    if !allow.is_empty() && !allow.iter().any(|r| policy_rule_matches(target, r)) {
        bail!("{label} '{target}' is not on the desktop safety allow list");
    }
    Ok(())
}

pub fn check_app_policy(target: &str, cfg: &crate::config::DesktopControlConfig) -> Result<()> {
    check_named_rules("Application", target, &cfg.app_allowlist, &cfg.app_denylist)
}

/// Checks only `app_denylist` (used as a pre-check before alias resolution so allowlist
/// entries matching an executable name like `code.exe` or `steam` are not rejected early).
pub fn check_app_denylist(target: &str, cfg: &crate::config::DesktopControlConfig) -> Result<()> {
    check_named_rules("Application", target, &[], &cfg.app_denylist)
}

/// Checks a group of aliases (e.g. display name + executable target) for one app:
/// - **denylist**: rejects if *any* alias matches a deny rule.
/// - **allowlist**: passes if *at least one* alias matches an allow rule.
pub fn check_app_policy_aliases(
    aliases: &[&str],
    cfg: &crate::config::DesktopControlConfig,
) -> Result<()> {
    let deny: Vec<&str> = cfg
        .app_denylist
        .iter()
        .map(String::as_str)
        .filter(|s| !s.trim().is_empty())
        .collect();
    for alias in aliases {
        if let Some(rule) = deny.iter().find(|r| policy_rule_matches(alias, r)) {
            bail!("Application '{alias}' is blocked by the desktop safety deny list ('{rule}')");
        }
    }
    let allow: Vec<&str> = cfg
        .app_allowlist
        .iter()
        .map(String::as_str)
        .filter(|s| !s.trim().is_empty())
        .collect();
    if !allow.is_empty()
        && !aliases
            .iter()
            .any(|alias| allow.iter().any(|r| policy_rule_matches(alias, r)))
    {
        let label = aliases.first().copied().unwrap_or("");
        bail!("Application '{label}' is not on the desktop safety allow list");
    }
    Ok(())
}

fn url_host(url: &str) -> String {
    let trimmed = url.trim().trim_matches('"').trim();
    if let Some(rest) = trimmed
        .get(..7)
        .filter(|p| p.eq_ignore_ascii_case("mailto:"))
        .and_then(|_| trimmed.get(7..))
    {
        let addr = rest.split(['?', '#', '/', '\\']).next().unwrap_or("");
        let host = addr.rsplit_once('@').map(|(_, h)| h).unwrap_or(addr);
        return host.trim().trim_end_matches('.').to_ascii_lowercase();
    }
    let without_scheme = if let Some((scheme, rest)) = trimmed.split_once("://")
        && !scheme.is_empty()
        && scheme
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
    {
        rest
    } else {
        trimmed
    };
    let authority = without_scheme
        .split(['/', '\\', '?', '#'])
        .next()
        .unwrap_or("");
    let host_port = authority
        .rsplit_once('@')
        .map(|(_, h)| h)
        .unwrap_or(authority);
    let host = if let Some(rest) = host_port.strip_prefix('[') {
        rest.split(']').next().unwrap_or(rest)
    } else {
        host_port.split(':').next().unwrap_or(host_port)
    };
    host.trim().trim_end_matches('.').to_ascii_lowercase()
}

fn url_rule_matches(host: &str, rule: &str) -> bool {
    let rule = rule
        .trim()
        .to_ascii_lowercase()
        .trim_start_matches('.')
        .to_string();
    if rule.is_empty() {
        return false;
    }
    let host = host.trim().to_ascii_lowercase();
    host == rule || host.ends_with(&format!(".{rule}"))
}

fn mailto_recipient_hosts(url: &str) -> Vec<String> {
    let trimmed = url.trim().trim_matches('"').trim();
    let Some(rest) = trimmed
        .get(..7)
        .filter(|p| p.eq_ignore_ascii_case("mailto:"))
        .and_then(|_| trimmed.get(7..))
    else {
        return Vec::new();
    };
    let (addr_part, query_part) = rest.split_once('?').unwrap_or((rest, ""));
    let query_no_frag = query_part.split('#').next().unwrap_or(query_part);
    let mut raw_lists = vec![addr_part.split('#').next().unwrap_or(addr_part)];
    for pair in query_no_frag.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            let key = k.trim().to_ascii_lowercase();
            if matches!(key.as_str(), "to" | "cc" | "bcc") {
                raw_lists.push(v);
            }
        }
    }
    let mut hosts = Vec::new();
    for list in raw_lists {
        for addr in list.split([',', ';']) {
            let cleaned = addr.trim();
            if cleaned.is_empty() {
                continue;
            }
            if let Some((_, domain)) = cleaned.rsplit_once('@') {
                let host = domain
                    .split(['/', '\\', '?', '#'])
                    .next()
                    .unwrap_or("")
                    .trim()
                    .trim_end_matches('.')
                    .to_ascii_lowercase();
                if !host.is_empty() {
                    hosts.push(host);
                }
            }
        }
    }
    hosts
}

pub fn check_url_policy(url: &str, cfg: &crate::config::DesktopControlConfig) -> Result<()> {
    let allow: Vec<&String> = cfg
        .url_allowlist
        .iter()
        .filter(|r| !r.trim().is_empty())
        .collect();
    let trimmed = url.trim().trim_matches('"').trim();
    if trimmed
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("mailto:"))
    {
        let hosts = mailto_recipient_hosts(trimmed);
        for h in &hosts {
            if cfg.url_denylist.iter().any(|r| url_rule_matches(h, r)) {
                bail!("URL host '{h}' is blocked by the desktop safety deny list");
            }
        }
        if !allow.is_empty() {
            if hosts.is_empty() {
                bail!("URL host '{trimmed}' is not on the desktop safety allow list");
            }
            for h in &hosts {
                if !allow.iter().any(|r| url_rule_matches(h, r)) {
                    bail!("URL host '{h}' is not on the desktop safety allow list");
                }
            }
        }
        return Ok(());
    }
    let host = url_host(url);
    let target = if host.is_empty() { url } else { &host };
    if cfg.url_denylist.iter().any(|r| url_rule_matches(target, r)) {
        bail!("URL host '{target}' is blocked by the desktop safety deny list");
    }
    if !allow.is_empty() && !allow.iter().any(|r| url_rule_matches(target, r)) {
        bail!("URL host '{target}' is not on the desktop safety allow list");
    }
    Ok(())
}

pub fn check_window_policy(query: &str, cfg: &crate::config::DesktopControlConfig) -> Result<()> {
    check_named_rules("Window", query, &cfg.app_allowlist, &cfg.app_denylist)
}

fn canonical_key_alias(part: &str) -> &str {
    match part {
        "control" | "ctrl" | "lctrl" | "rctrl" | "lcontrol" | "rcontrol" => "ctrl",
        "alt" | "lalt" | "ralt" | "menu" => "alt",
        "shift" | "lshift" | "rshift" => "shift",
        "win" | "lwin" | "rwin" | "meta" | "cmd" | "super" => "win",
        "delete" | "del" => "del",
        "escape" | "esc" => "esc",
        other => other,
    }
}

/// Normalizes shortcut tokens and detects shortcuts that can close apps/sessions or lock the PC.
pub fn is_destructive_key_combo(combo: &str) -> bool {
    let lowered: Vec<String> = combo
        .split(|c: char| c == '+' || c.is_whitespace())
        .map(|part| part.trim().to_ascii_lowercase())
        .filter(|part| !part.is_empty())
        .collect();
    let has = |name: &str| {
        lowered
            .iter()
            .any(|t| canonical_key_alias(t.as_str()) == name)
    };
    (has("alt") && has("f4"))
        || (has("ctrl") && has("w"))
        || (has("ctrl") && has("f4"))
        || (has("win") && has("d"))
        || (has("win") && has("m"))
        || (has("win") && has("l"))
        || (has("win") && has("r"))
        || (has("win") && has("x"))
        || (has("ctrl") && has("alt") && has("del"))
        || (has("ctrl") && has("shift") && has("esc"))
        || (has("shift") && has("del"))
}

fn risky_action_allowed(name: &str, cfg: &crate::config::DesktopControlConfig) -> Result<()> {
    if cfg.allow_risky_actions {
        Ok(())
    } else {
        bail!(
            "Risky desktop action '{name}' is blocked. Enable 'Allow risky desktop actions' in Settings after reviewing your safety lists."
        )
    }
}

/// Computes the target rectangle for snapping within a monitor work area.
pub fn snap_rect(work_area: ScreenRect, edge: SnapEdge) -> ScreenRect {
    let width = work_area.width.max(0);
    let height = work_area.height.max(0);
    let half_w = width / 2;
    let half_h = height / 2;
    match edge {
        SnapEdge::Left => ScreenRect {
            x: work_area.x,
            y: work_area.y,
            width: half_w,
            height,
        },
        SnapEdge::Right => ScreenRect {
            x: work_area.x + half_w,
            y: work_area.y,
            width: width - half_w,
            height,
        },
        SnapEdge::TopLeft => ScreenRect {
            x: work_area.x,
            y: work_area.y,
            width: half_w,
            height: half_h,
        },
        SnapEdge::TopRight => ScreenRect {
            x: work_area.x + half_w,
            y: work_area.y,
            width: width - half_w,
            height: half_h,
        },
        SnapEdge::BottomLeft => ScreenRect {
            x: work_area.x,
            y: work_area.y + half_h,
            width: half_w,
            height: height - half_h,
        },
        SnapEdge::BottomRight => ScreenRect {
            x: work_area.x + half_w,
            y: work_area.y + half_h,
            width: width - half_w,
            height: height - half_h,
        },
        SnapEdge::Center => {
            let cw = (width as f64 * 0.72).round() as i32;
            let ch = (height as f64 * 0.78).round() as i32;
            ScreenRect {
                x: work_area.x + (width - cw) / 2,
                y: work_area.y + (height - ch) / 2,
                width: cw,
                height: ch,
            }
        }
    }
}

/// Ranks visible windows for a query, preferring exact title matches, then prefix matches, then
/// substring matches. Ties preserve enumeration order.
pub fn rank_window(windows: &[WindowInfo], query: &str) -> Option<WindowInfo> {
    let query = query.trim().to_ascii_lowercase();
    if query.is_empty() {
        return None;
    }
    let mut best: Option<(u8, &WindowInfo)> = None;
    for window in windows {
        let title = window.title.to_ascii_lowercase();
        let score = if title == query {
            3
        } else if title.starts_with(&query) {
            2
        } else if title.contains(&query) {
            1
        } else {
            0
        };
        if score > 0 && best.is_none_or(|(best_score, _)| score > best_score) {
            best = Some((score, window));
        }
    }
    best.map(|(_, w)| w.clone())
}

/// Computes the next/previous monitor index in EnumDisplayMonitors order, wrapping around.
pub fn step_monitor_index(
    current: usize,
    count: usize,
    direction: MonitorDirection,
) -> Option<usize> {
    if count == 0 {
        return None;
    }
    if count == 1 {
        return Some(0);
    }
    let current = current % count;
    Some(match direction {
        MonitorDirection::Next => (current + 1) % count,
        MonitorDirection::Previous => (current + count - 1) % count,
    })
}

/// Ensure the process is DPI-aware so Win32 GDI screen capture, cursor positioning,
/// and window rectangles all use consistent physical screen coordinates.
#[cfg(target_os = "windows")]
pub fn ensure_dpi_aware() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| unsafe {
        type SetProcessDpiAwarenessContextFn = unsafe extern "system" fn(isize) -> i32;
        const DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2: isize = -4;
        let user32 = windows_sys::Win32::System::LibraryLoader::GetModuleHandleA(
            c"user32.dll".as_ptr().cast(),
        );
        if user32 != 0 {
            let proc = windows_sys::Win32::System::LibraryLoader::GetProcAddress(
                user32,
                c"SetProcessDpiAwarenessContext".as_ptr().cast(),
            );
            if let Some(func) = proc {
                let set_ctx: SetProcessDpiAwarenessContextFn = std::mem::transmute(func);
                if set_ctx(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) != 0 {
                    return;
                }
            }
        }
        let _ = windows_sys::Win32::UI::WindowsAndMessaging::SetProcessDPIAware();
    });
}

#[cfg(not(target_os = "windows"))]
pub fn ensure_dpi_aware() {}

/// Clamps a region to the given screen bounds. Returns `None` for empty regions or regions that
/// do not intersect the bounds at all.
pub fn clamp_region(region: ScreenRect, bounds: ScreenRect) -> Option<ScreenRect> {
    if region.width <= 0 || region.height <= 0 || bounds.width <= 0 || bounds.height <= 0 {
        return None;
    }
    let left = i64::from(region.x).max(i64::from(bounds.x));
    let top = i64::from(region.y).max(i64::from(bounds.y));
    let right = (i64::from(region.x) + i64::from(region.width))
        .min(i64::from(bounds.x) + i64::from(bounds.width));
    let bottom = (i64::from(region.y) + i64::from(region.height))
        .min(i64::from(bounds.y) + i64::from(bounds.height));
    if right <= left || bottom <= top {
        return None;
    }
    Some(ScreenRect {
        x: left as i32,
        y: top as i32,
        width: (right - left) as i32,
        height: (bottom - top) as i32,
    })
}

/// Aspect-preserving downscale dimensions. Never upscales; `max_width == 0` disables scaling.
pub fn downscale_dimensions(width: u32, height: u32, max_width: u32) -> (u32, u32) {
    if width == 0 || height == 0 {
        return (width, height);
    }
    if max_width == 0 || width <= max_width {
        return (width, height);
    }
    let target_w = max_width;
    let target_h = (((height as u64 * target_w as u64) / width as u64).max(1)) as u32;
    (target_w, target_h)
}

/// Percentage of the host screen resolution used for every screenshot sent to the model.
pub const SCREENSHOT_RESOLUTION_PERCENT: u32 = 80;

/// Scales dimensions to `percent`% of the source resolution, rounding to nearest pixel.
pub fn scale_dimensions_percent(width: u32, height: u32, percent: u32) -> (u32, u32) {
    if width == 0 || height == 0 || percent == 0 {
        return (width, height);
    }
    let scale = |value: u32| -> u32 {
        (((u64::from(value) * u64::from(percent) + 50) / 100).max(1)) as u32
    };
    (scale(width), scale(height))
}

/// Screenshot dimensions at 80% of the source region/host resolution.
fn screenshot_dimensions(width: u32, height: u32) -> (u32, u32) {
    scale_dimensions_percent(width, height, SCREENSHOT_RESOLUTION_PERCENT)
}

const AUTO_SCREENSHOT_QUALITY: u8 = 60;
const EXPLICIT_SCREENSHOT_QUALITY: u8 = 65;
const SCREENSHOT_CACHE_TTL: Duration = Duration::from_secs(60);
pub const WARM_SCREENSHOT_TTL: Duration = Duration::from_millis(2500);
const WARM_CAPTURE_MIN_INTERVAL: Duration = Duration::from_millis(1200);

struct WarmScreenshot {
    bytes: Vec<u8>,
    mime: &'static str,
    img_w: u32,
    img_h: u32,
    screen_w: u32,
    screen_h: u32,
    captured_at: Instant,
}

static LAST_SCREENSHOT_FINGERPRINT: OnceLock<Mutex<Option<(ScreenRect, Vec<u8>, Instant)>>> =
    OnceLock::new();
static LAST_SCREENSHOT_GEOMETRY: OnceLock<Mutex<Option<ScreenshotGeometry>>> = OnceLock::new();
static WARM_TURN1_SCREENSHOT: OnceLock<Mutex<Option<WarmScreenshot>>> = OnceLock::new();
static WARM_CAPTURE_IN_FLIGHT: AtomicBool = AtomicBool::new(false);
static WARM_LAST_STARTED: OnceLock<Mutex<Option<Instant>>> = OnceLock::new();

/// Dimensions and screen region of the most recent screenshot sent to the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScreenshotGeometry {
    pub img_w: u32,
    pub img_h: u32,
    pub region: ScreenRect,
}

/// Maps screenshot image pixel coordinates `(x, y)` inside `0..=img_w, 0..=img_h`
/// to absolute screen pixel coordinates inside `region`. Coordinates outside image
/// bounds pass through unchanged so raw full-screen coordinates keep working.
pub fn map_screenshot_point(x: i32, y: i32, geom: ScreenshotGeometry) -> (i32, i32) {
    if geom.img_w == 0
        || geom.img_h == 0
        || geom.region.width <= 0
        || geom.region.height <= 0
    {
        return (x, y);
    }
    if x >= 0 && y >= 0 && x <= geom.img_w as i32 && y <= geom.img_h as i32 {
        let sx = geom.region.x
            + ((i64::from(x) * i64::from(geom.region.width)) / i64::from(geom.img_w)) as i32;
        let sy = geom.region.y
            + ((i64::from(y) * i64::from(geom.region.height)) / i64::from(geom.img_h)) as i32;
        (sx, sy)
    } else {
        (x, y)
    }
}

fn update_screenshot_geometry(img_w: u32, img_h: u32, region: ScreenRect) {
    let cell = LAST_SCREENSHOT_GEOMETRY.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = cell.lock() {
        *guard = Some(ScreenshotGeometry {
            img_w,
            img_h,
            region,
        });
    }
}

pub(crate) fn resolve_input_point_for_args(x: i32, y: i32, args: &Value) -> (i32, i32) {
    let coord_space = args
        .get("coord_space")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase());
    if coord_space.as_deref() == Some("screen") {
        return (x, y);
    }
    let cell = LAST_SCREENSHOT_GEOMETRY.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = cell.lock()
        && let Some(geom) = *guard
    {
        return map_screenshot_point(x, y, geom);
    }
    (x, y)
}

/// Computes a lightweight `32x18` luma fingerprint from an RGB buffer for change detection.
pub fn compute_screen_fingerprint(rgb: &[u8], width: u32, height: u32) -> Vec<u8> {
    const GRID_X: u32 = 32;
    const GRID_Y: u32 = 18;
    let needed = (width as usize).saturating_mul(height as usize).saturating_mul(3);
    if width == 0 || height == 0 || rgb.len() < needed {
        return Vec::new();
    }
    let mut out = Vec::with_capacity((GRID_X * GRID_Y) as usize);
    for gy in 0..GRID_Y {
        let y = (u64::from(gy) * u64::from(height) + u64::from(height) / 2) / u64::from(GRID_Y);
        let y = (y as u32).min(height.saturating_sub(1));
        for gx in 0..GRID_X {
            let x = (u64::from(gx) * u64::from(width) + u64::from(width) / 2) / u64::from(GRID_X);
            let x = (x as u32).min(width.saturating_sub(1));
            let base = ((y as usize).saturating_mul(width as usize).saturating_add(x as usize))
                .saturating_mul(3);
            let r = u32::from(rgb.get(base).copied().unwrap_or(0));
            let g = u32::from(rgb.get(base.saturating_add(1)).copied().unwrap_or(0));
            let b = u32::from(rgb.get(base.saturating_add(2)).copied().unwrap_or(0));
            let luma = ((r * 77 + g * 150 + b * 29) >> 8) as u8;
            out.push(luma);
        }
    }
    out
}

/// Returns true when two screen fingerprints differ enough to warrant sending a new screenshot.
pub fn screens_differ(prev: &[u8], next: &[u8]) -> bool {
    if prev.is_empty() || prev.len() != next.len() {
        return true;
    }
    let mut changed = 0usize;
    for (&a, &b) in prev.iter().zip(next.iter()) {
        if a.abs_diff(b) >= 10 {
            changed += 1;
            if changed >= 2 {
                return true;
            }
        }
    }
    false
}

/// Clears the cached post-action screenshot fingerprint and cached Set-of-Mark badges.
pub fn reset_screenshot_cache() {
    let cell = LAST_SCREENSHOT_FINGERPRINT.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = cell.lock() {
        *guard = None;
    }
    let geom_cell = LAST_SCREENSHOT_GEOMETRY.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = geom_cell.lock() {
        *guard = None;
    }
    if let Some(som_cell) = LAST_SOM_MARKS.get()
        && let Ok(mut guard) = som_cell.lock()
    {
        guard.clear();
    }
    invalidate_warm_screenshot();
}

/// Clears any pre-captured Turn-1 screenshot so stale frames are never attached.
pub fn invalidate_warm_screenshot() {
    if let Some(cell) = WARM_TURN1_SCREENSHOT.get()
        && let Ok(mut guard) = cell.lock()
    {
        *guard = None;
    }
}

/// Pre-captures the primary screen on a background thread while the user is
/// speaking so Turn-1 vision attachment skips capture latency.
#[cfg(target_os = "windows")]
pub fn warm_turn1_screenshot_async() {
    if emergency_stop_requested() || cloud_screenshot_guard_enabled() {
        return;
    }
    let last_cell = WARM_LAST_STARTED.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = last_cell.lock()
        && let Some(prev) = *guard
        && prev.elapsed() < WARM_CAPTURE_MIN_INTERVAL
    {
        return;
    }
    if WARM_CAPTURE_IN_FLIGHT
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    if let Ok(mut guard) = last_cell.lock() {
        *guard = Some(Instant::now());
    }

    let _ = std::thread::Builder::new()
        .name("jarvis-warm-capture".to_owned())
        .spawn(|| {
            struct InFlightGuard;
            impl Drop for InFlightGuard {
                fn drop(&mut self) {
                    WARM_CAPTURE_IN_FLIGHT.store(false, Ordering::Release);
                }
            }
            let _guard = InFlightGuard;
            if emergency_stop_requested() || cloud_screenshot_guard_enabled() {
                return;
            }
            if let Ok((bytes, mime, img_w, img_h, screen_w, screen_h)) = capture_screen_image(0) {
                let cell = WARM_TURN1_SCREENSHOT.get_or_init(|| Mutex::new(None));
                if let Ok(mut guard) = cell.lock() {
                    *guard = Some(WarmScreenshot {
                        bytes,
                        mime,
                        img_w,
                        img_h,
                        screen_w,
                        screen_h,
                        captured_at: Instant::now(),
                    });
                }
            }
        });
}

#[cfg(not(target_os = "windows"))]
pub fn warm_turn1_screenshot_async() {}

/// Returns a fresh pre-captured Turn-1 screenshot if available within
/// [`WARM_SCREENSHOT_TTL`], otherwise captures synchronously.
pub fn take_warm_or_capture_screen_image(
    max_width: u32,
) -> Result<(Vec<u8>, &'static str, u32, u32, u32, u32)> {
    if max_width == 0
        && let Some(cell) = WARM_TURN1_SCREENSHOT.get()
        && let Ok(mut guard) = cell.lock()
        && let Some(warm) = guard.take()
        && warm.captured_at.elapsed() < WARM_SCREENSHOT_TTL
    {
        return Ok((
            warm.bytes,
            warm.mime,
            warm.img_w,
            warm.img_h,
            warm.screen_w,
            warm.screen_h,
        ));
    }
    capture_screen_image(max_width)
}

#[cfg(test)]
pub(crate) fn store_warm_screenshot_for_test(
    bytes: Vec<u8>,
    mime: &'static str,
    img_w: u32,
    img_h: u32,
    screen_w: u32,
    screen_h: u32,
) {
    let cell = WARM_TURN1_SCREENSHOT.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = cell.lock() {
        *guard = Some(WarmScreenshot {
            bytes,
            mime,
            img_w,
            img_h,
            screen_w,
            screen_h,
            captured_at: Instant::now(),
        });
    }
}

#[cfg(test)]
pub(crate) fn has_warm_screenshot_for_test() -> bool {
    WARM_TURN1_SCREENSHOT
        .get()
        .and_then(|cell| cell.lock().ok())
        .is_some_and(|guard| guard.is_some())
}

fn update_screenshot_cache(region: ScreenRect, fp: Vec<u8>) {
    let cell = LAST_SCREENSHOT_FINGERPRINT.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = cell.lock() {
        *guard = Some((region, fp, Instant::now()));
    }
}

fn check_and_update_screenshot_cache(region: ScreenRect, fp: Vec<u8>) -> bool {
    let cell = LAST_SCREENSHOT_FINGERPRINT.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = cell.lock() {
        if let Some((cached_region, cached, ts)) = guard.as_ref()
            && *cached_region == region
            && ts.elapsed() < SCREENSHOT_CACHE_TTL
            && !screens_differ(cached, &fp)
        {
            return false;
        }
        *guard = Some((region, fp, Instant::now()));
    }
    true
}

pub(crate) fn check_point_policy(
    x: i32,
    y: i32,
    cfg: &crate::config::DesktopControlConfig,
) -> Result<()> {
    #[cfg(target_os = "windows")]
    if let Some(target_title) = window_title_at_point(x, y) {
        check_window_policy(&target_title, cfg)?;
    }
    #[cfg(not(target_os = "windows"))]
    let _ = (x, y, cfg);
    Ok(())
}

fn wait_for_post_action_settle(max_wait_ms: u64) {
    let max_wait = Duration::from_millis(max_wait_ms);
    #[cfg(target_os = "windows")]
    if crate::dxgi_capture::wait_for_frame_change(max_wait, Duration::from_millis(25), || {
        emergency_stop_requested() || action_call_cancelled()
    })
    .is_some()
    {
        return;
    }
    let deadline = Instant::now() + max_wait;
    loop {
        if emergency_stop_requested() || action_call_cancelled() {
            break;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        std::thread::sleep(remaining.min(Duration::from_millis(40)));
    }
}

/// Returns true for UI-changing desktop tools that benefit from an automatic post-action screenshot.
pub fn should_auto_screenshot_tool(name: &str) -> bool {
    matches!(
        name,
        "desktop_actions"
            | "mouse_click"
            | "mouse_drag"
            | "mouse_scroll"
            | "keyboard_type"
            | "keyboard_press"
            | "launch_app"
            | "focus_window"
            | "click_element"
            | "click_mark"
            | "type_mark"
            | "set_text"
            | "select_menu_item"
            | "snap_window"
            | "maximize_window"
            | "minimize_window"
            | "resize_window"
            | "close_window"
            | "move_window_to_monitor"
            | "hide_other_windows"
            | "arrange_workspace"
            | "draw_strokes"
            | "draw_shapes"
    )
}

/// Encodes an RGB screenshot using the smallest of lossy WebP and JPEG at the
/// requested quality. Returns `(bytes, mime_type, width, height)`.
#[cfg(target_os = "windows")]
pub(crate) fn encode_rgb_screenshot(
    rgb_bytes: Vec<u8>,
    width: u32,
    height: u32,
    quality: u8,
) -> Result<(Vec<u8>, &'static str, u32, u32)> {
    if width == 0 || height == 0 {
        bail!("cannot encode an empty image");
    }
    let rgb = image::RgbImage::from_raw(width, height, rgb_bytes)
        .ok_or_else(|| anyhow!("failed to build RgbImage from captured pixels"))?;
    let raw = rgb.as_raw();
    let webp_bytes = webp::Encoder::from_rgb(raw, width, height).encode(f32::from(quality));
    let mut jpeg_bytes = Vec::new();
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg_bytes, quality);
    encoder
        .encode(raw, width, height, image::ExtendedColorType::Rgb8)
        .context("failed to encode screenshot to JPEG")?;
    if webp_bytes.len() <= jpeg_bytes.len() {
        Ok((webp_bytes.to_vec(), "image/webp", width, height))
    } else {
        Ok((jpeg_bytes, "image/jpeg", width, height))
    }
}

/// Returns true for window-scoped actions whose auto-screenshot should crop to the active window.
pub fn should_crop_auto_screenshot_to_window(name: &str) -> bool {
    matches!(
        name,
        "click_element"
            | "click_mark"
            | "type_mark"
            | "set_text"
            | "select_menu_item"
            | "keyboard_type"
            | "snap_window"
            | "resize_window"
            | "draw_strokes"
            | "draw_shapes"
    )
}

/// Minimal 3x5 bitmap font glyphs for digits `0..=9` used in Set-of-Mark badges.
fn digit_glyph_3x5(digit: u8) -> [u8; 5] {
    match digit {
        0 => [0b111, 0b101, 0b101, 0b101, 0b111],
        1 => [0b010, 0b110, 0b010, 0b010, 0b111],
        2 => [0b111, 0b001, 0b111, 0b100, 0b111],
        3 => [0b111, 0b001, 0b111, 0b001, 0b111],
        4 => [0b101, 0b101, 0b111, 0b001, 0b001],
        5 => [0b111, 0b100, 0b111, 0b001, 0b111],
        6 => [0b111, 0b100, 0b111, 0b101, 0b111],
        7 => [0b111, 0b001, 0b010, 0b010, 0b010],
        8 => [0b111, 0b101, 0b111, 0b101, 0b111],
        9 => [0b111, 0b101, 0b111, 0b001, 0b111],
        _ => [0, 0, 0, 0, 0],
    }
}

fn set_rgb_pixel(rgb: &mut [u8], img_w: u32, img_h: u32, x: i32, y: i32, color: [u8; 3]) {
    if x < 0 || y < 0 || x >= img_w as i32 || y >= img_h as i32 {
        return;
    }
    let idx = ((y as usize).saturating_mul(img_w as usize).saturating_add(x as usize))
        .saturating_mul(3);
    if let Some(px) = rgb.get_mut(idx..idx.saturating_add(3)) {
        px.copy_from_slice(&color);
    }
}

fn draw_number_badge(
    rgb: &mut [u8],
    img_w: u32,
    img_h: u32,
    label: &str,
    bx: i32,
    by: i32,
    border_col: [u8; 3],
    fill_col: [u8; 3],
    text_col: [u8; 3],
) {
    let digits: Vec<u8> = label.bytes().filter_map(|b| b.checked_sub(b'0')).collect();
    if digits.is_empty() {
        return;
    }
    let text_w = (digits.len() as i32) * 4 - 1;
    let badge_w = text_w + 4;
    let badge_h = 9;
    let bx = bx.clamp(0, (img_w as i32).saturating_sub(badge_w));
    let by = by.clamp(0, (img_h as i32).saturating_sub(badge_h));
    for dy in 0..badge_h {
        for dx in 0..badge_w {
            let border = dx == 0 || dy == 0 || dx == badge_w - 1 || dy == badge_h - 1;
            let col = if border { border_col } else { fill_col };
            set_rgb_pixel(rgb, img_w, img_h, bx + dx, by + dy, col);
        }
    }
    for (d_idx, &digit) in digits.iter().enumerate() {
        let glyph = digit_glyph_3x5(digit);
        let gx = bx + 2 + (d_idx as i32) * 4;
        let gy = by + 2;
        for (row_idx, &bits) in glyph.iter().enumerate() {
            for col_idx in 0..3 {
                if (bits >> (2 - col_idx)) & 1 == 1 {
                    set_rgb_pixel(rgb, img_w, img_h, gx + col_idx, gy + row_idx as i32, text_col);
                }
            }
        }
    }
}

/// Draws a subtle top/left pixel coordinate ruler in image pixel coordinates (`0..img_w, 0..img_h`)
/// every 100 image pixels so vision models can read exact click coordinates directly off the edges.
pub fn draw_coordinate_ruler(rgb: &mut [u8], img_w: u32, img_h: u32, _region: ScreenRect) {
    if img_w < 32 || img_h < 32 {
        return;
    }
    let needed = (img_w as usize).saturating_mul(img_h as usize).saturating_mul(3);
    if rgb.len() < needed {
        return;
    }
    const STEP: i32 = 100;
    let border_col = [0, 180, 210];
    let fill_col = [10, 16, 26];
    let text_col = [235, 250, 255];

    let mut px = STEP;
    while px < (img_w as i32).saturating_sub(16) {
        for dy in 0..4 {
            set_rgb_pixel(rgb, img_w, img_h, px, dy, border_col);
        }
        let label = px.to_string();
        let badge_w = (label.len() as i32) * 4 + 3;
        draw_number_badge(
            rgb,
            img_w,
            img_h,
            &label,
            px - badge_w / 2,
            3,
            border_col,
            fill_col,
            text_col,
        );
        px = px.saturating_add(STEP);
    }

    let mut py = STEP;
    while py < (img_h as i32).saturating_sub(12) {
        for dx in 0..4 {
            set_rgb_pixel(rgb, img_w, img_h, dx, py, border_col);
        }
        let label = py.to_string();
        draw_number_badge(
            rgb,
            img_w,
            img_h,
            &label,
            3,
            py - 4,
            border_col,
            fill_col,
            text_col,
        );
        py = py.saturating_add(STEP);
    }
}

/// Draws a bright red/white crosshair marker at the last clicked screen coordinate so the model
/// can immediately verify click placement and self-correct if needed.
pub fn draw_click_marker(
    rgb: &mut [u8],
    img_w: u32,
    img_h: u32,
    region: ScreenRect,
    screen_x: i32,
    screen_y: i32,
) {
    if img_w == 0 || img_h == 0 || region.width <= 0 || region.height <= 0 {
        return;
    }
    let needed = (img_w as usize).saturating_mul(img_h as usize).saturating_mul(3);
    if rgb.len() < needed {
        return;
    }
    if screen_x < region.x
        || screen_y < region.y
        || screen_x >= region.x.saturating_add(region.width)
        || screen_y >= region.y.saturating_add(region.height)
    {
        return;
    }
    let px = ((i64::from(screen_x - region.x) * i64::from(img_w)) / i64::from(region.width)) as i32;
    let py =
        ((i64::from(screen_y - region.y) * i64::from(img_h)) / i64::from(region.height)) as i32;
    let red = [255, 45, 45];
    let white = [255, 255, 255];
    for d in -8..=8 {
        set_rgb_pixel(rgb, img_w, img_h, px + d, py - 1, white);
        set_rgb_pixel(rgb, img_w, img_h, px + d, py + 1, white);
        set_rgb_pixel(rgb, img_w, img_h, px - 1, py + d, white);
        set_rgb_pixel(rgb, img_w, img_h, px + 1, py + d, white);
    }
    for d in -8..=8 {
        set_rgb_pixel(rgb, img_w, img_h, px + d, py, red);
        set_rgb_pixel(rgb, img_w, img_h, px, py + d, red);
    }
}

fn is_som_chrome_or_wrapper(el: &crate::ui_automation::UiElement) -> bool {
    if matches!(
        el.control_type.as_str(),
        "document" | "pane" | "window" | "menu" | "menu_bar"
    ) {
        return true;
    }
    matches!(
        el.name.trim().to_ascii_lowercase().as_str(),
        "minimise" | "minimize" | "maximise" | "maximize" | "restore" | "close" | "system"
    )
}

static LAST_SOM_MARKS: OnceLock<Mutex<Vec<(crate::ui_automation::UiElement, Instant)>>> =
    OnceLock::new();
const SOM_MARK_TTL: Duration = Duration::from_secs(45);

/// Looks up a previously annotated Set-of-Mark element by 1-based mark index,
/// returning `None` if it has expired or been cleared.
pub fn get_som_mark(mark: usize) -> Option<crate::ui_automation::UiElement> {
    if mark == 0 {
        return None;
    }
    LAST_SOM_MARKS
        .get()
        .and_then(|cell| cell.lock().ok())
        .and_then(|list| {
            list.get(mark - 1)
                .filter(|(_, captured_at)| captured_at.elapsed() <= SOM_MARK_TTL)
                .map(|(el, _)| el.clone())
        })
}

/// Draws numbered Set-of-Mark (SoM) badges onto an RGB screenshot buffer for interactive
/// UI Automation elements inside `region`, returning a compact legend mapping each badge
/// number to its element label and image-pixel center coordinates (matching the ruler).
pub fn draw_som_overlay(
    rgb: &mut [u8],
    img_w: u32,
    img_h: u32,
    region: ScreenRect,
    elements: &[crate::ui_automation::UiElement],
    max_marks: usize,
) -> String {
    if img_w == 0 || img_h == 0 || region.width <= 0 || region.height <= 0 {
        return String::new();
    }
    let needed = (img_w as usize).saturating_mul(img_h as usize).saturating_mul(3);
    if rgb.len() < needed {
        return String::new();
    }

    let mut legend = Vec::new();
    let captured_at = Instant::now();
    let mut cached_marks: Vec<(crate::ui_automation::UiElement, Instant)> = Vec::new();
    let mut mark_num = 0usize;
    for el in elements {
        if mark_num >= max_marks {
            break;
        }
        if is_som_chrome_or_wrapper(el) {
            continue;
        }
        let (cx, cy) = el.center();
        if cx < region.x
            || cy < region.y
            || cx >= region.x.saturating_add(region.width)
            || cy >= region.y.saturating_add(region.height)
        {
            continue;
        }
        mark_num += 1;
        cached_marks.push((el.clone(), captured_at));
        // Anchor near the top-left corner so badges do not obscure button text.
        let px = ((i64::from(el.x - region.x) * i64::from(img_w)) / i64::from(region.width)) as i32;
        let py = ((i64::from(el.y - region.y) * i64::from(img_h)) / i64::from(region.height)) as i32;
        // Print image-pixel coordinates matching the screenshot ruler to avoid double-scaling.
        let icx = ((i64::from(cx - region.x) * i64::from(img_w)) / i64::from(region.width)) as i32;
        let icy = ((i64::from(cy - region.y) * i64::from(img_h)) / i64::from(region.height)) as i32;
        let label = mark_num.to_string();
        draw_number_badge(
            rgb,
            img_w,
            img_h,
            &label,
            px,
            py,
            [0, 230, 255],
            [10, 18, 30],
            [255, 255, 255],
        );

        let name = if el.name.trim().is_empty() {
            cap_title(&el.automation_id, 28)
        } else {
            cap_title(&el.name, 28)
        };
        if name.is_empty() {
            legend.push(format!("[{mark_num}] {} ({icx},{icy})", el.control_type));
        } else {
            legend.push(format!(
                "[{mark_num}] {} \"{name}\" ({icx},{icy})",
                el.control_type
            ));
        }
    }
    let cell = LAST_SOM_MARKS.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(mut guard) = cell.lock() {
        *guard = cached_marks;
    }
    legend.join(" | ")
}

enum AutoScreenshotResult {
    Changed {
        bytes: Vec<u8>,
        mime: &'static str,
        img_w: u32,
        img_h: u32,
        region: ScreenRect,
        screen_w: u32,
        screen_h: u32,
        som_legend: String,
    },
    Unchanged,
}

#[cfg(target_os = "windows")]
fn foreground_monitor_rect() -> Option<ScreenRect> {
    use windows_sys::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::GetForegroundWindow;

    let hwnd = unsafe { GetForegroundWindow() };
    if hwnd == 0 {
        return None;
    }
    let hmon = unsafe { MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) };
    if hmon == 0 {
        return None;
    }
    let mut info = MONITORINFO {
        cbSize: std::mem::size_of::<MONITORINFO>() as u32,
        ..unsafe { std::mem::zeroed() }
    };
    if unsafe { GetMonitorInfoW(hmon, &raw mut info) } == 0 {
        return None;
    }
    let r = info.rcMonitor;
    let width = r.right.saturating_sub(r.left);
    let height = r.bottom.saturating_sub(r.top);
    (width > 0 && height > 0).then_some(ScreenRect {
        x: r.left,
        y: r.top,
        width,
        height,
    })
}

#[cfg(target_os = "windows")]
fn root_hwnd_at_point(x: i32, y: i32) -> Option<isize> {
    use windows_sys::Win32::Foundation::POINT;
    use windows_sys::Win32::UI::WindowsAndMessaging::{GA_ROOT, GetAncestor, WindowFromPoint};

    let hwnd = unsafe { WindowFromPoint(POINT { x, y }) };
    if hwnd == 0 {
        return None;
    }
    let root = unsafe { GetAncestor(hwnd, GA_ROOT) };
    let target = if root == 0 { hwnd } else { root };
    (target != 0).then_some(target)
}

#[cfg(target_os = "windows")]
fn capture_screen_if_changed(
    _max_width: u32,
    quality: u8,
    crop_rect: Option<ScreenRect>,
    annotate: bool,
    click_marker: Option<(i32, i32)>,
) -> Result<AutoScreenshotResult> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetSystemMetrics, SM_CXSCREEN, SM_CYSCREEN,
    };

    ensure_dpi_aware();
    let (screen_w_i, screen_h_i) = unsafe {
        (
            GetSystemMetrics(SM_CXSCREEN),
            GetSystemMetrics(SM_CYSCREEN),
        )
    };
    if screen_w_i <= 0 || screen_h_i <= 0 {
        bail!("invalid screen dimensions: {screen_w_i}x{screen_h_i}");
    }
    let screen_w = screen_w_i as u32;
    let screen_h = screen_h_i as u32;
    let fallback_rect = foreground_monitor_rect().unwrap_or(ScreenRect {
        x: 0,
        y: 0,
        width: screen_w_i,
        height: screen_h_i,
    });
    let full_area = u64::from(fallback_rect.width as u32) * u64::from(fallback_rect.height as u32);
    let region = match crop_rect {
        Some(r)
            if r.width >= 240
                && r.height >= 160
                && (u64::from(r.width as u32) * u64::from(r.height as u32)) * 100
                    < full_area * 85 =>
        {
            r
        }
        _ => fallback_rect,
    };
    let (target_w, target_h) = screenshot_dimensions(region.width as u32, region.height as u32);
    let mut rgb = capture_rgb_rect_scaled(
        region.x,
        region.y,
        region.width,
        region.height,
        target_w as i32,
        target_h as i32,
    )?;
    let fp = compute_screen_fingerprint(&rgb, target_w, target_h);
    if !check_and_update_screenshot_cache(region, fp) {
        return Ok(AutoScreenshotResult::Unchanged);
    }
    let som_legend = if annotate {
        let els = crate::ui_automation::foreground_interactive_elements(24);
        draw_som_overlay(&mut rgb, target_w, target_h, region, &els, 24)
    } else {
        if let Some(som_cell) = LAST_SOM_MARKS.get()
            && let Ok(mut guard) = som_cell.lock()
        {
            guard.clear();
        }
        String::new()
    };
    draw_coordinate_ruler(&mut rgb, target_w, target_h, region);
    if let Some((cx, cy)) = click_marker {
        draw_click_marker(&mut rgb, target_w, target_h, region, cx, cy);
    }
    let (bytes, mime, img_w, img_h) =
        encode_rgb_screenshot(rgb, target_w, target_h, quality)?;
    update_screenshot_geometry(img_w, img_h, region);
    Ok(AutoScreenshotResult::Changed {
        bytes,
        mime,
        img_w,
        img_h,
        region,
        screen_w,
        screen_h,
        som_legend,
    })
}

#[cfg(not(target_os = "windows"))]
fn capture_screen_if_changed(
    _max_width: u32,
    _quality: u8,
    _crop_rect: Option<ScreenRect>,
    _annotate: bool,
    _click_marker: Option<(i32, i32)>,
) -> Result<AutoScreenshotResult> {
    Ok(AutoScreenshotResult::Unchanged)
}

/// Captures a screen rectangle directly into a top-down BGRA DIB (optionally scaled
/// by GDI `StretchBlt`) and converts directly into packed RGB bytes with RAII handle cleanup.
#[cfg(target_os = "windows")]
fn capture_rgb_rect_scaled(
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    target_w: i32,
    target_h: i32,
) -> Result<Vec<u8>> {
    use std::mem::size_of;
    use windows_sys::Win32::Graphics::Gdi::{
        BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BitBlt, CreateCompatibleDC, CreateDIBSection,
        DIB_RGB_COLORS, DeleteDC, DeleteObject, GdiFlush, GetDC, HALFTONE, HDC, HGDIOBJ,
        ReleaseDC, SRCCOPY, SelectObject, SetBrushOrgEx, SetStretchBltMode, StretchBlt,
    };

    struct ScreenDcGuard(HDC);
    impl Drop for ScreenDcGuard {
        fn drop(&mut self) {
            if self.0 != 0 {
                unsafe { ReleaseDC(0, self.0) };
            }
        }
    }

    struct MemDcGuard(HDC);
    impl Drop for MemDcGuard {
        fn drop(&mut self) {
            if self.0 != 0 {
                unsafe { DeleteDC(self.0) };
            }
        }
    }

    struct BitmapGuard {
        mem_dc: HDC,
        bitmap: HGDIOBJ,
        old_obj: HGDIOBJ,
    }
    impl Drop for BitmapGuard {
        fn drop(&mut self) {
            unsafe {
                if self.old_obj != 0 {
                    SelectObject(self.mem_dc, self.old_obj);
                }
                if self.bitmap != 0 {
                    DeleteObject(self.bitmap);
                }
            }
        }
    }

    if width <= 0 || height <= 0 || target_w <= 0 || target_h <= 0 {
        bail!("invalid capture dimensions: {width}x{height} -> {target_w}x{target_h}");
    }

    let pixel_count = (target_w as usize)
        .checked_mul(target_h as usize)
        .ok_or_else(|| anyhow!("screen capture dimensions overflow: {target_w}x{target_h}"))?;
    let bgra_len = pixel_count
        .checked_mul(4)
        .ok_or_else(|| anyhow!("screen capture byte length overflow: {target_w}x{target_h}"))?;
    let rgb_len = pixel_count
        .checked_mul(3)
        .ok_or_else(|| anyhow!("screen capture RGB length overflow: {target_w}x{target_h}"))?;

    ensure_dpi_aware();

    if let Ok(rgb) =
        crate::dxgi_capture::capture_rgb_rect_scaled(x, y, width, height, target_w, target_h)
    {
        return Ok(rgb);
    }

    unsafe {
        let screen_dc = GetDC(0);
        if screen_dc == 0 {
            bail!("GetDC(NULL) failed");
        }
        let _screen_guard = ScreenDcGuard(screen_dc);

        let mem_dc = CreateCompatibleDC(screen_dc);
        if mem_dc == 0 {
            bail!("CreateCompatibleDC failed");
        }
        let _mem_guard = MemDcGuard(mem_dc);

        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: target_w,
                // Negative height produces a top-down DIB.
                biHeight: -target_h,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                biSizeImage: 0,
                biXPelsPerMeter: 0,
                biYPelsPerMeter: 0,
                biClrUsed: 0,
                biClrImportant: 0,
            },
            bmiColors: [std::mem::zeroed(); 1],
        };

        let mut bits: *mut core::ffi::c_void = std::ptr::null_mut();
        let bitmap = CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &mut bits, 0, 0);
        if bitmap == 0 || bits.is_null() {
            if bitmap != 0 {
                DeleteObject(bitmap);
            }
            bail!("CreateDIBSection failed");
        }

        let old_obj = SelectObject(mem_dc, bitmap);
        let _bmp_guard = BitmapGuard {
            mem_dc,
            bitmap,
            old_obj,
        };
        if old_obj == 0 {
            bail!("SelectObject failed for screen capture DIB");
        }

        let blt_ok = if target_w == width && target_h == height {
            BitBlt(mem_dc, 0, 0, width, height, screen_dc, x, y, SRCCOPY)
        } else {
            SetStretchBltMode(mem_dc, HALFTONE);
            SetBrushOrgEx(mem_dc, 0, 0, std::ptr::null_mut());
            StretchBlt(
                mem_dc, 0, 0, target_w, target_h, screen_dc, x, y, width, height, SRCCOPY,
            )
        };
        if blt_ok == 0 {
            bail!("BitBlt/StretchBlt screen capture failed");
        }

        let _ = GdiFlush();
        let bgra_slice = std::slice::from_raw_parts(bits as *const u8, bgra_len);
        let mut rgb_bytes = Vec::with_capacity(rgb_len);
        for px in bgra_slice.as_chunks::<4>().0 {
            let [b, g, r, _a] = *px;
            rgb_bytes.push(r);
            rgb_bytes.push(g);
            rgb_bytes.push(b);
        }
        Ok(rgb_bytes)
    }
}

/// Returns the bounding rectangle of the entire virtual desktop (all monitors).
#[cfg(target_os = "windows")]
pub fn virtual_screen_rect() -> Result<ScreenRect> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetSystemMetrics, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
        SM_YVIRTUALSCREEN,
    };

    ensure_dpi_aware();
    unsafe {
        let x = GetSystemMetrics(SM_XVIRTUALSCREEN);
        let y = GetSystemMetrics(SM_YVIRTUALSCREEN);
        let width = GetSystemMetrics(SM_CXVIRTUALSCREEN);
        let height = GetSystemMetrics(SM_CYVIRTUALSCREEN);
        if width <= 0 || height <= 0 {
            bail!("invalid virtual screen dimensions: {width}x{height}");
        }
        Ok(ScreenRect {
            x,
            y,
            width,
            height,
        })
    }
}

#[cfg(not(target_os = "windows"))]
pub fn virtual_screen_rect() -> Result<ScreenRect> {
    bail!("desktop_control is only supported on Windows")
}

/// Capture the primary display at 80% of host resolution with optional Set-of-Mark
/// interactive element overlays, encoded with the smallest of WebP/JPEG.
/// Returns `(bytes, mime, img_w, img_h, screen_w, screen_h, som_legend)`.
#[cfg(target_os = "windows")]
pub fn capture_screen_image_annotated(
    _max_width: u32,
    annotate: bool,
) -> Result<(Vec<u8>, &'static str, u32, u32, u32, u32, String)> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetSystemMetrics, SM_CXSCREEN, SM_CYSCREEN,
    };

    ensure_dpi_aware();
    let (screen_w_i, screen_h_i) = unsafe {
        (
            GetSystemMetrics(SM_CXSCREEN),
            GetSystemMetrics(SM_CYSCREEN),
        )
    };
    if screen_w_i <= 0 || screen_h_i <= 0 {
        bail!("invalid screen dimensions: {screen_w_i}x{screen_h_i}");
    }
    let screen_w = screen_w_i as u32;
    let screen_h = screen_h_i as u32;
    let (target_w, target_h) = screenshot_dimensions(screen_w, screen_h);
    let mut rgb = capture_rgb_rect_scaled(
        0,
        0,
        screen_w_i,
        screen_h_i,
        target_w as i32,
        target_h as i32,
    )?;
    let fp = compute_screen_fingerprint(&rgb, target_w, target_h);
    let region = ScreenRect {
        x: 0,
        y: 0,
        width: screen_w_i,
        height: screen_h_i,
    };
    update_screenshot_cache(region, fp);
    let som_legend = if annotate {
        let els = crate::ui_automation::foreground_interactive_elements(24);
        draw_som_overlay(&mut rgb, target_w, target_h, region, &els, 24)
    } else {
        if let Some(som_cell) = LAST_SOM_MARKS.get()
            && let Ok(mut guard) = som_cell.lock()
        {
            guard.clear();
        }
        String::new()
    };
    draw_coordinate_ruler(&mut rgb, target_w, target_h, region);
    let (bytes, mime, img_w, img_h) =
        encode_rgb_screenshot(rgb, target_w, target_h, EXPLICIT_SCREENSHOT_QUALITY)?;
    update_screenshot_geometry(img_w, img_h, region);
    Ok((bytes, mime, img_w, img_h, screen_w, screen_h, som_legend))
}

#[cfg(not(target_os = "windows"))]
pub fn capture_screen_image_annotated(
    _max_width: u32,
    _annotate: bool,
) -> Result<(Vec<u8>, &'static str, u32, u32, u32, u32, String)> {
    bail!("desktop_control is only supported on Windows")
}

/// Capture the primary display at 80% of host resolution for fast upload and encoding.
/// Returns `(bytes, mime, img_w, img_h, screen_w, screen_h)`.
#[cfg(target_os = "windows")]
pub fn capture_screen_image(
    max_width: u32,
) -> Result<(Vec<u8>, &'static str, u32, u32, u32, u32)> {
    let (bytes, mime, img_w, img_h, screen_w, screen_h, _) =
        capture_screen_image_annotated(max_width, false)?;
    Ok((bytes, mime, img_w, img_h, screen_w, screen_h))
}

#[cfg(not(target_os = "windows"))]
pub fn capture_screen_image(
    _max_width: u32,
) -> Result<(Vec<u8>, &'static str, u32, u32, u32, u32)> {
    bail!("desktop_control is only supported on Windows")
}

/// Backwards-compatible alias returning the same compressed screenshot bytes from
/// [`capture_screen_image`] (kept as a 5-tuple for existing callers).
#[cfg(target_os = "windows")]
pub fn capture_screen_jpeg(max_width: u32) -> Result<(Vec<u8>, u32, u32, u32, u32)> {
    let (bytes, _mime, img_w, img_h, screen_w, screen_h) = capture_screen_image(max_width)?;
    Ok((bytes, img_w, img_h, screen_w, screen_h))
}

#[cfg(not(target_os = "windows"))]
pub fn capture_screen_jpeg(_max_width: u32) -> Result<(Vec<u8>, u32, u32, u32, u32)> {
    bail!("desktop_control is only supported on Windows")
}

/// Capture a screen region at 80% of the region resolution, clamping the requested
/// rectangle to the virtual screen bounds.
/// Returns `(bytes, mime, img_w, img_h, clamped_rect)`.
#[cfg(target_os = "windows")]
pub fn capture_region_image(
    region: ScreenRect,
    _max_width: u32,
) -> Result<(Vec<u8>, &'static str, u32, u32, ScreenRect)> {
    if region.width <= 0 || region.height <= 0 {
        bail!(
            "screen region is empty: {}x{}",
            region.width,
            region.height
        );
    }
    let bounds = virtual_screen_rect()?;
    let clamped = clamp_region(region, bounds).ok_or_else(|| {
        anyhow!(
            "screen region {}x{}+{}+{} is outside the virtual screen ({}x{}+{}+{})",
            region.width,
            region.height,
            region.x,
            region.y,
            bounds.width,
            bounds.height,
            bounds.x,
            bounds.y
        )
    })?;
    let (target_w, target_h) = screenshot_dimensions(clamped.width as u32, clamped.height as u32);
    let mut rgb = capture_rgb_rect_scaled(
        clamped.x,
        clamped.y,
        clamped.width,
        clamped.height,
        target_w as i32,
        target_h as i32,
    )
    .with_context(|| {
        format!(
            "failed to capture screen region {}x{}+{}+{}",
            clamped.width, clamped.height, clamped.x, clamped.y
        )
    })?;
    draw_coordinate_ruler(&mut rgb, target_w, target_h, clamped);
    let (bytes, mime, img_w, img_h) =
        encode_rgb_screenshot(rgb, target_w, target_h, EXPLICIT_SCREENSHOT_QUALITY)?;
    update_screenshot_geometry(img_w, img_h, clamped);
    if let Some(som_cell) = LAST_SOM_MARKS.get()
        && let Ok(mut guard) = som_cell.lock()
    {
        guard.clear();
    }
    Ok((bytes, mime, img_w, img_h, clamped))
}

#[cfg(not(target_os = "windows"))]
pub fn capture_region_image(
    _region: ScreenRect,
    _max_width: u32,
) -> Result<(Vec<u8>, &'static str, u32, u32, ScreenRect)> {
    bail!("desktop_control is only supported on Windows")
}

/// Backwards-compatible alias returning the compressed region screenshot bytes.
#[cfg(target_os = "windows")]
pub fn capture_region_jpeg(
    region: ScreenRect,
    max_width: u32,
) -> Result<(Vec<u8>, u32, u32, ScreenRect)> {
    let (bytes, _mime, img_w, img_h, clamped) = capture_region_image(region, max_width)?;
    Ok((bytes, img_w, img_h, clamped))
}

#[cfg(not(target_os = "windows"))]
pub fn capture_region_jpeg(
    _region: ScreenRect,
    _max_width: u32,
) -> Result<(Vec<u8>, u32, u32, ScreenRect)> {
    bail!("desktop_control is only supported on Windows")
}

#[cfg(target_os = "windows")]
mod ai_cursor {
    use std::ptr;
    use std::sync::mpsc::{self, RecvTimeoutError, Sender};
    use std::sync::{Mutex, OnceLock};
    use std::time::Duration;

    use windows_sys::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, RECT, WPARAM};
    use windows_sys::Win32::Graphics::Gdi::{
        BeginPaint, CreatePen, CreateSolidBrush, DeleteObject, Ellipse, EndPaint, FillRect,
        GetStockObject, NULL_BRUSH, PAINTSTRUCT, PS_SOLID, SelectObject,
    };
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DispatchMessageW, GetMessageW, LWA_ALPHA, LWA_COLORKEY,
        MSG, PM_REMOVE, PeekMessageW, PostMessageW, RegisterClassW, SW_HIDE, SWP_NOACTIVATE, SWP_NOSIZE, SWP_NOZORDER,
        SWP_SHOWWINDOW, SetLayeredWindowAttributes, SetWindowPos, ShowWindow, TranslateMessage,
        WNDCLASSW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
        WS_EX_TRANSPARENT, WS_POPUP,
    };

    const OVERLAY_SIZE: i32 = 24;
    const AUTO_HIDE_MS: u64 = 3000;

    enum OverlayCmd {
        ShowAt(i32, i32),
        Hide,
    }

    static AI_CURSOR_POS: OnceLock<Mutex<Option<(i32, i32)>>> = OnceLock::new();
    static OVERLAY_TX: OnceLock<Sender<OverlayCmd>> = OnceLock::new();

    pub fn set_pos(x: i32, y: i32) {
        let cell = AI_CURSOR_POS.get_or_init(|| Mutex::new(None));
        if let Ok(mut guard) = cell.lock() {
            *guard = Some((x, y));
        }
    }

    pub fn get_pos() -> Option<(i32, i32)> {
        let cell = AI_CURSOR_POS.get_or_init(|| Mutex::new(None));
        cell.lock().ok().and_then(|g| *g)
    }

    fn overlay_sender() -> &'static Sender<OverlayCmd> {
        OVERLAY_TX.get_or_init(|| {
            let (tx, rx) = mpsc::channel::<OverlayCmd>();
            let _ = std::thread::Builder::new()
                .name("jarvis-ai-cursor".to_owned())
                .spawn(move || run_overlay(rx));
            tx
        })
    }

    static OVERLAY_HWND: std::sync::atomic::AtomicIsize = std::sync::atomic::AtomicIsize::new(0);
    const WM_WAKE_OVERLAY: u32 = 0x8000 + 1;

    pub fn show_at(x: i32, y: i32) {
        set_pos(x, y);
        let _ = overlay_sender().send(OverlayCmd::ShowAt(x, y));
        let hwnd = OVERLAY_HWND.load(std::sync::atomic::Ordering::Acquire);
        if hwnd != 0 {
            unsafe {
                let _ = PostMessageW(hwnd, WM_WAKE_OVERLAY, 0, 0);
            }
        }
    }

    pub fn hide() {
        if let Some(tx) = OVERLAY_TX.get() {
            let _ = tx.send(OverlayCmd::Hide);
            let hwnd = OVERLAY_HWND.load(std::sync::atomic::Ordering::Acquire);
            if hwnd != 0 {
                unsafe {
                    let _ = PostMessageW(hwnd, WM_WAKE_OVERLAY, 0, 0);
                }
            }
        }
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        const WM_PAINT: u32 = 0x000F;
        if msg == WM_PAINT {
            // SAFETY: Paints a crisp cyan ring + white-cyan dot over a transparent black color key.
            unsafe {
                let mut ps: PAINTSTRUCT = std::mem::zeroed();
                let hdc = BeginPaint(hwnd, &mut ps);
                if hdc != 0 {
                    let rc = RECT {
                        left: 0,
                        top: 0,
                        right: OVERLAY_SIZE,
                        bottom: OVERLAY_SIZE,
                    };
                    let bg = CreateSolidBrush(0x0000_0000 as COLORREF);
                    let _ = FillRect(hdc, &rc, bg);
                    let _ = DeleteObject(bg);

                    // Outer cyan halo ring (BGR: #22D3EE -> 0x00EED322)
                    let pen = CreatePen(PS_SOLID, 2, 0x00EE_D322 as COLORREF);
                    let old_pen = SelectObject(hdc, pen);
                    let null_brush = GetStockObject(NULL_BRUSH);
                    let old_brush = SelectObject(hdc, null_brush);
                    let _ = Ellipse(hdc, 2, 2, OVERLAY_SIZE - 2, OVERLAY_SIZE - 2);
                    let _ = SelectObject(hdc, old_brush);
                    let _ = SelectObject(hdc, old_pen);
                    let _ = DeleteObject(pen);

                    // Inner bright core dot
                    let core = CreateSolidBrush(0x00FF_FAEB as COLORREF);
                    let old_b2 = SelectObject(hdc, core);
                    let _ = Ellipse(hdc, 9, 9, OVERLAY_SIZE - 9, OVERLAY_SIZE - 9);
                    let _ = SelectObject(hdc, old_b2);
                    let _ = DeleteObject(core);

                    let _ = EndPaint(hwnd, &ps);
                }
            }
            return 0;
        }
        // SAFETY: Default window procedure for unhandled Win32 messages.
        unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
    }

    fn run_overlay(rx: mpsc::Receiver<OverlayCmd>) {
        let class_name = to_wide("JarvisAiCursorOverlay");
        // SAFETY: Registers a lightweight click-through topmost popup window for the AI cursor.
        unsafe {
            let hinstance = GetModuleHandleW(ptr::null());
            let wc = WNDCLASSW {
                lpfnWndProc: Some(wnd_proc),
                hInstance: hinstance,
                lpszClassName: class_name.as_ptr(),
                ..std::mem::zeroed()
            };
            let _ = RegisterClassW(&wc);

            let ex_style = WS_EX_LAYERED
                | WS_EX_TRANSPARENT
                | WS_EX_TOPMOST
                | WS_EX_TOOLWINDOW
                | WS_EX_NOACTIVATE;
            let hwnd = CreateWindowExW(
                ex_style,
                class_name.as_ptr(),
                class_name.as_ptr(),
                WS_POPUP,
                0,
                0,
                OVERLAY_SIZE,
                OVERLAY_SIZE,
                0,
                0,
                hinstance,
                ptr::null(),
            );
            if hwnd == 0 {
                return;
            }
            OVERLAY_HWND.store(hwnd, std::sync::atomic::Ordering::Release);
            let _ = SetLayeredWindowAttributes(
                hwnd,
                0x0000_0000 as COLORREF,
                230,
                LWA_COLORKEY | LWA_ALPHA,
            );

            let mut msg: MSG = std::mem::zeroed();
            let mut visible = false;
            let mut hide_at: Option<std::time::Instant> = None;
            loop {
                let next_cmd = if visible {
                    while PeekMessageW(&mut msg, 0, 0, 0, PM_REMOVE) != 0 {
                        let _ = TranslateMessage(&msg);
                        let _ = DispatchMessageW(&msg);
                    }
                    match rx.recv_timeout(Duration::from_millis(50)) {
                        Ok(cmd) => Some(cmd),
                        Err(RecvTimeoutError::Timeout) => {
                            if hide_at.is_some_and(|t| std::time::Instant::now() >= t) {
                                let _ = ShowWindow(hwnd, SW_HIDE);
                                visible = false;
                                hide_at = None;
                            }
                            None
                        }
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                } else {
                    // Drain any command already queued before blocking on GetMessageW so the
                    // very first show_at() call never hangs waiting for a second message.
                    match rx.try_recv() {
                        Ok(cmd) => Some(cmd),
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => break,
                        Err(std::sync::mpsc::TryRecvError::Empty) => {
                            if GetMessageW(&mut msg, 0, 0, 0) <= 0 {
                                break;
                            }
                            let _ = TranslateMessage(&msg);
                            let _ = DispatchMessageW(&msg);
                            match rx.try_recv() {
                                Ok(cmd) => Some(cmd),
                                Err(std::sync::mpsc::TryRecvError::Empty) => None,
                                Err(std::sync::mpsc::TryRecvError::Disconnected) => break,
                            }
                        }
                    }
                };
                if let Some(mut cmd) = next_cmd {
                    // Coalesce consecutive ShowAt updates during fast strokes.
                    while let Ok(next) = rx.try_recv() {
                        cmd = next;
                    }
                    match cmd {
                        OverlayCmd::ShowAt(x, y) => {
                            let left = x - OVERLAY_SIZE / 2;
                            let top = y - OVERLAY_SIZE / 2;
                            let _ = SetWindowPos(
                                hwnd,
                                0,
                                left,
                                top,
                                0,
                                0,
                                SWP_NOACTIVATE | SWP_NOSIZE | SWP_NOZORDER | SWP_SHOWWINDOW,
                            );
                            visible = true;
                            hide_at = Some(
                                std::time::Instant::now() + Duration::from_millis(AUTO_HIDE_MS),
                            );
                        }
                        OverlayCmd::Hide => {
                            let _ = ShowWindow(hwnd, SW_HIDE);
                            visible = false;
                            hide_at = None;
                        }
                    }
                }
            }
            OVERLAY_HWND.store(0, std::sync::atomic::Ordering::Release);
        }
    }
}

#[cfg(target_os = "windows")]
fn set_real_cursor(x: i32, y: i32) -> Result<()> {
    let bounds = virtual_screen_rect().ok();
    set_real_cursor_in_bounds(x, y, bounds)
}

#[cfg(target_os = "windows")]
fn set_real_cursor_in_bounds(x: i32, y: i32, bounds: Option<ScreenRect>) -> Result<()> {
    use std::mem::size_of;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        INPUT, INPUT_0, INPUT_MOUSE, MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_MOVE,
        MOUSEEVENTF_VIRTUALDESK, MOUSEINPUT, SendInput,
    };
    suppress_cursor_watch(80);
    let record_pos = |pos: (i32, i32)| {
        if crate::config::cursor_mode() == crate::config::CursorMode::Shared
            && let Ok(mut guard) = LAST_AI_CURSOR.get_or_init(|| Mutex::new(None)).lock()
        {
            *guard = Some(pos);
        }
    };

    if let Some(bounds) = bounds
        && bounds.width > 1
        && bounds.height > 1
    {
        let width_i64 = i64::from(bounds.width);
        let height_i64 = i64::from(bounds.height);
        let tx = x.clamp(
            bounds.x,
            bounds.x.saturating_add(bounds.width).saturating_sub(1),
        );
        let ty = y.clamp(
            bounds.y,
            bounds.y.saturating_add(bounds.height).saturating_sub(1),
        );
        let nx = ((i64::from(tx) - i64::from(bounds.x)) * 65_535 + width_i64 / 2)
            / (width_i64 - 1).max(1);
        let ny = ((i64::from(ty) - i64::from(bounds.y)) * 65_535 + height_i64 / 2)
            / (height_i64 - 1).max(1);
        let input = INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT {
                    dx: nx.clamp(0, 65_535) as i32,
                    dy: ny.clamp(0, 65_535) as i32,
                    mouseData: 0,
                    dwFlags: MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        };
        let sent = unsafe { SendInput(1, &input, size_of::<INPUT>() as i32) };
        if sent == 1 {
            // SendInput queues motion asynchronously; store the clamped target
            // rather than reading a potentially stale GetCursorPos().
            record_pos((tx, ty));
            return Ok(());
        }
    }

    use windows_sys::Win32::UI::WindowsAndMessaging::SetCursorPos;
    let ok = unsafe { SetCursorPos(x, y) };
    if ok == 0 {
        bail!("SetCursorPos({x}, {y}) failed");
    }
    record_pos(get_real_cursor().unwrap_or((x, y)));
    Ok(())
}

#[cfg(target_os = "windows")]
fn get_real_cursor() -> Option<(i32, i32)> {
    use windows_sys::Win32::Foundation::POINT;
    use windows_sys::Win32::UI::WindowsAndMessaging::GetCursorPos;

    let mut pt = POINT { x: 0, y: 0 };
    let ok = unsafe { GetCursorPos(&mut pt) };
    if ok != 0 { Some((pt.x, pt.y)) } else { None }
}

#[cfg(target_os = "windows")]
fn window_class_name(hwnd: isize) -> String {
    use windows_sys::Win32::UI::WindowsAndMessaging::GetClassNameW;
    let mut buf = [0u16; 256];
    let len = unsafe { GetClassNameW(hwnd, buf.as_mut_ptr(), buf.len() as i32) };
    if len <= 0 {
        return String::new();
    }
    buf.get(..len as usize)
        .map(String::from_utf16_lossy)
        .unwrap_or_default()
}

#[cfg(target_os = "windows")]
fn post_target_class_ignores_messages(class_lower: &str) -> bool {
    class_lower.is_empty()
        || class_lower.contains("chrome_widgetwin")
        || class_lower.contains("applicationframewindow")
        || class_lower.contains("corewindow")
        || class_lower.contains("winuidesktop")
        || class_lower.contains("desktopwindowxamlsource")
        || class_lower.contains("hwndwrapper")
        || class_lower.contains("qt5qwindow")
        || class_lower.contains("qt6qwindow")
        || class_lower.contains("sunawtframe")
        || class_lower.contains("sdl_app")
        || class_lower.contains("electron")
        || class_lower.contains("mozillawindowclass")
}

#[cfg(target_os = "windows")]
fn post_target_at_point(px: i32, py: i32) -> Option<(isize, i32, i32)> {
    use windows_sys::Win32::Foundation::POINT;
    use windows_sys::Win32::Graphics::Gdi::ScreenToClient;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GA_ROOT, GetAncestor, GetClientRect, WindowFromPoint,
    };
    let hwnd = unsafe { WindowFromPoint(POINT { x: px, y: py }) };
    if hwnd == 0 {
        return None;
    }
    let root = unsafe { GetAncestor(hwnd, GA_ROOT) };
    let root_class_lower = if root != 0 {
        window_class_name(root).to_ascii_lowercase()
    } else {
        String::new()
    };
    let class_lower = window_class_name(hwnd).to_ascii_lowercase();
    if class_lower == "jarvisaicursoroverlay"
        || root_class_lower == "jarvisaicursoroverlay"
        || post_target_class_ignores_messages(&class_lower)
        || post_target_class_ignores_messages(&root_class_lower)
    {
        return None;
    }
    let mut pt = POINT { x: px, y: py };
    if unsafe { ScreenToClient(hwnd, &mut pt) } == 0 {
        return None;
    }
    let mut client_rect = windows_sys::Win32::Foundation::RECT {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    if unsafe { GetClientRect(hwnd, &mut client_rect) } == 0
        || pt.x < client_rect.left
        || pt.y < client_rect.top
        || pt.x >= client_rect.right
        || pt.y >= client_rect.bottom
    {
        // Title bars, borders, and non-client areas need real input fallback.
        return None;
    }
    Some((hwnd, pt.x, pt.y))
}

#[cfg(target_os = "windows")]
fn make_mouse_lparam(x: i32, y: i32) -> isize {
    let lo = (x as u16) as usize;
    let hi = (y as u16) as usize;
    ((hi << 16) | lo) as isize
}

#[cfg(target_os = "windows")]
fn post_mouse_click(px: i32, py: i32, button: &str, double_click: bool) -> bool {
    use std::thread;
    use windows_sys::Win32::UI::WindowsAndMessaging::PostMessageW;

    const WM_MOUSEMOVE: u32 = 0x0200;
    const WM_LBUTTONDOWN: u32 = 0x0201;
    const WM_LBUTTONUP: u32 = 0x0202;
    const WM_LBUTTONDBLCLK: u32 = 0x0203;
    const WM_RBUTTONDOWN: u32 = 0x0204;
    const WM_RBUTTONUP: u32 = 0x0205;
    const WM_RBUTTONDBLCLK: u32 = 0x0206;
    const WM_MBUTTONDOWN: u32 = 0x0207;
    const WM_MBUTTONUP: u32 = 0x0208;
    const WM_MBUTTONDBLCLK: u32 = 0x0209;
    const MK_LBUTTON: usize = 0x0001;
    const MK_RBUTTON: usize = 0x0002;
    const MK_MBUTTON: usize = 0x0010;

    let Some((hwnd, cx, cy)) = post_target_at_point(px, py) else {
        return false;
    };
    let (down, up, dbl, mk) = match button.trim().to_ascii_lowercase().as_str() {
        "right" => (WM_RBUTTONDOWN, WM_RBUTTONUP, WM_RBUTTONDBLCLK, MK_RBUTTON),
        "middle" => (WM_MBUTTONDOWN, WM_MBUTTONUP, WM_MBUTTONDBLCLK, MK_MBUTTON),
        _ => (WM_LBUTTONDOWN, WM_LBUTTONUP, WM_LBUTTONDBLCLK, MK_LBUTTON),
    };
    let lp = make_mouse_lparam(cx, cy);
    unsafe {
        let _ = PostMessageW(hwnd, WM_MOUSEMOVE, 0, lp);
        if double_click {
            if PostMessageW(hwnd, down, mk, lp) == 0
                || PostMessageW(hwnd, up, 0, lp) == 0
            {
                return false;
            }
            thread::sleep(Duration::from_millis(25));
            if PostMessageW(hwnd, dbl, mk, lp) == 0
                || PostMessageW(hwnd, up, 0, lp) == 0
            {
                return false;
            }
        } else if PostMessageW(hwnd, down, mk, lp) == 0
            || PostMessageW(hwnd, up, 0, lp) == 0
        {
            return false;
        }
    }
    true
}

#[cfg(target_os = "windows")]
fn post_mouse_stroke_path(points: &[(i32, i32)], step_delay_ms: u64) -> Result<bool> {
    use std::thread;
    use windows_sys::Win32::UI::WindowsAndMessaging::PostMessageW;

    const WM_MOUSEMOVE: u32 = 0x0200;
    const WM_LBUTTONDOWN: u32 = 0x0201;
    const WM_LBUTTONUP: u32 = 0x0202;
    const MK_LBUTTON: usize = 0x0001;

    let Some(&(sx, sy)) = points.first() else {
        return Ok(false);
    };
    let Some((hwnd, cx, cy)) = post_target_at_point(sx, sy) else {
        return Ok(false);
    };
    let start_lp = make_mouse_lparam(cx, cy);
    unsafe {
        let _ = PostMessageW(hwnd, WM_MOUSEMOVE, 0, start_lp);
        if PostMessageW(hwnd, WM_LBUTTONDOWN, MK_LBUTTON, start_lp) == 0 {
            return Ok(false);
        }
    }
    let mut stroke_res = Ok(());
    let mut last_lp = start_lp;
    let mut button_down = true;
    for (step_idx, &(px, py)) in points.iter().skip(1).enumerate() {
        if action_call_cancelled() {
            unsafe {
                let _ = PostMessageW(hwnd, WM_LBUTTONUP, 0, last_lp);
            }
            button_down = false;
            stroke_res = Err(anyhow!("Desktop action was cancelled mid-stroke."));
            break;
        }
        if is_paused() || emergency_stop_requested() {
            // Release the posted button cleanly before waiting for "resume".
            unsafe {
                let _ = PostMessageW(hwnd, WM_LBUTTONUP, 0, last_lp);
            }
            button_down = false;
            if let Err(err) = wait_if_paused() {
                stroke_res = Err(err);
                break;
            }
            unsafe {
                let _ = PostMessageW(hwnd, WM_MOUSEMOVE, 0, last_lp);
                if PostMessageW(hwnd, WM_LBUTTONDOWN, MK_LBUTTON, last_lp) == 0 {
                    stroke_res = Err(anyhow!("failed to resume posted mouse stroke."));
                    break;
                }
            }
            button_down = true;
        }
        if emergency_stop_requested() {
            stroke_res = Err(anyhow!("Emergency stop triggered mid-stroke."));
            break;
        }
        let mut pt = windows_sys::Win32::Foundation::POINT { x: px, y: py };
        let ok = unsafe {
            windows_sys::Win32::Graphics::Gdi::ScreenToClient(hwnd, &mut pt) != 0
        };
        if ok {
            last_lp = make_mouse_lparam(pt.x, pt.y);
        } else {
            unsafe {
                let _ = PostMessageW(hwnd, WM_LBUTTONUP, 0, last_lp);
            }
            button_down = false;
            stroke_res = Err(anyhow!("Target window became invalid mid-stroke."));
            break;
        }
        ai_cursor::show_at(px, py);
        unsafe {
            let _ = PostMessageW(hwnd, WM_MOUSEMOVE, MK_LBUTTON, last_lp);
        }
        // Posted messages are queued in order, so they do not need per-point
        // sleeps; yield briefly every 8 points to keep the target UI responsive.
        if step_delay_ms > 0 && step_idx % 8 == 0 {
            thread::sleep(Duration::from_millis(step_delay_ms.min(2)));
        }
    }
    if button_down {
        unsafe {
            let _ = PostMessageW(hwnd, WM_LBUTTONUP, 0, last_lp);
        }
    }
    stroke_res.map(|()| true)
}

#[cfg(target_os = "windows")]
fn post_mouse_wheel(px: i32, py: i32, delta: i32) -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging::PostMessageW;

    const WM_MOUSEWHEEL: u32 = 0x020A;
    let Some((hwnd, _cx, _cy)) = post_target_at_point(px, py) else {
        return false;
    };
    let wheel_units = delta.clamp(-200, 200).saturating_mul(120) as i16;
    let wparam = ((wheel_units as u16) as usize) << 16;
    let lparam = make_mouse_lparam(px, py);
    unsafe { PostMessageW(hwnd, WM_MOUSEWHEEL, wparam, lparam) != 0 }
}

#[cfg(target_os = "windows")]
pub fn mouse_move(x: i32, y: i32) -> Result<()> {
    ensure_dpi_aware();
    if crate::config::cursor_mode() == crate::config::CursorMode::Separate {
        ai_cursor::show_at(x, y);
        return Ok(());
    }
    ai_cursor::hide();
    set_real_cursor(x, y)
}

#[cfg(not(target_os = "windows"))]
pub fn mouse_move(_x: i32, _y: i32) -> Result<()> {
    bail!("desktop_control is only supported on Windows")
}

#[cfg(target_os = "windows")]
fn send_mouse_input(flags: u32, mouse_data: u32) -> Result<()> {
    use std::mem::size_of;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        INPUT, INPUT_0, INPUT_MOUSE, MOUSEINPUT, SendInput,
    };

    let input = INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dx: 0,
                dy: 0,
                mouseData: mouse_data,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    };

    let sent = unsafe { SendInput(1, &input, size_of::<INPUT>() as i32) };
    if sent != 1 {
        bail!("SendInput(mouse) failed");
    }
    Ok(())
}

#[cfg(target_os = "windows")]
struct CursorRestoreGuard(Option<(i32, i32)>);

#[cfg(target_os = "windows")]
impl CursorRestoreGuard {
    fn disarm(&mut self) {
        self.0 = None;
    }
}

#[cfg(target_os = "windows")]
impl Drop for CursorRestoreGuard {
    fn drop(&mut self) {
        if let Some((sx, sy)) = self.0.take() {
            let _ = set_real_cursor(sx, sy);
        }
    }
}

#[cfg(target_os = "windows")]
pub(crate) fn execute_mouse_stroke_path(points: &[(i32, i32)], step_delay_ms: u64) -> Result<()> {
    use std::thread;
    use std::time::Duration;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
    };

    if points.len() < 2 {
        return Ok(());
    }
    ensure_dpi_aware();
    wait_if_paused()?;
    let separate = crate::config::cursor_mode() == crate::config::CursorMode::Separate;
    let Some(&(sx, sy)) = points.first() else {
        return Ok(());
    };

    if separate && post_mouse_stroke_path(points, step_delay_ms)? {
        if let Some(&(ex, ey)) = points.last() {
            ai_cursor::show_at(ex, ey);
        }
        return Ok(());
    }

    let bounds = virtual_screen_rect().ok();
    let saved = if separate { get_real_cursor() } else { None };
    let mut restore_guard = CursorRestoreGuard(saved);

    if separate {
        ai_cursor::show_at(sx, sy);
    }
    set_real_cursor_in_bounds(sx, sy, bounds)?;
    thread::sleep(Duration::from_millis(4));
    send_mouse_input(MOUSEEVENTF_LEFTDOWN, 0)?;
    thread::sleep(Duration::from_millis(3));

    let mut button_down = true;
    let mut last_point = (sx, sy);
    let mut move_res = Ok(());
    for &(px, py) in points.iter().skip(1) {
        if action_call_cancelled() {
            let _ = send_mouse_input(MOUSEEVENTF_LEFTUP, 0);
            button_down = false;
            restore_guard.disarm();
            move_res = Err(anyhow!("Desktop action was cancelled mid-stroke."));
            break;
        }
        if is_paused() || emergency_stop_requested() {
            // Never leave the user's physical mouse button held while paused.
            let _ = send_mouse_input(MOUSEEVENTF_LEFTUP, 0);
            button_down = false;
            if let Err(err) = wait_if_paused() {
                restore_guard.disarm();
                move_res = Err(err);
                break;
            }
            if let Err(err) = set_real_cursor_in_bounds(last_point.0, last_point.1, bounds) {
                restore_guard.disarm();
                move_res = Err(err);
                break;
            }
            if let Err(err) = send_mouse_input(MOUSEEVENTF_LEFTDOWN, 0) {
                restore_guard.disarm();
                move_res = Err(err);
                break;
            }
            button_down = true;
        }
        if emergency_stop_requested() {
            restore_guard.disarm();
            move_res = Err(anyhow!("Emergency stop triggered mid-stroke."));
            break;
        }
        if separate {
            ai_cursor::show_at(px, py);
        }
        if let Err(err) = set_real_cursor_in_bounds(px, py, bounds) {
            move_res = Err(err);
            break;
        }
        last_point = (px, py);
        if step_delay_ms > 0 {
            thread::sleep(Duration::from_millis(step_delay_ms));
        }
    }

    let up_res = if button_down {
        send_mouse_input(MOUSEEVENTF_LEFTUP, 0)
    } else {
        Ok(())
    };
    if separate && move_res.is_ok() {
        thread::sleep(Duration::from_millis(3));
    } else if step_delay_ms > 0 && move_res.is_ok() {
        thread::sleep(Duration::from_millis(2));
    }
    move_res.and(up_res)
}

#[cfg(not(target_os = "windows"))]
pub(crate) fn execute_mouse_stroke_path(_points: &[(i32, i32)], _step_delay_ms: u64) -> Result<()> {
    bail!("execute_mouse_stroke_path is only supported on Windows")
}

#[cfg(target_os = "windows")]
pub fn mouse_click(
    x: Option<i32>,
    y: Option<i32>,
    button: &str,
    double_click: bool,
) -> Result<()> {
    use std::thread;
    use std::time::Duration;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP,
        MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP,
    };

    ensure_dpi_aware();
    wait_if_paused()?;

    let button_key = button.trim().to_ascii_lowercase();
    let (down_flag, up_flag) = match button_key.as_str() {
        "" | "left" => (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
        "right" => (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
        "middle" => (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
        other => bail!("unsupported mouse button: {other} (expected left, right, or middle)"),
    };

    let separate = crate::config::cursor_mode() == crate::config::CursorMode::Separate;
    let target = match (x, y) {
        (Some(px), Some(py)) => Some((px, py)),
        (Some(_), None) | (None, Some(_)) => {
            bail!("mouse_click requires both 'x' and 'y' when specifying coordinates.");
        }
        (None, None) if separate => ai_cursor::get_pos(),
        (None, None) => None,
    };
    if separate && target.is_none() {
        bail!("No AI cursor position available; specify x and y in Separate cursor mode.");
    }

    if separate && let Some((px, py)) = target {
        if !double_click
            && matches!(button_key.as_str(), "" | "left")
            && crate::ui_automation::click_at_point_cursor_free(px, py).unwrap_or(false)
        {
            ai_cursor::show_at(px, py);
            return Ok(());
        }
        if post_mouse_click(px, py, &button_key, double_click) {
            ai_cursor::show_at(px, py);
            return Ok(());
        }
    }

    let saved = if separate { get_real_cursor() } else { None };
    let mut restore_guard = CursorRestoreGuard(saved);

    if let Some((px, py)) = target {
        if separate {
            ai_cursor::show_at(px, py);
        }
        set_real_cursor(px, py)?;
        thread::sleep(Duration::from_millis(2));
    }

    let clicks = if double_click { 2 } else { 1 };
    let mut click_res = Ok(());
    for i in 0..clicks {
        if let Err(err) = wait_if_paused() {
            restore_guard.0 = None;
            click_res = Err(err);
            break;
        }
        if let Err(err) = send_mouse_input(down_flag, 0) {
            restore_guard.0 = None;
            click_res = Err(err);
            break;
        }
        thread::sleep(Duration::from_millis(4));
        if let Err(err) = send_mouse_input(up_flag, 0) {
            restore_guard.0 = None;
            click_res = Err(err);
            break;
        }
        if i + 1 < clicks {
            thread::sleep(Duration::from_millis(20));
        }
    }

    if restore_guard.0.is_some() {
        thread::sleep(Duration::from_millis(4));
    }

    click_res
}

#[cfg(not(target_os = "windows"))]
pub fn mouse_click(
    _x: Option<i32>,
    _y: Option<i32>,
    _button: &str,
    _double_click: bool,
) -> Result<()> {
    bail!("desktop_control is only supported on Windows")
}

#[cfg(target_os = "windows")]
pub fn mouse_drag(x1: i32, y1: i32, x2: i32, y2: i32) -> Result<()> {
    ensure_dpi_aware();
    wait_if_paused()?;
    let steps = 10i32;
    let dx = f64::from(x2) - f64::from(x1);
    let dy = f64::from(y2) - f64::from(y1);
    let mut pts: Vec<(i32, i32)> = Vec::with_capacity(12);
    pts.push((x1, y1));
    for step in 1..=steps {
        let t = f64::from(step) / f64::from(steps);
        let ix = (f64::from(x1) + dx * t).round() as i32;
        let iy = (f64::from(y1) + dy * t).round() as i32;
        pts.push((ix, iy));
    }
    execute_mouse_stroke_path(&pts, 4)
}

#[cfg(not(target_os = "windows"))]
pub fn mouse_drag(_x1: i32, _y1: i32, _x2: i32, _y2: i32) -> Result<()> {
    bail!("desktop_control is only supported on Windows")
}

#[cfg(target_os = "windows")]
pub fn mouse_scroll(delta: i32, x: Option<i32>, y: Option<i32>) -> Result<()> {
    use std::thread;
    use std::time::Duration;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::MOUSEEVENTF_WHEEL;

    ensure_dpi_aware();
    wait_if_paused()?;
    let separate = crate::config::cursor_mode() == crate::config::CursorMode::Separate;
    let target = match (x, y) {
        (Some(px), Some(py)) => Some((px, py)),
        (Some(_), None) | (None, Some(_)) => {
            bail!("mouse_scroll requires both 'x' and 'y' when specifying coordinates.");
        }
        (None, None) if separate => ai_cursor::get_pos(),
        (None, None) => None,
    };
    if separate && target.is_none() {
        bail!("No AI cursor position available; specify x and y in Separate cursor mode.");
    }

    if separate
        && let Some((px, py)) = target
        && post_mouse_wheel(px, py, delta)
    {
        ai_cursor::show_at(px, py);
        return Ok(());
    }

    let saved = if separate { get_real_cursor() } else { None };
    let _restore_guard = CursorRestoreGuard(saved);

    if let Some((px, py)) = target {
        if separate {
            ai_cursor::show_at(px, py);
        }
        set_real_cursor(px, py)?;
        thread::sleep(Duration::from_millis(6));
    }

    // Standard Win32 WHEEL_DELTA is 120 per notch; positive scrolls up, negative scrolls down.
    let wheel_units = delta.saturating_mul(120);
    let scroll_res = send_mouse_input(MOUSEEVENTF_WHEEL, wheel_units as u32);

    if saved.is_some() {
        thread::sleep(Duration::from_millis(4));
    }

    scroll_res
}

#[cfg(not(target_os = "windows"))]
pub fn mouse_scroll(_delta: i32, _x: Option<i32>, _y: Option<i32>) -> Result<()> {
    bail!("desktop_control is only supported on Windows")
}

#[cfg(target_os = "windows")]
pub fn keyboard_type(text: &str) -> Result<()> {
    use std::mem::size_of;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, SendInput,
        VK_RETURN,
    };

    if text.is_empty() {
        return Ok(());
    }
    const MAX_TYPE_CHARS: usize = 20_000;
    if text.chars().count() > MAX_TYPE_CHARS {
        bail!("keyboard_type text is too long (max {MAX_TYPE_CHARS} characters)");
    }

    let send_batch = |inputs: &mut Vec<INPUT>, contains_enter: &mut bool| -> Result<()> {
        if inputs.is_empty() {
            return Ok(());
        }
        let _ = *contains_enter;
        if crate::ui_automation::focused_element_is_password()
            .map_err(|err| anyhow!("{err:#}"))?
        {
            bail!("Refusing to type into a password/sensitive field.");
        }
        wait_if_paused()?;
        if emergency_stop_requested() {
            bail!("Emergency stop triggered during keyboard typing.");
        }
        if action_call_cancelled() {
            bail!("Desktop keyboard action was cancelled.");
        }
        let sent = unsafe {
            SendInput(
                inputs.len() as u32,
                inputs.as_ptr(),
                size_of::<INPUT>() as i32,
            )
        };
        if sent != inputs.len() as u32 {
            bail!(
                "SendInput(keyboard_type) sent {sent} of {} events",
                inputs.len()
            );
        }
        inputs.clear();
        *contains_enter = false;
        Ok(())
    };

    const BATCH_EVENTS: usize = 512;
    let mut inputs: Vec<INPUT> = Vec::with_capacity(BATCH_EVENTS);
    let mut contains_enter = false;
    let mut prev_cr = false;

    for ch in text.chars() {
        if ch == '\r' || (ch == '\n' && !prev_cr) {
            prev_cr = ch == '\r';
            if inputs.len() + 2 > BATCH_EVENTS {
                send_batch(&mut inputs, &mut contains_enter)?;
            }
            contains_enter = true;
            inputs.push(INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VK_RETURN,
                        wScan: 0,
                        dwFlags: 0,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            });
            inputs.push(INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VK_RETURN,
                        wScan: 0,
                        dwFlags: KEYEVENTF_KEYUP,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            });
            if inputs.len() >= BATCH_EVENTS {
                send_batch(&mut inputs, &mut contains_enter)?;
            }
            continue;
        }
        if ch == '\n' && prev_cr {
            prev_cr = false;
            continue;
        }
        prev_cr = false;

        let mut utf16_buf = [0u16; 2];
        let encoded = ch.encode_utf16(&mut utf16_buf);
        let needed = encoded.len().saturating_mul(2);
        // Never split a UTF-16 surrogate pair across two SendInput batches.
        if inputs.len() + needed > BATCH_EVENTS {
            send_batch(&mut inputs, &mut contains_enter)?;
        }
        for &code_unit in encoded.iter() {
            inputs.push(INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: 0,
                        wScan: code_unit,
                        dwFlags: KEYEVENTF_UNICODE,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            });
            inputs.push(INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: 0,
                        wScan: code_unit,
                        dwFlags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            });
        }
        if inputs.len() >= BATCH_EVENTS {
            send_batch(&mut inputs, &mut contains_enter)?;
        }
    }

    send_batch(&mut inputs, &mut contains_enter)?;
    Ok(())
}

#[cfg(not(target_os = "windows"))]
pub fn keyboard_type(_text: &str) -> Result<()> {
    bail!("desktop_control is only supported on Windows")
}

/// Parse a key combination string like `"Ctrl+C"`, `"Alt+Tab"`, `"Win"`, `"Ctrl+Shift+Esc"`,
/// `"Enter"`, `"F5"`, `"Up"`, etc. into a sequence of Win32 virtual key codes (`VK_*`).
pub fn parse_key_combo(combo: &str) -> Result<Vec<u16>> {
    let trimmed = combo.trim();
    if trimmed.is_empty() {
        bail!("key combo cannot be empty");
    }

    let mut keys = Vec::new();
    for raw_part in trimmed.split('+') {
        let part = raw_part.trim();
        if part.is_empty() {
            bail!("invalid key combo '{combo}': empty key segment");
        }
        let vk = parse_single_vk(part)?;
        keys.push(vk);
    }
    Ok(keys)
}

fn parse_single_vk(token: &str) -> Result<u16> {
    let lower = token.to_ascii_lowercase();
    let vk: u16 = match lower.as_str() {
        // Modifiers
        "ctrl" | "control" | "lctrl" => 0x11,   // VK_CONTROL
        "rctrl" => 0xA3,                         // VK_RCONTROL
        "alt" | "menu" | "lalt" => 0x12,         // VK_MENU
        "ralt" => 0xA5,                          // VK_RMENU
        "shift" | "lshift" => 0x10,              // VK_SHIFT
        "rshift" => 0xA1,                        // VK_RSHIFT
        "win" | "super" | "meta" | "cmd" | "lwin" => 0x5B, // VK_LWIN
        "rwin" => 0x5C,                          // VK_RWIN

        // Common control / navigation keys
        "enter" | "return" => 0x0D,              // VK_RETURN
        "esc" | "escape" => 0x1B,                // VK_ESCAPE
        "tab" => 0x09,                           // VK_TAB
        "space" | "spacebar" => 0x20,            // VK_SPACE
        "back" | "backspace" => 0x08,            // VK_BACK
        "del" | "delete" => 0x2E,                // VK_DELETE
        "ins" | "insert" => 0x2D,                // VK_INSERT
        "home" => 0x24,                          // VK_HOME
        "end" => 0x23,                           // VK_END
        "pageup" | "pgup" => 0x21,               // VK_PRIOR
        "pagedown" | "pgdn" => 0x22,             // VK_NEXT
        "up" | "arrowup" => 0x26,                // VK_UP
        "down" | "arrowdown" => 0x28,            // VK_DOWN
        "left" | "arrowleft" => 0x25,            // VK_LEFT
        "right" | "arrowright" => 0x27,          // VK_RIGHT
        "capslock" | "caps" => 0x14,             // VK_CAPITAL
        "pause" | "break" => 0x13,               // VK_PAUSE
        "printscreen" | "prtsc" | "snapshot" => 0x2C, // VK_SNAPSHOT

        // Media keys
        "volumemute" | "mute" => 0xAD,
        "volumedown" => 0xAE,
        "volumeup" => 0xAF,
        "nexttrack" => 0xB0,
        "prevtrack" => 0xB1,
        "playpause" => 0xB3,

        // Punctuation
        "-" | "minus" => 0xBD,                   // VK_OEM_MINUS
        "=" | "equal" | "equals" | "plus" => 0xBB, // VK_OEM_PLUS
        "[" => 0xDB,                             // VK_OEM_4
        "]" => 0xDD,                             // VK_OEM_6
        ";" => 0xBA,                             // VK_OEM_1
        "'" => 0xDE,                             // VK_OEM_7
        "," | "comma" => 0xBC,                   // VK_OEM_COMMA
        "." | "period" => 0xBE,                  // VK_OEM_PERIOD
        "/" | "slash" => 0xBF,                   // VK_OEM_2
        "\\" | "backslash" => 0xDC,              // VK_OEM_5
        "`" | "backtick" => 0xC0,                // VK_OEM_3

        _ => {
            // Function keys F1..F24
            if let Some(num_str) = lower.strip_prefix('f')
                && let Ok(n) = num_str.parse::<u16>()
                && (1..=24).contains(&n)
            {
                return Ok(0x70 + (n - 1)); // VK_F1 = 0x70
            }

            // Single ASCII alphanumeric character
            let bytes = lower.as_bytes();
            if bytes.len() == 1
                && let Some(&b) = bytes.first()
            {
                if b.is_ascii_lowercase() {
                    return Ok(b.to_ascii_uppercase() as u16);
                }
                if b.is_ascii_digit() {
                    return Ok(b as u16);
                }
            }

            bail!("unknown key '{token}'");
        }
    };
    Ok(vk)
}

#[cfg(target_os = "windows")]
fn is_extended_vk(vk: u16) -> bool {
    matches!(
        vk,
        0x21..=0x28 // PageUp, PageDown, End, Home, Left, Up, Right, Down
            | 0x2C  // PrintScreen (Snapshot)
            | 0x2D  // Insert
            | 0x2E  // Delete
            | 0x5B  // LWin
            | 0x5C  // RWin
            | 0xA3  // RControl
            | 0xA5  // RMenu
            | 0xAD..=0xB3 // Volume mute/down/up, media track/play keys
    )
}

#[cfg(target_os = "windows")]
pub fn keyboard_press(combo: &str) -> Result<()> {
    use std::mem::size_of;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP,
        SendInput,
    };

    let keys = parse_key_combo(combo)?;
    let mut inputs: Vec<INPUT> = Vec::with_capacity(keys.len() * 2);
    suppress_key_watch(220);

    // Key down in order
    for &vk in &keys {
        let flags = if is_extended_vk(vk) {
            KEYEVENTF_EXTENDEDKEY
        } else {
            0
        };
        inputs.push(INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: vk,
                    wScan: 0,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        });
    }

    // Key up in reverse order
    for &vk in keys.iter().rev() {
        let mut flags = KEYEVENTF_KEYUP;
        if is_extended_vk(vk) {
            flags |= KEYEVENTF_EXTENDEDKEY;
        }
        inputs.push(INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: vk,
                    wScan: 0,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        });
    }

    let sent = unsafe {
        SendInput(
            inputs.len() as u32,
            inputs.as_ptr(),
            size_of::<INPUT>() as i32,
        )
    };
    if sent != inputs.len() as u32 {
        bail!(
            "SendInput(keyboard_press) sent {sent} of {} events",
            inputs.len()
        );
    }
    Ok(())
}

#[cfg(not(target_os = "windows"))]
pub fn keyboard_press(combo: &str) -> Result<()> {
    let _ = parse_key_combo(combo)?;
    bail!("desktop_control is only supported on Windows")
}

#[cfg(target_os = "windows")]
pub fn list_windows() -> Vec<WindowInfo> {
    use windows_sys::Win32::Foundation::{BOOL, HWND, LPARAM, RECT};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetWindowRect, GetWindowTextLengthW, GetWindowTextW, IsWindowVisible,
    };

    ensure_dpi_aware();

    unsafe extern "system" fn enum_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
        unsafe {
            if IsWindowVisible(hwnd) == 0 {
                return 1;
            }
            let mut cloaked: u32 = 0;
            let dwm_hr = windows_sys::Win32::Graphics::Dwm::DwmGetWindowAttribute(
                hwnd,
                windows_sys::Win32::Graphics::Dwm::DWMWA_CLOAKED as u32,
                (&mut cloaked as *mut u32).cast(),
                std::mem::size_of::<u32>() as u32,
            );
            if dwm_hr == 0 && cloaked != 0 {
                return 1;
            }
            let mut buf = [0u16; 256];
            let mut copied = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
            if copied <= 0 {
                return 1;
            }
            let title = if copied >= buf.len() as i32 - 1 {
                let len = GetWindowTextLengthW(hwnd);
                if len > copied {
                    let mut long_buf = vec![0u16; (len as usize) + 1];
                    copied = GetWindowTextW(hwnd, long_buf.as_mut_ptr(), long_buf.len() as i32);
                    if copied <= 0 {
                        return 1;
                    }
                    long_buf
                        .get(..copied as usize)
                        .map(String::from_utf16_lossy)
                        .unwrap_or_default()
                        .trim()
                        .to_string()
                } else {
                    buf.get(..copied as usize)
                        .map(String::from_utf16_lossy)
                        .unwrap_or_default()
                        .trim()
                        .to_string()
                }
            } else {
                buf.get(..copied as usize)
                    .map(String::from_utf16_lossy)
                    .unwrap_or_default()
                    .trim()
                    .to_string()
            };
            if title.is_empty() {
                return 1;
            }

            let mut rect = RECT {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            };
            if GetWindowRect(hwnd, &mut rect) == 0 {
                return 1;
            }
            let width = rect.right.saturating_sub(rect.left);
            let height = rect.bottom.saturating_sub(rect.top);
            if width <= 0 || height <= 0 {
                return 1;
            }

            let list = &mut *(lparam as *mut Vec<WindowInfo>);
            list.push(WindowInfo {
                hwnd,
                title,
                x: rect.left,
                y: rect.top,
                width,
                height,
            });
            1
        }
    }

    let mut windows: Vec<WindowInfo> = Vec::new();
    unsafe {
        let _ = EnumWindows(Some(enum_proc), (&mut windows as *mut Vec<WindowInfo>) as LPARAM);
    }
    windows
}

#[cfg(not(target_os = "windows"))]
pub fn list_windows() -> Vec<WindowInfo> {
    Vec::new()
}

#[cfg(target_os = "windows")]
pub(crate) fn focus_hwnd(hwnd: isize) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        BringWindowToTop, IsIconic, SW_RESTORE, SW_SHOW, SetForegroundWindow, ShowWindow,
    };

    if hwnd == 0 {
        return;
    }
    unsafe {
        if IsIconic(hwnd) != 0 {
            ShowWindow(hwnd, SW_RESTORE);
        } else {
            ShowWindow(hwnd, SW_SHOW);
        }
        let _ = BringWindowToTop(hwnd);
        let _ = SetForegroundWindow(hwnd);
    }
}

#[cfg(target_os = "windows")]
pub fn focus_window(title_query: &str) -> Result<String> {
    let query = title_query.trim();
    if query.is_empty() {
        bail!("title_query cannot be empty");
    }

    let windows = list_windows();
    let matched = rank_window(&windows, query)
        .ok_or_else(|| anyhow!("no visible window found matching '{query}'"))?;

    focus_hwnd(matched.hwnd);
    Ok(matched.title)
}

#[cfg(not(target_os = "windows"))]
pub fn focus_window(_title_query: &str) -> Result<String> {
    bail!("desktop_control is only supported on Windows")
}

#[cfg(target_os = "windows")]
fn monitor_work_area(hmonitor: windows_sys::Win32::Graphics::Gdi::HMONITOR) -> Result<ScreenRect> {
    use std::mem::size_of;
    use windows_sys::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITORINFO};

    let mut info = MONITORINFO {
        cbSize: size_of::<MONITORINFO>() as u32,
        rcMonitor: unsafe { std::mem::zeroed() },
        rcWork: unsafe { std::mem::zeroed() },
        dwFlags: 0,
    };
    let ok = unsafe { GetMonitorInfoW(hmonitor, &mut info) };
    if ok == 0 {
        bail!("GetMonitorInfoW failed for monitor handle {hmonitor}");
    }
    if info.rcWork.right <= info.rcWork.left || info.rcWork.bottom <= info.rcWork.top {
        bail!("monitor work area has invalid dimensions");
    }
    Ok(ScreenRect {
        x: info.rcWork.left,
        y: info.rcWork.top,
        width: info.rcWork.right - info.rcWork.left,
        height: info.rcWork.bottom - info.rcWork.top,
    })
}

#[cfg(target_os = "windows")]
fn enumerate_monitors() -> Vec<windows_sys::Win32::Graphics::Gdi::HMONITOR> {
    use windows_sys::Win32::Foundation::{BOOL, LPARAM, RECT};
    use windows_sys::Win32::Graphics::Gdi::{EnumDisplayMonitors, HDC, HMONITOR};

    unsafe extern "system" fn enum_monitor_proc(
        hmonitor: HMONITOR,
        _hdc: HDC,
        _rect: *mut RECT,
        lparam: LPARAM,
    ) -> BOOL {
        unsafe {
            let list = &mut *(lparam as *mut Vec<HMONITOR>);
            list.push(hmonitor);
        }
        1
    }

    let mut monitors: Vec<HMONITOR> = Vec::new();
    unsafe {
        let _ = EnumDisplayMonitors(
            0,
            std::ptr::null(),
            Some(enum_monitor_proc),
            (&mut monitors as *mut Vec<HMONITOR>) as LPARAM,
        );
    }
    monitors
}

/// Restores a minimized or maximized window and returns its refreshed bounds so
/// snap/resize/move never compute coordinates from iconic `(-32000, -32000)` sentinel
/// rects or leave `WS_MAXIMIZE` set.
#[cfg(target_os = "windows")]
fn restore_if_iconic(matched: &WindowInfo) -> WindowInfo {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetWindowPlacement, GetWindowRect, IsIconic, IsZoomed, SW_RESTORE, ShowWindow,
        WINDOWPLACEMENT,
    };

    let mut refreshed = matched.clone();
    unsafe {
        let was_iconic = IsIconic(matched.hwnd) != 0;
        let was_zoomed = IsZoomed(matched.hwnd) != 0;
        if was_iconic || was_zoomed {
            let mut placement: WINDOWPLACEMENT = std::mem::zeroed();
            placement.length = std::mem::size_of::<WINDOWPLACEMENT>() as u32;
            let got_placement = GetWindowPlacement(matched.hwnd, &mut placement) != 0;
            ShowWindow(matched.hwnd, SW_RESTORE);
            let r = if was_iconic && got_placement {
                placement.rcNormalPosition
            } else {
                let mut rect = RECT {
                    left: 0,
                    top: 0,
                    right: 0,
                    bottom: 0,
                };
                if GetWindowRect(matched.hwnd, &mut rect) != 0 {
                    rect
                } else if got_placement {
                    placement.rcNormalPosition
                } else {
                    return refreshed;
                }
            };
            refreshed.x = r.left;
            refreshed.y = r.top;
            refreshed.width = r.right.saturating_sub(r.left).max(1);
            refreshed.height = r.bottom.saturating_sub(r.top).max(1);
        }
    }
    refreshed
}

/// Finds a visible window matching `query` using the alias-aware ranker.
#[cfg(target_os = "windows")]
pub fn find_window_matching(query: &str) -> Option<WindowInfo> {
    rank_window(&list_windows(), query)
}

#[cfg(not(target_os = "windows"))]
pub fn find_window_matching(_query: &str) -> Option<WindowInfo> {
    None
}

#[cfg(target_os = "windows")]
pub fn snap_window(query: &str, edge: SnapEdge) -> Result<String> {
    use windows_sys::Win32::Graphics::Gdi::{MONITOR_DEFAULTTONEAREST, MonitorFromWindow};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        SWP_NOACTIVATE, SWP_NOZORDER, SWP_SHOWWINDOW, SetWindowPos,
    };

    ensure_dpi_aware();
    let matched = rank_window(&list_windows(), query)
        .ok_or_else(|| anyhow!("no visible window found matching '{}'", query.trim()))?;
    let matched = restore_if_iconic(&matched);
    let monitor = unsafe { MonitorFromWindow(matched.hwnd, MONITOR_DEFAULTTONEAREST) };
    if monitor == 0 {
        bail!("MonitorFromWindow failed for '{}'", matched.title);
    }
    let target = snap_rect(monitor_work_area(monitor)?, edge);
    let ok = unsafe {
        SetWindowPos(
            matched.hwnd,
            0,
            target.x,
            target.y,
            target.width,
            target.height,
            SWP_NOZORDER | SWP_NOACTIVATE | SWP_SHOWWINDOW,
        )
    };
    if ok == 0 {
        bail!("SetWindowPos failed while snapping '{}'", matched.title);
    }
    let side = match edge {
        SnapEdge::Left => "left half",
        SnapEdge::Right => "right half",
        SnapEdge::TopLeft => "top-left quarter",
        SnapEdge::TopRight => "top-right quarter",
        SnapEdge::BottomLeft => "bottom-left quarter",
        SnapEdge::BottomRight => "bottom-right quarter",
        SnapEdge::Center => "center",
    };
    Ok(format!("Snapped '{}' to the {side} of its monitor.", matched.title))
}

#[cfg(not(target_os = "windows"))]
pub fn snap_window(_query: &str, _edge: SnapEdge) -> Result<String> {
    bail!("desktop_control is only supported on Windows")
}

#[cfg(target_os = "windows")]
pub fn maximize_window(query: &str) -> Result<String> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        BringWindowToTop, SW_MAXIMIZE, SetForegroundWindow, ShowWindow,
    };

    ensure_dpi_aware();
    let matched = rank_window(&list_windows(), query)
        .ok_or_else(|| anyhow!("no visible window found matching '{}'", query.trim()))?;
    unsafe {
        ShowWindow(matched.hwnd, SW_MAXIMIZE);
        let _ = BringWindowToTop(matched.hwnd);
        let _ = SetForegroundWindow(matched.hwnd);
    }
    Ok(format!("Maximized '{}'.", matched.title))
}

#[cfg(not(target_os = "windows"))]
pub fn maximize_window(_query: &str) -> Result<String> {
    bail!("desktop_control is only supported on Windows")
}

#[cfg(target_os = "windows")]
pub fn minimize_window(query: &str) -> Result<String> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{SW_MINIMIZE, ShowWindow};

    ensure_dpi_aware();
    let matched = rank_window(&list_windows(), query)
        .ok_or_else(|| anyhow!("no visible window found matching '{}'", query.trim()))?;
    unsafe {
        ShowWindow(matched.hwnd, SW_MINIMIZE);
    }
    Ok(format!("Minimized '{}'.", matched.title))
}

#[cfg(not(target_os = "windows"))]
pub fn minimize_window(_query: &str) -> Result<String> {
    bail!("desktop_control is only supported on Windows")
}

/// Computes a validated resize rectangle keeping the window's current top-left position.
pub fn resized_window_rect(current: &WindowInfo, width: i32, height: i32) -> Result<ScreenRect> {
    if !(160..=10_000).contains(&width) || !(90..=10_000).contains(&height) {
        bail!("invalid window size {width}x{height}; expected width 160..10000 and height 90..10000");
    }
    Ok(ScreenRect {
        x: current.x,
        y: current.y,
        width,
        height,
    })
}

#[cfg(target_os = "windows")]
pub fn resize_window(query: &str, width: i32, height: i32) -> Result<String> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        SWP_NOACTIVATE, SWP_NOZORDER, SWP_SHOWWINDOW, SetWindowPos,
    };

    ensure_dpi_aware();
    let matched = rank_window(&list_windows(), query)
        .ok_or_else(|| anyhow!("no visible window found matching '{}'", query.trim()))?;
    let matched = restore_if_iconic(&matched);
    let target = resized_window_rect(&matched, width, height)?;
    let ok = unsafe {
        SetWindowPos(
            matched.hwnd,
            0,
            target.x,
            target.y,
            target.width,
            target.height,
            SWP_NOZORDER | SWP_NOACTIVATE | SWP_SHOWWINDOW,
        )
    };
    if ok == 0 {
        bail!("SetWindowPos failed while resizing '{}'", matched.title);
    }
    Ok(format!(
        "Resized '{}' to {}x{}.",
        matched.title, target.width, target.height
    ))
}

#[cfg(not(target_os = "windows"))]
pub fn resize_window(_query: &str, _width: i32, _height: i32) -> Result<String> {
    bail!("desktop_control is only supported on Windows")
}

#[cfg(target_os = "windows")]
pub fn close_window(query: &str) -> Result<String> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{PostMessageW, WM_CLOSE};

    ensure_dpi_aware();
    let matched = rank_window(&list_windows(), query)
        .ok_or_else(|| anyhow!("no visible window found matching '{}'", query.trim()))?;
    let ok = unsafe { PostMessageW(matched.hwnd, WM_CLOSE, 0, 0) };
    if ok == 0 {
        bail!("PostMessageW(WM_CLOSE) failed for '{}'", matched.title);
    }
    Ok(format!("Closed '{}'.", matched.title))
}

#[cfg(not(target_os = "windows"))]
pub fn close_window(_query: &str) -> Result<String> {
    bail!("desktop_control is only supported on Windows")
}

#[cfg(target_os = "windows")]
pub fn move_window_to_monitor(query: &str, direction: MonitorDirection) -> Result<String> {
    use windows_sys::Win32::Graphics::Gdi::{MONITOR_DEFAULTTONEAREST, MonitorFromWindow};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        SWP_NOACTIVATE, SWP_NOZORDER, SWP_SHOWWINDOW, SetWindowPos,
    };

    ensure_dpi_aware();
    let matched = rank_window(&list_windows(), query)
        .ok_or_else(|| anyhow!("no visible window found matching '{}'", query.trim()))?;
    let matched = restore_if_iconic(&matched);
    let monitors = enumerate_monitors();
    if monitors.is_empty() {
        bail!("no monitors found for moving '{}'", matched.title);
    }
    let current_monitor = unsafe { MonitorFromWindow(matched.hwnd, MONITOR_DEFAULTTONEAREST) };
    let current_index = monitors
        .iter()
        .position(|&m| m == current_monitor)
        .ok_or_else(|| anyhow!("current monitor not found in display enumeration"))?;
    let target_index = step_monitor_index(current_index, monitors.len(), direction)
        .ok_or_else(|| anyhow!("no target monitor available"))?;
    let Some(&target_mon) = monitors.get(target_index) else {
        bail!("no target monitor available");
    };
    let work = monitor_work_area(target_mon)?;
    let width = matched.width.min(work.width).max(1);
    let height = matched.height.min(work.height).max(1);
    let x = work.x + (work.width - width) / 2;
    let y = work.y + (work.height - height) / 2;
    let ok = unsafe {
        SetWindowPos(
            matched.hwnd,
            0,
            x,
            y,
            width,
            height,
            SWP_NOZORDER | SWP_NOACTIVATE | SWP_SHOWWINDOW,
        )
    };
    if ok == 0 {
        bail!("SetWindowPos failed while moving '{}'", matched.title);
    }
    let label = match direction {
        MonitorDirection::Next => "next",
        MonitorDirection::Previous => "previous",
    };
    Ok(format!(
        "Moved '{}' to the {label} monitor ({}/{}) centered at ({x}, {y}).",
        matched.title,
        target_index + 1,
        monitors.len()
    ))
}

#[cfg(target_os = "windows")]
pub fn move_window_to_monitor_index(query: &str, target_index: usize) -> Result<String> {
    use windows_sys::Win32::Graphics::Gdi::{MONITOR_DEFAULTTONEAREST, MonitorFromWindow};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        SWP_NOACTIVATE, SWP_NOZORDER, SWP_SHOWWINDOW, SetWindowPos,
    };

    ensure_dpi_aware();
    let matched = rank_window(&list_windows(), query)
        .ok_or_else(|| anyhow!("no visible window found matching '{}'", query.trim()))?;
    let matched = restore_if_iconic(&matched);
    let monitors = enumerate_monitors();
    let Some(&target_monitor) = monitors.get(target_index) else {
        bail!(
            "monitor index {target_index} out of range (found {} monitor(s))",
            monitors.len()
        );
    };
    let current_monitor = unsafe { MonitorFromWindow(matched.hwnd, MONITOR_DEFAULTTONEAREST) };
    if current_monitor == target_monitor {
        return Ok(format!(
            "'{}' is already on monitor {}.",
            matched.title, target_index
        ));
    }
    let work = monitor_work_area(target_monitor)?;
    let width = matched.width.min(work.width).max(1);
    let height = matched.height.min(work.height).max(1);
    let x = work.x + (work.width - width) / 2;
    let y = work.y + (work.height - height) / 2;
    let ok = unsafe {
        SetWindowPos(
            matched.hwnd,
            0,
            x,
            y,
            width,
            height,
            SWP_NOZORDER | SWP_NOACTIVATE | SWP_SHOWWINDOW,
        )
    };
    if ok == 0 {
        bail!("SetWindowPos failed while moving '{}'", matched.title);
    }
    Ok(format!(
        "Moved '{}' to monitor {target_index} ({}/{}) centered at ({x}, {y}).",
        matched.title,
        target_index + 1,
        monitors.len()
    ))
}

#[cfg(not(target_os = "windows"))]
pub fn move_window_to_monitor_index(_query: &str, _target_index: usize) -> Result<String> {
    bail!("desktop_control is only supported on Windows")
}

#[cfg(not(target_os = "windows"))]
pub fn move_window_to_monitor(_query: &str, _direction: MonitorDirection) -> Result<String> {
    bail!("desktop_control is only supported on Windows")
}

#[cfg(target_os = "windows")]
pub fn hide_other_windows(query: &str) -> Result<String> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, SW_MINIMIZE, ShowWindow,
    };

    ensure_dpi_aware();
    let windows = list_windows();
    let query = query.trim();
    let (keep_hwnd, keep_title) = if query.is_empty() {
        let foreground = unsafe { GetForegroundWindow() };
        if foreground == 0 {
            (0, None)
        } else {
            let title = windows
                .iter()
                .find(|w| w.hwnd == foreground)
                .map(|w| w.title.clone());
            (foreground, title)
        }
    } else {
        let matched = rank_window(&windows, query)
            .ok_or_else(|| anyhow!("no visible window found matching '{query}'"))?;
        (matched.hwnd, Some(matched.title))
    };

    let own_pid = std::process::id();
    let mut hidden = 0usize;
    for window in &windows {
        if window.hwnd == keep_hwnd {
            continue;
        }
        let mut win_pid: u32 = 0;
        unsafe {
            windows_sys::Win32::UI::WindowsAndMessaging::GetWindowThreadProcessId(
                window.hwnd,
                &mut win_pid,
            );
        }
        if win_pid == own_pid {
            continue;
        }
        if window.title.eq_ignore_ascii_case("Program Manager")
            || window_class_name(window.hwnd)
                .eq_ignore_ascii_case("Shell_TrayWnd")
        {
            continue;
        }
        unsafe {
            ShowWindow(window.hwnd, SW_MINIMIZE);
        }
        hidden += 1;
    }
    match keep_title {
        Some(title) => Ok(format!(
            "Hid {hidden} other window(s), keeping '{title}'."
        )),
        None => Ok(format!("Hid {hidden} window(s).")),
    }
}

#[cfg(not(target_os = "windows"))]
pub fn hide_other_windows(_query: &str) -> Result<String> {
    bail!("desktop_control is only supported on Windows")
}

/// Removes conversational filler from a spoken app target, e.g.
/// `"discord application on my pc"` -> `"discord"` and `"the calculator app for me"` ->
/// `"calculator"`. Preserves multi-word app names like `"visual studio code"`.
pub fn clean_app_target(target: &str) -> String {
    let original = target.trim();
    let mut tokens: Vec<&str> = original.split_whitespace().collect();
    while tokens.len() > 1
        && matches!(
            tokens.first().map(|s| s.to_ascii_lowercase()).as_deref(),
            Some("the" | "a" | "an" | "my")
        )
    {
        tokens.remove(0);
    }
    loop {
        let before = tokens.len();
        if tokens.len() > 1
            && matches!(
                tokens.last().map(|s| s.to_ascii_lowercase()).as_deref(),
                Some("please" | "app" | "application" | "program" | "software" | "game")
            )
        {
            tokens.pop();
            continue;
        }
        const TRAILING_PHRASES: &[&[&str]] = &[
            &["on", "my", "screen"],
            &["on", "the", "screen"],
            &["on", "my", "display"],
            &["on", "the", "display"],
            &["on", "screen"],
            &["on", "display"],
            &["on", "my", "pc"],
            &["on", "my", "computer"],
            &["on", "the", "pc"],
            &["on", "the", "computer"],
            &["on", "this", "pc"],
            &["on", "this", "computer"],
            &["on", "pc"],
            &["for", "me"],
            &["for", "us"],
            &["right", "now"],
        ];
        for phrase in TRAILING_PHRASES {
            if tokens.len() > phrase.len()
                && tokens
                    .get(tokens.len() - phrase.len()..)
                    .is_some_and(|tail| {
                        tail.iter()
                            .zip(phrase.iter())
                            .all(|(got, want)| got.eq_ignore_ascii_case(want))
                    })
            {
                tokens.truncate(tokens.len() - phrase.len());
                break;
            }
        }
        if tokens.len() == before {
            break;
        }
    }
    let mut cleaned = if tokens.is_empty() {
        original.to_string()
    } else {
        tokens.join(" ")
    };
    if cleaned.len() > 4
        && let Some(tail) = cleaned.as_bytes().last_chunk::<4>()
        && tail.eq_ignore_ascii_case(b".exe")
    {
        cleaned.truncate(cleaned.len() - 4);
    }
    cleaned
}

fn normalized_app_key(text: &str) -> String {
    text.to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn compact_app_key(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .collect::<String>()
        .to_ascii_lowercase()
}

/// Canonical app-name aliases understood by the desktop launcher. Shared with
/// transcript cleanup so spoken numerals / phonetic forms resolve to the real app/game.
fn app_alias_target(base: &str) -> Option<&'static str> {
    match base {
        "vscode" | "vs code" => Some("visual studio code"),
        "chrome" | "google chrome" => Some("google chrome"),
        "edge" | "microsoft edge" => Some("microsoft edge"),
        "word" => Some("microsoft word"),
        "excel" => Some("microsoft excel"),
        "cmd" => Some("command prompt"),
        "terminal" => Some("windows terminal"),
        "explorer" => Some("file explorer"),
        "scheme" | "seem" => Some("steam"),
        "steam game" | "steam app" => Some("steam"),
        "schedule 1" | "schedule one" => Some("schedule i"),
        "dbd" | "dead by day light" | "that by daylight" => Some("dead by daylight"),
        "hearts of iron 4" | "hearts of iron four" => Some("hearts of iron iv"),
        "mortal kombat eleven" => Some("mortal kombat 11"),
        "buckshot" => Some("buckshot roulette"),
        "r6" | "r6s" | "rainbow six" | "rainbow 6" | "rainbow six siege"
        | "rainbow 6 siege" => Some("tom clancy s rainbow six siege"),
        _ => None,
    }
}

fn roman_numeral_small(n: u32) -> Option<&'static str> {
    Some(match n {
        1 => "i",
        2 => "ii",
        3 => "iii",
        4 => "iv",
        5 => "v",
        6 => "vi",
        7 => "vii",
        8 => "viii",
        9 => "ix",
        10 => "x",
        11 => "xi",
        12 => "xii",
        _ => return None,
    })
}

fn roman_to_small(value: &str) -> Option<&'static str> {
    Some(match value {
        "i" => "1",
        "ii" => "2",
        "iii" => "3",
        "iv" => "4",
        "v" => "5",
        "vi" => "6",
        "vii" => "7",
        "viii" => "8",
        "ix" => "9",
        "x" => "10",
        "xi" => "11",
        "xii" => "12",
        _ => return None,
    })
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        if let Some(slot) = cur.get_mut(0) {
            *slot = i + 1;
        }
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            let del = prev.get(j + 1).copied().unwrap_or(0) + 1;
            let ins = cur.get(j).copied().unwrap_or(0) + 1;
            let sub = prev.get(j).copied().unwrap_or(0) + cost;
            if let Some(slot) = cur.get_mut(j + 1) {
                *slot = del.min(ins).min(sub);
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev.get(b.len()).copied().unwrap_or(a.len().max(b.len()))
}

fn fuzzy_app_score(candidate_compact: &str, query_compact: &str) -> u32 {
    let max_len = candidate_compact.len().max(query_compact.len());
    let min_len = candidate_compact.len().min(query_compact.len());
    if max_len < 8 || max_len.saturating_sub(min_len) * 4 > max_len {
        return 0;
    }
    let dist = edit_distance(candidate_compact, query_compact);
    if dist * 4 <= max_len { 45 } else { 0 }
}

fn app_query_variants(query: &str) -> Vec<String> {
    let cleaned = clean_app_target(query);
    let base = normalized_app_key(&cleaned);
    let mut variants = vec![base.clone()];
    let mut push = |value: String| {
        if !value.is_empty() && !variants.iter().any(|v| v == &value) {
            variants.push(value);
        }
    };
    if let Some(alias) = app_alias_target(&base) {
        push(alias.to_string());
    }
    // Handle trailing numbers / roman numerals generically ("Schedule 1" <-> "Schedule I").
    if let Some((prefix, last)) = base.rsplit_once(' ') {
        if let Ok(number) = last.parse::<u32>()
            && let Some(roman) = roman_numeral_small(number)
        {
            push(format!("{prefix} {roman}"));
        }
        if let Some(number) = roman_to_small(last) {
            push(format!("{prefix} {number}"));
        }
    }
    variants
}

#[derive(Debug, Clone)]
struct QueryVariant {
    key: String,
    compact: String,
    key_prefix_space: String,
    space_key: String,
    space_key_space: String,
}

/// Precomputed cleaned/normalized query variants shared across every candidate compared during
/// app and window ranking, avoiding repeated normalization and formatted-string allocations.
#[derive(Debug, Clone)]
struct AppQueryMatcher {
    variants: Vec<QueryVariant>,
}

impl AppQueryMatcher {
    fn new(query: &str) -> Self {
        let mut variants = Vec::new();
        for variant in app_query_variants(query) {
            let key = normalized_app_key(&variant);
            if key.is_empty() {
                continue;
            }
            let compact = compact_app_key(&key);
            variants.push(QueryVariant {
                key_prefix_space: format!("{key} "),
                space_key: format!(" {key}"),
                space_key_space: format!(" {key} "),
                key,
                compact,
            });
        }
        Self { variants }
    }

    fn score_name(&self, candidate_name: &str) -> Option<u32> {
        let candidate = normalized_app_key(candidate_name);
        self.score_normalized(&candidate)
    }

    fn score_normalized(&self, candidate: &str) -> Option<u32> {
        if candidate.is_empty()
            || candidate.contains("uninstall")
            || candidate.contains("readme")
            || candidate.contains("website")
        {
            return None;
        }
        let candidate_compact = compact_app_key(candidate);
        let mut best: Option<u32> = None;
        for variant in &self.variants {
            let score = if candidate == variant.key {
                100
            } else if candidate_compact == variant.compact {
                95
            } else if candidate.starts_with(&variant.key_prefix_space) {
                85
            } else if candidate.ends_with(&variant.space_key)
                || candidate.contains(&variant.space_key_space)
            {
                70
            } else if candidate_compact.starts_with(&variant.compact) {
                60
            } else {
                fuzzy_app_score(&candidate_compact, &variant.compact)
            };
            if score > 0 {
                best = Some(best.map_or(score, |b| b.max(score)));
            }
        }
        best
    }
}

/// Picks the best matching installed-app shortcut/executable for a query using pure ranking
/// logic (tested without touching the Start Menu).
pub fn rank_app_candidates(candidates: &[(PathBuf, String)], query: &str) -> Option<PathBuf> {
    let matcher = AppQueryMatcher::new(query);
    rank_candidates_by(candidates, &matcher, normalized_app_key)
}

fn rank_app_candidates_with_matcher(
    candidates: &[(PathBuf, String)],
    matcher: &AppQueryMatcher,
) -> Option<PathBuf> {
    rank_candidates_by(candidates, matcher, normalized_app_key)
}

/// Ranks a pre-normalized candidate index (used for the cached Start Menu index).
fn rank_prepared_candidates(
    candidates: &[(PathBuf, String)],
    matcher: &AppQueryMatcher,
) -> Option<PathBuf> {
    rank_candidates_by(candidates, matcher, str::to_owned)
}

fn rank_candidates_by(
    candidates: &[(PathBuf, String)],
    matcher: &AppQueryMatcher,
    normalize: impl Fn(&str) -> String,
) -> Option<PathBuf> {
    let mut best: Option<(u32, usize, &PathBuf)> = None;
    for (path, name) in candidates {
        let candidate = normalize(name);
        let Some(score) = matcher.score_normalized(&candidate) else {
            continue;
        };
        let name_len = candidate.len();
        let better = match best {
            None => true,
            Some((best_score, best_len, best_path)) => {
                (score > best_score)
                    || (score == best_score
                        && (name_len < best_len
                            || (name_len == best_len && path < best_path)))
            }
        };
        if better {
            best = Some((score, name_len, path));
        }
    }
    best.map(|(_, _, path)| path.clone())
}

#[cfg(target_os = "windows")]
fn collect_shortcuts_recursive(
    dir: &Path,
    depth: usize,
    out: &mut Vec<(PathBuf, String)>,
) {
    if depth == 0 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_shortcuts_recursive(&path, depth - 1, out);
            continue;
        }
        let is_shortcut = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("lnk") || ext.eq_ignore_ascii_case("url"));
        if !is_shortcut {
            continue;
        }
        if let Some(stem) = path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            out.push((path.clone(), stem.to_string()));
        }
    }
}

fn is_launchable_steam_game_name(name: &str) -> bool {
    let trimmed = name.trim();
    if trimmed.len() < 2 {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    !lower.contains("steamworks common redistributables")
        && !lower.contains("steam linux runtime")
        && !lower.starts_with("proton ")
        && lower != "proton"
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstalledSteamGame {
    pub appid: String,
    pub name: String,
}

fn valve_value_after_key(line: &str, key: &str) -> Option<String> {
    let trimmed = line.trim_start();
    let needle = format!("\"{key}\"");
    let rest = trimmed.strip_prefix(&needle)?;
    let rest = rest.trim_start();
    let chars = rest.strip_prefix('\"')?.chars();
    let mut value = String::new();
    let mut escaped = false;
    for ch in chars {
        if escaped {
            match ch {
                '\\' | '"' => value.push(ch),
                other => {
                    value.push('\\');
                    value.push(other);
                }
            }
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some(value);
        } else {
            value.push(ch);
        }
    }
    None
}

fn parse_steam_appmanifest_text(text: &str) -> Option<InstalledSteamGame> {
    let mut appid = None;
    let mut name = None;
    for line in text.lines() {
        if appid.is_none() {
            appid = valve_value_after_key(line, "appid");
        }
        if name.is_none() {
            name = valve_value_after_key(line, "name");
        }
        if appid.is_some() && name.is_some() {
            break;
        }
    }
    let appid = appid?.trim().to_string();
    let name = name?.trim().to_string();
    if appid.is_empty() || name.is_empty() {
        return None;
    }
    Some(InstalledSteamGame { appid, name })
}

fn parse_steam_library_folders(text: &str) -> Vec<String> {
    let mut paths = Vec::new();
    for line in text.lines() {
        if let Some(path) = valve_value_after_key(line, "path")
            && !path.trim().is_empty()
        {
            paths.push(path);
        }
    }
    paths
}

#[cfg(target_os = "windows")]
fn steam_install_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(key) = winreg::RegKey::predef(winreg::enums::HKEY_CURRENT_USER)
        .open_subkey("Software\\Valve\\Steam")
    {
        if let Ok(path) = key.get_value::<String, _>("SteamPath") {
            roots.push(PathBuf::from(path));
        }
        if let Ok(path) = key.get_value::<String, _>("InstallPath") {
            roots.push(PathBuf::from(path));
        }
    }
    for var in ["ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"] {
        if let Some(base) = std::env::var_os(var) {
            roots.push(PathBuf::from(base).join("Steam"));
        }
    }
    let mut seen = HashSet::new();
    roots
        .into_iter()
        .filter(|path| seen.insert(path.to_string_lossy().to_ascii_lowercase()))
        .collect()
}

#[cfg(target_os = "windows")]
fn discover_steam_games() -> Vec<InstalledSteamGame> {
    let mut libraries = Vec::new();
    let mut seen_libs = HashSet::new();
    for root in steam_install_roots() {
        if !root.is_dir() {
            continue;
        }
        if seen_libs.insert(root.to_string_lossy().to_ascii_lowercase()) {
            libraries.push(root.clone());
        }
        let vdf = root.join("steamapps").join("libraryfolders.vdf");
        if let Ok(text) = std::fs::read_to_string(&vdf) {
            for path in parse_steam_library_folders(&text) {
                let path = PathBuf::from(path);
                if seen_libs.insert(path.to_string_lossy().to_ascii_lowercase()) {
                    libraries.push(path);
                }
            }
        }
    }
    let mut games = Vec::new();
    let mut seen = HashSet::new();
    for library in libraries {
        let steamapps = if library
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("steamapps"))
        {
            library.clone()
        } else {
            library.join("steamapps")
        };
        let Ok(entries) = std::fs::read_dir(&steamapps) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let file_name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if !file_name.starts_with("appmanifest_") || !file_name.ends_with(".acf") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let Some(game) = parse_steam_appmanifest_text(&text) else {
                continue;
            };
            if is_launchable_steam_game_name(&game.name)
                && seen.insert(game.appid.clone())
            {
                games.push(game);
            }
        }
    }
    games.sort_by_key(|a| a.name.to_ascii_lowercase());
    games
}

#[cfg(not(target_os = "windows"))]
fn discover_steam_games() -> Vec<InstalledSteamGame> {
    Vec::new()
}

fn rank_steam_games(games: &[InstalledSteamGame], query: &str) -> Option<InstalledSteamGame> {
    let matcher = AppQueryMatcher::new(query);
    let mut best: Option<(u32, usize, &InstalledSteamGame)> = None;
    for game in games {
        let Some(score) = matcher.score_name(&game.name) else {
            continue;
        };
        let name_len = game.name.len();
        let better = match best {
            None => true,
            Some((best_score, best_len, _)) => {
                score > best_score || (score == best_score && name_len < best_len)
            }
        };
        if better {
            best = Some((score, name_len, game));
        }
    }
    best.map(|(_, _, game)| game.clone())
}

#[cfg(target_os = "windows")]
struct SteamGamesCache {
    scanned_at: Instant,
    games: Vec<InstalledSteamGame>,
}

#[cfg(target_os = "windows")]
fn find_steam_game(query: &str) -> Option<InstalledSteamGame> {
    const CACHE_TTL: Duration = Duration::from_secs(60);
    static CACHE: OnceLock<Mutex<Option<SteamGamesCache>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = cache.lock()
        && let Some(entry) = guard.as_ref()
        && entry.scanned_at.elapsed() < CACHE_TTL
    {
        return rank_steam_games(&entry.games, query);
    }
    let games = discover_steam_games();
    let found = rank_steam_games(&games, query);
    if let Ok(mut guard) = cache.lock() {
        *guard = Some(SteamGamesCache {
            scanned_at: Instant::now(),
            games,
        });
    }
    found
}

#[cfg(target_os = "windows")]
struct StartMenuCache {
    scanned_at: Instant,
    shortcuts: Vec<(PathBuf, String)>,
}

#[cfg(target_os = "windows")]
fn scan_start_menu_shortcuts() -> Vec<(PathBuf, String)> {
    let mut shortcuts = Vec::new();
    if let Some(appdata) = std::env::var_os("APPDATA") {
        collect_shortcuts_recursive(
            &PathBuf::from(appdata)
                .join("Microsoft")
                .join("Windows")
                .join("Start Menu")
                .join("Programs"),
            4,
            &mut shortcuts,
        );
    }
    if let Some(programdata) = std::env::var_os("PROGRAMDATA") {
        collect_shortcuts_recursive(
            &PathBuf::from(programdata)
                .join("Microsoft")
                .join("Windows")
                .join("Start Menu")
                .join("Programs"),
            4,
            &mut shortcuts,
        );
    }
    shortcuts
        .into_iter()
        .map(|(path, name)| (path, normalized_app_key(&name)))
        .collect()
}

#[cfg(target_os = "windows")]
fn find_start_menu_shortcut(query: &str) -> Option<PathBuf> {
    const CACHE_TTL: Duration = Duration::from_secs(60);
    const MISS_RESCAN_AGE: Duration = Duration::from_secs(5);
    static CACHE: OnceLock<Mutex<Option<StartMenuCache>>> = OnceLock::new();

    let matcher = AppQueryMatcher::new(query);
    if matcher.variants.is_empty() {
        return None;
    }
    let cache = CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = cache.lock()
        && let Some(entry) = guard.as_ref()
        && entry.scanned_at.elapsed() < CACHE_TTL
    {
        if let Some(path) = rank_prepared_candidates(&entry.shortcuts, &matcher) {
            return Some(path);
        }
        // A fresh miss avoids rescanning on every failed launch, while a short grace window
        // still picks up apps installed moments after the last scan.
        if entry.scanned_at.elapsed() < MISS_RESCAN_AGE {
            return None;
        }
    }

    let shortcuts = scan_start_menu_shortcuts();
    let found = rank_prepared_candidates(&shortcuts, &matcher);
    if let Ok(mut guard) = cache.lock() {
        *guard = Some(StartMenuCache {
            scanned_at: Instant::now(),
            shortcuts,
        });
    }
    found
}

#[cfg(target_os = "windows")]
fn find_installed_executable(query: &str) -> Option<PathBuf> {
    let matcher = AppQueryMatcher::new(query);
    let mut roots: Vec<PathBuf> = Vec::new();
    for var in ["LOCALAPPDATA", "APPDATA", "PROGRAMFILES", "PROGRAMFILES(X86)"] {
        if let Some(value) = std::env::var_os(var) {
            roots.push(PathBuf::from(value));
        }
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        roots.push(PathBuf::from(local).join("Programs"));
    }

    // Look in folders whose name matches the requested app (e.g. %LOCALAPPDATA%\Discord).
    for root in &roots {
        let Ok(entries) = std::fs::read_dir(root) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                let dir_name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("");
                if matcher.score_name(dir_name).is_none() {
                    continue;
                }
                let mut exes = Vec::new();
                if let Ok(files) = std::fs::read_dir(&path) {
                    for file in files.flatten() {
                        let file_path = file.path();
                        if !file_path.is_file() {
                            continue;
                        }
                        let is_exe = file_path
                            .extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("exe"));
                        if !is_exe {
                            continue;
                        }
                        if let Some(stem) = file_path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        {
                            exes.push((file_path.clone(), stem.to_string()));
                        }
                    }
                }
                if let Some(exe) = rank_app_candidates_with_matcher(&exes, &matcher) {
                    return Some(exe);
                }
            } else if path.is_file() {
                let is_exe = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("exe"));
                if is_exe
                    && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
                    && matcher.score_name(stem).is_some_and(|score| score >= 80)
                {
                    return Some(path);
                }
            }
        }
    }

    // Executables available on PATH (e.g. notepad.exe).
    let raw_name = query.trim();
    let file_names = if raw_name.to_ascii_lowercase().ends_with(".exe") {
        vec![raw_name.to_string()]
    } else {
        vec![
            format!("{raw_name}.exe"),
            format!("{}.exe", raw_name.replace(' ', "")),
        ]
    };
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for file_name in &file_names {
                let candidate = dir.join(file_name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

#[cfg(target_os = "windows")]
fn launch_windows_path(path: &Path) -> Result<()> {
    open::that_detached(path)
        .with_context(|| format!("failed to launch {}", path.display()))
}

#[cfg(target_os = "windows")]
fn resolve_windows_app(query: &str) -> Option<PathBuf> {
    find_start_menu_shortcut(query).or_else(|| find_installed_executable(query))
}

pub fn launch_app(target: &str) -> Result<()> {
    launch_app_with_policy(target, None)
}

pub(crate) fn launch_app_with_policy(
    target: &str,
    policy_cfg: Option<&crate::config::DesktopControlConfig>,
) -> Result<()> {
    let trimmed = target.trim().trim_matches('"');
    if trimmed.is_empty() {
        bail!("launch target cannot be empty");
    }

    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("mailto:")
    {
        if let Some(cfg) = policy_cfg {
            check_url_policy(trimmed, cfg)?;
        }
        open::that_detached(trimmed)
            .with_context(|| format!("failed to open URL '{trimmed}'"))?;
        return Ok(());
    }
    if lower.starts_with("www.") {
        let url = format!("https://{trimmed}");
        if let Some(cfg) = policy_cfg {
            check_url_policy(&url, cfg)?;
        }
        open::that_detached(&url).with_context(|| format!("failed to open URL '{url}'"))?;
        return Ok(());
    }

    let cleaned = clean_app_target(trimmed);
    if cleaned.is_empty() {
        bail!("launch target cannot be empty");
    }

    let looks_like_path = |s: &str| {
        Path::new(s).is_absolute()
            || s.contains('\\')
            || s.contains('/')
            || s.contains(':')
            || s.starts_with('.')
    };

    // Only treat as a direct filesystem path when it actually looks like a path
    // (avoiding CWD collisions such as `logs`, `models`, or `skills`).
    if looks_like_path(trimmed) {
        let direct = Path::new(trimmed);
        if direct.exists() {
            if let Some(cfg) = policy_cfg {
                check_app_policy(trimmed, cfg)?;
            }
            #[cfg(target_os = "windows")]
            {
                return launch_windows_path(direct);
            }
            #[cfg(not(target_os = "windows"))]
            {
                return open::that_detached(direct)
                    .with_context(|| format!("failed to open {}", direct.display()));
            }
        }
    }
    if looks_like_path(&cleaned) {
        let direct_cleaned = Path::new(&cleaned);
        if direct_cleaned.exists() {
            if let Some(cfg) = policy_cfg {
                check_app_policy(&cleaned, cfg)?;
            }
            #[cfg(target_os = "windows")]
            {
                return launch_windows_path(direct_cleaned);
            }
            #[cfg(not(target_os = "windows"))]
            {
                return open::that_detached(direct_cleaned)
                    .with_context(|| format!("failed to open {}", direct_cleaned.display()));
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        if let Some(mapped) = crate::app_index::resolve_mapped_app(&cleaned) {
            if let Some(cfg) = policy_cfg {
                check_app_policy_aliases(&[trimmed, mapped.name.as_str(), mapped.target.as_str()], cfg)?;
            }
            tracing::info!(
                requested = %trimmed,
                cleaned = %cleaned,
                mapped = %mapped.name,
                target = %mapped.target,
                source = %mapped.source,
                "launching auto-mapped desktop application"
            );
            open::that_detached(&mapped.target)
                .with_context(|| format!("failed to launch '{}' ({})", mapped.name, mapped.target))?;
            return Ok(());
        }
        if let Some(resolved) = resolve_windows_app(&cleaned) {
            if let Some(cfg) = policy_cfg {
                let resolved_str = resolved.to_string_lossy();
                if let Some(stem) = resolved.file_stem().and_then(|s| s.to_str()) {
                    check_app_policy_aliases(&[trimmed, resolved_str.as_ref(), stem], cfg)?;
                } else {
                    check_app_policy_aliases(&[trimmed, resolved_str.as_ref()], cfg)?;
                }
            }
            tracing::info!(
                requested = %trimmed,
                cleaned = %cleaned,
                resolved = %resolved.display(),
                "launching desktop application"
            );
            return launch_windows_path(&resolved);
        }
        if let Some(game) = find_steam_game(&cleaned) {
            if let Some(cfg) = policy_cfg {
                check_app_policy_aliases(&[trimmed, game.name.as_str(), "steam"], cfg)?;
            }
            let url = format!("steam://rungameid/{}", game.appid);
            tracing::info!(
                requested = %trimmed,
                cleaned = %cleaned,
                game = %game.name,
                appid = %game.appid,
                "launching installed Steam game"
            );
            open::that_detached(&url)
                .with_context(|| format!("failed to launch Steam game '{}'", game.name))?;
            return Ok(());
        }
        bail!(
            "no installed application found matching '{}'. Check the Start Menu name or pass the full path to the .exe",
            cleaned
        )
    }

    #[cfg(not(target_os = "windows"))]
    {
        let _ = policy_cfg;
        bail!("desktop_control is only supported on Windows")
    }
}

struct ToolSpec {
    name: &'static str,
    description: &'static str,
    parameters: Value,
}

fn tool_specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "capture_screen",
            description: "Capture a compressed screenshot of the primary desktop monitor (or an optional x/y/width/height region) at 80% of the host display resolution so you can see what is currently on screen. Pass image pixel coordinates (x: 0..img_w, y: 0..img_h) directly matching the top/left ruler to mouse tools — J.A.R.V.I.S. automatically scales them to your monitor.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "max_width": {
                        "type": "integer",
                        "description": "Deprecated and ignored; screenshots are always sent at 80% of host resolution. Mouse tools default to image pixels matching the ruler; pass coord_space='screen' for absolute screen pixels."
                    },
                    "x": { "type": "integer", "description": "Optional left edge of a capture region in screen pixels." },
                    "y": { "type": "integer", "description": "Optional top edge of a capture region in screen pixels." },
                    "width": { "type": "integer", "description": "Optional width of a capture region in screen pixels." },
                    "height": { "type": "integer", "description": "Optional height of a capture region in screen pixels." },
                    "annotate": { "type": "boolean", "description": "Optional: draw numbered Set-of-Mark element badges on the screenshot and return their coordinates (default false)." }
                },
                "required": []
            }),
        },
        ToolSpec {
            name: "mouse_move",
            description: "Move the mouse cursor to (x, y). By default coordinates inside the last screenshot are auto-scaled to screen space; set coord_space='screen' for absolute screen pixels.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "x": { "type": "integer", "description": "Horizontal coordinate in pixels (image pixels by default when matching the last screenshot)." },
                    "y": { "type": "integer", "description": "Vertical coordinate in pixels." },
                    "coord_space": { "type": "string", "enum": ["auto", "image", "screen"], "description": "Coordinate space (default 'auto'). Use 'screen' for absolute coordinates returned by list_elements/find_element." }
                },
                "required": ["x", "y"]
            }),
        },
        ToolSpec {
            name: "mouse_click",
            description: "Click a mouse button, optionally moving to (x, y) first. Set coord_space='screen' for absolute UIA coordinates.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "x": { "type": "integer", "description": "Optional horizontal coordinate in pixels." },
                    "y": { "type": "integer", "description": "Optional vertical coordinate in pixels." },
                    "coord_space": { "type": "string", "enum": ["auto", "image", "screen"], "description": "Coordinate space (default 'auto')." },
                    "button": {
                        "type": "string",
                        "enum": ["left", "right", "middle"],
                        "description": "Mouse button to click (default 'left')."
                    },
                    "double_click": {
                        "type": "boolean",
                        "description": "Whether to double-click (default false)."
                    }
                },
                "required": []
            }),
        },
        ToolSpec {
            name: "mouse_drag",
            description: "Press and hold the left mouse button at (x1, y1), drag smoothly to (x2, y2), and release.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "x1": { "type": "integer", "description": "Start X coordinate in pixels." },
                    "y1": { "type": "integer", "description": "Start Y coordinate in pixels." },
                    "x2": { "type": "integer", "description": "End X coordinate in pixels." },
                    "y2": { "type": "integer", "description": "End Y coordinate in pixels." },
                    "coord_space": { "type": "string", "enum": ["auto", "image", "screen"], "description": "Coordinate space (default 'auto')." }
                },
                "required": ["x1", "y1", "x2", "y2"]
            }),
        },
        ToolSpec {
            name: "mouse_scroll",
            description: "Scroll the mouse wheel vertically. Positive delta scrolls up; negative delta scrolls down (e.g. -3 scrolls down 3 notches).",
            parameters: json!({
                "type": "object",
                "properties": {
                    "delta": { "type": "integer", "description": "Scroll notches: positive = up, negative = down." },
                    "x": { "type": "integer", "description": "Optional X coordinate to move cursor to before scrolling." },
                    "y": { "type": "integer", "description": "Optional Y coordinate to move cursor to before scrolling." },
                    "coord_space": { "type": "string", "enum": ["auto", "image", "screen"], "description": "Coordinate space (default 'auto')." }
                },
                "required": ["delta"]
            }),
        },
        ToolSpec {
            name: "keyboard_type",
            description: "Type arbitrary Unicode text into the currently focused window as if typed on the keyboard.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "text": { "type": "string", "description": "Text to type." }
                },
                "required": ["text"]
            }),
        },
        ToolSpec {
            name: "keyboard_press",
            description: "Press a key or keyboard shortcut combination such as 'Enter', 'Escape', 'Ctrl+C', 'Ctrl+L', 'Alt+Tab', 'Win', 'Back', 'Tab', 'F5', or arrow keys.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "combo": { "type": "string", "description": "Key or '+'-separated combo, e.g. 'Ctrl+C', 'Alt+Tab', 'Enter'." }
                },
                "required": ["combo"]
            }),
        },
        ToolSpec {
            name: "list_windows",
            description: "List visible desktop windows with their titles and screen bounding boxes.",
            parameters: json!({
                "type": "object",
                "properties": {},
                "required": []
            }),
        },
        ToolSpec {
            name: "focus_window",
            description: "Bring a visible window whose title matches title_query (case-insensitive substring) to the foreground.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "title_query": { "type": "string", "description": "Case-insensitive substring of the window title to focus." }
                },
                "required": ["title_query"]
            }),
        },
        ToolSpec {
            name: "launch_app",
            description: "Launch an installed Windows application or Steam game by name (e.g. 'Discord', 'notepad', 'chrome', 'Dead by Daylight', 'Schedule I'), open a file/folder, or open a URL (e.g. 'https://example.com'). Conversational words like 'app', 'game', or 'on my screen' are stripped automatically.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "target": { "type": "string", "description": "Application name, executable path, file path, or URL to open." }
                },
                "required": ["target"]
            }),
        },
        ToolSpec {
            name: "desktop_actions",
            description: "Execute multiple desktop actions sequentially in a single tool call (much faster than separate calls). Each step object must have 'action' (mouse_move, mouse_click, mouse_drag, mouse_scroll, keyboard_type, keyboard_press, focus_window, launch_app, click_element, set_text, select_menu_item, click_mark, type_mark, resize_window, snap_window, maximize_window, minimize_window, move_window_to_monitor, draw_strokes, draw_shapes, wait) plus that action's fields ('wait' takes 'ms' clamped to 0..=3000).",
            parameters: json!({
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "description": "Ordered list of action objects to execute (max 50).",
                        "items": {
                            "type": "object",
                            "properties": {
                                "action": {
                                    "type": "string",
                                    "enum": [
                                        "mouse_move",
                                        "mouse_click",
                                        "mouse_drag",
                                        "mouse_scroll",
                                        "keyboard_type",
                                        "keyboard_press",
                                        "focus_window",
                                        "launch_app",
                                        "click_element",
                                        "set_text",
                                        "select_menu_item",
                                        "click_mark",
                                        "type_mark",
                                        "resize_window",
                                        "snap_window",
                                        "maximize_window",
                                        "minimize_window",
                                        "move_window_to_monitor",
                                        "draw_strokes",
                                        "draw_shapes",
                                        "wait"
                                    ]
                                },
                                "ms": { "type": "integer", "description": "Delay in milliseconds for 'wait' (0..=3000)." }
                            },
                            "required": ["action"]
                        }
                    }
                },
                "required": ["steps"]
            }),
        },
        ToolSpec {
            name: "list_elements",
            description: "List accessible UI Automation elements (buttons, edit fields, menus, tabs, etc.) of a target window (or foreground window) with names and bounding boxes. More reliable than pixel coordinates for named controls.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "window": { "type": "string", "description": "Optional window title query; defaults to the foreground window." },
                    "query": { "type": "string", "description": "Optional name/automation-id/control-type filter; omit or '*' for all controls." },
                    "control_type": { "type": "string", "description": "Optional control type filter: button, edit, menu_item, menu, checkbox, tab_item, list_item, tree_item, hyperlink, etc." },
                    "limit": { "type": "integer", "description": "Maximum elements to show (1..80, default 30)." }
                },
                "required": []
            }),
        },
        ToolSpec {
            name: "find_element",
            description: "Find best-matching accessible UI Automation controls by visible name, automation id, or mixed query such as 'Save button'. Returns ranked controls with bounding boxes; use click_element/set_text/select_menu_item to act on them.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Element name, automation id, or descriptive words." },
                    "window": { "type": "string", "description": "Optional window title query; defaults to the foreground window." },
                    "control_type": { "type": "string", "description": "Optional control type filter (button, edit, menu_item, etc.)." },
                    "limit": { "type": "integer", "description": "Maximum matches (1..80, default 12)." }
                },
                "required": ["query"]
            }),
        },
        ToolSpec {
            name: "click_element",
            description: "Click/invoke a named accessible control (button, menu item, tab, checkbox, link, list item) through UI Automation instead of fragile pixel coordinates. Falls back to clicking its center if no invoke pattern exists.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Visible control name, automation id, or descriptive query." },
                    "window": { "type": "string", "description": "Optional window title query; defaults to the foreground window." },
                    "control_type": { "type": "string", "description": "Optional control type filter." }
                },
                "required": ["query"]
            }),
        },
        ToolSpec {
            name: "set_text",
            description: "Set text in a named editable field via UI Automation ValuePattern (or focus + type fallback). Refuses to write into password/sensitive fields.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Visible field name, automation id, or descriptive query." },
                    "text": { "type": "string", "description": "Text to place in the field." },
                    "window": { "type": "string", "description": "Optional window title query; defaults to the foreground window." },
                    "control_type": { "type": "string", "description": "Optional control type filter (defaults to edit)." }
                },
                "required": ["query", "text"]
            }),
        },
        ToolSpec {
            name: "select_menu_item",
            description: "Open a menu (if needed) and select/click a named menu item through UI Automation.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Menu item or menu name to select." },
                    "window": { "type": "string", "description": "Optional window title query; defaults to the foreground window/desktop popups." }
                },
                "required": ["query"]
            }),
        },
        ToolSpec {
            name: "snap_window",
            description: "Snap a named window to a half, quarter, or centered position on its current monitor.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "title_query": { "type": "string", "description": "Window title query." },
                    "edge": {
                        "type": "string",
                        "enum": ["left", "right", "top_left", "top_right", "bottom_left", "bottom_right", "center"],
                        "description": "Screen region to snap to."
                    }
                },
                "required": ["title_query", "edge"]
            }),
        },
        ToolSpec {
            name: "maximize_window",
            description: "Maximize a named window.",
            parameters: json!({
                "type": "object",
                "properties": { "title_query": { "type": "string" } },
                "required": ["title_query"]
            }),
        },
        ToolSpec {
            name: "minimize_window",
            description: "Minimize a named window.",
            parameters: json!({
                "type": "object",
                "properties": { "title_query": { "type": "string" } },
                "required": ["title_query"]
            }),
        },
        ToolSpec {
            name: "close_window",
            description: "Request graceful close of a named window (WM_CLOSE). Requires 'Allow risky desktop actions' in Settings.",
            parameters: json!({
                "type": "object",
                "properties": { "title_query": { "type": "string" } },
                "required": ["title_query"]
            }),
        },
        ToolSpec {
            name: "hide_other_windows",
            description: "Minimize all visible windows except the matching window (or the foreground window when omitted).",
            parameters: json!({
                "type": "object",
                "properties": { "title_query": { "type": "string", "description": "Optional window to keep visible." } },
                "required": []
            }),
        },
        ToolSpec {
            name: "move_window_to_monitor",
            description: "Move a named window to the next or previous monitor, centered on that monitor's work area.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "title_query": { "type": "string" },
                    "direction": { "type": "string", "enum": ["next", "previous"] }
                },
                "required": ["title_query", "direction"]
            }),
        },
        ToolSpec {
            name: "resize_window",
            description: "Resize a named window to the given width and height in screen pixels (keeping its top-left position).",
            parameters: json!({
                "type": "object",
                "properties": {
                    "title_query": { "type": "string" },
                    "width": { "type": "integer", "description": "Target width 160..10000." },
                    "height": { "type": "integer", "description": "Target height 90..10000." }
                },
                "required": ["title_query", "width", "height"]
            }),
        },
        ToolSpec {
            name: "undo_last_action",
            description: "Send Ctrl+Z to undo the most recent typing/set_text action when it is still the latest desktop action and less than 60 seconds old. Window/mouse actions cannot be undone automatically.",
            parameters: json!({
                "type": "object",
                "properties": {},
                "required": []
            }),
        },
        ToolSpec {
            name: "get_system_status",
            description: "Return live Windows system vitals: RAM usage, battery/AC power status, C:\\ disk space, uptime, and local time.",
            parameters: json!({
                "type": "object",
                "properties": {},
                "required": []
            }),
        },
        ToolSpec {
            name: "get_clipboard",
            description: "Read the current plain-text contents of the Windows clipboard (capped at 8000 characters).",
            parameters: json!({
                "type": "object",
                "properties": {},
                "required": []
            }),
        },
        ToolSpec {
            name: "set_clipboard",
            description: "Write plain text to the Windows clipboard (capped at 8000 characters).",
            parameters: json!({
                "type": "object",
                "properties": {
                    "text": { "type": "string", "description": "Text to copy into the clipboard." }
                },
                "required": ["text"]
            }),
        },
        ToolSpec {
            name: "list_monitors",
            description: "List all connected monitors with their bounds and work areas.",
            parameters: json!({
                "type": "object",
                "properties": {},
                "required": []
            }),
        },
        ToolSpec {
            name: "system_media_control",
            description: "Send Windows media or volume keys: play_pause, next, previous, mute, volume_up, or volume_down.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["play_pause", "next", "previous", "mute", "volume_up", "volume_down"]
                    },
                    "steps": {
                        "type": "integer",
                        "description": "Optional number of volume key presses (1..=20, default 1)."
                    }
                },
                "required": ["action"]
            }),
        },
        ToolSpec {
            name: "find_files",
            description: "Search the user's Desktop, Documents, and Downloads folders (up to depth 4) for files or folders matching a query.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Case-insensitive filename substring to match." },
                    "max_results": { "type": "integer", "description": "Optional max matches (1..=30, default 30)." }
                },
                "required": ["query"]
            }),
        },
        ToolSpec {
            name: "set_timer",
            description: "Schedule an in-process countdown timer that chimes and speaks when due.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "label": { "type": "string", "description": "Short label to announce when the timer finishes." },
                    "seconds": { "type": "integer", "description": "Duration in seconds (1..=86400)." }
                },
                "required": ["label", "seconds"]
            }),
        },
        ToolSpec {
            name: "list_timers",
            description: "List all active countdown timers and their remaining seconds.",
            parameters: json!({
                "type": "object",
                "properties": {},
                "required": []
            }),
        },
        ToolSpec {
            name: "cancel_timer",
            description: "Cancel active timer(s) by numeric id or label substring.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Timer id or label substring to cancel." }
                },
                "required": ["query"]
            }),
        },
        ToolSpec {
            name: "system_power",
            description: "Perform a Windows power action: lock (LockWorkStation) or display_off (turn monitor off).",
            parameters: json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["lock", "display_off"]
                    }
                },
                "required": ["action"]
            }),
        },
        ToolSpec {
            name: "draw_strokes",
            description: "Draw smooth freehand mouse strokes on the active canvas app (Paint, Excalidraw, Figma, etc.) in a single call. Pass canvas_rect + normalized: true to use 0.0..=1.0 coordinates.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "strokes": {
                        "type": "array",
                        "description": "Array of strokes, where each stroke is an array of [x, y] points.",
                        "items": { "type": "array", "items": { "type": "array", "items": { "type": "number" } } }
                    },
                    "canvas_rect": {
                        "type": "object",
                        "properties": {
                            "x": { "type": "number" },
                            "y": { "type": "number" },
                            "width": { "type": "number" },
                            "height": { "type": "number" }
                        }
                    },
                    "coord_space": { "type": "string", "enum": ["auto", "image", "screen"], "description": "Coordinate space (default 'auto'). Pass 'screen' for absolute screen pixels." },
                    "normalized": { "type": "boolean", "description": "Interpret coordinates in 0.0..=1.0 relative to canvas_rect." },
                    "smooth": { "type": "boolean", "description": "Apply Catmull-Rom spline smoothing (default true)." },
                    "step_px": { "type": "number", "description": "Interpolation spacing in pixels (1..=32, default 4)." },
                    "step_delay_ms": { "type": "integer", "description": "Delay per step in ms (0..=25, default 2)." }
                },
                "required": ["strokes"]
            }),
        },
        ToolSpec {
            name: "draw_shapes",
            description: "Draw declarative geometric shapes (line, rect, circle, ellipse, arc, polygon, polyline, star, bezier) live on the active canvas app (e.g. Paint) in a single call.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "shapes": {
                        "type": "array",
                        "description": "Ordered list of shape objects, each with 'type' plus geometry fields.",
                        "items": { "type": "object" }
                    },
                    "canvas_rect": {
                        "type": "object",
                        "properties": {
                            "x": { "type": "number" },
                            "y": { "type": "number" },
                            "width": { "type": "number" },
                            "height": { "type": "number" }
                        }
                    },
                    "coord_space": { "type": "string", "enum": ["auto", "image", "screen"], "description": "Coordinate space (default 'auto'). Pass 'screen' for absolute screen pixels." },
                    "normalized": { "type": "boolean", "description": "Interpret coordinates in 0.0..=1.0 relative to canvas_rect." },
                    "step_px": { "type": "number" },
                    "step_delay_ms": { "type": "integer" }
                },
                "required": ["shapes"]
            }),
        },
        ToolSpec {
            name: "render_picture",
            description: "Render a crisp, multi-layer anti-aliased PNG picture completely offline (great for illustrations, icons, geometric art, diagrams, wallpapers) and save it to pictures/. Supports solid or gradient backgrounds and filled/stroked shapes.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "width": { "type": "integer", "description": "Image width in pixels (64..=2048, default 1024)." },
                    "height": { "type": "integer", "description": "Image height in pixels (64..=2048, default 1024)." },
                    "normalized": { "type": "boolean", "description": "Default coordinate mode for layers (0.0..=1.0)." },
                    "background": { "description": "Hex color string ('#0B1220') or gradient object ({top, bottom} or {center, edge})." },
                    "layers": {
                        "type": "array",
                        "description": "Ordered shapes (rect, rounded_rect, circle, ellipse, line, polyline, polygon, star, arc, bezier) with fill, stroke, stroke_width, opacity.",
                        "items": { "type": "object" }
                    },
                    "filename": { "type": "string", "description": "Optional output filename." },
                    "open_after": { "type": "boolean", "description": "Open the rendered image in the default viewer (default true)." }
                },
                "required": ["layers"]
            }),
        },
        ToolSpec {
            name: "arrange_workspace",
            description: "Launch (if missing) and arrange multiple Windows apps into a coordinated multi-window layout (left, right, top_left, top_right, bottom_left, bottom_right, center, maximize) in a single call.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "slots": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "app": { "type": "string" },
                                "layout": {
                                    "type": "string",
                                    "enum": ["left", "right", "top_left", "top_right", "bottom_left", "bottom_right", "center", "maximize"]
                                },
                                "monitor": {
                                    "type": "integer",
                                    "description": "Optional 0-based monitor index from list_monitors."
                                },
                                "launch_if_missing": { "type": "boolean" }
                            },
                            "required": ["app", "layout"]
                        }
                    }
                },
                "required": ["slots"]
            }),
        },
        ToolSpec {
            name: "recognize_song",
            description: "Listen to desktop audio (WASAPI loopback) and identify the song currently playing via AudD acoustic fingerprinting, with Windows media metadata (SMTC) as fallback.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "seconds": {
                        "type": "integer",
                        "minimum": 3,
                        "maximum": 15,
                        "description": "Optional duration in seconds to listen to desktop audio (defaults to configured listen_seconds, clamped to 3..=15)."
                    }
                }
            }),
        },
        ToolSpec {
            name: "click_mark",
            description: "Click a numbered Set-of-Mark element from the most recent annotated screenshot by its 1-based mark number (immune to coordinate scaling drift).",
            parameters: json!({
                "type": "object",
                "properties": {
                    "mark": { "type": "integer", "minimum": 1, "description": "1-based mark badge number from the latest [Marks] legend." },
                    "button": { "type": "string", "enum": ["left", "right", "middle"], "description": "Mouse button (default 'left')." },
                    "double_click": { "type": "boolean", "description": "Double-click the marked element (default false)." }
                },
                "required": ["mark"]
            }),
        },
        ToolSpec {
            name: "type_mark",
            description: "Click a numbered Set-of-Mark input element from the latest annotated screenshot and type text into it.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "mark": { "type": "integer", "minimum": 1, "description": "1-based mark badge number from the latest [Marks] legend." },
                    "text": { "type": "string", "description": "Text to type into the marked element." },
                    "press_enter": { "type": "boolean", "description": "Press Enter after typing (default false)." }
                },
                "required": ["mark", "text"]
            }),
        },
        ToolSpec {
            name: "get_now_playing",
            description: "Instantly check what song or media is currently playing or paused on Windows (offline SMTC query, zero audio recording or upload).",
            parameters: json!({
                "type": "object",
                "properties": {}
            }),
        },
    ]
}

/// MCP `tools/list` tool definitions for all desktop control tools.
pub fn tool_definitions_mcp() -> Vec<Value> {
    tool_specs()
        .into_iter()
        .map(|spec| {
            json!({
                "name": spec.name,
                "description": spec.description,
                "inputSchema": spec.parameters,
            })
        })
        .collect()
}

fn req_i32(args: &Value, key: &str) -> Result<i32> {
    let val = args
        .get(key)
        .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f.round() as i64)))
        .ok_or_else(|| anyhow!("missing or invalid integer argument '{key}'"))?;
    i32::try_from(val).map_err(|_| anyhow!("argument '{key}' out of i32 range"))
}

fn opt_i32(args: &Value, key: &str) -> Option<i32> {
    args.get(key)
        .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f.round() as i64)))
        .and_then(|v| i32::try_from(v).ok())
}

fn req_str<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args.get(key)
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow!("missing or invalid string argument '{key}'"))
}

fn req_window_query(args: &Value) -> Result<&str> {
    args.get("title_query")
        .or_else(|| args.get("query"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("missing window title_query"))
}

fn opt_window_query(args: &Value) -> Option<&str> {
    args.get("window")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn opt_control_type(args: &Value) -> Option<&str> {
    args.get("control_type")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

pub(crate) fn looks_like_url(target: &str) -> bool {
    let lower = target.trim().trim_matches('"').to_ascii_lowercase();
    lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("www.")
        || lower.starts_with("mailto:")
}

pub(crate) fn is_read_only_safe_tool(name: &str) -> bool {
    matches!(
        name,
        "list_windows"
            | "list_elements"
            | "find_element"
            | "capture_screen"
            | "get_system_status"
            | "list_monitors"
            | "find_files"
            | "list_timers"
            | "get_clipboard"
            | "get_now_playing"
    )
}

/// Executes a desktop control tool with emergency-stop gating, allow/deny policy, risky-action
/// confirmation setting, password protection, and JSONL/in-memory audit logging.
pub fn execute_tool_with_config(
    name: &str,
    args: &Value,
    cfg: &crate::config::DesktopControlConfig,
) -> Result<ToolExecutionOutput> {
    execute_tool_with_config_inner(name, args, cfg, None, true)
}

/// Executes a desktop tool tied to an [`action_cancel_generation`] snapshot so a queued
/// or paused call can be cancelled cleanly when its turn is stopped.
pub fn execute_tool_with_config_cancelled(
    name: &str,
    args: &Value,
    cfg: &crate::config::DesktopControlConfig,
    expected_generation: u64,
) -> Result<ToolExecutionOutput> {
    execute_tool_with_config_inner(name, args, cfg, Some(expected_generation), true)
}

fn execute_tool_with_config_inner(
    name: &str,
    args: &Value,
    cfg: &crate::config::DesktopControlConfig,
    expected_generation: Option<u64>,
    allow_auto_screenshot: bool,
) -> Result<ToolExecutionOutput> {
    if expected_generation.is_some_and(|g| g != action_cancel_generation()) {
        bail!("Desktop action was cancelled.");
    }
    let _cancel_guard = CallCancelGuard::enter(expected_generation);
    let read_only = is_read_only_safe_tool(name);
    if !read_only {
        wait_if_paused()?;
    }
    if action_call_cancelled() {
        bail!("Desktop action was cancelled.");
    }
    if emergency_stop_requested() && !read_only {
        bail!("Emergency stop is active; desktop actions are paused until re-armed.");
    }
    if !cfg.enabled {
        bail!("Desktop control is disabled in Settings.");
    }
    crate::config::set_cursor_mode(cfg.cursor_mode);
    set_interrupt_keybind(&cfg.interrupt_keybind);
    let _activity_guard = if read_only {
        None
    } else {
        Some(ActionActivityGuard::enter())
    };
    if matches!(name, "launch_app" | "arrange_workspace") {
        suppress_focus_watch(3000);
    } else if matches!(
        name,
        "focus_window"
            | "snap_window"
            | "maximize_window"
            | "minimize_window"
            | "close_window"
            | "resize_window"
            | "move_window_to_monitor"
            | "hide_other_windows"
            | "mouse_click"
            | "click_mark"
            | "type_mark"
            | "click_element"
            | "set_text"
            | "select_menu_item"
            | "keyboard_press"
            | "render_picture"
    ) {
        suppress_focus_watch(1200);
    }
    match name {
        "launch_app" => {
            let target = req_str(args, "target")?;
            if looks_like_url(target) {
                check_url_policy(target, cfg)?;
            } else {
                check_app_denylist(target, cfg)?;
            }
        }
        "focus_window" | "snap_window" | "maximize_window" | "minimize_window" | "close_window"
        | "resize_window" | "move_window_to_monitor" | "hide_other_windows" => {
            if let Ok(query) = req_window_query(args) {
                check_window_policy(query, cfg)?;
                if let Some(matched) = find_window_matching(query) {
                    check_window_policy(&matched.title, cfg)?;
                }
            } else if name == "hide_other_windows" {
                if let Some(fg_title) = foreground_window_title() {
                    check_window_policy(&fg_title, cfg)?;
                } else if cfg.app_allowlist.iter().any(|s| !s.trim().is_empty()) {
                    bail!("No foreground window found while app_allowlist is active.");
                }
            }
            if matches!(name, "close_window" | "hide_other_windows") {
                risky_action_allowed(name, cfg)?;
            }
        }
        "list_elements" | "find_element" | "click_element" | "set_text" | "select_menu_item" => {
            let supplied = args
                .get("window")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            if let Some(window) = supplied {
                check_window_policy(&window, cfg)?;
                if let Some(matched) = find_window_matching(&window) {
                    check_window_policy(&matched.title, cfg)?;
                }
            } else if let Some(fg_title) = foreground_window_title() {
                check_window_policy(&fg_title, cfg)?;
            } else if cfg.app_allowlist.iter().any(|s| !s.trim().is_empty()) {
                bail!("No foreground window found while app_allowlist is active.");
            }
        }
        "mouse_move" | "mouse_click" | "mouse_drag" | "mouse_scroll" | "keyboard_type"
        | "draw_strokes" | "draw_shapes" | "undo_last_action" | "click_mark" | "type_mark" => {
            if let Some(fg_title) = foreground_window_title() {
                check_window_policy(&fg_title, cfg)?;
            } else if cfg.app_allowlist.iter().any(|s| !s.trim().is_empty()) {
                bail!("No foreground window found while app_allowlist is active.");
            }
            #[cfg(target_os = "windows")]
            if matches!(
                name,
                "mouse_move" | "mouse_click" | "mouse_drag" | "mouse_scroll"
            ) {
                if name == "mouse_drag" {
                    for (xk, yk) in [("x1", "y1"), ("x2", "y2")] {
                        if let (Some(x), Some(y)) = (opt_i32(args, xk), opt_i32(args, yk)) {
                            let (px, py) = resolve_input_point_for_args(x, y, args);
                            if let Some(target_title) = window_title_at_point(px, py) {
                                check_window_policy(&target_title, cfg)?;
                            }
                        }
                    }
                } else {
                    let coords = match (opt_i32(args, "x"), opt_i32(args, "y")) {
                        (Some(x), Some(y)) => Some(resolve_input_point_for_args(x, y, args)),
                        _ if matches!(name, "mouse_click" | "mouse_scroll")
                            && crate::config::cursor_mode() == crate::config::CursorMode::Separate =>
                        {
                            ai_cursor::get_pos()
                        }
                        _ => None,
                    };
                    if let Some((px, py)) = coords
                        && let Some(target_title) = window_title_at_point(px, py)
                    {
                        check_window_policy(&target_title, cfg)?;
                    }
                }
            }
        }
        "system_power" => {
            risky_action_allowed("system_power", cfg)?;
        }
        "keyboard_press" => {
            if let Some(fg_title) = foreground_window_title() {
                check_window_policy(&fg_title, cfg)?;
            } else if cfg.app_allowlist.iter().any(|s| !s.trim().is_empty()) {
                bail!("No foreground window found while app_allowlist is active.");
            }
            let combo = req_str(args, "combo")?;
            if is_destructive_key_combo(combo) {
                risky_action_allowed(&format!("keyboard_press '{combo}'"), cfg)?;
            }
        }
        _ => {}
    }
    #[cfg(target_os = "windows")]
    if should_auto_screenshot_tool(name) {
        crate::dxgi_capture::drain_pending_frame();
    }
    let mut res = execute_tool_inner(name, args, cfg);
    if res.is_ok() && should_auto_screenshot_tool(name) {
        crate::ui_automation::invalidate_uia_cache();
        invalidate_warm_screenshot();
    }
    if let Ok(out) = res.as_mut()
        && allow_auto_screenshot
        && !cloud_screenshot_guard_enabled()
        && cfg.auto_screenshot_after_action
        && out.image_base64.is_none()
        && should_auto_screenshot_tool(name)
        && args.get("include_screenshot").and_then(Value::as_bool) != Some(false)
        && !emergency_stop_requested()
        && !action_call_cancelled()
    {
        let settle_ms = if name == "launch_app" {
            let is_url = args
                .get("target")
                .and_then(Value::as_str)
                .is_some_and(looks_like_url);
            if is_url { 1000 } else { 700 }
        } else {
            120
        };
        wait_for_post_action_settle(settle_ms);
        if !emergency_stop_requested() && !action_call_cancelled() {
            let crop_rect = if should_crop_auto_screenshot_to_window(name) {
                foreground_window_rect()
            } else {
                None
            };
            let click_marker = if name == "mouse_click" {
                match (opt_i32(args, "x"), opt_i32(args, "y")) {
                    (Some(x), Some(y)) => Some(resolve_input_point_for_args(x, y, args)),
                    _ => None,
                }
            } else if matches!(name, "click_mark" | "type_mark") {
                opt_i32(args, "mark")
                    .filter(|&m| m > 0)
                    .and_then(|m| get_som_mark(m as usize))
                    .map(|el| el.center())
            } else if name == "desktop_actions" {
                args.get("steps")
                    .and_then(Value::as_array)
                    .and_then(|steps| {
                        steps.iter().rev().find_map(|s| match s.get("action").and_then(Value::as_str) {
                            Some("mouse_click") => match (opt_i32(s, "x"), opt_i32(s, "y")) {
                                (Some(x), Some(y)) => Some(resolve_input_point_for_args(x, y, s)),
                                _ => None,
                            },
                            Some("click_mark" | "type_mark") => opt_i32(s, "mark")
                                .filter(|&m| m > 0)
                                .and_then(|m| get_som_mark(m as usize))
                                .map(|el| el.center()),
                            _ => None,
                        })
                    })
            } else {
                None
            };
            match capture_screen_if_changed(
                0,
                AUTO_SCREENSHOT_QUALITY,
                crop_rect,
                false,
                click_marker,
            )
            {
                Ok(AutoScreenshotResult::Changed {
                    bytes,
                    mime,
                    img_w,
                    img_h,
                    region,
                    screen_w,
                    screen_h,
                    som_legend,
                }) => {
                    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                    out.image_base64 = Some(b64);
                    out.image_mime = Some(mime);
                    if region.x == 0
                        && region.y == 0
                        && region.width as u32 == screen_w
                        && region.height as u32 == screen_h
                    {
                        out.text.push_str(&format!(
                            "\n[Updated screen ({img_w}x{img_h}); use image pixel coordinates (x: 0..{img_w}, y: 0..{img_h}) directly from the top/left ruler — auto-scaled to {screen_w}x{screen_h}.]"
                        ));
                    } else {
                        out.text.push_str(&format!(
                            "\n[Updated active window crop ({img_w}x{img_h}); use image pixel coordinates (x: 0..{img_w}, y: 0..{img_h}) directly from the top/left ruler — auto-scaled to window region.]"
                        ));
                    }
                    if !som_legend.is_empty() {
                        out.text.push_str(&format!("\n[Marks] {som_legend}"));
                    }
                }
                Ok(AutoScreenshotResult::Unchanged) => {
                    out.text
                        .push_str("\n[Screen unchanged since last capture.]");
                }
                Err(_) => {}
            }
        }
    }
    let undoable = matches!(name, "keyboard_type" | "set_text" | "type_mark");
    match &res {
        Ok(out) => record_desktop_audit(name, args, &out.text, undoable),
        Err(err) => record_desktop_audit(name, args, &format!("error: {err:#}"), false),
    }
    res
}

fn execute_tool_inner(
    name: &str,
    args: &Value,
    cfg: &crate::config::DesktopControlConfig,
) -> Result<ToolExecutionOutput> {
    match name {
        "capture_screen" => {
            let _ = (cfg.screenshot_max_width, opt_i32(args, "max_width"));
            let rx = opt_i32(args, "x");
            let ry = opt_i32(args, "y");
            let rw = opt_i32(args, "width");
            let rh = opt_i32(args, "height");
            if let (Some(x), Some(y), Some(w), Some(h)) = (rx, ry, rw, rh) {
                let region = ScreenRect { x, y, width: w, height: h };
                let (bytes, mime, img_w, img_h, clamped) =
                    capture_region_image(region, 0)?;
                let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                return Ok(ToolExecutionOutput {
                    text: format!(
                        "Captured region ({},{} {}x{}; image at 80% resolution {img_w}x{img_h}).",
                        clamped.x, clamped.y, clamped.width, clamped.height
                    ),
                    image_base64: Some(b64),
                    image_mime: Some(mime),
                });
            }
            if rx.is_some() || ry.is_some() || rw.is_some() || rh.is_some() {
                bail!("partial screen region provided; specify all of x, y, width, and height");
            }
            let annotate = args
                .get("annotate")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let (bytes, mime, img_w, img_h, screen_w, screen_h, som_legend) =
                capture_screen_image_annotated(0, annotate)?;
            let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
            let mut text = format!(
                "Captured primary screen ({img_w}x{img_h}; 80% of {screen_w}x{screen_h}). Use image pixel coordinates (x: 0..{img_w}, y: 0..{img_h}) directly matching the top/left ruler — J.A.R.V.I.S. automatically scales them to your screen."
            );
            if !som_legend.is_empty() {
                text.push_str(&format!("\n[Marks] {som_legend}"));
            }
            Ok(ToolExecutionOutput {
                text,
                image_base64: Some(b64),
                image_mime: Some(mime),
            })
        }
        "mouse_move" => {
            let (x, y) = resolve_input_point_for_args(req_i32(args, "x")?, req_i32(args, "y")?, args);
            mouse_move(x, y)?;
            Ok(ToolExecutionOutput {
                text: format!("Moved mouse to ({x}, {y})."),
                image_base64: None,
                image_mime: None,
            })
        }
        "mouse_click" => {
            let (x, y) = match (opt_i32(args, "x"), opt_i32(args, "y")) {
                (Some(px), Some(py)) => {
                    let (sx, sy) = resolve_input_point_for_args(px, py, args);
                    (Some(sx), Some(sy))
                }
                (px, py) => (px, py),
            };
            let button = args
                .get("button")
                .and_then(|v| v.as_str())
                .unwrap_or("left");
            let double_click = args
                .get("double_click")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            mouse_click(x, y, button, double_click)?;
            let action = if double_click {
                "Double-clicked"
            } else {
                "Clicked"
            };
            let loc = match (x, y) {
                (Some(px), Some(py)) => format!(" at ({px}, {py})"),
                _ => String::new(),
            };
            Ok(ToolExecutionOutput {
                text: format!("{action} {button} mouse button{loc}."),
                image_base64: None,
                image_mime: None,
            })
        }
        "mouse_drag" => {
            let (x1, y1) =
                resolve_input_point_for_args(req_i32(args, "x1")?, req_i32(args, "y1")?, args);
            let (x2, y2) =
                resolve_input_point_for_args(req_i32(args, "x2")?, req_i32(args, "y2")?, args);
            mouse_drag(x1, y1, x2, y2)?;
            Ok(ToolExecutionOutput {
                text: format!("Dragged mouse from ({x1}, {y1}) to ({x2}, {y2})."),
                image_base64: None,
                image_mime: None,
            })
        }
        "mouse_scroll" => {
            let delta = req_i32(args, "delta")?;
            let (x, y) = match (opt_i32(args, "x"), opt_i32(args, "y")) {
                (Some(px), Some(py)) => {
                    let (sx, sy) = resolve_input_point_for_args(px, py, args);
                    (Some(sx), Some(sy))
                }
                (px, py) => (px, py),
            };
            mouse_scroll(delta, x, y)?;
            Ok(ToolExecutionOutput {
                text: format!("Scrolled mouse wheel by {delta} notches."),
                image_base64: None,
                image_mime: None,
            })
        }
        "keyboard_type" => {
            let text = req_str(args, "text")?;
            keyboard_type(text)?;
            Ok(ToolExecutionOutput {
                text: format!("Typed {} characters.", text.chars().count()),
                image_base64: None,
                image_mime: None,
            })
        }
        "keyboard_press" => {
            let combo = req_str(args, "combo")?;
            keyboard_press(combo)?;
            Ok(ToolExecutionOutput {
                text: format!("Pressed key combo '{combo}'."),
                image_base64: None,
                image_mime: None,
            })
        }
        "list_windows" => {
            let windows = list_windows();
            let text = serde_json::to_string_pretty(&windows)
                .unwrap_or_else(|_| format!("{} visible windows", windows.len()));
            Ok(ToolExecutionOutput {
                text,
                image_base64: None,
                image_mime: None,
            })
        }
        "focus_window" => {
            let query = req_window_query(args)?;
            let matched = focus_window(query)?;
            Ok(ToolExecutionOutput {
                text: format!("Focused window: {matched}"),
                image_base64: None,
                image_mime: None,
            })
        }
        "launch_app" => {
            let target = req_str(args, "target")?;
            launch_app_with_policy(target, Some(cfg))?;
            Ok(ToolExecutionOutput {
                text: format!("Launched '{target}'."),
                image_base64: None,
                image_mime: None,
            })
        }
        "desktop_actions" => {
            let steps = args
                .get("steps")
                .and_then(|v| v.as_array())
                .ok_or_else(|| anyhow!("missing or invalid array argument 'steps'"))?;
            if steps.is_empty() {
                bail!("'steps' array cannot be empty");
            }
            const MAX_BATCH_STEPS: usize = 50;
            if steps.len() > MAX_BATCH_STEPS {
                bail!(
                    "too many steps in desktop_actions ({}); max is {MAX_BATCH_STEPS}",
                    steps.len()
                );
            }
            let mut results = Vec::with_capacity(steps.len());
            for (idx, step) in steps.iter().enumerate() {
                wait_if_paused()?;
                if emergency_stop_requested() {
                    bail!("Emergency stop triggered before step {}.", idx + 1);
                }
                let action = req_str(step, "action")?;
                match action {
                    "wait" => {
                        let mut remaining =
                            opt_i32(step, "ms").unwrap_or(100).clamp(0, 3000) as u64;
                        let total = remaining;
                        while remaining > 0 {
                            wait_if_paused()?;
                            if emergency_stop_requested() {
                                bail!("Emergency stop triggered during wait at step {}.", idx + 1);
                            }
                            let slice = remaining.min(50);
                            std::thread::sleep(std::time::Duration::from_millis(slice));
                            remaining -= slice;
                        }
                        results.push(format!("{}. Waited {total}ms.", idx + 1));
                    }
                    "mouse_move" | "mouse_click" | "mouse_drag" | "mouse_scroll"
                    | "keyboard_type" | "keyboard_press" | "focus_window" | "launch_app"
                    | "click_element" | "click_mark" | "type_mark" | "set_text"
                    | "select_menu_item" | "resize_window" | "snap_window"
                    | "maximize_window" | "minimize_window" | "move_window_to_monitor"
                    | "draw_strokes" | "draw_shapes" => {
                        let current_gen = CALL_CANCEL_GENERATION.with(std::cell::Cell::get);
                        let out = execute_tool_with_config_inner(
                            action,
                            step,
                            cfg,
                            current_gen,
                            false,
                        )
                            .with_context(|| format!("step {} ('{action}') failed", idx + 1))?;
                        results.push(format!("{}. {}", idx + 1, out.text));
                    }
                    other => bail!("step {} has unknown desktop action '{other}'", idx + 1),
                }
            }
            Ok(ToolExecutionOutput {
                text: format!(
                    "Executed {} desktop actions:\n{}",
                    results.len(),
                    results.join("\n")
                ),
                image_base64: None,
                image_mime: None,
            })
        }
        "list_elements" => {
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .unwrap_or("*");
            let limit = opt_i32(args, "limit").unwrap_or(30).clamp(1, 80) as usize;
            let elements = crate::ui_automation::find_elements(
                opt_window_query(args),
                query,
                opt_control_type(args),
                limit,
            )?;
            Ok(ToolExecutionOutput {
                text: crate::ui_automation::format_elements(&elements, limit),
                image_base64: None,
                image_mime: None,
            })
        }
        "find_element" => {
            let query = req_str(args, "query")?;
            let limit = opt_i32(args, "limit").unwrap_or(12).clamp(1, 80) as usize;
            let elements = crate::ui_automation::find_elements(
                opt_window_query(args),
                query,
                opt_control_type(args),
                limit,
            )?;
            Ok(ToolExecutionOutput {
                text: crate::ui_automation::format_elements(&elements, limit),
                image_base64: None,
                image_mime: None,
            })
        }
        "click_element" => {
            let query = req_str(args, "query")?;
            let result = crate::ui_automation::click_element(
                opt_window_query(args),
                query,
                opt_control_type(args),
            )?;
            Ok(ToolExecutionOutput {
                text: result,
                image_base64: None,
                image_mime: None,
            })
        }
        "set_text" => {
            let query = req_str(args, "query")?;
            let text = req_str(args, "text")?;
            let result = crate::ui_automation::set_element_text(
                opt_window_query(args),
                query,
                opt_control_type(args),
                text,
            )?;
            Ok(ToolExecutionOutput {
                text: result,
                image_base64: None,
                image_mime: None,
            })
        }
        "select_menu_item" => {
            let query = req_str(args, "query")?;
            let result = crate::ui_automation::select_menu_item(opt_window_query(args), query)?;
            Ok(ToolExecutionOutput {
                text: result,
                image_base64: None,
                image_mime: None,
            })
        }
        "draw_strokes" => Ok(ToolExecutionOutput {
            text: crate::creative::execute_draw_strokes(args, cfg)?,
            image_base64: None,
            image_mime: None,
        }),
        "draw_shapes" => Ok(ToolExecutionOutput {
            text: crate::creative::execute_draw_shapes(args, cfg)?,
            image_base64: None,
            image_mime: None,
        }),
        "render_picture" => Ok(ToolExecutionOutput {
            text: crate::creative::execute_render_picture(args)?,
            image_base64: None,
            image_mime: None,
        }),
        "arrange_workspace" => Ok(ToolExecutionOutput {
            text: crate::creative::execute_arrange_workspace(args, cfg)?,
            image_base64: None,
            image_mime: None,
        }),
        "snap_window" => {
            let query = req_window_query(args)?;
            let edge = match req_str(args, "edge")?.trim().to_ascii_lowercase().as_str() {
                "left" => SnapEdge::Left,
                "right" => SnapEdge::Right,
                "top_left" | "topleft" => SnapEdge::TopLeft,
                "top_right" | "topright" => SnapEdge::TopRight,
                "bottom_left" | "bottomleft" => SnapEdge::BottomLeft,
                "bottom_right" | "bottomright" => SnapEdge::BottomRight,
                "center" | "centre" => SnapEdge::Center,
                other => bail!("invalid snap edge '{other}'; use left, right, top_left, top_right, bottom_left, bottom_right, or center"),
            };
            let text = snap_window(query, edge)?;
            Ok(ToolExecutionOutput {
                text,
                image_base64: None,
                image_mime: None,
            })
        }
        "maximize_window" => {
            let text = maximize_window(req_window_query(args)?)?;
            Ok(ToolExecutionOutput {
                text,
                image_base64: None,
                image_mime: None,
            })
        }
        "minimize_window" => {
            let text = minimize_window(req_window_query(args)?)?;
            Ok(ToolExecutionOutput {
                text,
                image_base64: None,
                image_mime: None,
            })
        }
        "close_window" => {
            let text = close_window(req_window_query(args)?)?;
            Ok(ToolExecutionOutput {
                text,
                image_base64: None,
                image_mime: None,
            })
        }
        "hide_other_windows" => {
            let query = args
                .get("title_query")
                .or_else(|| args.get("query"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let text = hide_other_windows(query)?;
            Ok(ToolExecutionOutput {
                text,
                image_base64: None,
                image_mime: None,
            })
        }
        "move_window_to_monitor" => {
            let query = req_window_query(args)?;
            let direction = match req_str(args, "direction")?.trim().to_ascii_lowercase().as_str() {
                "next" => MonitorDirection::Next,
                "previous" | "prev" => MonitorDirection::Previous,
                other => bail!("invalid monitor direction '{other}'; use 'next' or 'previous'"),
            };
            let text = move_window_to_monitor(query, direction)?;
            Ok(ToolExecutionOutput {
                text,
                image_base64: None,
                image_mime: None,
            })
        }
        "resize_window" => {
            let query = req_window_query(args)?;
            let width = req_i32(args, "width")?;
            let height = req_i32(args, "height")?;
            let text = resize_window(query, width, height)?;
            Ok(ToolExecutionOutput {
                text,
                image_base64: None,
                image_mime: None,
            })
        }
        "undo_last_action" => {
            let recent = recent_desktop_audit(20);
            let Some(last) = recent
                .iter()
                .find(|entry| entry.tool != "desktop_actions" && !is_read_only_safe_tool(&entry.tool))
            else {
                bail!("No recent desktop action to undo.");
            };
            if !last.undoable
                || !matches!(last.tool.as_str(), "keyboard_type" | "set_text" | "type_mark")
            {
                bail!(
                    "The last desktop action ('{}') cannot be undone automatically.",
                    last.tool
                );
            }
            if audit_now_unix().saturating_sub(last.unix) > 60 {
                bail!("The last text action is older than 60 seconds and cannot be undone safely.");
            }
            keyboard_press("Ctrl+Z")?;
            Ok(ToolExecutionOutput {
                text: format!("Sent Ctrl+Z to undo the last text action ({}).", last.tool),
                image_base64: None,
                image_mime: None,
            })
        }
        "get_system_status" => Ok(ToolExecutionOutput {
            text: crate::system_tools::get_system_status_summary(),
            image_base64: None,
            image_mime: None,
        }),
        "get_clipboard" => {
            let text = crate::system_tools::get_clipboard_text()?;
            Ok(ToolExecutionOutput {
                text,
                image_base64: None,
                image_mime: None,
            })
        }
        "set_clipboard" => {
            let content = req_str(args, "text")?;
            let count = crate::system_tools::set_clipboard_text(content)?;
            Ok(ToolExecutionOutput {
                text: format!("Copied {count} character(s) to the clipboard."),
                image_base64: None,
                image_mime: None,
            })
        }
        "list_monitors" => {
            #[cfg(target_os = "windows")]
            {
                ensure_dpi_aware();
                let monitors = enumerate_monitors();
                let mut lines = Vec::with_capacity(monitors.len());
                for (idx, hm) in monitors.iter().enumerate() {
                    let mut info: windows_sys::Win32::Graphics::Gdi::MONITORINFO =
                        unsafe { std::mem::zeroed() };
                    info.cbSize =
                        std::mem::size_of::<windows_sys::Win32::Graphics::Gdi::MONITORINFO>()
                            as u32;
                    if unsafe {
                        windows_sys::Win32::Graphics::Gdi::GetMonitorInfoW(*hm, &mut info)
                    } != 0
                    {
                        let r = info.rcMonitor;
                        let w = info.rcWork;
                        let primary = if (info.dwFlags & 1) != 0 { " (primary)" } else { "" };
                        lines.push(format!(
                            "Monitor {} (index {idx}){primary}: bounds=({},{} {}x{}), work=({},{} {}x{})",
                            idx + 1,
                            r.left,
                            r.top,
                            r.right.saturating_sub(r.left),
                            r.bottom.saturating_sub(r.top),
                            w.left,
                            w.top,
                            w.right.saturating_sub(w.left),
                            w.bottom.saturating_sub(w.top)
                        ));
                    }
                }
                let text = if lines.is_empty() {
                    "No monitors detected.".to_owned()
                } else {
                    lines.join("\n")
                };
                Ok(ToolExecutionOutput {
                    text,
                    image_base64: None,
                    image_mime: None,
                })
            }
            #[cfg(not(target_os = "windows"))]
            {
                bail!("list_monitors is only supported on Windows")
            }
        }
        "system_media_control" => {
            let action = req_str(args, "action")?.trim().to_ascii_lowercase();
            let steps = opt_i32(args, "steps").unwrap_or(1).clamp(1, 20);
            #[cfg(target_os = "windows")]
            {
                let (vk, label, repeatable) = match action.as_str() {
                    "play_pause" => (0xB3u16, "play/pause", false),
                    "next" => (0xB0u16, "next track", false),
                    "previous" => (0xB1u16, "previous track", false),
                    "mute" => (0xADu16, "mute toggle", false),
                    "volume_up" => (0xAFu16, "volume up", true),
                    "volume_down" => (0xAEu16, "volume down", true),
                    other => bail!("unsupported media action '{other}'"),
                };
                let count = if repeatable { steps } else { 1 };
                for _ in 0..count {
                    unsafe {
                        let mut inputs: [windows_sys::Win32::UI::Input::KeyboardAndMouse::INPUT; 2] =
                            std::mem::zeroed();
                        inputs[0].r#type =
                            windows_sys::Win32::UI::Input::KeyboardAndMouse::INPUT_KEYBOARD;
                        inputs[0].Anonymous.ki.wVk = vk;
                        inputs[0].Anonymous.ki.dwFlags =
                            windows_sys::Win32::UI::Input::KeyboardAndMouse::KEYEVENTF_EXTENDEDKEY;
                        inputs[1].r#type =
                            windows_sys::Win32::UI::Input::KeyboardAndMouse::INPUT_KEYBOARD;
                        inputs[1].Anonymous.ki.wVk = vk;
                        inputs[1].Anonymous.ki.dwFlags =
                            windows_sys::Win32::UI::Input::KeyboardAndMouse::KEYEVENTF_EXTENDEDKEY
                                | windows_sys::Win32::UI::Input::KeyboardAndMouse::KEYEVENTF_KEYUP;
                        let sent = windows_sys::Win32::UI::Input::KeyboardAndMouse::SendInput(
                            2,
                            inputs.as_ptr(),
                            std::mem::size_of::<
                                windows_sys::Win32::UI::Input::KeyboardAndMouse::INPUT,
                            >() as i32,
                        );
                        if sent != 2 {
                            bail!("failed to send complete media key event ({label}: sent {sent}/2)");
                        }
                    }
                }
                Ok(ToolExecutionOutput {
                    text: format!("Sent media command: {label} (x{count})."),
                    image_base64: None,
                    image_mime: None,
                })
            }
            #[cfg(not(target_os = "windows"))]
            {
                let _ = (action, steps);
                bail!("system_media_control is only supported on Windows")
            }
        }
        "find_files" => {
            let query = req_str(args, "query")?;
            let max_results = opt_i32(args, "max_results").map(|v| v.max(1) as usize);
            let found = crate::system_tools::find_user_files(query, max_results);
            let text = if found.is_empty() {
                format!("No files found matching '{query}'.")
            } else {
                found
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            Ok(ToolExecutionOutput {
                text,
                image_base64: None,
                image_mime: None,
            })
        }
        "set_timer" => {
            let label = req_str(args, "label")?;
            let raw_seconds = args
                .get("seconds")
                .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f.round() as i64)))
                .ok_or_else(|| anyhow!("missing or invalid integer argument 'seconds'"))?;
            if raw_seconds < 1 {
                bail!("argument 'seconds' must be at least 1");
            }
            let seconds = raw_seconds as u64;
            let timer = crate::system_tools::set_timer(label, seconds)?;
            Ok(ToolExecutionOutput {
                text: format!(
                    "Timer #{} '{}' set for {} seconds.",
                    timer.id, timer.label, timer.total_seconds
                ),
                image_base64: None,
                image_mime: None,
            })
        }
        "list_timers" => {
            let timers = crate::system_tools::list_timers();
            let text = if timers.is_empty() {
                "No active timers.".to_owned()
            } else {
                timers
                    .iter()
                    .map(|(id, label, rem)| format!("#{id}: {label} ({rem}s remaining)"))
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            Ok(ToolExecutionOutput {
                text,
                image_base64: None,
                image_mime: None,
            })
        }
        "cancel_timer" => {
            let query = req_str(args, "query")?;
            let count = crate::system_tools::cancel_timer(query);
            Ok(ToolExecutionOutput {
                text: format!("Cancelled {count} timer(s) matching '{query}'."),
                image_base64: None,
                image_mime: None,
            })
        }
        "system_power" => {
            let action = req_str(args, "action")?;
            let text = crate::system_tools::system_power_action(action)?;
            Ok(ToolExecutionOutput {
                text,
                image_base64: None,
                image_mime: None,
            })
        }
        "recognize_song" => {
            let seconds = opt_i32(args, "seconds").map(|s| s.max(0) as u32);
            let text = crate::song_recognition::recognize_playing_song(seconds, cfg)?;
            Ok(ToolExecutionOutput {
                text,
                image_base64: None,
                image_mime: None,
            })
        }
        "get_now_playing" => {
            let text = crate::song_recognition::get_now_playing_summary();
            Ok(ToolExecutionOutput {
                text,
                image_base64: None,
                image_mime: None,
            })
        }
        "click_mark" => {
            let mark = req_i32(args, "mark")?;
            if mark <= 0 {
                bail!("'mark' must be a positive 1-based badge number");
            }
            let el = get_som_mark(mark as usize)
                .ok_or_else(|| anyhow!("No cached Set-of-Mark element #{mark}. Capture an annotated screenshot first."))?;
            if !el.window_title.trim().is_empty() {
                check_window_policy(&el.window_title, cfg)?;
            }
            let (cx, cy) = el.center();
            #[cfg(target_os = "windows")]
            if let Some(at_pt) = window_title_at_point(cx, cy) {
                check_window_policy(&at_pt, cfg)?;
            }
            let button = args
                .get("button")
                .and_then(Value::as_str)
                .unwrap_or("left");
            let double_click = args
                .get("double_click")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            mouse_click(Some(cx), Some(cy), button, double_click)?;
            Ok(ToolExecutionOutput {
                text: format!(
                    "Clicked mark [{mark}] ({} \"{}\") at ({cx}, {cy}).",
                    el.control_type,
                    cap_title(&el.name, 40)
                ),
                image_base64: None,
                image_mime: None,
            })
        }
        "type_mark" => {
            let mark = req_i32(args, "mark")?;
            if mark <= 0 {
                bail!("'mark' must be a positive 1-based badge number");
            }
            let text = req_str(args, "text")?;
            let press_enter = args
                .get("press_enter")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let el = get_som_mark(mark as usize)
                .ok_or_else(|| anyhow!("No cached Set-of-Mark element #{mark}. Capture an annotated screenshot first."))?;
            if el.is_password {
                bail!(
                    "refusing to type into password/sensitive field '{}'",
                    el.name
                );
            }
            if !el.window_title.trim().is_empty() {
                check_window_policy(&el.window_title, cfg)?;
            }
            let (cx, cy) = el.center();
            #[cfg(target_os = "windows")]
            if let Some(at_pt) = window_title_at_point(cx, cy) {
                check_window_policy(&at_pt, cfg)?;
            }
            #[cfg(target_os = "windows")]
            if let Some(hwnd) = root_hwnd_at_point(cx, cy) {
                focus_hwnd(hwnd);
                std::thread::sleep(Duration::from_millis(30));
            }
            mouse_click(Some(cx), Some(cy), "left", false)?;
            std::thread::sleep(Duration::from_millis(60));
            if let Some(fg_title) = foreground_window_title() {
                check_window_policy(&fg_title, cfg)?;
            } else if cfg.app_allowlist.iter().any(|s| !s.trim().is_empty()) {
                bail!("No foreground window found while app_allowlist is active.");
            }
            keyboard_type(text)?;
            if press_enter {
                keyboard_press("Enter")?;
            }
            Ok(ToolExecutionOutput {
                text: format!(
                    "Typed {} characters into mark [{mark}] ({} \"{}\").",
                    text.chars().count(),
                    el.control_type,
                    cap_title(&el.name, 40)
                ),
                image_base64: None,
                image_mime: None,
            })
        }
        other => bail!("unknown desktop tool '{other}'"),
    }
}
