//! Native Windows system utilities: vitals, clipboard, file search, timers, and power actions.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};

/// Maximum characters returned or written by clipboard tools.
pub const MAX_CLIPBOARD_CHARS: usize = 8_000;
/// Maximum directory depth searched by [`find_user_files`].
const MAX_SEARCH_DEPTH: usize = 4;
/// Default maximum results returned by [`find_user_files`].
const DEFAULT_MAX_RESULTS: usize = 30;

/// An in-process countdown timer scheduled by the user or assistant.
#[derive(Debug, Clone)]
pub struct ActiveTimer {
    /// Unique monotonic timer identifier.
    pub id: u64,
    /// Human-readable label announced when the timer fires.
    pub label: String,
    /// Instant when the timer becomes due.
    pub due_at: Instant,
    /// Original total duration in seconds.
    pub total_seconds: u64,
}

#[derive(Default)]
struct TimerStore {
    next_id: u64,
    timers: Vec<ActiveTimer>,
}

fn timer_store() -> &'static Mutex<TimerStore> {
    static STORE: OnceLock<Mutex<TimerStore>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(TimerStore::default()))
}

/// Schedules a new countdown timer and returns its assigned record.
pub fn set_timer(label: &str, seconds: u64) -> Result<ActiveTimer> {
    let secs = seconds.clamp(1, 86_400);
    let clean_label = {
        let trimmed = label.trim();
        if trimmed.is_empty() {
            "Timer".to_owned()
        } else {
            trimmed.to_owned()
        }
    };
    let mut store = timer_store()
        .lock()
        .map_err(|_| anyhow!("timer store lock poisoned"))?;
    store.next_id = store.next_id.saturating_add(1);
    let timer = ActiveTimer {
        id: store.next_id,
        label: clean_label,
        due_at: Instant::now() + Duration::from_secs(secs),
        total_seconds: secs,
    };
    store.timers.push(timer.clone());
    Ok(timer)
}

/// Returns all active (not yet fired) timers sorted by remaining time.
pub fn list_timers() -> Vec<(u64, String, u64)> {
    let now = Instant::now();
    let Ok(store) = timer_store().lock() else {
        return Vec::new();
    };
    let mut items: Vec<(u64, String, u64)> = store
        .timers
        .iter()
        .map(|t| {
            let rem = t.due_at.saturating_duration_since(now).as_secs();
            (t.id, t.label.clone(), rem)
        })
        .collect();
    items.sort_by_key(|(_, _, rem)| *rem);
    items
}

/// Cancels timers whose id or label matches `query` (case-insensitive substring).
/// Returns the number of cancelled timers.
pub fn cancel_timer(query: &str) -> usize {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return 0;
    }
    let query_id = trimmed.parse::<u64>().ok();
    let lower = trimmed.to_ascii_lowercase();
    let Ok(mut store) = timer_store().lock() else {
        return 0;
    };
    let before = store.timers.len();
    if let Some(id) = query_id
        && store.timers.iter().any(|t| t.id == id)
    {
        store.timers.retain(|t| t.id != id);
    } else {
        store
            .timers
            .retain(|t| !t.label.to_ascii_lowercase().contains(&lower));
    }
    before.saturating_sub(store.timers.len())
}

/// Removes and returns all timers that have reached or passed their due time.
pub fn take_due_timers() -> Vec<ActiveTimer> {
    let now = Instant::now();
    let Ok(mut store) = timer_store().lock() else {
        return Vec::new();
    };
    let mut due = Vec::new();
    let mut remaining = Vec::with_capacity(store.timers.len());
    for timer in store.timers.drain(..) {
        if timer.due_at <= now {
            due.push(timer);
        } else {
            remaining.push(timer);
        }
    }
    store.timers = remaining;
    due
}

/// Returns a concise human-readable summary of system vitals (RAM, battery, disk, uptime, local time).
pub fn get_system_status_summary() -> String {
    #[cfg(target_os = "windows")]
    {
        let mut parts = Vec::new();

        // Memory
        let mut mem: windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX =
            unsafe { std::mem::zeroed() };
        mem.dwLength = std::mem::size_of::<
            windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX,
        >() as u32;
        if unsafe {
            windows_sys::Win32::System::SystemInformation::GlobalMemoryStatusEx(&mut mem)
        } != 0
        {
            let total_gb = mem.ullTotalPhys as f64 / (1024.0 * 1024.0 * 1024.0);
            let avail_gb = mem.ullAvailPhys as f64 / (1024.0 * 1024.0 * 1024.0);
            let used_gb = (total_gb - avail_gb).max(0.0);
            parts.push(format!(
                "RAM: {used_gb:.1} / {total_gb:.1} GB ({}% used)",
                mem.dwMemoryLoad
            ));
        }

        // Power / Battery
        let mut power: windows_sys::Win32::System::Power::SYSTEM_POWER_STATUS =
            unsafe { std::mem::zeroed() };
        if unsafe { windows_sys::Win32::System::Power::GetSystemPowerStatus(&mut power) } != 0 {
            let ac = match power.ACLineStatus {
                0 => "Battery",
                1 => "AC",
                _ => "Unknown",
            };
            if power.BatteryLifePercent <= 100 {
                parts.push(format!("Power: {}% ({ac})", power.BatteryLifePercent));
            } else {
                parts.push(format!("Power: {ac}"));
            }
        }

        // Disk C:\
        let root_utf16: Vec<u16> = "C:\\\0".encode_utf16().collect();
        let mut free_avail: u64 = 0;
        let mut total_bytes: u64 = 0;
        let mut total_free: u64 = 0;
        if unsafe {
            windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(
                root_utf16.as_ptr(),
                &mut free_avail,
                &mut total_bytes,
                &mut total_free,
            )
        } != 0
        {
            let free_gb = free_avail as f64 / (1024.0 * 1024.0 * 1024.0);
            let total_gb = total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            parts.push(format!("Disk C:\\: {free_gb:.1} GB free of {total_gb:.1} GB"));
        }

        // Uptime
        let uptime_ms =
            unsafe { windows_sys::Win32::System::SystemInformation::GetTickCount64() };
        let uptime_secs = uptime_ms / 1000;
        let hours = uptime_secs / 3600;
        let mins = (uptime_secs % 3600) / 60;
        parts.push(format!("Uptime: {hours}h {mins}m"));

        // Local time
        let mut st: windows_sys::Win32::Foundation::SYSTEMTIME = unsafe { std::mem::zeroed() };
        unsafe { windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut st) };
        parts.push(format!(
            "Local time: {:04}-{:02}-{:02} {:02}:{:02}:{:02}",
            st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond
        ));

        parts.join(" | ")
    }
    #[cfg(not(target_os = "windows"))]
    {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        format!("System status available on Windows only (unix_time={secs}).")
    }
}

/// Reads plain Unicode text from the Windows clipboard, truncated to [`MAX_CLIPBOARD_CHARS`].
pub fn get_clipboard_text() -> Result<String> {
    #[cfg(target_os = "windows")]
    {
        const CF_UNICODETEXT: u32 = 13;
        unsafe {
            let mut opened = false;
            for _ in 0..5 {
                if windows_sys::Win32::System::DataExchange::OpenClipboard(0) != 0 {
                    opened = true;
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            if !opened {
                return Err(anyhow!("failed to open clipboard"));
            }
            let result = (|| -> Result<String> {
                let handle = windows_sys::Win32::System::DataExchange::GetClipboardData(
                    CF_UNICODETEXT,
                );
                if handle == 0 {
                    return Ok(String::new());
                }
                let hmem = handle as windows_sys::Win32::Foundation::HGLOBAL;
                let global_bytes = windows_sys::Win32::System::Memory::GlobalSize(hmem);
                let ptr = windows_sys::Win32::System::Memory::GlobalLock(hmem) as *const u16;
                if ptr.is_null() {
                    return Err(anyhow!("failed to lock clipboard memory"));
                }
                let mut len = 0usize;
                let max_units = MAX_CLIPBOARD_CHARS
                    .saturating_mul(2)
                    .min(global_bytes / std::mem::size_of::<u16>());
                while len < max_units && *ptr.add(len) != 0 {
                    len = len.saturating_add(1);
                }
                let slice = std::slice::from_raw_parts(ptr, len);
                let text = String::from_utf16_lossy(slice);
                windows_sys::Win32::System::Memory::GlobalUnlock(hmem);
                Ok(text.chars().take(MAX_CLIPBOARD_CHARS).collect())
            })();
            windows_sys::Win32::System::DataExchange::CloseClipboard();
            result
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        Err(anyhow!("clipboard access is only supported on Windows"))
    }
}

/// Writes plain Unicode text to the Windows clipboard, truncated to [`MAX_CLIPBOARD_CHARS`].
pub fn set_clipboard_text(text: &str) -> Result<usize> {
    #[cfg(target_os = "windows")]
    {
        const CF_UNICODETEXT: u32 = 13;
        const GMEM_MOVEABLE: u32 = 0x0002;
        let truncated: String = text.chars().take(MAX_CLIPBOARD_CHARS).collect();
        let char_count = truncated.chars().count();
        let mut wide: Vec<u16> = truncated.encode_utf16().collect();
        wide.push(0);
        let byte_len = wide.len().saturating_mul(std::mem::size_of::<u16>());

        unsafe {
            let mut opened = false;
            for _ in 0..5 {
                if windows_sys::Win32::System::DataExchange::OpenClipboard(0) != 0 {
                    opened = true;
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            if !opened {
                return Err(anyhow!("failed to open clipboard"));
            }
            let result = (|| -> Result<()> {
                if windows_sys::Win32::System::DataExchange::EmptyClipboard() == 0 {
                    return Err(anyhow!("failed to empty clipboard"));
                }
                let hmem = windows_sys::Win32::System::Memory::GlobalAlloc(GMEM_MOVEABLE, byte_len);
                if hmem.is_null() {
                    return Err(anyhow!("failed to allocate clipboard memory"));
                }
                let ptr = windows_sys::Win32::System::Memory::GlobalLock(hmem) as *mut u16;
                if ptr.is_null() {
                    windows_sys::Win32::Foundation::GlobalFree(hmem);
                    return Err(anyhow!("failed to lock allocated clipboard memory"));
                }
                std::ptr::copy_nonoverlapping(wide.as_ptr(), ptr, wide.len());
                windows_sys::Win32::System::Memory::GlobalUnlock(hmem);
                if windows_sys::Win32::System::DataExchange::SetClipboardData(
                    CF_UNICODETEXT,
                    hmem as windows_sys::Win32::Foundation::HANDLE,
                ) == 0
                {
                    windows_sys::Win32::Foundation::GlobalFree(hmem);
                    return Err(anyhow!("failed to set clipboard data"));
                }
                Ok(())
            })();
            windows_sys::Win32::System::DataExchange::CloseClipboard();
            result?;
        }
        Ok(char_count)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = text;
        Err(anyhow!("clipboard access is only supported on Windows"))
    }
}

/// Searches the user's Desktop, Documents, and Downloads folders for files/dirs matching `query`.
pub fn find_user_files(query: &str, max_results: Option<usize>) -> Vec<PathBuf> {
    let needle = query.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return Vec::new();
    }
    let limit = max_results.unwrap_or(DEFAULT_MAX_RESULTS).clamp(1, DEFAULT_MAX_RESULTS);
    let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) else {
        return Vec::new();
    };
    let home_path = PathBuf::from(home);
    let roots = [
        home_path.join("Desktop"),
        home_path.join("Documents"),
        home_path.join("Downloads"),
    ];

    let mut matches = Vec::new();
    const MAX_VISITED_ENTRIES: usize = 20_000;
    let mut visited = 0usize;
    for root in &roots {
        if matches.len() >= limit || visited >= MAX_VISITED_ENTRIES {
            break;
        }
        search_dir_recursive(root, &needle, 0, limit, &mut visited, &mut matches);
    }
    matches
}

fn search_dir_recursive(
    dir: &Path,
    needle: &str,
    depth: usize,
    limit: usize,
    visited: &mut usize,
    matches: &mut Vec<PathBuf>,
) {
    const MAX_VISITED_ENTRIES: usize = 20_000;
    if depth > MAX_SEARCH_DEPTH
        || matches.len() >= limit
        || *visited >= MAX_VISITED_ENTRIES
        || crate::desktop_control::emergency_stop_requested()
    {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if matches.len() >= limit
            || *visited >= MAX_VISITED_ENTRIES
            || crate::desktop_control::emergency_stop_requested()
        {
            return;
        }
        *visited = visited.saturating_add(1);
        let name_os = entry.file_name();
        let name = name_os.to_string_lossy();
        if name.starts_with('.')
            || name.eq_ignore_ascii_case("node_modules")
            || name.eq_ignore_ascii_case("target")
            || name.eq_ignore_ascii_case("venv")
            || name.eq_ignore_ascii_case("__pycache__")
            || name.eq_ignore_ascii_case("build")
            || name.eq_ignore_ascii_case("dist")
        {
            continue;
        }
        let path = entry.path();
        if name.to_ascii_lowercase().contains(needle) {
            matches.push(path.clone());
        }
        if let Ok(ft) = entry.file_type()
            && ft.is_dir()
            && !ft.is_symlink()
            && depth < MAX_SEARCH_DEPTH
        {
            search_dir_recursive(&path, needle, depth.saturating_add(1), limit, visited, matches);
        }
    }
}

/// Executes a Windows power action (`"lock"` or `"display_off"`).
pub fn system_power_action(action: &str) -> Result<String> {
    let normalized = action.trim().to_ascii_lowercase();
    #[cfg(target_os = "windows")]
    {
        match normalized.as_str() {
            "lock" => {
                let ok = unsafe { windows_sys::Win32::System::Shutdown::LockWorkStation() };
                if ok == 0 {
                    bail!("LockWorkStation failed");
                }
                Ok("Workstation locked.".to_owned())
            }
            "display_off" => {
                const HWND_BROADCAST: windows_sys::Win32::Foundation::HWND = 0xffffisize;
                const WM_SYSCOMMAND: u32 = 0x0112;
                const SC_MONITORPOWER: usize = 0xF170;
                unsafe {
                    windows_sys::Win32::UI::WindowsAndMessaging::PostMessageW(
                        HWND_BROADCAST,
                        WM_SYSCOMMAND,
                        SC_MONITORPOWER,
                        2,
                    );
                }
                Ok("Display turned off.".to_owned())
            }
            other => Err(anyhow!(
                "unsupported system_power action `{other}`; expected `lock` or `display_off`"
            )),
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        Err(anyhow!(
            "system_power action `{normalized}` is only supported on Windows"
        ))
    }
}
