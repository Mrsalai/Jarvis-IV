//! Auto-updating installed-applications index combining built-in Windows utilities,
//! Start Menu shortcuts, Registry App Paths, and Store/MSIX `Get-StartApps` entries.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant, SystemTime};

use serde::{Deserialize, Serialize};

/// A single mapped application entry usable by `launch_app` and shown in the Control Center.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MappedApp {
    /// Human-readable display name.
    pub name: String,
    /// Normalized lowercase lookup key.
    pub key: String,
    /// Launch target (`.exe`, `.lnk`, `shell:AppsFolder\...`, or URI like `ms-settings:`).
    pub target: String,
    /// Discovery source (`"Built-in"`, `"Start Menu"`, `"Registry"`, `"Windows Apps"`).
    pub source: String,
}

/// Thread-safe snapshot of the mapped apps index.
#[derive(Debug, Clone)]
pub struct AppIndexSnapshot {
    pub apps: Vec<MappedApp>,
    pub generation: u64,
    pub scanning: bool,
}

#[derive(Default)]
struct AppIndexState {
    apps: Vec<MappedApp>,
    generation: u64,
    last_scanned: Option<Instant>,
}

static APP_INDEX: OnceLock<RwLock<AppIndexState>> = OnceLock::new();
static WATCHER_STARTED: AtomicBool = AtomicBool::new(false);
static SCAN_IN_PROGRESS: AtomicBool = AtomicBool::new(false);
static SCAN_MUTEX: OnceLock<Mutex<()>> = OnceLock::new();

struct ScanFlagGuard;

impl Drop for ScanFlagGuard {
    fn drop(&mut self) {
        SCAN_IN_PROGRESS.store(false, Ordering::Release);
    }
}

fn scan_lock() -> &'static Mutex<()> {
    SCAN_MUTEX.get_or_init(|| Mutex::new(()))
}

fn index_lock() -> &'static RwLock<AppIndexState> {
    APP_INDEX.get_or_init(|| RwLock::new(AppIndexState::default()))
}

/// Normalizes an application name into lowercase ASCII alphanumeric words separated by single spaces.
pub fn normalize_app_name(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = true;
    for ch in raw.chars() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                out.push(lower);
            }
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim().to_owned()
}

/// Common built-in Windows utilities mapped immediately without needing a filesystem scan.
pub fn builtin_windows_apps() -> Vec<MappedApp> {
    const BUILTINS: &[(&str, &str)] = &[
        ("Paint", "mspaint.exe"),
        ("Calculator", "calc.exe"),
        ("Notepad", "notepad.exe"),
        ("File Explorer", "explorer.exe"),
        ("Task Manager", "taskmgr.exe"),
        ("Settings", "ms-settings:"),
        ("Command Prompt", "cmd.exe"),
        ("PowerShell", "powershell.exe"),
        ("Snipping Tool", "snippingtool.exe"),
        ("Control Panel", "control.exe"),
    ];
    BUILTINS
        .iter()
        .map(|&(name, target)| MappedApp {
            name: name.to_owned(),
            key: normalize_app_name(name),
            target: target.to_owned(),
            source: "Built-in".to_owned(),
        })
        .collect()
}

/// Parses JSON output from `Get-StartApps | ConvertTo-Json -Compress` (object or array).
pub fn parse_start_apps_json(raw: &str) -> Vec<MappedApp> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
        return Vec::new();
    };
    let push_obj = |obj: &serde_json::Map<String, serde_json::Value>, out: &mut Vec<MappedApp>| {
        let Some(name) = obj
            .get("Name")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return;
        };
        let Some(app_id) = obj
            .get("AppID")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return;
        };
        let key = normalize_app_name(name);
        if key.is_empty() {
            return;
        }
        out.push(MappedApp {
            name: name.to_owned(),
            key,
            target: format!("shell:AppsFolder\\{app_id}"),
            source: "Windows Apps".to_owned(),
        });
    };

    let mut out = Vec::new();
    match &val {
        serde_json::Value::Array(items) => {
            for item in items {
                if let Some(obj) = item.as_object() {
                    push_obj(obj, &mut out);
                }
            }
        }
        serde_json::Value::Object(obj) => push_obj(obj, &mut out),
        _ => {}
    }
    out
}

/// Deduplicates entries by normalized key (keeping the first/highest-priority entry)
/// and sorts alphabetically by display name.
pub fn deduplicate_and_sort_apps(apps: Vec<MappedApp>) -> Vec<MappedApp> {
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(apps.len());
    for app in apps {
        if app.key.is_empty() || app.target.trim().is_empty() {
            continue;
        }
        if seen.insert(app.key.clone()) {
            out.push(app);
        }
    }
    out.sort_by_key(|a| a.name.to_ascii_lowercase());
    out
}

/// Finds the best matching mapped app for `query` (exact -> prefix -> word/substring).
pub fn find_best_mapped_app(apps: &[MappedApp], query: &str) -> Option<MappedApp> {
    let needle = normalize_app_name(query);
    if needle.is_empty() {
        return None;
    }
    if let Some(exact) = apps.iter().find(|a| a.key == needle) {
        return Some(exact.clone());
    }
    let needle_compact: String = needle.chars().filter(|c| !c.is_whitespace()).collect();
    if let Some(compact_exact) = apps.iter().find(|a| {
        let k: String = a.key.chars().filter(|c| !c.is_whitespace()).collect();
        k == needle_compact
    }) {
        return Some(compact_exact.clone());
    }

    let mut best: Option<(u32, usize, &MappedApp)> = None;
    for app in apps {
        let score = if app.key.starts_with(&needle) {
            Some(90u32)
        } else if app.key.split_whitespace().any(|w| w == needle) {
            Some(80u32)
        } else if app.key.contains(&needle) && needle.len() >= 3 {
            Some(60u32)
        } else {
            None
        };
        if let Some(s) = score {
            let candidate = (s, std::cmp::Reverse(app.key.len()).0, app);
            let better = match best {
                None => true,
                Some((bs, bl, _)) => s > bs || (s == bs && app.key.len() < bl),
            };
            if better {
                best = Some((candidate.0, app.key.len(), app));
            }
        }
    }
    best.map(|(_, _, app)| app.clone())
}

#[cfg(target_os = "windows")]
fn start_menu_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(appdata) = std::env::var_os("APPDATA") {
        roots.push(
            PathBuf::from(appdata)
                .join("Microsoft")
                .join("Windows")
                .join("Start Menu")
                .join("Programs"),
        );
    }
    if let Some(programdata) = std::env::var_os("PROGRAMDATA") {
        roots.push(
            PathBuf::from(programdata)
                .join("Microsoft")
                .join("Windows")
                .join("Start Menu")
                .join("Programs"),
        );
    }
    roots
}

#[cfg(target_os = "windows")]
fn start_menu_mtimes() -> Vec<Option<SystemTime>> {
    start_menu_roots()
        .into_iter()
        .map(|p| std::fs::metadata(p).ok().and_then(|m| m.modified().ok()))
        .collect()
}

#[cfg(target_os = "windows")]
fn collect_lnk_recursive(dir: &std::path::Path, depth: usize, out: &mut Vec<MappedApp>) {
    if depth == 0 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_lnk_recursive(&path, depth - 1, out);
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("lnk"))
            && let Some(stem) = path
                .file_stem()
                .and_then(|s| s.to_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            let lower = stem.to_ascii_lowercase();
            if lower.contains("uninstall") || lower.contains("readme") || lower.contains("website")
            {
                continue;
            }
            out.push(MappedApp {
                name: stem.to_owned(),
                key: normalize_app_name(stem),
                target: path.to_string_lossy().into_owned(),
                source: "Start Menu".to_owned(),
            });
        }
    }
}

#[cfg(target_os = "windows")]
fn scan_start_menu_apps() -> Vec<MappedApp> {
    let mut out = Vec::new();
    for root in start_menu_roots() {
        collect_lnk_recursive(&root, 4, &mut out);
    }
    out
}

#[cfg(target_os = "windows")]
fn scan_registry_app_paths() -> Vec<MappedApp> {
    use winreg::RegKey;
    use winreg::enums::{HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE};

    let mut out = Vec::new();
    let subkey_path = "SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\App Paths";
    for hive in [HKEY_LOCAL_MACHINE, HKEY_CURRENT_USER] {
        let root = RegKey::predef(hive);
        let Ok(app_paths) = root.open_subkey(subkey_path) else {
            continue;
        };
        for key_name in app_paths.enum_keys().flatten() {
            let Ok(sub) = app_paths.open_subkey(&key_name) else {
                continue;
            };
            let Ok(val) = sub.get_value::<String, _>("") else {
                continue;
            };
            let target = val.trim().trim_matches('"').to_owned();
            if target.is_empty() {
                continue;
            }
            let display = key_name
                .strip_suffix(".exe")
                .or_else(|| key_name.strip_suffix(".EXE"))
                .unwrap_or(&key_name)
                .trim();
            if display.is_empty() {
                continue;
            }
            out.push(MappedApp {
                name: display.to_owned(),
                key: normalize_app_name(display),
                target,
                source: "Registry".to_owned(),
            });
        }
    }
    out
}

#[cfg(target_os = "windows")]
fn scan_windows_start_apps() -> Vec<MappedApp> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    let output = std::process::Command::new("powershell")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-WindowStyle",
            "Hidden",
            "-Command",
            "Get-StartApps | ConvertTo-Json -Compress",
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output();
    let Ok(out) = output else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    parse_start_apps_json(&text)
}

fn scan_installed_apps_unlocked() -> Vec<MappedApp> {
    SCAN_IN_PROGRESS.store(true, Ordering::Release);
    let _flag_guard = ScanFlagGuard;
    let mut all = builtin_windows_apps();
    #[cfg(target_os = "windows")]
    {
        all.extend(scan_start_menu_apps());
        all.extend(scan_registry_app_paths());
        all.extend(scan_windows_start_apps());
    }
    let deduped = deduplicate_and_sort_apps(all);
    if let Ok(mut guard) = index_lock().write() {
        guard.apps = deduped.clone();
        guard.generation = guard.generation.saturating_add(1);
        guard.last_scanned = Some(Instant::now());
    }
    deduped
}

/// Immediately scans all installed apps, updates the shared cache, and returns the mapped list.
pub fn scan_installed_apps_now() -> Vec<MappedApp> {
    let _guard = scan_lock().lock().unwrap_or_else(|e| e.into_inner());
    scan_installed_apps_unlocked()
}

fn ensure_populated_or_scan() -> Vec<MappedApp> {
    let _guard = scan_lock().lock().unwrap_or_else(|e| e.into_inner());
    if let Ok(guard) = index_lock().read()
        && !guard.apps.is_empty()
    {
        return guard.apps.clone();
    }
    scan_installed_apps_unlocked()
}

/// Returns true while a background installed-apps scan is currently running.
pub fn is_scanning() -> bool {
    SCAN_IN_PROGRESS.load(Ordering::Acquire)
}

/// Triggers a non-blocking background rescan if one is not already running.
pub fn trigger_rescan_async() {
    if SCAN_IN_PROGRESS.swap(true, Ordering::AcqRel) {
        return;
    }
    let spawn = std::thread::Builder::new()
        .name("jarvis-app-index-rescan".to_owned())
        .spawn(|| {
            let _ = scan_installed_apps_now();
        });
    if spawn.is_err() {
        SCAN_IN_PROGRESS.store(false, Ordering::Release);
    }
}

/// Starts the single background watcher thread that keeps the installed-apps index fresh
/// automatically whenever new apps are installed (Start Menu mtime watch + 120s periodic refresh).
pub fn ensure_watcher_started() {
    if WATCHER_STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let spawn = std::thread::Builder::new()
        .name("jarvis-app-index-watcher".to_owned())
        .spawn(|| {
            if !SCAN_IN_PROGRESS.swap(true, Ordering::AcqRel) {
                let _ = scan_installed_apps_now();
            }
            #[cfg(target_os = "windows")]
            let mut last_mtimes = start_menu_mtimes();
            let mut last_full_scan = Instant::now();
            loop {
                std::thread::sleep(Duration::from_secs(15));
                let mut should_scan = last_full_scan.elapsed() >= Duration::from_secs(120);
                #[cfg(target_os = "windows")]
                {
                    let now_mtimes = start_menu_mtimes();
                    if now_mtimes != last_mtimes {
                        last_mtimes = now_mtimes;
                        should_scan = true;
                    }
                }
                if should_scan && !SCAN_IN_PROGRESS.swap(true, Ordering::AcqRel) {
                    let _ = scan_installed_apps_now();
                    last_full_scan = Instant::now();
                }
            }
        });
    if spawn.is_err() {
        WATCHER_STARTED.store(false, Ordering::Release);
    }
}

/// Fast generation counter so UI polling avoids cloning the full app list unnecessarily.
pub fn generation() -> u64 {
    index_lock().read().map(|g| g.generation).unwrap_or(0)
}

/// Returns a snapshot of the currently mapped apps and scan status.
pub fn snapshot() -> AppIndexSnapshot {
    let scanning = SCAN_IN_PROGRESS.load(Ordering::Acquire);
    match index_lock().read() {
        Ok(guard) => AppIndexSnapshot {
            apps: guard.apps.clone(),
            generation: guard.generation,
            scanning,
        },
        Err(_) => AppIndexSnapshot {
            apps: Vec::new(),
            generation: 0,
            scanning,
        },
    }
}

/// Resolves an app query against the auto-mapped index. Once populated, misses
/// trigger an asynchronous background refresh instead of blocking on PowerShell.
pub fn resolve_mapped_app(query: &str) -> Option<MappedApp> {
    let (is_empty, stale) = match index_lock().read() {
        Ok(guard) => {
            if let Some(found) = find_best_mapped_app(&guard.apps, query) {
                return Some(found);
            }
            let empty = guard.apps.is_empty();
            let stale = guard
                .last_scanned
                .is_none_or(|t| t.elapsed() >= Duration::from_secs(30));
            (empty, stale)
        }
        Err(_) => (true, true),
    };
    if is_empty {
        let refreshed = ensure_populated_or_scan();
        return find_best_mapped_app(&refreshed, query);
    }
    if stale {
        trigger_rescan_async();
    }
    None
}
