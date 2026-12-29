//! Windows UI Automation helpers for structured desktop control.
//!
//! Exposes named controls (buttons, edit fields, menus, tabs, lists) with bounding boxes and
//! supports semantic actions (invoke/click, set text, select menu item) without relying only on
//! screenshot pixel coordinates. All COM/UIA calls are Windows-only; pure ranking and
//! formatting helpers are unit-tested cross-platform.

use anyhow::Result;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiElement {
    pub name: String,
    pub control_type: String,
    pub automation_id: String,
    pub window_title: String,
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub is_password: bool,
    pub enabled: bool,
    pub patterns: Vec<String>,
}

impl UiElement {
    pub fn center(&self) -> (i32, i32) {
        (
            self.x.saturating_add(self.width / 2),
            self.y.saturating_add(self.height / 2),
        )
    }

    pub fn summary(&self) -> String {
        let mut extra = String::new();
        if !self.automation_id.is_empty() {
            extra.push_str(&format!(" id={}", self.automation_id));
        }
        if self.is_password {
            extra.push_str(" [password field]");
        }
        if !self.enabled {
            extra.push_str(" [disabled]");
        }
        if !self.patterns.is_empty() {
            extra.push_str(&format!(" patterns={}", self.patterns.join(",")));
        }
        format!(
            "{} \"{}\"{} @({}, {}) {}x{} in \"{}\"",
            self.control_type,
            self.name,
            extra,
            self.x,
            self.y,
            self.width,
            self.height,
            self.window_title
        )
    }
}

/// Maps a UIA control-type id to a concise stable label.
pub fn control_type_name(id: i32) -> &'static str {
    match id {
        50000 => "button",
        50002 => "checkbox",
        50003 => "combobox",
        50004 => "edit",
        50005 => "hyperlink",
        50007 => "list_item",
        50009 => "menu",
        50010 => "menu_bar",
        50011 => "menu_item",
        50013 => "radio_button",
        50015 => "slider",
        50019 => "tab_item",
        50020 => "text",
        50024 => "tree_item",
        50030 => "document",
        50032 => "window",
        50033 => "pane",
        _ => "element",
    }
}

fn patterns_for_control(control_type: &str) -> Vec<String> {
    let mut patterns: Vec<&'static str> = Vec::new();
    match control_type {
        "button" | "hyperlink" | "checkbox" | "radio_button" | "tab_item" => {
            patterns.extend(["invoke", "click"]);
        }
        "menu_item" => patterns.extend(["invoke", "selection_item", "click"]),
        "menu" | "menu_bar" => patterns.extend(["expand_collapse", "click"]),
        "edit" | "combobox" | "document" => patterns.extend(["value", "click"]),
        "list_item" | "tree_item" => patterns.extend(["selection_item", "invoke", "click"]),
        "slider" => patterns.extend(["range_value", "click"]),
        _ => patterns.push("click"),
    }
    patterns.into_iter().map(str::to_string).collect()
}

fn element_match_score(
    element: &UiElement,
    query: &str,
    query_words: &[&str],
    control_type: Option<&str>,
) -> Option<u32> {
    if let Some(filter) = control_type
        && element.control_type != filter
    {
        return None;
    }
    if query.is_empty() || query == "*" {
        return Some(1);
    }
    let name = element.name.to_ascii_lowercase();
    let auto_id = element.automation_id.to_ascii_lowercase();
    let control = element.control_type.as_str();
    if auto_id == query {
        return Some(110);
    }
    if name == query {
        return Some(100);
    }
    if name.starts_with(query) {
        return Some(82);
    }
    if name.contains(query) {
        return Some(68);
    }
    if !auto_id.is_empty() && auto_id.contains(query) {
        return Some(54);
    }
    if query_words.len() > 1 {
        let haystack = format!("{name} {auto_id} {control}");
        if query_words.iter().all(|w| haystack.contains(w)) {
            return Some(58);
        }
    }
    if control == query {
        return Some(40);
    }
    None
}

/// Ranks matching items best-first (stable for equal scores) without cloning `UiElement`.
pub fn rank_ui_elements_by<T>(
    items: &[T],
    get: impl Fn(&T) -> &UiElement,
    query: &str,
    control_type: Option<&str>,
) -> Vec<usize> {
    let norm_filter = control_type
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase().replace(' ', "_"));
    let norm_query = query.trim().to_ascii_lowercase();
    let query_words: Vec<&str> = norm_query
        .split_whitespace()
        .filter(|w| !w.is_empty())
        .collect();
    let mut scored: Vec<(u32, usize)> = items
        .iter()
        .enumerate()
        .filter_map(|(idx, item)| {
            element_match_score(get(item), &norm_query, &query_words, norm_filter.as_deref())
                .map(|score| (score, idx))
        })
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.into_iter().map(|(_, idx)| idx).collect()
}

pub fn format_elements(elements: &[UiElement], limit: usize) -> String {
    if elements.is_empty() {
        return "No matching UI elements found.".to_string();
    }
    let shown = elements.len().min(limit.max(1));
    let mut out = format!("Found {} matching UI element(s):\n", elements.len());
    for (i, el) in elements.iter().take(shown).enumerate() {
        out.push_str(&format!("{}. {}\n", i + 1, el.summary()));
    }
    if elements.len() > shown {
        out.push_str(&format!("... and {} more.\n", elements.len() - shown));
    }
    out
}

#[cfg(target_os = "windows")]
mod windows_impl {
    use super::*;
    use anyhow::{Context, bail};
    use windows::Win32::Foundation::{HWND, POINT};
    use windows::Win32::System::Com::{
        CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx,
        CoUninitialize,
    };
    use windows::Win32::UI::Accessibility::{
        CUIAutomation, IUIAutomation, IUIAutomationCacheRequest, IUIAutomationCondition,
        IUIAutomationElement, IUIAutomationExpandCollapsePattern, IUIAutomationInvokePattern,
        IUIAutomationSelectionItemPattern, IUIAutomationTogglePattern, IUIAutomationValuePattern,
        TreeScope_Children, TreeScope_Descendants, UIA_AutomationIdPropertyId,
        UIA_BoundingRectanglePropertyId, UIA_ButtonControlTypeId, UIA_CheckBoxControlTypeId,
        UIA_ClassNamePropertyId, UIA_ComboBoxControlTypeId, UIA_ControlTypePropertyId,
        UIA_DocumentControlTypeId,
        UIA_EditControlTypeId, UIA_ExpandCollapsePatternId, UIA_HyperlinkControlTypeId,
        UIA_InvokePatternId, UIA_IsEnabledPropertyId, UIA_IsOffscreenPropertyId,
        UIA_IsPasswordPropertyId, UIA_ListItemControlTypeId, UIA_MenuBarControlTypeId,
        UIA_MenuControlTypeId, UIA_MenuItemControlTypeId, UIA_NamePropertyId,
        UIA_ProcessIdPropertyId, UIA_RadioButtonControlTypeId, UIA_SelectionItemPatternId,
        UIA_SliderControlTypeId,
        UIA_TabItemControlTypeId, UIA_TogglePatternId, UIA_TreeItemControlTypeId,
        UIA_ValuePatternId,
    };
    use windows::Win32::System::Variant::VARIANT;
    use windows::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowTextW, GetWindowThreadProcessId,
    };
    use windows::core::BSTR;
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    const UIA_CACHE_TTL: Duration = Duration::from_millis(1500);

    struct UiaCacheEntry {
        hwnd: isize,
        query: String,
        control_type: Option<String>,
        limit: usize,
        elements: Vec<UiElement>,
        at: Instant,
    }

    static UIA_ELEMENT_CACHE: OnceLock<Mutex<Option<UiaCacheEntry>>> = OnceLock::new();

    pub fn invalidate_uia_cache() {
        let cell = UIA_ELEMENT_CACHE.get_or_init(|| Mutex::new(None));
        if let Ok(mut guard) = cell.lock() {
            *guard = None;
        }
    }

    struct Collected {
        element: IUIAutomationElement,
        info: UiElement,
    }

    struct ComGuard {
        should_uninit: bool,
    }

    impl ComGuard {
        fn new() -> Self {
            let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
            Self {
                should_uninit: hr.is_ok(),
            }
        }
    }

    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.should_uninit {
                unsafe { CoUninitialize() };
            }
        }
    }

    struct UiaSession {
        api: IUIAutomation,
        _com: ComGuard,
    }

    impl UiaSession {
        /// Scoped COM + UIA instance kept on the call stack to avoid releasing COM
        /// objects inside Windows FLS/TLS destructors during thread/process shutdown.
        fn open() -> Result<Self> {
            let com = ComGuard::new();
            let api: IUIAutomation =
                unsafe { CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER) }
                    .context("failed to create UI Automation instance")?;
            Ok(Self { api, _com: com })
        }
    }

    fn bstr_to_string(value: windows::core::Result<BSTR>) -> String {
        value
            .ok()
            .and_then(|b| String::try_from(b).ok())
            .unwrap_or_default()
            .trim()
            .to_string()
    }

    fn resolve_window(window_query: Option<&str>) -> Result<(isize, String)> {
        if let Some(query) = window_query.map(str::trim).filter(|q| !q.is_empty()) {
            let windows = crate::desktop_control::list_windows();
            let matched = crate::desktop_control::rank_window(&windows, query)
                .ok_or_else(|| anyhow::anyhow!("no visible window found matching '{query}'"))?;
            return Ok((matched.hwnd, matched.title));
        }
        let fg = unsafe { GetForegroundWindow() };
        if fg.0.is_null() {
            bail!("no foreground window available");
        }
        let mut buf = [0u16; 256];
        let written = unsafe { GetWindowTextW(fg, &mut buf) }.max(0) as usize;
        let title = buf
            .get(..written)
            .map(String::from_utf16_lossy)
            .unwrap_or_default()
            .trim()
            .to_owned();
        Ok((fg.0 as isize, title))
    }

    /// Builds a UIA cache request so each element's name/id/type/rect/state are
    /// fetched in one cross-process call instead of ~7 separate live COM reads.
    fn create_cache_request(api: &IUIAutomation) -> Option<IUIAutomationCacheRequest> {
        let cache = unsafe { api.CreateCacheRequest() }.ok()?;
        for prop in [
            UIA_NamePropertyId,
            UIA_AutomationIdPropertyId,
            UIA_ControlTypePropertyId,
            UIA_ClassNamePropertyId,
            UIA_BoundingRectanglePropertyId,
            UIA_IsOffscreenPropertyId,
            UIA_IsPasswordPropertyId,
            UIA_IsEnabledPropertyId,
            UIA_ProcessIdPropertyId,
        ] {
            if unsafe { cache.AddProperty(prop) }.is_err() {
                return None;
            }
        }
        Some(cache)
    }

    fn collect_root(
        root: &IUIAutomationElement,
        condition: &windows::Win32::UI::Accessibility::IUIAutomationCondition,
        cache: Option<&IUIAutomationCacheRequest>,
        window_title: &str,
        max: usize,
    ) -> Result<Vec<Collected>> {
        let mut cached = cache.is_some();
        let array = if let Some(cache_request) = cache {
            match unsafe { root.FindAllBuildCache(TreeScope_Descendants, condition, cache_request) }
            {
                Ok(array) => array,
                Err(_) => {
                    cached = false;
                    unsafe { root.FindAll(TreeScope_Descendants, condition) }
                        .context("UI Automation FindAll failed")?
                }
            }
        } else {
            unsafe { root.FindAll(TreeScope_Descendants, condition) }
                .context("UI Automation FindAll failed")?
        };
        let length = unsafe { array.Length() }.context("UI Automation Length failed")?;
        let mut out = Vec::new();
        for i in 0..length {
            if out.len() >= max {
                break;
            }
            let Ok(el) = (unsafe { array.GetElement(i) }) else {
                continue;
            };
            let offscreen = unsafe {
                if cached {
                    el.CachedIsOffscreen()
                        .or_else(|_| el.CurrentIsOffscreen())
                } else {
                    el.CurrentIsOffscreen()
                }
            }
            .map(|b| b.as_bool())
            .unwrap_or(true);
            if offscreen {
                continue;
            }
            let name = bstr_to_string(unsafe {
                if cached {
                    el.CachedName().or_else(|_| el.CurrentName())
                } else {
                    el.CurrentName()
                }
            });
            let automation_id = bstr_to_string(unsafe {
                if cached {
                    el.CachedAutomationId()
                        .or_else(|_| el.CurrentAutomationId())
                } else {
                    el.CurrentAutomationId()
                }
            });
            let ctrl_id = unsafe {
                if cached {
                    el.CachedControlType()
                        .or_else(|_| el.CurrentControlType())
                } else {
                    el.CurrentControlType()
                }
            }
            .map(|c| c.0)
            .unwrap_or(0);
            let control_type = control_type_name(ctrl_id);
            if name.is_empty() && automation_id.is_empty() {
                continue;
            }
            if control_type == "text"
                && automation_id.is_empty()
                && name.chars().count() > 120
            {
                // Skip long static document text; keep concise labels/controls.
                continue;
            }
            let rect = unsafe {
                if cached {
                    el.CachedBoundingRectangle()
                        .or_else(|_| el.CurrentBoundingRectangle())
                } else {
                    el.CurrentBoundingRectangle()
                }
            }
            .unwrap_or_default();
            let width = rect.right.saturating_sub(rect.left);
            let height = rect.bottom.saturating_sub(rect.top);
            if width <= 0 || height <= 0 {
                continue;
            }
            let is_password = unsafe {
                if cached {
                    el.CachedIsPassword().or_else(|_| el.CurrentIsPassword())
                } else {
                    el.CurrentIsPassword()
                }
            }
            .map(|b| b.as_bool())
            .unwrap_or(false);
            let enabled = unsafe {
                if cached {
                    el.CachedIsEnabled().or_else(|_| el.CurrentIsEnabled())
                } else {
                    el.CurrentIsEnabled()
                }
            }
            .map(|b| b.as_bool())
            .unwrap_or(true);
            let info = UiElement {
                name,
                control_type: control_type.to_string(),
                automation_id,
                window_title: if window_title.is_empty() {
                    String::new()
                } else {
                    window_title.to_string()
                },
                x: rect.left,
                y: rect.top,
                width,
                height,
                is_password,
                enabled,
                patterns: Vec::new(),
            };
            out.push(Collected {
                element: el,
                info,
            });
        }
        Ok(out)
    }

    fn populate_patterns(info: &mut UiElement) {
        if info.patterns.is_empty() {
            info.patterns = patterns_for_control(&info.control_type);
        }
    }

    fn create_interactive_condition(api: &IUIAutomation) -> Option<IUIAutomationCondition> {
        let control_types = [
            UIA_ButtonControlTypeId,
            UIA_EditControlTypeId,
            UIA_MenuItemControlTypeId,
            UIA_MenuControlTypeId,
            UIA_HyperlinkControlTypeId,
            UIA_TabItemControlTypeId,
            UIA_ListItemControlTypeId,
            UIA_CheckBoxControlTypeId,
            UIA_RadioButtonControlTypeId,
            UIA_ComboBoxControlTypeId,
            UIA_SliderControlTypeId,
            UIA_TreeItemControlTypeId,
            UIA_DocumentControlTypeId,
        ];
        let mut iter = control_types.into_iter();
        let first_id = iter.next()?;
        let mut combined = unsafe {
            api.CreatePropertyCondition(UIA_ControlTypePropertyId, &VARIANT::from(first_id.0))
        }
        .ok()?;
        for id in iter {
            let next = unsafe {
                api.CreatePropertyCondition(UIA_ControlTypePropertyId, &VARIANT::from(id.0))
            }
            .ok()?;
            combined = unsafe { api.CreateOrCondition(&combined, &next) }.ok()?;
        }
        Some(combined)
    }

    fn window_process_id(hwnd: isize) -> Option<u32> {
        let mut pid: u32 = 0;
        let tid = unsafe {
            GetWindowThreadProcessId(HWND(hwnd as *mut core::ffi::c_void), Some(&raw mut pid))
        };
        (tid != 0 && pid != 0).then_some(pid)
    }

    fn collect(
        session: &UiaSession,
        hwnd: Option<isize>,
        window_title: &str,
        max: usize,
        filter_pid: Option<u32>,
    ) -> Result<Vec<Collected>> {
        let api = &session.api;
        let cache = create_cache_request(api);
        let collected = match hwnd {
            Some(raw) => {
                let root = unsafe { api.ElementFromHandle(HWND(raw as *mut core::ffi::c_void)) }
                    .context("failed to access target window through UI Automation")?;
                if let Some(interactive) = create_interactive_condition(api) {
                    let fast = collect_root(&root, &interactive, cache.as_ref(), window_title, max);
                    if let Ok(items) = fast
                        && !items.is_empty()
                    {
                        items
                    } else {
                        let condition = unsafe { api.CreateTrueCondition() }
                            .context("failed to create UI Automation condition")?;
                        collect_root(&root, &condition, cache.as_ref(), window_title, max)?
                    }
                } else {
                    let condition = unsafe { api.CreateTrueCondition() }
                        .context("failed to create UI Automation condition")?;
                    collect_root(&root, &condition, cache.as_ref(), window_title, max)?
                }
            }
            None => {
                // Only inspect top-level popup/menu/dialog children of the desktop root
                // to avoid hanging for tens of seconds on full-desktop descendant scans.
                let root = unsafe { api.GetRootElement() }
                    .context("failed to access desktop root through UI Automation")?;
                let true_cond = unsafe { api.CreateTrueCondition() }
                    .context("failed to create UI Automation condition")?;
                let desktop_cache = create_cache_request(api);
                let children = if let Some(dc) = desktop_cache.as_ref() {
                    unsafe { root.FindAllBuildCache(TreeScope_Children, &true_cond, dc) }
                        .or_else(|_| unsafe { root.FindAll(TreeScope_Children, &true_cond) })
                } else {
                    unsafe { root.FindAll(TreeScope_Children, &true_cond) }
                }
                .context("UI Automation desktop children FindAll failed")?;
                let len = unsafe { children.Length() }.unwrap_or(0);
                let mut out = Vec::new();
                for i in 0..len {
                    if out.len() >= max {
                        break;
                    }
                    let Ok(child) = (unsafe { children.GetElement(i) }) else {
                        continue;
                    };
                    if let Some(expected_pid) = filter_pid {
                        let child_pid = unsafe {
                            child
                                .CachedProcessId()
                                .or_else(|_| child.CurrentProcessId())
                        }
                        .ok()
                        .and_then(|p| u32::try_from(p).ok());
                        if child_pid != Some(expected_pid) {
                            continue;
                        }
                    }
                    let ctrl_id = unsafe {
                        child
                            .CachedControlType()
                            .or_else(|_| child.CurrentControlType())
                    }
                    .map(|c| c.0)
                    .unwrap_or(0);
                    let cls = bstr_to_string(unsafe {
                        child.CachedClassName().or_else(|_| child.CurrentClassName())
                    });
                    let is_popup_or_menu = ctrl_id == UIA_MenuControlTypeId.0
                        || ctrl_id == UIA_MenuBarControlTypeId.0
                        || cls == "#32768"
                        || cls.contains("Popup")
                        || cls.contains("Menu")
                        || cls.contains("DropDown");
                    if !is_popup_or_menu {
                        continue;
                    }
                    if let Ok(mut sub) = collect_root(
                        &child,
                        &true_cond,
                        cache.as_ref(),
                        window_title,
                        max.saturating_sub(out.len()),
                    ) {
                        out.append(&mut sub);
                    }
                }
                out
            }
        };
        Ok(collected)
    }

    fn collect_for_window(
        session: &UiaSession,
        window_query: Option<&str>,
        max: usize,
    ) -> Result<(isize, Vec<Collected>)> {
        let (hwnd, title) = resolve_window(window_query)?;
        let collected = collect(session, Some(hwnd), &title, max, None)?;
        Ok((hwnd, collected))
    }

    fn filtered_infos(
        collected: &[Collected],
        query: &str,
        control_type: Option<&str>,
        limit: usize,
    ) -> Vec<UiElement> {
        rank_ui_elements_by(collected, |c| &c.info, query, control_type)
            .into_iter()
            .take(limit)
            .filter_map(|idx| collected.get(idx))
            .map(|c| {
                let mut info = c.info.clone();
                populate_patterns(&mut info);
                info
            })
            .collect()
    }

    pub fn find_elements(
        window_query: Option<&str>,
        query: &str,
        control_type: Option<&str>,
        limit: usize,
    ) -> Result<Vec<UiElement>> {
        let limit = limit.clamp(1, 80);
        let (target_hwnd, _title) = resolve_window(window_query)?;
        let cell = UIA_ELEMENT_CACHE.get_or_init(|| Mutex::new(None));
        if let Ok(guard) = cell.lock()
            && let Some(entry) = guard.as_ref()
            && entry.at.elapsed() < UIA_CACHE_TTL
            && entry.hwnd == target_hwnd
            && entry.query == query
            && entry.control_type.as_deref() == control_type
            && entry.limit == limit
        {
            return Ok(entry.elements.clone());
        }
        let session = UiaSession::open()?;
        let (hwnd, batch) = collect_for_window(&session, window_query, 1800)?;
        let mut matches = filtered_infos(&batch, query, control_type, limit);
        if matches.is_empty() && window_query.is_none() {
            // Menus/popups can live under the desktop root rather than the focused window.
            if let Some(pid) = window_process_id(hwnd)
                && let Ok(all) = collect(&session, None, "desktop", 2500, Some(pid))
            {
                matches = filtered_infos(&all, query, control_type, limit);
            }
        }
        if let Ok(mut guard) = cell.lock() {
            *guard = Some(UiaCacheEntry {
                hwnd,
                query: query.to_owned(),
                control_type: control_type.map(str::to_owned),
                limit,
                elements: matches.clone(),
                at: Instant::now(),
            });
        }
        Ok(matches)
    }

    pub fn foreground_interactive_elements(limit: usize) -> Vec<UiElement> {
        find_elements(None, "*", None, limit).unwrap_or_default()
    }

    fn perform_click(element: &IUIAutomationElement, info: &UiElement) -> Result<String> {
        unsafe {
            if let Ok(invoke) =
                element.GetCurrentPatternAs::<IUIAutomationInvokePattern>(UIA_InvokePatternId)
                && invoke.Invoke().is_ok()
            {
                return Ok(format!("Invoked {}", info.summary()));
            }
            if let Ok(selection) = element
                .GetCurrentPatternAs::<IUIAutomationSelectionItemPattern>(
                    UIA_SelectionItemPatternId,
                )
                && selection.Select().is_ok()
            {
                return Ok(format!("Selected {}", info.summary()));
            }
            if let Ok(toggle) =
                element.GetCurrentPatternAs::<IUIAutomationTogglePattern>(UIA_TogglePatternId)
                && toggle.Toggle().is_ok()
            {
                return Ok(format!("Toggled {}", info.summary()));
            }
            if let Ok(expand) = element
                .GetCurrentPatternAs::<IUIAutomationExpandCollapsePattern>(
                    UIA_ExpandCollapsePatternId,
                )
                && expand.Expand().is_ok()
            {
                return Ok(format!("Expanded {}", info.summary()));
            }
        }
        let (cx, cy) = info.center();
        crate::desktop_control::mouse_click(Some(cx), Some(cy), "left", false)?;
        Ok(format!("Clicked {} at ({cx}, {cy})", info.summary()))
    }

    /// Attempts to activate the UI element at screen coordinates `(x, y)` purely via
    /// UI Automation patterns (Invoke / Select / Toggle / Expand) without moving the
    /// user's physical mouse cursor. Returns `Ok(true)` if activated cursor-free.
    pub fn click_at_point_cursor_free(x: i32, y: i32) -> Result<bool> {
        let session = UiaSession::open()?;
        let element = match unsafe { session.api.ElementFromPoint(POINT { x, y }) } {
            Ok(el) => el,
            Err(_) => return Ok(false),
        };
        unsafe {
            if let Ok(invoke) =
                element.GetCurrentPatternAs::<IUIAutomationInvokePattern>(UIA_InvokePatternId)
                && invoke.Invoke().is_ok()
            {
                return Ok(true);
            }
            if let Ok(selection) = element
                .GetCurrentPatternAs::<IUIAutomationSelectionItemPattern>(
                    UIA_SelectionItemPatternId,
                )
                && selection.Select().is_ok()
            {
                return Ok(true);
            }
            if let Ok(toggle) =
                element.GetCurrentPatternAs::<IUIAutomationTogglePattern>(UIA_TogglePatternId)
                && toggle.Toggle().is_ok()
            {
                return Ok(true);
            }
            if let Ok(expand) = element
                .GetCurrentPatternAs::<IUIAutomationExpandCollapsePattern>(
                    UIA_ExpandCollapsePatternId,
                )
                && expand.Expand().is_ok()
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn locate(
        session: &UiaSession,
        window_query: Option<&str>,
        query: &str,
        control_type: Option<&str>,
    ) -> Result<(Option<isize>, Vec<Collected>, usize)> {
        let (hwnd, batch) = collect_for_window(session, window_query, 1800)?;
        if let Some(idx) =
            rank_ui_elements_by(&batch, |c| &c.info, query, control_type)
                .first()
                .copied()
        {
            return Ok((Some(hwnd), batch, idx));
        }
        if window_query.is_none()
            && let Some(pid) = window_process_id(hwnd)
            && let Ok(all) = collect(session, None, "desktop", 2500, Some(pid))
            && let Some(idx) = rank_ui_elements_by(&all, |c| &c.info, query, control_type)
                .first()
                .copied()
        {
            return Ok((None, all, idx));
        }
        bail!(
            "no UI element matched '{}'{}",
            query,
            control_type.map(|t| format!(" of type {t}")).unwrap_or_default()
        )
    }

    pub fn click_element(
        window_query: Option<&str>,
        query: &str,
        control_type: Option<&str>,
    ) -> Result<String> {
        let session = UiaSession::open()?;
        let (_hwnd, mut batch, idx) = locate(&session, window_query, query, control_type)?;
        let Some(target) = batch.get_mut(idx) else {
            bail!("no UI element matched '{query}'");
        };
        populate_patterns(&mut target.info);
        if target.info.is_password {
            // Clicking a password field is permissible for focus, but never expose its value.
            tracing::info!("clicking password field by UI Automation query");
        }
        perform_click(&target.element, &target.info)
    }

    pub fn set_element_text(
        window_query: Option<&str>,
        query: &str,
        control_type: Option<&str>,
        text: &str,
    ) -> Result<String> {
        let session = UiaSession::open()?;
        let (hwnd, mut batch, idx) = if control_type.is_some() {
            locate(&session, window_query, query, control_type)?
        } else {
            // Collect once and prefer editable controls (edit/combobox/document) in memory
            // so a "Search" button never steals focus from the "Search" input box.
            let (hwnd, batch) = collect_for_window(&session, window_query, 1800)?;
            let best_idx = ["edit", "combobox", "document"]
                .into_iter()
                .find_map(|ct| {
                    rank_ui_elements_by(&batch, |c| &c.info, query, Some(ct))
                        .first()
                        .copied()
                })
                .or_else(|| {
                    rank_ui_elements_by(&batch, |c| &c.info, query, None)
                        .first()
                        .copied()
                });
            if let Some(i) = best_idx {
                (Some(hwnd), batch, i)
            } else if window_query.is_none() {
                locate(&session, None, query, None)?
            } else {
                bail!("no UI element matched '{query}'")
            }
        };
        let Some(target) = batch.get_mut(idx) else {
            bail!("no UI element matched '{query}'");
        };
        populate_patterns(&mut target.info);
        if target.info.is_password {
            bail!(
                "refusing to write into password/sensitive field '{}'",
                target.info.name
            );
        }
        let char_count = text.chars().count();
        let value = BSTR::from(text);
        unsafe {
            if let Ok(pattern) = target
                .element
                .GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
                && pattern.SetValue(&value).is_ok()
            {
                return Ok(format!(
                    "Set text of {} ({} characters).",
                    target.info.summary(),
                    char_count
                ));
            }
        }
        // Fallback for legacy edit controls without ValuePattern: ensure the target window
        // is foregrounded first so Ctrl+A / Backspace / typing never hits another app.
        if let Some(target_hwnd) = hwnd {
            crate::desktop_control::focus_hwnd(target_hwnd);
            std::thread::sleep(Duration::from_millis(30));
        }
        let (cx, cy) = target.info.center();
        crate::desktop_control::mouse_click(Some(cx), Some(cy), "left", false)?;
        std::thread::sleep(Duration::from_millis(20));
        if focused_element_is_password()? {
            bail!("Refusing to type into a password/sensitive field after focus.");
        }
        crate::desktop_control::keyboard_press("Ctrl+A")?;
        crate::desktop_control::keyboard_press("Backspace")?;
        crate::desktop_control::keyboard_type(text)?;
        Ok(format!(
            "Focused {} and typed {} characters.",
            target.info.summary(),
            char_count
        ))
    }

    pub fn select_menu_item(window_query: Option<&str>, query: &str) -> Result<String> {
        let session = UiaSession::open()?;
        // Single initial window scan covering both menu_item and menu controls.
        let (hwnd, mut batch) = collect_for_window(&session, window_query, 1800)?;
        let ranked = rank_ui_elements_by(&batch, |c| &c.info, query, None);
        if let Some(idx) = ranked.iter().copied().find(|&i| {
            batch
                .get(i)
                .is_some_and(|c| c.info.control_type == "menu_item")
        }) && let Some(target) = batch.get_mut(idx)
        {
            populate_patterns(&mut target.info);
            return perform_click(&target.element, &target.info);
        }
        if let Some(menu_idx) = ranked.iter().copied().find(|&i| {
            batch.get(i).is_some_and(|c| c.info.control_type == "menu")
        }) && let Some(target) = batch.get_mut(menu_idx)
        {
            populate_patterns(&mut target.info);
            let menu_result = perform_click(&target.element, &target.info)?;
            std::thread::sleep(Duration::from_millis(100));
            if let Ok((_, mut again, idx2)) =
                locate(&session, window_query, query, Some("menu_item"))
                && let Some(item) = again.get_mut(idx2)
            {
                populate_patterns(&mut item.info);
                return perform_click(&item.element, &item.info);
            }
            // Do not click the same menu a second time (which would collapse it).
            return Ok(menu_result);
        }
        if let Some(pid) = window_process_id(hwnd)
            && let Ok(mut popups) = collect(&session, None, "Desktop", 600, Some(pid))
        {
            let popup_ranked = rank_ui_elements_by(&popups, |c| &c.info, query, Some("menu_item"));
            if let Some(&pidx) = popup_ranked.first()
                && let Some(item) = popups.get_mut(pidx)
            {
                populate_patterns(&mut item.info);
                return perform_click(&item.element, &item.info);
            }
        }
        bail!("no menu item matched '{query}'")
    }

    pub fn focused_element_is_password() -> Result<bool> {
        let session = UiaSession::open()?;
        let focused = unsafe { session.api.GetFocusedElement() }
            .context("failed to query focused UI Automation element")?;
        unsafe { focused.CurrentIsPassword() }
            .map(|b| b.as_bool())
            .context("failed to read focused element IsPassword state")
    }
}

#[cfg(not(target_os = "windows"))]
mod windows_impl {
    use super::*;
    use anyhow::bail;

    pub fn invalidate_uia_cache() {}

    pub fn foreground_interactive_elements(_limit: usize) -> Vec<UiElement> {
        Vec::new()
    }

    pub fn find_elements(
        _window_query: Option<&str>,
        _query: &str,
        _control_type: Option<&str>,
        _limit: usize,
    ) -> Result<Vec<UiElement>> {
        bail!("UI Automation is only supported on Windows")
    }
    pub fn click_element(
        _window_query: Option<&str>,
        _query: &str,
        _control_type: Option<&str>,
    ) -> Result<String> {
        bail!("UI Automation is only supported on Windows")
    }
    pub fn set_element_text(
        _window_query: Option<&str>,
        _query: &str,
        _control_type: Option<&str>,
        _text: &str,
    ) -> Result<String> {
        bail!("UI Automation is only supported on Windows")
    }
    pub fn select_menu_item(_window_query: Option<&str>, _query: &str) -> Result<String> {
        bail!("UI Automation is only supported on Windows")
    }
    pub fn focused_element_is_password() -> Result<bool> {
        bail!("UI Automation is only supported on Windows")
    }
    pub fn click_at_point_cursor_free(_x: i32, _y: i32) -> Result<bool> {
        Ok(false)
    }
}

pub use windows_impl::{
    click_at_point_cursor_free, click_element, find_elements, focused_element_is_password,
    foreground_interactive_elements, invalidate_uia_cache, select_menu_item, set_element_text,
};
