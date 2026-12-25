#![allow(dead_code, clippy::indexing_slicing)]

//! Windows UI Automation helpers for structured desktop control.
//!
//! Exposes named controls (buttons, edit fields, menus, tabs, lists) with bounding boxes and
//! supports semantic actions (invoke/click, set text, select menu item) without relying only on
//! screenshot pixel coordinates. All COM/UIA calls are Windows-only; pure ranking and
//! formatting helpers are unit-tested cross-platform.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::time::Duration;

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
        (self.x + self.width / 2, self.y + self.height / 2)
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
    let control = element.control_type.to_ascii_lowercase();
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

/// Ranks matching elements best-first (stable for equal scores). Pure and testable.
pub fn rank_ui_elements(
    elements: &[UiElement],
    query: &str,
    control_type: Option<&str>,
) -> Vec<usize> {
    rank_ui_elements_by(elements, |el| el, query, control_type)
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
    use windows::Win32::Foundation::HWND;
    use windows::Win32::System::Com::{
        CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx,
        CoUninitialize,
    };
    use windows::Win32::UI::Accessibility::{
        CUIAutomation, IUIAutomation, IUIAutomationElement, IUIAutomationExpandCollapsePattern,
        IUIAutomationInvokePattern, IUIAutomationSelectionItemPattern, IUIAutomationValuePattern,
        TreeScope_Children, TreeScope_Descendants, UIA_ExpandCollapsePatternId,
        UIA_InvokePatternId, UIA_MenuBarControlTypeId, UIA_MenuControlTypeId,
        UIA_SelectionItemPatternId, UIA_ValuePatternId,
    };
    use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;
    use windows::core::BSTR;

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

    fn init_com() -> ComGuard {
        ComGuard::new()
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
        let windows = crate::desktop_control::list_windows();
        if let Some(query) = window_query.map(str::trim).filter(|q| !q.is_empty()) {
            let matched = crate::desktop_control::rank_window(&windows, query)
                .ok_or_else(|| anyhow::anyhow!("no visible window found matching '{query}'"))?;
            return Ok((matched.hwnd, matched.title));
        }
        let fg = unsafe { GetForegroundWindow() };
        let fg_raw = fg.0 as isize;
        if fg.0.is_null() {
            bail!("no foreground window available");
        }
        let title = windows
            .iter()
            .find(|w| w.hwnd == fg_raw)
            .map(|w| w.title.clone())
            .unwrap_or_default();
        Ok((fg_raw, title))
    }

    fn collect_root(
        root: &IUIAutomationElement,
        condition: &windows::Win32::UI::Accessibility::IUIAutomationCondition,
        window_title: &str,
        max: usize,
    ) -> Result<Vec<Collected>> {
        let array = unsafe { root.FindAll(TreeScope_Descendants, condition) }
            .context("UI Automation FindAll failed")?;
        let length = unsafe { array.Length() }.context("UI Automation Length failed")?;
        let mut out = Vec::new();
        for i in 0..length {
            if out.len() >= max {
                break;
            }
            let Ok(el) = (unsafe { array.GetElement(i) }) else {
                continue;
            };
            let offscreen = unsafe { el.CurrentIsOffscreen() }
                .map(|b| b.as_bool())
                .unwrap_or(true);
            if offscreen {
                continue;
            }
            let name = bstr_to_string(unsafe { el.CurrentName() });
            let automation_id = bstr_to_string(unsafe { el.CurrentAutomationId() });
            let ctrl_id = unsafe { el.CurrentControlType() }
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
            let rect = unsafe { el.CurrentBoundingRectangle() }.unwrap_or_default();
            let width = rect.right - rect.left;
            let height = rect.bottom - rect.top;
            if width <= 0 || height <= 0 {
                continue;
            }
            let is_password = unsafe { el.CurrentIsPassword() }
                .map(|b| b.as_bool())
                .unwrap_or(false);
            let enabled = unsafe { el.CurrentIsEnabled() }
                .map(|b| b.as_bool())
                .unwrap_or(true);
            let info = UiElement {
                name,
                control_type: control_type.to_string(),
                automation_id,
                window_title: window_title.to_string(),
                x: rect.left,
                y: rect.top,
                width,
                height,
                is_password,
                enabled,
                patterns: patterns_for_control(control_type),
            };
            out.push(Collected {
                element: el,
                info,
            });
        }
        Ok(out)
    }

    struct CollectedBatch {
        collected: Vec<Collected>,
        _api: IUIAutomation,
        _com: ComGuard,
    }

    fn collect(
        hwnd: Option<isize>,
        window_title: &str,
        max: usize,
    ) -> Result<CollectedBatch> {
        let com = init_com();
        let api: IUIAutomation =
            unsafe { CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER) }
                .context("failed to create UI Automation instance")?;
        let collected = match hwnd {
            Some(raw) => {
                let root = unsafe { api.ElementFromHandle(HWND(raw as *mut core::ffi::c_void)) }
                    .context("failed to access target window through UI Automation")?;
                let condition = unsafe { api.CreateTrueCondition() }
                    .context("failed to create UI Automation condition")?;
                collect_root(&root, &condition, window_title, max)?
            }
            None => {
                // Only inspect top-level popup/menu/dialog children of the desktop root
                // to avoid hanging for tens of seconds on full-desktop descendant scans.
                let root = unsafe { api.GetRootElement() }
                    .context("failed to access desktop root through UI Automation")?;
                let true_cond = unsafe { api.CreateTrueCondition() }
                    .context("failed to create UI Automation condition")?;
                let children = unsafe { root.FindAll(TreeScope_Children, &true_cond) }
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
                    let ctrl_id = unsafe { child.CurrentControlType() }
                        .map(|c| c.0)
                        .unwrap_or(0);
                    let cls = bstr_to_string(unsafe { child.CurrentClassName() });
                    let is_popup_or_menu = ctrl_id == UIA_MenuControlTypeId.0
                        || ctrl_id == UIA_MenuBarControlTypeId.0
                        || cls == "#32768"
                        || cls.contains("Popup")
                        || cls.contains("Menu")
                        || cls.contains("DropDown");
                    if !is_popup_or_menu {
                        continue;
                    }
                    if let Ok(mut sub) = collect_root(&child, &true_cond, window_title, max - out.len()) {
                        out.append(&mut sub);
                    }
                }
                out
            }
        };
        Ok(CollectedBatch {
            collected,
            _api: api,
            _com: com,
        })
    }

    fn collect_for_window(window_query: Option<&str>, max: usize) -> Result<CollectedBatch> {
        let (hwnd, title) = resolve_window(window_query)?;
        collect(Some(hwnd), &title, max)
    }

    fn filtered<'a>(
        collected: &'a [Collected],
        query: &str,
        control_type: Option<&str>,
        limit: usize,
    ) -> Vec<&'a Collected> {
        rank_ui_elements_by(collected, |c| &c.info, query, control_type)
            .into_iter()
            .take(limit)
            .map(|idx| &collected[idx])
            .collect()
    }

    pub fn find_elements(
        window_query: Option<&str>,
        query: &str,
        control_type: Option<&str>,
        limit: usize,
    ) -> Result<Vec<UiElement>> {
        let limit = limit.clamp(1, 80);
        let batch = collect_for_window(window_query, 1800)?;
        let mut matches: Vec<UiElement> = filtered(&batch.collected, query, control_type, limit)
            .into_iter()
            .map(|c| c.info.clone())
            .collect();
        if matches.is_empty() && window_query.is_none() {
            // Menus/popups can live under the desktop root rather than the focused window.
            if let Ok(all) = collect(None, "desktop", 2500) {
                matches = filtered(&all.collected, query, control_type, limit)
                    .into_iter()
                    .map(|c| c.info.clone())
                    .collect();
            }
        }
        Ok(matches)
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

    fn locate(
        window_query: Option<&str>,
        query: &str,
        control_type: Option<&str>,
    ) -> Result<(CollectedBatch, usize)> {
        let batch = collect_for_window(window_query, 1800)?;
        if let Some(idx) =
            rank_ui_elements_by(&batch.collected, |c| &c.info, query, control_type)
                .first()
                .copied()
        {
            return Ok((batch, idx));
        }
        if window_query.is_none()
            && let Ok(all) = collect(None, "desktop", 2500)
            && let Some(idx) = rank_ui_elements_by(&all.collected, |c| &c.info, query, control_type)
                .first()
                .copied()
        {
            return Ok((all, idx));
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
        let (batch, idx) = locate(window_query, query, control_type)?;
        let target = &batch.collected[idx];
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
        let (batch, idx) = locate(window_query, query, control_type.or(Some("edit")))?;
        let target = &batch.collected[idx];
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
        // Fallback for legacy edit controls without ValuePattern: focus + select all + type.
        let (cx, cy) = target.info.center();
        crate::desktop_control::mouse_click(Some(cx), Some(cy), "left", false)?;
        std::thread::sleep(Duration::from_millis(60));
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
        if let Ok((batch, idx)) = locate(window_query, query, Some("menu_item")) {
            let target = &batch.collected[idx];
            return perform_click(&target.element, &target.info);
        }
        // Try a matching menu/menu_bar first, expand it, then select the item.
        if let Ok((batch, idx)) = locate(window_query, query, Some("menu")) {
            let target = &batch.collected[idx];
            let _ = perform_click(&target.element, &target.info);
            std::thread::sleep(Duration::from_millis(180));
            if let Ok((again, idx2)) = locate(window_query, query, Some("menu_item")) {
                let target = &again.collected[idx2];
                return perform_click(&target.element, &target.info);
            }
        }
        // Last resort: query might name the parent menu; collect menu items and click best.
        let batch = collect_for_window(window_query, 1800)?;
        if let Some(idx) = rank_ui_elements_by(&batch.collected, |c| &c.info, query, None)
            .into_iter()
            .find(|&i| {
                let ct = batch.collected[i].info.control_type.as_str();
                ct == "menu_item" || ct == "menu"
            })
        {
            let target = &batch.collected[idx];
            return perform_click(&target.element, &target.info);
        }
        bail!("no menu item matched '{query}'")
    }

    pub fn focused_element_is_password() -> bool {
        let _com = init_com();
        let Ok(api) = (unsafe { CoCreateInstance::<_, IUIAutomation>(&CUIAutomation, None, CLSCTX_INPROC_SERVER) }) else {
            return false;
        };
        let Ok(focused) = (unsafe { api.GetFocusedElement() }) else {
            return false;
        };
        unsafe { focused.CurrentIsPassword() }
            .map(|b| b.as_bool())
            .unwrap_or(false)
    }
}

#[cfg(not(target_os = "windows"))]
mod windows_impl {
    use super::*;
    use anyhow::bail;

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
    pub fn focused_element_is_password() -> bool {
        false
    }
}

pub use windows_impl::{
    click_element, find_elements, focused_element_is_password, select_menu_item, set_element_text,
};
