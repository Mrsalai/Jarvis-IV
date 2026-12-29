//! Native Windows system tray icon and context menu for J.A.R.V.I.S.

use crossbeam_channel::Receiver;

#[cfg(target_os = "windows")]
use std::sync::Arc;
#[cfg(target_os = "windows")]
use std::sync::atomic::{AtomicIsize, Ordering};
#[cfg(target_os = "windows")]
use std::thread::JoinHandle;

/// Events emitted by the system tray icon and popup menu.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrayEvent {
    OpenControlCenter,
    OpenSettings,
    OpenSetupWizard,
    ToggleHud,
    ListenNow,
    ToggleMute,
    ToggleLaunchOnStartup,
    ToggleEmergencyStop,
    HotkeySummon,
    HotkeyInterrupt,
    Warning(String),
    Quit,
}

/// Handle owning the background system tray thread.
pub struct TrayHandle {
    rx: Receiver<TrayEvent>,
    #[cfg(target_os = "windows")]
    hwnd: Arc<AtomicIsize>,
    #[cfg(target_os = "windows")]
    thread: Option<JoinHandle<()>>,
}

impl TrayHandle {
    /// Spawns the system tray icon on a dedicated Win32 message-loop thread.
    pub fn spawn() -> Self {
        let (tx, rx) = crossbeam_channel::unbounded();
        #[cfg(target_os = "windows")]
        {
            let hwnd = Arc::new(AtomicIsize::new(0));
            let hwnd_bg = Arc::clone(&hwnd);
            let thread = std::thread::Builder::new()
                .name("jarvis-tray".to_owned())
                .spawn(move || win32_tray::run(tx, hwnd_bg))
                .ok();
            Self { rx, hwnd, thread }
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = tx;
            Self { rx }
        }
    }

    /// Drains all queued tray events without blocking.
    pub fn drain_events(&self) -> Vec<TrayEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.rx.try_recv() {
            out.push(ev);
        }
        out
    }

    /// Removes the tray icon and stops the background message-loop thread.
    pub fn shutdown(&mut self) {
        #[cfg(target_os = "windows")]
        {
            let raw = self.hwnd.swap(-1, Ordering::SeqCst);
            if raw != 0 && raw != -1 {
                // SAFETY: `raw` is a valid HWND created by this handle's tray thread until destroyed.
                unsafe {
                    windows_sys::Win32::UI::WindowsAndMessaging::PostMessageW(
                        raw as _,
                        win32_tray::WM_TRAY_SHUTDOWN,
                        0,
                        0,
                    );
                }
            }
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for TrayHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(target_os = "windows")]
mod win32_tray {
    use std::cell::RefCell;
    use std::ptr;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicIsize, Ordering};

    use crossbeam_channel::Sender;
    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, WPARAM};
    use windows_sys::Win32::Graphics::Gdi::{CreateBitmap, DeleteObject};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        MOD_ALT, MOD_NOREPEAT, MOD_SHIFT, RegisterHotKey, UnregisterHotKey,
    };
    use windows_sys::Win32::UI::Shell::{
        NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NOTIFYICONDATAW, Shell_NotifyIconW,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        AppendMenuW, CreateIconIndirect, CreatePopupMenu, CreateWindowExW, DefWindowProcW,
        DestroyIcon, DestroyMenu, DestroyWindow, DispatchMessageW, GetCursorPos, GetMessageW,
        GetSystemMetrics, HICON, ICONINFO, IDI_APPLICATION, IsWindow, LoadIconW, MF_CHECKED,
        MF_SEPARATOR, MF_STRING, MF_UNCHECKED, MSG, PostMessageW, PostQuitMessage,
        RegisterClassW, RegisterWindowMessageW, SM_CXSMICON, SM_CYSMICON, SetForegroundWindow,
        TPM_BOTTOMALIGN, TPM_LEFTALIGN, TPM_NONOTIFY, TPM_RETURNCMD, TPM_RIGHTBUTTON,
        TrackPopupMenu, TranslateMessage, WM_APP, WM_CLOSE, WM_CONTEXTMENU, WM_DESTROY,
        WM_HOTKEY, WM_LBUTTONUP, WM_NULL, WM_RBUTTONUP, WNDCLASSW,
    };

    use super::TrayEvent;

    const WM_TRAYICON: u32 = WM_APP + 42;
    pub(super) const WM_TRAY_SHUTDOWN: u32 = WM_APP + 43;
    const TRAY_ICON_ID: u32 = 1;
    const HOTKEY_SUMMON_ID: i32 = 1;
    const HOTKEY_INTERRUPT_ID: i32 = 2;

    const CMD_OPEN_GUI: usize = 1001;
    const CMD_OPEN_SETTINGS: usize = 1002;
    const CMD_SETUP_WIZARD: usize = 1003;
    const CMD_TOGGLE_HUD: usize = 1004;
    const CMD_LISTEN_NOW: usize = 1005;
    const CMD_TOGGLE_MUTE: usize = 1006;
    const CMD_EMERGENCY_STOP: usize = 1007;
    const CMD_QUIT: usize = 1008;
    const CMD_TOGGLE_STARTUP: usize = 1009;
    const CMD_INTERRUPT: usize = 1011;

    struct TrayContext {
        tx: Sender<TrayEvent>,
        nid: NOTIFYICONDATAW,
        custom_icon: HICON,
        taskbar_created_msg: u32,
    }

    thread_local! {
        static TRAY_CTX: RefCell<Option<TrayContext>> = const { RefCell::new(None) };
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn create_reactor_icon() -> HICON {
        // Premultiplied BGRA cyan glowing Arc Reactor dot sized for the current DPI.
        let size = unsafe {
            let cx = GetSystemMetrics(SM_CXSMICON);
            let cy = GetSystemMetrics(SM_CYSMICON);
            cx.max(cy).clamp(16, 64)
        };
        let mut color_pixels = vec![0u32; (size * size) as usize];
        let mask_stride = ((size as usize).div_ceil(16)) * 2;
        let mut mask_bytes = vec![0xFFu8; mask_stride * size as usize];
        let center = (size as f32 - 1.0) * 0.5;
        let inv_r = 1.0 / center.max(1.0);
        for y in 0..size {
            for x in 0..size {
                let dx = x as f32 - center;
                let dy = y as f32 - center;
                let dist = (dx * dx + dy * dy).sqrt() * inv_r;
                let idx = (y * size + x) as usize;
                let (a, r, g, b) = if dist <= 0.32 {
                    (255u32, 235u32, 252u32, 255u32)
                } else if dist <= 0.57 {
                    (255u32, 34u32, 211u32, 238u32)
                } else if (0.71..=0.95).contains(&dist) {
                    (230u32, 22u32, 175u32, 220u32)
                } else if dist <= 1.01 {
                    (110u32, 10u32, 95u32, 140u32)
                } else {
                    (0u32, 0u32, 0u32, 0u32)
                };
                // Premultiply RGB by alpha so Explorer alpha blending never overflows (b > a).
                let pr = (r * a + 127) / 255;
                let pg = (g * a + 127) / 255;
                let pb = (b * a + 127) / 255;
                if let Some(slot) = color_pixels.get_mut(idx) {
                    *slot = (a << 24) | (pr << 16) | (pg << 8) | pb;
                }
                if a > 0 {
                    let row_off = y as usize * mask_stride;
                    let byte_idx = row_off + (x as usize / 8);
                    let bit = 7 - (x as usize % 8);
                    if let Some(byte) = mask_bytes.get_mut(byte_idx) {
                        *byte &= !(1u8 << bit);
                    }
                }
            }
        }

        // SAFETY: Creating standard GDI bitmaps and an icon from initialized buffers, then freeing the bitmaps.
        unsafe {
            let hbm_color = CreateBitmap(
                size,
                size,
                1,
                32,
                color_pixels.as_ptr().cast(),
            );
            if hbm_color == 0 {
                return 0;
            }
            let hbm_mask = CreateBitmap(
                size,
                size,
                1,
                1,
                mask_bytes.as_ptr().cast(),
            );
            if hbm_mask == 0 {
                let _ = DeleteObject(hbm_color);
                return 0;
            }
            let icon_info = ICONINFO {
                fIcon: 1,
                xHotspot: 0,
                yHotspot: 0,
                hbmMask: hbm_mask,
                hbmColor: hbm_color,
            };
            let icon = CreateIconIndirect(&icon_info);
            let _ = DeleteObject(hbm_color);
            let _ = DeleteObject(hbm_mask);
            icon
        }
    }

    fn show_context_menu(hwnd: HWND, tx: &Sender<TrayEvent>) {
        // SAFETY: Standard Win32 popup menu lifecycle anchored at current cursor position.
        unsafe {
            let menu = CreatePopupMenu();
            if menu == 0 {
                return;
            }
            let startup_enabled = crate::settings_io::is_launch_on_startup_enabled();
            let startup_flags = MF_STRING
                | if startup_enabled {
                    MF_CHECKED
                } else {
                    MF_UNCHECKED
                };
            let items: &[(usize, &str, u32)] = &[
                (CMD_OPEN_GUI, "Open Control Center", MF_STRING),
                (CMD_OPEN_SETTINGS, "Settings", MF_STRING),
                (CMD_TOGGLE_HUD, "Show / Hide Floating HUD", MF_STRING),
                (0, "", MF_SEPARATOR),
                (CMD_LISTEN_NOW, "Listen Now", MF_STRING),
                (CMD_INTERRUPT, "Pause / Resume Actions (Alt+Shift+J)", MF_STRING),
                (CMD_TOGGLE_MUTE, "Mute / Unmute Mic", MF_STRING),
                (CMD_EMERGENCY_STOP, "Emergency Stop", MF_STRING),
                (0, "", MF_SEPARATOR),
                (CMD_TOGGLE_STARTUP, "Launch with Windows", startup_flags),
                (CMD_SETUP_WIZARD, "Setup Wizard", MF_STRING),
                (0, "", MF_SEPARATOR),
                (CMD_QUIT, "Quit J.A.R.V.I.S.", MF_STRING),
            ];
            for &(id, label, flags) in items {
                if id == 0 {
                    let _ = AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());
                } else {
                    let wide = to_wide(label);
                    let _ = AppendMenuW(menu, flags, id, wide.as_ptr());
                }
            }

            let mut pt = POINT { x: 0, y: 0 };
            let _ = GetCursorPos(&mut pt);
            let _ = SetForegroundWindow(hwnd);
            let cmd = TrackPopupMenu(
                menu,
                TPM_LEFTALIGN | TPM_BOTTOMALIGN | TPM_RIGHTBUTTON | TPM_NONOTIFY | TPM_RETURNCMD,
                pt.x,
                pt.y,
                0,
                hwnd,
                ptr::null(),
            );
            if IsWindow(hwnd) != 0 {
                let _ = PostMessageW(hwnd, WM_NULL, 0, 0);
            }
            let _ = DestroyMenu(menu);

            let event = match cmd as usize {
                CMD_OPEN_GUI => Some(TrayEvent::OpenControlCenter),
                CMD_OPEN_SETTINGS => Some(TrayEvent::OpenSettings),
                CMD_SETUP_WIZARD => Some(TrayEvent::OpenSetupWizard),
                CMD_TOGGLE_HUD => Some(TrayEvent::ToggleHud),
                CMD_LISTEN_NOW => Some(TrayEvent::ListenNow),
                CMD_INTERRUPT => Some(TrayEvent::HotkeyInterrupt),
                CMD_TOGGLE_MUTE => Some(TrayEvent::ToggleMute),
                CMD_TOGGLE_STARTUP => Some(TrayEvent::ToggleLaunchOnStartup),
                CMD_EMERGENCY_STOP => Some(TrayEvent::ToggleEmergencyStop),
                CMD_QUIT => Some(TrayEvent::Quit),
                _ => None,
            };
            if let Some(ev) = event {
                let _ = tx.send(ev);
            }
        }
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_TRAYICON => {
                let mouse_msg = (lparam & 0xFFFF) as u32;
                match mouse_msg {
                    WM_LBUTTONUP => {
                        TRAY_CTX.with(|cell| {
                            if let Some(ctx) = cell.borrow().as_ref() {
                                let _ = ctx.tx.send(TrayEvent::OpenControlCenter);
                            }
                        });
                    }
                    WM_RBUTTONUP | WM_CONTEXTMENU => {
                        let tx = TRAY_CTX.with(|cell| cell.borrow().as_ref().map(|c| c.tx.clone()));
                        if let Some(tx) = tx {
                            show_context_menu(hwnd, &tx);
                        }
                    }
                    _ => {}
                }
                0
            }
            WM_HOTKEY => {
                let id = wparam as i32;
                if id == HOTKEY_SUMMON_ID {
                    TRAY_CTX.with(|cell| {
                        if let Some(ctx) = cell.borrow().as_ref() {
                            let _ = ctx.tx.send(TrayEvent::HotkeySummon);
                        }
                    });
                } else if id == HOTKEY_INTERRUPT_ID {
                    TRAY_CTX.with(|cell| {
                        if let Some(ctx) = cell.borrow().as_ref() {
                            let _ = ctx.tx.send(TrayEvent::HotkeyInterrupt);
                        }
                    });
                }
                0
            }
            WM_TRAY_SHUTDOWN => {
                // SAFETY: Requested internally by TrayHandle::shutdown().
                unsafe { let _ = DestroyWindow(hwnd); };
                0
            }
            WM_CLOSE => {
                // External close request: notify the app to quit cleanly before destroying.
                TRAY_CTX.with(|cell| {
                    if let Some(ctx) = cell.borrow().as_ref() {
                        let _ = ctx.tx.send(TrayEvent::Quit);
                    }
                });
                // SAFETY: Triggers WM_DESTROY to clean up the tray icon and exit the loop.
                unsafe { let _ = DestroyWindow(hwnd); };
                0
            }
            WM_DESTROY => {
                // SAFETY: Unregisters our global hotkeys before destroying the window.
                unsafe {
                    let _ = UnregisterHotKey(hwnd, HOTKEY_SUMMON_ID);
                    let _ = UnregisterHotKey(hwnd, HOTKEY_INTERRUPT_ID);
                }
                TRAY_CTX.with(|cell| {
                    if let Some(ctx) = cell.borrow_mut().take() {
                        // SAFETY: Removes the registered tray icon and releases any custom HICON.
                        unsafe {
                            let _ = Shell_NotifyIconW(NIM_DELETE, &ctx.nid);
                            if ctx.custom_icon != 0 {
                                let _ = DestroyIcon(ctx.custom_icon);
                            }
                        }
                    }
                });
                // SAFETY: Terminates this thread's Win32 message loop.
                unsafe { PostQuitMessage(0) };
                0
            }
            // SAFETY: Re-adds the tray icon if Explorer restarts, else defers to default proc.
            _ => {
                let readd = TRAY_CTX.with(|cell| {
                    if let Some(ctx) = cell.borrow().as_ref()
                        && ctx.taskbar_created_msg != 0
                        && msg == ctx.taskbar_created_msg
                    {
                        Some(ctx.nid)
                    } else {
                        None
                    }
                });
                if let Some(nid) = readd {
                    // SAFETY: Re-registers the existing tray icon after Explorer restarted.
                    unsafe {
                        let _ = Shell_NotifyIconW(NIM_ADD, &nid);
                    }
                    0
                } else {
                    // SAFETY: Default window procedure for unhandled Win32 messages.
                    unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
                }
            }
        }
    }

    pub fn run(tx: Sender<TrayEvent>, hwnd_out: Arc<AtomicIsize>) {
        let class_name = to_wide("JarvisTrayWindow");
        // SAFETY: Registers a private window class, creates a hidden window, and attaches a tray icon.
        unsafe {
            let hinstance = GetModuleHandleW(ptr::null());
            let wc = WNDCLASSW {
                lpfnWndProc: Some(wnd_proc),
                hInstance: hinstance,
                lpszClassName: class_name.as_ptr(),
                ..std::mem::zeroed()
            };
            let _ = RegisterClassW(&wc);

            let hwnd = CreateWindowExW(
                0,
                class_name.as_ptr(),
                class_name.as_ptr(),
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                hinstance,
                ptr::null(),
            );
            if hwnd == 0 {
                return;
            }
            // Register global Alt+J summon and Alt+Shift+J interrupt hotkeys (best effort).
            if RegisterHotKey(hwnd, HOTKEY_SUMMON_ID, MOD_ALT | MOD_NOREPEAT, b'J' as u32) == 0 {
                let _ = tx.send(TrayEvent::Warning(
                    "[TRAY] Could not register global summon hotkey Alt+J (already in use?)"
                        .to_owned(),
                ));
            }
            if RegisterHotKey(
                hwnd,
                HOTKEY_INTERRUPT_ID,
                MOD_ALT | MOD_SHIFT | MOD_NOREPEAT,
                b'J' as u32,
            ) == 0
            {
                let _ = tx.send(TrayEvent::Warning(
                    "[TRAY] Could not register global interrupt hotkey Alt+Shift+J (already in use?)"
                        .to_owned(),
                ));
            }

            let custom_icon = create_reactor_icon();
            let hicon = if custom_icon != 0 {
                custom_icon
            } else {
                LoadIconW(0, IDI_APPLICATION)
            };

            let mut tip_buf = [0u16; 128];
            let tip = "J.A.R.V.I.S. — Portable Assistant";
            for (dst, src) in tip_buf.iter_mut().take(127).zip(tip.encode_utf16()) {
                *dst = src;
            }

            let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
            nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
            nid.hWnd = hwnd;
            nid.uID = TRAY_ICON_ID;
            nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
            nid.uCallbackMessage = WM_TRAYICON;
            nid.hIcon = hicon;
            nid.szTip = tip_buf;

            let taskbar_msg_name = to_wide("TaskbarCreated");
            let taskbar_created_msg = RegisterWindowMessageW(taskbar_msg_name.as_ptr());

            // Populate TRAY_CTX before Shell_NotifyIconW and before publishing hwnd
            // so WM_DESTROY can always remove the icon and free custom_icon cleanly.
            TRAY_CTX.with(|cell| {
                *cell.borrow_mut() = Some(TrayContext {
                    tx,
                    nid,
                    custom_icon,
                    taskbar_created_msg,
                });
            });

            if hwnd_out
                .compare_exchange(0, hwnd, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
            {
                let _ = DestroyWindow(hwnd);
                return;
            }

            let _ = Shell_NotifyIconW(NIM_ADD, &nid);

            let mut msg: MSG = std::mem::zeroed();
            while GetMessageW(&mut msg, 0, 0, 0) > 0 {
                let _ = TranslateMessage(&msg);
                let _ = DispatchMessageW(&msg);
            }
            hwnd_out.store(0, Ordering::SeqCst);
        }
    }
}
