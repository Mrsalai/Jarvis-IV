//! Frameless, transparent, always-on-top floating holographic orb HUD.
//!
//! Mirrors the previous project's `mini_hud.rs` orb feel (ease-out reveal curve,
//! breathing speaking scale, draggable frameless viewport, persisted
//! `hud_state.toml` placement, live caption & inline approvals) on Iced 0.14.

use std::path::PathBuf;

use iced::widget::canvas::{self, Frame, Geometry, Program};
use iced::widget::{Space, button, column, container, mouse_area, row, text};
use iced::window::{self, Level, Position};
use iced::{
    Alignment, Background, Border, Color, Element, Length, Point, Rectangle, Renderer, Size,
    Theme, mouse,
};
use serde::{Deserialize, Serialize};

use crate::arc_reactor::ReactorPhase;
use crate::floating_orb::{OrbAnimState, draw_floating_orb};
use crate::settings_io::PortableHome;

/// Compact frameless viewport width (logical px), ~20% smaller than the original 180 px orb.
pub const ORB_VIEWPORT_WIDTH: f32 = 144.0;
/// Compact frameless viewport height (logical px), ~20% smaller than the original 180 px orb.
pub const ORB_VIEWPORT_HEIGHT: f32 = 144.0;
/// Full frameless transparent HUD window width (orb centered above floating caption).
pub const HUD_WINDOW_WIDTH: f32 = 460.0;
/// Full frameless transparent HUD window height (orb + approvals + caption area).
pub const HUD_WINDOW_HEIGHT: f32 = 460.0;
/// Fraction of the orb canvas used for the main holographic sphere radius.
pub const ORB_RADIUS_FRACTION: f32 = 0.31;
/// Seconds a completed floating HUD caption remains fully visible before fading.
pub const HUD_CAPTION_HOLD_SECS: f32 = 5.0;
/// Duration in seconds of the smooth fade-out after [`HUD_CAPTION_HOLD_SECS`].
pub const HUD_CAPTION_FADE_SECS: f32 = 1.5;

/// Computes the caption opacity multiplier in `0.0..=1.0` from elapsed seconds since
/// the last caption activity.
pub fn hud_caption_alpha(elapsed_secs: f32) -> f32 {
    if elapsed_secs <= HUD_CAPTION_HOLD_SECS {
        1.0
    } else {
        (1.0 - (elapsed_secs - HUD_CAPTION_HOLD_SECS) / HUD_CAPTION_FADE_SECS).clamp(0.0, 1.0)
    }
}

/// Collapses whitespace/newlines and keeps the trailing `max_chars` so streaming
/// replies stay readable inside the compact floating caption below the orb.
pub fn format_hud_caption_tail(input: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let mut collapsed = String::with_capacity(input.len());
    for (i, word) in input.split_whitespace().enumerate() {
        if i > 0 {
            collapsed.push(' ');
        }
        collapsed.push_str(word);
    }
    let count = collapsed.chars().count();
    if count <= max_chars {
        return collapsed;
    }
    if max_chars == 1 {
        return "\u{2026}".to_owned();
    }
    let skip = count - (max_chars - 1);
    let mut out = String::with_capacity(max_chars + 3);
    out.push('\u{2026}');
    for ch in collapsed.chars().skip(skip) {
        out.push(ch);
    }
    out
}

/// Shared transparent floating orb + inline approval bar + live caption layout
/// used by both the main Control Center HUD window and the standalone `--hud` mode.
pub fn view_hud_with_caption<'a, M: Clone + 'a>(
    orb_canvas: FloatingOrbCanvas,
    user_text: &'a str,
    ai_text: &'a str,
    caption_alpha: f32,
    approval_label: Option<&str>,
    on_allow: Option<M>,
    on_deny: Option<M>,
    on_drag: M,
    on_double_click: M,
) -> Element<'a, M> {
    let alpha = orb_reveal_alpha(orb_canvas.presence);
    let orb = canvas::Canvas::new(orb_canvas)
        .width(ORB_VIEWPORT_WIDTH)
        .height(ORB_VIEWPORT_HEIGHT);

    let interactive_orb = mouse_area(orb)
        .on_press(on_drag)
        .on_double_click(on_double_click);

    let mut content = column![interactive_orb]
        .spacing(8)
        .align_x(Alignment::Center)
        .width(Length::Fill);

    if let Some(label) = approval_label.map(str::trim).filter(|s| !s.is_empty())
        && let (Some(allow_msg), Some(deny_msg)) = (on_allow, on_deny)
    {
        let allow_btn = button(
            text("Allow")
                .size(11)
                .color(Color::from_rgba(0.02, 0.08, 0.12, alpha)),
        )
        .on_press(allow_msg)
        .padding([4, 12])
        .style(move |_theme: &Theme, status: button::Status| {
            let mult = match status {
                button::Status::Hovered => 1.0,
                button::Status::Pressed => 0.72,
                button::Status::Disabled => 0.4,
                button::Status::Active => 0.90,
            };
            button::Style {
                background: Some(Background::Color(Color::from_rgba(
                    0.22,
                    0.86,
                    1.0,
                    mult * alpha,
                ))),
                border: Border {
                    radius: 6.0.into(),
                    ..Border::default()
                },
                ..button::Style::default()
            }
        });
        let deny_btn = button(
            text("Deny")
                .size(11)
                .color(Color::from_rgba(1.0, 0.90, 0.90, alpha)),
        )
        .on_press(deny_msg)
        .padding([4, 12])
        .style(move |_theme: &Theme, status: button::Status| {
            let mult = match status {
                button::Status::Hovered => 1.0,
                button::Status::Pressed => 0.68,
                button::Status::Disabled => 0.4,
                button::Status::Active => 0.85,
            };
            button::Style {
                background: Some(Background::Color(Color::from_rgba(
                    0.75,
                    0.18,
                    0.22,
                    mult * alpha,
                ))),
                border: Border {
                    radius: 6.0.into(),
                    ..Border::default()
                },
                ..button::Style::default()
            }
        });
        let approval_bar = container(
            column![
                text(format_hud_caption_tail(label, 52))
                    .size(11)
                    .wrapping(text::Wrapping::WordOrGlyph)
                    .color(Color::from_rgba(1.0, 0.82, 0.36, alpha)),
                row![allow_btn, deny_btn].spacing(8),
            ]
            .spacing(6)
            .align_x(Alignment::Center),
        )
        .padding([8, 12])
        .max_width(HUD_WINDOW_WIDTH - 24.0)
        .style(move |_theme: &Theme| container::Style {
            background: Some(Background::Color(Color::from_rgba(
                0.12,
                0.08,
                0.02,
                0.82 * alpha,
            ))),
            border: Border {
                color: Color::from_rgba(1.0, 0.72, 0.18, 0.65 * alpha),
                width: 1.0,
                radius: 10.0.into(),
            },
            ..container::Style::default()
        });
        content = content.push(approval_bar);
    }

    let user_trimmed = user_text.trim();
    let ai_trimmed = ai_text.trim();
    let cap_alpha = alpha * caption_alpha.clamp(0.0, 1.0);

    if !user_trimmed.is_empty() && cap_alpha > 0.01 {
        let user_pill = container(
            column![
                text("YOU")
                    .size(9)
                    .color(Color::from_rgba(0.35, 0.82, 1.0, 0.88 * cap_alpha)),
                text(format_hud_caption_tail(user_trimmed, 180))
                    .size(11)
                    .line_height(1.3)
                    .wrapping(text::Wrapping::WordOrGlyph)
                    .width(Length::Fill)
                    .color(Color::from_rgba(0.86, 0.94, 1.0, 0.94 * cap_alpha)),
            ]
            .spacing(3)
            .width(Length::Fill),
        )
        .padding([7, 12])
        .width(Length::Fill)
        .max_width(HUD_WINDOW_WIDTH - 24.0)
        .style(move |_theme: &Theme| container::Style {
            background: Some(Background::Color(Color::from_rgba(
                0.04,
                0.09,
                0.16,
                0.56 * cap_alpha,
            ))),
            border: Border {
                color: Color::from_rgba(0.45, 0.82, 1.0, 0.22 * cap_alpha),
                width: 1.0,
                radius: 12.0.into(),
            },
            ..container::Style::default()
        });
        content = content.push(user_pill);
    }

    if !ai_trimmed.is_empty() && cap_alpha > 0.01 {
        let accent_pip = container(Space::new().width(6.0).height(6.0)).style(
            move |_theme: &Theme| container::Style {
                background: Some(Background::Color(Color::from_rgba(
                    0.18,
                    0.90,
                    1.0,
                    0.92 * cap_alpha,
                ))),
                border: Border {
                    radius: 999.0.into(),
                    ..Border::default()
                },
                ..container::Style::default()
            },
        );

        let ai_readout = container(
            column![
                row![
                    accent_pip,
                    text("J.A.R.V.I.S.")
                        .size(9)
                        .color(Color::from_rgba(0.22, 0.88, 1.0, 0.88 * cap_alpha)),
                ]
                .spacing(6)
                .align_y(Alignment::Center),
                text(format_hud_caption_tail(ai_trimmed, 320))
                    .size(13)
                    .line_height(1.35)
                    .wrapping(text::Wrapping::WordOrGlyph)
                    .color(Color::from_rgba(0.94, 0.98, 1.0, cap_alpha)),
            ]
            .spacing(4)
            .width(Length::Fill),
        )
        .padding([10, 14])
        .width(Length::Fill)
        .max_width(HUD_WINDOW_WIDTH - 24.0)
        .style(move |_theme: &Theme| container::Style {
            background: Some(Background::Color(Color::from_rgba(
                0.02,
                0.06,
                0.12,
                0.72 * cap_alpha,
            ))),
            border: Border {
                color: Color::from_rgba(0.18, 0.88, 1.0, 0.24 * cap_alpha),
                width: 1.0,
                radius: 12.0.into(),
            },
            ..container::Style::default()
        });
        content = content.push(ai_readout);
    }

    container(content)
        .padding([0, 12])
        .width(Length::Fill)
        .height(Length::Fill)
        .align_x(Alignment::Center)
        .into()
}

/// Uniform 360-degree radial scale factor while listening or speaking.
/// Every phase rests at the same baseline size (1.0) so the orb never changes
/// size merely from switching states; sound then expands it more strongly.
pub fn speaking_scale_factor(phase: ReactorPhase, voice_level: f32) -> f32 {
    if matches!(phase, ReactorPhase::Speaking | ReactorPhase::Listening) {
        1.0 + 0.30 * voice_level.clamp(0.0, 1.0)
    } else {
        1.0
    }
}

/// Ease-out-back curve with a subtle holographic overshoot for orb bloom-in.
pub fn orb_open_ease_back(p: f32) -> f32 {
    let p = p.clamp(0.0, 1.0);
    const C1: f32 = 1.15;
    const C3: f32 = C1 + 1.0;
    1.0 + C3 * (p - 1.0).powi(3) + C1 * (p - 1.0).powi(2)
}

/// Opacity envelope for orb presence: brightens quickly on open and lingers on close.
pub fn orb_reveal_alpha(presence: f32) -> f32 {
    let p = presence.clamp(0.0, 1.0);
    1.0 - (1.0 - p).powf(2.2)
}

/// Scale curve for the orb presence transition:
/// - Pop-in (`appearing == true`): elastic holographic bloom from a compact core (0.18),
///   overshooting gently past 1.0 (~1.12) before settling cleanly at 1.0.
/// - Pop-out (`appearing == false`): brief anticipation swell (~1.06 near 0.85) followed
///   by a snappy cubic implosion down to a pinpoint (0.08).
pub fn orb_presence_radius_factor(presence: f32, appearing: bool) -> f32 {
    let p = presence.clamp(0.0, 1.0);
    if appearing {
        const C1: f32 = 1.95;
        const C3: f32 = C1 + 1.0;
        let eased = 1.0 + C3 * (p - 1.0).powi(3) + C1 * (p - 1.0).powi(2);
        0.18 + 0.82 * eased
    } else if p >= 0.80 {
        let t = (1.0 - p) / 0.20;
        1.0 + 0.06 * (t * std::f32::consts::PI).sin()
    } else {
        let t = p / 0.80;
        0.08 + 0.92 * t.powf(1.3)
    }
}

/// Saved floating orb screen position in `hud_state.toml` beside `jarvis.exe`.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HudPlacement {
    pub x: Option<f32>,
    pub y: Option<f32>,
}

impl HudPlacement {
    /// Returns the saved window origin when both coordinates are finite.
    pub fn point(self) -> Option<Point> {
        match (self.x, self.y) {
            (Some(x), Some(y)) if x.is_finite() && y.is_finite() => Some(Point::new(x, y)),
            _ => None,
        }
    }
}

/// Path to `hud_state.toml` inside `home`.
pub fn hud_placement_path(home: &PortableHome) -> PathBuf {
    home.hud_state()
}

/// Loads persisted floating HUD position, returning `Default` if missing, invalid, or off-screen.
pub fn load_hud_placement(home: &PortableHome) -> HudPlacement {
    let Ok(raw) = std::fs::read_to_string(hud_placement_path(home)) else {
        return HudPlacement::default();
    };
    let placement: HudPlacement = toml::from_str(&raw).unwrap_or_default();
    if let Some(pt) = placement.point()
        // Validate the visible orb center rather than the transparent top-left corner,
        // because dragging near the left edge legitimately produces negative `pt.x`.
        && !is_point_on_any_monitor(pt.x + 230.0, pt.y + 72.0)
    {
        return HudPlacement::default();
    }
    placement
}

#[cfg(target_os = "windows")]
fn is_point_on_any_monitor(x: f32, y: f32) -> bool {
    use windows_sys::Win32::Foundation::POINT;
    use windows_sys::Win32::Graphics::Gdi::{
        GetDC, GetDeviceCaps, LOGPIXELSX, MONITOR_DEFAULTTONULL, MonitorFromPoint, ReleaseDC,
    };
    let dc = unsafe { GetDC(0) };
    let dpi = if dc != 0 {
        let d = unsafe { GetDeviceCaps(dc, LOGPIXELSX as i32) };
        unsafe { ReleaseDC(0, dc) };
        d
    } else {
        96
    };
    let scale = if dpi > 0 { dpi as f32 / 96.0 } else { 1.0 };
    let pt = POINT {
        x: (x * scale).round() as i32,
        y: (y * scale).round() as i32,
    };
    // SAFETY: `MonitorFromPoint` is a read-only Win32 query accepting any `POINT`.
    let hmon = unsafe { MonitorFromPoint(pt, MONITOR_DEFAULTTONULL) };
    hmon != 0
}

#[cfg(not(target_os = "windows"))]
fn is_point_on_any_monitor(_x: f32, _y: f32) -> bool {
    true
}

/// Persists floating HUD position to `hud_state.toml` beside `jarvis.exe`.
pub fn save_hud_placement(home: &PortableHome, placement: HudPlacement) -> Result<(), String> {
    let path = hud_placement_path(home);
    let body = toml::to_string(&placement)
        .map_err(|err| format!("failed to serialize hud_state.toml: {err}"))?;
    crate::settings_io::atomic_write_file(&path, body.as_bytes())
        .map_err(|err| format!("failed to write {}: {err}", path.display()))
}

/// Builds the frameless, transparent, taskbar-free floating HUD window settings.
pub fn hud_window_settings(position: Position, visible: bool) -> window::Settings {
    let mut settings = window::Settings {
        size: Size::new(HUD_WINDOW_WIDTH, HUD_WINDOW_HEIGHT),
        position,
        visible,
        decorations: false,
        transparent: true,
        resizable: false,
        level: Level::AlwaysOnTop,
        exit_on_close_request: false,
        ..window::Settings::default()
    };
    #[cfg(target_os = "windows")]
    {
        settings.platform_specific = window::settings::PlatformSpecific {
            drag_and_drop: false,
            skip_taskbar: true,
            undecorated_shadow: false,
            corner_preference: window::settings::platform::CornerPreference::DoNotRound,
        };
    }
    settings
}

/// Hides the HUD from the Windows taskbar and Alt+Tab switcher and keeps it topmost.
pub(crate) fn configure_hud_window_native(raw_id: u64) {
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::Foundation::{GetLastError, HWND, SetLastError};
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            GWL_EXSTYLE, GetWindowLongPtrW, HWND_TOPMOST, IsWindow, SWP_FRAMECHANGED,
            SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SetWindowLongPtrW, SetWindowPos,
            WS_EX_APPWINDOW, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
        };
        let hwnd = raw_id as HWND;
        if hwnd == 0 {
            return;
        }
        // SAFETY: We verify `hwnd` is a live window before reading/writing extended styles,
        // and check `GetLastError` so a failed `GetWindowLongPtrW` never clobbers styles.
        unsafe {
            if IsWindow(hwnd) == 0 {
                return;
            }
            SetLastError(0);
            let ex_style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
            if ex_style == 0 && GetLastError() != 0 {
                return;
            }
            let new_style = (ex_style & !(WS_EX_APPWINDOW as isize))
                | (WS_EX_TOOLWINDOW as isize)
                | (WS_EX_NOACTIVATE as isize)
                | (WS_EX_TOPMOST as isize);
            SetWindowLongPtrW(hwnd, GWL_EXSTYLE, new_style);
            SetWindowPos(
                hwnd,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
            );
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = raw_id;
    }
}

/// Shows the floating HUD topmost without activating it or triggering Iced mode churn.
pub(crate) fn show_hud_window_native(raw_id: u64) -> bool {
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::Foundation::HWND;
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            HWND_TOPMOST, IsWindow, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_SHOWWINDOW,
            SetWindowPos,
        };
        let hwnd = raw_id as HWND;
        if hwnd == 0 {
            return false;
        }
        // SAFETY: `IsWindow` verifies `hwnd` is still valid before calling `SetWindowPos`.
        unsafe {
            if IsWindow(hwnd) == 0 {
                return false;
            }
            SetWindowPos(
                hwnd,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW,
            ) != 0
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = raw_id;
        false
    }
}

/// Hides the floating HUD natively without toggling Iced's `window::Mode::Hidden`.
pub(crate) fn hide_hud_window_native(raw_id: u64) -> bool {
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::Foundation::HWND;
        use windows_sys::Win32::UI::WindowsAndMessaging::{IsWindow, SW_HIDE, ShowWindow};
        let hwnd = raw_id as HWND;
        if hwnd == 0 {
            return false;
        }
        // SAFETY: `IsWindow` verifies `hwnd` is still valid before calling `ShowWindow`.
        unsafe {
            if IsWindow(hwnd) == 0 {
                return false;
            }
            ShowWindow(hwnd, SW_HIDE);
            true
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = raw_id;
        false
    }
}


/// Transparent canvas rendering the floating holographic J.A.R.V.I.S. orb.
#[derive(Clone, Copy)]
pub struct FloatingOrbCanvas {
    pub anim: OrbAnimState,
    pub time: f32,
    pub presence: f32,
    pub appearing: bool,
}

impl<Message> Program<Message> for FloatingOrbCanvas {
    type State = ();

    fn draw(
        &self,
        _state: &Self::State,
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let hovered = cursor.is_over(bounds);
        draw_floating_orb(
            &mut frame,
            bounds,
            &self.anim,
            self.time,
            self.presence,
            self.appearing,
            hovered,
        );
        vec![frame.into_geometry()]
    }
}
