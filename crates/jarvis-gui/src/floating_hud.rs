//! Frameless, transparent, always-on-top floating holographic orb HUD.
//!
//! Mirrors the previous project's `mini_hud.rs` orb feel (bloom-in ease curve,
//! breathing speaking scale, draggable frameless viewport, persisted
//! `hud_state.toml` placement, hover quick-actions) on Iced 0.14.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use iced::widget::canvas::{self, Frame, Geometry, Program};
use iced::widget::{Space, button, column, container, mouse_area, row, text};
use iced::window::{self, Level, Position};
use iced::{
    Alignment, Background, Border, Color, Element, Length, Point, Rectangle, Renderer, Size,
    Subscription, Task, Theme, mouse, time,
};
use jarvis_desktop::desktop_control;
use jarvis_voice::worker::spawn_voice_worker;
use jarvis_voice::{
    SentenceChunker, VoiceCommand, VoiceEvent, VoiceHandle, parse_voice_approval,
};
use serde::{Deserialize, Serialize};

use crate::agent_bridge::{AgentCommand, AgentEvent, AgentHandle, spawn_agent_bridge};
use crate::arc_reactor::ReactorPhase;
use crate::floating_orb::{OrbAnimState, draw_floating_orb, warm_up as warm_up_orb};
use crate::follow_up::reply_expects_follow_up;
use crate::settings_io::{JarvisGuiConfig, PortableHome, load_gui_config};
use crate::theme::TEXT_PRIMARY;
use crate::wake_reply::{WakeGreeter, is_sleep_phrase};

/// Compact frameless viewport width (logical px), ~20% smaller than the original 180 px orb.
pub const ORB_VIEWPORT_WIDTH: f32 = 144.0;
/// Compact frameless viewport height (logical px), ~20% smaller than the original 180 px orb.
pub const ORB_VIEWPORT_HEIGHT: f32 = 144.0;
/// Full frameless transparent HUD window width (orb centered above floating caption).
pub const HUD_WINDOW_WIDTH: f32 = 420.0;
/// Full frameless transparent HUD window height (orb + tool pill + approvals + caption area).
pub const HUD_WINDOW_HEIGHT: f32 = 380.0;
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
    let collapsed: String = input.split_whitespace().collect::<Vec<_>>().join(" ");
    let count = collapsed.chars().count();
    if count <= max_chars || max_chars <= 1 {
        return collapsed;
    }
    let skip = count - (max_chars - 1);
    let mut out = String::with_capacity(max_chars + 3);
    out.push('…');
    for ch in collapsed.chars().skip(skip) {
        out.push(ch);
    }
    out
}

/// Shared transparent floating orb + live tool pill + inline approval bar +
/// live caption layout used by both the main Control Center HUD window and the
/// standalone `--hud` mode.
pub fn view_hud_with_caption<'a, M: Clone + 'a>(
    orb_canvas: FloatingOrbCanvas,
    user_text: &'a str,
    ai_text: &'a str,
    caption_alpha: f32,
    active_tool: Option<&'a str>,
    approval_label: Option<&'a str>,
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

    if let Some(tool) = active_tool.map(str::trim).filter(|s| !s.is_empty()) {
        let tool_pill = container(
            row![
                text("ACTION")
                    .size(9)
                    .color(Color::from_rgba(0.18, 0.90, 1.0, 0.95 * alpha)),
                text(format!("Running {tool}..."))
                    .size(11)
                    .color(Color::from_rgba(0.90, 0.97, 1.0, 0.96 * alpha)),
            ]
            .spacing(6)
            .align_y(Alignment::Center),
        )
        .padding([4, 12])
        .style(move |_theme: &Theme| container::Style {
            background: Some(Background::Color(Color::from_rgba(
                0.02,
                0.10,
                0.18,
                0.78 * alpha,
            ))),
            border: Border {
                color: Color::from_rgba(0.18, 0.88, 1.0, 0.55 * alpha),
                width: 1.0,
                radius: 999.0.into(),
            },
            ..container::Style::default()
        });
        content = content.push(tool_pill);
    }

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
        .style(move |_theme: &Theme, _status| button::Style {
            background: Some(Background::Color(Color::from_rgba(
                0.22,
                0.86,
                1.0,
                0.92 * alpha,
            ))),
            border: Border {
                radius: 6.0.into(),
                ..Border::default()
            },
            ..button::Style::default()
        });
        let deny_btn = button(
            text("Deny")
                .size(11)
                .color(Color::from_rgba(1.0, 0.90, 0.90, alpha)),
        )
        .on_press(deny_msg)
        .padding([4, 12])
        .style(move |_theme: &Theme, _status| button::Style {
            background: Some(Background::Color(Color::from_rgba(
                0.75,
                0.18,
                0.22,
                0.88 * alpha,
            ))),
            border: Border {
                radius: 6.0.into(),
                ..Border::default()
            },
            ..button::Style::default()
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
            row![
                text("YOU")
                    .size(9)
                    .color(Color::from_rgba(0.35, 0.82, 1.0, 0.88 * cap_alpha)),
                text(format_hud_caption_tail(user_trimmed, 84))
                    .size(11)
                    .wrapping(text::Wrapping::WordOrGlyph)
                    .color(Color::from_rgba(0.86, 0.94, 1.0, 0.94 * cap_alpha)),
            ]
            .spacing(6)
            .align_y(Alignment::Center),
        )
        .padding([6, 12])
        .max_width(HUD_WINDOW_WIDTH - 28.0)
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
                text(format_hud_caption_tail(ai_trimmed, 160))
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

/// Scale curve for the orb presence transition: smooth ease-out on open and gentle shrink on close.
pub fn orb_presence_radius_factor(presence: f32, appearing: bool) -> f32 {
    let p = presence.clamp(0.0, 1.0);
    if appearing {
        let eased = 1.0 - (1.0 - p).powi(3);
        0.68 + 0.32 * eased
    } else {
        0.72 + 0.28 * p.powf(1.4)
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

/// Loads persisted floating HUD position, returning `Default` if missing or invalid.
pub fn load_hud_placement(home: &PortableHome) -> HudPlacement {
    let Ok(raw) = std::fs::read_to_string(hud_placement_path(home)) else {
        return HudPlacement::default();
    };
    toml::from_str(&raw).unwrap_or_default()
}

/// Persists floating HUD position to `hud_state.toml` beside `jarvis.exe`.
pub fn save_hud_placement(home: &PortableHome, placement: HudPlacement) -> Result<(), String> {
    let path = hud_placement_path(home);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|err| format!("failed to create {}: {err}", parent.display()))?;
    }
    let body = toml::to_string(&placement)
        .map_err(|err| format!("failed to serialize hud_state.toml: {err}"))?;
    std::fs::write(&path, body)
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

/// Reasserts `HWND_TOPMOST` z-order for the floating HUD without stealing keyboard focus.
pub(crate) fn raise_hud_topmost(raw_id: u64) {
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::Foundation::HWND;
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            HWND_TOPMOST, IsWindow, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SetWindowPos,
        };
        let hwnd = raw_id as HWND;
        if hwnd == 0 {
            return;
        }
        // SAFETY: `IsWindow` verifies `hwnd` is still valid before calling `SetWindowPos`.
        unsafe {
            if IsWindow(hwnd) != 0 {
                SetWindowPos(
                    hwnd,
                    HWND_TOPMOST,
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
                );
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = raw_id;
    }
}

/// Messages driving the floating HUD viewport.
#[derive(Debug, Clone)]
pub enum HudMessage {
    Tick,
    WindowOpened(window::Id),
    ConfigureWindow(u64),
    StartDrag,
    ListenNow,
    ToggleMute,
    StopSpeaking,
    ToggleEmergencyStop,
    AnswerAsk(bool),
    ToggleControls,
    HoverChanged(bool),
    Moved(Point),
    Close,
}

/// Transparent Iced 0.14 floating holographic orb application.
pub struct FloatingHudApp {
    home: PortableHome,
    #[allow(dead_code)]
    config: JarvisGuiConfig,
    voice_worker: Option<VoiceHandle>,
    agent_bridge: Option<AgentHandle>,
    pending_ask: Option<String>,
    speech_chunker: SentenceChunker,
    turn_reply_text: String,
    phase: ReactorPhase,
    anim: OrbAnimState,
    time: f32,
    last_frame: Instant,
    presence: f32,
    visible: bool,
    last_activity: Instant,
    hovered: bool,
    controls_pinned: bool,
    emergency_stop: bool,
    status_text: String,
    last_user_text: String,
    last_ai_text: String,
    caption_updated_at: Option<Instant>,
    caption_alpha: f32,
    wake_greeter: WakeGreeter,
    last_position: Option<Point>,
}

impl FloatingHudApp {
    /// Initializes the floating HUD and starts the local voice/wake-word worker.
    pub fn new(home: PortableHome) -> (Self, Task<HudMessage>) {
        home.ensure_dirs();
        jarvis_desktop::config::set_audit_logs_dir(home.logs_dir());
        let config = load_gui_config(&home);
        let models_root = config.voice.resolve_models_dir(Some(home.root()));
        let (voice_worker, status_text) =
            match spawn_voice_worker(config.voice.clone(), models_root, None) {
                Ok(handle) => (Some(handle), "Say \"Hey Jarvis\"".to_owned()),
                Err(err) => (None, format!("Voice off: {err}")),
            };

        let agent_bridge = spawn_agent_bridge(home.clone()).ok();
        let last_position = load_hud_placement(&home).point();
        warm_up_orb();

        let app = Self {
            home,
            config,
            voice_worker,
            agent_bridge,
            pending_ask: None,
            speech_chunker: SentenceChunker::new(48),
            turn_reply_text: String::new(),
            phase: ReactorPhase::Standby,
            anim: OrbAnimState::new(ReactorPhase::Standby),
            time: 0.0,
            last_frame: Instant::now(),
            presence: 0.0,
            visible: true,
            last_activity: Instant::now(),
            hovered: false,
            controls_pinned: false,
            emergency_stop: desktop_control::emergency_stop_requested(),
            status_text,
            last_user_text: String::new(),
            last_ai_text: String::new(),
            caption_updated_at: None,
            caption_alpha: 1.0,
            wake_greeter: WakeGreeter::new(),
            last_position,
        };
        (app, Task::none())
    }

    pub fn title(&self) -> String {
        "J.A.R.V.I.S. HUD".to_owned()
    }

    pub fn subscription(&self) -> Subscription<HudMessage> {
        let interval = if self.visible {
            Duration::from_millis(16)
        } else {
            Duration::from_millis(150)
        };
        let tick = time::every(interval).map(|_| HudMessage::Tick);
        let moves = window::events().filter_map(|(_id, event)| match event {
            window::Event::Moved(pos) => Some(HudMessage::Moved(pos)),
            _ => None,
        });
        let opened = window::open_events().map(HudMessage::WindowOpened);
        let closed = window::close_requests().map(|_| HudMessage::Close);
        Subscription::batch([tick, moves, opened, closed])
    }

    pub fn update(&mut self, message: HudMessage) -> Task<HudMessage> {
        match message {
            HudMessage::Tick => {
                let now = Instant::now();
                let dt = now
                    .duration_since(self.last_frame)
                    .as_secs_f32()
                    .clamp(0.001, 0.1);
                self.last_frame = now;
                self.time = (self.time + dt) % (std::f32::consts::TAU * 1000.0);
                self.presence = (self.presence + dt / 0.26).min(1.0);
                let in_level = self
                    .voice_worker
                    .as_ref()
                    .map_or(0.0, VoiceHandle::input_level);
                let out_level = self
                    .voice_worker
                    .as_ref()
                    .map_or(0.0, VoiceHandle::output_level);
                self.anim.update(dt, self.phase, in_level, out_level);
                let mut tasks = vec![self.poll_voice_events()];
                self.poll_agent_events();
                let active = matches!(
                    self.phase,
                    ReactorPhase::Listening | ReactorPhase::Thinking | ReactorPhase::Speaking
                ) || self.emergency_stop
                    || self.pending_ask.is_some()
                    || self
                        .voice_worker
                        .as_ref()
                        .is_some_and(VoiceHandle::is_speaking);
                if active {
                    self.last_activity = now;
                }
                if !self.last_user_text.is_empty() || !self.last_ai_text.is_empty() {
                    let hold_caption = matches!(
                        self.phase,
                        ReactorPhase::Thinking | ReactorPhase::Speaking
                    ) || self.pending_ask.is_some()
                        || self
                            .voice_worker
                            .as_ref()
                            .is_some_and(VoiceHandle::is_speaking);
                    if hold_caption {
                        self.caption_updated_at = Some(now);
                        self.caption_alpha = 1.0;
                    } else {
                        let elapsed = self
                            .caption_updated_at
                            .map_or(0.0, |t| now.duration_since(t).as_secs_f32());
                        self.caption_alpha = hud_caption_alpha(elapsed);
                        if self.caption_alpha <= 0.001 {
                            self.last_user_text.clear();
                            self.last_ai_text.clear();
                            self.caption_updated_at = None;
                            self.caption_alpha = 1.0;
                        }
                    }
                }
                if self.visible
                    && self.config.hud.auto_hide_seconds > 0
                    && !active
                    && now.duration_since(self.last_activity)
                        >= Duration::from_secs(self.config.hud.auto_hide_seconds)
                {
                    self.visible = false;
                    tasks.push(window::oldest().and_then(|id| {
                        window::set_mode(id, window::Mode::Hidden)
                    }));
                }
                return Task::batch(tasks);
            }
            HudMessage::WindowOpened(id) => {
                return window::raw_id::<HudMessage>(id).map(HudMessage::ConfigureWindow);
            }
            HudMessage::ConfigureWindow(raw_id) => {
                configure_hud_window_native(raw_id);
            }
            HudMessage::StartDrag => {
                self.last_activity = Instant::now();
                return window::oldest().and_then(window::drag);
            }
            HudMessage::ListenNow => {
                self.last_activity = Instant::now();
                if let Some(worker) = &self.voice_worker {
                    worker.send(VoiceCommand::ListenNow { timeout_ms: 8000 });
                    self.phase = ReactorPhase::Listening;
                    self.status_text = "Listening...".to_owned();
                } else {
                    self.status_text = "Voice worker offline".to_owned();
                }
            }
            HudMessage::ToggleMute => {
                if let Some(worker) = &self.voice_worker {
                    let next = !worker.is_muted();
                    worker.send(VoiceCommand::SetMuted(next));
                    self.phase = if next {
                        ReactorPhase::Muted
                    } else {
                        ReactorPhase::Standby
                    };
                    self.status_text = if next {
                        "Muted".to_owned()
                    } else {
                        "Say \"Hey Jarvis\"".to_owned()
                    };
                }
            }
            HudMessage::StopSpeaking => {
                if let Some(worker) = &self.voice_worker {
                    worker.send(VoiceCommand::StopSpeaking);
                    self.phase = ReactorPhase::Standby;
                    self.status_text = "Stopped".to_owned();
                }
            }
            HudMessage::ToggleEmergencyStop => {
                self.emergency_stop = !self.emergency_stop;
                if self.emergency_stop {
                    desktop_control::request_emergency_stop();
                    if let Some(agent) = &self.agent_bridge {
                        agent.send(AgentCommand::SetEmergencyStop(true));
                    }
                    if let Some(worker) = &self.voice_worker {
                        worker.send(VoiceCommand::StopSpeaking);
                    }
                    self.phase = ReactorPhase::EmergencyStop;
                    self.status_text = "EMERGENCY STOP".to_owned();
                } else {
                    desktop_control::clear_emergency_stop();
                    if let Some(agent) = &self.agent_bridge {
                        agent.send(AgentCommand::SetEmergencyStop(false));
                    }
                    self.phase = ReactorPhase::Standby;
                    self.status_text = "Say \"Hey Jarvis\"".to_owned();
                }
            }
            HudMessage::AnswerAsk(allow) => {
                self.pending_ask = None;
                if let Some(agent) = &self.agent_bridge {
                    agent.send(AgentCommand::AnswerAsk(allow));
                }
            }
            HudMessage::ToggleControls => {
                self.controls_pinned = !self.controls_pinned;
            }
            HudMessage::HoverChanged(hovered) => {
                self.hovered = hovered;
            }
            HudMessage::Moved(pos) => {
                self.last_position = Some(pos);
                let _ = save_hud_placement(
                    &self.home,
                    HudPlacement {
                        x: Some(pos.x),
                        y: Some(pos.y),
                    },
                );
            }
            HudMessage::Close => {
                if let Some(pos) = self.last_position {
                    let _ = save_hud_placement(
                        &self.home,
                        HudPlacement {
                            x: Some(pos.x),
                            y: Some(pos.y),
                        },
                    );
                }
                if let Some(mut agent) = self.agent_bridge.take() {
                    agent.shutdown();
                }
                if let Some(mut worker) = self.voice_worker.take() {
                    worker.shutdown();
                }
                return iced::exit();
            }
        }
        Task::none()
    }

    pub fn view(&self) -> Element<'_, HudMessage> {
        view_hud_with_caption(
            FloatingOrbCanvas {
                anim: self.anim,
                time: self.time,
                presence: self.presence,
                appearing: true,
            },
            &self.last_user_text,
            &self.last_ai_text,
            self.caption_alpha,
            None,
            self.pending_ask.as_deref(),
            Some(HudMessage::AnswerAsk(true)),
            Some(HudMessage::AnswerAsk(false)),
            HudMessage::StartDrag,
            HudMessage::ListenNow,
        )
    }

    fn poll_voice_events(&mut self) -> Task<HudMessage> {
        let events = match &self.voice_worker {
            Some(worker) => worker.drain_events(),
            None => return Task::none(),
        };
        let mut tasks = Vec::new();
        for event in events {
            match event {
                VoiceEvent::Status(_) => {}
                VoiceEvent::Warning(msg) => {
                    self.status_text = truncate_pill(&msg, 24);
                }
                VoiceEvent::Wake { .. } => {
                    self.phase = ReactorPhase::Listening;
                    self.last_activity = Instant::now();
                    if !self.visible {
                        self.visible = true;
                        self.presence = 0.0;
                        tasks.push(window::oldest().and_then(|id| {
                            window::set_mode(id, window::Mode::Windowed)
                        }));
                    }
                }
                VoiceEvent::WakePrompt => {
                    self.phase = ReactorPhase::Listening;
                    self.last_activity = Instant::now();
                    if !self.visible {
                        self.visible = true;
                        self.presence = 0.0;
                        tasks.push(window::oldest().and_then(|id| {
                            window::set_mode(id, window::Mode::Windowed)
                        }));
                    }
                    self.greet_wake();
                }
                VoiceEvent::Sleep(_) => {
                    self.speech_chunker = SentenceChunker::new(48);
                    self.turn_reply_text.clear();
                    self.last_user_text.clear();
                    self.last_ai_text.clear();
                    self.pending_ask = None;
                    if let Some(agent) = &self.agent_bridge {
                        agent.send(AgentCommand::StopTurn);
                    }
                    if let Some(worker) = &self.voice_worker {
                        worker.send(VoiceCommand::StopSpeaking);
                    }
                    if !self.emergency_stop {
                        self.phase = ReactorPhase::Standby;
                    }
                    self.last_activity = Instant::now();
                    if self.visible {
                        self.visible = false;
                        tasks.push(window::oldest().and_then(|id| {
                            window::set_mode(id, window::Mode::Hidden)
                        }));
                    }
                }
                VoiceEvent::BargeIn { .. } => {
                    self.phase = ReactorPhase::Listening;
                    self.last_activity = Instant::now();
                    if !self.visible {
                        self.visible = true;
                        self.presence = 0.0;
                        tasks.push(window::oldest().and_then(|id| {
                            window::set_mode(id, window::Mode::Windowed)
                        }));
                    }
                    self.speech_chunker = SentenceChunker::new(48);
                    self.turn_reply_text.clear();
                    if let Some(agent) = &self.agent_bridge {
                        agent.send(AgentCommand::StopTurn);
                    }
                }
                VoiceEvent::Utterance(heard) => {
                    if is_sleep_phrase(&heard) {
                        self.speech_chunker = SentenceChunker::new(48);
                        self.turn_reply_text.clear();
                        self.last_user_text.clear();
                        self.last_ai_text.clear();
                        self.pending_ask = None;
                        if let Some(agent) = &self.agent_bridge {
                            agent.send(AgentCommand::StopTurn);
                        }
                        if let Some(worker) = &self.voice_worker {
                            worker.send(VoiceCommand::StopSpeaking);
                        }
                        if !self.emergency_stop {
                            self.phase = ReactorPhase::Standby;
                        }
                        self.last_activity = Instant::now();
                        if self.visible {
                            self.visible = false;
                            tasks.push(window::oldest().and_then(|id| {
                                window::set_mode(id, window::Mode::Hidden)
                            }));
                        }
                        continue;
                    }
                    if self.pending_ask.is_some()
                        && let Some(allow) = parse_voice_approval(&heard)
                    {
                        self.pending_ask = None;
                        if let Some(agent) = &self.agent_bridge {
                            agent.send(AgentCommand::AnswerAsk(allow));
                        }
                        self.status_text = if allow { "Allowed" } else { "Denied" }.to_owned();
                        continue;
                    }
                    self.phase = ReactorPhase::Thinking;
                    self.speech_chunker = SentenceChunker::new(48);
                    self.turn_reply_text.clear();
                    self.last_user_text = heard.clone();
                    self.last_ai_text.clear();
                    self.caption_updated_at = Some(Instant::now());
                    self.caption_alpha = 1.0;
                    if let Some(agent) = &self.agent_bridge {
                        agent.send(AgentCommand::SendMessage(heard.clone()));
                    }
                    self.status_text = truncate_pill(&heard, 22);
                }
                VoiceEvent::Speaking(speaking) => {
                    if !self.emergency_stop {
                        self.phase = if speaking {
                            ReactorPhase::Speaking
                        } else {
                            ReactorPhase::Standby
                        };
                        self.status_text = if speaking {
                            "Speaking...".to_owned()
                        } else {
                            "Say \"Hey Jarvis\"".to_owned()
                        };
                    }
                }
                VoiceEvent::Listening(listening) => {
                    if !self.emergency_stop {
                        if listening {
                            self.phase = ReactorPhase::Listening;
                            self.status_text = "Listening...".to_owned();
                        } else if self.phase == ReactorPhase::Listening {
                            self.phase = ReactorPhase::Standby;
                            self.status_text = "Say \"Hey Jarvis\"".to_owned();
                        }
                    }
                    self.last_activity = Instant::now();
                }
            }
        }
        Task::batch(tasks)
    }

    /// Speaks a randomized acknowledgement after the wake word and arms
    /// follow-up listening once the line finishes playing.
    fn greet_wake(&mut self) {
        let reply = self.wake_greeter.next_reply();
        self.status_text = truncate_pill(reply, 24);
        self.last_ai_text = reply.to_owned();
        self.caption_updated_at = Some(Instant::now());
        self.caption_alpha = 1.0;
        if let Some(worker) = &self.voice_worker {
            worker.send(VoiceCommand::Speak(reply.to_owned()));
            worker.send(VoiceCommand::TurnFinished {
                expect_reply: true,
            });
        }
    }

    fn poll_agent_events(&mut self) {
        let events = match &self.agent_bridge {
            Some(agent) => agent.drain_events(),
            None => return,
        };
        for event in events {
            match event {
                AgentEvent::Connected(model) => {
                    self.status_text = truncate_pill(&model, 22);
                }
                AgentEvent::Status(_) => {}
                AgentEvent::TextDelta(delta) => {
                    self.turn_reply_text.push_str(&delta);
                    self.last_ai_text.push_str(&delta);
                    self.caption_updated_at = Some(Instant::now());
                    self.caption_alpha = 1.0;
                    if let Some(worker) = &self.voice_worker {
                        for sentence in self.speech_chunker.push(&delta) {
                            worker.send(VoiceCommand::Speak(sentence));
                        }
                    }
                }
                AgentEvent::TurnFinished => {
                    let expect_reply = reply_expects_follow_up(&self.turn_reply_text);
                    self.turn_reply_text.clear();
                    if let Some(tail) = self.speech_chunker.flush()
                        && let Some(worker) = &self.voice_worker
                    {
                        worker.send(VoiceCommand::Speak(tail));
                    }
                    if let Some(worker) = &self.voice_worker {
                        worker.send(VoiceCommand::TurnFinished { expect_reply });
                    }
                    if !self.emergency_stop {
                        self.phase = ReactorPhase::Standby;
                    }
                }
                AgentEvent::ToolStarted { name, .. } => {
                    self.status_text = truncate_pill(&format!("Running {name}..."), 24);
                }
                AgentEvent::ToolFinished { .. } => {}
                AgentEvent::AskPrompt { title, .. } => {
                    self.pending_ask = Some(title.clone());
                    if let Some(worker) = &self.voice_worker {
                        worker.send(VoiceCommand::Speak(format!(
                            "{title}. Say yes to allow or no to deny."
                        )));
                        worker.send(VoiceCommand::TurnFinished {
                            expect_reply: true,
                        });
                    }
                }
                AgentEvent::AskCleared => {
                    self.pending_ask = None;
                }
                AgentEvent::MemoryLearned(_) => {}
                AgentEvent::Error(err) => {
                    self.status_text = truncate_pill(&err, 22);
                }
            }
        }
    }
}

fn truncate_pill(input: &str, max_chars: usize) -> String {
    let trimmed = input.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_owned();
    }
    let mut out: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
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
/// Launches the frameless, transparent, always-on-top floating J.A.R.V.I.S. orb HUD.
pub fn run_floating_hud(home: PortableHome) -> iced::Result {
    home.ensure_dirs();
    jarvis_desktop::config::set_audit_logs_dir(home.logs_dir());
    let saved = load_hud_placement(&home);
    let position = saved
        .point()
        .map_or(Position::Centered, Position::Specific);

    iced::application(
        move || FloatingHudApp::new(home.clone()),
        FloatingHudApp::update,
        FloatingHudApp::view,
    )
    .title(FloatingHudApp::title)
    .subscription(FloatingHudApp::subscription)
    .theme(crate::theme::stark_theme())
    .style(|_state, _theme| iced::theme::Style {
        background_color: Color::TRANSPARENT,
        text_color: TEXT_PRIMARY,
    })
    .window(hud_window_settings(position, true))
    .run()
}
