//! Frameless, transparent, always-on-top floating holographic orb HUD.
//!
//! Mirrors the previous project's `mini_hud.rs` orb feel (bloom-in ease curve,
//! breathing speaking scale, draggable frameless viewport, persisted
//! `hud_state.toml` placement, hover quick-actions) on Iced 0.14.

use std::f32::consts::{PI, TAU};
use std::path::PathBuf;
use std::time::Duration;

use iced::widget::canvas::{self, Frame, Geometry, Path, Program, Stroke};
use iced::widget::{Space, button, column, container, mouse_area, row, text};
use iced::window::{self, Level, Position};
use iced::{Alignment, Background, Border, Color, Element, Length, Point, Rectangle, Renderer, Size, Subscription, Task, Theme, mouse, time};
use jarvis_desktop::desktop_control;
use jarvis_voice::worker::spawn_voice_worker;
use jarvis_voice::{
    SentenceChunker, VoiceCommand, VoiceEvent, VoiceHandle, parse_voice_approval,
};
use serde::{Deserialize, Serialize};

use crate::agent_bridge::{AgentCommand, AgentEvent, AgentHandle, spawn_agent_bridge};
use crate::arc_reactor::ReactorPhase;
use crate::settings_io::{JarvisGuiConfig, PortableHome, load_gui_config};
use crate::theme::{CYAN_CORE, GREEN_OK, RED_DANGER, TEXT_MUTED, TEXT_PRIMARY, badge_style, danger_button, ghost_button, primary_button};

/// Compact frameless viewport width (logical px).
pub const ORB_VIEWPORT_WIDTH: f32 = 210.0;
/// Compact frameless viewport height (logical px) leaving room for hover controls.
pub const ORB_VIEWPORT_HEIGHT: f32 = 248.0;
/// Fraction of the orb canvas used for the main holographic sphere radius.
pub const ORB_RADIUS_FRACTION: f32 = 0.34;

/// Uniform 360-degree radial scale factor while listening or speaking.
pub fn speaking_scale_factor(phase: ReactorPhase, voice_level: f32) -> f32 {
    if matches!(phase, ReactorPhase::Speaking | ReactorPhase::Listening) {
        0.82 + 0.36 * voice_level.clamp(0.0, 1.0)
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
    1.0 - (1.0 - p).powf(2.4)
}

/// Scale curve for the orb presence transition: elastic bloom on open, smooth shrink on close.
pub fn orb_presence_radius_factor(presence: f32, appearing: bool) -> f32 {
    let p = presence.clamp(0.0, 1.0);
    if appearing {
        0.50 + 0.50 * orb_open_ease_back(p)
    } else {
        0.46 + 0.54 * p.powf(0.72)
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

/// Messages driving the floating HUD viewport.
#[derive(Debug, Clone)]
pub enum HudMessage {
    Tick,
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
    phase: ReactorPhase,
    angle: f32,
    pulse: f32,
    presence: f32,
    voice_level: f32,
    hovered: bool,
    controls_pinned: bool,
    emergency_stop: bool,
    status_text: String,
}

impl FloatingHudApp {
    /// Initializes the floating HUD and starts the local voice/wake-word worker.
    pub fn new(home: PortableHome) -> (Self, Task<HudMessage>) {
        home.ensure_dirs();
        jarvis_desktop::config::set_audit_logs_dir(home.logs_dir());
        let config = load_gui_config(&home);
        let models_root = config.voice.resolve_models_dir(Some(home.root()));
        jarvis_voice::config::set_openvino_cache_dir(models_root.join("openvino_cache"));
        let (voice_worker, status_text) =
            match spawn_voice_worker(config.voice.clone(), models_root, None) {
                Ok(handle) => (Some(handle), "Say \"Hey Jarvis\"".to_owned()),
                Err(err) => (None, format!("Voice off: {err}")),
            };

        let agent_bridge = spawn_agent_bridge(home.clone()).ok();

        let app = Self {
            home,
            config,
            voice_worker,
            agent_bridge,
            pending_ask: None,
            speech_chunker: SentenceChunker::new(48),
            phase: ReactorPhase::Standby,
            angle: 0.0,
            pulse: 0.0,
            presence: 0.0,
            voice_level: 0.25,
            hovered: false,
            controls_pinned: false,
            emergency_stop: desktop_control::emergency_stop_requested(),
            status_text,
        };
        (app, Task::none())
    }

    pub fn title(&self) -> String {
        "J.A.R.V.I.S. HUD".to_owned()
    }

    pub fn subscription(&self) -> Subscription<HudMessage> {
        let tick = time::every(Duration::from_millis(16)).map(|_| HudMessage::Tick);
        let moves = window::events().filter_map(|(_id, event)| match event {
            window::Event::Moved(pos) => Some(HudMessage::Moved(pos)),
            _ => None,
        });
        Subscription::batch([tick, moves])
    }

    pub fn update(&mut self, message: HudMessage) -> Task<HudMessage> {
        match message {
            HudMessage::Tick => {
                let dt = 0.016f32;
                self.presence = (self.presence + dt * 2.4).min(1.0);
                self.angle = (self.angle + dt * self.phase.rotation_speed()) % TAU;
                self.pulse = (self.pulse + dt * 3.0) % TAU;
                // Smooth synthetic breathing level while speaking/listening.
                let target_level = match self.phase {
                    ReactorPhase::Speaking => 0.48 + 0.32 * (self.pulse * 2.3).sin().abs(),
                    ReactorPhase::Listening => 0.35 + 0.22 * (self.pulse * 1.7).sin().abs(),
                    _ => 0.0,
                };
                self.voice_level += (target_level - self.voice_level) * 0.16;
                self.poll_voice_events();
                self.poll_agent_events();
            }
            HudMessage::StartDrag => return window::oldest().and_then(window::drag),
            HudMessage::ListenNow => {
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
                let _ = save_hud_placement(
                    &self.home,
                    HudPlacement {
                        x: Some(pos.x),
                        y: Some(pos.y),
                    },
                );
            }
            HudMessage::Close => {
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
        let orb = canvas::Canvas::new(FloatingOrbCanvas {
            phase: self.phase,
            angle: self.angle,
            pulse: self.pulse,
            presence: self.presence,
            voice_level: self.voice_level,
        })
        .width(ORB_VIEWPORT_WIDTH)
        .height(176.0);

        let interactive_orb = mouse_area(orb)
            .on_press(HudMessage::StartDrag)
            .on_double_click(HudMessage::ListenNow)
            .on_right_press(HudMessage::ToggleControls);

        let accent = self.phase.accent_color();
        let show_controls = self.hovered || self.controls_pinned || self.emergency_stop;

        let pill: Element<'_, HudMessage> = container(
            text(&self.status_text).size(11).color(if self.emergency_stop {
                RED_DANGER
            } else {
                accent
            }),
        )
        .padding([3, 10])
        .style(badge_style(if self.emergency_stop {
            RED_DANGER
        } else {
            accent
        }))
        .into();

        let footer: Element<'_, HudMessage> = if let Some(ask_title) = &self.pending_ask {
            column![
                container(text(truncate_pill(ask_title, 26)).size(10).color(TEXT_PRIMARY))
                    .padding([3, 8])
                    .style(badge_style(crate::theme::AMBER)),
                row![
                    button(text("Allow").size(10))
                        .on_press(HudMessage::AnswerAsk(true))
                        .padding([3, 10])
                        .style(primary_button),
                    button(text("Deny").size(10))
                        .on_press(HudMessage::AnswerAsk(false))
                        .padding([3, 10])
                        .style(danger_button),
                ]
                .spacing(6),
            ]
            .spacing(4)
            .align_x(Alignment::Center)
            .into()
        } else if show_controls {
            let muted = self.voice_worker.as_ref().is_some_and(VoiceHandle::is_muted);
            column![
                pill,
                container(
                    row![
                        button(text("Mic").size(10))
                            .on_press(HudMessage::ListenNow)
                            .padding([3, 7])
                            .style(primary_button),
                        button(text(if muted { "Unm" } else { "Mute" }).size(10))
                            .on_press(HudMessage::ToggleMute)
                            .padding([3, 7])
                            .style(ghost_button),
                        button(text("Stop").size(10))
                            .on_press(HudMessage::StopSpeaking)
                            .padding([3, 7])
                            .style(ghost_button),
                        button(text("!").size(10))
                            .on_press(HudMessage::ToggleEmergencyStop)
                            .padding([3, 7])
                            .style(danger_button),
                        button(text("x").size(10))
                            .on_press(HudMessage::Close)
                            .padding([3, 7])
                            .style(ghost_button),
                    ]
                    .spacing(4)
                    .align_y(Alignment::Center),
                )
                .padding([4, 6])
                .style(|_theme: &Theme| container::Style {
                    background: Some(Background::Color(Color::from_rgba(0.03, 0.05, 0.09, 0.78))),
                    border: Border {
                        color: Color::from_rgba(CYAN_CORE.r, CYAN_CORE.g, CYAN_CORE.b, 0.35),
                        width: 1.0,
                        radius: 999.0.into(),
                    },
                    text_color: Some(TEXT_PRIMARY),
                    ..container::Style::default()
                }),
            ]
            .spacing(4)
            .align_x(Alignment::Center)
            .into()
        } else {
            column![Space::new().height(4), pill]
                .align_x(Alignment::Center)
                .into()
        };

        let root = column![interactive_orb, footer]
            .width(Length::Fill)
            .height(Length::Fill)
            .align_x(Alignment::Center);

        mouse_area(root)
            .on_enter(HudMessage::HoverChanged(true))
            .on_exit(HudMessage::HoverChanged(false))
            .into()
    }

    fn poll_voice_events(&mut self) {
        let events = match &self.voice_worker {
            Some(worker) => worker.drain_events(),
            None => return,
        };
        for event in events {
            match event {
                VoiceEvent::Status(_) => {}
                VoiceEvent::Warning(msg) => {
                    self.status_text = truncate_pill(&msg, 24);
                }
                VoiceEvent::Wake { label, .. } => {
                    self.phase = ReactorPhase::Listening;
                    self.status_text = format!("Wake: {label}");
                }
                VoiceEvent::BargeIn { .. } => {
                    self.phase = ReactorPhase::Listening;
                    self.speech_chunker = SentenceChunker::new(48);
                    if let Some(agent) = &self.agent_bridge {
                        agent.send(AgentCommand::StopTurn);
                    }
                    self.status_text = "Listening...".to_owned();
                }
                VoiceEvent::Utterance(heard) => {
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
            }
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
                    if let Some(worker) = &self.voice_worker {
                        for sentence in self.speech_chunker.push(&delta) {
                            worker.send(VoiceCommand::Speak(sentence));
                        }
                    }
                }
                AgentEvent::TurnFinished => {
                    if let Some(tail) = self.speech_chunker.flush()
                        && let Some(worker) = &self.voice_worker
                    {
                        worker.send(VoiceCommand::Speak(tail));
                    }
                    if let Some(worker) = &self.voice_worker {
                        worker.send(VoiceCommand::TurnFinished);
                    }
                    if !self.emergency_stop {
                        self.phase = ReactorPhase::Standby;
                    }
                }
                AgentEvent::AskPrompt { title, .. } => {
                    self.pending_ask = Some(title.clone());
                    if let Some(worker) = &self.voice_worker {
                        worker.send(VoiceCommand::Speak(format!(
                            "{title}. Say yes to allow or no to deny."
                        )));
                        worker.send(VoiceCommand::ListenNow { timeout_ms: 8000 });
                    }
                }
                AgentEvent::AskCleared => {
                    self.pending_ask = None;
                }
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
pub struct FloatingOrbCanvas {
    pub phase: ReactorPhase,
    pub angle: f32,
    pub pulse: f32,
    pub presence: f32,
    pub voice_level: f32,
}

impl<Message> Program<Message> for FloatingOrbCanvas {
    type State = ();

    fn draw(
        &self,
        _state: &Self::State,
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let center = frame.center();
        let alpha = orb_reveal_alpha(self.presence);
        let bloom = orb_presence_radius_factor(self.presence, true);
        let speak_scale = speaking_scale_factor(self.phase, self.voice_level);
        let base_r = bounds.width.min(bounds.height) * ORB_RADIUS_FRACTION;
        let r = (base_r * bloom * speak_scale).max(8.0);
        let accent = self.phase.accent_color();
        let pulse_wave = (self.pulse.sin() * 0.5 + 0.5).clamp(0.0, 1.0);

        // Volumetric radial halo fading to alpha 0 well before the viewport edge.
        for ring in (1..=6).rev() {
            let t = ring as f32 / 6.0;
            let halo_r = r * (1.0 + t * 0.52);
            let halo_a = (1.0 - t) * (0.14 + pulse_wave * 0.08) * alpha;
            frame.fill(
                &Path::circle(center, halo_r),
                Color::from_rgba(accent.r, accent.g, accent.b, halo_a),
            );
        }

        // Translucent dark-glass backing circle so the cyan rings pop over light wallpapers.
        frame.fill(
            &Path::circle(center, r * 0.96),
            Color::from_rgba(0.02, 0.05, 0.10, 0.62 * alpha),
        );

        // Outer fine reticle ring.
        frame.stroke(
            &Path::circle(center, r * 1.06),
            Stroke::default()
                .with_color(Color::from_rgba(accent.r, accent.g, accent.b, 0.36 * alpha))
                .with_width(1.2),
        );

        // Rotating 6-segment Stark outer ring.
        let outer_segments = 6;
        for i in 0..outer_segments {
            let start = self.angle + (i as f32) * (TAU / outer_segments as f32);
            let end = start + (TAU / outer_segments as f32) * 0.56;
            draw_arc_polyline(
                &mut frame,
                center,
                r * 0.88,
                start,
                end,
                16,
                Stroke::default()
                    .with_color(Color::from_rgba(accent.r, accent.g, accent.b, 0.90 * alpha))
                    .with_width(3.4),
            );
        }

        // 10 radial coils.
        let coils = 10;
        let inner_coil = r * 0.54;
        let outer_coil = r * 0.76;
        for i in 0..coils {
            let a = self.angle * 0.45 + (i as f32) * (TAU / coils as f32);
            let p1 = Point::new(center.x + a.cos() * inner_coil, center.y + a.sin() * inner_coil);
            let p2 = Point::new(center.x + a.cos() * outer_coil, center.y + a.sin() * outer_coil);
            frame.stroke(
                &Path::line(p1, p2),
                Stroke::default()
                    .with_color(Color::from_rgba(accent.r, accent.g, accent.b, 0.82 * alpha))
                    .with_width(4.2),
            );
        }

        // Counter-rotating inner dashed ring.
        let inner_segments = 12;
        for i in 0..inner_segments {
            let start = -self.angle * 1.55 + (i as f32) * (TAU / inner_segments as f32);
            let end = start + (PI / inner_segments as f32) * 1.08;
            draw_arc_polyline(
                &mut frame,
                center,
                r * 0.44,
                start,
                end,
                6,
                Stroke::default()
                    .with_color(Color::from_rgba(accent.r, accent.g, accent.b, 0.75 * alpha))
                    .with_width(1.8),
            );
        }

        // Pulsing inner core.
        frame.fill(
            &Path::circle(center, r * (0.31 + pulse_wave * 0.05)),
            Color::from_rgba(accent.r, accent.g, accent.b, 0.42 * alpha),
        );
        frame.fill(
            &Path::circle(center, r * 0.22),
            Color::from_rgba(accent.r, accent.g, accent.b, 0.94 * alpha),
        );
        frame.fill(
            &Path::circle(center, r * 0.12),
            Color::from_rgba(0.96, 0.99, 1.0, 0.96 * alpha),
        );

        vec![frame.into_geometry()]
    }
}

fn draw_arc_polyline(
    frame: &mut Frame,
    center: Point,
    radius: f32,
    start: f32,
    end: f32,
    steps: usize,
    stroke: Stroke<'_>,
) {
    let steps = steps.max(2);
    let path = Path::new(|builder| {
        for idx in 0..=steps {
            let t = idx as f32 / steps as f32;
            let angle = start + (end - start) * t;
            let pt = Point::new(
                center.x + angle.cos() * radius,
                center.y + angle.sin() * radius,
            );
            if idx == 0 {
                builder.move_to(pt);
            } else {
                builder.line_to(pt);
            }
        }
    });
    frame.stroke(&path, stroke);
}

/// Launches the frameless, transparent, always-on-top floating J.A.R.V.I.S. orb HUD.
pub fn run_floating_hud(home: PortableHome) -> iced::Result {
    home.ensure_dirs();
    jarvis_desktop::config::set_audit_logs_dir(home.logs_dir());
    let saved = load_hud_placement(&home);
    let position = saved
        .point()
        .map_or(Position::Centered, Position::Specific);

    // Keep unused warning away for `TEXT_MUTED` / `GREEN_OK` theme imports.
    let _ = (TEXT_MUTED, GREEN_OK);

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
    .window(window::Settings {
        size: Size::new(ORB_VIEWPORT_WIDTH, ORB_VIEWPORT_HEIGHT),
        position,
        decorations: false,
        transparent: true,
        resizable: false,
        level: Level::AlwaysOnTop,
        ..window::Settings::default()
    })
    .run()
}
