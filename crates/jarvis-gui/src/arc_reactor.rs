//! Animated Stark Arc Reactor canvas widget.

use std::f32::consts::{PI, TAU};

use iced::widget::canvas::{self, Frame, Geometry, Path, Program, Stroke};
use iced::{Color, Point, Rectangle, Renderer, Theme, mouse};

use crate::theme::SLATE_MUTED;

/// Visual state driving the Arc Reactor's color, rotation speed, and pulse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReactorPhase {
    Standby,
    Listening,
    Thinking,
    Speaking,
    Error,
    Muted,
    EmergencyStop,
}

impl ReactorPhase {
    /// Human-readable uppercase status label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Standby => "STANDBY",
            Self::Listening => "LISTENING",
            Self::Thinking => "THINKING",
            Self::Speaking => "SPEAKING",
            Self::Error => "ERROR",
            Self::Muted => "MUTED",
            Self::EmergencyStop => "EMERGENCY STOP",
        }
    }

    /// Primary holographic color for this phase (cobalt standby, cyan listening, amber thinking, emerald speaking, red error).
    pub fn accent_color(self) -> Color {
        match self {
            Self::Standby => Color::from_rgb(0.22, 0.74, 0.97),
            Self::Listening => Color::from_rgb(0.00, 0.90, 1.00),
            Self::Thinking => Color::from_rgb(0.96, 0.62, 0.04),
            Self::Speaking => Color::from_rgb(0.06, 0.73, 0.51),
            Self::Error | Self::EmergencyStop => Color::from_rgb(0.94, 0.27, 0.27),
            Self::Muted => SLATE_MUTED,
        }
    }

    /// Secondary complementary color used for the dual-tone neural mesh orb.
    pub fn secondary_color(self) -> Color {
        match self {
            Self::Standby => Color::from_rgb(0.15, 0.39, 0.92),
            Self::Listening => Color::from_rgb(0.02, 0.71, 0.83),
            Self::Thinking => Color::from_rgb(0.92, 0.35, 0.05),
            Self::Speaking => Color::from_rgb(0.18, 0.83, 0.75),
            Self::Error | Self::EmergencyStop => Color::from_rgb(0.98, 0.45, 0.09),
            Self::Muted => Color::from_rgb(0.28, 0.33, 0.41),
        }
    }

    /// Angular speed multiplier for the outer tech ring.
    pub fn rotation_speed(self) -> f32 {
        match self {
            Self::Standby => 0.35,
            Self::Listening => 1.15,
            Self::Thinking => 1.95,
            Self::Speaking => 1.50,
            Self::Error => 0.90,
            Self::Muted => 0.08,
            Self::EmergencyStop => 0.0,
        }
    }
}

/// Iced `canvas::Program` rendering a rotating holographic Arc Reactor.
pub struct ArcReactorCanvas {
    pub phase: ReactorPhase,
    pub angle: f32,
    pub pulse: f32,
}

impl<Message> Program<Message> for ArcReactorCanvas {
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
        let max_r = (bounds.width.min(bounds.height) * 0.44).max(24.0);
        let accent = self.phase.accent_color();
        let pulse_wave = (self.pulse.sin() * 0.5 + 0.5).clamp(0.0, 1.0);

        // Soft outer halo.
        let halo_alpha = 0.07 + pulse_wave * 0.09;
        frame.fill(
            &Path::circle(center, max_r * (0.94 + pulse_wave * 0.06)),
            Color::from_rgba(accent.r, accent.g, accent.b, halo_alpha),
        );

        // Outer structural ring.
        frame.stroke(
            &Path::circle(center, max_r * 0.90),
            Stroke::default()
                .with_color(Color::from_rgba(accent.r, accent.g, accent.b, 0.45))
                .with_width(2.0),
        );

        // Rotating outer arc segments (6 precision ticks).
        let outer_segments = 6;
        for i in 0..outer_segments {
            let start = self.angle + (i as f32) * (TAU / outer_segments as f32);
            let end = start + (TAU / outer_segments as f32) * 0.58;
            draw_arc_polyline(
                &mut frame,
                center,
                max_r * 0.80,
                start,
                end,
                16,
                Stroke::default()
                    .with_color(Color::from_rgba(accent.r, accent.g, accent.b, 0.82))
                    .with_width(4.0),
            );
        }

        // 10 radial coil segments (classic Mark III/VI silhouette).
        let coils = 10;
        let coil_inner = max_r * 0.50;
        let coil_outer = max_r * 0.70;
        for i in 0..coils {
            let a = self.angle * 0.4 + (i as f32) * (TAU / coils as f32);
            let p1 = Point::new(center.x + a.cos() * coil_inner, center.y + a.sin() * coil_inner);
            let p2 = Point::new(center.x + a.cos() * coil_outer, center.y + a.sin() * coil_outer);
            frame.stroke(
                &Path::line(p1, p2),
                Stroke::default()
                    .with_color(Color::from_rgba(accent.r, accent.g, accent.b, 0.78))
                    .with_width(5.5),
            );
        }

        // Counter-rotating inner dashed ring.
        let inner_segments = 12;
        for i in 0..inner_segments {
            let start = -self.angle * 1.4 + (i as f32) * (TAU / inner_segments as f32);
            let end = start + (PI / inner_segments as f32) * 1.1;
            draw_arc_polyline(
                &mut frame,
                center,
                max_r * 0.42,
                start,
                end,
                6,
                Stroke::default()
                    .with_color(Color::from_rgba(accent.r, accent.g, accent.b, 0.65))
                    .with_width(2.0),
            );
        }

        // Pulsing core glow + bright inner core.
        let core_r = max_r * (0.28 + pulse_wave * 0.04);
        frame.fill(
            &Path::circle(center, core_r),
            Color::from_rgba(accent.r, accent.g, accent.b, 0.35),
        );
        frame.fill(
            &Path::circle(center, max_r * 0.21),
            Color::from_rgba(accent.r, accent.g, accent.b, 0.90),
        );
        frame.fill(
            &Path::circle(center, max_r * 0.12),
            Color::from_rgba(0.95, 0.99, 1.0, 0.92),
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

/// Convenience helper for referencing `canvas::Canvas` types.
pub fn reactor_canvas<'a, Message: 'a>(
    phase: ReactorPhase,
    angle: f32,
    pulse: f32,
) -> canvas::Canvas<ArcReactorCanvas, Message> {
    canvas::Canvas::new(ArcReactorCanvas {
        phase,
        angle,
        pulse,
    })
}
