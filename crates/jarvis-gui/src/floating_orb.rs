//! Port of the original Jarvis floating orb (`mini_hud.rs` + `arc_reactor.rs`)
//! to an Iced 0.14 canvas, preserving the exact animation curves, palette,
//! topology, telemetry reticle, and voice-reactive matrix sphere.

#![allow(clippy::indexing_slicing)]

use std::f32::consts::{PI, TAU};
use std::sync::OnceLock;

use iced::widget::canvas::{Frame, Path, Stroke};
use iced::{Color, Point, Rectangle};

use crate::arc_reactor::ReactorPhase;
use crate::floating_hud::{
    ORB_RADIUS_FRACTION, orb_presence_radius_factor, orb_reveal_alpha, speaking_scale_factor,
};

#[derive(Clone, Copy)]
struct Vec3 {
    x: f32,
    y: f32,
    z: f32,
}

impl Vec3 {
    fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    fn normalized(self) -> Self {
        let len = (self.x * self.x + self.y * self.y + self.z * self.z).sqrt().max(1e-6);
        Self::new(self.x / len, self.y / len, self.z / len)
    }

    fn rotate_x(self, angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self::new(self.x, self.y * c - self.z * s, self.y * s + self.z * c)
    }

    fn rotate_y(self, angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self::new(self.x * c + self.z * s, self.y, -self.x * s + self.z * c)
    }

    fn rotate_z(self, angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self::new(self.x * c - self.y * s, self.x * s + self.y * c, self.z)
    }
}

#[derive(Clone, Copy)]
struct Projected {
    pos: Point,
    z: f32,
    scale: f32,
}

impl Projected {
    const ZERO: Self = Self {
        pos: Point::ORIGIN,
        z: 0.0,
        scale: 0.0,
    };
}

const MAX_OUTER_VERTS: usize = 56;
const MAX_CORE_VERTS: usize = 12;

fn project(v: Vec3, center: Point, radius: f32, fov: f32) -> Projected {
    let denom = (fov - v.z).max(0.8);
    let scale = fov / denom;
    Projected {
        pos: Point::new(center.x + v.x * radius * scale, center.y + v.y * radius * scale),
        z: v.z,
        scale,
    }
}

struct MatrixTopology {
    outer_verts: Vec<Vec3>,
    outer_edges: Vec<(usize, usize, f32)>,
    core_verts: Vec<Vec3>,
    core_edges: Vec<(usize, usize)>,
}

fn fibonacci_sphere(count: usize) -> Vec<Vec3> {
    let golden_angle = PI * (3.0 - 5.0f32.sqrt());
    (0..count)
        .map(|i| {
            let y = 1.0 - (i as f32 / (count.saturating_sub(1).max(1)) as f32) * 2.0;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden_angle * i as f32;
            Vec3::new(theta.cos() * r, y, theta.sin() * r).normalized()
        })
        .collect()
}

fn icosahedron() -> (Vec<Vec3>, Vec<(usize, usize)>) {
    let phi = (1.0 + 5.0f32.sqrt()) * 0.5;
    let raw = [
        (-1.0, phi, 0.0),
        (1.0, phi, 0.0),
        (-1.0, -phi, 0.0),
        (1.0, -phi, 0.0),
        (0.0, -1.0, phi),
        (0.0, 1.0, phi),
        (0.0, -1.0, -phi),
        (0.0, 1.0, -phi),
        (phi, 0.0, -1.0),
        (phi, 0.0, 1.0),
        (-phi, 0.0, -1.0),
        (-phi, 0.0, 1.0),
    ];
    let verts: Vec<Vec3> = raw
        .iter()
        .map(|&(x, y, z)| Vec3::new(x, y, z).normalized())
        .collect();

    let mut edges = Vec::new();
    for i in 0..verts.len() {
        for j in (i + 1)..verts.len() {
            let dx = verts[i].x - verts[j].x;
            let dy = verts[i].y - verts[j].y;
            let dz = verts[i].z - verts[j].z;
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            if d < 1.15 {
                edges.push((i, j));
            }
        }
    }
    (verts, edges)
}

fn build_topology(outer_count: usize, max_chord: f32) -> MatrixTopology {
    let outer_verts = fibonacci_sphere(outer_count);
    let mut outer_edges = Vec::new();
    for i in 0..outer_verts.len() {
        for j in (i + 1)..outer_verts.len() {
            let dx = outer_verts[i].x - outer_verts[j].x;
            let dy = outer_verts[i].y - outer_verts[j].y;
            let dz = outer_verts[i].z - outer_verts[j].z;
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            if d < max_chord {
                // Deterministic pseudo-random phase offset per edge for staggered neural pulses.
                let hash = ((i.wrapping_mul(73856093) ^ j.wrapping_mul(19349663)) % 1000) as f32
                    / 1000.0;
                outer_edges.push((i, j, hash));
            }
        }
    }
    let (core_verts, core_edges) = icosahedron();
    MatrixTopology {
        outer_verts,
        outer_edges,
        core_verts,
        core_edges,
    }
}

fn full_topology() -> &'static MatrixTopology {
    static FULL: OnceLock<MatrixTopology> = OnceLock::new();
    FULL.get_or_init(|| build_topology(56, 0.62))
}

fn compact_topology() -> &'static MatrixTopology {
    static COMPACT: OnceLock<MatrixTopology> = OnceLock::new();
    COMPACT.get_or_init(|| build_topology(20, 0.95))
}

fn rgb(r: u8, g: u8, b: u8) -> Color {
    Color::from_rgb(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0)
}

#[derive(Clone, Copy)]
struct MatrixPalette {
    primary: Color,
    secondary: Color,
    hot_core: Color,
}

fn palette_for_phase(phase: ReactorPhase) -> MatrixPalette {
    match phase {
        ReactorPhase::Standby => MatrixPalette {
            primary: rgb(0x38, 0xBD, 0xF8),
            secondary: rgb(0x25, 0x63, 0xEB),
            hot_core: rgb(0xE0, 0xF2, 0xFE),
        },
        ReactorPhase::Listening => MatrixPalette {
            primary: rgb(0x00, 0xF5, 0xFF),
            secondary: rgb(0x06, 0xB6, 0xD4),
            hot_core: rgb(0xEC, 0xFE, 0xFF),
        },
        ReactorPhase::Thinking => MatrixPalette {
            primary: rgb(0xF5, 0x9E, 0x0B),
            secondary: rgb(0xEA, 0x58, 0x0C),
            hot_core: rgb(0xFE, 0xF3, 0xC7),
        },
        ReactorPhase::Speaking => MatrixPalette {
            primary: rgb(0x10, 0xB9, 0x81),
            secondary: rgb(0x2D, 0xD4, 0xBF),
            hot_core: rgb(0xEC, 0xFD, 0xF5),
        },
        ReactorPhase::Muted => MatrixPalette {
            primary: rgb(0x64, 0x74, 0x8B),
            secondary: rgb(0x47, 0x55, 0x69),
            hot_core: rgb(0xCB, 0xD5, 0xE1),
        },
        ReactorPhase::Error | ReactorPhase::EmergencyStop => MatrixPalette {
            primary: rgb(0xEF, 0x44, 0x44),
            secondary: rgb(0xF9, 0x73, 0x16),
            hot_core: rgb(0xFF, 0xE4, 0xE6),
        },
    }
}

fn with_alpha(c: Color, a: f32, global_alpha: f32) -> Color {
    Color::from_rgba(
        c.r,
        c.g,
        c.b,
        ((a.clamp(0.0, 255.0) / 255.0) * global_alpha).clamp(0.0, 1.0),
    )
}

fn mix_color(a: Color, b: Color, t: f32) -> Color {
    let t = t.clamp(0.0, 1.0);
    Color::from_rgb(
        a.r + (b.r - a.r) * t,
        a.g + (b.g - a.g) * t,
        a.b + (b.b - a.b) * t,
    )
}

fn lerp_pos(a: Point, b: Point, t: f32) -> Point {
    Point::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
}

fn color_to_rgb_f32(c: Color) -> [f32; 3] {
    [c.r * 255.0, c.g * 255.0, c.b * 255.0]
}

fn rgb_f32_to_color(rgb: [f32; 3]) -> Color {
    Color::from_rgb(
        rgb[0].clamp(0.0, 255.0) / 255.0,
        rgb[1].clamp(0.0, 255.0) / 255.0,
        rgb[2].clamp(0.0, 255.0) / 255.0,
    )
}

fn damp_rgb(cur: &mut [f32; 3], target: [f32; 3], k: f32) {
    for i in 0..3 {
        cur[i] += (target[i] - cur[i]) * k;
    }
}

fn dynamics_for_phase(phase: ReactorPhase, energy: f32) -> (f32, f32, f32) {
    let e = energy.clamp(0.0, 1.0);
    match phase {
        ReactorPhase::Thinking => (1.85, 1.45, 0.85),
        ReactorPhase::Speaking => (1.25, 1.15, 0.65 + e * 0.35),
        ReactorPhase::Listening => (1.15, 1.05, 0.55 + e * 0.45),
        ReactorPhase::Error | ReactorPhase::EmergencyStop => (1.55, 1.30, 0.75),
        ReactorPhase::Muted => (0.28, 0.25, 0.12),
        ReactorPhase::Standby => (0.55, 0.42, 0.30),
    }
}

/// Continuously interpolated state for the floating holographic orb so phase switches
/// glide smoothly with zero visual snapping, and both user speech (`Listening`) and
/// J.A.R.V.I.S. speech (`Speaking`) drive the same 360-degree voice-reactive animation.
#[derive(Clone, Copy)]
pub struct OrbAnimState {
    pub last_phase: ReactorPhase,
    primary: [f32; 3],
    secondary: [f32; 3],
    hot_core: [f32; 3],
    pub spin_mult: f32,
    pub pulse_speed: f32,
    pub activity: f32,
    pub energy: f32,
    pub spin_phase: f32,
    pub pulse_phase: f32,
    pub voice_pulse: f32,
    pub voice_active: f32,
    pub thinking_active: f32,
    pub orb_scale: f32,
    pub transition_burst: f32,
}

impl OrbAnimState {
    /// Creates the interpolated orb animation state for `phase`.
    pub fn new(phase: ReactorPhase) -> Self {
        let pal = palette_for_phase(phase);
        let (spin_mult, pulse_speed, activity) = dynamics_for_phase(phase, 0.10);
        let voice_target = if matches!(phase, ReactorPhase::Speaking | ReactorPhase::Listening) {
            1.0
        } else {
            0.0
        };
        let think_target = if matches!(phase, ReactorPhase::Thinking) {
            1.0
        } else {
            0.0
        };
        Self {
            last_phase: phase,
            primary: color_to_rgb_f32(pal.primary),
            secondary: color_to_rgb_f32(pal.secondary),
            hot_core: color_to_rgb_f32(pal.hot_core),
            spin_mult,
            pulse_speed,
            activity,
            energy: 0.10,
            spin_phase: 0.0,
            pulse_phase: 0.0,
            voice_pulse: 0.0,
            voice_active: voice_target,
            thinking_active: think_target,
            orb_scale: speaking_scale_factor(phase, 0.0),
            transition_burst: 0.0,
        }
    }

    /// Advances the animation by `dt` seconds with current phase and mic/TTS levels.
    pub fn update(&mut self, dt: f32, phase: ReactorPhase, in_level: f32, out_level: f32) {
        let dt = dt.clamp(0.0, 0.1);
        if phase != self.last_phase {
            self.last_phase = phase;
            self.transition_burst = 1.0;
        } else {
            self.transition_burst = (self.transition_burst - dt / 0.55).max(0.0);
        }

        // Fast-attack, smooth-release voice envelope shared between user mic and Jarvis TTS.
        let raw_voice = match phase {
            ReactorPhase::Speaking => out_level.clamp(0.0, 1.0),
            ReactorPhase::Listening => in_level.clamp(0.0, 1.0).powf(0.75),
            _ => 0.0,
        };
        let env_rate = if raw_voice > self.voice_pulse { 26.0 } else { 11.0 };
        let k_env = 1.0 - (-dt * env_rate).exp();
        self.voice_pulse += (raw_voice - self.voice_pulse) * k_env;

        let target_energy = match phase {
            ReactorPhase::Listening | ReactorPhase::Speaking => self.voice_pulse,
            ReactorPhase::Thinking => 0.48,
            ReactorPhase::Error | ReactorPhase::EmergencyStop => 0.40,
            _ => 0.10,
        };
        let k_smooth = 1.0 - (-dt * 7.5).exp();
        let k_color = 1.0 - (-dt * 5.2).exp();
        let k_scale = 1.0 - (-dt * 10.0).exp();

        let pal = palette_for_phase(phase);
        damp_rgb(&mut self.primary, color_to_rgb_f32(pal.primary), k_color);
        damp_rgb(&mut self.secondary, color_to_rgb_f32(pal.secondary), k_color);
        damp_rgb(&mut self.hot_core, color_to_rgb_f32(pal.hot_core), k_color);

        let (t_spin, t_pulse, t_act) = dynamics_for_phase(phase, target_energy);
        self.spin_mult += (t_spin - self.spin_mult) * k_smooth;
        self.pulse_speed += (t_pulse - self.pulse_speed) * k_smooth;
        self.activity += (t_act - self.activity) * k_smooth;
        self.energy += (target_energy - self.energy) * (1.0 - (-dt * 16.0).exp());

        let voice_target = if matches!(phase, ReactorPhase::Speaking | ReactorPhase::Listening) {
            1.0
        } else {
            0.0
        };
        let think_target = if matches!(phase, ReactorPhase::Thinking) {
            1.0
        } else {
            0.0
        };
        self.voice_active += (voice_target - self.voice_active) * k_smooth;
        self.thinking_active += (think_target - self.thinking_active) * k_smooth;

        let target_scale = speaking_scale_factor(phase, self.voice_pulse);
        self.orb_scale += (target_scale - self.orb_scale) * k_scale;

        self.spin_phase = (self.spin_phase + dt * self.spin_mult) % (TAU * 1000.0);
        self.pulse_phase = (self.pulse_phase + dt * self.pulse_speed) % (TAU * 1000.0);
    }

    fn palette(&self) -> MatrixPalette {
        MatrixPalette {
            primary: rgb_f32_to_color(self.primary),
            secondary: rgb_f32_to_color(self.secondary),
            hot_core: rgb_f32_to_color(self.hot_core),
        }
    }

    /// Current smoothly interpolated palette colors (primary, secondary, hot core).
    pub fn palette_colors(&self) -> (Color, Color, Color) {
        let p = self.palette();
        (p.primary, p.secondary, p.hot_core)
    }
}

/// Pre-builds the cached sphere topologies so the first visible frame never stalls.
pub fn warm_up() {
    let _ = full_topology();
    let _ = compact_topology();
}

/// Draws the exact original floating orb animation into an Iced canvas frame.
pub fn draw_floating_orb(
    frame: &mut Frame,
    bounds: Rectangle,
    anim: &OrbAnimState,
    time: f32,
    presence: f32,
    appearing: bool,
    hovered: bool,
) {
    let presence = presence.clamp(0.0, 1.0);
    let alpha = orb_reveal_alpha(presence);
    if alpha <= 0.001 {
        return;
    }

    let width = bounds.width;
    let height = bounds.height;
    let half = width.min(height) * 0.5;
    let base_radius = width.min(height) * ORB_RADIUS_FRACTION;
    let max_radius = half * 0.82;
    let burst = anim.transition_burst.clamp(0.0, 1.0);
    let kick = 1.0 + 0.045 * burst * (1.0 - burst) * 4.0;
    let bob = (time * 1.55).sin() * 1.15 * presence;
    let center = Point::new(width * 0.5, height * 0.5 + bob);
    let radius = (base_radius
        * orb_presence_radius_factor(presence, appearing)
        * anim.orb_scale
        * kick)
        .min(max_radius);
    let (primary, secondary, hot_core) = anim.palette_colors();
    let hover_boost = if hovered { 1.18 } else { 1.0 };

    // Stark-style segmented orbital arcs framing the sphere.
    let ring_r = (radius * 1.24).min(half * 0.955);
    let spin = anim.spin_phase * 0.44 + time * 0.12;
    for i in 0..3 {
        let start = spin * (1.0 + i as f32 * 0.23) + i as f32 * 2.094_395;
        let sweep = 0.58 + 0.22 * (time * 1.15 + i as f32 * 1.7).sin().abs();
        let ring_a = (42.0 + anim.energy * 58.0 + burst * 100.0) * hover_boost;
        let arc_r = ring_r * (1.0 - i as f32 * 0.045);
        let arc_col = if i == 1 { secondary } else { primary };
        draw_arc(
            frame,
            center,
            arc_r,
            start,
            sweep,
            1.1 + i as f32 * 0.1,
            with_alpha(arc_col, ring_a, alpha),
        );
        let end = start + sweep;
        let head = Point::new(
            center.x + end.cos() * arc_r,
            center.y + end.sin() * arc_r,
        );
        frame.fill(
            &Path::circle(head, 1.35),
            with_alpha(hot_core, (110.0 + burst * 100.0) * hover_boost, alpha),
        );
    }

    // Fine orbital dust motes drifting around the hologram.
    for i in 0..14 {
        let seed = i as f32 * 0.618_034 + 0.37;
        let frac = (seed * 3.17).fract();
        let speed = 0.16 + frac * 0.28;
        let ang = time * speed * 1.9 + seed * TAU;
        let orbit_r = (radius * (1.10 + 0.16 * frac)).min(half * 0.94);
        let p = Point::new(
            center.x + ang.cos() * orbit_r,
            center.y + ang.sin() * orbit_r,
        );
        let depth = ((ang.sin() + 1.0) * 0.5).clamp(0.0, 1.0);
        let twinkle = 0.55 + 0.45 * (time * 2.1 + i as f32 * 1.37).sin();
        let size = 0.8 + depth * 0.85;
        let col = mix_color(primary, hot_core, 0.35 + depth * 0.45);
        frame.fill(
            &Path::circle(p, size),
            with_alpha(
                col,
                (35.0 + depth * 95.0) * twinkle * (0.75 + burst * 0.5),
                alpha,
            ),
        );
    }

    // Open: ignition flash + expanding bloom ring as the orb materializes.
    if appearing && presence < 0.995 {
        let p = presence.clamp(0.0, 1.0);
        let ring_r = (base_radius * (0.38 + 0.98 * p.powf(0.72))).min(half * 0.95);
        let ring_a = (1.0 - p).powf(1.35) * 185.0 * (p * 5.0).clamp(0.0, 1.0);
        frame.stroke(
            &Path::circle(center, ring_r),
            Stroke::default()
                .with_color(with_alpha(hot_core, ring_a, alpha))
                .with_width(1.3 + (1.0 - p) * 1.4),
        );
        frame.stroke(
            &Path::circle(center, ring_r * 0.94),
            Stroke::default()
                .with_color(with_alpha(primary, ring_a * 0.55, alpha))
                .with_width(0.8),
        );
        let flash = (1.0 - p).powf(2.2) * 105.0 * (p * 8.0).clamp(0.0, 1.0);
        frame.fill(
            &Path::circle(center, radius * 0.52),
            with_alpha(hot_core, flash, alpha),
        );
    }

    // Close: expanding dissolve ring while the core contracts and fades.
    if !appearing && presence > 0.005 {
        let p = presence.clamp(0.0, 1.0);
        let q = 1.0 - p;
        let ring_r = (base_radius * (0.98 + 0.36 * q.powf(0.75))).min(half * 0.95);
        let ring_a = p.powf(1.25) * 155.0;
        frame.stroke(
            &Path::circle(center, ring_r),
            Stroke::default()
                .with_color(with_alpha(hot_core, ring_a, alpha))
                .with_width(1.0 + p * 1.2),
        );
        frame.stroke(
            &Path::circle(center, ring_r * 0.90),
            Stroke::default()
                .with_color(with_alpha(primary, ring_a * 0.55, alpha))
                .with_width(0.8),
        );
    }

    // Mode switch: counter-rotating sweep arcs synchronized with the phase burst.
    if burst > 0.005 {
        let e = 1.0 - burst;
        let sweep_r = (radius * 1.30).min(half * 0.965);
        let base_ang = anim.spin_phase * 1.05 + e * 2.4;
        let arc_a = burst.powf(1.15) * 225.0;
        draw_arc(
            frame,
            center,
            sweep_r,
            base_ang,
            0.95,
            2.4,
            with_alpha(hot_core, arc_a, alpha),
        );
        draw_arc(
            frame,
            center,
            sweep_r,
            base_ang + PI,
            0.95,
            2.4,
            with_alpha(primary, arc_a * 0.8, alpha),
        );
        frame.stroke(
            &Path::circle(center, sweep_r),
            Stroke::default()
                .with_color(with_alpha(primary, arc_a * 0.35, alpha))
                .with_width(0.9),
        );
    }

    draw_matrix(frame, center, radius, time, anim, hovered, alpha);
}

fn draw_arc(
    frame: &mut Frame,
    center: Point,
    radius: f32,
    start_angle: f32,
    sweep: f32,
    width: f32,
    color: Color,
) {
    if radius <= 0.5 || sweep.abs() < 0.01 {
        return;
    }
    let segments = ((sweep.abs() / TAU) * 64.0).ceil().clamp(6.0, 72.0) as usize;
    let path = Path::new(|builder| {
        for i in 0..=segments {
            let angle = start_angle + sweep * (i as f32 / segments as f32);
            let p = Point::new(
                center.x + angle.cos() * radius,
                center.y + angle.sin() * radius,
            );
            if i == 0 {
                builder.move_to(p);
            } else {
                builder.line_to(p);
            }
        }
    });
    frame.stroke(
        &path,
        Stroke::default().with_color(color).with_width(width),
    );
}

fn draw_matrix(
    frame: &mut Frame,
    center: Point,
    radius: f32,
    time: f32,
    anim: &OrbAnimState,
    hovered: bool,
    alpha: f32,
) {
    let is_full = radius >= 34.0;
    let topo = if is_full {
        full_topology()
    } else {
        compact_topology()
    };
    let pal = anim.palette();
    let e = anim.energy.clamp(0.0, 1.0);
    let activity = anim.activity;
    let spin_phase = anim.spin_phase;
    let pulse_phase = anim.pulse_phase;
    let voice_active = anim.voice_active.clamp(0.0, 1.0);
    let voice_pulse = anim.voice_pulse.clamp(0.0, 1.0);
    let thinking_active = anim.thinking_active.clamp(0.0, 1.0);
    let burst = anim.transition_burst.clamp(0.0, 1.0);

    let rot_y = spin_phase * 0.42;
    let rot_x = 0.28 + (spin_phase * 0.23).sin() * 0.24;
    let rot_z = (spin_phase * 0.17).cos() * 0.15;
    let fov = 3.2;

    let speech_expand = voice_active * voice_pulse * 0.16 + burst * 0.035;
    let scan_y = (spin_phase * 1.15).sin() * 0.95;

    let outer_len = topo.outer_verts.len().min(MAX_OUTER_VERTS);
    let mut projected_outer_buf = [Projected::ZERO; MAX_OUTER_VERTS];
    let mut outer_scan_buf = [0.0f32; MAX_OUTER_VERTS];
    for (idx, v) in topo.outer_verts.iter().take(outer_len).enumerate() {
        let breathe = 1.0
            + speech_expand
            + 0.060 * (time * 2.4 + idx as f32 * 0.47).sin()
            + e * 0.20 * (time * 6.8 + idx as f32 * 0.91).sin();
        let scaled = Vec3::new(v.x * breathe, v.y * breathe, v.z * breathe)
            .rotate_y(rot_y)
            .rotate_x(rot_x)
            .rotate_z(rot_z);
        outer_scan_buf[idx] = (1.0 - ((scaled.y - scan_y).abs() / 0.28)).clamp(0.0, 1.0);
        projected_outer_buf[idx] = project(scaled, center, radius * 0.88, fov);
    }
    let projected_outer = &projected_outer_buf[..outer_len];
    let outer_scan = &outer_scan_buf[..outer_len];

    // Layer 2: Back-hemisphere neural lattice (z < 0).
    for &(i, j, _h) in &topo.outer_edges {
        let a = &projected_outer[i];
        let b = &projected_outer[j];
        let z_avg = (a.z + b.z) * 0.5;
        if z_avg < 0.0 {
            let depth = ((z_avg + 1.1) / 1.1).clamp(0.0, 1.0);
            let edge_alpha = (28.0 + depth * 54.0) * (0.70 + activity * 0.30);
            let width = (0.65 + depth * 0.50) * (if is_full { 1.0 } else { 0.8 });
            frame.stroke(
                &Path::line(a.pos, b.pos),
                Stroke::default()
                    .with_color(with_alpha(pal.secondary, edge_alpha, alpha))
                    .with_width(width),
            );
        }
    }

    for p in projected_outer {
        if p.z < 0.0 {
            let depth = ((p.z + 1.1) / 1.1).clamp(0.0, 1.0);
            let node_r = (radius * 0.023 * p.scale).clamp(0.9, 2.6);
            frame.fill(
                &Path::circle(p.pos, node_r),
                with_alpha(pal.secondary, 48.0 + depth * 82.0, alpha),
            );
        }
    }

    // Layer 3: Three tilted 3D orbital HUD gyro rings (full LOD).
    if is_full {
        let gyro_scale = 1.0 + speech_expand * 0.55;
        draw_gyro_ring(
            frame,
            center,
            radius * 1.00 * gyro_scale,
            fov,
            0.95,
            0.25,
            spin_phase * 0.55,
            4,
            0.66,
            pal.primary,
            pal.hot_core,
            true,
            alpha,
        );
        draw_gyro_ring(
            frame,
            center,
            radius * 0.96 * gyro_scale,
            fov,
            -0.62,
            0.88,
            -spin_phase * 0.78,
            3,
            0.70,
            pal.secondary,
            pal.hot_core,
            false,
            alpha,
        );
        draw_gyro_ring(
            frame,
            center,
            radius * 0.78 * gyro_scale,
            fov,
            1.28,
            -0.55,
            spin_phase * 1.05,
            5,
            0.52,
            mix_color(pal.primary, pal.hot_core, 0.3),
            pal.hot_core,
            false,
            alpha,
        );
    }

    // Layer 4: Inner molten plasma core, holographic star flare & counter-rotating icosahedron.
    let core_pulse = 0.92 + 0.08 * (time * 3.8).sin() + e * 0.34 + burst * 0.14;
    frame.stroke(
        &Path::circle(center, radius * 0.34 * core_pulse),
        Stroke::default()
            .with_color(with_alpha(
                pal.secondary,
                55.0 + e * 65.0 + burst * 60.0,
                alpha,
            ))
            .with_width(1.0),
    );
    frame.fill(
        &Path::circle(center, radius * 0.29 * core_pulse),
        with_alpha(pal.primary, 82.0 + e * 72.0 + burst * 45.0, alpha),
    );
    frame.fill(
        &Path::circle(center, radius * 0.21 * core_pulse),
        with_alpha(
            mix_color(pal.primary, pal.hot_core, 0.48),
            125.0 + e * 65.0 + burst * 45.0,
            alpha,
        ),
    );
    frame.fill(
        &Path::circle(center, radius * 0.14 * core_pulse),
        with_alpha(pal.hot_core, 210.0 + e * 45.0, alpha),
    );

    if is_full {
        // Subtle rotating 4-point holographic star flare that intensifies on voice/thinking/switch.
        let flare_boost =
            0.14 + (voice_active * 0.06 + thinking_active * 0.07) + e * 0.14 + burst * 0.10;
        let flare_len = radius * flare_boost * core_pulse;
        let flare_a = (95.0 + e * 125.0 + burst * 75.0).clamp(0.0, 245.0);
        let flare_base = spin_phase * 0.65;
        for f_idx in 0..2 {
            let ang = flare_base + f_idx as f32 * (PI * 0.5);
            let (s, c) = ang.sin_cos();
            let p0 = Point::new(center.x - c * flare_len, center.y - s * flare_len);
            let p1 = Point::new(center.x + c * flare_len, center.y + s * flare_len);
            frame.stroke(
                &Path::line(p0, p1),
                Stroke::default()
                    .with_color(with_alpha(pal.primary, flare_a * 0.45, alpha))
                    .with_width(2.2),
            );
            frame.stroke(
                &Path::line(p0, p1),
                Stroke::default()
                    .with_color(with_alpha(pal.hot_core, flare_a, alpha))
                    .with_width(0.9),
            );
        }

        // Smooth mode-transition shockwave burst ring.
        if burst > 0.005 {
            let eased_burst = 1.0 - burst;
            let ring_r = (radius * (0.45 + eased_burst * 0.72)).min(radius * 1.19);
            let ring_a = burst.powf(1.3) * 210.0;
            frame.stroke(
                &Path::circle(center, ring_r),
                Stroke::default()
                    .with_color(with_alpha(pal.hot_core, ring_a, alpha))
                    .with_width(1.2 + burst * 1.4),
            );
        }
    }

    if (e > 0.06 || voice_active > 0.08) && is_full {
        let ripple_strength = (e * (0.65 + voice_active * 0.35)).clamp(0.0, 1.0);
        for r_idx in 0..3 {
            let ripple_t = (time * 1.9 + r_idx as f32 * 0.333).fract();
            let ripple_r = (radius * (0.26 + ripple_t * (0.60 + ripple_strength * 0.16)))
                .min(radius * 1.16);
            let ripple_a = (1.0 - ripple_t).powf(1.6) * (90.0 + ripple_strength * 115.0);
            frame.stroke(
                &Path::circle(center, ripple_r),
                Stroke::default()
                    .with_color(with_alpha(pal.hot_core, ripple_a, alpha))
                    .with_width(1.25),
            );
        }
    }

    let core_len = topo.core_verts.len().min(MAX_CORE_VERTS);
    let mut core_proj_buf = [Projected::ZERO; MAX_CORE_VERTS];
    for (idx, v) in topo.core_verts.iter().take(core_len).enumerate() {
        let r = 0.42 * core_pulse;
        let p = Vec3::new(v.x * r, v.y * r, v.z * r)
            .rotate_y(-rot_y * 1.85)
            .rotate_x(-rot_x * 1.2)
            .rotate_z(spin_phase * 0.35);
        core_proj_buf[idx] = project(p, center, radius * 0.9, fov);
    }
    let core_proj = &core_proj_buf[..core_len];

    for &(i, j) in &topo.core_edges {
        let a = &core_proj[i];
        let b = &core_proj[j];
        let z_avg = (a.z + b.z) * 0.5;
        let edge_alpha = (95.0 + (z_avg + 0.6) * 115.0 + burst * 45.0).clamp(60.0, 240.0);
        frame.stroke(
            &Path::line(a.pos, b.pos),
            Stroke::default()
                .with_color(with_alpha(
                    mix_color(pal.primary, pal.hot_core, 0.55),
                    edge_alpha,
                    alpha,
                ))
                .with_width(if is_full { 1.15 } else { 0.85 }),
        );
    }

    // Layer 4.5: Dynamic synaptic core-to-shell filaments during speech or thinking.
    let fil_gate = (voice_active * e * 1.4).max(thinking_active * 0.85).max(e - 0.10);
    if is_full && fil_gate > 0.08 {
        let mut fil_order = [0usize; MAX_OUTER_VERTS];
        let mut fil_len = 0usize;
        for (idx, p) in projected_outer.iter().enumerate() {
            if p.z > 0.25 {
                fil_order[fil_len] = idx;
                fil_len += 1;
            }
        }
        fil_order[..fil_len].sort_by(|&a, &b| {
            let score_a = projected_outer[a].z + outer_scan[a] * 0.6;
            let score_b = projected_outer[b].z + outer_scan[b] * 0.6;
            score_b.total_cmp(&score_a)
        });
        let fil_count = fil_len.min(5);
        if core_proj.is_empty() {
            return;
        }
        for (slot, &outer_idx) in fil_order[..fil_count].iter().enumerate() {
            let core_idx = (outer_idx + slot * 3 + (time * 2.0) as usize) % core_proj.len();
            let a = &core_proj[core_idx];
            let b = &projected_outer[outer_idx];
            let flicker = 0.55 + 0.45 * (time * 9.5 + slot as f32 * 2.1).sin().abs();
            let fil_a = (flicker * (45.0 + fil_gate * 155.0)).clamp(0.0, 235.0);
            frame.stroke(
                &Path::line(a.pos, b.pos),
                Stroke::default()
                    .with_color(with_alpha(pal.hot_core, fil_a, alpha))
                    .with_width(1.0),
            );
            let spark_t = (pulse_phase * 2.4 + slot as f32 * 0.37).fract();
            let spark = lerp_pos(a.pos, b.pos, spark_t);
            frame.fill(
                &Path::circle(spark, 1.5),
                with_alpha(pal.hot_core, (fil_a * 1.15).min(255.0), alpha),
            );
        }
    }

    // Layer 5: Front-hemisphere synaptic web + scan wave flare + traveling neural data pulses.
    for &(i, j, hash) in &topo.outer_edges {
        let a = &projected_outer[i];
        let b = &projected_outer[j];
        let z_avg = (a.z + b.z) * 0.5;
        if z_avg >= 0.0 {
            let depth = z_avg.clamp(0.0, 1.1);
            let scan_boost = (outer_scan[i] + outer_scan[j]) * 0.5;
            let edge_alpha = ((76.0 + depth * 145.0) * (0.72 + activity * 0.35)
                + scan_boost * 95.0)
                .clamp(0.0, 255.0);
            let width =
                (0.95 + depth * 0.90 + scan_boost * 0.45) * (if is_full { 1.0 } else { 0.85 });
            let base_col = mix_color(pal.secondary, pal.primary, (depth * 0.9).clamp(0.0, 1.0));
            let col = mix_color(base_col, pal.hot_core, scan_boost * 0.65);
            frame.stroke(
                &Path::line(a.pos, b.pos),
                Stroke::default()
                    .with_color(with_alpha(col, edge_alpha, alpha))
                    .with_width(width),
            );

            // Traveling bright synaptic pulse packet along active edges.
            let pulse_gate = if is_full { 0.35 + activity * 0.55 } else { 0.45 };
            if hash < pulse_gate {
                let t_pkt = (pulse_phase * (0.65 + hash * 0.9) + hash * 7.13).fract();
                let tail_t = (t_pkt - 0.16).max(0.0);
                let head = lerp_pos(a.pos, b.pos, t_pkt);
                let tail = lerp_pos(a.pos, b.pos, tail_t);
                let fade = (t_pkt * PI).sin().clamp(0.0, 1.0);
                frame.stroke(
                    &Path::line(tail, head),
                    Stroke::default()
                        .with_color(with_alpha(
                            pal.hot_core,
                            fade * (165.0 + activity * 80.0),
                            alpha,
                        ))
                        .with_width(if is_full { 1.8 } else { 1.2 }),
                );
                frame.fill(
                    &Path::circle(head, if is_full { 1.8 } else { 1.2 }),
                    with_alpha(pal.hot_core, fade * 235.0, alpha),
                );
            }
        }
    }

    // Depth-sorted front nodes with soft bloom halos, scan flare, and bright cores.
    let mut front_order = [0usize; MAX_OUTER_VERTS];
    let mut front_len = 0usize;
    for (idx, p) in projected_outer.iter().enumerate() {
        if p.z >= 0.0 {
            front_order[front_len] = idx;
            front_len += 1;
        }
    }
    front_order[..front_len].sort_by(|&a, &b| projected_outer[a].z.total_cmp(&projected_outer[b].z));
    for &idx in &front_order[..front_len] {
        let p = &projected_outer[idx];
        let depth = p.z.clamp(0.0, 1.1);
        let scan_boost = outer_scan[idx];
        let node_r = (radius * (0.026 + scan_boost * 0.011) * p.scale).clamp(1.1, 3.8);
        frame.fill(
            &Path::circle(p.pos, node_r * (2.2 + scan_boost * 0.8)),
            with_alpha(
                pal.primary,
                28.0 + depth * 52.0 + scan_boost * 55.0,
                alpha,
            ),
        );
        frame.fill(
            &Path::circle(p.pos, node_r),
            with_alpha(
                mix_color(
                    pal.primary,
                    pal.hot_core,
                    (0.55 + depth * 0.3 + scan_boost * 0.45).clamp(0.0, 1.0),
                ),
                (175.0 + depth * 75.0 + scan_boost * 45.0).clamp(0.0, 255.0),
                alpha,
            ),
        );
    }

    // Layer 5.5 & 6: Precision Stark HUD telemetry reticle, orbital data motes & dual-layer corona.
    if is_full {
        draw_orbital_motes(frame, center, radius, fov, spin_phase, e, pal, alpha);
        draw_stark_hud_reticle(
            frame,
            center,
            radius,
            spin_phase,
            activity,
            e,
            thinking_active,
            burst,
            hovered,
            pal,
            alpha,
        );

        let bars = 48usize;
        let inner_r = radius * (1.03 + burst * 0.02);
        let max_bar_r = radius * 1.195;
        for i in 0..bars {
            let frac = i as f32 / bars as f32;
            let angle = frac * TAU + spin_phase * 0.14;
            let primary_wave = (frac * TAU * 6.0 - time * 3.8).sin().abs() * 0.55
                + (frac * TAU * 13.0 + time * 5.2).sin().abs() * 0.45;
            let harmonic_wave = (frac * TAU * 9.0 + time * 2.9).cos().abs();
            let wave = primary_wave * 0.72 + harmonic_wave * 0.28;
            let bar_len = radius * (0.020 + wave * (0.028 + e * 0.115));
            let r_in = (inner_r - wave * e * radius * 0.015).max(radius * 0.99);
            let r_out = (inner_r + bar_len).min(max_bar_r);
            let (s, c) = angle.sin_cos();
            let p0 = Point::new(center.x + c * r_in, center.y + s * r_in);
            let p1 = Point::new(center.x + c * r_out, center.y + s * r_out);
            let bar_col = mix_color(pal.primary, pal.hot_core, wave * (0.35 + e * 0.55));
            let bar_alpha = (65.0 + wave * 95.0 + e * 85.0 + burst * 45.0).clamp(0.0, 255.0);
            frame.stroke(
                &Path::line(p0, p1),
                Stroke::default()
                    .with_color(with_alpha(pal.primary, bar_alpha * 0.28, alpha))
                    .with_width(2.6),
            );
            frame.stroke(
                &Path::line(p0, p1),
                Stroke::default()
                    .with_color(with_alpha(bar_col, bar_alpha, alpha))
                    .with_width(1.25),
            );
        }
    }
}

fn draw_stark_hud_reticle(
    frame: &mut Frame,
    center: Point,
    radius: f32,
    spin_phase: f32,
    activity: f32,
    energy: f32,
    thinking_active: f32,
    burst: f32,
    hovered: bool,
    pal: MatrixPalette,
    alpha: f32,
) {
    let hover_boost = if hovered { 42.0 } else { 0.0 };
    let base_a = (62.0 + activity * 65.0 + energy * 55.0 + burst * 60.0 + hover_boost)
        .clamp(0.0, 240.0);

    // Inner counter-rotating segmented telemetry arc ring.
    let arc_r = radius * (1.055 + burst * 0.025);
    let arc_spin = -spin_phase * 0.28;
    for seg in 0..6 {
        let start = arc_spin + seg as f32 * (TAU / 6.0);
        draw_arc(
            frame,
            center,
            arc_r,
            start,
            0.58,
            1.1,
            with_alpha(pal.primary, base_a, alpha),
        );
    }

    // Thinking radar sweep arc.
    if thinking_active > 0.02 {
        let sweep_r = radius * 1.066;
        let sweep_head = spin_phase * 2.1;
        let steps = 14usize;
        for s in 0..steps {
            let frac = s as f32 / steps as f32;
            let a0 = sweep_head - frac * 1.15;
            let a1 = sweep_head - ((s + 1) as f32 / steps as f32) * 1.15;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let p0 = Point::new(center.x + c0 * sweep_r, center.y + s0 * sweep_r);
            let p1 = Point::new(center.x + c1 * sweep_r, center.y + s1 * sweep_r);
            let fade = (1.0 - frac).powf(1.5) * thinking_active;
            frame.stroke(
                &Path::line(p0, p1),
                Stroke::default()
                    .with_color(with_alpha(pal.hot_core, fade * 195.0, alpha))
                    .with_width(1.9),
            );
        }
    }

    // Outer subtle degree micro-tick ring.
    let tick_in = radius * (1.078 + burst * 0.022);
    let tick_spin = spin_phase * 0.09;
    for i in 0..24 {
        let a = tick_spin + (i as f32 / 24.0) * TAU;
        let is_cardinal = i % 6 == 0;
        let len = if is_cardinal {
            radius * (0.042 + if hovered { 0.014 } else { 0.0 })
        } else {
            radius * 0.018
        };
        let (si, co) = a.sin_cos();
        let p0 = Point::new(center.x + co * tick_in, center.y + si * tick_in);
        let p1 = Point::new(center.x + co * (tick_in + len), center.y + si * (tick_in + len));
        let col = if is_cardinal {
            pal.hot_core
        } else {
            pal.secondary
        };
        let width = if is_cardinal { 1.4 } else { 0.8 };
        let tick_alpha = if is_cardinal {
            (base_a * 1.25).clamp(0.0, 245.0)
        } else {
            base_a * 0.65
        };
        frame.stroke(
            &Path::line(p0, p1),
            Stroke::default()
                .with_color(with_alpha(col, tick_alpha, alpha))
                .with_width(width),
        );
    }
}

fn draw_orbital_motes(
    frame: &mut Frame,
    center: Point,
    radius: f32,
    fov: f32,
    spin_phase: f32,
    energy: f32,
    pal: MatrixPalette,
    alpha: f32,
) {
    const MOTES: usize = 10;
    for i in 0..MOTES {
        let seed = i as f32 * std::f32::consts::GOLDEN_RATIO;
        let speed = 0.75 + (i % 3) as f32 * 0.35;
        let theta = spin_phase * speed + seed * TAU;
        let orbit_r = 0.88 + (i % 4) as f32 * 0.055;
        let tilt_x = 0.55 + (seed * 2.1).sin() * 0.95;
        let tilt_y = (seed * 3.3).cos() * 1.05;

        let cur3 = Vec3::new(theta.cos() * orbit_r, theta.sin() * orbit_r, 0.0)
            .rotate_x(tilt_x)
            .rotate_y(tilt_y);
        let prev_theta = theta - 0.16;
        let prev3 = Vec3::new(prev_theta.cos() * orbit_r, prev_theta.sin() * orbit_r, 0.0)
            .rotate_x(tilt_x)
            .rotate_y(tilt_y);

        let cur = project(cur3, center, radius, fov);
        let prev = project(prev3, center, radius, fov);
        let depth = ((cur.z + 1.1) / 2.2).clamp(0.0, 1.0);
        let mote_alpha = (65.0 + depth * 145.0 + energy * 55.0).clamp(0.0, 250.0);

        frame.stroke(
            &Path::line(prev.pos, cur.pos),
            Stroke::default()
                .with_color(with_alpha(pal.primary, mote_alpha * 0.55, alpha))
                .with_width(0.95),
        );
        frame.fill(
            &Path::circle(
                cur.pos,
                (1.1 + depth * 0.95 + energy * 0.5).clamp(0.9, 2.5),
            ),
            with_alpha(pal.hot_core, mote_alpha, alpha),
        );
    }
}

fn draw_gyro_ring(
    frame: &mut Frame,
    center: Point,
    radius: f32,
    fov: f32,
    tilt_x: f32,
    tilt_y: f32,
    spin: f32,
    segments: usize,
    fill_ratio: f32,
    color: Color,
    hot_color: Color,
    with_ticks: bool,
    alpha: f32,
) {
    let steps_per_seg = 14usize;
    let arc_span = (TAU / segments as f32) * fill_ratio;

    for seg in 0..segments {
        let base_a = spin + (seg as f32 / segments as f32) * TAU;
        let mut prev: Option<Projected> = None;
        for s in 0..=steps_per_seg {
            let a = base_a + (s as f32 / steps_per_seg as f32) * arc_span;
            let pt3 = Vec3::new(a.cos(), a.sin(), 0.0)
                .rotate_x(tilt_x)
                .rotate_y(tilt_y);
            let cur = project(pt3, center, radius, fov);
            if let Some(p0) = prev {
                let z_avg = (p0.z + cur.z) * 0.5;
                let depth = ((z_avg + 1.0) * 0.5).clamp(0.0, 1.0);
                let edge_alpha = 36.0 + depth * 155.0;
                let width = 0.9 + depth * 1.1;
                frame.stroke(
                    &Path::line(p0.pos, cur.pos),
                    Stroke::default()
                        .with_color(with_alpha(color, edge_alpha, alpha))
                        .with_width(width),
                );
            }
            if with_ticks && s % 4 == 0 {
                let inner_3 = Vec3::new(a.cos() * 0.94, a.sin() * 0.94, 0.0)
                    .rotate_x(tilt_x)
                    .rotate_y(tilt_y);
                let p_in = project(inner_3, center, radius, fov);
                let depth = ((cur.z + 1.0) * 0.5).clamp(0.0, 1.0);
                frame.stroke(
                    &Path::line(p_in.pos, cur.pos),
                    Stroke::default()
                        .with_color(with_alpha(hot_color, 35.0 + depth * 130.0, alpha))
                        .with_width(1.0),
                );
            }
            prev = Some(cur);
        }

        // Orbiting bright scanner pip at the leading edge of each gyro segment.
        let pip_a = base_a + arc_span;
        let pip_3 = Vec3::new(pip_a.cos(), pip_a.sin(), 0.0)
            .rotate_x(tilt_x)
            .rotate_y(tilt_y);
        let pip = project(pip_3, center, radius, fov);
        let depth = ((pip.z + 1.0) * 0.5).clamp(0.0, 1.0);
        frame.fill(
            &Path::circle(pip.pos, 1.5 + depth * 1.2),
            with_alpha(hot_color, 70.0 + depth * 175.0, alpha),
        );
    }
}
