//! Creative desktop tools: smooth live mouse drawing (`draw_strokes`, `draw_shapes`),
//! pure-Rust offline PNG picture rendering (`render_picture`), and multi-window
//! workspace arrangement (`arrange_workspace`).

use std::f64::consts::{PI, TAU};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use image::{Rgba, RgbaImage};
use serde_json::Value;

use crate::config::{DesktopControlConfig, pictures_dir};
use crate::desktop_control;

const MAX_STROKES: usize = 120;
const MAX_POINTS_PER_STROKE: usize = 2_000;
const MAX_CANVAS_DIM: u32 = 2_048;
const MIN_CANVAS_DIM: u32 = 64;

/// Optional coordinate mapping from normalized `[0.0, 1.0]` space into a screen or image rectangle.
#[derive(Debug, Clone, Copy)]
pub struct CanvasMapping {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub normalized: bool,
    pub scale_x: f64,
    pub scale_y: f64,
}

impl CanvasMapping {
    fn map_point(&self, px: f64, py: f64) -> (f64, f64) {
        if self.normalized {
            (self.x + px * self.width, self.y + py * self.height)
        } else {
            (self.x + px * self.scale_x, self.y + py * self.scale_y)
        }
    }

    fn map_scalar(&self, r: f64) -> f64 {
        if self.normalized {
            r * self.width.min(self.height)
        } else {
            r * self.scale_x.min(self.scale_y)
        }
    }

    fn map_rx(&self, rx: f64) -> f64 {
        if self.normalized {
            rx * self.width
        } else {
            rx * self.scale_x
        }
    }

    fn map_ry(&self, ry: f64) -> f64 {
        if self.normalized {
            ry * self.height
        } else {
            ry * self.scale_y
        }
    }
}

fn parse_canvas_mapping(args: &Value, default_w: Option<f64>, default_h: Option<f64>) -> Option<CanvasMapping> {
    let normalized = args
        .get("normalized")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if let Some(rect) = args.get("canvas_rect").and_then(Value::as_object) {
        let x = rect.get("x").and_then(Value::as_f64).unwrap_or(0.0);
        let y = rect.get("y").and_then(Value::as_f64).unwrap_or(0.0);
        let width = rect.get("width").and_then(Value::as_f64).unwrap_or(0.0);
        let height = rect.get("height").and_then(Value::as_f64).unwrap_or(0.0);
        if width > 0.0 && height > 0.0 {
            return Some(CanvasMapping {
                x,
                y,
                width,
                height,
                normalized,
                scale_x: 1.0,
                scale_y: 1.0,
            });
        }
    }
    if let (Some(w), Some(h)) = (default_w, default_h) {
        return Some(CanvasMapping {
            x: 0.0,
            y: 0.0,
            width: w,
            height: h,
            normalized,
            scale_x: 1.0,
            scale_y: 1.0,
        });
    }
    None
}

fn map_pt(pt: (f64, f64), map: Option<&CanvasMapping>) -> (f64, f64) {
    match map {
        Some(m) => m.map_point(pt.0, pt.1),
        None => pt,
    }
}

fn f64_field(v: &Value, key: &str, default: f64) -> f64 {
    v.get(key).and_then(Value::as_f64).unwrap_or(default)
}

fn req_f64(v: &Value, key: &str) -> Result<f64> {
    v.get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| anyhow!("missing numeric field '{key}'"))
}

fn parse_points_array(val: Option<&Value>) -> Vec<(f64, f64)> {
    let Some(arr) = val.and_then(Value::as_array) else {
        return Vec::new();
    };
    let cap = arr.len().min(MAX_POINTS_PER_STROKE);
    let mut out = Vec::with_capacity(cap);
    for item in arr.iter().take(MAX_POINTS_PER_STROKE) {
        if let Some(pair) = item.as_array()
            && let (Some(x), Some(y)) = (
                pair.first().and_then(Value::as_f64),
                pair.get(1).and_then(Value::as_f64),
            )
            && x.is_finite()
            && y.is_finite()
        {
            out.push((x, y));
        } else if let Some(obj) = item.as_object()
            && let (Some(x), Some(y)) = (
                obj.get("x").and_then(Value::as_f64),
                obj.get("y").and_then(Value::as_f64),
            )
            && x.is_finite()
            && y.is_finite()
        {
            out.push((x, y));
        }
    }
    out
}

/// Evaluates a smooth Catmull-Rom spline passing through `pts`.
pub fn catmull_rom_polyline(pts: &[(f64, f64)], samples_per_seg: usize) -> Vec<(f64, f64)> {
    if pts.len() < 3 || samples_per_seg == 0 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity((pts.len().saturating_sub(1)) * samples_per_seg + 1);
    let last = pts.len() - 1;
    for i in 0..last {
        let p0 = pts.get(i.saturating_sub(1)).copied().unwrap_or(pts_or_zero(pts, i));
        let p1 = pts_or_zero(pts, i);
        let p2 = pts_or_zero(pts, i + 1);
        let p3 = pts.get((i + 2).min(last)).copied().unwrap_or(p2);
        for s in 0..samples_per_seg {
            let t = s as f64 / samples_per_seg as f64;
            let t2 = t * t;
            let t3 = t2 * t;
            let x = 0.5
                * ((2.0 * p1.0)
                    + (-p0.0 + p2.0) * t
                    + (2.0 * p0.0 - 5.0 * p1.0 + 4.0 * p2.0 - p3.0) * t2
                    + (-p0.0 + 3.0 * p1.0 - 3.0 * p2.0 + p3.0) * t3);
            let y = 0.5
                * ((2.0 * p1.1)
                    + (-p0.1 + p2.1) * t
                    + (2.0 * p0.1 - 5.0 * p1.1 + 4.0 * p2.1 - p3.1) * t2
                    + (-p0.1 + 3.0 * p1.1 - 3.0 * p2.1 + p3.1) * t3);
            out.push((x, y));
        }
    }
    out.push(pts_or_zero(pts, last));
    out
}

fn pts_or_zero(pts: &[(f64, f64)], idx: usize) -> (f64, f64) {
    pts.get(idx).copied().unwrap_or((0.0, 0.0))
}

/// Clamps a point to `canvas_rect` when present so spline overshoot and
/// out-of-range normalized inputs can never drag outside the canvas.
fn clamp_to_canvas(pt: (f64, f64), map: Option<&CanvasMapping>) -> (f64, f64) {
    if let Some(m) = map {
        (
            pt.0.clamp(m.x, m.x + m.width),
            pt.1.clamp(m.y, m.y + m.height),
        )
    } else {
        (pt.0.clamp(-32_768.0, 32_768.0), pt.1.clamp(-32_768.0, 32_768.0))
    }
}

/// Resamples a polyline so consecutive integer points are at most `step_px` apart.
pub fn resample_polyline(pts: &[(f64, f64)], step_px: f64) -> Vec<(i32, i32)> {
    let step = step_px.clamp(1.0, 32.0);
    let mut out = Vec::new();
    let Some(&(sx, sy)) = pts.first() else {
        return out;
    };
    if !sx.is_finite() || !sy.is_finite() {
        return out;
    }
    out.push((
        sx.clamp(-32_768.0, 32_768.0).round() as i32,
        sy.clamp(-32_768.0, 32_768.0).round() as i32,
    ));
    for window in pts.windows(2) {
        let Some(((x0, y0), (x1, y1))) = window
            .first()
            .and_then(|a| window.get(1).map(|b| (*a, *b)))
        else {
            continue;
        };
        if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
            continue;
        }
        let x0 = x0.clamp(-32_768.0, 32_768.0);
        let y0 = y0.clamp(-32_768.0, 32_768.0);
        let x1 = x1.clamp(-32_768.0, 32_768.0);
        let y1 = y1.clamp(-32_768.0, 32_768.0);
        let dx = x1 - x0;
        let dy = y1 - y0;
        let dist = (dx * dx + dy * dy).sqrt();
        let remaining = MAX_POINTS_PER_STROKE.saturating_sub(out.len());
        if remaining == 0 {
            return out;
        }
        let steps = ((dist / step).ceil().max(1.0) as usize).min(remaining);
        for s in 1..=steps {
            if out.len() >= MAX_POINTS_PER_STROKE {
                return out;
            }
            let t = s as f64 / steps as f64;
            let xi = (x0 + dx * t).round() as i32;
            let yi = (y0 + dy * t).round() as i32;
            if out.last().copied() != Some((xi, yi)) {
                out.push((xi, yi));
            }
        }
    }
    out
}

/// Evaluates a quadratic (3-point) or cubic (4-point) Bézier curve.
fn sample_bezier(pts: &[(f64, f64)], segments: usize) -> Vec<(f64, f64)> {
    let segs = segments.clamp(4, 128);
    let mut out = Vec::with_capacity(segs + 1);
    if pts.len() == 3 {
        let (p0, p1, p2) = (pts_or_zero(pts, 0), pts_or_zero(pts, 1), pts_or_zero(pts, 2));
        for i in 0..=segs {
            let t = i as f64 / segs as f64;
            let u = 1.0 - t;
            out.push((
                u * u * p0.0 + 2.0 * u * t * p1.0 + t * t * p2.0,
                u * u * p0.1 + 2.0 * u * t * p1.1 + t * t * p2.1,
            ));
        }
    } else if pts.len() >= 4 {
        let (p0, p1, p2, p3) = (
            pts_or_zero(pts, 0),
            pts_or_zero(pts, 1),
            pts_or_zero(pts, 2),
            pts_or_zero(pts, 3),
        );
        for i in 0..=segs {
            let t = i as f64 / segs as f64;
            let u = 1.0 - t;
            let x = u * u * u * p0.0
                + 3.0 * u * u * t * p1.0
                + 3.0 * u * t * t * p2.0
                + t * t * t * p3.0;
            let y = u * u * u * p0.1
                + 3.0 * u * u * t * p1.1
                + 3.0 * u * t * t * p2.1
                + t * t * t * p3.1;
            out.push((x, y));
        }
    } else {
        out.extend_from_slice(pts);
    }
    out
}

/// Converts a declarative shape JSON object into one or more polylines in target coordinates.
pub fn shape_to_strokes(shape: &Value, map: Option<&CanvasMapping>) -> Result<Vec<Vec<(f64, f64)>>> {
    let kind = shape
        .get("type")
        .or_else(|| shape.get("shape"))
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("shape missing 'type' field"))?
        .trim()
        .to_ascii_lowercase();

    match kind.as_str() {
        "line" => {
            let p1 = map_pt((req_f64(shape, "x1")?, req_f64(shape, "y1")?), map);
            let p2 = map_pt((req_f64(shape, "x2")?, req_f64(shape, "y2")?), map);
            Ok(vec![vec![p1, p2]])
        }
        "rect" | "rectangle" => {
            let x = req_f64(shape, "x")?;
            let y = req_f64(shape, "y")?;
            let w = req_f64(shape, "width")?;
            let h = req_f64(shape, "height")?;
            let p0 = map_pt((x, y), map);
            let p1 = map_pt((x + w, y), map);
            let p2 = map_pt((x + w, y + h), map);
            let p3 = map_pt((x, y + h), map);
            Ok(vec![vec![p0, p1, p2, p3, p0]])
        }
        "rounded_rect" => {
            let x = req_f64(shape, "x")?;
            let y = req_f64(shape, "y")?;
            let w = req_f64(shape, "width")?;
            let h = req_f64(shape, "height")?;
            let max_r = (w.abs().min(h.abs()) * 0.5).max(0.0);
            let default_r = max_r * 0.3;
            let raw_r = f64_field(shape, "radius", default_r).clamp(0.0, max_r);
            if raw_r <= 1e-6 {
                let p0 = map_pt((x, y), map);
                let p1 = map_pt((x + w, y), map);
                let p2 = map_pt((x + w, y + h), map);
                let p3 = map_pt((x, y + h), map);
                return Ok(vec![vec![p0, p1, p2, p3, p0]]);
            }
            let x0 = x.min(x + w);
            let y0 = y.min(y + h);
            let x1 = x.max(x + w);
            let y1 = y.max(y + h);
            let segs = 6usize;
            let mut pts = Vec::with_capacity((segs + 1) * 4 + 1);
            let corners = [
                (x1 - raw_r, y0 + raw_r, -std::f64::consts::FRAC_PI_2, 0.0),
                (x1 - raw_r, y1 - raw_r, 0.0, std::f64::consts::FRAC_PI_2),
                (x0 + raw_r, y1 - raw_r, std::f64::consts::FRAC_PI_2, std::f64::consts::PI),
                (x0 + raw_r, y0 + raw_r, std::f64::consts::PI, 1.5 * std::f64::consts::PI),
            ];
            for (cx, cy, a0, a1) in corners {
                for i in 0..=segs {
                    let t = i as f64 / segs as f64;
                    let a = a0 + (a1 - a0) * t;
                    pts.push(map_pt((cx + raw_r * a.cos(), cy + raw_r * a.sin()), map));
                }
            }
            if let Some(&first) = pts.first() {
                pts.push(first);
            }
            Ok(vec![pts])
        }
        "circle" => {
            let (cx, cy) = map_pt((req_f64(shape, "cx")?, req_f64(shape, "cy")?), map);
            let raw_r = req_f64(shape, "r")?;
            let r = map.map_or(raw_r, |m| m.map_scalar(raw_r));
            let segs = (f64_field(shape, "segments", 48.0).round() as usize).clamp(12, 128);
            let mut pts = Vec::with_capacity(segs + 1);
            for i in 0..=segs {
                let a = (i as f64 / segs as f64) * TAU;
                pts.push((cx + r * a.cos(), cy + r * a.sin()));
            }
            Ok(vec![pts])
        }
        "ellipse" => {
            let (cx, cy) = map_pt((req_f64(shape, "cx")?, req_f64(shape, "cy")?), map);
            let raw_rx = req_f64(shape, "rx")?;
            let raw_ry = req_f64(shape, "ry")?;
            let rx = map.map_or(raw_rx, |m| m.map_rx(raw_rx));
            let ry = map.map_or(raw_ry, |m| m.map_ry(raw_ry));
            let segs = (f64_field(shape, "segments", 48.0).round() as usize).clamp(12, 128);
            let mut pts = Vec::with_capacity(segs + 1);
            for i in 0..=segs {
                let a = (i as f64 / segs as f64) * TAU;
                pts.push((cx + rx * a.cos(), cy + ry * a.sin()));
            }
            Ok(vec![pts])
        }
        "arc" => {
            let (cx, cy) = map_pt((req_f64(shape, "cx")?, req_f64(shape, "cy")?), map);
            let raw_r = req_f64(shape, "r")?;
            let r = map.map_or(raw_r, |m| m.map_scalar(raw_r));
            let start = f64_field(shape, "start_deg", 0.0).to_radians();
            let end = f64_field(shape, "end_deg", 180.0).to_radians();
            let segs = (f64_field(shape, "segments", 32.0).round() as usize).clamp(8, 128);
            let mut pts = Vec::with_capacity(segs + 1);
            for i in 0..=segs {
                let t = i as f64 / segs as f64;
                let a = start + (end - start) * t;
                pts.push((cx + r * a.cos(), cy + r * a.sin()));
            }
            Ok(vec![pts])
        }
        "polygon" => {
            let mut pts: Vec<(f64, f64)> = parse_points_array(shape.get("points"))
                .into_iter()
                .map(|p| map_pt(p, map))
                .collect();
            if pts.len() < 2 {
                bail!("polygon requires at least 2 points");
            }
            let closed = shape.get("closed").and_then(Value::as_bool).unwrap_or(true);
            if closed && let Some(&first) = pts.first() {
                pts.push(first);
            }
            Ok(vec![pts])
        }
        "polyline" => {
            let pts: Vec<(f64, f64)> = parse_points_array(shape.get("points"))
                .into_iter()
                .map(|p| map_pt(p, map))
                .collect();
            if pts.len() < 2 {
                bail!("polyline requires at least 2 points");
            }
            let smooth = shape.get("smooth").and_then(Value::as_bool).unwrap_or(false);
            Ok(vec![if smooth {
                catmull_rom_polyline(&pts, 6)
            } else {
                pts
            }])
        }
        "star" => {
            let (cx, cy) = map_pt((req_f64(shape, "cx")?, req_f64(shape, "cy")?), map);
            let raw_outer = req_f64(shape, "outer_r")?;
            let outer_r = map.map_or(raw_outer, |m| m.map_scalar(raw_outer));
            let raw_inner = f64_field(shape, "inner_r", raw_outer * 0.42);
            let inner_r = map.map_or(raw_inner, |m| m.map_scalar(raw_inner));
            let tips = (f64_field(shape, "points", 5.0).round() as usize).clamp(3, 24);
            let total = tips * 2;
            let mut pts = Vec::with_capacity(total + 1);
            for i in 0..=total {
                let r = if i % 2 == 0 { outer_r } else { inner_r };
                let a = -PI * 0.5 + (i as f64 / total as f64) * TAU;
                pts.push((cx + r * a.cos(), cy + r * a.sin()));
            }
            Ok(vec![pts])
        }
        "bezier" => {
            let pts: Vec<(f64, f64)> = parse_points_array(shape.get("points"))
                .into_iter()
                .map(|p| map_pt(p, map))
                .collect();
            if pts.len() < 3 {
                bail!("bezier requires 3 (quadratic) or 4 (cubic) points");
            }
            let segs = (f64_field(shape, "segments", 32.0).round() as usize).clamp(8, 128);
            Ok(vec![sample_bezier(&pts, segs)])
        }
        other => bail!("unsupported shape type '{other}'"),
    }
}

fn map_pt_with_args(pt: (f64, f64), map: Option<&CanvasMapping>, args: &Value) -> (f64, f64) {
    match map {
        Some(m) => m.map_point(pt.0, pt.1),
        None => {
            let (mx, my) = desktop_control::resolve_input_point_for_args(
                pt.0.round() as i32,
                pt.1.round() as i32,
                args,
            );
            (f64::from(mx), f64::from(my))
        }
    }
}

fn scaled_canvas_mapping(args: &Value) -> Option<CanvasMapping> {
    let mut m = parse_canvas_mapping(args, None, None)?;
    let orig_w = m.width;
    let orig_h = m.height;
    let (x1, y1) =
        desktop_control::resolve_input_point_for_args(m.x.round() as i32, m.y.round() as i32, args);
    let (x2, y2) = desktop_control::resolve_input_point_for_args(
        (m.x + m.width).round() as i32,
        (m.y + m.height).round() as i32,
        args,
    );
    let w = f64::from(x2.saturating_sub(x1));
    let h = f64::from(y2.saturating_sub(y1));
    if orig_w > 0.0 && orig_h > 0.0 && w > 0.0 && h > 0.0 {
        m.scale_x = w / orig_w;
        m.scale_y = h / orig_h;
        m.x = f64::from(x1);
        m.y = f64::from(y1);
        m.width = w;
        m.height = h;
    }
    Some(m)
}

fn check_stroke_policy(
    pts: &[(i32, i32)],
    cfg: &crate::config::DesktopControlConfig,
) -> Result<()> {
    if let Some(&(sx, sy)) = pts.first() {
        desktop_control::check_point_policy(sx, sy, cfg)?;
    }
    if let Some(&(mx, my)) = pts.get(pts.len() / 2) {
        desktop_control::check_point_policy(mx, my, cfg)?;
    }
    if let Some(&(ex, ey)) = pts.last() {
        desktop_control::check_point_policy(ex, ey, cfg)?;
    }
    Ok(())
}

/// Draws one or more smooth freehand mouse strokes on screen (e.g. in Paint, Excalidraw, Figma).
pub fn execute_draw_strokes(
    args: &Value,
    cfg: &crate::config::DesktopControlConfig,
) -> Result<String> {
    let raw_strokes = args
        .get("strokes")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("missing 'strokes' array"))?;
    if raw_strokes.is_empty() {
        bail!("'strokes' array cannot be empty");
    }
    if raw_strokes.len() > MAX_STROKES {
        bail!("too many strokes (max {MAX_STROKES})");
    }
    let normalized = args
        .get("normalized")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let map = scaled_canvas_mapping(args);
    if normalized && map.is_none() {
        bail!("normalized: true requires a valid canvas_rect with positive width and height");
    }
    if let Some(m) = map.as_ref() {
        let tx = m.x.round() as i32;
        let ty = m.y.round() as i32;
        let bx = ((m.x + m.width).round() as i32).saturating_sub(1).max(tx);
        let by = ((m.y + m.height).round() as i32).saturating_sub(1).max(ty);
        desktop_control::check_point_policy(tx, ty, cfg)?;
        desktop_control::check_point_policy(bx, by, cfg)?;
    }
    let smooth = args.get("smooth").and_then(Value::as_bool).unwrap_or(true);
    let step_px = f64_field(args, "step_px", 4.0).clamp(1.0, 32.0);
    let step_delay_ms = f64_field(args, "step_delay_ms", 2.0).round().clamp(0.0, 25.0) as u64;

    let mut drawn = 0usize;
    let mut total_pts = 0usize;
    for stroke_val in raw_strokes {
        if desktop_control::emergency_stop_requested() {
            bail!("Emergency stop triggered mid-drawing after {drawn} stroke(s).");
        }
        let mut pts: Vec<(f64, f64)> = parse_points_array(Some(stroke_val))
            .into_iter()
            .map(|p| clamp_to_canvas(map_pt_with_args(p, map.as_ref(), args), map.as_ref()))
            .collect();
        if pts.len() < 2 {
            continue;
        }
        if smooth && pts.len() >= 3 {
            pts = catmull_rom_polyline(&pts, 5)
                .into_iter()
                .map(|p| clamp_to_canvas(p, map.as_ref()))
                .collect();
        }
        let dense = resample_polyline(&pts, step_px);
        if dense.len() >= 2 {
            check_stroke_policy(&dense, cfg)?;
            desktop_control::execute_mouse_stroke_path(&dense, step_delay_ms)?;
            drawn += 1;
            total_pts += dense.len();
        }
    }
    Ok(format!("Drew {drawn} smooth stroke(s) ({total_pts} points)."))
}

/// Draws declarative shapes (circles, rectangles, stars, curves, polygons) directly on screen.
pub fn execute_draw_shapes(
    args: &Value,
    cfg: &crate::config::DesktopControlConfig,
) -> Result<String> {
    let shapes = args
        .get("shapes")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("missing 'shapes' array"))?;
    if shapes.is_empty() {
        bail!("'shapes' array cannot be empty");
    }
    let normalized = args
        .get("normalized")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let map = scaled_canvas_mapping(args);
    if normalized && map.is_none() {
        bail!("normalized: true requires a valid canvas_rect with positive width and height");
    }
    if let Some(m) = map.as_ref() {
        let tx = m.x.round() as i32;
        let ty = m.y.round() as i32;
        let bx = ((m.x + m.width).round() as i32).saturating_sub(1).max(tx);
        let by = ((m.y + m.height).round() as i32).saturating_sub(1).max(ty);
        desktop_control::check_point_policy(tx, ty, cfg)?;
        desktop_control::check_point_policy(bx, by, cfg)?;
    }
    let step_px = f64_field(args, "step_px", 4.0).clamp(1.0, 32.0);
    let step_delay_ms = f64_field(args, "step_delay_ms", 2.0).round().clamp(0.0, 25.0) as u64;

    let mut strokes_drawn = 0usize;
    for shape in shapes {
        if desktop_control::emergency_stop_requested() {
            bail!("Emergency stop triggered mid-drawing after {strokes_drawn} stroke(s).");
        }
        for stroke in shape_to_strokes(shape, map.as_ref())? {
            let clamped: Vec<(f64, f64)> = stroke
                .into_iter()
                .map(|p| {
                    let mapped = if map.is_some() {
                        p
                    } else {
                        map_pt_with_args(p, None, args)
                    };
                    clamp_to_canvas(mapped, map.as_ref())
                })
                .collect();
            let dense = resample_polyline(&clamped, step_px);
            if dense.len() >= 2 {
                check_stroke_policy(&dense, cfg)?;
                desktop_control::execute_mouse_stroke_path(&dense, step_delay_ms)?;
                strokes_drawn += 1;
                if strokes_drawn >= MAX_STROKES {
                    return Ok(format!("Drew {strokes_drawn} shape stroke(s) (limit reached)."));
                }
            }
        }
    }
    Ok(format!(
        "Drew {} shape(s) ({strokes_drawn} stroke(s)).",
        shapes.len()
    ))
}

fn parse_hex_color(raw: &str, opacity: f32) -> Option<Rgba<u8>> {
    let hex = raw.trim().trim_start_matches('#');
    let nibble = |s: &str| u8::from_str_radix(s, 16).ok().map(|v| v * 17);
    let (r, g, b, a) = match hex.len() {
        3 => (
            nibble(hex.get(0..1)?)?,
            nibble(hex.get(1..2)?)?,
            nibble(hex.get(2..3)?)?,
            255u8,
        ),
        4 => (
            nibble(hex.get(0..1)?)?,
            nibble(hex.get(1..2)?)?,
            nibble(hex.get(2..3)?)?,
            nibble(hex.get(3..4)?)?,
        ),
        6 => (
            u8::from_str_radix(hex.get(0..2)?, 16).ok()?,
            u8::from_str_radix(hex.get(2..4)?, 16).ok()?,
            u8::from_str_radix(hex.get(4..6)?, 16).ok()?,
            255u8,
        ),
        8 => (
            u8::from_str_radix(hex.get(0..2)?, 16).ok()?,
            u8::from_str_radix(hex.get(2..4)?, 16).ok()?,
            u8::from_str_radix(hex.get(4..6)?, 16).ok()?,
            u8::from_str_radix(hex.get(6..8)?, 16).ok()?,
        ),
        _ => return None,
    };
    let final_a = ((a as f32) * opacity.clamp(0.0, 1.0)).round().clamp(0.0, 255.0) as u8;
    Some(Rgba([r, g, b, final_a]))
}

#[inline]
fn blend_pixel(img: &mut RgbaImage, x: i32, y: i32, src: Rgba<u8>, coverage: f32) {
    if x < 0 || y < 0 || x >= img.width() as i32 || y >= img.height() as i32 {
        return;
    }
    let src_a = ((src.0[3] as f32) / 255.0) * coverage.clamp(0.0, 1.0);
    if src_a <= 0.001 {
        return;
    }
    let dst = img.get_pixel_mut(x as u32, y as u32);
    let dst_a = dst.0[3] as f32 / 255.0;
    let out_a = src_a + dst_a * (1.0 - src_a);
    if out_a <= 0.001 {
        return;
    }
    let inv = 1.0 - src_a;
    dst.0[0] = ((src.0[0] as f32 * src_a + dst.0[0] as f32 * dst_a * inv) / out_a)
        .round()
        .clamp(0.0, 255.0) as u8;
    dst.0[1] = ((src.0[1] as f32 * src_a + dst.0[1] as f32 * dst_a * inv) / out_a)
        .round()
        .clamp(0.0, 255.0) as u8;
    dst.0[2] = ((src.0[2] as f32 * src_a + dst.0[2] as f32 * dst_a * inv) / out_a)
        .round()
        .clamp(0.0, 255.0) as u8;
    dst.0[3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
}

fn fill_background(img: &mut RgbaImage, bg: Option<&Value>) {
    let default_col = Rgba([11, 18, 32, 255]);
    match bg {
        Some(Value::String(hex)) => {
            let col = parse_hex_color(hex, 1.0).unwrap_or(default_col);
            for px in img.pixels_mut() {
                *px = col;
            }
        }
        Some(Value::Object(obj)) => {
            let w = img.width().max(1) as f32;
            let h = img.height().max(1) as f32;
            if let (Some(top), Some(bot)) = (
                obj.get("top").and_then(Value::as_str).and_then(|s| parse_hex_color(s, 1.0)),
                obj.get("bottom").and_then(Value::as_str).and_then(|s| parse_hex_color(s, 1.0)),
            ) {
                for y in 0..img.height() {
                    let t = y as f32 / (h - 1.0).max(1.0);
                    let row_col = lerp_rgba(top, bot, t);
                    for x in 0..img.width() {
                        img.put_pixel(x, y, row_col);
                    }
                }
            } else if let (Some(center), Some(edge)) = (
                obj.get("center").and_then(Value::as_str).and_then(|s| parse_hex_color(s, 1.0)),
                obj.get("edge").and_then(Value::as_str).and_then(|s| parse_hex_color(s, 1.0)),
            ) {
                let cx = w * 0.5;
                let cy = h * 0.5;
                let max_r = (cx * cx + cy * cy).sqrt().max(1.0);
                for y in 0..img.height() {
                    let dy = y as f32 - cy;
                    for x in 0..img.width() {
                        let dx = x as f32 - cx;
                        let t = ((dx * dx + dy * dy).sqrt() / max_r).clamp(0.0, 1.0);
                        img.put_pixel(x, y, lerp_rgba(center, edge, t));
                    }
                }
            } else {
                for px in img.pixels_mut() {
                    *px = default_col;
                }
            }
        }
        _ => {
            for px in img.pixels_mut() {
                *px = default_col;
            }
        }
    }
}

fn lerp_rgba(a: Rgba<u8>, b: Rgba<u8>, t: f32) -> Rgba<u8> {
    let inv = 1.0 - t;
    Rgba([
        (a.0[0] as f32 * inv + b.0[0] as f32 * t).round().clamp(0.0, 255.0) as u8,
        (a.0[1] as f32 * inv + b.0[1] as f32 * t).round().clamp(0.0, 255.0) as u8,
        (a.0[2] as f32 * inv + b.0[2] as f32 * t).round().clamp(0.0, 255.0) as u8,
        (a.0[3] as f32 * inv + b.0[3] as f32 * t).round().clamp(0.0, 255.0) as u8,
    ])
}

fn draw_thick_segment(
    img: &mut RgbaImage,
    p0: (f64, f64),
    p1: (f64, f64),
    width: f32,
    color: Rgba<u8>,
) {
    let r = (width * 0.5).max(0.5) as f64;
    let r_outer = r + 0.5;
    let r_outer_sq = r_outer * r_outer;
    let pad = r.ceil() as i32 + 2;
    let w_max = img.width() as i32 - 1;
    let h_max = img.height() as i32 - 1;
    let x_min = (p0.0.min(p1.0).floor() as i32)
        .saturating_sub(pad)
        .max(0);
    let x_max = (p0.0.max(p1.0).ceil() as i32)
        .saturating_add(pad)
        .min(w_max);
    let y_min = (p0.1.min(p1.1).floor() as i32)
        .saturating_sub(pad)
        .max(0);
    let y_max = (p0.1.max(p1.1).ceil() as i32)
        .saturating_add(pad)
        .min(h_max);
    if x_min > x_max || y_min > y_max {
        return;
    }
    let vx = p1.0 - p0.0;
    let vy = p1.1 - p0.1;
    let len_sq = vx * vx + vy * vy;
    let seg_len = len_sq.sqrt();
    let is_steep = vy.abs() > 1e-4;
    let x_half_span = if is_steep && seg_len > 1e-9 {
        r_outer * seg_len / vy.abs() + 1.5
    } else {
        (x_max - x_min) as f64 + 1.5
    };
    let (seg_y_lo, seg_y_hi) = if p0.1 <= p1.1 { (p0, p1) } else { (p1, p0) };

    for y in y_min..=y_max {
        let fy = y as f64 + 0.5;
        let (row_x_min, row_x_max) = if is_steep {
            let t_y = ((fy - seg_y_lo.1) / (seg_y_hi.1 - seg_y_lo.1)).clamp(0.0, 1.0);
            let x_center = seg_y_lo.0 + (seg_y_hi.0 - seg_y_lo.0) * t_y;
            let lo = ((x_center - x_half_span).floor() as i32).max(x_min);
            let hi = ((x_center + x_half_span).ceil() as i32).min(x_max);
            (lo, hi)
        } else {
            (x_min, x_max)
        };
        let dy0 = fy - p0.1;
        for x in row_x_min..=row_x_max {
            let fx = x as f64 + 0.5;
            let dx0 = fx - p0.0;
            let t = if len_sq > 1e-9 {
                ((dx0 * vx + dy0 * vy) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let ddx = dx0 - vx * t;
            let ddy = dy0 - vy * t;
            let dist_sq = ddx * ddx + ddy * ddy;
            if dist_sq >= r_outer_sq {
                continue;
            }
            let cov = (r_outer - dist_sq.sqrt()).clamp(0.0, 1.0) as f32;
            if cov > 0.0 {
                blend_pixel(img, x, y, color, cov);
            }
        }
    }
}

fn fill_polygon(img: &mut RgbaImage, pts: &[(f64, f64)], color: Rgba<u8>) {
    if pts.len() < 3 {
        return;
    }
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(_, y) in pts {
        if y < min_y {
            min_y = y;
        }
        if y > max_y {
            max_y = y;
        }
    }
    let y_start = (min_y.floor() as i32).max(0);
    let y_end = (max_y.ceil() as i32).min(img.height() as i32 - 1);
    let mut xs = Vec::with_capacity(pts.len());
    let n = pts.len();
    for y in y_start..=y_end {
        let fy = y as f64 + 0.5;
        xs.clear();
        for i in 0..n {
            let (x0, y0) = pts_or_zero(pts, i);
            let (x1, y1) = pts_or_zero(pts, (i + 1) % n);
            if (y0 <= fy && y1 > fy) || (y1 <= fy && y0 > fy) {
                let t = (fy - y0) / (y1 - y0);
                xs.push(x0 + t * (x1 - x0));
            }
        }
        xs.sort_by(f64::total_cmp);
        for pair in xs.as_chunks::<2>().0 {
            let x0 = ((pair[0] - 0.5).ceil() as i32).max(0);
            let x1 = ((pair[1] - 0.5).floor() as i32).min(img.width() as i32 - 1);
            for x in x0..=x1 {
                blend_pixel(img, x, y, color, 1.0);
            }
        }
    }
}

fn fill_circle_aa(img: &mut RgbaImage, cx: f64, cy: f64, r: f64, color: Rgba<u8>) {
    if r <= 0.0 {
        return;
    }
    let x_min = ((cx - r - 1.0).floor() as i32).max(0);
    let x_max = ((cx + r + 1.0).ceil() as i32).min(img.width() as i32 - 1);
    let y_min = ((cy - r - 1.0).floor() as i32).max(0);
    let y_max = ((cy + r + 1.0).ceil() as i32).min(img.height() as i32 - 1);
    for y in y_min..=y_max {
        let dy = y as f64 + 0.5 - cy;
        for x in x_min..=x_max {
            let dx = x as f64 + 0.5 - cx;
            let cov = (r + 0.5 - (dx * dx + dy * dy).sqrt()).clamp(0.0, 1.0) as f32;
            if cov > 0.0 {
                blend_pixel(img, x, y, color, cov);
            }
        }
    }
}

fn fill_ellipse_aa(img: &mut RgbaImage, cx: f64, cy: f64, rx: f64, ry: f64, color: Rgba<u8>) {
    if rx <= 0.5 || ry <= 0.5 {
        return;
    }
    let x_min = ((cx - rx - 1.0).floor() as i32).max(0);
    let x_max = ((cx + rx + 1.0).ceil() as i32).min(img.width() as i32 - 1);
    let y_min = ((cy - ry - 1.0).floor() as i32).max(0);
    let y_max = ((cy + ry + 1.0).ceil() as i32).min(img.height() as i32 - 1);
    let min_r = rx.min(ry);
    for y in y_min..=y_max {
        let ny = (y as f64 + 0.5 - cy) / ry;
        for x in x_min..=x_max {
            let nx = (x as f64 + 0.5 - cx) / rx;
            let dist = (nx * nx + ny * ny).sqrt();
            let cov = ((1.0 - dist) * min_r + 0.5).clamp(0.0, 1.0) as f32;
            if cov > 0.0 {
                blend_pixel(img, x, y, color, cov);
            }
        }
    }
}

fn is_windows_reserved_stem(stem: &str) -> bool {
    let upper = stem.to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

fn sanitize_filename(raw: Option<&str>, default_prefix: &str, ext: &str) -> String {
    if let Some(name) = raw.map(str::trim).filter(|s| !s.is_empty()) {
        let base = Path::new(name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(default_prefix);
        let cleaned: String = base
            .chars()
            .take(80)
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
            .collect();
        let trimmed = cleaned.trim_matches('_');
        if !trimmed.is_empty() {
            if is_windows_reserved_stem(trimmed) {
                return format!("_{trimmed}.{ext}");
            }
            return format!("{trimmed}.{ext}");
        }
    }
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("{default_prefix}_{ts}.{ext}")
}

/// Renders a crisp multi-layer anti-aliased PNG picture completely offline.
pub fn execute_render_picture(args: &Value) -> Result<String> {
    let width = (f64_field(args, "width", 1024.0).round() as u32).clamp(MIN_CANVAS_DIM, MAX_CANVAS_DIM);
    let height = (f64_field(args, "height", 1024.0).round() as u32).clamp(MIN_CANVAS_DIM, MAX_CANVAS_DIM);
    let mut img = RgbaImage::new(width, height);
    fill_background(&mut img, args.get("background"));

    let global_map = parse_canvas_mapping(args, Some(width as f64), Some(height as f64));
    let layers = args
        .get("layers")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    const MAX_RENDER_LAYERS: usize = 512;
    if layers.len() > MAX_RENDER_LAYERS {
        bail!("too many layers ({}); max is {MAX_RENDER_LAYERS}", layers.len());
    }

    let mut rendered_layers = 0usize;
    let mut skipped_errors: Vec<String> = Vec::new();
    for (idx, layer) in layers.iter().enumerate() {
        if desktop_control::emergency_stop_requested() {
            bail!("Emergency stop triggered during picture rendering.");
        }
        let opacity = f64_field(layer, "opacity", 1.0) as f32;
        let fill_col = layer
            .get("fill")
            .and_then(Value::as_str)
            .and_then(|h| parse_hex_color(h, opacity));
        let stroke_col = layer
            .get("stroke")
            .and_then(Value::as_str)
            .and_then(|h| parse_hex_color(h, opacity));
        let stroke_w = f64_field(layer, "stroke_width", 3.0).clamp(0.5, 64.0) as f32;
        let local_norm = layer.get("normalized").and_then(Value::as_bool);
        let layer_map = global_map.map(|mut m| {
            if let Some(n) = local_norm {
                m.normalized = n;
            }
            m
        });
        let kind = layer
            .get("type")
            .or_else(|| layer.get("shape"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();

        let needs_strokes = stroke_col.is_some()
            || (fill_col.is_some()
                && matches!(
                    kind.as_str(),
                    "rect" | "rectangle" | "rounded_rect" | "polygon" | "star"
                ));
        let cached_strokes = if needs_strokes {
            match shape_to_strokes(layer, layer_map.as_ref()) {
                Ok(s) => Some(s),
                Err(err) => {
                    skipped_errors.push(format!("layer {idx}: {err:#}"));
                    None
                }
            }
        } else {
            None
        };

        let mut drew_layer = false;
        if let Some(fc) = fill_col {
            match kind.as_str() {
                "circle" => {
                    match (req_f64(layer, "cx"), req_f64(layer, "cy"), req_f64(layer, "r")) {
                        (Ok(cx), Ok(cy), Ok(r)) => {
                            let (mcx, mcy) = map_pt((cx, cy), layer_map.as_ref());
                            let mr = layer_map.as_ref().map_or(r, |m| m.map_scalar(r));
                            fill_circle_aa(&mut img, mcx, mcy, mr, fc);
                            drew_layer = true;
                        }
                        _ => skipped_errors.push(format!("layer {idx}: circle requires cx, cy, r")),
                    }
                }
                "ellipse" => {
                    match (
                        req_f64(layer, "cx"),
                        req_f64(layer, "cy"),
                        req_f64(layer, "rx"),
                        req_f64(layer, "ry"),
                    ) {
                        (Ok(cx), Ok(cy), Ok(rx), Ok(ry)) => {
                            let (mcx, mcy) = map_pt((cx, cy), layer_map.as_ref());
                            let mrx = layer_map.as_ref().map_or(rx, |m| m.map_rx(rx));
                            let mry = layer_map.as_ref().map_or(ry, |m| m.map_ry(ry));
                            fill_ellipse_aa(&mut img, mcx, mcy, mrx, mry, fc);
                            drew_layer = true;
                        }
                        _ => skipped_errors
                            .push(format!("layer {idx}: ellipse requires cx, cy, rx, ry")),
                    }
                }
                "rect" | "rectangle" | "rounded_rect" | "polygon" | "star" => {
                    if let Some(strokes) = cached_strokes.as_ref()
                        && let Some(pts) = strokes.first()
                    {
                        fill_polygon(&mut img, pts, fc);
                        drew_layer = true;
                    }
                }
                other if !other.is_empty() => {
                    skipped_errors.push(format!("layer {idx}: unsupported fill shape '{other}'"));
                }
                _ => {
                    skipped_errors.push(format!("layer {idx}: missing 'type' field"));
                }
            }
        }

        if let Some(sc) = stroke_col
            && let Some(strokes) = cached_strokes
        {
            for pts in strokes {
                for w in pts.windows(2) {
                    if let (Some(&p0), Some(&p1)) = (w.first(), w.get(1)) {
                        draw_thick_segment(&mut img, p0, p1, stroke_w, sc);
                    }
                }
            }
            drew_layer = true;
        }
        if drew_layer {
            rendered_layers = rendered_layers.saturating_add(1);
        }
    }

    if !layers.is_empty() && rendered_layers == 0 && !skipped_errors.is_empty() {
        bail!(
            "No valid layers rendered ({}).",
            skipped_errors.join("; ")
        );
    }

    let dir: PathBuf = pictures_dir();
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("failed to create pictures directory {}", dir.display()))?;
    let filename = sanitize_filename(args.get("filename").and_then(Value::as_str), "jarvis_picture", "png");
    let out_path = dir.join(filename);
    img.save(&out_path)
        .with_context(|| format!("failed to save PNG to {}", out_path.display()))?;

    let open_after = args.get("open_after").and_then(Value::as_bool).unwrap_or(true);
    if open_after {
        let _ = open::that_detached(&out_path);
    }

    if skipped_errors.is_empty() {
        Ok(format!(
            "Rendered {width}x{height} picture with {rendered_layers} layer(s) to {}.",
            out_path.display()
        ))
    } else {
        Ok(format!(
            "Rendered {width}x{height} picture with {rendered_layers}/{} layer(s) to {} (skipped: {}).",
            layers.len(),
            out_path.display(),
            skipped_errors.join("; ")
        ))
    }
}

/// Arranges multiple desktop windows into a coordinated workspace layout in one call.
pub fn execute_arrange_workspace(args: &Value, cfg: &DesktopControlConfig) -> Result<String> {
    let slots = args
        .get("slots")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("missing 'slots' array"))?;
    const MAX_SLOTS: usize = 16;
    if slots.is_empty() {
        bail!("'slots' array cannot be empty");
    }
    if slots.len() > MAX_SLOTS {
        bail!("too many workspace slots ({}); max is {MAX_SLOTS}", slots.len());
    }

    let mut summary = Vec::with_capacity(slots.len());
    for slot in slots {
        desktop_control::wait_if_paused()?;
        if desktop_control::emergency_stop_requested() {
            bail!("Emergency stop triggered during workspace arrangement.");
        }
        let app = slot
            .get("app")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow!("slot missing 'app' name"))?;
        let layout = slot
            .get("layout")
            .and_then(Value::as_str)
            .unwrap_or("left")
            .trim()
            .to_ascii_lowercase();
        let launch_if_missing = slot
            .get("launch_if_missing")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let monitor = slot.get("monitor").and_then(Value::as_u64).map(|v| v as usize);

        if desktop_control::looks_like_url(app) {
            desktop_control::check_url_policy(app, cfg)?;
        } else {
            desktop_control::check_app_denylist(app, cfg)?;
        }

        let mut matched_window = desktop_control::find_window_matching(app);
        if let Some(window) = &matched_window {
            desktop_control::check_window_policy(&window.title, cfg)?;
        }
        let mut found = matched_window.is_some();
        if !found && launch_if_missing {
            desktop_control::launch_app_with_policy(app, Some(cfg))?;
            for _ in 0..10 {
                desktop_control::wait_if_paused()?;
                if desktop_control::emergency_stop_requested() {
                    bail!("Emergency stop triggered while waiting for '{app}'.");
                }
                std::thread::sleep(Duration::from_millis(250));
                matched_window = desktop_control::find_window_matching(app);
                if let Some(window) = &matched_window {
                    desktop_control::check_window_policy(&window.title, cfg)?;
                    found = true;
                    break;
                }
            }
        }
        if !found {
            summary.push(format!("{app}: not open"));
            continue;
        }
        if let Some(mon_idx) = monitor
            && let Err(err) = desktop_control::move_window_to_monitor_index(app, mon_idx)
        {
            summary.push(format!("{app}: {err:#}"));
            continue;
        }
        let res = match layout.as_str() {
            "maximize" | "max" => desktop_control::maximize_window(app),
            "left" => desktop_control::snap_window(app, desktop_control::SnapEdge::Left),
            "right" => desktop_control::snap_window(app, desktop_control::SnapEdge::Right),
            "top_left" => desktop_control::snap_window(app, desktop_control::SnapEdge::TopLeft),
            "top_right" => desktop_control::snap_window(app, desktop_control::SnapEdge::TopRight),
            "bottom_left" => desktop_control::snap_window(app, desktop_control::SnapEdge::BottomLeft),
            "bottom_right" => desktop_control::snap_window(app, desktop_control::SnapEdge::BottomRight),
            "center" => desktop_control::snap_window(app, desktop_control::SnapEdge::Center),
            other => Err(anyhow!("unsupported layout '{other}'")),
        };
        match res {
            Ok(_) => summary.push(format!("{app} -> {layout}")),
            Err(err) => summary.push(format!("{app}: {err:#}")),
        }
    }

    Ok(format!("Workspace arranged: {}.", summary.join(", ")))
}
