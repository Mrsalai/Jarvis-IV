//! Lightweight procedural Stark-style audio earcons (zero external assets).
//!
//! Pre-rendered at [`CHIME_SAMPLE_RATE`] with smooth Hann envelopes so cues
//! feel crisp, holographic, and unobtrusive.

use std::f32::consts::TAU;

/// Output sample rate for procedural earcons.
pub const CHIME_SAMPLE_RATE: u32 = 24_000;

/// Named earcon cues played on key J.A.R.V.I.S. state transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChimeKind {
    /// Ascending two-note holographic ping on wake word or hotkey summon.
    Wake,
    /// Short soft pulse confirming an utterance was captured.
    Captured,
    /// Gentle descending stand-down tone when entering sleep.
    Sleep,
    /// Crisp double-chime attention tone for approval / cloud-guard prompts.
    Approval,
    /// Firm low double-beep when Emergency Stop engages.
    EmergencyStop,
}

fn append_tone(out: &mut Vec<f32>, freq_hz: f32, duration_ms: u32, amplitude: f32) {
    let frames = ((CHIME_SAMPLE_RATE as u64) * (duration_ms as u64) / 1000).max(1) as usize;
    let denom = frames.saturating_sub(1).max(1) as f32;
    out.reserve(frames);
    for i in 0..frames {
        let t = i as f32 / CHIME_SAMPLE_RATE as f32;
        let phase = i as f32 / denom;
        // Smooth Hann window eliminates clicks at tone start and end.
        let env = 0.5 * (1.0 - (TAU * phase).cos());
        let fundamental = (TAU * freq_hz * t).sin();
        let overtone = 0.18 * (TAU * freq_hz * 2.0 * t).sin();
        let sample = ((fundamental + overtone) * env * amplitude).clamp(-1.0, 1.0);
        out.push(sample);
    }
}

fn append_silence(out: &mut Vec<f32>, duration_ms: u32) {
    let frames = ((CHIME_SAMPLE_RATE as u64) * (duration_ms as u64) / 1000) as usize;
    out.resize(out.len().saturating_add(frames), 0.0);
}

/// Renders the requested earcon into mono `f32` PCM at [`CHIME_SAMPLE_RATE`].
pub fn render_chime(kind: ChimeKind) -> Vec<f32> {
    let mut out = Vec::with_capacity(4096);
    match kind {
        ChimeKind::Wake => {
            append_tone(&mut out, 660.0, 42, 0.14);
            append_silence(&mut out, 14);
            append_tone(&mut out, 990.0, 56, 0.16);
        }
        ChimeKind::Captured => {
            append_tone(&mut out, 880.0, 48, 0.10);
        }
        ChimeKind::Sleep => {
            append_tone(&mut out, 740.0, 52, 0.12);
            append_silence(&mut out, 16);
            append_tone(&mut out, 440.0, 68, 0.11);
        }
        ChimeKind::Approval => {
            append_tone(&mut out, 784.0, 50, 0.14);
            append_silence(&mut out, 28);
            append_tone(&mut out, 1046.5, 62, 0.15);
        }
        ChimeKind::EmergencyStop => {
            append_tone(&mut out, 330.0, 65, 0.18);
            append_silence(&mut out, 30);
            append_tone(&mut out, 262.0, 75, 0.18);
        }
    }
    out
}
