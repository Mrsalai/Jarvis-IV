//! Visual phase definitions for the Stark holographic orb and status badges.

use iced::Color;

use crate::theme::{AMBER, CYAN_GLOW, RED_DANGER, SLATE_MUTED};

/// Visual state driving the orb's color and status badge label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReactorPhase {
    Standby,
    Listening,
    Thinking,
    Speaking,
    Paused,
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
            Self::Paused => "PAUSED",
            Self::Error => "ERROR",
            Self::Muted => "MUTED",
            Self::EmergencyStop => "EMERGENCY STOP",
        }
    }

    /// Primary holographic color for this phase (cobalt standby, cyan listening, amber thinking, emerald speaking, red error).
    pub fn accent_color(self) -> Color {
        match self {
            Self::Standby => CYAN_GLOW,
            Self::Listening => Color::from_rgb(0.00, 0.90, 1.00),
            Self::Thinking => AMBER,
            Self::Speaking => Color::from_rgb(0.06, 0.73, 0.51),
            Self::Paused => Color::from_rgb(1.00, 0.80, 0.20),
            Self::Error | Self::EmergencyStop => RED_DANGER,
            Self::Muted => SLATE_MUTED,
        }
    }
}
