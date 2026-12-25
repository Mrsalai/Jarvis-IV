//! Visual phase definitions for the Stark holographic orb and status badges.

use iced::Color;

use crate::theme::SLATE_MUTED;

/// Visual state driving the orb's color and status badge label.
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
}
