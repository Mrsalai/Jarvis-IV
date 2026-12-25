//! Stark / J.A.R.V.I.S. holographic palette and Iced 0.14 widget styles.

use iced::border::Radius;
use iced::widget::{button, container, progress_bar};
use iced::{Background, Border, Color, Theme, theme::Palette};

/// Deep space background.
pub const BG_DEEP: Color = Color::from_rgb(0.027, 0.043, 0.071); // #070B12
/// Primary card / sidebar surface.
pub const BG_SURFACE: Color = Color::from_rgb(0.051, 0.082, 0.133); // #0D1522
/// Elevated control background.
pub const BG_ELEVATED: Color = Color::from_rgb(0.071, 0.122, 0.200); // #121F33
/// Primary Arc Reactor cyan.
pub const CYAN_CORE: Color = Color::from_rgb(0.133, 0.827, 0.933); // #22D3EE
/// Secondary cyan glow.
pub const CYAN_GLOW: Color = Color::from_rgb(0.220, 0.741, 0.973); // #38BDF8
/// Amber / warning accent.
pub const AMBER: Color = Color::from_rgb(0.961, 0.620, 0.043); // #F59E0B
/// Green / operational status.
pub const GREEN_OK: Color = Color::from_rgb(0.133, 0.773, 0.369); // #22C55E
/// Red / danger & emergency stop.
pub const RED_DANGER: Color = Color::from_rgb(0.937, 0.267, 0.267); // #EF4444
/// Muted slate state.
pub const SLATE_MUTED: Color = Color::from_rgb(0.392, 0.455, 0.545); // #64748B
/// Primary light text.
pub const TEXT_PRIMARY: Color = Color::from_rgb(0.886, 0.945, 1.000); // #E2F1FF
/// Secondary muted text.
pub const TEXT_MUTED: Color = Color::from_rgb(0.580, 0.639, 0.722); // #94A3B8
/// Subtle holographic panel border.
pub const BORDER_SUBTLE: Color = Color::from_rgb(0.118, 0.227, 0.373); // #1E3A5F
/// Softer border for nested panels and chat bubbles.
pub const BORDER_MUTED: Color = Color::from_rgba(0.580, 0.639, 0.722, 0.16);

/// Builds the custom J.A.R.V.I.S. Iced theme.
pub fn stark_theme() -> Theme {
    Theme::custom(
        "J.A.R.V.I.S.".to_owned(),
        Palette {
            background: BG_DEEP,
            text: TEXT_PRIMARY,
            primary: CYAN_CORE,
            success: GREEN_OK,
            warning: AMBER,
            danger: RED_DANGER,
        },
    )
}

/// Holographic surface card style.
pub fn card_style(_theme: &Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(BG_SURFACE)),
        border: Border {
            color: BORDER_SUBTLE,
            width: 1.0,
            radius: Radius::from(10.0),
        },
        text_color: Some(TEXT_PRIMARY),
        ..container::Style::default()
    }
}

/// Elevated inner box style.
pub fn elevated_style(_theme: &Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(BG_ELEVATED)),
        border: Border {
            color: Color::from_rgba(CYAN_CORE.r, CYAN_CORE.g, CYAN_CORE.b, 0.22),
            width: 1.0,
            radius: Radius::from(8.0),
        },
        text_color: Some(TEXT_PRIMARY),
        ..container::Style::default()
    }
}

/// Sidebar container style.
pub fn sidebar_style(_theme: &Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(Color::from_rgb(0.035, 0.055, 0.090))),
        border: Border {
            color: BORDER_SUBTLE,
            width: 1.0,
            radius: Radius::from(0.0),
        },
        text_color: Some(TEXT_PRIMARY),
        ..container::Style::default()
    }
}

/// Header bar style.
pub fn header_style(_theme: &Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(Color::from_rgb(0.043, 0.067, 0.110))),
        border: Border {
            color: BORDER_SUBTLE,
            width: 1.0,
            radius: Radius::from(0.0),
        },
        text_color: Some(TEXT_PRIMARY),
        ..container::Style::default()
    }
}

/// Small status pill badge.
pub fn badge_style(accent: Color) -> impl Fn(&Theme) -> container::Style {
    move |_theme: &Theme| container::Style {
        background: Some(Background::Color(Color::from_rgba(
            accent.r, accent.g, accent.b, 0.16,
        ))),
        border: Border {
            color: Color::from_rgba(accent.r, accent.g, accent.b, 0.55),
            width: 1.0,
            radius: Radius::from(999.0),
        },
        text_color: Some(accent),
        ..container::Style::default()
    }
}

/// Notification banner style (`ok = true` for success, `false` for warning/error).
pub fn alert_banner_style(ok: bool) -> impl Fn(&Theme) -> container::Style {
    let accent = if ok { GREEN_OK } else { AMBER };
    move |_theme: &Theme| container::Style {
        background: Some(Background::Color(Color::from_rgba(
            accent.r, accent.g, accent.b, 0.14,
        ))),
        border: Border {
            color: Color::from_rgba(accent.r, accent.g, accent.b, 0.6),
            width: 1.0,
            radius: Radius::from(8.0),
        },
        text_color: Some(TEXT_PRIMARY),
        ..container::Style::default()
    }
}

/// Primary cyan action button.
pub fn primary_button(_theme: &Theme, status: button::Status) -> button::Style {
    let bg = match status {
        button::Status::Hovered => Color::from_rgb(0.25, 0.88, 0.96),
        button::Status::Pressed => Color::from_rgb(0.08, 0.68, 0.80),
        button::Status::Disabled => SLATE_MUTED,
        button::Status::Active => CYAN_CORE,
    };
    button::Style {
        background: Some(Background::Color(bg)),
        text_color: BG_DEEP,
        border: Border {
            color: Color::TRANSPARENT,
            width: 0.0,
            radius: Radius::from(7.0),
        },
        ..button::Style::default()
    }
}

/// Danger red button (emergency stop / stop engine).
pub fn danger_button(_theme: &Theme, status: button::Status) -> button::Style {
    let bg = match status {
        button::Status::Hovered => Color::from_rgb(0.97, 0.36, 0.36),
        button::Status::Pressed => Color::from_rgb(0.78, 0.18, 0.18),
        button::Status::Disabled => SLATE_MUTED,
        button::Status::Active => RED_DANGER,
    };
    button::Style {
        background: Some(Background::Color(bg)),
        text_color: Color::WHITE,
        border: Border {
            color: Color::TRANSPARENT,
            width: 0.0,
            radius: Radius::from(7.0),
        },
        ..button::Style::default()
    }
}

/// Secondary outlined holographic button.
pub fn ghost_button(_theme: &Theme, status: button::Status) -> button::Style {
    let (bg, border_color) = match status {
        button::Status::Hovered => (
            Color::from_rgba(CYAN_CORE.r, CYAN_CORE.g, CYAN_CORE.b, 0.15),
            CYAN_CORE,
        ),
        button::Status::Pressed => (
            Color::from_rgba(CYAN_CORE.r, CYAN_CORE.g, CYAN_CORE.b, 0.25),
            CYAN_GLOW,
        ),
        button::Status::Disabled => (BG_SURFACE, SLATE_MUTED),
        button::Status::Active => (BG_ELEVATED, BORDER_SUBTLE),
    };
    button::Style {
        background: Some(Background::Color(bg)),
        text_color: if matches!(status, button::Status::Disabled) {
            TEXT_MUTED
        } else {
            TEXT_PRIMARY
        },
        border: Border {
            color: border_color,
            width: 1.0,
            radius: Radius::from(7.0),
        },
        ..button::Style::default()
    }
}

/// Holographic progress bar style for model downloads and bundling.
pub fn progress_bar_style(_theme: &Theme) -> progress_bar::Style {
    progress_bar::Style {
        background: Background::Color(BG_DEEP),
        bar: Background::Color(CYAN_CORE),
        border: Border {
            color: BORDER_SUBTLE,
            width: 1.0,
            radius: Radius::from(6.0),
        },
    }
}

/// Sidebar navigation button.
pub fn nav_button(active: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_theme: &Theme, status: button::Status| {
        let (bg, text_color) = match status {
            button::Status::Disabled => (Color::TRANSPARENT, TEXT_MUTED),
            button::Status::Pressed => (
                Color::from_rgba(CYAN_CORE.r, CYAN_CORE.g, CYAN_CORE.b, 0.22),
                CYAN_CORE,
            ),
            button::Status::Hovered if active => (
                Color::from_rgba(CYAN_CORE.r, CYAN_CORE.g, CYAN_CORE.b, 0.20),
                CYAN_CORE,
            ),
            button::Status::Hovered => (
                Color::from_rgba(CYAN_CORE.r, CYAN_CORE.g, CYAN_CORE.b, 0.08),
                TEXT_PRIMARY,
            ),
            button::Status::Active if active => (
                Color::from_rgba(CYAN_CORE.r, CYAN_CORE.g, CYAN_CORE.b, 0.16),
                CYAN_CORE,
            ),
            button::Status::Active => (Color::TRANSPARENT, TEXT_PRIMARY),
        };
        button::Style {
            background: Some(Background::Color(bg)),
            text_color,
            border: Border {
                color: if active {
                    Color::from_rgba(CYAN_CORE.r, CYAN_CORE.g, CYAN_CORE.b, 0.45)
                } else {
                    Color::TRANSPARENT
                },
                width: if active { 1.0 } else { 0.0 },
                radius: Radius::from(8.0),
            },
            ..button::Style::default()
        }
    }
}

/// Primary section card with generous corner radius and soft border.
pub fn section_card_style(_theme: &Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(BG_SURFACE)),
        border: Border {
            color: BORDER_SUBTLE,
            width: 1.0,
            radius: Radius::from(12.0),
        },
        text_color: Some(TEXT_PRIMARY),
        ..container::Style::default()
    }
}

/// Soft nested panel used to group related rows inside a section card.
pub fn subtle_panel_style(_theme: &Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(BG_ELEVATED)),
        border: Border {
            color: BORDER_MUTED,
            width: 1.0,
            radius: Radius::from(8.0),
        },
        text_color: Some(TEXT_PRIMARY),
        ..container::Style::default()
    }
}

/// Chat bubble style for the user's messages.
pub fn user_bubble_style(_theme: &Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(Color::from_rgba(
            CYAN_CORE.r,
            CYAN_CORE.g,
            CYAN_CORE.b,
            0.10,
        ))),
        border: Border {
            color: Color::from_rgba(CYAN_CORE.r, CYAN_CORE.g, CYAN_CORE.b, 0.30),
            width: 1.0,
            radius: Radius::from(10.0),
        },
        text_color: Some(TEXT_PRIMARY),
        ..container::Style::default()
    }
}

/// Chat bubble style for J.A.R.V.I.S.'s replies.
pub fn assistant_bubble_style(_theme: &Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(BG_ELEVATED)),
        border: Border {
            color: Color::from_rgba(GREEN_OK.r, GREEN_OK.g, GREEN_OK.b, 0.28),
            width: 1.0,
            radius: Radius::from(10.0),
        },
        text_color: Some(TEXT_PRIMARY),
        ..container::Style::default()
    }
}

/// Segmented pill tab button used inside Settings sub-navigation.
pub fn pill_tab_button(active: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_theme: &Theme, status: button::Status| {
        let (bg, text_color) = match status {
            button::Status::Disabled => (BG_SURFACE, TEXT_MUTED),
            button::Status::Pressed if active => (Color::from_rgb(0.08, 0.68, 0.80), BG_DEEP),
            button::Status::Pressed => (
                Color::from_rgba(CYAN_CORE.r, CYAN_CORE.g, CYAN_CORE.b, 0.22),
                TEXT_PRIMARY,
            ),
            button::Status::Hovered if active => (Color::from_rgb(0.25, 0.88, 0.96), BG_DEEP),
            button::Status::Hovered => (
                Color::from_rgba(CYAN_CORE.r, CYAN_CORE.g, CYAN_CORE.b, 0.14),
                TEXT_PRIMARY,
            ),
            button::Status::Active if active => (CYAN_CORE, BG_DEEP),
            button::Status::Active => (BG_ELEVATED, TEXT_PRIMARY),
        };
        button::Style {
            background: Some(Background::Color(bg)),
            text_color,
            border: Border {
                color: if active {
                    Color::TRANSPARENT
                } else {
                    BORDER_MUTED
                },
                width: 1.0,
                radius: Radius::from(999.0),
            },
            ..button::Style::default()
        }
    }
}

/// Thin horizontal divider container.
pub fn divider_style(_theme: &Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(BORDER_MUTED)),
        ..container::Style::default()
    }
}
