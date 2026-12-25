//! Lean portable Iron Man–themed Iced 0.14 desktop GUI, floating HUD, and
//! 5-step Setup Wizard for J.A.R.V.I.S.

pub mod agy_backend;
pub mod agent_bridge;
pub mod app;
pub mod arc_reactor;
pub mod floating_hud;
pub mod floating_orb;
pub mod follow_up;
pub mod mcp_desktop;
pub mod memory;
pub mod multitask;
pub mod settings_io;
pub mod theme;
pub mod tray;
pub mod wake_reply;
pub mod wizard;

use iced::Color;

pub use agent_bridge::{AgentCommand, AgentEvent, AgentHandle, spawn_agent_bridge};
pub use app::{JarvisGuiApp, LaunchMode, Message, SettingsSection, Tab};
pub use arc_reactor::ReactorPhase;
pub use follow_up::reply_expects_follow_up;
pub use memory::{MemoryCategory, MemoryEntry, MemorySource, SharedMemory};
pub use floating_hud::{
    FloatingOrbCanvas, HudPlacement, ORB_RADIUS_FRACTION, ORB_VIEWPORT_HEIGHT, ORB_VIEWPORT_WIDTH,
    hud_placement_path, load_hud_placement, orb_open_ease_back, orb_presence_radius_factor,
    orb_reveal_alpha, save_hud_placement, speaking_scale_factor,
};
pub use settings_io::{
    HudConfig, JarvisGuiConfig, LLM_PROVIDERS, LlmProviderConfig, ModelCheck, ModelHealth,
    PortableHome, ProviderPreset, auto_detect_model, default_home, is_jarvis_configured,
    load_gui_config, load_skills_prompt, provider_preset, save_gui_config,
};
pub use tray::{TrayEvent, TrayHandle};
pub use wake_reply::{WAKE_ACKNOWLEDGEMENTS, WakeGreeter, is_sleep_phrase};
pub use wizard::WizardStep;

#[cfg(test)]
mod tests;

fn window_theme(_app: &JarvisGuiApp, _id: iced::window::Id) -> iced::Theme {
    theme::stark_theme()
}

/// Launches the unified J.A.R.V.I.S. system tray daemon hosting both the
/// Control Center / Setup Wizard and the floating holographic orb HUD.
pub fn run_tray_app(home: PortableHome, mode: LaunchMode) -> iced::Result {
    home.ensure_dirs();
    jarvis_desktop::config::set_audit_logs_dir(home.logs_dir());
    jarvis_desktop::config::set_pictures_dir(home.root().join("pictures"));

    iced::daemon(
        move || JarvisGuiApp::boot(home.clone(), mode),
        JarvisGuiApp::update,
        JarvisGuiApp::view_window,
    )
    .title(JarvisGuiApp::window_title)
    .subscription(JarvisGuiApp::subscription)
    .theme(window_theme)
    .style(|_, _| iced::theme::Style {
        background_color: Color::TRANSPARENT,
        text_color: theme::TEXT_PRIMARY,
    })
    .run()
}

/// Launches the unified tray app opening directly to the Control Center / Setup Wizard.
pub fn run_gui(home: PortableHome) -> iced::Result {
    run_tray_app(home, LaunchMode::ControlCenter)
}
