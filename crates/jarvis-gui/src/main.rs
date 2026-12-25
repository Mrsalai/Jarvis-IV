#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use jarvis_gui::LaunchMode;

fn main() -> iced::Result {
    let home = jarvis_gui::default_home();
    let mut mode = LaunchMode::Auto;

    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--gui" => mode = LaunchMode::ControlCenter,
            "--setup" => mode = LaunchMode::SetupWizard,
            "--hud" => mode = LaunchMode::HudOnly,
            "--mcp-desktop" => {
                home.ensure_dirs();
                jarvis_desktop::config::set_audit_logs_dir(home.logs_dir());
                jarvis_desktop::config::set_pictures_dir(home.root().join("pictures"));
                if let Err(err) = jarvis_gui::mcp_desktop::run_stdio_mcp_server(&home) {
                    eprintln!("jarvis mcp-desktop error: {err}");
                    std::process::exit(1);
                }
                return Ok(());
            }
            _ => {}
        }
    }

    jarvis_gui::run_tray_app(home, mode)
}
