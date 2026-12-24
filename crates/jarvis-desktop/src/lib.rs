//! Native Windows PC-control tools for `rig-harness`.
//!
//! Registers window management, UI Automation, mouse/keyboard input, app
//! launching, and multimodal screen capture tools directly in `rig-ecs`,
//! sharing emergency stop state with `jarvis-policy`.
//!
//! ```no_run
//! use jarvis_desktop::JarvisDesktopPlugin;
//! use rig_harness::prelude::*;
//!
//! let mut app = App::new();
//! app.add_plugins(JarvisDesktopPlugin);
//! ```

pub mod config;
pub mod desktop_control;
pub mod system_tools;
pub mod tools;
pub mod ui_automation;

#[cfg(feature = "harness")]
use bevy_app::prelude::*;
#[cfg(feature = "harness")]
use bevy_ecs::prelude::*;
#[cfg(feature = "harness")]
use jarvis_policy::EmergencyStop;
#[cfg(feature = "harness")]
use rig_harness::prelude::*;

pub use config::{CursorMode, DesktopControlConfig, cursor_mode, set_cursor_mode};
pub use tools::{DESKTOP_TOOL_COUNT, register_desktop_tools};

#[cfg(all(test, feature = "harness"))]
mod tests;

/// Plugin name for logs and ownership markers.
pub const ORIGIN: &str = "jarvis-desktop";

/// Registers native Windows PC-control tools and keeps audit/stop state synced.
#[cfg(feature = "harness")]
#[derive(Default)]
pub struct JarvisDesktopPlugin;

#[cfg(feature = "harness")]
impl Plugin for JarvisDesktopPlugin {
    fn build(&self, app: &mut App) {
        app.add_setting::<DesktopControlConfig>("jarvis_desktop")
            .init_resource::<EmergencyStop>()
            .add_systems(Startup, setup_desktop_audit_dir)
            .add_systems(First, sync_emergency_stop);

        let cfg = app
            .world()
            .get_resource::<DesktopControlConfig>()
            .cloned()
            .unwrap_or_default();
        if !cfg.enabled {
            return;
        }
        let emergency_stop = app
            .world()
            .get_resource::<EmergencyStop>()
            .cloned()
            .unwrap_or_default();
        desktop_control::ensure_dpi_aware();
        register_desktop_tools(app.world_mut(), cfg, emergency_stop);
    }
}

#[cfg(feature = "harness")]
fn setup_desktop_audit_dir(home: Option<Res<RigHome>>) {
    if let Some(home) = home {
        config::set_audit_logs_dir(home.0.root().join("logs"));
    }
}

#[cfg(feature = "harness")]
fn sync_emergency_stop(stop: Res<EmergencyStop>) {
    if stop.is_active() {
        desktop_control::request_emergency_stop();
    } else if desktop_control::emergency_stop_requested() {
        desktop_control::clear_emergency_stop();
    }
}
