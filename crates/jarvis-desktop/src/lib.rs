//! Native Windows PC-control tools registered directly in `rig-ecs`,
//! sharing emergency stop state with `jarvis-policy`.

pub mod config;
pub mod creative;
pub mod desktop_control;
pub mod system_tools;
pub mod tools;
pub mod ui_automation;

pub use config::{CursorMode, DesktopControlConfig, cursor_mode, set_cursor_mode};
pub use tools::{DESKTOP_TOOL_COUNT, register_desktop_tools};

#[cfg(test)]
mod tests;

/// Plugin name for logs and ownership markers.
pub const ORIGIN: &str = "jarvis-desktop";
