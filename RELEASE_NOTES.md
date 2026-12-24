# J.A.R.V.I.S. IV v0.2.0

A major upgrade adding **10 new native Windows tools**, a standalone **`--mcp-desktop` MCP server**, synthesized **Stark-HUD chimes & `Alt+J` global hotkey**, live **TTS speed/volume sliders**, hot-path **audio/UI optimizations**, and **Control Center QoL**.

## Highlights

- **Live Voice Speed & Volume Sliders**
  - Adjusting voice speed or loudness in Settings now applies immediately to the running voice worker without restarting.
- **Audio, Stability & Hot-Path Optimizations**
  - `opt-level = 3` for `jarvis-voice`, cached Blackman-sinc resampler tables, AEC NLMS reset & inner-loop speedup, Whisper locale normalization, desktop tool thread `catch_unwind`, idle UI/bridge CPU throttling, UIA app-list enforcement, and `Win+R`/`Win+X` risky shortcut gating.
- **Peak J.A.R.V.I.S. Feel**
  - Synthesized sci-fi UI chimes (wake, sleep, approval, emergency stop), global **`Alt+J`** summon hotkey, live `ACTION` telemetry pill and inline **`[Allow]` / `[Deny]`** approval buttons on the floating orb HUD, voice-only Cloud Guard confirmation fix, and instant barge-in echo/wake-buffer reset.
- **10 New Native Windows Tools & `--mcp-desktop` Server**
  - Expanded from 24 to **34** desktop tools: `get_system_status`, `get_clipboard`, `set_clipboard`, `list_monitors`, `system_media_control`, `find_files`, `set_timer`, `list_timers`, `cancel_timer`, and `system_power`, plus optional region `capture_screen` and quarter/center `snap_window`.
  - Added `jarvis.exe --mcp-desktop` stdio JSON-RPC 2.0 MCP server gated by `jarvis-policy`.
- **Control Center QoL**
  - Live Home System Vitals, Mic Input VU meter, clickable starter prompts, persistent auto-scrolling chat history (`logs/chat_history.json`) with a Clear button, searchable/filterable color-coded Activity Logs, and live **Reload Skills** without restarting.

## Getting Started

1. Download `Jarvis-IV-v0.2.0-windows-x64.zip` below.
2. Extract it to any folder (for example `C:\Apps\JARVIS\`).
3. Run `jarvis.exe` to complete the Setup Wizard (or replace `jarvis.exe` in your existing portable folder).
