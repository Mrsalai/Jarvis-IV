# J.A.R.V.I.S. IV v0.1.3

Maintenance, security, stability, and performance release for Windows x64.

## Highlights

- **Security & Safety Policy Hardening**
  - Fixed `keyboard_press` (`combo`), app/window allowlist & denylist (`target`/`title_query`), `desktop_actions` batch gating, URL host matching, and multi-call Tier-2 approval queuing.
- **Voice, Audio & Stability Fixes**
  - Barge-in now immediately invalidates queued TTS jobs so J.A.R.V.I.S. won't speak over you.
  - Streaming TTS no longer reads fenced code blocks aloud verbatim and handles CRLF line endings.
  - Fixed COM cleanup (`CoUninitialize`), system tray shutdown deadlock, UTF-8 app-name slicing panic, `mouse_drag` release safety, and audio device-loss recovery.
  - Fixed `settings.toml` handling for `provider = "auto"` and unknown `[jarvis_hud]` fields.
- **Performance & UX Optimizations**
  - Eliminated per-frame VAD allocations and per-packet loopback `Vec` allocations.
  - Switched AEC norm calculation to incremental `O(1)` with stale reference backlog trimming.
  - Made desktop tool execution non-blocking async and removed UI Automation element cloning.
  - Lowered hidden floating HUD tick rate to 150 ms and added `WS_EX_NOACTIVATE` so wake-word reveals don't steal focus.
  - Added upfront AI-assisted development note in `README.md`.

## Getting Started

1. Download `Jarvis-IV-v0.1.3-windows-x64.zip` below.
2. Extract it to any folder (for example `C:\Apps\JARVIS\`).
3. Run `jarvis.exe` to complete the Setup Wizard (or replace `jarvis.exe` in your existing portable folder).
