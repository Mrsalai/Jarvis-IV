# J.A.R.V.I.S. IV v0.5.6

Unifies emergency dismiss into a single `Escape` shortcut, cleans up the floating HUD to show only spoken words, and adds immediate spoken acknowledgements for PC actions.

## Highlights

- **Unified Dismiss / Sleep Keybind (default `Escape`)**
  - Configurable under **Settings → General → Floating Orb** (presets: `Escape`, `Alt+Q`, `F9`, `Ctrl+Shift+X`).
  - Hides the HUD, stops ongoing speech/agent output and active desktop tools, and exits listening mode back to wake-word standby without disabling wake-word listening.
  - Removed the separate **Desktop Interrupt Keybind** watcher thread and UI (existing `settings.toml` files containing `interrupt_keybind` still load cleanly).
- **Cleaner Floating HUD**
  - Removed the floating `ACTION / Running ...` pill below the orb so only spoken captions (`YOU` / `J.A.R.V.I.S.`) and safety approval prompts appear.
- **Immediate Spoken Feedback for PC Actions**
  - J.A.R.V.I.S. now immediately speaks a short, varied acknowledgement (e.g., `"On it, sir."`, `"Right away, sir."`, `"Working on it, sir."`) when beginning a PC/desktop tool call, while keeping completion confirmation.

## Upgrading

1. Download `Jarvis-IV-v0.5.6-windows-x64.zip` below.
2. Replace `jarvis.exe` in your portable folder (or extract to a new folder for a fresh setup).
