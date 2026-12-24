# J.A.R.V.I.S. IV v0.1.4

Adds the **Antigravity CLI (`agy`)** subscription backend for Windows x64.

## Highlights

- **Antigravity CLI (`agy`) Subscription Backend**
  - Select **Antigravity CLI (Subscription)** in the Setup Wizard or **Settings → LLM Provider** to use your existing signed-in Antigravity subscription (`agy login`) with no API key required.
  - Streams response deltas live into TTS, preserves conversation continuity across turns, runs with `CREATE_NO_WINDOW` (no console flash), and cancels cleanly on barge-in / Emergency Stop.
  - Includes quick-pick models (`gemini-4-hydrogen-medium`, `gemini-4-neon-medium`, `gemini-4-carbon-medium`, `claude-sonnet-5-5-medium`) and auto-detects `agy.exe` from `PATH` or `%LOCALAPPDATA%\agy\bin\agy.exe`.
- **Documentation**
  - Updated `README.md` to highlight both local and cloud LLM provider support.

## Getting Started

1. Download `Jarvis-IV-v0.1.4-windows-x64.zip` below.
2. Extract it to any folder (for example `C:\Apps\JARVIS\`).
3. Run `jarvis.exe` to complete the Setup Wizard (or replace `jarvis.exe` in your existing portable folder).
