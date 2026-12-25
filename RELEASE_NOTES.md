# J.A.R.V.I.S. IV v0.3.3

Adds **guaranteed verbal confirmation after desktop actions**, removes the goodbye/sleep chime, and includes a broad batch of **policy, desktop, voice, and GUI bug fixes** plus leftover code cleanup.

## Highlights

- **Verbal Confirmation After Desktop Actions**
  - Strengthened persona prompts and added a guaranteed spoken confirmation fallback (`"Done, sir. ..."`) whenever a desktop action finishes so J.A.R.V.I.S. never ends a PC-control turn silently.
- **Removed Goodbye/Sleep Chime**
  - Removed the sleep sound effect when dismissing J.A.R.V.I.S. with `"goodbye"`, `"thanks"`, or sleep phrases.
- **Policy, Desktop & Voice Bug Fixes**
  - Fixed UIA `app_denylist`/`app_allowlist` targeting (`window` vs `query`), `file://`/`shell:` policy gating, `EmergencyStop` read-only tool handling and `forget_memory` tier, and `--mcp-desktop` loading `settings.toml`.
  - Upgraded to Per-Monitor V2 DPI awareness, added clipboard retry & bounds safety, non-blocking `display_off`, symlink-safe file search, and fixed `undo_last_action` and `system_media_control`.
  - Improved AEC stability (128-sample flush + pause hangover), fixed `TurnFinished`/`StopSpeaking`/`SetMuted` voice worker edge cases, added 24/32-bit mic format support, handled WASAPI silent flags, and bounded GPU→CPU fallback threads.
  - Fixed `AgyBackend` concurrent `stderr` draining, live policy sync on `SaveSettings`, HUD auto-hide/position/hotkey handling, and Control Center log filter tag matching.
- **Cleanup & CI**
  - Removed the unused legacy `ArcReactorCanvas` widget and unused `windows` dependency in `jarvis-voice`.
  - Restored unit tests in `jarvis-desktop` and `jarvis-persona`, and added `cargo clippy -D warnings` + full 5-crate testing to the release workflow.

## Getting Started

1. Download `Jarvis-IV-v0.3.3-windows-x64.zip` below.
2. Extract it to any folder (for example `C:\Apps\JARVIS\`).
3. Run `jarvis.exe` to complete the Setup Wizard (or replace `jarvis.exe` in your existing portable folder).
