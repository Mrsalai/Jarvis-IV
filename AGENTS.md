# AGENTS.md

Minimal, self-contained workspace for **J.A.R.V.I.S.** (Windows portable assistant).
Open this folder directly in your editor/agent so you do not have to read the
full Rig repository.

## Folder Map

- `crates/jarvis-gui/` — Iced 0.14 Control Center, 5-step Setup Wizard, floating transparent orb HUD, portable `PortableHome` & `settings.toml` IO, `skills/` loader, and embedded `rig-ecs` agent bridge. Produces `jarvis.exe`.
- `crates/jarvis-voice/` — Local openWakeWord, Silero VAD, Whisper ONNX/NPU STT, Piper/Kokoro TTS, WASAPI loopback AEC barge-in, and voice worker.
- `crates/jarvis-desktop/` — 24 native Windows PC-control tools (windows, UI Automation, input, multimodal screen capture, audit logs).
- `crates/jarvis-persona/` — Voice-first J.A.R.V.I.S. system prompt helpers.
- `crates/jarvis-policy/` — Tiered action safety classification, app allowlist/denylist, and `EmergencyStop`.
- `vendor/` — Minimal vendored Rig kernel (`rig-http`, `rig-reqwest`, `rig-core`, `rig-memory`, `rig-ecs`). Treat as read-only unless a JARVIS fix requires touching it.
- `scripts/package-jarvis.ps1` — Builds release `jarvis.exe`, stages `dist/jarvis/`, and creates `dist/jarvis-windows-x64.zip` (pass `-IncludeModels` to bundle local ONNX models).

## Commands (Windows PowerShell 5.1)

Use `;` instead of `&&` / `||`.

- Run tests: `cargo test -p jarvis-gui -p jarvis-voice`
- Lint JARVIS crates: `cargo clippy -p jarvis-gui -p jarvis-voice -p jarvis-desktop -p jarvis-persona -p jarvis-policy --no-deps --all-targets -- -D warnings`
- Run Setup Wizard / Control Center: `cargo run -- --gui`
- Run floating orb HUD: `cargo run -- --hud`
- Build portable zip: `powershell -ExecutionPolicy Bypass -File scripts/package-jarvis.ps1`

## Code Rules

- Workspace clippy denies `unwrap_used`, `expect_used`, `indexing_slicing`, `panic`, `await_holding_lock`, `unreachable`, and forbids `todo`/`unimplemented`/`dbg_macro`.
- Tests live in sibling `tests.rs` files (`#[cfg(test)] mod tests;`), not inline blocks.
- Keep all runtime files (`settings.toml`, `hud_state.toml`, `skills/`, `models/`, `logs/`) relative to `PortableHome` (beside `jarvis.exe`, or `JARVIS_HOME` if set).
- Do not commit, stage, or push unless explicitly asked.
