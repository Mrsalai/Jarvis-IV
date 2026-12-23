# J.A.R.V.I.S. (Standalone Workspace)

A self-contained build folder for **J.A.R.V.I.S.** containing only the 5 JARVIS
crates, the minimal vendored Rig kernel (`rig-http`, `rig-reqwest`, `rig-core`,
`rig-memory`, `rig-ecs`), and the portable Windows packaging script.

## Quick Commands

```powershell
# Run unit tests
cargo test -p jarvis-gui -p jarvis-voice

# Launch Control Center / Setup Wizard
cargo run -- --gui

# Launch floating transparent orb HUD
cargo run -- --hud

# Build portable dist/jarvis/ and dist/jarvis-windows-x64.zip
powershell -ExecutionPolicy Bypass -File scripts/package-jarvis.ps1

# Include local ONNX models inside the portable zip
powershell -ExecutionPolicy Bypass -File scripts/package-jarvis.ps1 -IncludeModels
```

## Portable Folder Layout (beside `jarvis.exe`)

- `jarvis.exe` — Single executable (Setup Wizard on first run, floating orb HUD once configured; flags `--gui` / `--setup`, `--hud`).
- `Configure-JARVIS.bat` — Opens the Control Center anytime.
- `settings.toml` — Config for model, wake word, STT, TTS, safety policy, desktop control, and persona.
- `hud_state.toml` — Saved floating orb screen position.
- `skills/` — Drop `*.md` or `<name>/SKILL.md` files to load custom skills into the system prompt.
- `models/` — Local ONNX models (`openwakeword/`, `vad/`, `whisper/`, `piper/`, `kokoro/`).
- `logs/` — Desktop action audit log (`desktop_actions.jsonl`).
