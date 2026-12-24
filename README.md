# J.A.R.V.I.S. IV

A portable, voice-first Windows desktop assistant built in Rust with **Iced 0.14**, local **ONNX Runtime** speech/wake-word models, and 24 native Windows PC-control tools.

Everything runs from a single portable folder (`jarvis.exe`, `settings.toml`, `models/`, `skills/`, `logs/`) with no installer required.

> **Built with AI — not a one-prompter.** This project was coded with AI, but getting J.A.R.V.I.S. IV to this point took sustained, iterative human-in-the-loop engineering: architecture design, real-world testing on Windows, debugging tricky native integrations (DirectComposition transparent HUD, WASAPI loopback AEC barge-in, wake-word/VAD/Whisper tuning, Win32 UI Automation, and safety policy hardening), and many rounds of refinement, bug fixing, and optimization.

## Features

- **Local & Cloud LLM Providers**
  - Switch freely between **local models** (**Ollama** or any local OpenAI-compatible server) and **cloud providers** (**OpenAI**, **Gemini**, **Anthropic**, **OpenRouter**, or any custom OpenAI-compatible endpoint).
- **100% Local Voice Pipeline**
  - **Wake word detection**: `openWakeWord` (`"Hey Jarvis"` + alias model) combined with always-on **Silero VAD** and **Whisper STT** fallback so bare `"Jarvis"` works reliably.
  - **No interruptions on continuous commands**: Saying `"Jarvis, open Notepad"` transcribes and executes directly without speaking `"How may I help?"` over you. A spoken greeting only fires after a brief pause when you say the wake word alone.
  - **Instant visual feedback**: An early partial-audio wake peek opens the floating orb HUD as soon as `"Jarvis"` is heard.
  - **Natural closing words**: Say `"goodbye"`, `"thank you"`, `"thanks a lot"`, `"bye for now"`, `"good night"`, `"all done thanks"`, or `"stop listening"` in either Listening or Standby to dismiss the orb.
  - **Memory-friendly Whisper STT**: Prefers **INT8 quantized Whisper ONNX** (`~372 MB` on disk vs `~1.46 GB` FP32) and runs quantized models natively on CPU in `Auto` mode to avoid heavy OpenVINO/DirectML memory overhead.
  - **Local British TTS & barge-in**: Piper HD (`jarvis-high`) and Kokoro (`bm_daniel` / `bm_george`) voices with WASAPI loopback acoustic echo cancellation (AEC) so you can interrupt J.A.R.V.I.S. while speaking.
- **Floating Holographic Orb HUD**
  - Frameless, transparent, always-on-top `144×144` orb with bloom-in animation, voice-reactive scaling, drag-to-move, persisted position (`hud_state.toml`), and configurable auto-hide.
- **Control Center & Setup Wizard**
  - Runs as a single Windows system tray application with a clean 5-tab interface:
    - **Home** — Arc Reactor status, quick voice controls, overview, and live conversation.
    - **Voice & Audio** — Mic/speaker selection, compute backend, voice picker, wake-word sensitivity, speed, and volume.
    - **PC Control** — Open window list, safety policy, app/URL allowlist & denylist, and recent action audit log.
    - **Settings** — AI model/provider connection, persona & skills folder, tray/portable settings, and activity logs.
    - **Setup Wizard** — Guided first-time configuration and local model downloader.
- **Native Windows Automation & Safety**
  - 24 Windows desktop tools (window management, UI Automation, input, multimodal screen capture, and audit logs) with tiered approval prompts, allowlist/denylist, and an **Emergency Stop** button.
- **Markdown Skills**
  - Drop `*.md` or `<name>/SKILL.md` files into `skills/` beside `jarvis.exe` to extend J.A.R.V.I.S.'s system prompt automatically.

## Quick Start

### Option 1: Download a Release (Windows x64)
1. Download `Jarvis-IV-<version>-windows-x64.zip` from the [GitHub Releases](https://github.com/Mrsalai/Jarvis-IV/releases) page.
2. Extract it anywhere you like.
3. Double-click `jarvis.exe`.
   - On first run, the **Setup Wizard** opens automatically so you can download local voice models and configure your AI provider (OpenAI, Gemini, Anthropic, OpenRouter, Ollama, or any OpenAI-compatible endpoint).
   - Once configured, J.A.R.V.I.S. starts quietly in the **Windows system tray**. Right-click the cyan tray icon to open the Control Center, Settings, Setup Wizard, toggle the Floating Orb, or Quit.

### CLI Flags
```powershell
jarvis.exe            # Start in system tray (or Setup Wizard on first run)
jarvis.exe --gui      # Open the Control Center window
jarvis.exe --setup    # Open the Setup Wizard
jarvis.exe --hud      # Show the floating orb HUD immediately
```

## Building from Source

Requirements: Windows 10/11 x64, Rust (Edition 2024).

```powershell
# Run unit tests
cargo test -p jarvis-gui -p jarvis-voice

# Lint all JARVIS crates
cargo clippy -p jarvis-gui -p jarvis-voice -p jarvis-desktop -p jarvis-persona -p jarvis-policy --no-deps --all-targets -- -D warnings

# Run Control Center / Setup Wizard
cargo run -- --gui

# Run floating orb HUD
cargo run -- --hud

# Build release binary
cargo build --release -p jarvis-gui --bin jarvis
```

## Workspace Architecture

| Path | Description |
| --- | --- |
| `crates/jarvis-gui` | Iced 0.14 Control Center, 5-step Setup Wizard, floating transparent orb HUD, system tray daemon, `settings.toml` & `skills/` loader, and `rig-ecs` agent bridge (`jarvis.exe`). |
| `crates/jarvis-voice` | Local `openWakeWord`, Silero VAD, Whisper ONNX STT, Piper/Kokoro TTS, WASAPI loopback AEC barge-in, model downloader, and background voice worker. |
| `crates/jarvis-desktop` | 24 native Windows PC-control tools and desktop action audit logging. |
| `crates/jarvis-persona` | Voice-first J.A.R.V.I.S. system prompt helpers. |
| `crates/jarvis-policy` | Tiered action safety classification, allowlist/denylist, and `EmergencyStop`. |
| `vendor/` | Minimal vendored Rig kernel (`rig-http`, `rig-reqwest`, `rig-core`, `rig-memory`, `rig-ecs`) plus `iced_wgpu` DirectComposition transparency patch. |
| `.github/workflows/release.yml` | Builds release `jarvis.exe` and packages the lean portable `jarvis-windows-x64.zip` on `v*` tags. |

## Portable Folder Layout

All runtime files live beside `jarvis.exe` (or under `JARVIS_HOME` if set):

- `jarvis.exe` — Unified executable.
- `settings.toml` — Model/provider, voice, wake word, safety policy, desktop, persona, and HUD config.
- `hud_state.toml` — Saved floating orb screen position.
- `skills/` — Custom Markdown skills (`*.md` or `<name>/SKILL.md`).
- `models/` — Local ONNX models (`openwakeword/`, `vad/`, `whisper/`, `piper/`, `kokoro/`).
- `logs/` — Desktop action audit log (`desktop_actions.jsonl`).
- `onnxruntime.dll` / `DirectML.dll` — Runtime libraries for local inference.

## License

J.A.R.V.I.S. IV is licensed under the [Apache License, Version 2.0](LICENSE).

This repository also vendors third-party MIT-licensed components — including **Rig** (`vendor/rig-*`) and a patched **iced_wgpu** (`vendor/iced_wgpu`). See [NOTICE](NOTICE) for full attribution and license notices.
