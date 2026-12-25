<div align="center">

<img src="docs/images/hero-banner.png" alt="J.A.R.V.I.S. IV — Local Voice-First Windows Desktop Assistant" width="100%" />

<br />
<br />

[![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0ea5e9?style=for-the-badge&logo=windows&logoColor=white)](https://github.com/Mrsalai/Jarvis-IV/releases)
[![Rust](https://img.shields.io/badge/Rust-Edition%202024-f97316?style=for-the-badge&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![UI](https://img.shields.io/badge/UI-Iced%200.14-22d3ee?style=for-the-badge)](https://iced.rs/)
[![Voice](https://img.shields.io/badge/Voice-100%25%20Local%20ONNX-10b981?style=for-the-badge)](https://onnxruntime.ai/)
[![License](https://img.shields.io/badge/License-Apache%202.0-6366f1?style=for-the-badge)](LICENSE)

<h3>A portable, voice-first Windows desktop assistant built in Rust with <strong>Iced 0.14</strong>, local <strong>ONNX Runtime</strong> speech & wake-word models, and 34 native Windows PC-control & system tools.</h3>

<p>
  <a href="#showcase">Showcase</a> •
  <a href="#features">Features</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#building-from-source">Build from Source</a> •
  <a href="#workspace-architecture">Architecture</a>
</p>

</div>

---

Everything runs from a single portable folder (`jarvis.exe`, `settings.toml`, `models/`, `skills/`, `logs/`) with no installer required.

> **Built with AI — not a one-prompter.** This project was coded with AI, but getting J.A.R.V.I.S. IV to this point took sustained, iterative human-in-the-loop engineering: architecture design, real-world testing on Windows, debugging tricky native integrations (DirectComposition transparent HUD, WASAPI loopback AEC barge-in, wake-word/VAD/Whisper tuning, Win32 UI Automation, and safety policy hardening), and many rounds of refinement, bug fixing, and optimization.

> **Hands-Free First.** In everyday use, J.A.R.V.I.S. runs quietly in your Windows system tray and is **primarily used hands-free with the `"Hey Jarvis"` / `"Jarvis"` wake word and the Floating Holographic Orb HUD** — the Control Center is just the optional companion panel for setup, tuning settings, reviewing logs/chat, or typing commands.

## Showcase

### Floating Holographic Orb HUD *(Primary Everyday Interface)*
<p align="center">
  <img src="docs/images/floating-orb-hud.png" alt="J.A.R.V.I.S. IV Floating Holographic Orb HUD in Standby and Active Voice modes" width="100%" />
  <br />
  <sub><em>Say <strong>"Hey Jarvis"</strong> or <strong>"Jarvis"</strong> anytime to summon the frameless, transparent, always-on-top DirectComposition 3D neural-matrix orb over any app — with voice-reactive resonance, live wrapped captions, and auto-hide when done.</em></sub>
</p>

### Control Center — Companion Dashboard & Settings
<p align="center">
  <img src="docs/images/control-center-home.png" alt="J.A.R.V.I.S. IV Control Center Home Dashboard" width="100%" />
  <br />
  <sub><em>Optional companion window for setup, voice/provider tuning, live system vitals, local/cloud execution boundary indicator, and persistent conversation history — featuring the same animated 3D holographic orb.</em></sub>
</p>

### Voice Pipeline & AI Provider Controls

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/voice-audio.png" alt="J.A.R.V.I.S. IV Voice and Audio Configuration" width="100%" />
      <br />
      <strong>Voice &amp; Audio Pipeline</strong><br />
      <sub><em>Local openWakeWord sensitivity, Whisper INT8/GPU compute selection, greeting delay, and Piper HD / Kokoro British TTS controls.</em></sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/ai-providers-safety.png" alt="J.A.R.V.I.S. IV Local and Cloud AI Provider Settings" width="100%" />
      <br />
      <strong>Local &amp; Cloud LLM + Privacy Boundary</strong><br />
      <sub><em>Switch seamlessly between local Ollama models and cloud providers with explicit safety presets and cloud-upload confirmation gates.</em></sub>
    </td>
  </tr>
</table>

### Guided Setup Wizard — Native PC Control & Safety Policy
<p align="center">
  <img src="docs/images/setup-wizard-safety.png" alt="J.A.R.V.I.S. IV Guided Setup Wizard PC Control and Safety Policy" width="92%" />
  <br />
  <sub><em>5-step first-run Setup Wizard covering local ONNX model downloads, audio devices, 24 Win32 PC-control tools, AI cursor modes, verbal confirmation for risky actions, and app allowlist/denylist rules.</em></sub>
</p>

## Features

### Local & Cloud LLM Providers
- Switch freely between **local models** (**Ollama** or any local OpenAI-compatible server) and **cloud/subscription providers** (**OpenAI**, **Google Gemini**, **Anthropic Claude**, **OpenRouter**, **Antigravity CLI (`agy`)**, **OpenCode Zen**, **OpenCode Go**, or any custom OpenAI-compatible endpoint).
- Built-in live model discovery (**Fetch Models**), quick-pick model presets, and automatic environment-variable detection.

### Privacy, Safety Presets & Execution Boundary
- Live **`LOCAL ONLY` / `CLOUD` execution boundary** indicator so you always know whether requests stay on your machine.
- **Three Safety Presets**:
  - **Very Safe** — Asks before sending prompts, screenshots, window titles, UI lists, clipboard text, or file search results to a cloud LLM **and** before risky PC actions.
  - **Less Safe** — Allows cloud uploads automatically, while still confirming risky or destructive PC actions.
  - **Complete Trust** — Full autonomy with no confirmation prompts (**Emergency Stop** always remains active).
- **Cloud Upload Confirmation Gates** with optional session-remember before local desktop context leaves your PC.
- **Tiered Action Policy**, **App Allowlist / Denylist**, **URL Denylist**, verbal confirmations (`"Say yes to allow or no to deny"`), inline HUD `Allow` / `Deny` buttons, **Undo Last Action**, **Emergency Stop**, and JSONL action audit logging.

### 100% Local Voice Pipeline
- **Two-stage Whisper-verified wake word**: `openWakeWord` (`"Hey Jarvis"` + alias model) combined with always-on **Silero VAD** and a rolling 1.5s AEC Whisper confirmation buffer so bare `"Jarvis"` triggers reliably while rejecting look-alike words (`"service"`, `"nervous"`, `"harvest"`, `"surface"`, `"travis"`).
- **Instant visual-only mid-sentence orb summon**: Saying `"Jarvis"` anywhere in a sentence pops the floating orb up immediately without an interrupting wake chime or dropping speech before/after `"Jarvis"`.
- **Continuous commands & conversational follow-up**: Saying `"Jarvis, open Notepad"` transcribes and executes directly without speaking a greeting over you; configurable greeting delay and follow-up listening window.
- **Always-on `"Goodbye"` & sleep detection (even while speaking)**: An AEC-cleaned barge-in VAD + Whisper sleep listener dismisses the orb on natural closing phrases (`"goodbye"`, `"thank you"`, `"stop talking"`, `"be quiet"`, `"cancel that"`, etc.) without false-triggering on commands like `"stop spotify"`.
- **Memory-friendly Whisper STT**: Prefers **INT8 quantized Whisper ONNX** (`~372 MB` on disk vs `~1.46 GB` FP32), running INT8 natively on CPU in `Auto` mode with DirectML GPU support for FP32/FP16.
- **Local British TTS & WASAPI loopback AEC barge-in**: Piper HD (`jarvis-high`) and Kokoro (`bm_daniel` / `bm_george`) voices with fast 32-char sentence chunking and echo-cancelled barge-in so you can interrupt J.A.R.V.I.S. mid-sentence.

### Unified 3D Holographic Orb & Floating HUD
- The same real-time **3D Fibonacci-sphere neural-matrix orb** renders inside both the **Control Center Home** tab and the **frameless, transparent, always-on-top DirectComposition Floating HUD** (`420×380`).
- Dynamic phase colors & voice-reactive resonance across `Standby`, `Listening`, `Thinking`, `Speaking`, `Muted`, and `Error` / `Emergency Stop`.
- Live wrapped user/assistant captions, active `ACTION` tool status pill, inline approval controls, drag-to-move, persisted position (`hud_state.toml`), and configurable auto-hide.

### Control Center, System Tray & 5-Step Setup Wizard
- Runs as a single portable Windows system tray application with optional **Launch with Windows** startup toggle and right-click tray menu.
  - **Home** — 3D holographic orb, quick voice controls (`Listen Now`, `Mute Mic`, `Test Voice`), live **System Vitals** (RAM, battery/power, disk, uptime), Quick Overview, and persistent conversation history (`logs/chat_history.json`).
  - **Voice & Audio** — Mic/speaker selection, compute backend (`Auto` / `GPU` / `CPU`), voice picker, wake-word sensitivity sliders, greeting delay, speaking speed, and volume.
  - **PC Control** — Live open window list with one-click Focus, Safety Presets, AI Cursor Mode, app/URL allowlist & denylist, and recent action audit log.
  - **Settings** — General (startup & HUD auto-hide), AI Model, Persona & Skills, and searchable/filterable **Activity Logs** (`All`, `Voice`, `Tools`, `Cloud`, `Alerts`).
  - **Setup Wizard** — 5-step guided onboarding with one-click local ONNX model downloader or bundle-from-folder import.

### 34 Native Windows Automation & System Tools (+ Built-in MCP Server)
- **24 PC-control tools**: window management (`list`, `focus`, `snap`, `maximize`, `minimize`, `resize`, `move_window_to_monitor`, `hide_other_windows`, `close`, `launch_app`), Win32 UI Automation (`list_elements`, `find_element`, `click_element`, `set_text`, `select_menu_item`), mouse & keyboard input, multimodal `capture_screen`, `undo_last_action`, and `desktop_actions` audit inspection.
- **10 system tools**: live system vitals (`get_system_status`), voice/desktop timers (`set_timer`, `list_timers`, `cancel_timer`), clipboard (`get_clipboard`, `set_clipboard`), local `find_files`, `list_monitors`, `system_media_control`, and `system_power`.
- **Separate AI Cursor Mode**: Choose between sharing your cursor or displaying a dedicated cyan AI cursor that restores your real pointer after every action.
- **Built-in Stdio MCP Server**: Run `jarvis.exe --mcp-desktop` to expose J.A.R.V.I.S.'s desktop automation tools to any MCP-compatible client.

### Conversational Memory, Skills & Persona
- **In-session multi-turn memory**: Powered by `rig-memory` (`SessionStore` + `MemoryStore`), so J.A.R.V.I.S. remembers context across follow-up voice and text turns during your session.
- **Persistent chat transcript**: Saves recent conversation history to `logs/chat_history.json` (up to the latest 100 entries) across restarts.
- **Persistent Markdown skills**: Drop `*.md` or `<name>/SKILL.md` files into `skills/` beside `jarvis.exe` to extend J.A.R.V.I.S.'s system prompt automatically (with live reload in Settings).
- **Voice-first persona**: Toggle the concise spoken-first J.A.R.V.I.S. persona or supply a custom system prompt override.

## Quick Start

### Option 1: Download a Release (Windows x64)
1. Download `Jarvis-IV-<version>-windows-x64.zip` from the [GitHub Releases](https://github.com/Mrsalai/Jarvis-IV/releases) page.
2. Extract it anywhere you like.
3. Double-click `jarvis.exe`.
   - On first run, the **Setup Wizard** opens automatically so you can download local voice models and configure your AI provider (**Ollama**, **OpenAI**, **Gemini**, **Anthropic**, **OpenRouter**, **Antigravity CLI**, **OpenCode**, or any OpenAI-compatible endpoint).
   - Once configured, J.A.R.V.I.S. starts quietly in the **Windows system tray**. Right-click the cyan tray icon to open the Control Center, Settings, Setup Wizard, toggle the Floating Orb, or Quit.

### CLI Flags
```powershell
jarvis.exe            # Start in system tray (or Setup Wizard on first run)
jarvis.exe --gui      # Open the Control Center window
jarvis.exe --setup    # Open the Setup Wizard
jarvis.exe --hud          # Show the floating orb HUD immediately
jarvis.exe --mcp-desktop  # Run the built-in Windows desktop MCP server over stdio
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
| `crates/jarvis-desktop` | 34 native Windows PC-control & system tools (windows, UIA, input, screen capture, vitals, timers, clipboard, media/power) and audit logging. |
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
- `logs/` — Desktop action audit log (`desktop_actions.jsonl`) and persistent chat history (`chat_history.json`).
- `onnxruntime.dll` / `DirectML.dll` — Runtime libraries for local inference.

## License

J.A.R.V.I.S. IV is licensed under the [Apache License, Version 2.0](LICENSE).

This repository also vendors third-party MIT-licensed components — including **Rig** (`vendor/rig-*`) and a patched **iced_wgpu** (`vendor/iced_wgpu`). See [NOTICE](NOTICE) for full attribution and license notices.
