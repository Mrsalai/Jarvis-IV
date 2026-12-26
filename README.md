<div align="center">

<img src="docs/images/hero-banner.png" alt="J.A.R.V.I.S. IV — Hands-Free Windows Desktop Assistant" width="100%" />

<br />
<br />

[![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0ea5e9?style=for-the-badge&logo=windows&logoColor=white)](https://github.com/Mrsalai/Jarvis-IV/releases)
[![Voice](https://img.shields.io/badge/Voice-100%25%20Local%20ONNX-10b981?style=for-the-badge)](https://onnxruntime.ai/)
[![Memory](https://img.shields.io/badge/Memory-SQLite%20FTS5%20%2B%20ONNX-22d3ee?style=for-the-badge)](https://www.sqlite.org/fts5.html)
[![Rust](https://img.shields.io/badge/Built%20With-Rust-f97316?style=for-the-badge&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-6366f1?style=for-the-badge)](LICENSE)

<h3>Your hands-free, voice-first Windows assistant — just say <strong>"Hey Jarvis"</strong> or <strong>"Jarvis"</strong> from anywhere on your PC.</h3>

<p>
  <a href="#what-you-can-do-with-jarvis">What You Can Do</a> •
  <a href="#see-it-in-action">See It in Action</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#under-the-hood">Under the Hood</a>
</p>

</div>

---

No installer. No cloud-only lock-in. Unzip a single portable folder, double-click `jarvis.exe`, and J.A.R.V.I.S. quietly waits in your Windows system tray until you call it.

## What You Can Do With J.A.R.V.I.S.

### 1. Talk Hands-Free Over Any App or Game
In everyday use, you never have to open a dashboard or switch windows. Just say **"Hey Jarvis"** or bare **"Jarvis"** — the translucent **3D holographic orb** blooms in over whatever you're doing with expressive pop-in/pop-out animations and a subtle voice-reactive pulse, displays only your spoken words (**`YOU`** / **`J.A.R.V.I.S.`**) and inline safety prompts, and fades back out quickly when you say **"thanks"**, **"goodbye"**, or **"stop talking"** (even mid-sentence).

Need to shut it up instantly without disabling anything? Press **`Escape`** (configurable **Dismiss / Sleep Keybind** under **Settings → General → Floating Orb**) to hide the HUD, stop ongoing speech/agent output and active PC tools, and drop straight back to wake-word standby so the next *"Hey Jarvis"* works as usual.

### 2. Control Your Entire Windows PC by Voice
Ask J.A.R.V.I.S. to handle the busywork while your hands stay on your keyboard, mouse, or controller:

| Say something like… | What J.A.R.V.I.S. does |
| --- | --- |
| *"Jarvis, snap VS Code left and terminal right."* | Arranges, focuses, maximizes, minimizes, resizes, or moves windows across monitors. |
| *"Open Spotify and pause the music."* | Launches apps and controls system media playback (play, pause, next, volume). |
| *"Set a timer for 10 minutes for tea."* | Tracks live background timers and notifies you with a chime and spoken reminder. |
| *"How's my RAM, disk, and battery looking?"* | Reports live system vitals (RAM, battery/AC, disk free space, uptime). |
| *"Find my resume on Desktop."* | Searches Desktop, Documents, and Downloads and shows matching files. |
| *"What's on my clipboard?"* / *"Copy this."* | Reads and writes your Windows clipboard. |
| *"Click the Submit button and fill in my name."* | Operates real desktop apps via Windows UI Automation, mouse, and keyboard — with an optional **separate cyan AI cursor** that restores your pointer after every action. |
| *"Hide my other windows."* / *"Lock my PC."* | Declutters your workspace or performs power actions (always asking for confirmation first). |
| *"Draw a star on Paint."* / *"Render a neon cityscape image."* | Draws vector shapes/strokes on open canvases (`draw_shapes`, `draw_strokes`) or generates pictures into `pictures/` (`render_picture`, `generate_image`). |
| *"Arrange my workspace for coding and run a slow check in the background."* | Applies multi-window layouts (`arrange_workspace`) and runs parallel background tasks (`spawn_background_task`) with spoken completion alerts. |

Whenever you ask J.A.R.V.I.S. to do something on your PC, it immediately gives a short spoken acknowledgement (like *"On it, sir."* or *"Right away, sir."*) and confirms again when the action finishes.

### 3. It Remembers You & Learns Your Habits
J.A.R.V.I.S. keeps **cross-session memory** across restarts — and learns automatically as you use it:
- **Remembers facts & preferences:** Tell it *"My name is Alex"*, *"I prefer dark mode"*, *"I usually work in VS Code"*, or *"From now on, keep answers extra brief."*
- **Learns your routines:** Repeatedly opening an app or snapping a window a certain way automatically becomes a learned **Habit**.
- **You stay in control:** Say *"Forget my dark mode"* anytime, or open **Settings → Memory** to browse, search, pin, add, or delete entries. Passwords, tokens, and API keys are **automatically blocked** from ever being saved.

### 4. Have Natural Conversations — No Awkward Pauses
- **Zero-interruption commands:** Say *"Jarvis, open Notepad"* in one breath and it executes immediately — no waiting for *"How may I help?"* to talk over you.
- **Clean wake-to-listen handoff:** Saying *"Hey Jarvis"* summons the orb immediately without the wake phrase leaking into your transcript or getting sent to the AI.
- **Instant spoken feedback:** Starting a PC action triggers a varied spoken acknowledgement right away, followed by a brief confirmation when finished.
- **Interrupt, dismiss & follow up:** Talk over J.A.R.V.I.S. anytime to barge in (echo-cancelled so it doesn't hear its own voice), dismiss rapidly with **"goodbye"** or **`Escape`**, or ask follow-up questions without repeating the wake word.

### 5. Your AI, Your Privacy, Your Rules
- **Run 100% locally:** Connect **Ollama** and keep your voice, prompts, and memory completely on your own PC.
- **Or use any cloud provider:** Switch freely between **OpenAI**, **Google Gemini**, **Anthropic Claude**, **OpenRouter**, **Antigravity CLI (`agy`)**, **OpenCode Zen / Go**, or any custom OpenAI-compatible server.
- **Clear safety controls:**
  - Live **`LOCAL ONLY` / `CLOUD`** indicator so you always know where data goes.
  - Three presets: **Very Safe** (asks before cloud uploads *and* risky PC actions), **Less Safe** (asks before risky PC actions), and **Complete Trust** (full autonomy).
  - Approve risky actions verbally (*"yes"* / *"no"*) or right on the floating orb, undo the last desktop action, restrict allowed/blocked apps & websites, or hit **Emergency Stop** anytime.

### 6. Teach It Custom Skills
Drop plain Markdown files (`*.md` or `<name>/SKILL.md`) into the `skills/` folder beside `jarvis.exe` to give J.A.R.V.I.S. custom routines, workflows, or instructions — and tweak its British voice-first persona anytime.

---

## See It in Action

### Floating Holographic Orb HUD *(Your Everyday Interface)*
<p align="center">
  <img src="docs/images/floating-orb-hud.png" alt="J.A.R.V.I.S. IV Floating Holographic Orb HUD — 6-State Stark Color Palette" width="100%" />
  <br />
  <sub><em>Say <strong>"Hey Jarvis"</strong> or <strong>"Jarvis"</strong> anytime to summon the frameless, always-on-top 3D orb over any app — with smooth color cross-fades across all 6 states (Standby, Listening, Thinking, Speaking, Muted, Error), expressive bloom-in/pop-out animations, a subtle voice-reactive pulse, clean unclipped spoken captions (no tool-status clutter), inline approvals, and instant <strong>Escape</strong> or auto-hide dismissal.</em></sub>
</p>

### Control Center *(Optional Setup, Vitals & Chat Panel)*
<p align="center">
  <img src="docs/images/control-center-home.png" alt="J.A.R.V.I.S. IV Control Center Home Dashboard" width="100%" />
  <br />
  <sub><em>Right-click the system tray icon whenever you want to open the Control Center — featuring the same animated 3D holographic orb, quick voice buttons, live System Vitals, persistent chat history, and Settings.</em></sub>
</p>

### Voice Pipeline & AI Privacy Controls

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/voice-audio.png" alt="J.A.R.V.I.S. IV Voice and Audio Configuration" width="100%" />
      <br />
      <strong>Voice &amp; Audio</strong><br />
      <sub><em>Pick your mic, speaker, British TTS voice, Whisper STT model (<code>distil-medium.en</code> recommended), wake-word sensitivity, greeting delay, speed, and volume.</em></sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/ai-providers-safety.png" alt="J.A.R.V.I.S. IV Local and Cloud AI Provider Settings" width="100%" />
      <br />
      <strong>AI Providers &amp; Privacy</strong><br />
      <sub><em>Switch between local Ollama and cloud models with live safety presets and cloud-upload confirmation gates.</em></sub>
    </td>
  </tr>
</table>

### Guided 5-Step Setup & Safety Policy
<p align="center">
  <img src="docs/images/setup-wizard-safety.png" alt="J.A.R.V.I.S. IV Guided Setup Wizard PC Control and Safety Policy" width="92%" />
  <br />
  <sub><em>First-run Setup Wizard walks you through downloading local voice models, picking audio devices, enabling Windows PC control, choosing AI cursor mode, and setting app/website safety rules.</em></sub>
</p>

---

## Quick Start

1. Download `Jarvis-IV-<version>-windows-x64.zip` from the [GitHub Releases](https://github.com/Mrsalai/Jarvis-IV/releases) page.
2. Extract it anywhere you like (no installer required).
3. Double-click `jarvis.exe`:
   - On first run, the **Setup Wizard** downloads local voice models into `models/` and helps you connect your AI provider.
   - Afterwards, J.A.R.V.I.S. starts quietly in the **Windows system tray**. Say **"Hey Jarvis"** or **"Jarvis"** to begin — or right-click the cyan tray icon for Control Center, Settings, Floating Orb, Launch with Windows, or Quit.

---

## Under the Hood

> **Built with AI — not a one-prompter.** This project was coded with AI, but getting J.A.R.V.I.S. IV to this point took sustained, iterative human-in-the-loop engineering: architecture design, real-world testing on Windows, debugging tricky native integrations (DirectComposition transparent HUD, WASAPI loopback AEC barge-in, wake-word/VAD/Whisper tuning, Win32 UI Automation, and safety policy hardening), and many rounds of refinement, bug fixing, and optimization.

- **100% Local Voice Pipeline:** ONNX Runtime running `openWakeWord` (`"Hey Jarvis"` + alias model) with clean wake-to-listen handoff and two-stage Whisper verification for bare `"Jarvis"`, always-on Silero VAD with fast `"goodbye"` detection, selectable **Whisper ONNX STT** defaulting to **`distil-whisper/distil-medium.en` (Recommended)** with exact OpenAI log-mel feature extraction, stereo-safe capture, and offloaded inference, **Piper HD (`jarvis-high`)** / **Kokoro (`bm_daniel` / `bm_george`)** British TTS with low-latency chunking, and WASAPI loopback AEC barge-in.
- **Hybrid Cross-Session Memory (`memory/jarvis.db`):** Crash-safe SQLite WAL database with **FTS5 BM25** full-text search (Porter stemmer) and automatic triggers, plus optional local **ONNX semantic embeddings** (`all-MiniLM-L6-v2` INT8, ~23 MB one-click download in **Settings → Memory**) for meaning-based recall — with seamless automatic fallback to FTS5.
- **Low-RAM Engineering:** Shared ONNX Runtime environment allocators (`session.use_env_allocators`), disabled per-session CPU memory arenas (`DisableCpuMemArena`), idle auto-unload for TTS (5 min) and the lazy-loaded ONNX embedder (3 min), lean SQLite page cache (~1 MB), and column projection.
- **38 Native Windows Tools + Built-in MCP Server:** PC-control tools (windows, multi-window `arrange_workspace`, UI Automation, input, multimodal `capture_screen`, `undo_last_action`, creative `draw_shapes`/`draw_strokes`/`render_picture`, audit log) + system tools (vitals, timers, clipboard, file search, monitors, media, power), plus parallel background tasks and image generation in `jarvis-gui` — also exposed over stdio via `jarvis.exe --mcp-desktop`.

### Building from Source

Requirements: Windows 10/11 x64, Rust (Edition 2024).

```powershell
# Run unit tests
cargo test -p jarvis-gui -p jarvis-voice -p jarvis-desktop -p jarvis-policy

# Lint all JARVIS crates
cargo clippy -p jarvis-gui -p jarvis-voice -p jarvis-desktop -p jarvis-persona -p jarvis-policy --no-deps --all-targets -- -D warnings

# Run Control Center / Setup Wizard or Floating Orb HUD
cargo run -- --gui
cargo run -- --hud

# Build release binary
cargo build --release -p jarvis-gui --bin jarvis
```

### Workspace Architecture

| Path | Description |
| --- | --- |
| `crates/jarvis-gui` | Iced 0.14 Control Center, 5-step Setup Wizard, floating transparent orb HUD, hybrid SQLite FTS5 + ONNX memory engine, system tray daemon, and `rig-ecs` agent bridge (`jarvis.exe`). |
| `crates/jarvis-voice` | Local `openWakeWord`, Silero VAD, Whisper ONNX STT, Piper/Kokoro TTS, WASAPI loopback AEC barge-in, lean ORT session builder, model downloader, and voice worker. |
| `crates/jarvis-desktop` | 38 native Windows PC-control, creative & system tools (windows, workspace layouts, UIA, input, screen capture, drawing/rendering, vitals, timers, clipboard, media/power) and audit logging. |
| `crates/jarvis-persona` | Voice-first J.A.R.V.I.S. system prompt helpers. |
| `crates/jarvis-policy` | Tiered action safety classification, allowlist/denylist, and `EmergencyStop`. |
| `vendor/` | Minimal vendored Rig kernel (`rig-http`, `rig-reqwest`, `rig-core`, `rig-memory`, `rig-ecs`) plus `iced_wgpu` DirectComposition transparency patch. |
| `.github/workflows/release.yml` | Builds release `jarvis.exe` and packages the lean portable `jarvis-windows-x64.zip` on `v*` tags. |

### Portable Folder Layout

All runtime files live beside `jarvis.exe` (or under `JARVIS_HOME` if set):

- `jarvis.exe` — Unified executable.
- `settings.toml` — Provider, voice, wake word, memory, safety policy, desktop, persona, and HUD config.
- `hud_state.toml` — Saved floating orb screen position.
- `memory/jarvis.db` — Cross-session SQLite FTS5 memory database & learned habits (optional `embedding` BLOBs).
- `skills/` — Custom Markdown skills (`*.md` or `<name>/SKILL.md`).
- `pictures/` — Rendered and generated images created by `render_picture` / `generate_image`.
- `models/` — Local ONNX models (`openwakeword/`, `vad/`, `whisper/`, `piper/`, `kokoro/`, optional `embeddings/`).
- `logs/` — Desktop action audit log (`desktop_actions.jsonl`) and chat history (`chat_history.json`).
- `onnxruntime.dll` / `DirectML.dll` — Runtime libraries for local inference.

### License

J.A.R.V.I.S. IV is licensed under the [Apache License, Version 2.0](LICENSE).

This repository also vendors third-party MIT-licensed components — including **Rig** (`vendor/rig-*`) and a patched **iced_wgpu** (`vendor/iced_wgpu`). See [NOTICE](NOTICE) for full attribution and license notices.
