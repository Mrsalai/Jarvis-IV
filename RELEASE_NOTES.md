# J.A.R.V.I.S. IV v0.1.2

Lean, portable Windows release — unzip anywhere, run `jarvis.exe`, and let the built-in Setup Wizard download your local voice models on first launch.

## Highlights

- **Launch with Windows Startup**
  - Added a checkable **Launch with Windows** option to both the **system tray right-click menu** and **Settings → General**, backed by `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`.
- **Reorganized Settings**
  - Cleaned up Settings into 4 clear tabs: **General** (default), **AI Model**, **Persona & Skills**, and **Logs**.
  - Split **General** into **Windows & Startup**, **Floating Orb**, and **App & Portable Files**, removing duplicate controls.
- **Configurable Wake Greeting Delay**
  - Lowered the default delay before `"Yes, sir?"` to **550 ms** and added a **Greeting delay** slider (`200–1500 ms`) under **Voice & Audio → Wake Word & Listening** so continuous commands like `"Jarvis, open Notepad"` aren't interrupted.
- **Improved Closing-Word Detection**
  - Fixed misheard prefixes like `"I think goodbye."` so they properly dismiss the orb instead of being sent to the AI model.
- **Lower RAM & Cross-PC Portability**
  - Removed Intel OpenVINO NPU dependencies completely so J.A.R.V.I.S. runs consistently across Windows PCs.
  - INT8 quantized Whisper ONNX runs natively on CPU in `Auto` mode, dropping RAM usage dramatically from ~3.3 GB.
- **Apache-2.0 License & Third-Party Notices**
  - Added verbatim **Apache License 2.0** (`LICENSE`) and third-party MIT attribution (`NOTICE`) for vendored **Rig** and patched **iced_wgpu**.
- **Lean Portable Packaging**
  - Removed local `dist/` and `scripts/package-jarvis.ps1`; GitHub Actions now builds the lean portable zip directly on release tags.

## Getting Started

1. Download `Jarvis-IV-v0.1.2-windows-x64.zip` below.
2. Extract it to any folder (for example `C:\Apps\JARVIS\`).
3. Run `jarvis.exe` to complete the Setup Wizard (downloads local models and saves your AI provider config in `settings.toml`).
