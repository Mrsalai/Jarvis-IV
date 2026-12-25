# J.A.R.V.I.S. IV v0.5.1

Incremental update focusing on **predictable desktop interruption control**, **more expressive floating HUD animations**, and **improved English speech-to-text accuracy**.

## Highlights

- **Configurable Desktop Interrupt Keybind**
  - Replaced automatic mouse-movement and Alt+Tab interruption with a configurable **Desktop Interrupt Keybind** (default `Escape`) in **PC Control → Safety & Permissions**.
  - Includes quick-pick presets (`Escape`, `F12`, `Pause`, `Ctrl+Shift+Esc`), live validation, empty-to-disable support, and automatic suppression during AI-initiated key presses so J.A.R.V.I.S. pressing `Escape` never pauses itself.
- **Expressive Floating HUD Animations**
  - Amplified speech-reactive breathing (`0.92×` on quiet pauses → `1.28×` on vocal peaks) for both user (`Listening`) and J.A.R.V.I.S. (`Speaking`) speech, with stronger core pulse, gyro-ring expansion, and corona bar amplitude.
  - Upgraded pop-in (`0.34s`: elastic bloom, vortex spin surge, expanding shockwave ring, ignition bloom, sweeping orbital arcs) and pop-out (`0.24s`: anticipation swell, inward spiral, converging implosion ring, core flash).
- **Better Default Speech-to-Text (`distil-whisper/distil-medium.en`)**
  - Switched the default Whisper STT model to **`distil-whisper/distil-medium.en`** for much better English accuracy while staying fast, and added it to the Setup Wizard model picker.
  - Fixed `whisper_onnx_repo()` to download `distil-whisper/*` quantized ONNX weights directly from their Hugging Face repositories.

## Upgrading

1. Download `Jarvis-IV-v0.5.1-windows-x64.zip` below.
2. Replace `jarvis.exe` in your portable folder (or extract to a new folder for a fresh setup).
3. On an existing install, open **Setup Wizard → Models**, select `distil-whisper/distil-medium.en`, and click **Download Missing Models** to pull the new STT model.
