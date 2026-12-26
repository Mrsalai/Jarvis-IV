# J.A.R.V.I.S. IV v0.6.0

Switched local speech-to-text to **Moonshine v2 Small (ONNX)** and fixed STT-powered goodbye & dismissal detection across active voice states.

## Highlights

- **Moonshine v2 Small (ONNX) Default STT**
  - Made `Workmind/moonshine-streaming-small-ONNX` (158 MB INT8 ONNX: `71.5 MB` encoder + `86.6 MB` merged KV-cache decoder) the sole default speech-to-text model for faster variable-length transcription, lower RAM usage, and native punctuation.
  - Removed legacy Whisper/Nemotron model choices from the UI and automatically migrates existing `settings.toml` configs to Moonshine v2 Small.
- **Reliable STT-Powered Goodbye & Dismissal**
  - Enabled Moonshine goodbye/dismissal recognition whenever the floating HUD or a turn is active (including `Thinking` and post-reply open HUD) without requiring you to say `"Jarvis"` first.
  - Lowered the speaking barge-in RMS gate (`0.010` → `0.004`) so echo-cancelled `"goodbye"` / `"stop"` interruptions are no longer dropped, while keeping true idle standby gated on openWakeWord to prevent background-noise CPU spikes.

## Upgrading

1. Download `Jarvis-IV-v0.6.0-windows-x64.zip` below.
2. Replace `jarvis.exe` in your portable folder (or extract to a new folder for a fresh setup).
3. In **Settings → Voice & Audio** (or the Setup Wizard), click **Download Models** to fetch **Moonshine v2 Small (ONNX — 158 MB)**.
