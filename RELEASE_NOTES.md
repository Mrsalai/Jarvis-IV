# J.A.R.V.I.S. IV v0.5.2

Small polish update making it easier to switch and download Whisper speech-to-text models directly from **Voice & Audio** settings.

## Highlights

- **Whisper STT Model Selector in Voice Settings**
  - Added a **Speech Recognition Model (Whisper STT)** dropdown inside **Voice & Audio → Audio Devices & Engines**, right alongside the hardware and assistant voice controls.
  - Shows live status beside the selector (`READY`, `Download Missing (N)` one-click button, or `DOWNLOADING...` with a Cancel button). Saving automatically restarts the voice worker when the model changes.
- **`(Recommended)` Default Tag**
  - Labeled the default best-balance English model **`distil-whisper/distil-medium.en (Recommended)`** in both **Voice & Audio** and **Setup Wizard → Models**.

## Upgrading

1. Download `Jarvis-IV-v0.5.2-windows-x64.zip` below.
2. Replace `jarvis.exe` in your portable folder (or extract to a new folder for a fresh setup).
3. Open **Voice & Audio**, confirm **`distil-whisper/distil-medium.en (Recommended)`** is selected, and click **Download Missing** if it isn't downloaded yet.
