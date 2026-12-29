# J.A.R.V.I.S. IV v0.9.1

## Highlights

- **Voice-Reactive Floating HUD Restored:** The orb contracts and expands strongly with your microphone in real time — including while the HUD is open in standby — while J.A.R.V.I.S. speech still drives the same expressive animation through the TTS output level. Restored faster voice attack/release, lattice/gyro/core expansion, and telemetry reactivity.
- **80% Resolution Screenshots with Automatic Click Scaling:** Every screenshot sent to the model (turn-1 screen, manual captures, region captures, and post-action screenshots) is scaled to 80% of the host display or crop resolution. Image-pixel coordinates still map back to real screen coordinates automatically for clicks, drags, scrolls, and Set-of-Mark actions.
- **Smallest-Possible Image Compression:** Screenshots are encoded as both lossy WebP and JPEG and the smaller payload is sent with the correct MIME type, reducing image size and token/transfer overhead.

## Upgrading

Download `Jarvis-IV-v0.9.1-windows-x64.zip` from this release, extract it over your existing portable folder (keeping your `settings.toml`, `hud_state.toml`, `skills/`, and `models/`), and run `jarvis.exe`.
