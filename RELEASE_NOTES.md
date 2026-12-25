# J.A.R.V.I.S. IV v0.3.2

Restores full **voice/STT responsiveness**, speeds up **instant Floating HUD pop-up** on `"Jarvis"` / `"Hey Jarvis"`, and adds **smooth auto-fading captions** below the orb.

## Highlights

- **Restored Full Voice / STT Speed**
  - Re-enabled ONNX Runtime's native CPU memory arena and memory pattern planner (fixing the 3–5s slowdown), while keeping zero-latency idle TTS unload (5 min), lazy/idle-unloading ONNX embedder (3 min), non-blocking `try_lock()` cleanup, and lean SQLite caching.
- **Instant Floating HUD Pop-Up**
  - Tightened soft wake-word verification (`150 ms` / `6,400` samples) and standby partial peeks (`250 ms` start, `300 ms` repeat, trailing `2.5s` slice) plus faster HUD bloom-in (`0.55` start over `0.10s`) so the orb pops up immediately when `"Jarvis"` is heard.
- **Auto-Fading Floating Captions**
  - Completed `YOU` / `J.A.R.V.I.S.` captions below the orb hold for `5.0s`, smoothly fade out over `1.5s`, and clear automatically — while active `ACTION` tool pills and approval prompts stay visible.
- **Smoother Orb Mode Transitions**
  - Removed the outer border/shockwave transition circles and switched mode changes to a smooth color cross-fade with constant orb size and continuous animation speed.

## Getting Started

1. Download `Jarvis-IV-v0.3.2-windows-x64.zip` below.
2. Extract it to any folder (for example `C:\Apps\JARVIS\`).
3. Run `jarvis.exe` to complete the Setup Wizard (or replace `jarvis.exe` in your existing portable folder).
