# J.A.R.V.I.S. IV v0.3.4

Cuts **text-to-speech latency**, moves **Whisper STT onto a dedicated background thread**, fixes the missing **`"Yes, sir?"` wake reply**, and makes the **Floating HUD always-on-top** with smoother popup/dismiss animations.

## Highlights

- **Much Faster Text-to-Speech**
  - Added per-sentence streaming synthesis (`synthesize_streaming`), TTS ONNX warm-up on load, `2..=4` CPU threads, 30-minute idle unload, trimmed leading silence, and pre-resampling on the TTS thread with faster `f32` polyphase sinc resampling.
  - Lowered `SentenceChunker` threshold to `10` chars with clause splitting so short opening replies begin speaking immediately while the rest streams.
- **Dedicated `jarvis-voice-stt` Thread & Faster Wake Response**
  - Moved Whisper STT loading, warm-up, and all transcription off `jarvis-voice-audio` onto a dedicated prioritized STT thread with peek cancellation so `openWakeWord`, mic capture, and AEC never block during ambient noise.
  - Changed the `voice_worker` tick interval to `16 ms` for faster HUD pop-up on wake.
- **Fixed Missing `"Yes, sir?"` Wake Reply**
  - Saying `"Hey Jarvis"` alone now reliably replies with `"Yes, sir?"` and keeps listening instead of silently dropping back to standby when audio was already buffered.
- **Always-On-Top HUD & Smoother Popup/Dismiss Animation**
  - Enforced Win32 `WS_EX_TOPMOST` / `HWND_TOPMOST` (`SWP_NOACTIVATE`) when showing the HUD and periodically while visible so it stays above focused apps and overlays without stealing focus.
  - Replaced the abrupt pop-in/cut-out with a smooth cubic ease-out reveal (`0.22s`) and fade-out (`0.18s`) with a clean transparent frame before hiding.

## Getting Started

1. Download `Jarvis-IV-v0.3.4-windows-x64.zip` below.
2. Extract it to any folder (for example `C:\Apps\JARVIS\`).
3. Run `jarvis.exe` to complete the Setup Wizard (or replace `jarvis.exe` in your existing portable folder).
