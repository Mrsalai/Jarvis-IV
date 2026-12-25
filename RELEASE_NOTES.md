# J.A.R.V.I.S. IV v0.5.5

Fixes the bug where saying `"Hey Jarvis"` caused the wake phrase itself to be transcribed and sent to the AI as a prompt.

## Highlights

- **Clean Wake-to-Listen Handoff**
  - Stopped copying standby `prior_audio` / `recent_audio` into the active `recorder` when `openWakeWord` or `SoftVerify` triggers, so `"Hey Jarvis"` is never sent to Whisper and forwarded to the AI on wake.
  - Always arms the normal `wake_prompt` grace timer (`prompt_delay_ms`) and resets `recorder` / VAD cleanly right after the wake phrase.
- **Fused Wake Phrase Matching**
  - Added `"heyjarvis"` to `TARGET_PHRASES` so fused Whisper variants like `"Hejaris"` are also recognized and stripped cleanly if they appear in a transcript.

## Upgrading

1. Download `Jarvis-IV-v0.5.5-windows-x64.zip` below.
2. Replace `jarvis.exe` in your portable folder (or extract to a new folder for a fresh setup).
