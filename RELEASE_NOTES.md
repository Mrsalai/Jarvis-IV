# J.A.R.V.I.S. IV v0.9.0

## Highlights

- **Separate AI Cursor & User-Takeover Pause/Resume:** Executes cursor-free UI Automation and `PostMessageW` actions with a floating AI cursor overlay, automatically pauses actions when you move the mouse or switch windows (`Alt+Tab`), and supports hands-free voice or typed `"resume"` (even while the HUD is hidden).
- **Global Interrupt Hotkey:** Configurable system-wide interrupt shortcut (e.g. `F9`) with warning feedback if hotkey registration conflicts.
- **Voice, Audio & STT Hardening:** Faster Parakeet TDT warm-up and zero-copy inference, warmer/smoother TTS voice DSP, fixed barge-in and follow-up listening edge cases, race-free Dekker `SeqCst` STT cancellation, non-finite WASAPI/AEC guards, Whisper 448-position clamp, Moonshine GQA head-geometry fix, and verified `Content-Range` / `If-Range` model download resumes.
- **Desktop Control & Safety Hardening:** Added `click_mark`, `type_mark`, and `get_now_playing` tools (42 total), screenshot coordinate auto-scaling for `draw_strokes` and `draw_shapes`, PID-scoped UIA popup fallbacks, multi-monitor auto-screenshot fallback, region-aware screenshot caching, strict `mailto:` (multi-recipient / `cc` / `bcc`) and URL/app-list policy checks, and cross-process Emergency Stop + Cloud Screenshot Guard synchronization.
- **Control Center, HUD & Memory Polish:** Fixed Setup Wizard `configured` persistence on first-run drafts, added HiDPI-aware HUD placement validation, eliminated `memory` secret-filter false positives on hyphenated words and URLs, fixed native Gemini/Anthropic/OpenRouter background subtask and image-generation routing, and preserved static prompt prefixes for `Smart Auto` KV caching.

## Upgrading

Download `Jarvis-IV-v0.9.0-windows-x64.zip` from this release, extract it over your existing portable folder (keeping your `settings.toml`, `hud_state.toml`, `skills/`, and `models/`), and run `jarvis.exe`.
