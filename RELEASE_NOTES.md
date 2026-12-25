# J.A.R.V.I.S. IV v0.3.5

Fixes remaining **concurrency, audio device, and Win32 edge-case bugs**, removes ~580 lines of unused legacy HUD code, and cuts **CPU, RAM, and screenshot allocation overhead** across all crates.

## Highlights

- **Bug Fixes**
  - Fixed `AgyBackend` cancellation/child-process race with per-turn cancellation tokens and turn-ID-guarded `Child` ownership, and added `reset_conversation()`.
  - Wired `ClearChat` to reset both the embedded `rig-ecs` `SessionStore` and `agy` conversation ID.
  - Wired `settings.audio.output_device` into `AudioPlayer::spawn()`, added case-insensitive substring fallback for input/output devices, and added automatic microphone reconnect on stream errors.
  - Filtered cloaked UWP/virtual-desktop windows in `list_windows()` (`DWMWA_CLOAKED`) and added an RAII `CursorRestoreGuard` in `mouse_click` / `mouse_drag`.
- **Optimizations & RAM Savings**
  - Eliminated 60 FPS UI-thread SQLite queries via cached memory state in `app.rs` and removed per-prompt `skills/` disk reads in `submit_user_message()`.
  - Pre-tokenized `recall()` queries once per search and wrapped `backfill_embeddings()` in a single SQLite transaction.
  - Deduplicated Silero VAD sessions in `worker.rs` (halving VAD RAM and boot time), removed the redundant `mel_window` copy in `wakeword.rs`, hoisted trig out of `draw_gyro_ring`, and downscaled screenshots directly from BGRA to target RGB (avoiding ~25 MB 4K intermediate allocations).
- **Cleanup**
  - Removed ~580 lines of unused legacy standalone `FloatingHudApp` code from `floating_hud.rs` and cleaned up `lib.rs` re-exports.

## Getting Started

1. Download `Jarvis-IV-v0.3.5-windows-x64.zip` below.
2. Extract it to any folder (for example `C:\Apps\JARVIS\`).
3. Run `jarvis.exe` to complete the Setup Wizard (or replace `jarvis.exe` in your existing portable folder).
