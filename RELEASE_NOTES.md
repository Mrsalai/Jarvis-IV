# J.A.R.V.I.S. IV v0.5.0

Full codebase audit across all five crates (`jarvis-policy`, `jarvis-desktop`, `jarvis-voice`, `jarvis-gui`, and `jarvis-persona`): fixes **security, concurrency, audio, UI, and persistence bugs**, removes dead code and blanket lint suppressions, and delivers **major CPU, latency, and RAM optimizations**.

## Highlights

- **Performance & Optimizations**
  - Replaced the naive DFT in `jarvis-voice/src/stt.rs` with a pure-Rust mixed-radix `16×25` Cooley-Tukey FFT and eliminated multi-MB `encoder_hidden_states` copies.
  - Switched `EchoTapSource` / AEC to stack-allocated `EchoChunk` with 4× unrolled NLMS updates, replaced polling sleeps with `Condvar` / `recv_timeout`, and added audio buffer pooling.
  - Batched orb gyro-ring and back-hemisphere lattice strokes in `floating_orb.rs` and replaced per-frame filament sorting with a fixed 5-slot top-K scan.
  - Shared a single Tokio HTTP runtime and `reqwest::Client` in `multitask.rs`, cached memory prompt context by `(query, generation)`, and moved ONNX embedding loads/backfills off the memory mutex.
- **Security & Policy Hardening**
  - Closed multi-key smuggling in `spawn_background_task` (`desktop_workflow`), trimmed tool allow/denylists before matching, and tightened URL/path launch policies (`\` delimiter, restricted URL schemes).
  - Combined cloud upload and risky action confirmations into a single approval prompt and enforced emergency stop checks inside `desktop_workflow` loops.
- **Bug Fixes & Reliability**
  - Added `turn_id` correlation across `AgentCommand`, `AgentEvent`, `AgyBackend`, and the UI to drop stale turn events cleanly, plus `ActiveBackend` routing and non-blocking `AgyBackend` child reaping.
  - Added atomic config writes (`atomic_write_file` with PID+seq temp + `sync_all()`), `.bak` fallback recovery, and `.corrupt` file preservation in `settings_io.rs`.
  - Fixed `memory.rs` persistent-only migration, transactional `forget()`, decimal-safe sentence splitting, case-sensitive `"AIza"` secret checks, `"remember my "` preservation, and single-shot habit promotion.
  - Hardened model downloads (`HTTP 200/206`, streaming SHA-256, portable ONNXRuntime DLL copies), wired `AudioDeviceWatcher` auto-switching, and added automatic voice worker restarts on save.
  - Fixed floating HUD caption tail edge cases, monitor bounds validation, nested scrollables, `rfd` / shutdown UI-thread offloading, log rotation (> 2 MB), and `RAII` test temp directories.
- **Cleanup**
  - Removed dead `crates/jarvis-voice/src/audio/loopback.rs` (414 lines), the unused Whisper-vocab subsystem, empty `crates/jarvis-voice/examples/`, and unused `bevy_ecs` from `jarvis-desktop`.
  - Removed 14 blanket `#![allow(...)]` attributes across `jarvis-desktop`, `jarvis-voice`, and `jarvis-gui`.
  - Verified with **0 clippy warnings** (`-D warnings`), **83 passing tests**, and a clean release build.

## Getting Started

1. Download `Jarvis-IV-v0.5.0-windows-x64.zip` below.
2. Extract it to any folder (for example `C:\Apps\JARVIS\`).
3. Run `jarvis.exe` to complete the Setup Wizard (or replace `jarvis.exe` in your existing portable folder).
