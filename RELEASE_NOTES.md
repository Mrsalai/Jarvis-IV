# J.A.R.V.I.S. IV v0.5.4

Faster `"goodbye"` / sleep-phrase closing and unclipped floating HUD captions.

## Highlights

- **Faster `"goodbye"` Detection**
  - Capped standby trailing silence (`standby_vad_cfg.silence_ms`) at `350 ms` (down from up to `700 ms`).
  - Removed the wake-cooldown gate from `StandbyPeek` sleep-phrase checks so `"goodbye"` closes immediately even right after waking.
  - Added early `ListenPeek` sleep-phrase checks while actively listening (on short utterances) so `"goodbye"` doesn't have to wait for the full 800 ms end-of-speech silence.
- **Unclipped Floating HUD Captions**
  - Enlarged the floating HUD window from `420 × 380` to **`460 × 460`**.
  - Raised caption limits: `YOU` `84 → 180` chars and `J.A.R.V.I.S.` `160 → 320` chars.
  - Switched the `YOU` bubble from a squeezed horizontal row to a stacked full-width card matching the `J.A.R.V.I.S.` readout.

## Upgrading

1. Download `Jarvis-IV-v0.5.4-windows-x64.zip` below.
2. Replace `jarvis.exe` in your portable folder (or extract to a new folder for a fresh setup).
