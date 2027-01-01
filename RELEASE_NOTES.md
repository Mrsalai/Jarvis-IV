# J.A.R.V.I.S. IV v0.9.3

## Highlights

- **DXGI Desktop Duplication Screen Capture:** Replaced per-frame GDI `BitBlt` capture on the primary monitor with a persistent D3D11/DXGI Desktop Duplication session and reusable staging texture (with automatic GDI fallback for secondary monitors or restricted desktops), cutting screen capture latency to a few milliseconds.
- **Change-Driven Post-Action Settle:** Replaced fixed post-action sleeps with hardware DXGI frame-change detection (plus a short 25 ms burst debounce and cancellable fallback) so J.A.R.V.I.S. grabs the updated screen as soon as the UI settles.
- **Background Turn-1 Screen Pre-Capture:** Pre-captures and encodes the desktop in the background while you speak (`Wake`, `Listening`, and `PartialUtterance`) so Turn-1 vision requests attach immediately without waiting for capture/encoding.
- **Expanded Zero-LLM Fast Commands:** Added `<50 ms`, 0-token local execution for common single-intent window actions (`minimize`, `maximize`, `snap left/right/quarters`, `center window`, `move to next/previous monitor`, `focus mode` / `hide other windows`), scrolling (`scroll up/down`), and navigation shortcuts (`go back/forward`, `refresh`, `new tab`, `undo`), all respecting `jarvis-policy` and `EmergencyStop`.

## Upgrading

Download `Jarvis-IV-v0.9.3-windows-x64.zip` from this release, extract it over your existing portable folder (keeping your `settings.toml`, `hud_state.toml`, `skills/`, and `models/`), and run `jarvis.exe`.
