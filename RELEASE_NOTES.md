# J.A.R.V.I.S. IV v0.7.0

Major responsiveness and token-efficiency upgrade for desktop control, plus a calmer, cleaner floating orb animation.

## Highlights

- **Faster Desktop Control & Lower Token Usage**
  - **Smart Auto-Screenshots:** UI-changing desktop actions automatically return a compact updated screenshot (`<= 896px`, JPEG quality `65`) once at the end of an action or `desktop_actions` batch. Uses a `32x18` luma fingerprint cache to skip unchanged frames (**0 vision tokens**). Configurable via `auto_screenshot_after_action` in `[jarvis_desktop]` or per call with `"include_screenshot": false`.
  - **Active-Window Auto-Cropping:** Window-scoped actions automatically crop the post-action screenshot to the active window when smaller than 85% of the screen, keeping text sharper and uploads smaller while reporting full-screen coordinates.
  - **Screenshot History Pruning:** Automatically keeps only the latest **2** screenshots in requests sent to the LLM, replacing older frames with compact text placeholders.
  - **Live Desktop Context:** Injects `[Live Desktop Context] Active window: ... | Open windows: ...` on Turn 1 to avoid redundant `list_windows` round-trips.
  - **Zero-LLM Local Fast-Path:** Executes unambiguous media/volume controls (`pause`, `play`, `next`, `skip`, `previous`, `mute`, `volume up/down`), `open <app>`, and `switch to <window>` directly in `< 50 ms` with **0 LLM calls**, respecting `jarvis-policy` and `EmergencyStop`.
  - **Faster UI Automation & Set-of-Mark Overlays:** Filters UIA scans to interactive control types with a `1500 ms` element cache invalidated after mutating actions, and renders crisp numbered `[1]`..`[24]` Set-of-Mark badges with exact screen coordinates onto screenshots (`"annotate": false` to opt out).
- **Calmer Floating Orb Voice Reaction**
  - Replaced sideways per-vertex distortion and fast white core-to-shell filaments with smooth, uniform expansion/contraction and subtle voice-reactive color shifts.

## Upgrading

1. Download `Jarvis-IV-v0.7.0-windows-x64.zip` below.
2. Replace `jarvis.exe` in your portable folder (or extract to a new folder for a fresh setup).
