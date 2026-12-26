# J.A.R.V.I.S. IV v0.7.2

Added **Smart Auto** adaptive reasoning, eliminated manual screenshot-to-monitor coordinate scaling for mouse tools, and fixed mid-tool speech pauses.

## Highlights

- **Smart Auto (Adaptive) Reasoning Strength**
  - Added **Smart Auto** (`reasoning_strength = "adaptive"`) as the first option in **Settings → AI Model → Reasoning Strength**.
  - Dynamically picks `Off` for quick single-step commands, `Low` for multi-step desktop tasks and normal follow-up steps, `Medium` for analytical/coding prompts or tool-error recovery, and `High` for long architecture/design requests.
- **Image-Pixel Coordinate Auto-Scaling**
  - Mouse tools (`mouse_click`, `mouse_move`, `mouse_drag`, `mouse_scroll`) now accept image pixel coordinates (`0..img_w`, `0..img_h`) directly matching the 100 px top/left ruler, and automatically scale/offset them to the real monitor (including cropped windows).
  - Resolves the post-click red crosshair before updating screenshot geometry so it marks the exact clicked spot.
- **Smooth Mid-Tool Speech & Fewer Wasted Turns**
  - Flushes buffered speech immediately on `ToolStarted` so partial clauses finish speaking smoothly instead of pausing until `TurnFinished`.
  - Tightened voice and text system prompts to emit tool calls immediately with zero preamble, call `launch_app` directly when an app is not in `Open windows`, and fall back to `mouse_click` after a single failed `click_element`.

## Upgrading

1. Download `Jarvis-IV-v0.7.2-windows-x64.zip` below.
2. Replace `jarvis.exe` in your portable folder (or extract to a new folder for a fresh setup).
