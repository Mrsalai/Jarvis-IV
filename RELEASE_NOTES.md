# J.A.R.V.I.S. IV v0.5.7

Switches the floating HUD to native non-activating Win32 show/hide calls to avoid DirectComposition/DWM churn and GPU resets over hardware-accelerated apps (such as Brave on Intel Arc GPUs), and updates the README.

## Highlights

- **Non-Activating Native Win32 HUD Show/Hide**
  - Replaced Iced `window::Mode::Hidden` / `window::Mode::Windowed` toggling with native `SetWindowPos(..., HWND_TOPMOST, ..., SWP_NOACTIVATE | SWP_SHOWWINDOW)` and `ShowWindow(SW_HIDE)`.
  - Removed the 1-second `SetWindowPos` topmost polling loop while the HUD is open, eliminating focus-stealing risk and reducing DWM/DirectComposition swapchain churn.
- **Updated README**
  - Brought `README.md` up to date with all changes from `v0.3.3` through `v0.5.6` (unified `Escape` dismiss keybind, clean caption-only HUD, spoken PC-action acknowledgements, selectable `distil-whisper/distil-medium.en` STT, 38 native Windows tools, and `pictures/` folder).

## Upgrading

1. Download `Jarvis-IV-v0.5.7-windows-x64.zip` below.
2. Replace `jarvis.exe` in your portable folder (or extract to a new folder for a fresh setup).
3. If you see browser GPU resets on Intel Arc GPUs, keep **Settings → Voice & Audio → STT Compute Device** on **Auto** or **CPU** (avoid **GPU (DirectML)**).
