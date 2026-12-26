# J.A.R.V.I.S. IV v0.8.0

## Highlights

- **Auto-Updating Installed Apps Mapper (Control Center → PC Control):** Automatically discovers and maps installed apps across built-in Windows utilities (`Paint`, `Calculator`, `Notepad`, `File Explorer`, `Task Manager`, `Settings`, `Command Prompt`, `PowerShell`, `Snipping Tool`, `Control Panel`), Start Menu shortcuts, Registry App Paths, and Microsoft Store / MSIX apps (`Get-StartApps`). A background watcher detects newly installed apps and updates the index automatically.
- **Installed Apps Panel:** Browse, search, filter by source, manually rescan (`Rescan Apps`), and launch mapped apps directly from **PC Control → Installed Apps (Auto-Mapped)**.
- **Faster App Launching:** `launch_app` now resolves targets against the live auto-mapped app index (while continuing to enforce app policy rules) before falling back to Windows app resolution.
- **Faster Smart Auto Recovery:** Keeps `Smart Auto` reasoning at `Low` on post-tool steps including error recovery so failed tool calls no longer escalate to slow `Medium` reasoning stalls.

## Upgrading

Download `Jarvis-IV-v0.8.0-windows-x64.zip` from this release, extract it over your existing portable folder (keeping your `settings.toml`, `hud_state.toml`, `skills/`, and `models/`), and run `jarvis.exe`.
