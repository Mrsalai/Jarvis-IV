# J.A.R.V.I.S. IV v0.1.6

Adds an explicit **Local-to-Cloud Boundary** indicator and **Cloud Escalation Confirmation Guard** so you always know what leaves your PC.

## Highlights

- **Explicit Local-to-Cloud Boundary Indicator**
  - The Control Center sidebar and Setup Wizard now clearly show `LOCAL ONLY` (green) for local/loopback providers (`ollama`, `localhost`, `127.0.0.1`, `::1`) vs `CLOUD` (amber) for cloud providers.
- **Cloud Escalation Confirmation Guard**
  - Enabled by default (`confirm_cloud_uploads = true` in `settings.toml`, configurable under **Settings → AI Model**).
  - Before sending a prompt to a cloud provider, J.A.R.V.I.S. shows the exact destination and context leaving the PC (prompt preview, persona, and local `skills/`) with **Send Once**, **Allow Session**, or **Cancel**.
- **Desktop Context Upload Prompts**
  - When connected to a cloud LLM, read-only desktop inspection tools (`capture_screen`, `list_windows`, `list_elements`, `find_element`) pause and ask for confirmation before uploading screenshots, open window titles, or desktop UI trees. Local providers run with zero extra prompts.

## Getting Started

1. Download `Jarvis-IV-v0.1.6-windows-x64.zip` below.
2. Extract it to any folder (for example `C:\Apps\JARVIS\`).
3. Run `jarvis.exe` to complete the Setup Wizard (or replace `jarvis.exe` in your existing portable folder).
