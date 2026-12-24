# J.A.R.V.I.S. IV v0.1.7

Adds **floating live captions below the orb**, **detailed timestamped activity logs**, **Safety Presets**, and a one-click **Allow All Cloud** toggle.

## Highlights

- **Floating Live Captions Below the Orb**
  - Shows live `You: ...` and streaming `J.A.R.V.I.S.: ...` text in a translucent glass pill below the floating orb (works in both tray mode and standalone `--hud` mode).
- **Detailed Timestamped Activity Logs**
  - Logs `[HH:MM:SS]` timestamps (persisted to `logs/jarvis_activity.log`) for all prompts (voice & typed), bot replies, tool calls & results/refusals, approvals, cloud-guard decisions, user interruptions (barge-in, Stop Speaking, sleep phrases), and Emergency Stop events.
- **Safety Presets & Cloud-Allow Toggle**
  - Added **Very Safe**, **Less Safe**, and **Complete Trust** one-click presets (applied live to the running agent) in **PC Control** and **Settings → AI Model**.
  - Added an **"Allow all data to go to the cloud"** toggle and one-click **"Allow All Cloud"** button on the Cloud Escalation banner.

## Getting Started

1. Download `Jarvis-IV-v0.1.7-windows-x64.zip` below.
2. Extract it to any folder (for example `C:\Apps\JARVIS\`).
3. Run `jarvis.exe` to complete the Setup Wizard (or replace `jarvis.exe` in your existing portable folder).
