# J.A.R.V.I.S. IV v0.6.3

Added **desktop-audio song recognition** so J.A.R.V.I.S. can listen to what is playing on your PC and identify the track by voice or chat.

## Highlights

- **Desktop-Audio Song Recognition (`recognize_song`)**
  - Captures mono 16 kHz PCM audio directly from your default Windows output device using WASAPI loopback capture (isolated on a dedicated MTA thread to avoid COM conflicts with UI Automation).
  - Fingerprints captured audio via **AudD** (`https://api.audd.io/`), with support for a personal API key via `audd_api_key` in `[jarvis_desktop]` (`settings.toml`) or the `AUDD_API_KEY` environment variable (defaults to AudD's trial `"test"` token).
  - Falls back to **Windows Global System Media Transport Controls (SMTC)** metadata when audio is silent, unmatched, or an API/network error occurs.
- **Safety & Defaults**
  - Classified `recognize_song` as a read-only safe tool with cloud-upload confirmation text under the `VerySafe` preset.
  - Lowered default `listen_seconds` in `[jarvis_desktop]` from `12` to `6` seconds (configurable per call between `3` and `15` seconds).

## Upgrading

1. Download `Jarvis-IV-v0.6.3-windows-x64.zip` below.
2. Replace `jarvis.exe` in your portable folder (or extract to a new folder for a fresh setup).
3. Ask J.A.R.V.I.S. *"What song is playing?"* — optionally set `audd_api_key` under `[jarvis_desktop]` in `settings.toml` or set `AUDD_API_KEY` for higher AudD rate limits.
