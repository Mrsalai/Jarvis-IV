# J.A.R.V.I.S. IV v0.9.1

## Highlights

- **Immediate Post-Wake-Word Command Recognition:** Fixed clipping when speaking a command right after `"Hey Jarvis"` without waiting for the greeting. Both direct `openWakeWord` and off-thread `SoftVerify` wake transitions now carry ongoing standby audio and warm Silero VAD state straight into active listening (and seed pre-roll from recent audio when idle).
- **Clean `SoftVerify` & Live Caption Handling:** Commands already completed during `SoftVerify` verification are dispatched directly instead of discarded, and live `ListenPeek` captions strip leading wake phrases so `"Hey Jarvis"` doesn't flash in the HUD.

## Upgrading

Download `Jarvis-IV-v0.9.1-windows-x64.zip` from this release, extract it over your existing portable folder (keeping your `settings.toml`, `hud_state.toml`, `skills/`, and `models/`), and run `jarvis.exe`.
