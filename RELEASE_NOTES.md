# J.A.R.V.I.S. IV v0.1.8

Improves **`"goodbye"` / sleep-phrase detection** and redesigns the **floating captions below the orb**.

## Highlights

- **More Reliable `"goodbye"` & Sleep Detection**
  - Handles common Whisper mishearings and homophones (`"good buy"`, `"good by"`, `"goodby"`, `"goobye"`), fuzzy matches (`Levenshtein <= 1`), and natural leading/trailing fillers (`"all right goodbye"`, `"goodbye now"`, `"goodbye everyone"`, `"that will be all"`).
  - Keeps real questions and commands (e.g. `"what does goodbye mean"`, `"open notepad"`) from falsely dismissing the orb.
- **Redesigned Floating Orb Captions**
  - Replaced the single bordered box below the orb with a sleek Stark-HUD layout: a compact rounded `YOU` micro-pill and a borderless frosted `J.A.R.V.I.S.` readout with a glowing vertical cyan accent bar.

## Getting Started

1. Download `Jarvis-IV-v0.1.8-windows-x64.zip` below.
2. Extract it to any folder (for example `C:\Apps\JARVIS\`).
3. Run `jarvis.exe` to complete the Setup Wizard (or replace `jarvis.exe` in your existing portable folder).
