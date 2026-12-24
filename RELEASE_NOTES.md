# J.A.R.V.I.S. IV v0.2.1

Fixes **floating/opening text clipping**, makes **PC-action replies shorter and faster**, adds **instant visual-only mid-sentence orb summon**, upgrades **bare `"Jarvis"` wake detection** with two-stage Whisper verification, and enables **`"goodbye"` / sleep detection even while J.A.R.V.I.S. is speaking**.

## Highlights

- **Always-On `"Goodbye"` & Sleep Detection (Even While Speaking)**
  - Added an AEC-cleaned barge-in VAD + Whisper sleep listener while J.A.R.V.I.S. is speaking, removed wake-cooldown blocking on sleep phrases, and expanded recognized variants (`"good boy"`, `"buh bye"`, `"stop"`, `"stop talking"`, `"be quiet"`, `"cancel that"`, etc.) without false-triggering on commands like `"stop spotify"`.
- **Two-Stage Whisper-Verified Bare `"Jarvis"` Wake Detection**
  - Bare `"Jarvis"` soft candidates are now confirmed with local Whisper over a rolling 1.5s AEC buffer — dramatically improving bare `"Jarvis"` recall while rejecting similar-sounding words (`"service"`, `"nervous"`, `"harvest"`, `"surface"`, `"travis"`).
- **Instant Visual-Only Mid-Sentence Orb Summon**
  - Saying `"Jarvis"` anywhere in a sentence pops the orb up immediately without playing an interrupting wake chime or dropping speech before/after `"Jarvis"`.
- **Shorter, Snappier Replies (Especially for PC Actions)**
  - Tightened voice and text prompts so PC actions execute silently and confirm in one brief sentence, with faster TTS chunking (`32` chars).
- **Fixed Opening & Floating Text Box Clipping**
  - Enlarged the floating HUD window (`420×380`), replaced the pill-clipping layout with clean wrapped readouts, and made the Home dashboard left column scrollable so `Quick Overview` and `System Vitals` never clip.

## Getting Started

1. Download `Jarvis-IV-v0.2.1-windows-x64.zip` below.
2. Extract it to any folder (for example `C:\Apps\JARVIS\`).
3. Run `jarvis.exe` to complete the Setup Wizard (or replace `jarvis.exe` in your existing portable folder).
