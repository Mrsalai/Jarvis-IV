# J.A.R.V.I.S. IV v0.5.3

Critical speech-to-text accuracy fix and a calmer floating orb voice pulse.

## Highlights

- **Whisper STT Log-Mel Fix**
  - Removed the custom per-utterance spectral-subtraction noise-floor pass from `compute_whisper_log_mel_into()`, which was erasing soft consonants and distorting Whisper's input distribution.
  - Whisper now receives exact OpenAI reference log-mel features (`log10(max(mel_power, 1e-10))`, clamped to `max - 8.0`, scaled `(v + 4.0) / 4.0`), improving transcription accuracy and cutting per-utterance work.
- **Calmer Orb Voice Breathing**
  - Reduced floating orb voice expansion/contraction by 50%: whole-orb breathing `0.96×–1.14×` (was `0.92×–1.28×`), matrix expansion `0.12` (was `0.24`), gyro-ring expansion `0.55` (was `0.80`), core pulse `0.22` (was `0.44`), and corona bar amplitude `0.11` (was `0.175`).

## Upgrading

1. Download `Jarvis-IV-v0.5.3-windows-x64.zip` below.
2. Replace `jarvis.exe` in your portable folder (or extract to a new folder for a fresh setup).
