# J.A.R.V.I.S. IV v0.5.9

End-to-end voice latency optimizations across wake/VAD, Whisper STT, AI request dispatch, and streaming TTS playback.

## Highlights

- **Faster End-of-Speech & Less Whisper Contention**
  - Tightened default VAD trailing silence (`800 ms` → `550 ms`) and pre-roll (`350 ms` → `250 ms`).
  - Capped active-listening `ListenPeek` transcriptions to 1 early peek so Whisper is free when your command finishes.
- **Faster Whisper STT**
  - Precomputed sparse Slaney mel filter bounds so each STFT frame only sums non-zero bins (~15x less mel projection work, identical output).
  - Added a `-20.0` log-cutoff in `choose_token` to skip negligible `exp()` calls across the vocabulary on every decoded token.
  - Trimmed temperature fallback retries from 6 (`[0.0..1.0]`) to 3 (`[0.0, 0.2, 0.4]`).
- **Lower Request & Streaming Latency**
  - Eliminated the `250 ms` idle sleep on prompt dispatch in `agent_bridge` and tightened active-turn polling from `10 ms` to `4 ms`.
  - Kept the UI event loop at `16 ms` during `Listening`, `Thinking`, and `Speaking` phases even when the floating HUD is hidden.
- **Faster First Spoken Word**
  - Added early first-clause splitting in `SentenceChunker` for long opening clauses while keeping normal prosody thresholds for subsequent chunks.
  - Raised the ONNX TTS thread cap from 4 to 6 for both Piper and Kokoro.

## Upgrading

1. Download `Jarvis-IV-v0.5.9-windows-x64.zip` below.
2. Replace `jarvis.exe` in your portable folder (or extract to a new folder for a fresh setup).
3. *(Optional)* Enable **Low latency** in **Settings → Voice & Audio** to tighten VAD trailing silence further (`350 ms`) and use `distil-whisper/distil-small.en` or `google/gemma-4-26b-a4b-it:free` for the fastest end-to-end turns.
