# J.A.R.V.I.S. IV v0.3.0

Introduces **hybrid cross-session long-term memory** (`SQLite FTS5` + optional local **ONNX semantic embeddings**), **zero-latency local auto-learning**, **zero-quality-loss RAM optimizations**, and the **unified 3D holographic orb** in the Control Center.

## Highlights

- **Hybrid Cross-Session Long-Term Memory (`memory/jarvis.db`)**
  - Crash-safe SQLite WAL database with **FTS5 BM25** full-text search (Porter stemmer) and automatic triggers.
  - Optional local **ONNX semantic embeddings** (`all-MiniLM-L6-v2` INT8, ~23 MB one-click download in **Settings → Memory**) for meaning-based recall, with seamless automatic fallback to FTS5.
  - One-time automatic migration from legacy `memory/memories.json` if present.
- **Zero-Latency Local Auto-Learning & Memory Tools**
  - Automatically learns user identity, preferences, standing rules/corrections, and repeated app/window habits across sessions — with strict filtering to block API keys, tokens, and passwords.
  - Adds native safe tools (`remember_fact`, `recall_memories`, `forget_memory`), verbal/natural `"forget ..."` support, and a **Settings → Memory** management UI (pin, delete, clear, quick-add).
- **Zero-Quality-Loss RAM Optimizations**
  - Shared ONNX Runtime environment allocators (`session.use_env_allocators`), disabled per-session CPU memory arenas (`DisableCpuMemArena`), and lean single-threaded inter-op execution.
  - Idle auto-unload for Piper/Kokoro TTS (5 min) and the lazy-loaded ONNX embedder (3 min), plus lean SQLite page cache (`~1 MB`) and column projection.
- **Unified 3D Holographic Orb in Control Center**
  - The Control Center **Home** tab now renders the same real-time 3D Fibonacci neural-matrix orb used by the Floating Holographic Orb HUD.

## Getting Started

1. Download `Jarvis-IV-v0.3.0-windows-x64.zip` below.
2. Extract it to any folder (for example `C:\Apps\JARVIS\`).
3. Run `jarvis.exe` to complete the Setup Wizard (or replace `jarvis.exe` in your existing portable folder).
