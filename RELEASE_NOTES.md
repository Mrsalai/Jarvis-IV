# J.A.R.V.I.S. IV v0.7.1

Added a live **Reasoning Strength** selector, fixed KV prompt-cache invalidation for faster multi-turn desktop roundtrips, and improved desktop click accuracy and voice dismissal reliability.

## Highlights

- **Reasoning Strength Selector (Settings → AI Model)**
  - Choose `Auto`, `Off`, `Minimal`, `Low`, `Medium`, or `High` reasoning effort in **Settings → AI Model** (persisted under `[llm]` in `settings.toml` and applied live without reconnecting).
  - Setting `Off`, `Minimal`, or `Low` removes multi-second hidden thinking delays on reasoning models such as `hy4.1-flash`.
- **Faster LLM Roundtrips & Prompt Caching**
  - Kept the system prompt prefix 100% static across turns by moving dynamic active-window context and per-query memory to the outgoing user message, and enabled `CacheRetention::Short` for Anthropic/OpenRouter.
  - Pruned conversation screenshots down to the latest **1** image (across both tool results and Turn-1 attachments) to halve vision prefill tokens.
  - Capped active history to ~20 messages at clean plain-user-message boundaries and automatically reset the conversation when switching models.
- **Desktop Click Accuracy & Voice Stability**
  - Upgraded auto-screenshots to `1280px` (`2×` scale on `2560×1600`) with a top/left pixel coordinate ruler and red last-click crosshair; removed slow UIA scans from auto-screenshots and attached a Turn-1 screenshot for visual/desktop prompts.
  - Guarded short single words (`< 5` chars such as `"Good."`) from fuzzy-matching longer sleep phrases like `"goodby"`/`"goodbye"` at low `goodbye_threshold` values.

## Upgrading

1. Download `Jarvis-IV-v0.7.1-windows-x64.zip` below.
2. Replace `jarvis.exe` in your portable folder (or extract to a new folder for a fresh setup).
