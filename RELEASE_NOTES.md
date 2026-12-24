# J.A.R.V.I.S. IV v0.1.5

Adds **OpenCode Zen / Go** providers, live **Fetch Models**, and sets `gemini-helium-low` as the default Antigravity CLI (`agy`) model.

## Highlights

- **OpenCode Zen & OpenCode Go Providers**
  - Added **OpenCode Zen** (`opencode`, default `deepseek-v4.1-flash-free`) and **OpenCode Go** (`opencode-go`, default `claude-haiku-5-5`) backed by `OPENCODE_API_KEY`.
  - Automatically registers credentials across both OpenAI and Anthropic Messages formats used by OpenCode models.
- **Live "Fetch Models"**
  - Added a **Fetch Models** button and dropdown picker in both **Settings → AI Model** and the **Setup Wizard**.
  - Fetches available models directly from OpenAI, Gemini, Anthropic, OpenRouter, OpenCode Zen/Go, Ollama, and Antigravity CLI (`agy models`).
- **Antigravity CLI Default**
  - Updated the default `agy` model to `gemini-helium-low` (**Gemini Helium (Low)**).

## Getting Started

1. Download `Jarvis-IV-v0.1.5-windows-x64.zip` below.
2. Extract it to any folder (for example `C:\Apps\JARVIS\`).
3. Run `jarvis.exe` to complete the Setup Wizard (or replace `jarvis.exe` in your existing portable folder).
