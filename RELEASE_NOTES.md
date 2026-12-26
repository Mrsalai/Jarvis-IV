# J.A.R.V.I.S. IV v0.5.8

Major RAM-usage reduction across the local ONNX voice pipeline with zero quality or speed loss.

## Highlights

- **Disabled ONNX Runtime CPU Memory Arenas & Memory-Pattern Hoarding**
  - Disabled per-session CPU arena allocators (`with_arena_allocator(false)`) and `with_memory_pattern(false)` in `build_cpu_session()` and `build_gpu_session()` so activation buffers are returned to Windows after every inference instead of staying permanently retained across sessions.
- **Single-File Merged Whisper KV-Cache Decoder**
  - Added full support for `decoder_model_merged_quantized.onnx` (`use_cache_branch` prefill + cached step), eliminating duplicate decoder weights and the second decoder session in RAM.
  - Updated Whisper ONNX model downloads to fetch the single merged decoder file while keeping full backward-compatible fallback for existing split `decoder_model_*` + `decoder_with_past_model_*` installs.
- **Faster Idle TTS Unload**
  - Reduced `TTS_IDLE_UNLOAD` from 30 minutes to 5 minutes.

## Upgrading

1. Download `Jarvis-IV-v0.5.8-windows-x64.zip` below.
2. Replace `jarvis.exe` in your portable folder (or extract to a new folder for a fresh setup).
3. *(Optional)* Click **Download Models** in **Settings → Voice & Audio** to switch from the older split decoder files to the single `decoder_model_merged_quantized.onnx` for extra RAM savings.
