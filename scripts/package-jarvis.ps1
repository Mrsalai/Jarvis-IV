param(
    [switch]$IncludeModels,
    [string]$ModelsSource = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$Manifest = Join-Path $RepoRoot "Cargo.toml"
$ReleaseDir = Join-Path $RepoRoot "target\release"
$DistDir = Join-Path $RepoRoot "dist\jarvis"

Write-Host "Building lean portable Windows release executable (jarvis.exe)..."
cargo build --release --manifest-path $Manifest -p jarvis-gui --bin jarvis
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

New-Item -ItemType Directory -Force -Path $DistDir | Out-Null

$ExeSrc = Join-Path $ReleaseDir "jarvis.exe"
if (-not (Test-Path $ExeSrc)) {
    throw "Missing expected binary: $ExeSrc"
}
Copy-Item $ExeSrc (Join-Path $DistDir "jarvis.exe") -Force

$OldBat = Join-Path $DistDir "Configure-JARVIS.bat"
if (Test-Path $OldBat) {
    Remove-Item $OldBat -Force
}

# Copy onnxruntime.dll (prefer WinML package, fallback to System32).
$OrtDll = $null
$WinMlRoots = Get-ChildItem "HKCU:\Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppModel\Repository\Packages" -ErrorAction SilentlyContinue |
    Where-Object { $_.PSChildName -like "WindowsWorkload.WinMLShared.*" } |
    Sort-Object PSChildName -Descending
foreach ($pkg in $WinMlRoots) {
    $folder = (Get-ItemProperty -Path $pkg.PSPath -Name PackageRootFolder -ErrorAction SilentlyContinue).PackageRootFolder
    if ($folder) {
        $candidate = Join-Path $folder "onnxruntime.dll"
        if (Test-Path $candidate) {
            $OrtDll = $candidate
            break
        }
    }
}
if (-not $OrtDll -and (Test-Path "C:\Windows\System32\onnxruntime.dll")) {
    $OrtDll = "C:\Windows\System32\onnxruntime.dll"
}
if ($OrtDll) {
    Copy-Item $OrtDll (Join-Path $DistDir "onnxruntime.dll") -Force
    Write-Host "Bundled onnxruntime.dll from $OrtDll"
} else {
    Write-Host "Note: onnxruntime.dll not found automatically; place it beside jarvis.exe on PCs without WinML."
}

# Copy DirectML.dll if available locally.
$DmlCandidates = @(
    "C:\Users\szala\Documents\progi\Jarvis\target\release\DirectML.dll",
    "C:\Users\szala\Documents\progi\Jarvis\target\debug\DirectML.dll"
)
$DmlDll = $DmlCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($DmlDll) {
    Copy-Item $DmlDll (Join-Path $DistDir "DirectML.dll") -Force
    Write-Host "Bundled DirectML.dll from $DmlDll"
}

$SkillsDir = Join-Path $DistDir "skills"
$LogsDir = Join-Path $DistDir "logs"
$ModelsDir = Join-Path $DistDir "models"
New-Item -ItemType Directory -Force -Path $SkillsDir, $LogsDir, $ModelsDir | Out-Null

$SkillsReadme = @"
# J.A.R.V.I.S. Skills

Drop Markdown skill files directly in this folder (for example ``notes.md``) or
create a subfolder containing ``SKILL.md`` (for example ``calendar/SKILL.md``).

Every non-empty skill file (except this ``README.md``) is loaded automatically
into J.A.R.V.I.S.'s system prompt when the assistant starts.
"@
Set-Content -Path (Join-Path $SkillsDir "README.md") -Value $SkillsReadme -Encoding UTF8

$ModelsReadme = @"
Place your local ONNX models in this folder so J.A.R.V.I.S. stays 100% portable:

  models\openwakeword\  (melspectrogram.onnx, embedding_model.onnx, hey_jarvis_v0.1.onnx)
  models\vad\           (silero_vad.onnx)
  models\whisper\       (openai__whisper-small.en\config.json, tokenizer.json, onnx\...)
  models\piper\         (jarvis-high.onnx, jarvis-high.onnx.json)
  models\kokoro\        (model_quantized.onnx, tokenizer.json, voices\bm_daniel.bin)

If models\ is empty, J.A.R.V.I.S. falls back to JARVIS_MODELS_DIR or the path set
in settings.toml.
"@
Set-Content -Path (Join-Path $ModelsDir "README.txt") -Value $ModelsReadme -Encoding UTF8

if ($IncludeModels) {
    $Candidates = @()
    if ($ModelsSource) {
        $Candidates += $ModelsSource
    }
    $RepoModels = Join-Path $RepoRoot "models"
    if (Test-Path $RepoModels) {
        $HasFiles = Get-ChildItem -Path $RepoModels -File -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -ne "README.txt" } |
            Select-Object -First 1
        if ($HasFiles) {
            $Candidates += $RepoModels
        }
    }
    $Candidates += "C:\Users\szala\Documents\progi\Jarvis\dist\Jarvis\models"

    $ResolvedModels = $Candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($ResolvedModels) {
        Write-Host "Copying local models from $ResolvedModels (excluding openvino_cache and *.part)..."
        foreach ($sub in @("openwakeword", "vad", "whisper", "piper", "kokoro")) {
            $srcSub = Join-Path $ResolvedModels $sub
            if (Test-Path $srcSub) {
                $dstSub = Join-Path $ModelsDir $sub
                New-Item -ItemType Directory -Force -Path $dstSub | Out-Null
                Get-ChildItem -Path $srcSub -Recurse -File | Where-Object {
                    $_.Name -notlike "*.part" -and $_.FullName -notlike "*\openvino_cache\*"
                } | ForEach-Object {
                    $rel = $_.FullName.Substring($srcSub.Length).TrimStart('\', '/')
                    $target = Join-Path $dstSub $rel
                    $targetParent = Split-Path -Parent $target
                    New-Item -ItemType Directory -Force -Path $targetParent | Out-Null
                    Copy-Item $_.FullName $target -Force
                }
            }
        }
    } else {
        Write-Host "Warning: -IncludeModels requested, but no source models folder was found."
    }
}

$SettingsPath = Join-Path $DistDir "settings.toml"
if (-not (Test-Path $SettingsPath)) {
    $DefaultSettings = @"
configured = false

[model]
# Optional explicit model ID (leave commented to auto-detect from API key env vars):
# default = "openai/gpt-4o"

[jarvis_voice]
follow_up_enabled = true

[jarvis_voice.wake_word]
enabled = true
threshold = 0.5
jarvis_alias_threshold = 0.5
cooldown_ms = 2000
consecutive_frames = 1

[jarvis_voice.stt]
repo_id = "openai/whisper-small.en"
language = "en"
compute_device = "auto"
low_latency = false
custom_vocabulary = []

[jarvis_voice.tts]
enabled = true
voice = "jarvis_piper_high"
speed = 1.05
volume = 0.9

[jarvis_policy]
allow_risky_actions = false
extra_tier2_tools = []
auto_allow_tools = []
app_allowlist = []
app_denylist = []

[jarvis_desktop]
enabled = true
screenshot_max_width = 1024
listen_seconds = 12
allow_risky_actions = false
app_allowlist = []
app_denylist = []
url_allowlist = []
url_denylist = []

[jarvis_persona]
voice_concise = true

[jarvis_hud]
auto_hide_seconds = 10
"@
    Set-Content -Path $SettingsPath -Value $DefaultSettings -Encoding UTF8
}

$Readme = @"
J.A.R.V.I.S. for Windows (Portable Edition)
===========================================

Everything lives in this folder — unzip anywhere and run!

Files & folders:
  jarvis.exe           : Unified system tray executable (Setup Wizard, Control
                         Center, Settings, and floating transparent orb HUD).
                         - First run opens the Setup Wizard automatically.
                         - Once configured, launches silently in the Windows
                           system tray (no floating HUD shown by default).
                         - Right-click the cyan tray icon to open Control Center,
                           Settings, Setup Wizard, toggle the Floating HUD, or Quit.
                         - Flags: --gui (Control Center), --setup (Wizard), --hud (orb)
  settings.toml        : Portable configuration (model, voice, safety, desktop).
  hud_state.toml       : Created automatically to remember floating orb position.
  skills\              : Drop .md or <name>\SKILL.md files to add skills.
  models\              : Local ONNX wake-word, VAD, Whisper STT, and TTS models.
  logs\                : Desktop action audit logs (desktop_actions.jsonl).
  onnxruntime.dll      : ONNX Runtime library for local speech & wake word.
  DirectML.dll         : DirectML GPU acceleration library.

Quick start:
1. Set an LLM API key env var (OPENAI_API_KEY, GEMINI_API_KEY,
   ANTHROPIC_API_KEY, OPENROUTER_API_KEY, or OLLAMA_API_BASE_URL).
2. Double-click jarvis.exe to complete the Setup Wizard and save settings.toml.
3. Next time you launch jarvis.exe, it starts in the Windows system tray.
   Right-click the cyan tray icon to open Settings, Control Center, toggle the
   Floating HUD, or Quit.
"@
Set-Content -Path (Join-Path $DistDir "README.txt") -Value $Readme -Encoding UTF8

Write-Host "`nPortable bundle ready at ${DistDir}:"
Get-ChildItem $DistDir | Select-Object Name, @{Name='SizeMB';Expression={[math]::Round($_.Length / 1MB, 2)}}
