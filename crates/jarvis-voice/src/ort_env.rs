use anyhow::Result;
use ort::environment::Environment;
use ort::session::Session;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionDevice {
    DirectMlGpu,
    Cpu,
}

impl ExecutionDevice {
    pub fn label(self) -> &'static str {
        match self {
            Self::DirectMlGpu => "GPU (DirectML)",
            Self::Cpu => "CPU (ONNX Runtime)",
        }
    }
}

static ORT_ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

#[cfg(target_os = "windows")]
fn parse_appx_version(package_name: &str) -> Vec<u32> {
    package_name
        .split('_')
        .nth(1)
        .map(|ver| ver.split('.').filter_map(|p| p.parse::<u32>().ok()).collect())
        .unwrap_or_default()
}

#[cfg(target_os = "windows")]
fn appx_matches_target_arch(package_name: &str) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        package_name.contains("_x64_")
    }
    #[cfg(target_arch = "aarch64")]
    {
        package_name.contains("_arm64_")
    }
    #[cfg(target_arch = "x86")]
    {
        package_name.contains("_x86_")
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "x86")))]
    {
        true
    }
}

#[cfg(target_os = "windows")]
fn find_appx_package_root(prefix: &str) -> Option<PathBuf> {
    use winreg::RegKey;
    use winreg::enums::{HKEY_CURRENT_USER, KEY_READ};

    let hkcu = RegKey::predef(HKEY_CURRENT_USER);
    let repo = hkcu
        .open_subkey_with_flags(
            r"Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppModel\Repository\Packages",
            KEY_READ,
        )
        .ok()?;

    let mut matches: Vec<(Vec<u32>, PathBuf)> = Vec::new();
    for name in repo.enum_keys().flatten() {
        if !name.starts_with(prefix) || !appx_matches_target_arch(&name) {
            continue;
        }
        if let Ok(sub) = repo.open_subkey_with_flags(&name, KEY_READ)
            && let Ok(root) = sub.get_value::<String, _>("PackageRootFolder")
        {
            let path = PathBuf::from(root);
            if path.is_dir() {
                matches.push((parse_appx_version(&name), path));
            }
        }
    }
    matches.sort_by(|a, b| a.0.cmp(&b.0));
    matches.pop().map(|(_, p)| p)
}

#[cfg(target_os = "windows")]
fn find_onnxruntime_dll() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(custom);
        if p.is_file() {
            return Some(p);
        }
    }

    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let beside = dir.join("onnxruntime.dll");
        if beside.is_file() {
            return Some(beside);
        }
    }

    if let Some(winml_root) = find_appx_package_root("WindowsWorkload.WinMLShared.") {
        let dll = winml_root.join("onnxruntime.dll");
        if dll.is_file() {
            return Some(dll);
        }
    }

    let system_dll = PathBuf::from(r"C:\Windows\System32\onnxruntime.dll");
    if system_dll.is_file() {
        return Some(system_dll);
    }

    None
}

/// Returns the path to the resolved `onnxruntime.dll` if one can be found on this system.
pub fn onnxruntime_dll_path() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        find_onnxruntime_dll()
    }
    #[cfg(not(target_os = "windows"))]
    {
        None
    }
}

/// Returns the process-wide ONNX Runtime environment.
pub fn get_ort_env() -> Result<&'static Environment> {
    let res = ORT_ENV.get_or_init(|| {
        #[cfg(target_os = "windows")]
        let builder = match find_onnxruntime_dll() {
            Some(dll_path) => {
                tracing::info!(path = %dll_path.display(), "loading ONNX Runtime library");
                ort::init_from(&dll_path).map_err(|e| {
                    format!(
                        "failed to load ONNX Runtime from {}: {e}",
                        dll_path.display()
                    )
                })?
            }
            None => ort::init_from("onnxruntime.dll")
                .map_err(|e| format!("failed to load onnxruntime.dll from PATH: {e}"))?,
        };

        #[cfg(not(target_os = "windows"))]
        let builder = ort::init();

        builder
            .with_name("jarvis")
            .build()
            .map_err(|e| e.to_string())
    });

    match res {
        Ok(env) => Ok(env),
        Err(msg) => anyhow::bail!("failed to initialize ONNX Runtime environment: {msg}"),
    }
}

/// Returns true when an ONNX filename denotes an INT8/quantized graph.
pub(crate) fn is_quantized_int8_model(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| {
            let lower = name.to_ascii_lowercase();
            lower.ends_with("_quantized.onnx")
                || lower.ends_with(".quantized.onnx")
                || lower.ends_with("_int8.onnx")
                || lower.ends_with(".int8.onnx")
                || lower.ends_with("_uint8.onnx")
                || lower.ends_with(".uint8.onnx")
        })
}

/// Creates a CPU-only ONNX Runtime session that explicitly selects `CPUExecutionProvider`
/// with the per-session CPU arena allocator and memory-pattern hoarding disabled so
/// activation buffers are returned to Windows after every inference.
pub fn build_cpu_session(model_path: &Path, intra_threads: Option<usize>) -> Result<Session> {
    build_cpu_session_impl(model_path, intra_threads, false, false)
}

/// Creates a CPU session for tiny always-on streaming models (Silero VAD, openWakeWord, <2 MB)
/// with the CPU arena allocator and memory pattern enabled to eliminate per-frame OS heap
/// allocation and planning overhead with bounded RAM.
pub(crate) fn build_tiny_streaming_cpu_session(
    model_path: &Path,
    intra_threads: Option<usize>,
) -> Result<Session> {
    build_cpu_session_impl(model_path, intra_threads, true, true)
}

/// Creates a CPU session for Whisper's fixed-shape encoder with ONNX Runtime's memory
/// pattern enabled. Memory patterns let ORT reuse intra-run scratch buffers (measured
/// ~2x faster encoder inference) while keeping the persistent CPU arena disabled so
/// activation memory still returns to Windows after each transcription.
pub(crate) fn build_whisper_encoder_cpu_session(
    model_path: &Path,
    intra_threads: Option<usize>,
) -> Result<Session> {
    build_cpu_session_impl(model_path, intra_threads, true, false)
}

fn build_cpu_session_impl(
    model_path: &Path,
    intra_threads: Option<usize>,
    memory_pattern: bool,
    arena_allocator: bool,
) -> Result<Session> {
    let env = get_ort_env()?;
    let cpu_ep = ort::ep::CPU::default()
        .with_arena_allocator(arena_allocator)
        .build();
    let mut builder = Session::builder(env)
        .map_err(|e| anyhow::anyhow!("failed to create ORT session builder: {e}"))?
        .with_memory_pattern(memory_pattern)
        .map_err(|e| anyhow::anyhow!("failed to configure ORT memory pattern: {e}"))?
        .with_execution_providers([cpu_ep])
        .map_err(|e| anyhow::anyhow!("failed to configure ORT CPU execution provider: {e}"))?;
    if let Some(threads) = intra_threads {
        builder = builder
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!("failed to configure ORT threads: {e}"))?;
    }
    builder = builder
        .with_inter_threads(1)
        .map_err(|e| anyhow::anyhow!("failed to configure ORT inter threads: {e}"))?
        .with_parallel_execution(false)
        .map_err(|e| anyhow::anyhow!("failed to disable ORT parallel execution: {e}"))?;
    builder
        .commit_from_file(model_path)
        .map_err(|e| anyhow::anyhow!("failed to load {}: {e}", model_path.display()))
}

/// Attempts to create a DirectML GPU ONNX Runtime session with `MinimumPower` preference.
/// INT8 quantized graphs are rejected before session creation because ONNX Runtime 1.28's
/// DirectML optimizer access-violates on quantized Whisper graphs; callers fall back to CPU.
pub fn build_gpu_session(model_path: &Path) -> Result<(Session, ExecutionDevice)> {
    if is_quantized_int8_model(model_path) {
        anyhow::bail!(
            "DirectML GPU is disabled for INT8 quantized ONNX models ({})",
            model_path.display()
        );
    }

    #[cfg(target_os = "windows")]
    {
        let env = get_ort_env()?;
        let dml_ep = ort::ep::DirectML::default()
            .with_device_filter(ort::ep::directml::DeviceFilter::Gpu)
            .with_performance_preference(ort::ep::directml::PerformancePreference::MinimumPower)
            .build()
            .error_on_failure();
        let sess = Session::builder(env)
            .map_err(|e| anyhow::anyhow!("failed to create ORT session builder: {e}"))?
            .with_memory_pattern(false)
            .map_err(|e| anyhow::anyhow!("failed to configure ORT memory pattern: {e}"))?
            .with_inter_threads(1)
            .map_err(|e| anyhow::anyhow!("failed to configure ORT inter threads: {e}"))?
            .with_parallel_execution(false)
            .map_err(|e| anyhow::anyhow!("failed to disable ORT parallel execution: {e}"))?
            .with_execution_providers([dml_ep])
            .map_err(|e| anyhow::anyhow!("failed to configure DirectML execution provider: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| {
                anyhow::anyhow!(
                    "failed to load {} on DirectML GPU: {e}",
                    model_path.display()
                )
            })?;
        Ok((sess, ExecutionDevice::DirectMlGpu))
    }

    #[cfg(not(target_os = "windows"))]
    {
        anyhow::bail!("DirectML GPU execution is only available on Windows")
    }
}
