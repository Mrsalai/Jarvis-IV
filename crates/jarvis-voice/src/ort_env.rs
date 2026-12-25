use anyhow::{Context, Result};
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

/// Creates a CPU-only ONNX Runtime session that explicitly selects `CPUExecutionProvider`
/// for portable, predictable memory usage across Windows PCs.
pub fn build_cpu_session(model_path: &Path, intra_threads: Option<usize>) -> Result<Session> {
    use ort::session::builder::AutoDevicePolicy;
    let env = get_ort_env()?;
    let cpu_devices: Vec<_> = env
        .devices()
        .filter(|d| d.ep().ok() == Some("CPUExecutionProvider"))
        .collect();
    let mut builder = Session::builder(env)
        .map_err(|e| anyhow::anyhow!("failed to create ORT session builder: {e}"))?;
    builder = if !cpu_devices.is_empty() {
        builder
            .with_devices(cpu_devices, None)
            .map_err(|e| anyhow::anyhow!("failed to bind ORT CPUExecutionProvider device: {e}"))?
    } else {
        builder
            .with_auto_device(AutoDevicePolicy::Default)
            .map_err(|e| anyhow::anyhow!("failed to configure ORT auto device policy: {e}"))?
            .with_execution_providers([ort::ep::CPU::default().build()])
            .map_err(|e| anyhow::anyhow!("failed to configure ORT CPU execution provider: {e}"))?
    };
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

/// Creates an ONNX Runtime session preferring DirectML GPU with `MinimumPower`
/// preference (FP32-accurate), falling back to CPU if DirectML is unavailable.
pub fn build_gpu_session(model_path: &Path) -> Result<(Session, ExecutionDevice)> {
    let env = get_ort_env()?;

    #[cfg(target_os = "windows")]
    {
        let dml_ep = ort::ep::DirectML::default()
            .with_device_filter(ort::ep::directml::DeviceFilter::Gpu)
            .with_performance_preference(ort::ep::directml::PerformancePreference::MinimumPower)
            .build()
            .error_on_failure();

        let dml_res: Result<Session> = (|| {
            let sess = Session::builder(env)
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .with_inter_threads(1)
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .with_parallel_execution(false)
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .with_execution_providers([dml_ep])
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .commit_from_file(model_path)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            Ok(sess)
        })();

        match dml_res {
            Ok(sess) => return Ok((sess, ExecutionDevice::DirectMlGpu)),
            Err(err) => {
                tracing::warn!(
                    model = %model_path.display(),
                    error = %err,
                    "DirectML GPU session creation failed, falling back to CPU"
                );
            }
        }
    }

    let fallback_threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 4))
        .unwrap_or(2);
    let sess = build_cpu_session(model_path, Some(fallback_threads))
        .with_context(|| format!("failed to load ONNX model {}", model_path.display()))?;
    Ok((sess, ExecutionDevice::Cpu))
}
