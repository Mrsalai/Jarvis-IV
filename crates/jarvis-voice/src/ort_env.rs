#![allow(
    dead_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unreachable
)]

use anyhow::{Context, Result};
use ort::environment::Environment;
use ort::session::Session;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionDevice {
    OpenVinoNpu,
    DirectMlGpu,
    Cpu,
}

impl ExecutionDevice {
    pub fn label(self) -> &'static str {
        match self {
            Self::OpenVinoNpu => "NPU (OpenVINO)",
            Self::DirectMlGpu => "GPU (DirectML)",
            Self::Cpu => "CPU (ONNX Runtime)",
        }
    }
}

static ORT_ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();
static OPENVINO_PLUGIN_REGISTERED: OnceLock<bool> = OnceLock::new();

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

    let mut matches: Vec<(String, PathBuf)> = Vec::new();
    for name in repo.enum_keys().flatten() {
        if !name.starts_with(prefix) {
            continue;
        }
        if let Ok(sub) = repo.open_subkey_with_flags(&name, KEY_READ)
            && let Ok(root) = sub.get_value::<String, _>("PackageRootFolder")
        {
            let path = PathBuf::from(root);
            if path.is_dir() {
                matches.push((name, path));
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

#[cfg(target_os = "windows")]
fn find_openvino_plugin_dll() -> Option<PathBuf> {
    let root = find_appx_package_root("WindowsWorkload.EP.Intel.OpenVINO.")?;
    let plugin = root
        .join("ExecutionProvider")
        .join("onnxruntime_providers_openvino_plugin.dll");
    plugin.is_file().then_some(plugin)
}

/// Returns the process-wide ONNX Runtime environment.
///
/// The OpenVINO NPU plugin is registered lazily in `build_accelerated_session` so that
/// CPU-only sessions created before Whisper (such as Silero VAD and openWakeWord) are
/// not affected by WinML's automatic EP selection.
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
            .with_name("jarvis-antigravity")
            .build()
            .map_err(|e| e.to_string())
    });

    match res {
        Ok(env) => Ok(env),
        Err(msg) => anyhow::bail!("failed to initialize ONNX Runtime environment: {msg}"),
    }
}

/// Registers the Windows ML OpenVINO execution-provider plugin once so its NPU/GPU/CPU
/// devices appear in `Environment::devices()` for explicit device selection.
pub fn ensure_openvino_plugin_registered(env: &Environment) -> bool {
    *OPENVINO_PLUGIN_REGISTERED.get_or_init(|| {
        #[cfg(target_os = "windows")]
        if let Some(plugin_path) = find_openvino_plugin_dll() {
            match env.register_ep_library("OpenVINOExecutionProvider", &plugin_path) {
                Ok(()) => {
                    tracing::info!(
                        path = %plugin_path.display(),
                        "registered Intel OpenVINO NPU execution provider plugin"
                    );
                    return true;
                }
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        path = %plugin_path.display(),
                        "failed to register OpenVINO execution provider plugin"
                    );
                }
            }
        }
        false
    })
}

/// Creates an ONNX Runtime session explicitly bound to the Intel OpenVINO NPU device.
pub fn build_openvino_npu_session(
    model_path: &Path,
    dim_overrides: &[(&str, i64)],
) -> Result<(Session, ExecutionDevice)> {
    use ort::memory::DeviceType;

    let env = get_ort_env()?;
    let _ = ensure_openvino_plugin_registered(env);
    let npu_available = env.devices().any(|device| {
        device.ep().ok() == Some("OpenVINOExecutionProvider")
            && device.hardware_device().ty() == DeviceType::NPU
    });
    if !npu_available {
        anyhow::bail!(
            "Intel OpenVINO NPU device is not available (is the Intel NPU driver and Windows ML OpenVINO EP installed?)"
        );
    }

    // Cache compiled NPU blobs beside the portable install so restarts skip the
    // one-time OpenVINO/VPU compilation (otherwise model load takes ~30s).
    // This plugin EP ignores the legacy `cache_dir` option; properties must be
    // passed through the `load_config` JSON map.
    let cache_dir = crate::config::openvino_cache_dir();
    let ep_options = match std::fs::create_dir_all(&cache_dir) {
        Ok(()) => {
            let load_config = serde_json::json!({
                "NPU": { "CACHE_DIR": cache_dir.to_string_lossy() }
            })
            .to_string();
            vec![(
                "OpenVINOExecutionProvider.load_config".to_string(),
                load_config,
            )]
        }
        Err(err) => {
            tracing::warn!(
                error = %err,
                dir = %cache_dir.display(),
                "could not create OpenVINO cache directory; NPU load will not be cached"
            );
            Vec::new()
        }
    };

    let mut builder = Session::builder(env)
        .map_err(|e| anyhow::anyhow!("failed to create ORT session builder: {e}"))?
        .with_devices(
            env.devices().filter(|device| {
                device.ep().ok() == Some("OpenVINOExecutionProvider")
                    && device.hardware_device().ty() == DeviceType::NPU
            }),
            Some(&ep_options),
        )
        .map_err(|e| anyhow::anyhow!("failed to bind OpenVINO NPU device: {e}"))?;
    for &(name, val) in dim_overrides {
        builder = builder
            .with_dimension_override(name, val)
            .map_err(|e| anyhow::anyhow!("failed to override dimension {name}={val}: {e}"))?;
    }
    let session = builder
        .commit_from_file(model_path)
        .map_err(|e| anyhow::anyhow!("failed to load {} on OpenVINO NPU: {e}", model_path.display()))?;
    Ok((session, ExecutionDevice::OpenVinoNpu))
}

/// Creates a CPU-only ONNX Runtime session that explicitly selects `CPUExecutionProvider`
/// via `with_devices` so models with dynamic control-flow ops (such as openWakeWord's `If-13`,
/// Silero VAD, or Kokoro TTS) are never intercepted by the registered OpenVINO NPU plugin.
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
    builder
        .commit_from_file(model_path)
        .map_err(|e| anyhow::anyhow!("failed to load {}: {e}", model_path.display()))
}

/// Creates an ONNX Runtime session preferring DirectML GPU with `MinimumPower`
/// preference (FP32-accurate), falling back to CPU if DirectML is unavailable.
/// Used when GPU is selected or when NPU is unavailable in Auto mode.
pub fn build_gpu_session(
    model_path: &Path,
    dim_overrides: &[(&str, i64)],
) -> Result<(Session, ExecutionDevice)> {
    let env = get_ort_env()?;

    #[cfg(target_os = "windows")]
    {
        let dml_ep = ort::ep::DirectML::default()
            .with_device_filter(ort::ep::directml::DeviceFilter::Gpu)
            .with_performance_preference(ort::ep::directml::PerformancePreference::MinimumPower)
            .build()
            .error_on_failure();

        let dml_res: Result<Session> = (|| {
            let mut builder = Session::builder(env)
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .with_execution_providers([dml_ep])
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            for &(name, val) in dim_overrides {
                builder = builder
                    .with_dimension_override(name, val)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            let sess = builder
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

    let sess = build_cpu_session(model_path, None)
        .with_context(|| format!("failed to load ONNX model {}", model_path.display()))?;
    Ok((sess, ExecutionDevice::Cpu))
}
