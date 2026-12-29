//! Subscribes to Windows Core Audio endpoint notifications so the orchestrator can hot-swap
//! microphone/output devices when the default device changes or hardware is added/removed.

use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioDeviceChangeKind {
    DefaultInput,
    DefaultOutput,
    EndpointChanged,
}

pub struct AudioDeviceWatcher {
    stop: Arc<(Mutex<bool>, Condvar)>,
    join: Option<JoinHandle<()>>,
}

impl AudioDeviceWatcher {
    /// Starts the watcher thread. Returns `None` if the thread cannot be spawned.
    pub fn start(callback: impl Fn(AudioDeviceChangeKind) + Send + Sync + 'static) -> Option<Self> {
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let stop_thread = Arc::clone(&stop);
        let callback = Arc::new(callback);
        let join = std::thread::Builder::new()
            .name("jarvis-audio-watch".to_string())
            .spawn(move || {
                #[cfg(windows)]
                {
                    if let Err(err) = run_windows_watcher(callback, Arc::clone(&stop_thread)) {
                        tracing::warn!(
                            error = %err,
                            "audio device notification watcher unavailable; using polling fallback"
                        );
                    }
                }
                #[cfg(not(windows))]
                {
                    let _ = (callback, &stop_thread);
                }
            })
            .ok()?;
        Some(Self {
            stop,
            join: Some(join),
        })
    }

    pub fn stop(&mut self) {
        if let Ok(mut guard) = self.stop.0.lock() {
            *guard = true;
            self.stop.1.notify_all();
        }
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Drop for AudioDeviceWatcher {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(windows)]
fn run_windows_watcher(
    callback: Arc<dyn Fn(AudioDeviceChangeKind) + Send + Sync>,
    stop: Arc<(Mutex<bool>, Condvar)>,
) -> anyhow::Result<()> {
    use wasapi::{DeviceEnumerator, DeviceEventCallbacks, Direction, deinitialize, initialize_mta};

    initialize_mta()
        .ok()
        .map_err(|e| anyhow::anyhow!("failed to initialize COM MTA: {e:?}"))?;

    let result = (|| -> anyhow::Result<()> {
        let enumerator = DeviceEnumerator::new()
            .map_err(|e| anyhow::anyhow!("failed to create audio device enumerator: {e:?}"))?;

        let mut callbacks = DeviceEventCallbacks::new();
        let cb_default = Arc::clone(&callback);
        callbacks.set_default_device_callback(move |direction, role, _id| {
            if !matches!(role, wasapi::Role::Console | wasapi::Role::Multimedia) {
                return;
            }
            let kind = match direction {
                Direction::Capture => AudioDeviceChangeKind::DefaultInput,
                Direction::Render => AudioDeviceChangeKind::DefaultOutput,
            };
            cb_default(kind);
        });
        let cb_added = Arc::clone(&callback);
        callbacks.set_device_added_callback(move |_id: String| {
            cb_added(AudioDeviceChangeKind::EndpointChanged)
        });
        let cb_removed = Arc::clone(&callback);
        callbacks.set_device_removed_callback(move |_id: String| {
            cb_removed(AudioDeviceChangeKind::EndpointChanged)
        });
        callbacks.set_device_state_callback(move |_id, _state| {
            callback(AudioDeviceChangeKind::EndpointChanged)
        });
        let _registration = enumerator
            .register_notification_callback(callbacks)
            .map_err(|e| {
                anyhow::anyhow!("failed to register audio device notifications: {e:?}")
            })?;

        tracing::info!("subscribed to Windows audio endpoint notifications");
        let (lock, cvar) = &*stop;
        if let Ok(mut stopped) = lock.lock() {
            while !*stopped {
                match cvar.wait(stopped) {
                    Ok(next) => stopped = next,
                    Err(_) => break,
                }
            }
        }
        Ok(())
    })();

    unsafe {
        deinitialize();
    }
    result
}
