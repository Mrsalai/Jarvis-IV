use crate::audio::{TARGET_SAMPLE_RATE, rms_level, store_f32_atomic};
use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use tokio::sync::mpsc;

/// Capacity of the microphone-to-orchestrator channel. Large enough to absorb scheduling
/// jitter without dropping 16 kHz PCM frames while still keeping memory bounded.
pub const AUDIO_CHANNEL_DEPTH: usize = 256;

/// Returns true when a CPAL stream error means the capture stream must be rebuilt.
///
/// `Xrun` (WASAPI data-discontinuity flag) and `RealtimeDenied` are transient: the stream
/// keeps delivering audio. `DeviceChanged` requires rebuilding to pick up the new endpoint.
pub fn stream_error_requires_recovery(kind: cpal::ErrorKind) -> bool {
    !matches!(
        kind,
        cpal::ErrorKind::Xrun | cpal::ErrorKind::RealtimeDenied
    )
}

/// 2nd-order Butterworth low-pass biquad filter (anti-aliasing before downsampling).
struct BiquadLowPass {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl BiquadLowPass {
    fn butterworth(sample_rate: f64, cutoff_hz: f64) -> Self {
        let fc = cutoff_hz.clamp(20.0, sample_rate * 0.49);
        let w0 = std::f64::consts::TAU * fc / sample_rate;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let q = std::f64::consts::FRAC_1_SQRT_2;
        let alpha = sin_w0 / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: (((1.0 - cos_w0) * 0.5) / a0) as f32,
            b1: ((1.0 - cos_w0) / a0) as f32,
            b2: (((1.0 - cos_w0) * 0.5) / a0) as f32,
            a1: ((-2.0 * cos_w0) / a0) as f32,
            a2: ((1.0 - alpha) / a0) as f32,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        if !x.is_finite() {
            self.z1 = 0.0;
            self.z2 = 0.0;
            return 0.0;
        }
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        if !y.is_finite() || !self.z1.is_finite() || !self.z2.is_finite() {
            self.z1 = 0.0;
            self.z2 = 0.0;
            return 0.0;
        }
        y
    }
}

/// 1-pole DC-blocking high-pass filter (~65 Hz cutoff) removing mic DC offset and sub-bass rumble.
struct DcBlocker {
    r: f32,
    prev_x: f32,
    prev_y: f32,
    initialized: bool,
}

impl DcBlocker {
    fn new(sample_rate: f64, cutoff_hz: f64) -> Self {
        let r = (1.0 - std::f64::consts::TAU * cutoff_hz / sample_rate.max(1.0)).clamp(0.90, 0.999);
        Self {
            r: r as f32,
            prev_x: 0.0,
            prev_y: 0.0,
            initialized: false,
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        if !x.is_finite() {
            self.prev_x = 0.0;
            self.prev_y = 0.0;
            self.initialized = false;
            return 0.0;
        }
        if !self.initialized {
            self.prev_x = x;
            self.prev_y = 0.0;
            self.initialized = true;
            return 0.0;
        }
        let y = self.r * (self.prev_y + x - self.prev_x);
        if !y.is_finite() {
            self.prev_x = 0.0;
            self.prev_y = 0.0;
            self.initialized = false;
            return 0.0;
        }
        self.prev_x = x;
        self.prev_y = y;
        y
    }
}

/// Stateful streaming anti-aliased linear resampler converting mono `f32` audio from any
/// input sample rate to `TARGET_SAMPLE_RATE` (16 kHz).
pub struct LinearResampler {
    ratio: f64,
    pos: f64,
    prev: f32,
    has_prev: bool,
    dc_blocker: DcBlocker,
    low_pass: Option<[BiquadLowPass; 2]>,
    filtered_buf: Vec<f32>,
}

impl LinearResampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        let ratio = if out_rate == 0 {
            1.0
        } else {
            in_rate as f64 / out_rate as f64
        };
        let low_pass = if in_rate > out_rate && out_rate > 0 {
            let cutoff = 0.45 * out_rate as f64;
            Some([
                BiquadLowPass::butterworth(in_rate as f64, cutoff),
                BiquadLowPass::butterworth(in_rate as f64, cutoff),
            ])
        } else {
            None
        };
        Self {
            ratio,
            pos: 0.0,
            prev: 0.0,
            has_prev: false,
            dc_blocker: DcBlocker::new(in_rate as f64, 65.0),
            low_pass,
            filtered_buf: Vec::new(),
        }
    }

    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if input.is_empty() {
            return;
        }
        self.filtered_buf.clear();
        self.filtered_buf.reserve(input.len());
        if let Some([lp0, lp1]) = self.low_pass.as_mut() {
            for &s in input {
                let d = self.dc_blocker.process(s);
                let y = lp0.process(d);
                self.filtered_buf.push(lp1.process(y));
            }
        } else {
            for &s in input {
                self.filtered_buf.push(self.dc_blocker.process(s));
            }
        }
        let samples = &self.filtered_buf;

        if (self.ratio - 1.0).abs() < 1e-6 {
            out.extend_from_slice(samples);
            self.prev = *samples.last().unwrap_or(&0.0);
            self.has_prev = true;
            return;
        }

        let len = samples.len() as f64;
        if !self.has_prev {
            self.prev = samples.first().copied().unwrap_or(0.0);
            self.has_prev = true;
        }

        while self.pos < len {
            let idx = self.pos.floor() as isize;
            let frac = (self.pos - idx as f64) as f32;

            let s0 = if idx < 0 {
                self.prev
            } else {
                samples.get(idx as usize).copied().unwrap_or(self.prev)
            };
            let next_idx = idx + 1;
            let s1 = if next_idx >= 0
                && let Some(&sample) = samples.get(next_idx as usize)
            {
                sample
            } else {
                break;
            };

            out.push(s0 + (s1 - s0) * frac);
            self.pos += self.ratio;
        }

        self.pos -= len;
        self.prev = *samples.last().unwrap_or(&self.prev);
    }
}

pub struct AudioCapture {
    _stream: Stream,
    error_flag: Arc<AtomicBool>,
}

impl AudioCapture {
    /// True when cpal reported a stream error since the stream was opened.
    pub fn had_error(&self) -> bool {
        self.error_flag.load(Ordering::Acquire)
    }
}

pub fn list_input_devices() -> Vec<String> {
    let host = cpal::default_host();
    let mut names = Vec::new();
    if let Ok(devices) = host.input_devices() {
        for dev in devices {
            if let Ok(desc) = dev.description() {
                let name = desc.name().trim().to_string();
                if !name.is_empty() && !names.contains(&name) {
                    names.push(name);
                }
            }
        }
    }
    names.sort();
    names
}

impl AudioCapture {
    pub fn start(
        preferred_device: Option<&str>,
        tx: mpsc::Sender<Vec<f32>>,
        recycle_rx: crossbeam_channel::Receiver<Vec<f32>>,
        muted: Arc<AtomicBool>,
        input_level: Arc<AtomicU32>,
    ) -> Result<(Self, String)> {
        let host = cpal::default_host();
        let wanted = preferred_device.map(str::trim).filter(|s| !s.is_empty());
        let selected = wanted.and_then(|name| {
            let needle = name.to_ascii_lowercase();
            let devices: Vec<_> = host.input_devices().ok()?.collect();
            devices
                .iter()
                .find(|d| {
                    d.description()
                        .ok()
                        .is_some_and(|desc| desc.name().eq_ignore_ascii_case(name))
                })
                .or_else(|| {
                    devices.iter().find(|d| {
                        d.description()
                            .ok()
                            .is_some_and(|desc| desc.name().to_ascii_lowercase().contains(&needle))
                    })
                })
                .cloned()
        });
        let device = match selected {
            Some(d) => d,
            None => {
                if let Some(name) = wanted {
                    tracing::warn!(requested = %name, "preferred microphone not found; using default");
                }
                host.default_input_device()
                    .context("no default microphone input device found")?
            }
        };
        let device_name = device
            .description()
            .map(|d| d.name().to_string())
            .unwrap_or_else(|_| "Default Microphone".to_string());

        let supported = device
            .default_input_config()
            .context("failed to query default microphone configuration")?;
        let sample_format = supported.sample_format();
        let config: StreamConfig = supported.into();
        let in_rate = config.sample_rate;
        let channels = config.channels.max(1) as usize;

        tracing::info!(
            device = %device_name,
            sample_rate = in_rate,
            channels = channels,
            format = ?sample_format,
            "starting microphone capture"
        );

        let error_flag = Arc::new(AtomicBool::new(false));
        let error_flag_cb = Arc::clone(&error_flag);
        let err_fn = move |err: cpal::Error| {
            if stream_error_requires_recovery(err.kind()) {
                error_flag_cb.store(true, Ordering::Release);
                tracing::warn!(
                    error = %err,
                    kind = ?err.kind(),
                    "microphone stream error; scheduling capture recovery"
                );
            } else {
                tracing::debug!(
                    error = %err,
                    kind = ?err.kind(),
                    "non-fatal microphone stream warning; keeping stream alive"
                );
            }
        };

        let stream = match sample_format {
            SampleFormat::F32 => build_stream::<f32>(
                &device,
                &config,
                channels,
                in_rate,
                |s| if s.is_finite() { s } else { 0.0 },
                tx,
                recycle_rx,
                muted,
                input_level,
                err_fn,
            )?,
            SampleFormat::I16 => build_stream::<i16>(
                &device,
                &config,
                channels,
                in_rate,
                |s| s as f32 / 32_768.0,
                tx,
                recycle_rx,
                muted,
                input_level,
                err_fn,
            )?,
            SampleFormat::U16 => build_stream::<u16>(
                &device,
                &config,
                channels,
                in_rate,
                |s| (s as f32 - 32768.0) / 32768.0,
                tx,
                recycle_rx,
                muted,
                input_level,
                err_fn,
            )?,
            SampleFormat::I32 => build_stream::<i32>(
                &device,
                &config,
                channels,
                in_rate,
                |s| (s as f64 / 2_147_483_648.0) as f32,
                tx,
                recycle_rx,
                muted,
                input_level,
                err_fn,
            )?,
            SampleFormat::U8 => build_stream::<u8>(
                &device,
                &config,
                channels,
                in_rate,
                |s| (s as f32 - 128.0) / 128.0,
                tx,
                recycle_rx,
                muted,
                input_level,
                err_fn,
            )?,
            other => anyhow::bail!("unsupported microphone sample format: {other:?}"),
        };

        stream
            .play()
            .context("failed to start microphone input stream")?;

        Ok((
            Self {
                _stream: stream,
                error_flag,
            },
            device_name,
        ))
    }
}

fn build_stream<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    channels: usize,
    in_rate: u32,
    to_f32: impl Fn(T) -> f32 + Send + 'static,
    tx: mpsc::Sender<Vec<f32>>,
    recycle_rx: crossbeam_channel::Receiver<Vec<f32>>,
    muted: Arc<AtomicBool>,
    input_level: Arc<AtomicU32>,
    err_fn: impl FnMut(cpal::Error) + Send + 'static,
) -> Result<Stream>
where
    T: cpal::SizedSample + Send + 'static,
{
    let mut resampler = LinearResampler::new(in_rate, TARGET_SAMPLE_RATE);
    let mut mono = Vec::with_capacity(2048);
    let mut resampled = Vec::with_capacity(1024);
    let mut smooth_level = 0.0f32;
    let mut ch0_weight = 0.5f32;

    device
        .build_input_stream(
            *config,
            move |data: &[T], _| {
                if muted.load(Ordering::Relaxed) {
                    smooth_level *= 0.7;
                    store_f32_atomic(&input_level, smooth_level);
                    return;
                }

                mono.clear();
                let active_ch = channels.clamp(1, 2);
                if active_ch == 2 {
                    let mut ch0_sq = 0.0f64;
                    let mut ch1_sq = 0.0f64;
                    for frame in data.chunks(channels) {
                        if let (Some(&f0), Some(&f1)) = (frame.first(), frame.get(1)) {
                            let s0 = f64::from(to_f32(f0));
                            let s1 = f64::from(to_f32(f1));
                            ch0_sq += s0 * s0;
                            ch1_sq += s1 * s1;
                        }
                    }
                    let target_w = if ch0_sq > ch1_sq * 4.0 && ch0_sq > 1e-8 {
                        1.0
                    } else if ch1_sq > ch0_sq * 4.0 && ch1_sq > 1e-8 {
                        0.0
                    } else {
                        0.5
                    };
                    // Exponentially smooth stereo channel balance so single-channel mics
                    // never suffer instantaneous 3-6 dB gain clicks on speech onset.
                    ch0_weight = ch0_weight * 0.85 + target_w * 0.15;
                    let ch1_weight = 1.0 - ch0_weight;
                    for frame in data.chunks(channels) {
                        if let (Some(&f0), Some(&f1)) = (frame.first(), frame.get(1)) {
                            mono.push(to_f32(f0) * ch0_weight + to_f32(f1) * ch1_weight);
                        } else if let Some(&f0) = frame.first() {
                            mono.push(to_f32(f0));
                        }
                    }
                } else {
                    for frame in data.chunks(channels) {
                        if let Some(&s) = frame.first() {
                            mono.push(to_f32(s));
                        }
                    }
                }

                let level = rms_level(&mono);
                smooth_level = smooth_level * 0.65 + level * 0.35;
                store_f32_atomic(&input_level, (smooth_level * 4.0).clamp(0.0, 1.0));

                resampled.clear();
                resampler.process(&mono, &mut resampled);
                if !resampled.is_empty() {
                    if let Ok(mut buf) = recycle_rx.try_recv() {
                        buf.clear();
                        buf.extend_from_slice(&resampled);
                        let _ = tx.try_send(buf);
                    } else if tx.capacity() > 0 {
                        let _ = tx.try_send(resampled.clone());
                    }
                }
            },
            err_fn,
            None,
        )
        .context("failed to build microphone input stream")
}
