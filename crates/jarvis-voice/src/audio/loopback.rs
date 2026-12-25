#![allow(
    dead_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unreachable
)]

//! System audio (speaker) loopback capture via WASAPI on Windows.
//!
//! The WASAPI wrapper is deliberately thin: PCM decoding, channel downmixing, resampling,
//! silence trimming and peak computation are pure helpers covered by unit tests.

use crate::audio::TARGET_SAMPLE_RATE;
use anyhow::Result;
use std::time::Duration;

/// Peak amplitude below which captured system audio is treated as silent.
pub const SILENCE_THRESHOLD: f32 = 0.003;

/// Error text returned by [`capture_system_audio`] when nothing audible was playing.
pub const SILENT_CAPTURE_ERROR: &str =
    "system audio capture was silent (nothing was playing)";

/// Captured system audio, converted to mono 16 kHz after trimming leading/trailing silence.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopbackCapture {
    pub pcm_16k: Vec<f32>,
    pub seconds: f32,
    pub peak: f32,
}

/// Raw sample layouts that can appear in a WASAPI shared-mode mix format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleFormat {
    F32,
    F64,
    I16,
    /// 24-bit signed samples stored in a 32-bit container.
    I24In32,
    I32,
    U8,
}

impl SampleFormat {
    pub fn bytes_per_sample(self) -> usize {
        match self {
            SampleFormat::F32 => 4,
            SampleFormat::F64 => 8,
            SampleFormat::I16 => 2,
            SampleFormat::I24In32 => 4,
            SampleFormat::I32 => 4,
            SampleFormat::U8 => 1,
        }
    }
}

/// Resolves a pure sample format from the WAVEFORMATEXTENSIBLE fields.
pub fn sample_format_from_parts(
    is_float: bool,
    store_bits: u16,
    valid_bits: u16,
) -> Option<SampleFormat> {
    let valid = if valid_bits == 0 { store_bits } else { valid_bits };
    match (is_float, store_bits, valid) {
        (true, 32, _) => Some(SampleFormat::F32),
        (true, 64, _) => Some(SampleFormat::F64),
        (false, 8, _) => Some(SampleFormat::U8),
        (false, 16, 16) => Some(SampleFormat::I16),
        (false, 32, 24) => Some(SampleFormat::I24In32),
        (false, 32, 32) => Some(SampleFormat::I32),
        _ => None,
    }
}

/// Converts one little-endian sample of the given format to a normalized `f32` in [-1, 1].
pub fn decode_sample(format: SampleFormat, bytes: &[u8]) -> Option<f32> {
    let need = format.bytes_per_sample();
    if bytes.len() < need {
        return None;
    }
    match format {
        SampleFormat::F32 => {
            let arr: [u8; 4] = bytes[..4].try_into().ok()?;
            Some(f32::from_le_bytes(arr))
        }
        SampleFormat::F64 => {
            let arr: [u8; 8] = bytes[..8].try_into().ok()?;
            Some(f64::from_le_bytes(arr) as f32)
        }
        SampleFormat::I16 => {
            let arr: [u8; 2] = bytes[..2].try_into().ok()?;
            Some(i16::from_le_bytes(arr) as f32 / 32_768.0)
        }
        SampleFormat::I24In32 => {
            // WAVEFORMATEXTENSIBLE valid bits are left-aligned in the container, so a
            // 24-in-32 sample has the same scaling as a full-scale i32.
            let arr: [u8; 4] = bytes[..4].try_into().ok()?;
            let raw = i32::from_le_bytes(arr);
            Some(raw as f32 / 2_147_483_648.0)
        }
        SampleFormat::I32 => {
            let arr: [u8; 4] = bytes[..4].try_into().ok()?;
            Some(i32::from_le_bytes(arr) as f32 / 2_147_483_648.0)
        }
        SampleFormat::U8 => Some((bytes[0] as f32 - 128.0) / 128.0),
    }
}

/// Averages one frame's channels into mono.
pub fn average_channels(channels: &[f32]) -> f32 {
    if channels.is_empty() {
        return 0.0;
    }
    channels.iter().sum::<f32>() / channels.len() as f32
}

/// Decodes interleaved PCM bytes into mono `f32` samples appended to `out`.
pub fn downmix_frames_mono_into(
    bytes: &[u8],
    format: SampleFormat,
    channels: usize,
    out: &mut Vec<f32>,
) {
    if channels == 0 {
        return;
    }
    let bps = format.bytes_per_sample();
    let frame_bytes = bps * channels;
    if frame_bytes == 0 || bytes.len() < frame_bytes {
        return;
    }
    let frames = bytes.len() / frame_bytes;
    out.reserve(frames);
    let mut frame = [0.0f32; 32];
    for frame_bytes_slice in bytes.chunks_exact(frame_bytes) {
        if channels <= frame.len() {
            for (ch, raw) in frame_bytes_slice.chunks_exact(bps).enumerate() {
                frame[ch] = decode_sample(format, raw).unwrap_or(0.0);
            }
            out.push(average_channels(&frame[..channels]));
        } else {
            let mut sum = 0.0f32;
            for raw in frame_bytes_slice.chunks_exact(bps) {
                sum += decode_sample(format, raw).unwrap_or(0.0);
            }
            out.push(sum / channels as f32);
        }
    }
}

/// Decodes interleaved PCM bytes into mono `f32` samples by averaging channels per frame.
pub fn downmix_frames_mono(bytes: &[u8], format: SampleFormat, channels: usize) -> Vec<f32> {
    let mut out = Vec::new();
    downmix_frames_mono_into(bytes, format, channels, &mut out);
    out
}

/// Resamples mono `f32` audio from `sample_rate` to the assistant's 16 kHz STT rate.
pub fn resample_to_16k(mono: &[f32], sample_rate: u32) -> Vec<f32> {
    if mono.is_empty() || sample_rate == 0 {
        return Vec::new();
    }
    if sample_rate == TARGET_SAMPLE_RATE {
        return mono.to_vec();
    }
    let mut resampler = crate::audio::capture::LinearResampler::new(sample_rate, TARGET_SAMPLE_RATE);
    let mut out = Vec::with_capacity(
        ((mono.len() as u64 * TARGET_SAMPLE_RATE as u64) / sample_rate as u64) as usize + 16,
    );
    resampler.process(mono, &mut out);
    out
}

/// Returns the slice without leading/trailing samples whose magnitude is at or below
/// `threshold`.
pub fn trim_near_silence(samples: &[f32], threshold: f32) -> &[f32] {
    let threshold = threshold.abs();
    let Some(first) = samples.iter().position(|s| s.abs() > threshold) else {
        return &[];
    };
    let last = samples
        .iter()
        .rposition(|s| s.abs() > threshold)
        .unwrap_or(first);
    &samples[first..=last]
}

/// Maximum absolute sample amplitude.
pub fn peak_amplitude(samples: &[f32]) -> f32 {
    samples
        .iter()
        .map(|s| s.abs())
        .fold(0.0f32, f32::max)
}

/// True when the buffer has no audible content above `threshold`.
pub fn is_silent(samples: &[f32], threshold: f32) -> bool {
    samples.is_empty() || peak_amplitude(samples) <= threshold.abs()
}

/// Converts raw captured mono `f32` audio at `sample_rate` into a trimmed 16 kHz capture.
/// Returns the silence error when the buffer contains no audible content.
pub fn build_capture(mono: &[f32], sample_rate: u32) -> Result<LoopbackCapture> {
    if mono.is_empty() {
        anyhow::bail!("{SILENT_CAPTURE_ERROR}");
    }
    let mono_16k = resample_to_16k(mono, sample_rate);
    if is_silent(&mono_16k, SILENCE_THRESHOLD) {
        anyhow::bail!("{SILENT_CAPTURE_ERROR}");
    }
    let trimmed = trim_near_silence(&mono_16k, SILENCE_THRESHOLD);
    let peak = peak_amplitude(trimmed);
    let seconds = trimmed.len() as f32 / TARGET_SAMPLE_RATE as f32;
    Ok(LoopbackCapture {
        pcm_16k: trimmed.to_vec(),
        seconds,
        peak,
    })
}

/// Captures playing system audio (the default playback device's loopback stream) for
/// `duration`, returning mono 16 kHz PCM trimmed of leading/trailing near-silence.
#[cfg(windows)]
#[allow(dead_code)] // Public capture API; the orchestrator uses the cancellable variant.
pub fn capture_system_audio(duration: Duration) -> Result<LoopbackCapture> {
    capture_system_audio_with_cancel(duration, None)
}

/// Cancellable variant used by the orchestrator: setting `cancel` makes the capture stop
/// promptly and return an error.
#[cfg(windows)]
pub fn capture_system_audio_cancellable(
    duration: Duration,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Result<LoopbackCapture> {
    capture_system_audio_with_cancel(duration, Some(cancel))
}

#[cfg(windows)]
fn capture_system_audio_with_cancel(
    duration: Duration,
    cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
) -> Result<LoopbackCapture> {
    std::thread::Builder::new()
        .name("jarvis-loopback".to_string())
        .spawn(move || capture_system_audio_on_thread(duration, cancel))
        .map_err(|e| anyhow::anyhow!("failed to spawn loopback capture thread: {e}"))?
        .join()
        .map_err(|_| anyhow::anyhow!("loopback capture thread panicked"))?
}

#[cfg(windows)]
fn capture_system_audio_on_thread(
    duration: Duration,
    cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
) -> Result<LoopbackCapture> {
    use anyhow::{anyhow, bail};
    use wasapi::{
        Direction, DeviceEnumerator, SampleType, StreamMode, deinitialize, initialize_mta,
    };

    if duration.is_zero() {
        bail!("system audio capture duration must be greater than zero");
    }

    let init = initialize_mta();
    if let Err(err) = init.ok() {
        bail!("COM initialization failed for audio capture: {err}");
    }

    let result = (|| -> Result<LoopbackCapture> {
        let enumerator = DeviceEnumerator::new()
            .map_err(|e| anyhow!("failed to enumerate audio devices: {e}"))?;
        let device = enumerator
            .get_default_device(Direction::Render)
            .map_err(|e| anyhow!("no default audio render device for loopback capture: {e}"))?;
        let mut audio_client = device
            .get_iaudioclient()
            .map_err(|e| anyhow!("failed to open audio render client: {e}"))?;
        let format = audio_client
            .get_mixformat()
            .map_err(|e| anyhow!("failed to query output mix format: {e}"))?;

        let sample_type = format
            .get_subformat()
            .map_err(|e| anyhow!("unsupported output mix subformat: {e}"))?;
        let is_float = matches!(sample_type, SampleType::Float);
        let store_bits = format.get_bitspersample();
        let valid_bits = format.get_validbitspersample();
        let sample_format = sample_format_from_parts(is_float, store_bits, valid_bits)
            .ok_or_else(|| {
                anyhow!(
                    "unsupported output mix format: {sample_type} {valid_bits}/{store_bits} bit"
                )
            })?;
        let channels = format.get_nchannels() as usize;
        if channels == 0 {
            bail!("output mix format reported zero channels");
        }
        let sample_rate = format.get_samplespersec();
        if sample_rate == 0 {
            bail!("output mix format reported zero sample rate");
        }
        let block_align = format.get_blockalign() as usize;
        if block_align == 0 {
            bail!("output mix format reported zero block alignment");
        }

        // Polling shared-mode loopback: endpoint direction Render + stream direction Capture.
        let buffer_duration_hns = 10_000_000i64; // 1 second buffer to avoid overruns while polling.
        let mode = StreamMode::PollingShared {
            autoconvert: false,
            buffer_duration_hns,
        };
        audio_client
            .initialize_client(&format, Direction::Capture, mode, None)
            .map_err(|e| anyhow!("failed to initialize loopback capture client: {e}"))?;
        let capture_client = audio_client
            .get_audiocaptureclient()
            .map_err(|e| anyhow!("failed to obtain loopback capture interface: {e}"))?;
        audio_client
            .start_stream()
            .map_err(|e| anyhow!("failed to start loopback capture stream: {e}"))?;

        let start = std::time::Instant::now();
        let mut mono: Vec<f32> = Vec::with_capacity(
            (sample_rate as usize * duration.as_secs().min(60) as usize).max(16_000),
        );
        let mut packet: Vec<u8> = Vec::new();
        let mut read_error: Option<anyhow::Error> = None;
        let mut cancelled = false;

        while start.elapsed() < duration {
            if cancel
                .as_ref()
                .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed))
            {
                cancelled = true;
                break;
            }
            let next = match capture_client.get_next_packet_size() {
                Ok(size) => size,
                Err(err) => {
                    read_error = Some(anyhow!("loopback packet size query failed: {err}"));
                    break;
                }
            };
            match next {
                Some(frames) if frames > 0 => {
                    let bytes = frames as usize * block_align;
                    packet.clear();
                    packet.resize(bytes, 0);
                    match capture_client.read_from_device(&mut packet) {
                        Ok((frames_read, info)) => {
                            let used = frames_read as usize * block_align;
                            if used > 0 {
                                if info.flags.silent {
                                    // AUDCLNT_BUFFERFLAGS_SILENT: packet bytes may be uninitialized.
                                    mono.extend(std::iter::repeat_n(0.0f32, frames_read as usize));
                                } else {
                                    downmix_frames_mono_into(
                                        &packet[..used],
                                        sample_format,
                                        channels,
                                        &mut mono,
                                    );
                                }
                            }
                        }
                        Err(err) => {
                            read_error = Some(anyhow!("loopback read failed: {err}"));
                            break;
                        }
                    }
                }
                _ => {
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        }

        let _ = audio_client.stop_stream();
        if cancelled {
            bail!("system audio capture cancelled");
        }
        if let Some(err) = read_error {
            return Err(err.context("system audio capture failed"));
        }
        if mono.is_empty() {
            bail!("{SILENT_CAPTURE_ERROR}");
        }
        build_capture(&mono, sample_rate)
    })();

    unsafe {
        deinitialize();
    }
    result
}

#[cfg(not(windows))]
pub fn capture_system_audio(_duration: Duration) -> Result<LoopbackCapture> {
    anyhow::bail!("system audio loopback is only supported on Windows")
}

#[cfg(not(windows))]
pub fn capture_system_audio_cancellable(
    _duration: Duration,
    _cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Result<LoopbackCapture> {
    anyhow::bail!("system audio loopback is only supported on Windows")
}
