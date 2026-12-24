#![allow(
    dead_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unreachable
)]

pub mod aec;
pub mod capture;
pub mod chimes;
pub mod device_watch;
pub mod loopback;
pub mod playback;

pub const TARGET_SAMPLE_RATE: u32 = 16_000;

pub fn rms_level(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt().clamp(0.0, 1.0)
}

pub fn store_f32_atomic(target: &std::sync::atomic::AtomicU32, value: f32) {
    target.store(value.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

pub fn load_f32_atomic(target: &std::sync::atomic::AtomicU32) -> f32 {
    f32::from_bits(target.load(std::sync::atomic::Ordering::Relaxed))
}
