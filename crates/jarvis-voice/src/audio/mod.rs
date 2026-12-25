pub mod aec;
pub mod capture;
pub mod chimes;
pub mod device_watch;
pub mod playback;

pub const TARGET_SAMPLE_RATE: u32 = 16_000;

pub fn rms_level(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    for &s in samples {
        if s.is_finite() {
            let v = f64::from(s);
            sum_sq += v * v;
            count = count.saturating_add(1);
        }
    }
    if count == 0 {
        return 0.0;
    }
    let rms = (sum_sq / count as f64).sqrt();
    if rms.is_finite() {
        (rms as f32).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

pub fn store_f32_atomic(target: &std::sync::atomic::AtomicU32, value: f32) {
    target.store(value.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

pub fn load_f32_atomic(target: &std::sync::atomic::AtomicU32) -> f32 {
    f32::from_bits(target.load(std::sync::atomic::Ordering::Relaxed))
}
