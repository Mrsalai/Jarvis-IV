//! Desktop audio song recognition using Windows WASAPI loopback capture,
//! AudD acoustic fingerprinting, and Windows SMTC metadata fallback.

use std::time::Duration;

use anyhow::{Result, anyhow};
use serde_json::Value;

use crate::config::DesktopControlConfig;

/// Default desktop-audio listen duration in seconds.
pub const DEFAULT_LISTEN_SECONDS: u32 = 6;
/// Minimum allowed desktop-audio listen duration in seconds.
pub const MIN_LISTEN_SECONDS: u32 = 3;
/// Maximum allowed desktop-audio listen duration in seconds.
pub const MAX_LISTEN_SECONDS: u32 = 15;
/// Mono PCM capture sample rate used for AudD uploads.
pub const CAPTURE_SAMPLE_RATE: u32 = 16_000;
/// RMS amplitude floor below which captured desktop audio is treated as silence.
const SILENCE_RMS_THRESHOLD: f32 = 0.0015;
/// AudD REST recognition endpoint.
const AUDD_ENDPOINT: &str = "https://api.audd.io/";

/// Song metadata returned by AudD acoustic recognition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecognizedSong {
    /// Track title.
    pub title: String,
    /// Primary artist name.
    pub artist: String,
    /// Optional album name.
    pub album: Option<String>,
    /// Optional release date string (for example `"2024-05-10"`).
    pub release_date: Option<String>,
    /// Optional streaming/info link returned by AudD.
    pub song_link: Option<String>,
}

/// Active media session metadata queried from Windows SMTC.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaSessionInfo {
    /// Media item title.
    pub title: String,
    /// Optional artist string.
    pub artist: Option<String>,
    /// Optional album title.
    pub album: Option<String>,
    /// True when Windows reports playback status as `Playing`.
    pub is_playing: bool,
}

/// Parsed outcome of a call to the AudD recognition endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuddOutcome {
    /// Audio fingerprint matched a track.
    Matched(RecognizedSong),
    /// Request succeeded, but no track matched the audio clip.
    NoMatch,
    /// AudD returned an API-level error payload.
    ApiError {
        /// Optional numeric AudD error code.
        code: Option<i64>,
        /// Error description reported by AudD.
        message: String,
    },
}

/// Captured desktop audio clip encoded as mono 16-bit PCM WAV.
#[derive(Debug, Clone)]
pub struct CapturedAudio {
    /// Complete RIFF/WAVE bytes ready to upload.
    pub wav_bytes: Vec<u8>,
    /// Normalized RMS energy in `[0.0, 1.0]`.
    pub rms: f32,
    /// Captured duration in seconds.
    pub duration_secs: f32,
    /// True if enough non-silent audio was captured for recognition.
    pub has_audio: bool,
}

/// Computes normalized RMS amplitude in `[0.0, 1.0]` for signed 16-bit PCM samples.
pub fn compute_pcm16_rms(samples: &[i16]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let norm = f64::from(s) / 32_768.0;
            norm * norm
        })
        .sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

/// Encodes mono signed 16-bit PCM samples as a standard 44-byte-header RIFF/WAVE file.
pub fn encode_wav_pcm16_mono(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    let data_len = (samples.len().saturating_mul(2)) as u32;
    let riff_size = 36u32.saturating_add(data_len);
    let byte_rate = sample_rate.saturating_mul(2);
    let block_align: u16 = 2;
    let bits_per_sample: u16 = 16;
    let channels: u16 = 1;
    let audio_format: u16 = 1; // PCM

    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&audio_format.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

fn non_empty_string(obj: &serde_json::Map<String, Value>, key: &str) -> Option<String> {
    obj.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// Parses a JSON response body from `https://api.audd.io/`.
pub fn parse_audd_response(body: &str) -> Result<AuddOutcome> {
    let val: Value =
        serde_json::from_str(body).map_err(|err| anyhow!("invalid AudD JSON response: {err}"))?;
    let status = val
        .get("status")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();

    if status == "error" {
        let err_obj = val.get("error").and_then(Value::as_object);
        let code = err_obj
            .and_then(|o| o.get("error_code"))
            .and_then(Value::as_i64);
        let message = err_obj
            .and_then(|o| non_empty_string(o, "error_message"))
            .unwrap_or_else(|| "Unknown AudD API error.".to_owned());
        return Ok(AuddOutcome::ApiError { code, message });
    }

    let Some(result) = val.get("result") else {
        return Ok(AuddOutcome::NoMatch);
    };
    if result.is_null() {
        return Ok(AuddOutcome::NoMatch);
    }
    let Some(obj) = result.as_object() else {
        return Ok(AuddOutcome::NoMatch);
    };

    let title = non_empty_string(obj, "title").unwrap_or_else(|| "Unknown title".to_owned());
    let artist = non_empty_string(obj, "artist").unwrap_or_else(|| "Unknown artist".to_owned());
    let album = non_empty_string(obj, "album");
    let release_date = non_empty_string(obj, "release_date");
    let song_link = non_empty_string(obj, "song_link");

    Ok(AuddOutcome::Matched(RecognizedSong {
        title,
        artist,
        album,
        release_date,
        song_link,
    }))
}

/// Resolves the AudD API token from config, `AUDD_API_KEY` env var, or the trial `"test"` token.
///
/// Returns `(token, is_trial_token)`.
pub fn resolve_audd_token(cfg: &DesktopControlConfig) -> (String, bool) {
    if let Some(key) = cfg
        .audd_api_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return (key.to_owned(), false);
    }
    if let Ok(key) = std::env::var("AUDD_API_KEY") {
        let trimmed = key.trim();
        if !trimmed.is_empty() {
            return (trimmed.to_owned(), false);
        }
    }
    ("test".to_owned(), true)
}

fn format_smtc_summary(info: &MediaSessionInfo) -> String {
    let mut parts = vec![format!("'{}'", info.title)];
    if let Some(artist) = &info.artist {
        parts.push(format!("by {artist}"));
    }
    if let Some(album) = &info.album {
        parts.push(format!("from '{album}'"));
    }
    parts.join(" ")
}

/// Formats a voice-friendly recognition summary covering matches, fallbacks, errors, and silence.
pub fn format_recognition_result(
    audd: Option<&AuddOutcome>,
    audd_transport_error: Option<&str>,
    smtc: Option<&MediaSessionInfo>,
    captured_audio: bool,
    duration_secs: f32,
    using_trial_token: bool,
) -> String {
    if let Some(AuddOutcome::Matched(song)) = audd {
        let mut msg = format!("Recognized '{}' by {}", song.title, song.artist);
        if let Some(album) = &song.album {
            msg.push_str(&format!(" (album: {album})"));
        }
        if let Some(date) = &song.release_date {
            msg.push_str(&format!(", released {date}"));
        }
        msg.push('.');
        if let Some(link) = &song.song_link {
            msg.push_str(&format!(" Link: {link}"));
        }
        return msg;
    }

    if !captured_audio {
        if let Some(info) = smtc {
            let state = if info.is_playing {
                "Windows media session reports"
            } else {
                "Paused Windows media session shows"
            };
            return format!(
                "No audible desktop audio detected ({duration_secs:.1}s listened), but {state} {}.",
                format_smtc_summary(info)
            );
        }
        return format!(
            "No audible desktop audio was detected during the {duration_secs:.1}s listen window."
        );
    }

    if let Some(err) = audd_transport_error {
        if let Some(info) = smtc {
            return format!(
                "Audio recognition request failed ({err}), so falling back to Windows media info: {}.",
                format_smtc_summary(info)
            );
        }
        return format!("Audio recognition request failed: {err}.");
    }

    if let Some(AuddOutcome::ApiError { code, message }) = audd {
        let code_suffix = code.map(|c| format!(" (code {c})")).unwrap_or_default();
        let hint = if using_trial_token {
            " Set `audd_api_key` in settings.toml or `AUDD_API_KEY` env var if the trial quota is exhausted."
        } else {
            ""
        };
        if let Some(info) = smtc {
            return format!(
                "AudD returned an error{code_suffix}: {message}.{hint} Falling back to Windows media info: {}.",
                format_smtc_summary(info)
            );
        }
        return format!("AudD returned an error{code_suffix}: {message}.{hint}");
    }

    if let Some(info) = smtc {
        return format!(
            "AudD could not match the desktop audio clip, but Windows media info shows {}.",
            format_smtc_summary(info)
        );
    }

    format!(
        "Listened to {duration_secs:.1}s of desktop audio, but could not identify a matching song."
    )
}

#[cfg(target_os = "windows")]
fn capture_desktop_audio_wav(seconds: u32) -> Result<CapturedAudio> {
    use std::collections::VecDeque;
    use std::time::Instant;

    let cancel_gen = crate::desktop_control::action_cancel_generation();
    let handle = std::thread::Builder::new()
        .name("jarvis-loopback-capture".to_owned())
        .spawn(move || -> Result<CapturedAudio> {
            let _ = wasapi::initialize_mta();
            let enumerator = wasapi::DeviceEnumerator::new()
                .map_err(|err| anyhow!("failed to create WASAPI device enumerator: {err}"))?;
            let device = enumerator
                .get_default_device(wasapi::Direction::Render)
                .map_err(|err| anyhow!("no default audio output device found: {err}"))?;
            let mut audio_client = device
                .get_iaudioclient()
                .map_err(|err| anyhow!("failed to open WASAPI audio client: {err}"))?;

            let desired_format = wasapi::WaveFormat::new(
                16,
                16,
                wasapi::SampleType::Int,
                CAPTURE_SAMPLE_RATE as usize,
                1,
                None,
            );
            let mode = wasapi::StreamMode::PollingShared {
                autoconvert: true,
                buffer_duration_hns: 1_000_000,
            };
            audio_client
                .initialize_client(&desired_format, wasapi::Direction::Capture, mode, None)
                .map_err(|err| anyhow!("failed to initialize WASAPI loopback stream: {err}"))?;

            let capture_client = audio_client
                .get_audiocaptureclient()
                .map_err(|err| anyhow!("failed to get WASAPI capture client: {err}"))?;
            audio_client
                .start_stream()
                .map_err(|err| anyhow!("failed to start WASAPI loopback stream: {err}"))?;

            let mut raw_bytes: VecDeque<u8> =
                VecDeque::with_capacity(CAPTURE_SAMPLE_RATE as usize * 2 * seconds as usize);
            let deadline = Instant::now() + Duration::from_secs(u64::from(seconds));

            while Instant::now() < deadline {
                if crate::desktop_control::emergency_stop_requested()
                    || crate::desktop_control::action_cancel_generation() != cancel_gen
                {
                    let _ = audio_client.stop_stream();
                    return Err(anyhow!("Desktop audio capture was cancelled."));
                }
                let _ = capture_client.read_from_device_to_deque(&mut raw_bytes);
                std::thread::sleep(Duration::from_millis(20));
            }
            let _ = audio_client.stop_stream();

            let mut samples = Vec::with_capacity(raw_bytes.len() / 2);
            let mut iter = raw_bytes.into_iter();
            while let (Some(lo), Some(hi)) = (iter.next(), iter.next()) {
                samples.push(i16::from_le_bytes([lo, hi]));
            }

            let rms = compute_pcm16_rms(&samples);
            let duration_secs = samples.len() as f32 / CAPTURE_SAMPLE_RATE as f32;
            let has_audio =
                samples.len() >= (CAPTURE_SAMPLE_RATE as usize / 2) && rms >= SILENCE_RMS_THRESHOLD;
            let wav_bytes = encode_wav_pcm16_mono(&samples, CAPTURE_SAMPLE_RATE);

            Ok(CapturedAudio {
                wav_bytes,
                rms,
                duration_secs,
                has_audio,
            })
        })
        .map_err(|err| anyhow!("failed to spawn loopback capture thread: {err}"))?;

    handle
        .join()
        .map_err(|_| anyhow!("loopback capture thread panicked"))?
}

#[cfg(not(target_os = "windows"))]
fn capture_desktop_audio_wav(_seconds: u32) -> Result<CapturedAudio> {
    Err(anyhow!("desktop audio capture is only supported on Windows"))
}

#[cfg(target_os = "windows")]
fn query_windows_media_session() -> Option<MediaSessionInfo> {
    use windows::Media::Control::{
        GlobalSystemMediaTransportControlsSessionManager,
        GlobalSystemMediaTransportControlsSessionPlaybackStatus,
    };

    let handle = std::thread::Builder::new()
        .name("jarvis-smtc-query".to_owned())
        .spawn(|| -> Option<MediaSessionInfo> {
            let _ = wasapi::initialize_mta();
            let manager = GlobalSystemMediaTransportControlsSessionManager::RequestAsync()
                .ok()?
                .join()
                .ok()?;
            let session = manager.GetCurrentSession().ok()?;
            let is_playing = session
                .GetPlaybackInfo()
                .ok()
                .and_then(|info| info.PlaybackStatus().ok())
                == Some(GlobalSystemMediaTransportControlsSessionPlaybackStatus::Playing);
            let props = session.TryGetMediaPropertiesAsync().ok()?.join().ok()?;
            let title = props.Title().ok()?.to_string();
            let title = title.trim().to_owned();
            if title.is_empty() {
                return None;
            }
            let artist = props
                .Artist()
                .ok()
                .map(|s| s.to_string().trim().to_owned())
                .filter(|s| !s.is_empty());
            let album = props
                .AlbumTitle()
                .ok()
                .map(|s| s.to_string().trim().to_owned())
                .filter(|s| !s.is_empty());
            Some(MediaSessionInfo {
                title,
                artist,
                album,
                is_playing,
            })
        })
        .ok()?;

    handle.join().ok().flatten()
}

#[cfg(not(target_os = "windows"))]
fn query_windows_media_session() -> Option<MediaSessionInfo> {
    None
}

fn audd_http_client() -> Result<&'static reqwest::blocking::Client> {
    static CLIENT: std::sync::OnceLock<std::result::Result<reqwest::blocking::Client, String>> =
        std::sync::OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(15))
                .build()
                .map_err(|err| format!("failed to build HTTP client for AudD: {err}"))
        })
        .as_ref()
        .map_err(|msg| anyhow!("{msg}"))
}

fn recognize_with_audd(wav_bytes: &[u8], api_token: &str) -> Result<AuddOutcome> {
    let client = audd_http_client()?;

    let part = reqwest::blocking::multipart::Part::bytes(wav_bytes.to_vec())
        .file_name("clip.wav")
        .mime_str("audio/wav")
        .map_err(|err| anyhow!("failed to build AudD audio part: {err}"))?;
    let form = reqwest::blocking::multipart::Form::new()
        .text("api_token", api_token.to_owned())
        .part("file", part);

    let resp = client
        .post(AUDD_ENDPOINT)
        .multipart(form)
        .send()
        .map_err(|err| anyhow!("AudD HTTP request failed: {err}"))?;
    let status = resp.status();
    let body = resp
        .text()
        .map_err(|err| anyhow!("failed to read AudD response body: {err}"))?;

    if !status.is_success() {
        return Err(anyhow!("AudD returned HTTP {status}"));
    }
    parse_audd_response(&body)
}

/// Returns a zero-latency offline summary of the currently playing Windows media
/// session (SMTC), if any app is exposing playback metadata.
pub fn get_now_playing_summary() -> String {
    match query_windows_media_session() {
        Some(info) => {
            let state = if info.is_playing { "Playing" } else { "Paused" };
            match info.artist.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                Some(artist) => format!("{state}: {} — {artist}", info.title),
                None => format!("{state}: {}", info.title),
            }
        }
        None => "No active media session detected.".to_owned(),
    }
}

/// Captures desktop audio via WASAPI loopback, fingerprints it with AudD,
/// and falls back to Windows media session metadata (SMTC) when unavailable or unmatched.
pub fn recognize_playing_song(seconds: Option<u32>, cfg: &DesktopControlConfig) -> Result<String> {
    let listen_secs = seconds
        .unwrap_or(cfg.listen_seconds)
        .clamp(MIN_LISTEN_SECONDS, MAX_LISTEN_SECONDS);
    let smtc = query_windows_media_session();

    let captured = capture_desktop_audio_wav(listen_secs)?;
    tracing::debug!(
        rms = captured.rms,
        duration_secs = captured.duration_secs,
        has_audio = captured.has_audio,
        "desktop audio loopback capture complete"
    );

    if !captured.has_audio {
        return Ok(format_recognition_result(
            None,
            None,
            smtc.as_ref(),
            false,
            captured.duration_secs,
            false,
        ));
    }

    let (token, is_trial) = resolve_audd_token(cfg);
    match recognize_with_audd(&captured.wav_bytes, &token) {
        Ok(outcome) => Ok(format_recognition_result(
            Some(&outcome),
            None,
            smtc.as_ref(),
            true,
            captured.duration_secs,
            is_trial,
        )),
        Err(err) => Ok(format_recognition_result(
            None,
            Some(&err.to_string()),
            smtc.as_ref(),
            true,
            captured.duration_secs,
            is_trial,
        )),
    }
}
