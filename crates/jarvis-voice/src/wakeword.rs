use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::TensorRef;
use std::collections::VecDeque;
use std::path::Path;
use std::time::{Duration, Instant};

pub const CHUNK_SAMPLES: usize = 1280; // 80 ms @ 16 kHz
pub const MEL_CONTEXT_EXTRA: usize = 160 * 3; // 480 samples
pub const MEL_INPUT_LEN: usize = CHUNK_SAMPLES + MEL_CONTEXT_EXTRA; // 1760 samples
pub const MEL_BINS: usize = 32;
pub const EMBED_WINDOW_FRAMES: usize = 76;
pub const EMBED_DIM: usize = 96;
pub const CLASSIFIER_WINDOW: usize = 16;
const MAX_RAW_SAMPLES: usize = 16_000 * 4;
const MAX_MEL_FRAMES: usize = 970;
const MAX_FEATURE_FRAMES: usize = 120;
/// Barge-in during playback demands a stricter score than idle activation.
pub const BARGE_IN_THRESHOLD_MARGIN: f32 = 0.06;
/// Barge-in also requires one additional consecutive above-threshold frame to reject residual
/// echo transients while still cutting speech in roughly 80 ms.
pub const BARGE_IN_EXTRA_FRAMES: usize = 1;

#[derive(Debug, Clone)]
pub struct WakeEvent {
    pub score: f32,
    pub label: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WakePhraseMatch {
    WakeOnly,
    WakeWithCommand(String),
}

/// Fixed built-in wake phrases recognized by the VAD + Whisper fallback.
pub const BUILTIN_WAKE_PHRASES: &[&str] = &["Jarvis", "Hey Jarvis"];

struct TranscriptWord {
    norm: String,
    byte_start: usize,
    byte_end: usize,
}

fn tokenize_with_spans(text: &str) -> Vec<TranscriptWord> {
    let mut words = Vec::new();
    let mut cur_norm = String::new();
    let mut cur_start = 0usize;
    let mut last_char_end = 0usize;

    for (idx, ch) in text.char_indices() {
        let ch_end = idx + ch.len_utf8();
        if ch.is_alphanumeric() {
            if cur_norm.is_empty() {
                cur_start = idx;
            }
            for lc in ch.to_lowercase() {
                cur_norm.push(lc);
            }
            last_char_end = ch_end;
        } else if (ch == '\'' || ch == '\u{2019}') && !cur_norm.is_empty() {
            // Keep apostrophe inside a contraction without splitting the word.
            last_char_end = ch_end;
        } else if !cur_norm.is_empty() {
            words.push(TranscriptWord {
                norm: std::mem::take(&mut cur_norm),
                byte_start: cur_start,
                byte_end: last_char_end,
            });
        }
    }
    if !cur_norm.is_empty() {
        words.push(TranscriptWord {
            norm: cur_norm,
            byte_start: cur_start,
            byte_end: last_char_end,
        });
    }
    words
}

fn levenshtein_distance(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let n = b_chars.len();
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];

    for (i, &ac) in a_chars.iter().enumerate() {
        if let Some(slot) = curr.get_mut(0) {
            *slot = i + 1;
        }
        for (j, &bc) in b_chars.iter().enumerate() {
            let cost = usize::from(ac != bc);
            let del = prev.get(j + 1).copied().unwrap_or(0) + 1;
            let ins = curr.get(j).copied().unwrap_or(0) + 1;
            let sub = prev.get(j).copied().unwrap_or(0) + cost;
            if let Some(slot) = curr.get_mut(j + 1) {
                *slot = del.min(ins).min(sub);
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev.get(n).copied().unwrap_or(a_chars.len().max(n))
}

fn wake_word_matches(heard: &str, target: &str) -> bool {
    // Apostrophes are stripped during normalization, so "Jarvis's" -> "jarviss".
    let heard = if heard.ends_with("ss") && target.ends_with('s') {
        heard.strip_suffix('s').unwrap_or(heard)
    } else {
        heard
    };
    if heard == target {
        return true;
    }
    let target_len = target.chars().count();
    let max_edits = if target_len >= 7 {
        2
    } else if target_len >= 4 {
        1
    } else {
        0
    };
    if max_edits == 0 {
        return false;
    }
    let heard_len = heard.chars().count();
    if heard_len.abs_diff(target_len) > max_edits {
        return false;
    }
    levenshtein_distance(heard, target) <= max_edits
}

/// Matches a Whisper transcript against the fixed built-in wake phrases ("Jarvis" / "Hey Jarvis").
///
/// Normalizes punctuation and casing, supports exact, prefix + trailing command, substring, and
/// gentle per-word Levenshtein fuzzy tolerance (1 edit for words >= 4 chars, 2 edits for >= 7 chars).
pub fn match_wake_phrase(transcript: &str) -> Option<WakePhraseMatch> {
    let heard = tokenize_with_spans(transcript);
    if heard.is_empty() {
        return None;
    }

    // Check longer phrases first so multi-word wakes like "Hey Jarvis" take precedence over "Jarvis".
    const TARGET_PHRASES: &[&[&str]] = &[&["hey", "jarvis"], &["heyjarvis"], &["jarvis"]];

    for target_words in TARGET_PHRASES {
        let m = target_words.len();
        if heard.len() < m {
            continue;
        }
        for start in 0..=(heard.len() - m) {
            let matched = (0..m).all(|k| {
                match (heard.get(start + k), target_words.get(k)) {
                    (Some(h), Some(t)) => wake_word_matches(&h.norm, t),
                    _ => false,
                }
            });
            if matched {
                let (Some(first_tok), Some(last_tok)) =
                    (heard.get(start), heard.get(start + m - 1))
                else {
                    continue;
                };
                let start_byte = first_tok.byte_start;
                let end_byte = last_tok.byte_end;
                let trim_punct = |c: char| {
                    c.is_whitespace()
                        || matches!(c, ',' | '.' | '!' | '?' | ':' | ';' | '-' | '\u{2014}' | '\u{2013}')
                };
                let leading_raw = transcript
                    .get(..start_byte)
                    .unwrap_or("")
                    .trim_matches(trim_punct);
                let trailing = transcript
                    .get(end_byte..)
                    .unwrap_or("")
                    .trim_matches(trim_punct);

                let is_filler_word = |w: &str| {
                    matches!(
                        w,
                        "hey" | "hi" | "ok" | "okay" | "alright" | "um" | "uh" | "well" | "so" | "yo" | "please"
                    )
                };
                let leading_has_command = tokenize_with_spans(leading_raw)
                    .iter()
                    .any(|w| !is_filler_word(&w.norm));
                let trailing_has_command = trailing.chars().any(|c| c.is_alphanumeric());

                if leading_has_command && trailing_has_command {
                    return Some(WakePhraseMatch::WakeWithCommand(format!(
                        "{leading_raw} {trailing}"
                    )));
                }
                if leading_has_command {
                    return Some(WakePhraseMatch::WakeWithCommand(leading_raw.to_string()));
                }
                if trailing_has_command {
                    return Some(WakePhraseMatch::WakeWithCommand(trailing.to_string()));
                }
                return Some(WakePhraseMatch::WakeOnly);
            }
        }
    }

    None
}

/// Default sensitivity for goodbye / sleep phrase matching.
/// Lower values accept more Whisper mishearings; higher values require near-exact speech.
pub const DEFAULT_GOODBYE_THRESHOLD: f32 = 0.85;

/// Canonical closing phrases accepted in normal/follow-up conversation.
const SLEEP_PHRASES_GENERAL: &[&str] = &[
    "goodbye",
    "good bye",
    "goodby",
    "good by",
    "goodbuy",
    "goodbi",
    "goodbyes",
    "good byes",
    "goodbye for now",
    "good bye for now",
    "goodbye now",
    "bye",
    "bye bye",
    "byebye",
    "buh bye",
    "buhbye",
    "bye for now",
    "bye now",
    "see you",
    "see ya",
    "see you later",
    "see ya later",
    "see you soon",
    "see you tomorrow",
    "catch you later",
    "talk later",
    "goodnight",
    "good night",
    "night night",
    "have a good night",
    "have a good one",
    "thank you",
    "thankyou",
    "thank you so much",
    "thank you very much",
    "thank you for everything",
    "thank you for your help",
    "thankyou very much",
    "thanks",
    "thanks a lot",
    "thanks alot",
    "thanks so much",
    "thanks somuch",
    "thanks for everything",
    "thanks for your help",
    "many thanks",
    "thats all",
    "that is all",
    "thats all for now",
    "that is all for now",
    "that will be all",
    "thatll be all",
    "thats it",
    "that is it",
    "all done",
    "all done now",
    "im done",
    "i am done",
    "were done",
    "we are done",
    "nothing else",
    "nothing more",
    "nothing else for now",
    "go to sleep",
    "stop talking",
    "stop listening",
    "be quiet",
    "shut up",
    "cancel that",
    "thats enough",
    "that is enough",
    "dismiss",
    "dismissed",
    "never mind",
    "nevermind",
    "stand down",
    "thank you goodbye",
    "thank you bye",
    "thankyou goodbye",
    "thanks goodbye",
    "thanks bye",
    "thank you thats all",
    "thank you thats it",
    "thanks thats all",
    "thanks thats it",
    "thats all thank you",
    "thats all thanks",
    "all done thanks",
    "all done thank you",
];

/// Strict phrases safe to accept while J.A.R.V.I.S. is speaking (barge-in).
/// Deliberately excludes bare "thanks"/"thank you" to avoid cutting speech on echo.
const SLEEP_PHRASES_INTERRUPT: &[&str] = &[
    "goodbye",
    "good bye",
    "goodby",
    "good by",
    "goodbuy",
    "goodbi",
    "goodbyes",
    "good byes",
    "bye bye",
    "byebye",
    "buh bye",
    "buhbye",
    "goodbye for now",
    "good bye for now",
    "goodbye now",
    "bye for now",
    "see you",
    "see ya",
    "goodnight",
    "good night",
    "night night",
    "stop talking",
    "stop listening",
    "be quiet",
    "shut up",
    "go to sleep",
    "stand down",
    "cancel that",
    "dismiss",
    "dismissed",
    "never mind",
    "nevermind",
    "thats all",
    "that is all",
    "all done",
    "thats enough",
    "that is enough",
];

/// Unambiguous standby phrases accepted without saying "Jarvis".
const SLEEP_PHRASES_STANDBY: &[&str] = &[
    "goodbye",
    "good bye",
    "goodby",
    "good by",
    "goodbuy",
    "goodbi",
    "goodbyes",
    "good byes",
    "bye bye",
    "byebye",
    "buh bye",
    "buhbye",
    "goodbye for now",
    "good bye for now",
    "goodbye now",
    "bye for now",
    "bye now",
    "see you",
    "see ya",
    "see you later",
    "see ya later",
    "goodnight",
    "good night",
    "night night",
    "have a good night",
    "stop talking",
    "stop listening",
    "go to sleep",
    "stand down",
];

/// Ambiguous standby phrases that are only treated as sleep when "Jarvis" was also spoken.
const SLEEP_PHRASES_STANDBY_ADDRESSED: &[&str] = &[
    "bye",
    "dismiss",
    "dismissed",
    "never mind",
    "nevermind",
    "thats all",
    "that is all",
    "thats it",
    "that is it",
    "all done",
    "be quiet",
    "shut up",
    "cancel that",
    "thats enough",
    "that is enough",
];

/// Barge-in phrases accepted only when the user explicitly addressed "Jarvis".
const SLEEP_PHRASES_INTERRUPT_ADDRESSED: &[&str] = &["bye", "thanks", "thank you"];

#[derive(Clone, Copy)]
enum SleepPhraseMode {
    General,
    Interrupt,
    Standby,
}

fn strip_trailing_softeners(words: &mut Vec<&str>) {
    while words.len() > 1 {
        let last = words.last().copied().unwrap_or("");
        let prev = words.get(words.len().saturating_sub(2)).copied().unwrap_or("");
        if last == "now" && prev == "for" {
            break;
        }
        if matches!(last, "now" | "then") {
            words.pop();
        } else {
            break;
        }
    }
}

fn token_similarity(a: &str, b: &str) -> f32 {
    if a == b {
        return 1.0;
    }
    let max_len = a.chars().count().max(b.chars().count());
    if max_len == 0 {
        return 1.0;
    }
    let dist = levenshtein_distance(a, b);
    1.0 - (dist as f32 / max_len as f32)
}

fn phrase_similarity(words: &[&str], candidate: &str) -> f32 {
    let mut cand_iter = candidate.split_whitespace();
    let mut min_sim = 1.0_f32;
    for &heard in words {
        let Some(expected) = cand_iter.next() else {
            return 0.0;
        };
        let sim = token_similarity(heard, expected);
        if sim < min_sim {
            min_sim = sim;
        }
    }
    if cand_iter.next().is_some() {
        return 0.0;
    }
    // Minimum per-token similarity prevents one matching word from carrying a
    // completely different phrase (e.g. "say goodbye" vs "good bye").
    min_sim
}

fn sleep_phrase_matches(input: &str, mode: SleepPhraseMode, threshold: f32) -> bool {
    let raw_words: Vec<String> = tokenize_with_spans(input)
        .into_iter()
        .map(|w| w.norm)
        .collect();
    if raw_words.is_empty() || raw_words.len() > 9 {
        return false;
    }
    let has_jarvis = raw_words
        .iter()
        .any(|w| matches!(w.as_str(), "jarvis" | "jarvus" | "javis" | "jarvas"));
    let is_addressee = |w: &str| {
        matches!(
            w,
            "jarvis" | "jarvus" | "javis" | "jarvas" | "please" | "sir"
        )
    };
    let mut words: Vec<&str> = raw_words
        .iter()
        .map(String::as_str)
        .filter(|w| !is_addressee(w))
        .collect();

    loop {
        if words.len() >= 2 && words.first() == Some(&"all") && words.get(1) == Some(&"right") {
            words.drain(..2);
            continue;
        }
        if let Some(&first) = words.first()
            && matches!(
                first,
                "ok" | "okay"
                    | "alright"
                    | "hey"
                    | "um"
                    | "uh"
                    | "well"
                    | "so"
                    | "no"
            )
        {
            words.remove(0);
            continue;
        }
        break;
    }
    strip_trailing_softeners(&mut words);
    if words.is_empty() {
        return false;
    }

    let phrase = words.join(" ");
    let mut candidates: Vec<&'static str> = Vec::new();
    match mode {
        SleepPhraseMode::General => candidates.extend_from_slice(SLEEP_PHRASES_GENERAL),
        SleepPhraseMode::Interrupt => {
            candidates.extend_from_slice(SLEEP_PHRASES_INTERRUPT);
            if has_jarvis {
                candidates.extend_from_slice(SLEEP_PHRASES_INTERRUPT_ADDRESSED);
            }
        }
        SleepPhraseMode::Standby => {
            candidates.extend_from_slice(SLEEP_PHRASES_STANDBY);
            if has_jarvis {
                candidates.extend_from_slice(SLEEP_PHRASES_STANDBY_ADDRESSED);
            }
        }
    }
    if candidates.iter().any(|c| *c == phrase) {
        return true;
    }
    // Prevent short single words (for example "good", "cool", "wait") from
    // fuzzy-matching longer sleep words like "goodby"/"goodbye" at low thresholds.
    if words.len() == 1 && words.first().is_some_and(|w| w.chars().count() < 5) {
        return false;
    }
    let threshold = if threshold.is_finite() {
        threshold.clamp(0.35, 1.0)
    } else {
        DEFAULT_GOODBYE_THRESHOLD
    };
    if threshold >= 0.999 {
        return false;
    }
    candidates
        .iter()
        .any(|c| phrase_similarity(&words, c) >= threshold)
}

/// Returns true when a transcript is a closing/sleep phrase that should stop listening
/// and dismiss the floating HUD (e.g. "goodbye", "thank you", "okay thanks a lot, Jarvis").
pub fn is_sleep_phrase(input: &str) -> bool {
    is_sleep_phrase_with_threshold(input, DEFAULT_GOODBYE_THRESHOLD)
}

/// Configurable-sensitivity variant of [`is_sleep_phrase`].
pub fn is_sleep_phrase_with_threshold(input: &str, threshold: f32) -> bool {
    sleep_phrase_matches(input, SleepPhraseMode::General, threshold)
}

/// Strict sleep/interrupt check used while J.A.R.V.I.S. is speaking (barge-in).
/// Rejects casual phrases like "thank you" or "thanks" so Whisper echo hallucinations
/// never cut off speech mid-sentence.
pub fn is_interrupt_sleep_phrase(input: &str) -> bool {
    is_interrupt_sleep_phrase_with_threshold(input, DEFAULT_GOODBYE_THRESHOLD)
}

/// Configurable-sensitivity variant of [`is_interrupt_sleep_phrase`].
pub fn is_interrupt_sleep_phrase_with_threshold(input: &str, threshold: f32) -> bool {
    sleep_phrase_matches(input, SleepPhraseMode::Interrupt, threshold)
}

/// Strict sleep check used in standby (background room audio, Thinking, or open HUD after follow-up).
/// Accepts unambiguous farewell/sleep commands without requiring "jarvis", while still rejecting
/// bare "thank you", "thanks", "bye", and "stop".
pub fn is_standby_sleep_phrase(input: &str) -> bool {
    is_standby_sleep_phrase_with_threshold(input, DEFAULT_GOODBYE_THRESHOLD)
}

/// Configurable-sensitivity variant of [`is_standby_sleep_phrase`].
pub fn is_standby_sleep_phrase_with_threshold(input: &str, threshold: f32) -> bool {
    sleep_phrase_matches(input, SleepPhraseMode::Standby, threshold)
}

/// Returns true when a transcript asks J.A.R.V.I.S. to resume paused desktop actions
/// (e.g. "resume", "continue", "carry on", "okay Jarvis, keep going").
pub fn is_resume_phrase(input: &str) -> bool {
    let raw_words: Vec<String> = tokenize_with_spans(input)
        .into_iter()
        .map(|w| w.norm)
        .collect();
    if raw_words.is_empty() || raw_words.len() > 5 {
        return false;
    }

    let is_leading_filler = |w: &str| matches!(w, "ok" | "okay" | "alright" | "hey");
    let is_addressee = |w: &str| {
        matches!(
            w,
            "jarvis" | "jarvus" | "javis" | "jarvas" | "please" | "sir"
        )
    };

    let mut words: Vec<&str> = raw_words
        .iter()
        .map(String::as_str)
        .filter(|w| !is_addressee(w))
        .collect();
    while let Some(&first) = words.first()
        && is_leading_filler(first)
    {
        words.remove(0);
    }
    strip_trailing_softeners(&mut words);
    if words.is_empty() {
        return false;
    }

    let phrase = words.join(" ");
    matches!(
        phrase.as_str(),
        "resume"
            | "continue"
            | "unpause"
            | "carry on"
            | "keep going"
            | "go ahead"
            | "proceed"
            | "resume actions"
            | "continue actions"
            | "you can continue"
            | "you can resume"
    )
}

/// Applies openWakeWord's mel spectrogram scaling to match Google's TF speech_embedding model.
#[inline]
pub fn transform_mel(v: f32) -> f32 {
    v / 10.0 + 2.0
}

struct WakeClassifier {
    session: Session,
    input_name: String,
    label: String,
    threshold: f32,
    consecutive_hits: usize,
}

pub struct WakeWordDetector {
    mel_session: Session,
    mel_input_name: String,
    emb_session: Session,
    emb_input_name: String,
    classifiers: Vec<WakeClassifier>,

    raw_buffer: VecDeque<f32>,
    pending_samples: usize,
    mel_buffer: VecDeque<[f32; MEL_BINS]>,
    feature_buffer: VecDeque<[f32; EMBED_DIM]>,

    /// Reusable inference scratch buffers to keep the 80 ms wake-word step allocation-free.
    raw_window: Vec<f32>,
    mel_output_buf: Vec<f32>,
    embedding_window: Vec<f32>,
    classifier_window: Vec<f32>,
    last_scores: Vec<(String, f32)>,

    cooldown: Duration,
    consecutive_required: usize,
    last_trigger: Option<Instant>,
}

impl WakeWordDetector {
    /// Loads the shared openWakeWord feature front-end (mel + speech embedding) once and one
    /// or more wake-word classifiers (e.g. "Hey Jarvis" plus a dedicated bare-"Jarvis" model).
    pub fn load_with_alias(
        mel_path: &Path,
        emb_path: &Path,
        primary_path: &Path,
        primary_label: &str,
        primary_threshold: f32,
        alias: Option<(&Path, &str, f32)>,
        cooldown_ms: u64,
        consecutive_required: usize,
    ) -> Result<Self> {
        let mel_session = crate::ort_env::build_tiny_streaming_cpu_session(mel_path, Some(1))
            .with_context(|| format!("failed to load melspectrogram {}", mel_path.display()))?;
        let emb_session = crate::ort_env::build_tiny_streaming_cpu_session(emb_path, Some(1))
            .with_context(|| format!("failed to load embedding model {}", emb_path.display()))?;

        let mel_input_name = mel_session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "input".to_string());
        let emb_input_name = emb_session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "input_1".to_string());

        let load_classifier = |path: &Path, label: &str, threshold: f32| -> Result<WakeClassifier> {
            let session = crate::ort_env::build_tiny_streaming_cpu_session(path, Some(1))
                .with_context(|| format!("failed to load wake-word classifier {}", path.display()))?;
            let input_name = session
                .inputs()
                .first()
                .map(|i| i.name().to_string())
                .unwrap_or_else(|| "onnx::Flatten_0".to_string());
            tracing::info!(
                model = %path.display(),
                label,
                input = %input_name,
                threshold,
                "loaded wake-word classifier"
            );
            Ok(WakeClassifier {
                session,
                input_name,
                label: label.to_string(),
                threshold,
                consecutive_hits: 0,
            })
        };

        let mut classifiers = Vec::with_capacity(1 + usize::from(alias.is_some()));
        classifiers.push(load_classifier(primary_path, primary_label, primary_threshold)?);
        if let Some((alias_path, alias_label, alias_threshold)) = alias {
            match load_classifier(alias_path, alias_label, alias_threshold) {
                Ok(classifier) => classifiers.push(classifier),
                Err(err) => {
                    // Keep the primary wake word alive; the orchestrator detects
                    // `has_alias() == false` and enables the VAD+Whisper bare-Jarvis fallback.
                    tracing::warn!(
                        error = %err,
                        path = %alias_path.display(),
                        "failed to load Jarvis alias wake model; continuing with primary wake word"
                    );
                }
            }
        }
        let last_scores: Vec<(String, f32)> = classifiers
            .iter()
            .map(|c| (c.label.clone(), 0.0))
            .collect();

        tracing::info!(
            mel_in = %mel_input_name,
            emb_in = %emb_input_name,
            classifiers = ?classifiers.iter().map(|c| c.label.as_str()).collect::<Vec<_>>(),
            "loaded openWakeWord pipeline"
        );

        Ok(Self {
            mel_session,
            mel_input_name,
            emb_session,
            emb_input_name,
            classifiers,
            raw_buffer: VecDeque::with_capacity(MAX_RAW_SAMPLES),
            pending_samples: 0,
            mel_buffer: VecDeque::with_capacity(MAX_MEL_FRAMES),
            feature_buffer: VecDeque::with_capacity(MAX_FEATURE_FRAMES),
            raw_window: vec![0.0; MEL_INPUT_LEN],
            mel_output_buf: Vec::new(),
            embedding_window: vec![0.0; EMBED_WINDOW_FRAMES * MEL_BINS],
            classifier_window: vec![0.0; CLASSIFIER_WINDOW * EMBED_DIM],
            last_scores,
            cooldown: Duration::from_millis(cooldown_ms),
            consecutive_required: consecutive_required.max(1),
            last_trigger: None,
        })
    }

    /// Marks the detector as triggered (after an external Whisper verification)
    /// so cooldown and buffers reset cleanly.
    pub fn mark_triggered(&mut self) {
        self.reset();
        self.last_trigger = Some(Instant::now());
    }

    /// Returns the highest-scoring soft wake candidate when a classifier is
    /// elevated enough to warrant a cheap Whisper confirmation clip, or `None`
    /// during cooldown or silence.
    pub fn soft_candidate(&self) -> Option<(String, f32)> {
        if self
            .last_trigger
            .is_some_and(|t| t.elapsed() < self.cooldown)
        {
            return None;
        }
        let mut best: Option<(String, f32)> = None;
        for (idx, (classifier, (_, score))) in self
            .classifiers
            .iter()
            .zip(self.last_scores.iter())
            .enumerate()
        {
            let soft_floor = if idx == 0 {
                (classifier.threshold * 0.30).clamp(0.08, 0.22)
            } else {
                (classifier.threshold * 0.35).clamp(0.05, 0.14)
            };
            if *score >= soft_floor && best.as_ref().is_none_or(|(_, b)| *score > *b) {
                best = Some((classifier.label.clone(), *score));
            }
        }
        best
    }

    pub fn reset(&mut self) {
        self.raw_buffer.clear();
        self.pending_samples = 0;
        self.mel_buffer.clear();
        self.feature_buffer.clear();
        self.raw_window.fill(0.0);
        self.mel_output_buf.clear();
        self.embedding_window.fill(0.0);
        self.classifier_window.fill(0.0);
        for classifier in &mut self.classifiers {
            classifier.consecutive_hits = 0;
        }
        for slot in &mut self.last_scores {
            slot.1 = 0.0;
        }
    }

    pub fn process_samples(&mut self, samples_16k: &[f32]) -> Result<Option<WakeEvent>> {
        self.process_samples_inner(samples_16k, true, 0.0, 0)
    }

    /// Barge-in variant used while J.A.R.V.I.S. is speaking: raises the trigger threshold and
    /// requires one extra consecutive frame so transient echo residuals cannot cut speech.
    pub fn process_samples_barge_in(
        &mut self,
        samples_16k: &[f32],
    ) -> Result<Option<WakeEvent>> {
        self.process_samples_inner(
            samples_16k,
            true,
            BARGE_IN_THRESHOLD_MARGIN,
            BARGE_IN_EXTRA_FRAMES,
        )
    }

    /// Feeds audio for calibration without firing wake events, returning the latest raw scores.
    pub fn evaluate_samples(&mut self, samples_16k: &[f32]) -> Result<Vec<(String, f32)>> {
        let _ = self.process_samples_inner(samples_16k, false, 0.0, 0)?;
        Ok(self.last_scores.clone())
    }

    fn process_samples_inner(
        &mut self,
        samples_16k: &[f32],
        allow_trigger: bool,
        threshold_margin: f32,
        extra_frames: usize,
    ) -> Result<Option<WakeEvent>> {
        for &s in samples_16k {
            // openWakeWord expects int16-scaled float32 PCM in [-32768, 32767].
            let scaled = (s * 32767.0).clamp(-32768.0, 32767.0);
            if self.raw_buffer.len() >= MAX_RAW_SAMPLES {
                self.raw_buffer.pop_front();
            }
            self.raw_buffer.push_back(scaled);
            self.pending_samples += 1;

            if self.pending_samples >= CHUNK_SAMPLES && self.raw_buffer.len() >= MEL_INPUT_LEN {
                self.pending_samples = 0;
                if let Some(ev) =
                    self.step_inference(allow_trigger, threshold_margin, extra_frames)?
                {
                    return Ok(Some(ev));
                }
            }
        }
        Ok(None)
    }

    fn step_inference(
        &mut self,
        allow_trigger: bool,
        threshold_margin: f32,
        extra_frames: usize,
    ) -> Result<Option<WakeEvent>> {
        // 1. Mel-spectrogram: [1, 1760] -> [1, 1, frames, 32]
        let skip = self.raw_buffer.len().saturating_sub(MEL_INPUT_LEN);
        for (dst, src) in self.raw_window.iter_mut().zip(self.raw_buffer.iter().skip(skip)) {
            *dst = *src;
        }
        {
            let mel_tensor =
                TensorRef::from_array_view(([1usize, MEL_INPUT_LEN], self.raw_window.as_slice()))
                    .context("failed to build mel input tensor")?;
            let mel_outputs = self
                .mel_session
                .run(ort::inputs![self.mel_input_name.as_str() => mel_tensor])
                .context("melspectrogram inference failed")?;
            let mel_out0 = mel_outputs
                .values()
                .next()
                .context("melspectrogram output[0] missing")?;
            let (_shape, mel_data) = mel_out0
                .try_extract_tensor::<f32>()
                .context("failed to extract melspectrogram output")?;
            self.mel_output_buf.clear();
            if self.mel_output_buf.capacity() < mel_data.len() {
                self.mel_output_buf
                    .reserve(mel_data.len() - self.mel_output_buf.capacity());
            }
            for &v in mel_data {
                self.mel_output_buf.push(transform_mel(v));
            }
        }
        for frame in self.mel_output_buf.as_chunks::<MEL_BINS>().0 {
            let mut row = [0.0f32; MEL_BINS];
            row.copy_from_slice(frame);
            if self.mel_buffer.len() >= MAX_MEL_FRAMES {
                self.mel_buffer.pop_front();
            }
            self.mel_buffer.push_back(row);
        }

        // 2. Speech embedding: [1, 76, 32, 1] -> [1, 1, 1, 96]
        if self.mel_buffer.len() < EMBED_WINDOW_FRAMES {
            return Ok(None);
        }
        let skip = self.mel_buffer.len() - EMBED_WINDOW_FRAMES;
        for (dst, row) in self
            .embedding_window
            .as_chunks_mut::<MEL_BINS>()
            .0
            .iter_mut()
            .zip(self.mel_buffer.iter().skip(skip))
        {
            dst.copy_from_slice(row);
        }
        let emb_feat: Option<[f32; EMBED_DIM]> = {
            let emb_tensor = TensorRef::from_array_view((
                [1usize, EMBED_WINDOW_FRAMES, MEL_BINS, 1],
                self.embedding_window.as_slice(),
            ))
            .context("failed to build embedding input tensor")?;
            let emb_outputs = self
                .emb_session
                .run(ort::inputs![self.emb_input_name.as_str() => emb_tensor])
                .context("embedding inference failed")?;
            let emb_out0 = emb_outputs
                .values()
                .next()
                .context("embedding output[0] missing")?;
            let (_shape, emb_data) = emb_out0
                .try_extract_tensor::<f32>()
                .context("failed to extract embedding output")?;
            if let Some(src) = emb_data.get(..EMBED_DIM) {
                let mut feat = [0.0f32; EMBED_DIM];
                feat.copy_from_slice(src);
                Some(feat)
            } else {
                None
            }
        };
        if let Some(feat) = emb_feat {
            if self.feature_buffer.len() >= MAX_FEATURE_FRAMES {
                self.feature_buffer.pop_front();
            }
            self.feature_buffer.push_back(feat);
        }

        // 3. Classifier: [1, 16, 96] -> [1, 1]
        if self.feature_buffer.len() < CLASSIFIER_WINDOW {
            return Ok(None);
        }
        let skip_f = self.feature_buffer.len() - CLASSIFIER_WINDOW;
        for (dst, vec) in self
            .classifier_window
            .as_chunks_mut::<EMBED_DIM>()
            .0
            .iter_mut()
            .zip(self.feature_buffer.iter().skip(skip_f))
        {
            dst.copy_from_slice(vec);
        }
        let consecutive_required = self.consecutive_required.saturating_add(extra_frames);
        let mut triggered: Option<(usize, f32)> = None;
        {
            let WakeWordDetector {
                classifiers,
                classifier_window,
                last_scores,
                ..
            } = self;
            let window = classifier_window.as_slice();
            for (idx, classifier) in classifiers.iter_mut().enumerate() {
                let score: f32 = {
                    let cls_tensor = TensorRef::from_array_view((
                        [1usize, CLASSIFIER_WINDOW, EMBED_DIM],
                        window,
                    ))
                    .context("failed to build classifier input tensor")?;
                    let cls_outputs = classifier
                        .session
                        .run(ort::inputs![classifier.input_name.as_str() => cls_tensor])
                        .context("wake-word classifier inference failed")?;
                    let cls_out0 = cls_outputs
                        .values()
                        .next()
                        .context("wake-word classifier output[0] missing")?;
                    let (_shape, score_data) = cls_out0
                        .try_extract_tensor::<f32>()
                        .context("failed to extract wake-word score")?;
                    score_data.first().copied().unwrap_or(0.0)
                };
                if let Some(slot) = last_scores.get_mut(idx) {
                    slot.1 = score;
                }
                if allow_trigger {
                    // For the bare-word alias (idx > 0), require a high-confidence floor
                    // for direct unverified triggers so lowering `jarvis_alias_threshold`
                    // never causes false triggers on similar-sounding words. Lower scores
                    // are verified through Whisper via `soft_candidate()`.
                    let base_threshold = if idx > 0 {
                        classifier.threshold.max(0.50)
                    } else {
                        classifier.threshold
                    };
                    let effective_threshold =
                        (base_threshold + threshold_margin).clamp(0.0, 0.995);
                    if score >= effective_threshold {
                        classifier.consecutive_hits =
                            classifier.consecutive_hits.saturating_add(1);
                    } else {
                        classifier.consecutive_hits = 0;
                    }
                    if classifier.consecutive_hits >= consecutive_required
                        && triggered.is_none_or(|(_, best)| score > best)
                    {
                        triggered = Some((idx, score));
                    }
                }
            }
        }
        let cooldown_ok = self
            .last_trigger
            .map(|t| t.elapsed() >= self.cooldown)
            .unwrap_or(true);

        if let Some((idx, score)) = triggered
            && cooldown_ok
        {
            let label = self
                .classifiers
                .get(idx)
                .map(|c| c.label.clone())
                .unwrap_or_else(|| "Wake word".to_string());
            tracing::info!(score, wake_word = %label, "wake word detected");
            self.reset();
            self.last_trigger = Some(Instant::now());
            return Ok(Some(WakeEvent { score, label }));
        }

        Ok(None)
    }
}
