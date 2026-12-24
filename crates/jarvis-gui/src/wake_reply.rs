//! Randomized J.A.R.V.I.S. spoken acknowledgements triggered by the wake word.

/// Spoken wake-word acknowledgements, varied so J.A.R.V.I.S. never repeats the
/// exact same line on consecutive wake-ups.
pub const WAKE_ACKNOWLEDGEMENTS: &[&str] = &[
    "Yes, sir?",
    "At your service, sir.",
    "Yes, sir. How may I help?",
    "Right here, sir.",
    "Standing by, sir.",
    "Listening, sir.",
    "Yes, sir. Go ahead.",
    "How may I assist you, sir?",
    "Ready when you are, sir.",
    "Yes, sir. What do you need?",
];

/// Picks a random wake-word acknowledgement without repeating the previous one.
#[derive(Debug, Default, Clone)]
pub struct WakeGreeter {
    last_index: Option<usize>,
}

/// Normalizes a transcript for simple spoken-command matching.
fn normalize_phrase(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut pending_space = false;
    for ch in input.chars().flat_map(char::to_lowercase) {
        if ch.is_alphanumeric() {
            if pending_space && !out.is_empty() {
                out.push(' ');
            }
            out.push(ch);
            pending_space = false;
        } else {
            pending_space = true;
        }
    }
    out
}

/// Returns true when a transcript is a sleep phrase that should stop listening
/// and hide the floating HUD.
pub fn is_sleep_phrase(input: &str) -> bool {
    let phrase = normalize_phrase(input);
    matches!(
        phrase.as_str(),
        "goodbye"
            | "good bye"
            | "goodbye jarvis"
            | "jarvis goodbye"
            | "good bye jarvis"
            | "jarvis good bye"
            | "bye"
            | "bye bye"
            | "bye jarvis"
            | "jarvis bye"
            | "thank you"
            | "thankyou"
            | "thanks"
            | "thank you jarvis"
            | "jarvis thank you"
            | "thanks jarvis"
            | "jarvis thanks"
            | "that s all"
            | "that s all jarvis"
            | "sleep"
            | "go to sleep"
            | "jarvis sleep"
    )
}

impl WakeGreeter {
    /// Creates a fresh greeter with no previous selection.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the next spoken acknowledgement, guaranteed to differ from the
    /// immediately preceding one whenever more than one phrase is configured.
    pub fn next_reply(&mut self) -> &'static str {
        let len = WAKE_ACKNOWLEDGEMENTS.len();
        if len == 0 {
            return "Yes, sir?";
        }

        let index = if len == 1 {
            0
        } else if let Some(last) = self.last_index {
            // Pick uniformly from every phrase except the previous one.
            let pick = fastrand::usize(..len - 1);
            if pick >= last { pick + 1 } else { pick }
        } else {
            fastrand::usize(..len)
        };

        self.last_index = Some(index);
        WAKE_ACKNOWLEDGEMENTS.get(index).copied().unwrap_or("Yes, sir?")
    }
}
