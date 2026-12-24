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

pub use jarvis_voice::is_sleep_phrase;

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
