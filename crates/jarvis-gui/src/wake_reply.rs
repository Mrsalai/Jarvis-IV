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

/// Spoken acknowledgements when J.A.R.V.I.S. starts executing a PC/desktop tool.
pub const ACTION_ACKNOWLEDGEMENTS: &[&str] = &[
    "On it, sir.",
    "Right away, sir.",
    "One moment, sir.",
    "Certainly, sir.",
    "Handling that now, sir.",
    "Working on it, sir.",
];

/// Picks a random wake-word or action acknowledgement without repeating the previous one.
#[derive(Debug, Default, Clone)]
pub struct WakeGreeter {
    last_index: Option<usize>,
    last_action_index: Option<usize>,
}

fn pick_non_repeating(len: usize, last: &mut Option<usize>) -> usize {
    let index = if len <= 1 {
        0
    } else if let Some(prev) = *last {
        let pick = fastrand::usize(..len - 1);
        if pick >= prev { pick + 1 } else { pick }
    } else {
        fastrand::usize(..len)
    };
    *last = Some(index);
    index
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
        let index = pick_non_repeating(len, &mut self.last_index);
        WAKE_ACKNOWLEDGEMENTS.get(index).copied().unwrap_or("Yes, sir?")
    }

    /// Returns the next spoken acknowledgement for starting a PC action,
    /// guaranteed to differ from the immediately preceding one.
    pub fn next_action_ack(&mut self) -> &'static str {
        let len = ACTION_ACKNOWLEDGEMENTS.len();
        if len == 0 {
            return "On it, sir.";
        }
        let index = pick_non_repeating(len, &mut self.last_action_index);
        ACTION_ACKNOWLEDGEMENTS
            .get(index)
            .copied()
            .unwrap_or("On it, sir.")
    }
}
