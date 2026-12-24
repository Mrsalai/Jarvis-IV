//! Detects when an assistant reply expects a spoken follow-up from the user.

/// Returns true when J.A.R.V.I.S.'s reply is a question or otherwise expects
/// the user to answer or continue the conversation.
pub fn reply_expects_follow_up(reply: &str) -> bool {
    let trimmed = reply.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.contains('?') {
        return true;
    }

    let normalized = normalize(reply);
    const FOLLOW_UP_CUES: &[&str] = &[
        "let me know",
        "tell me",
        "say yes",
        "say no",
        "please confirm",
        "please provide",
        "please specify",
        "please tell",
        "do you want",
        "would you like",
        "shall i",
        "should i",
        "can i help",
        "may i help",
        "which one",
        "which option",
        "choose one",
        "pick one",
        "select one",
        "anything else",
        "is there anything",
        "how can i help",
        "how may i help",
        "waiting for your",
        "awaiting your",
        "your answer",
        "your response",
        "reply with",
        "respond with",
        "what would you like",
        "what do you want",
        "do you want me to",
        "would you like me to",
        "allow or deny",
        "yes to allow",
        "no to deny",
    ];
    FOLLOW_UP_CUES
        .iter()
        .any(|cue| normalized.contains(cue))
}

fn normalize(input: &str) -> String {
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
