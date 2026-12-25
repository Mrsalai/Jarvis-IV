//! Detects when an assistant reply expects a spoken follow-up from the user.

/// Returns true when J.A.R.V.I.S.'s reply is a question or otherwise expects
/// the user to answer or continue the conversation.
pub fn reply_expects_follow_up(reply: &str) -> bool {
    let trimmed = reply.trim();
    if trimmed.is_empty() {
        return false;
    }
    if has_question_mark_outside_urls(trimmed) {
        return true;
    }

    let normalized = normalize(reply);
    let padded = format!(" {normalized} ");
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
        "allow or deny",
        "yes to allow",
        "no to deny",
    ];
    FOLLOW_UP_CUES.iter().any(|cue| {
        let mut pat = String::with_capacity(cue.len() + 2);
        pat.push(' ');
        pat.push_str(cue);
        pat.push(' ');
        padded.contains(&pat)
    })
}

fn has_question_mark_outside_urls(text: &str) -> bool {
    for token in text.split_whitespace() {
        let lower = token.to_ascii_lowercase();
        if lower.starts_with("http://")
            || lower.starts_with("https://")
            || lower.starts_with("www.")
        {
            continue;
        }
        if token.contains('?') {
            return true;
        }
    }
    false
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
