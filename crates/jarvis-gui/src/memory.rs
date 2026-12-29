//! Hybrid cross-session long-term memory and local auto-learning for J.A.R.V.I.S.
//!
//! Stores facts, preferences, corrections, workflows, and repeated app/window
//! habits in a crash-safe SQLite database (`memory/jarvis.db`) with FTS5 BM25
//! full-text search (Porter stemmer) and optional local ONNX semantic embeddings
//! (`models/embeddings/all-MiniLM-L6-v2/`). Automatically migrates any legacy
//! `memory/memories.json` file on first open.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crossbeam_channel::Sender;
use ort::session::Session;
use ort::value::Tensor;
use rig_core::completion::ToolDefinition;
use rig_core::message::ToolName;
use rig_core::serve::ErasedHandler;
use rig_core::tool::{DynamicTool, Scope, ToolContext, ToolExecutionError, ToolOutput, Touches};
use rig_core::wasm_compat::WasmBoxedFuture;
use rig_ecs::prelude::*;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokenizers::Tokenizer;

use crate::agent_bridge::AgentEvent;
use crate::settings_io::non_empty_file;

const MAX_CONTENT_CHARS: usize = 220;
const HABIT_PROMOTION_THRESHOLD: u32 = 3;
const EMBED_MAX_TOKENS: usize = 128;
const EMBEDDER_IDLE_UNLOAD: Duration = Duration::from_secs(180);

/// Category of a persisted cross-session memory entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryCategory {
    Preference,
    Fact,
    Correction,
    Workflow,
    Habit,
}

impl MemoryCategory {
    /// Short human-readable label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Preference => "Preference",
            Self::Fact => "Fact",
            Self::Correction => "Rule",
            Self::Workflow => "Workflow",
            Self::Habit => "Habit",
        }
    }

    fn as_db_str(self) -> &'static str {
        match self {
            Self::Preference => "preference",
            Self::Fact => "fact",
            Self::Correction => "correction",
            Self::Workflow => "workflow",
            Self::Habit => "habit",
        }
    }

    /// Parses a category string from tool arguments or database rows, defaulting to [`Self::Fact`].
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "preference" | "pref" => Self::Preference,
            "correction" | "rule" => Self::Correction,
            "workflow" => Self::Workflow,
            "habit" => Self::Habit,
            _ => Self::Fact,
        }
    }

    fn base_weight(self) -> f32 {
        match self {
            Self::Correction => 3.0,
            Self::Preference => 2.5,
            Self::Fact => 2.0,
            Self::Workflow => 1.8,
            Self::Habit => 1.2,
        }
    }
}

/// Origin of a memory entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemorySource {
    AutoLearned,
    AgentTool,
    Manual,
}

impl MemorySource {
    /// Short source label displayed in Settings.
    pub fn label(self) -> &'static str {
        match self {
            Self::AutoLearned => "auto",
            Self::AgentTool => "agent",
            Self::Manual => "manual",
        }
    }

    fn as_db_str(self) -> &'static str {
        match self {
            Self::AutoLearned => "auto_learned",
            Self::AgentTool => "agent_tool",
            Self::Manual => "manual",
        }
    }

    fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "agent_tool" | "agent" => Self::AgentTool,
            "manual" => Self::Manual,
            _ => Self::AutoLearned,
        }
    }
}

/// One persisted long-term memory entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub id: u64,
    pub category: MemoryCategory,
    pub key: String,
    pub content: String,
    pub source: MemorySource,
    pub confidence: f32,
    pub reinforcements: u32,
    pub pinned: bool,
    pub created_unix: u64,
    pub updated_unix: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct LegacyHabitCounter {
    action_key: String,
    display_label: String,
    count: u32,
    last_unix: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
struct LegacyMemoryStoreFile {
    entries: Vec<MemoryEntry>,
    habits: Vec<LegacyHabitCounter>,
}

/// Outcome of running local auto-learning on a user utterance.
#[derive(Debug, Clone, Default)]
pub struct AutoLearnOutcome {
    pub learned: Vec<MemoryEntry>,
    pub forgotten: usize,
}

/// Returns true when `text` looks like it contains a password, API key, or opaque token.
pub fn contains_sensitive_secret(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    const TOKEN_PREFIXES: &[&str] = &[
        "sk-",
        "ghp_",
        "gho_",
        "github_pat_",
        "xoxb-",
        "xoxp-",
    ];
    for token in text.split_whitespace() {
        let trimmed = token.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
        let tok_lower = trimmed.to_ascii_lowercase();
        if TOKEN_PREFIXES
            .iter()
            .any(|p| tok_lower.starts_with(p) && tok_lower.len() >= p.len() + 8)
        {
            return true;
        }
    }
    // Check "bearer <token>" on a word boundary.
    if let Some(idx) = lower.find("bearer ") {
        let preceded_ok = idx == 0
            || !lower
                .get(..idx)
                .and_then(|s| s.chars().next_back())
                .is_some_and(char::is_alphanumeric);
        let after = lower.get(idx + 7..).unwrap_or("").trim_start();
        if preceded_ok && !after.is_empty() {
            return true;
        }
    }
    // Require case-sensitive Google API key prefix ("AIza") on a token >= 30 chars
    // so ordinary names like "Faiza" never trigger false positives.
    if text.contains("AIza")
        && text.split_whitespace().any(|tok| {
            let trimmed = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
            trimmed.starts_with("AIza") && trimmed.len() >= 30
        })
    {
        return true;
    }

    const LABELS: &[&str] = &[
        "password",
        "passcode",
        "secret key",
        "api key",
        "api_key",
        "access token",
        "private key",
        "credit card",
    ];
    if LABELS.iter().any(|l| lower.contains(l)) {
        return true;
    }
    if lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|word| word == "ssn")
    {
        return true;
    }

    for token in text.split_whitespace() {
        let tok_lower = token.to_ascii_lowercase();
        if tok_lower.starts_with("http://")
            || tok_lower.starts_with("https://")
            || tok_lower.starts_with("file://")
            || token.contains('/')
            || token.contains('\\')
        {
            continue;
        }
        let trimmed = token.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
        if trimmed.len() >= 32
            && trimmed.chars().all(|c| {
                c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '+' | '=')
            })
            && trimmed.chars().any(|c| c.is_ascii_alphabetic())
            && trimmed.chars().any(|c| c.is_ascii_digit())
        {
            return true;
        }
    }

    false
}

/// Encodes an `f32` embedding vector as little-endian bytes for SQLite `BLOB` storage.
pub fn encode_embedding(vec: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 4);
    for &v in vec {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Decodes little-endian bytes from a SQLite `BLOB` back into an `f32` embedding vector.
pub fn decode_embedding(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

/// Computes cosine similarity (dot product for L2-normalized vectors) between two embeddings.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = (norm_a * norm_b).sqrt();
    if denom <= 1e-6 { 0.0 } else { dot / denom }
}

fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn normalize_content(raw: &str) -> String {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::with_capacity(collapsed.len().min(MAX_CONTENT_CHARS));
    for (idx, ch) in collapsed.chars().enumerate() {
        if idx >= MAX_CONTENT_CHARS {
            break;
        }
        out.push(ch);
    }
    out.trim().to_owned()
}

fn slugify_key(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_sep = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !prev_sep && !out.is_empty() {
            out.push('-');
            prev_sep = true;
        }
        if out.len() >= 48 {
            break;
        }
    }
    out.trim_matches('-').to_owned()
}

fn tokenize(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 2)
        .map(str::to_ascii_lowercase)
        .collect()
}

fn build_fts_query(query: &str) -> Option<String> {
    let tokens: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 2)
        .take(12)
        .map(|w| format!("{}*", w.to_ascii_lowercase()))
        .collect();
    if tokens.is_empty() {
        None
    } else {
        Some(tokens.join(" OR "))
    }
}

fn jaccard_similarity(a: &str, b: &str) -> f32 {
    let set_a = tokenize(a);
    let set_b = tokenize(b);
    if set_a.is_empty() || set_b.is_empty() {
        return 0.0;
    }
    let inter = set_a.intersection(&set_b).count() as f32;
    let union = set_a.union(&set_b).count() as f32;
    if union <= 0.0 { 0.0 } else { inter / union }
}

fn overlap_ratio_tokens(query_tokens: &HashSet<String>, content: &str) -> f32 {
    if query_tokens.is_empty() {
        return 0.0;
    }
    let c = tokenize(content);
    let hits = query_tokens.intersection(&c).count() as f32;
    hits / (query_tokens.len() as f32)
}

fn strip_prefix_case_insensitive<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    let lower = text.to_ascii_lowercase();
    if !lower.starts_with(prefix) {
        return None;
    }
    let byte_len = prefix.len();
    text.get(byte_len..).map(str::trim)
}

fn is_transient_phrase(lower: &str) -> bool {
    const IGNORED: &[&str] = &[
        "stop talking",
        "stop listening",
        "stop spotify",
        "stop music",
        "stop the music",
        "never mind",
        "nevermind",
        "be quiet",
    ];
    IGNORED.iter().any(|p| lower.contains(p))
}

fn split_sentences(text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut chars = text.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        let is_break = matches!(ch, '!' | '?' | ';' | '\n')
            || (ch == '.'
                && chars
                    .peek()
                    .is_none_or(|&(_, next)| next.is_whitespace()));
        if is_break {
            if let Some(slice) = text.get(start..idx) {
                let trimmed = slice.trim();
                if !trimmed.is_empty() {
                    parts.push(trimmed);
                }
            }
            start = idx + ch.len_utf8();
        }
    }
    if let Some(tail) = text.get(start..) {
        let trimmed = tail.trim();
        if !trimmed.is_empty() {
            parts.push(trimmed);
        }
    }
    parts
}

struct LocalEmbedder {
    session: Session,
    tokenizer: Tokenizer,
    has_token_type_ids: bool,
}

impl LocalEmbedder {
    fn try_load(dir: &Path) -> Option<Self> {
        let onnx_path = dir.join("model_quantized.onnx");
        let tok_path = dir.join("tokenizer.json");
        if !non_empty_file(&onnx_path) || !non_empty_file(&tok_path) {
            return None;
        }
        let tokenizer = Tokenizer::from_file(&tok_path).ok()?;
        let session = jarvis_voice::ort_env::build_cpu_session(&onnx_path, Some(2)).ok()?;
        let has_token_type_ids = session
            .inputs()
            .iter()
            .any(|input| input.name() == "token_type_ids");
        Some(Self {
            session,
            tokenizer,
            has_token_type_ids,
        })
    }

    fn embed(&mut self, text: &str) -> Option<Vec<f32>> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return None;
        }
        let encoding = self.tokenizer.encode(trimmed, true).ok()?;
        let raw_ids = encoding.get_ids();
        let raw_mask = encoding.get_attention_mask();
        let seq_len = raw_ids.len().min(raw_mask.len()).min(EMBED_MAX_TOKENS);
        if seq_len == 0 {
            return None;
        }
        let ids: Vec<i64> = raw_ids.iter().take(seq_len).map(|&v| v as i64).collect();
        let mask: Vec<i64> = raw_mask.iter().take(seq_len).map(|&v| v as i64).collect();

        let ids_t = Tensor::from_array(([1usize, seq_len], ids)).ok()?;
        let mask_t = Tensor::from_array(([1usize, seq_len], mask.clone())).ok()?;

        let outputs = if self.has_token_type_ids {
            let type_ids = vec![0i64; seq_len];
            let type_t = Tensor::from_array(([1usize, seq_len], type_ids)).ok()?;
            self.session
                .run(ort::inputs![
                    "input_ids" => ids_t,
                    "attention_mask" => mask_t,
                    "token_type_ids" => type_t
                ])
                .ok()?
        } else {
            self.session
                .run(ort::inputs![
                    "input_ids" => ids_t,
                    "attention_mask" => mask_t
                ])
                .ok()?
        };

        let (_, first_out) = outputs.iter().next()?;
        let (shape, data) = first_out.try_extract_tensor::<f32>().ok()?;
        let hidden = shape.last().copied().unwrap_or(0).max(0) as usize;
        if hidden == 0 {
            return None;
        }

        let mut pooled = vec![0.0f32; hidden];
        let mut mask_sum = 0.0f32;
        if shape.len() == 3 {
            for (t, &m) in mask.iter().enumerate() {
                if m == 0 {
                    continue;
                }
                mask_sum += 1.0;
                let offset = t.saturating_mul(hidden);
                for (h, acc) in pooled.iter_mut().enumerate() {
                    if let Some(&val) = data.get(offset.saturating_add(h)) {
                        *acc += val;
                    }
                }
            }
        } else if data.len() >= hidden {
            mask_sum = 1.0;
            for (h, acc) in pooled.iter_mut().enumerate() {
                if let Some(&val) = data.get(h) {
                    *acc = val;
                }
            }
        }

        if mask_sum <= 0.0 {
            return None;
        }
        let mut norm_sq = 0.0f32;
        for v in &mut pooled {
            *v /= mask_sum;
            norm_sq += *v * *v;
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-6 {
            for v in &mut pooled {
                *v /= norm;
            }
        }
        Some(pooled)
    }
}

struct JarvisMemory {
    conn: Connection,
    is_persistent: bool,
    max_entries: usize,
    embedding_dir: Option<PathBuf>,
    embedding_available: bool,
    embedder: Option<LocalEmbedder>,
    embedder_last_used: Option<Instant>,
    backfilled: bool,
    generation: u64,
    cached_embeddings: Option<Vec<(u64, Vec<f32>)>>,
}

fn embedding_files_present(dir: &Path) -> bool {
    non_empty_file(&dir.join("model_quantized.onnx")) && non_empty_file(&dir.join("tokenizer.json"))
}

impl JarvisMemory {
    fn open(
        db_path: PathBuf,
        legacy_json_path: Option<PathBuf>,
        embedding_dir: Option<PathBuf>,
        max_entries: usize,
    ) -> Self {
        if let Some(parent) = db_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let (conn, is_persistent) = match Connection::open(&db_path) {
            Ok(c) => (c, true),
            Err(_) => (
                Connection::open_in_memory().unwrap_or_else(|_| panic_free_dummy_conn()),
                false,
            ),
        };
        init_schema(&conn);

        let embedding_available = embedding_dir.as_deref().is_some_and(embedding_files_present);
        let mut mem = Self {
            conn,
            is_persistent,
            max_entries: max_entries.max(10),
            embedding_dir,
            embedding_available,
            embedder: None,
            embedder_last_used: None,
            backfilled: false,
            generation: 0,
            cached_embeddings: None,
        };

        if mem.is_persistent
            && mem.len() == 0
            && let Some(json_path) = legacy_json_path
            && json_path.is_file()
        {
            mem.migrate_legacy_json(&json_path);
        }
        mem
    }

    fn bump_generation(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.cached_embeddings = None;
    }

    fn bump_generation_keep_embeddings(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }

    fn ensure_embedder(&mut self) -> Option<&mut LocalEmbedder> {
        if !self.embedding_available {
            return None;
        }
        if self.embedder.is_none() {
            let dir = self.embedding_dir.as_deref()?;
            let loaded = LocalEmbedder::try_load(dir)?;
            self.embedder = Some(loaded);
            if !self.backfilled {
                self.backfill_embeddings();
                self.backfilled = true;
            }
        }
        self.embedder_last_used = Some(Instant::now());
        self.embedder.as_mut()
    }

    fn unload_idle_embedder(&mut self) {
        if self.embedder.is_some()
            && self
                .embedder_last_used
                .is_some_and(|t| t.elapsed() >= EMBEDDER_IDLE_UNLOAD)
        {
            self.embedder = None;
            self.embedder_last_used = None;
        }
    }

    fn migrate_legacy_json(&mut self, json_path: &Path) {
        let Ok(raw) = std::fs::read_to_string(json_path) else {
            return;
        };
        let Ok(legacy) = serde_json::from_str::<LegacyMemoryStoreFile>(&raw) else {
            return;
        };
        let Ok(tx) = self.conn.unchecked_transaction() else {
            return;
        };
        let mut migrated_any = false;
        for entry in legacy.entries {
            if contains_sensitive_secret(&entry.content) {
                continue;
            }
            if tx
                .execute(
                    "INSERT INTO memories (category, key, content, source, confidence, reinforcements, pinned, created_unix, updated_unix, embedding)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, NULL)",
                    params![
                        entry.category.as_db_str(),
                        entry.key,
                        entry.content,
                        entry.source.as_db_str(),
                        entry.confidence as f64,
                        entry.reinforcements as i64,
                        if entry.pinned { 1i64 } else { 0i64 },
                        entry.created_unix as i64,
                        entry.updated_unix as i64,
                    ],
                )
                .is_ok()
            {
                migrated_any = true;
            }
        }
        for habit in legacy.habits {
            let _ = tx.execute(
                "INSERT OR IGNORE INTO habits (action_key, display_label, count, last_unix)
                 VALUES (?1, ?2, ?3, ?4)",
                params![
                    habit.action_key,
                    habit.display_label,
                    habit.count as i64,
                    habit.last_unix as i64,
                ],
            );
        }
        if tx.commit().is_ok() {
            if migrated_any {
                self.bump_generation();
            }
            // Rename legacy JSON after migration so Clear All + restart never resurrects it.
            let _ = std::fs::rename(json_path, json_path.with_extension("json.migrated"));
        }
    }

    fn pending_embedding_rows(&self) -> Vec<(i64, String)> {
        self.conn
            .prepare("SELECT id, content FROM memories WHERE embedding IS NULL")
            .ok()
            .and_then(|mut stmt| {
                stmt.query_map([], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)))
                    .ok()
                    .map(|rows| rows.filter_map(Result::ok).collect())
            })
            .unwrap_or_default()
    }

    fn apply_embedding_updates(&mut self, updates: Vec<(i64, Vec<u8>)>) {
        if updates.is_empty() {
            return;
        }
        let committed = if let Ok(tx) = self.conn.unchecked_transaction() {
            for (id, blob) in updates {
                let _ = tx.execute(
                    "UPDATE memories SET embedding = ?1 WHERE id = ?2",
                    params![blob, id],
                );
            }
            tx.commit().is_ok()
        } else {
            false
        };
        if committed {
            self.bump_generation();
        }
    }

    fn backfill_embeddings(&mut self) {
        let Some(mut embedder) = self.embedder.take() else {
            return;
        };
        let pending = self.pending_embedding_rows();
        let updates: Vec<(i64, Vec<u8>)> = pending
            .into_iter()
            .filter_map(|(id, content)| {
                embedder
                    .embed(&content)
                    .map(|vec| (id, encode_embedding(&vec)))
            })
            .collect();
        self.apply_embedding_updates(updates);
        self.embedder = Some(embedder);
    }

    fn ensure_embedding_cache(&mut self) {
        if self.cached_embeddings.is_some() {
            return;
        }
        let rows = self
            .conn
            .prepare("SELECT id, embedding FROM memories WHERE embedding IS NOT NULL")
            .ok()
            .and_then(|mut stmt| {
                stmt.query_map([], |row| {
                    let id = row.get::<_, i64>(0).unwrap_or(0).max(0) as u64;
                    let blob: Vec<u8> = row.get(1)?;
                    Ok((id, decode_embedding(&blob)))
                })
                .ok()
                .map(|r| {
                    r.filter_map(Result::ok)
                        .filter(|(_, v)| !v.is_empty())
                        .collect()
                })
            })
            .unwrap_or_default();
        self.cached_embeddings = Some(rows);
    }

    fn len(&self) -> usize {
        self.conn
            .query_row("SELECT COUNT(*) FROM memories", [], |row| {
                row.get::<_, i64>(0)
            })
            .ok()
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(0)
    }

    fn load_entries_meta(&self) -> Vec<MemoryEntry> {
        let Ok(mut stmt) = self.conn.prepare(
            "SELECT id, category, key, content, source, confidence, reinforcements, pinned, created_unix, updated_unix
             FROM memories
             ORDER BY pinned DESC, updated_unix DESC",
        ) else {
            return Vec::new();
        };
        let Ok(rows) = stmt.query_map([], |row| {
            let id = row.get::<_, i64>(0).unwrap_or(0).max(0) as u64;
            let cat_raw: String = row.get(1)?;
            let key: String = row.get(2)?;
            let content: String = row.get(3)?;
            let src_raw: String = row.get(4)?;
            let confidence = row.get::<_, f64>(5).unwrap_or(0.8) as f32;
            let reinforcements = row.get::<_, i64>(6).unwrap_or(1).max(1) as u32;
            let pinned = row.get::<_, i64>(7).unwrap_or(0) != 0;
            let created_unix = row.get::<_, i64>(8).unwrap_or(0).max(0) as u64;
            let updated_unix = row.get::<_, i64>(9).unwrap_or(0).max(0) as u64;
            Ok(MemoryEntry {
                id,
                category: MemoryCategory::parse(&cat_raw),
                key,
                content,
                source: MemorySource::parse(&src_raw),
                confidence,
                reinforcements,
                pinned,
                created_unix,
                updated_unix,
            })
        }) else {
            return Vec::new();
        };
        rows.filter_map(Result::ok).collect()
    }

    fn snapshot_entries(&self) -> Vec<MemoryEntry> {
        self.load_entries_meta()
    }

    fn prune(&mut self) {
        let count = self.len();
        if count <= self.max_entries {
            return;
        }
        let excess = (count - self.max_entries) as i64;
        if self
            .conn
            .execute(
                "DELETE FROM memories WHERE id IN (
                    SELECT id FROM memories WHERE pinned = 0
                    ORDER BY reinforcements ASC, updated_unix ASC
                    LIMIT ?1
                )",
                params![excess],
            )
            .is_ok_and(|n| n > 0)
        {
            self.bump_generation();
        }
    }

    fn find_by_key(&self, key: &str) -> Option<MemoryEntry> {
        if key.is_empty() {
            return None;
        }
        self.conn
            .query_row(
                "SELECT id, category, key, content, source, confidence, reinforcements, pinned, created_unix, updated_unix
                 FROM memories WHERE key = ?1 LIMIT 1",
                params![key],
                |row| {
                    let id = row.get::<_, i64>(0).unwrap_or(0).max(0) as u64;
                    let cat_raw: String = row.get(1)?;
                    let key: String = row.get(2)?;
                    let content: String = row.get(3)?;
                    let src_raw: String = row.get(4)?;
                    let confidence = row.get::<_, f64>(5).unwrap_or(0.8) as f32;
                    let reinforcements = row.get::<_, i64>(6).unwrap_or(1).max(1) as u32;
                    let pinned = row.get::<_, i64>(7).unwrap_or(0) != 0;
                    let created_unix = row.get::<_, i64>(8).unwrap_or(0).max(0) as u64;
                    let updated_unix = row.get::<_, i64>(9).unwrap_or(0).max(0) as u64;
                    Ok(MemoryEntry {
                        id,
                        category: MemoryCategory::parse(&cat_raw),
                        key,
                        content,
                        source: MemorySource::parse(&src_raw),
                        confidence,
                        reinforcements,
                        pinned,
                        created_unix,
                        updated_unix,
                    })
                },
            )
            .ok()
    }

    fn upsert(
        &mut self,
        category: MemoryCategory,
        explicit_key: Option<&str>,
        raw_content: &str,
        source: MemorySource,
        pinned: bool,
    ) -> Result<MemoryEntry, String> {
        self.upsert_inner(category, explicit_key, raw_content, source, pinned)
            .map(|(entry, _)| entry)
    }

    fn upsert_inner(
        &mut self,
        category: MemoryCategory,
        explicit_key: Option<&str>,
        raw_content: &str,
        source: MemorySource,
        pinned: bool,
    ) -> Result<(MemoryEntry, bool), String> {
        let content = normalize_content(raw_content);
        if content.is_empty() {
            return Err("Memory content cannot be empty.".to_owned());
        }
        if contains_sensitive_secret(&content) {
            return Err("Refused to store sensitive secret or credential.".to_owned());
        }

        let key = explicit_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_else(|| slugify_key(&content));
        let now = now_unix();
        let new_emb = self.ensure_embedder().and_then(|e| e.embed(&content));
        let new_emb_blob = new_emb.as_deref().map(encode_embedding);

        let existing = if let Some(entry) = self.find_by_key(&key) {
            Some(entry)
        } else if let Some(nv) = new_emb.as_deref() {
            self.ensure_embedding_cache();
            let emb_match_id = self.cached_embeddings.as_ref().and_then(|rows| {
                rows.iter()
                    .find(|(_, ev)| cosine_similarity(nv, ev) >= 0.90)
                    .map(|(id, _)| *id)
            });
            self.load_entries_meta().into_iter().find(|e| {
                (e.category == category && jaccard_similarity(&e.content, &content) >= 0.75)
                    || emb_match_id == Some(e.id)
            })
        } else {
            self.load_entries_meta()
                .into_iter()
                .find(|e| e.category == category && jaccard_similarity(&e.content, &content) >= 0.75)
        };

        let (saved, changed) = if let Some(mut entry) = existing {
            if entry.pinned && source == MemorySource::AutoLearned {
                // Never overwrite manually pinned entries via auto-learning.
                return Ok((entry, false));
            }
            entry.category = category;
            entry.content = content;
            entry.reinforcements = entry.reinforcements.saturating_add(1);
            entry.confidence = (entry.confidence + 0.1).min(1.0);
            entry.updated_unix = now;
            if pinned {
                entry.pinned = true;
            }
            if source == MemorySource::Manual {
                entry.source = MemorySource::Manual;
            }
            self.conn
                .execute(
                    "UPDATE memories
                     SET category = ?1, content = ?2, source = ?3, confidence = ?4, reinforcements = ?5,
                         pinned = ?6, updated_unix = ?7, embedding = COALESCE(?8, embedding)
                     WHERE id = ?9",
                    params![
                        entry.category.as_db_str(),
                        entry.content,
                        entry.source.as_db_str(),
                        entry.confidence as f64,
                        entry.reinforcements as i64,
                        if entry.pinned { 1i64 } else { 0i64 },
                        entry.updated_unix as i64,
                        new_emb_blob,
                        entry.id as i64,
                    ],
                )
                .map_err(|err| format!("failed to update memory: {err}"))?;
            (entry, true)
        } else {
            let confidence = match source {
                MemorySource::Manual => 1.0f32,
                MemorySource::AgentTool => 0.9f32,
                MemorySource::AutoLearned => 0.75f32,
            };
            self.conn
                .execute(
                    "INSERT INTO memories (category, key, content, source, confidence, reinforcements, pinned, created_unix, updated_unix, embedding)
                     VALUES (?1, ?2, ?3, ?4, ?5, 1, ?6, ?7, ?8, ?9)",
                    params![
                        category.as_db_str(),
                        key,
                        content,
                        source.as_db_str(),
                        confidence as f64,
                        if pinned { 1i64 } else { 0i64 },
                        now as i64,
                        now as i64,
                        new_emb_blob,
                    ],
                )
                .map_err(|err| format!("failed to insert memory: {err}"))?;
            let id = self.conn.last_insert_rowid().max(0) as u64;
            (
                MemoryEntry {
                    id,
                    category,
                    key,
                    content,
                    source,
                    confidence,
                    reinforcements: 1,
                    pinned,
                    created_unix: now,
                    updated_unix: now,
                },
                true,
            )
        };

        self.bump_generation();
        self.prune();
        Ok((saved, changed))
    }

    fn fts_scores(&self, query: &str) -> HashMap<u64, f32> {
        let mut scores = HashMap::new();
        let Some(fts_query) = build_fts_query(query) else {
            return scores;
        };
        let Ok(mut stmt) = self
            .conn
            .prepare("SELECT rowid, -bm25(memories_fts) FROM memories_fts WHERE memories_fts MATCH ?1")
        else {
            return scores;
        };
        let Ok(rows) = stmt.query_map(params![fts_query], |row| {
            let id = row.get::<_, i64>(0).unwrap_or(0).max(0) as u64;
            let raw = row.get::<_, f64>(1).unwrap_or(0.0) as f32;
            Ok((id, raw))
        }) else {
            return scores;
        };
        for row in rows.filter_map(Result::ok) {
            let norm = row.1.max(0.0) / (1.0 + row.1.max(0.0));
            scores.insert(row.0, norm);
        }
        scores
    }

    fn forget(&mut self, query_or_id: &str) -> usize {
        let trimmed = query_or_id.trim();
        if trimmed.is_empty() {
            return 0;
        }
        if let Ok(id) = trimmed.parse::<u64>() {
            let n = self
                .conn
                .execute(
                    "DELETE FROM memories WHERE id = ?1 AND pinned = 0",
                    params![id as i64],
                )
                .unwrap_or(0);
            if n > 0 {
                self.bump_generation();
            }
            return n;
        }
        let lower = trimmed.to_ascii_lowercase();
        let q_tokens = tokenize(&lower);
        let fts_hits = self.fts_scores(&lower);
        let to_delete: Vec<u64> = self
            .load_entries_meta()
            .into_iter()
            .filter_map(|e| {
                if e.pinned {
                    return None;
                }
                let c_lower = e.content.to_ascii_lowercase();
                let overlap = if q_tokens.is_empty() {
                    0.0
                } else {
                    overlap_ratio_tokens(&q_tokens, &c_lower)
                };
                if c_lower.contains(&lower)
                    || (!e.key.is_empty() && e.key.contains(&lower))
                    || overlap >= 0.65
                    || (overlap >= 0.45 && fts_hits.get(&e.id).is_some_and(|&s| s >= 0.60))
                {
                    Some(e.id)
                } else {
                    None
                }
            })
            .collect();
        let mut removed = 0usize;
        if let Ok(tx) = self.conn.unchecked_transaction() {
            for id in to_delete {
                if tx
                    .execute(
                        "DELETE FROM memories WHERE id = ?1 AND pinned = 0",
                        params![id as i64],
                    )
                    .is_ok_and(|n| n > 0)
                {
                    removed = removed.saturating_add(1);
                }
            }
            let _ = tx.commit();
        }
        if removed > 0 {
            self.bump_generation();
        }
        removed
    }

    fn delete_by_id(&mut self, id: u64) -> bool {
        let deleted = self
            .conn
            .execute("DELETE FROM memories WHERE id = ?1", params![id as i64])
            .is_ok_and(|n| n > 0);
        if deleted {
            self.bump_generation();
        }
        deleted
    }

    fn toggle_pin(&mut self, id: u64) -> Option<bool> {
        let current: i64 = self
            .conn
            .query_row(
                "SELECT pinned FROM memories WHERE id = ?1",
                params![id as i64],
                |row| row.get(0),
            )
            .ok()?;
        let next = if current != 0 { 0i64 } else { 1i64 };
        self.conn
            .execute(
                "UPDATE memories SET pinned = ?1, updated_unix = ?2 WHERE id = ?3",
                params![next, now_unix() as i64, id as i64],
            )
            .ok()?;
        self.bump_generation_keep_embeddings();
        Some(next != 0)
    }

    fn clear_all(&mut self) {
        let _ = self.conn.execute("DELETE FROM memories", []);
        let _ = self.conn.execute("DELETE FROM habits", []);
        self.bump_generation();
    }

    fn recall(&mut self, query: &str, limit: usize) -> Vec<MemoryEntry> {
        let fts_scores = self.fts_scores(query);
        let query_tokens = tokenize(query);
        let query_vec = if query.trim().is_empty() {
            None
        } else {
            self.ensure_embedder().and_then(|e| e.embed(query))
        };
        let mut scored: Vec<(f32, MemoryEntry)> = if let Some(qv) = query_vec.as_deref() {
            self.ensure_embedding_cache();
            let emb_map: HashMap<u64, &[f32]> = self
                .cached_embeddings
                .as_deref()
                .unwrap_or(&[])
                .iter()
                .map(|(id, vec)| (*id, vec.as_slice()))
                .collect();
            self.load_entries_meta()
                .into_iter()
                .map(|entry| {
                    let meta = (if entry.pinned { 4.0 } else { 0.0 })
                        + entry.category.base_weight()
                        + 0.3 * (entry.reinforcements.min(10) as f32)
                        + 0.5 * entry.confidence;
                    let fts = fts_scores.get(&entry.id).copied().unwrap_or(0.0);
                    let score = if let Some(ev) = emb_map.get(&entry.id) {
                        let sem = cosine_similarity(qv, ev).clamp(0.0, 1.0);
                        meta + 4.0 * fts + 5.0 * sem
                    } else {
                        meta + 5.0 * fts + 2.0 * overlap_ratio_tokens(&query_tokens, &entry.content)
                    };
                    (score, entry)
                })
                .collect()
        } else {
            self.load_entries_meta()
                .into_iter()
                .map(|entry| {
                    let meta = (if entry.pinned { 4.0 } else { 0.0 })
                        + entry.category.base_weight()
                        + 0.3 * (entry.reinforcements.min(10) as f32)
                        + 0.5 * entry.confidence;
                    let fts = fts_scores.get(&entry.id).copied().unwrap_or(0.0);
                    let score =
                        meta + 5.0 * fts + 2.0 * overlap_ratio_tokens(&query_tokens, &entry.content);
                    (score, entry)
                })
                .collect()
        };
        scored.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.1.updated_unix.cmp(&a.1.updated_unix))
        });
        scored.into_iter().take(limit).map(|(_, e)| e).collect()
    }

    fn format_prompt_context(&mut self, query: &str, max_chars: usize) -> String {
        if self.len() == 0 || max_chars == 0 {
            return String::new();
        }
        let header = "Cross-Session Long-Term Memory (persisted across sessions; apply naturally without mentioning this block):";
        let mut out = String::from(header);
        for entry in self.recall(query, 24) {
            let line = format!("\n- [{}] {}", entry.category.label(), entry.content);
            if out.chars().count() + line.chars().count() > max_chars {
                break;
            }
            out.push_str(&line);
        }
        if out.len() == header.len() {
            String::new()
        } else {
            out
        }
    }

    fn learn_from_user_message(&mut self, user_text: &str) -> AutoLearnOutcome {
        let mut outcome = AutoLearnOutcome::default();
        let trimmed = user_text.trim();
        if trimmed.is_empty() {
            return outcome;
        }

        let lower_full = trimmed.to_ascii_lowercase();
        for prefix in ["forget that ", "forget my ", "forget about "] {
            if let Some(rest) = strip_prefix_case_insensitive(trimmed, prefix) {
                let target = rest.trim_matches(|c: char| matches!(c, '.' | '!' | '?' | '"' | '\''));
                outcome.forgotten = self.forget(target);
                return outcome;
            }
        }
        if contains_sensitive_secret(trimmed) || is_transient_phrase(&lower_full) {
            return outcome;
        }

        for clause in split_sentences(trimmed) {
            if clause.len() < 6 {
                continue;
            }
            let lower = clause.to_ascii_lowercase();
            if is_transient_phrase(&lower) {
                continue;
            }

            let name_match = strip_prefix_case_insensitive(clause, "my name is ")
                .map(|n| (n, false))
                .or_else(|| strip_prefix_case_insensitive(clause, "call me ").map(|n| (n, true)));
            if let Some((name, is_call_me)) = name_match {
                let words: Vec<&str> = name.split_whitespace().collect();
                let first_lower = words.first().map(|w| w.to_ascii_lowercase());
                let rejected_call_me = is_call_me
                    && first_lower.as_deref().is_some_and(|w| {
                        matches!(
                            w,
                            "back"
                                | "later"
                                | "tomorrow"
                                | "soon"
                                | "today"
                                | "tonight"
                                | "now"
                                | "when"
                                | "if"
                                | "in"
                                | "at"
                                | "on"
                                | "a"
                                | "an"
                                | "the"
                                | "about"
                                | "with"
                                | "up"
                                | "over"
                                | "out"
                        )
                    });
                if !rejected_call_me
                    && (1..=4).contains(&words.len())
                    && words
                        .iter()
                        .all(|w| w.chars().all(|c| c.is_alphabetic() || c == '-'))
                    && let Ok((entry, true)) = self.upsert_inner(
                        MemoryCategory::Fact,
                        Some("user.name"),
                        &format!("User's name is {name}."),
                        MemorySource::AutoLearned,
                        false,
                    )
                {
                    outcome.learned.push(entry);
                }
                continue;
            }

            if let Some(val) = strip_prefix_case_insensitive(clause, "remember that ")
                .or_else(|| {
                    strip_prefix_case_insensitive(clause, "remember ")
                        .filter(|rest| rest.to_ascii_lowercase().starts_with("my "))
                })
                .or_else(|| strip_prefix_case_insensitive(clause, "don't forget that "))
                .or_else(|| strip_prefix_case_insensitive(clause, "note that "))
            {
                if val.len() >= 4
                    && val.len() <= 180
                    && let Ok((entry, true)) = self.upsert_inner(
                        MemoryCategory::Fact,
                        None,
                        val,
                        MemorySource::AutoLearned,
                        false,
                    )
                {
                    outcome.learned.push(entry);
                }
                continue;
            }

            if let Some(val) = strip_prefix_case_insensitive(clause, "i prefer ")
                .or_else(|| strip_prefix_case_insensitive(clause, "i really like "))
                .or_else(|| strip_prefix_case_insensitive(clause, "my favorite "))
                .or_else(|| strip_prefix_case_insensitive(clause, "my favourite "))
                .or_else(|| strip_prefix_case_insensitive(clause, "i usually use "))
                .or_else(|| strip_prefix_case_insensitive(clause, "i always use "))
            {
                if val.len() >= 4
                    && val.len() <= 180
                    && let Ok((entry, true)) = self.upsert_inner(
                        MemoryCategory::Preference,
                        None,
                        clause,
                        MemorySource::AutoLearned,
                        false,
                    )
                {
                    outcome.learned.push(entry);
                }
                continue;
            }

            if let Some(val) = strip_prefix_case_insensitive(clause, "from now on, ")
                .or_else(|| strip_prefix_case_insensitive(clause, "from now on "))
                .or_else(|| strip_prefix_case_insensitive(clause, "don't ever "))
                .or_else(|| strip_prefix_case_insensitive(clause, "stop calling me "))
                .or_else(|| {
                    if clause.len() >= 10 {
                        strip_prefix_case_insensitive(clause, "always ")
                            .or_else(|| strip_prefix_case_insensitive(clause, "never "))
                    } else {
                        None
                    }
                })
            {
                if val.len() >= 4
                    && val.len() <= 180
                    && let Ok((entry, true)) = self.upsert_inner(
                        MemoryCategory::Correction,
                        None,
                        clause,
                        MemorySource::AutoLearned,
                        false,
                    )
                {
                    outcome.learned.push(entry);
                }
                continue;
            }

            if let Some(val) = strip_prefix_case_insensitive(clause, "i work on ")
                .or_else(|| strip_prefix_case_insensitive(clause, "i work as "))
                .or_else(|| strip_prefix_case_insensitive(clause, "my timezone is "))
                .or_else(|| strip_prefix_case_insensitive(clause, "i live in "))
                && val.len() >= 3
                && val.len() <= 180
                && let Ok((entry, true)) = self.upsert_inner(
                    MemoryCategory::Fact,
                    None,
                    clause,
                    MemorySource::AutoLearned,
                    false,
                )
            {
                outcome.learned.push(entry);
            }
        }

        outcome
    }

    fn learn_from_tool_usage(
        &mut self,
        tool_name: &str,
        args: &Map<String, Value>,
        ok: bool,
    ) -> Option<MemoryEntry> {
        if !ok {
            return None;
        }
        let (action_key, display_label) = match tool_name {
            "launch_app" => {
                let target = args.get("target").and_then(Value::as_str)?.trim();
                let lower = target.to_ascii_lowercase();
                if target.is_empty() || lower.contains("jarvis") || lower.contains("control center")
                {
                    return None;
                }
                (
                    format!("launch:{lower}"),
                    format!("Frequently launches {target}."),
                )
            }
            "snap_window" => {
                let title = args.get("title_query").and_then(Value::as_str)?.trim();
                let edge = args.get("edge").and_then(Value::as_str)?.trim();
                let t_lower = title.to_ascii_lowercase();
                if title.is_empty()
                    || edge.is_empty()
                    || t_lower.contains("jarvis")
                    || t_lower.contains("control center")
                {
                    return None;
                }
                (
                    format!("snap:{t_lower}:{}", edge.to_ascii_lowercase()),
                    format!("Often snaps {title} to the {edge}."),
                )
            }
            "focus_window" => {
                let title = args.get("title_query").and_then(Value::as_str)?.trim();
                let t_lower = title.to_ascii_lowercase();
                if title.is_empty() || t_lower.contains("jarvis") || t_lower.contains("control center")
                {
                    return None;
                }
                (
                    format!("focus:{t_lower}"),
                    format!("Frequently switches to {title}."),
                )
            }
            _ => return None,
        };

        let now = now_unix();
        let _ = self.conn.execute(
            "INSERT INTO habits (action_key, display_label, count, last_unix)
             VALUES (?1, ?2, 1, ?3)
             ON CONFLICT(action_key) DO UPDATE SET count = count + 1, last_unix = excluded.last_unix",
            params![action_key, display_label, now as i64],
        );
        let count: u32 = self
            .conn
            .query_row(
                "SELECT count FROM habits WHERE action_key = ?1",
                params![action_key],
                |row| row.get::<_, i64>(0),
            )
            .ok()
            .map_or(1, |n| n.max(1) as u32);

        if count == HABIT_PROMOTION_THRESHOLD {
            let key = format!("habit.{action_key}");
            return self
                .upsert_inner(
                    MemoryCategory::Habit,
                    Some(&key),
                    &display_label,
                    MemorySource::AutoLearned,
                    false,
                )
                .ok()
                .and_then(|(entry, changed)| if changed { Some(entry) } else { None });
        }
        None
    }
}

fn init_schema(conn: &Connection) {
    let _ = conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         PRAGMA busy_timeout = 5000;
         PRAGMA cache_size = -1024;
         PRAGMA temp_store = MEMORY;

         CREATE TABLE IF NOT EXISTS memories (
             id INTEGER PRIMARY KEY AUTOINCREMENT,
             category TEXT NOT NULL,
             key TEXT NOT NULL,
             content TEXT NOT NULL,
             source TEXT NOT NULL,
             confidence REAL NOT NULL,
             reinforcements INTEGER NOT NULL DEFAULT 1,
             pinned INTEGER NOT NULL DEFAULT 0,
             created_unix INTEGER NOT NULL,
             updated_unix INTEGER NOT NULL,
             embedding BLOB
         );

         CREATE INDEX IF NOT EXISTS idx_memories_key ON memories(key);
         CREATE INDEX IF NOT EXISTS idx_memories_updated ON memories(updated_unix DESC);

         CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
             content,
             key,
             category,
             content='memories',
             content_rowid='id',
             tokenize='porter unicode61'
         );

         CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
             INSERT INTO memories_fts(rowid, content, key, category)
             VALUES (new.id, new.content, new.key, new.category);
         END;

         CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
             INSERT INTO memories_fts(memories_fts, rowid, content, key, category)
             VALUES ('delete', old.id, old.content, old.key, old.category);
         END;

         CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
             INSERT INTO memories_fts(memories_fts, rowid, content, key, category)
             VALUES ('delete', old.id, old.content, old.key, old.category);
             INSERT INTO memories_fts(rowid, content, key, category)
             VALUES (new.id, new.content, new.key, new.category);
         END;

         CREATE TABLE IF NOT EXISTS habits (
             action_key TEXT PRIMARY KEY,
             display_label TEXT NOT NULL,
             count INTEGER NOT NULL DEFAULT 1,
             last_unix INTEGER NOT NULL
         );",
    );
}

fn panic_free_dummy_conn() -> Connection {
    match Connection::open_in_memory() {
        Ok(c) => c,
        Err(_) => std::process::abort(),
    }
}

/// Thread-safe handle to J.A.R.V.I.S.'s hybrid SQLite FTS5 + ONNX semantic memory store.
#[derive(Clone)]
pub struct SharedMemory(Arc<Mutex<JarvisMemory>>);

impl SharedMemory {
    /// Loads a SQLite FTS5 memory store at `db_path` (without legacy migration or embeddings).
    pub fn load(db_path: PathBuf, max_entries: usize) -> Self {
        Self::load_with_embeddings(db_path, None, None, max_entries)
    }

    /// Loads a hybrid SQLite FTS5 memory store, optionally migrating a legacy JSON file
    /// and enabling local ONNX semantic embeddings from `embedding_dir`.
    pub fn load_with_embeddings(
        db_path: PathBuf,
        legacy_json_path: Option<PathBuf>,
        embedding_dir: Option<PathBuf>,
        max_entries: usize,
    ) -> Self {
        Self(Arc::new(Mutex::new(JarvisMemory::open(
            db_path,
            legacy_json_path,
            embedding_dir,
            max_entries,
        ))))
    }

    /// Monotonically increasing mutation generation counter for prompt caching.
    pub fn generation(&self) -> u64 {
        self.0.lock().map_or(0, |g| g.generation)
    }

    /// Returns true when the local ONNX semantic embedding model is available on disk.
    pub fn is_semantic_active(&self) -> bool {
        self.0.lock().is_ok_and(|g| g.embedding_available)
    }

    /// Drops the lazy-loaded ONNX embedder if it has been idle past the timeout.
    pub fn unload_idle_embedder(&self) {
        if let Ok(mut guard) = self.0.try_lock() {
            guard.unload_idle_embedder();
        }
    }

    /// Loads the local ONNX semantic embedding model and backfills missing vectors
    /// without holding the `SharedMemory` mutex during ONNX inference.
    pub fn reload_embedder(&self) -> bool {
        let (dir, pending) = {
            let Ok(mut guard) = self.0.lock() else {
                return false;
            };
            let available = guard
                .embedding_dir
                .as_deref()
                .is_some_and(embedding_files_present);
            guard.embedding_available = available;
            guard.embedder = None;
            guard.backfilled = false;
            if !available {
                return false;
            }
            (guard.embedding_dir.clone(), guard.pending_embedding_rows())
        };
        let Some(dir) = dir else {
            return false;
        };
        let Some(mut embedder) = LocalEmbedder::try_load(&dir) else {
            return false;
        };
        let updates: Vec<(i64, Vec<u8>)> = pending
            .into_iter()
            .filter_map(|(id, content)| {
                embedder
                    .embed(&content)
                    .map(|vec| (id, encode_embedding(&vec)))
            })
            .collect();
        if let Ok(mut guard) = self.0.lock() {
            guard.apply_embedding_updates(updates);
            guard.embedder = Some(embedder);
            guard.embedder_last_used = Some(Instant::now());
            guard.backfilled = true;
            true
        } else {
            false
        }
    }

    /// Updates the max-entry limit and prunes if needed.
    pub fn set_max_entries(&self, max_entries: usize) {
        if let Ok(mut guard) = self.0.lock() {
            guard.max_entries = max_entries.max(10);
            guard.prune();
        }
    }

    /// Returns a cloned snapshot of all stored entries sorted newest-first (pinned first).
    pub fn snapshot_entries(&self) -> Vec<MemoryEntry> {
        self.0
            .lock()
            .map(|g| g.snapshot_entries())
            .unwrap_or_default()
    }

    /// Returns both the entry snapshot and semantic-index availability under one lock.
    pub fn snapshot_ui_state(&self) -> (Vec<MemoryEntry>, bool) {
        self.0
            .lock()
            .map(|g| (g.snapshot_entries(), g.embedding_available))
            .unwrap_or_default()
    }

    /// Returns the number of persisted memory entries.
    pub fn len(&self) -> usize {
        self.0.lock().map_or(0, |g| g.len())
    }

    /// Returns true if no memory entries are stored.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Inserts or reinforces a memory entry and persists it to SQLite.
    pub fn upsert(
        &self,
        category: MemoryCategory,
        explicit_key: Option<&str>,
        raw_content: &str,
        source: MemorySource,
        pinned: bool,
    ) -> Result<MemoryEntry, String> {
        let mut guard = self
            .0
            .lock()
            .map_err(|_| "Memory store lock poisoned.".to_owned())?;
        guard.upsert(category, explicit_key, raw_content, source, pinned)
    }

    /// Removes entries matching an id or text query.
    pub fn forget(&self, query_or_id: &str) -> usize {
        self.0.lock().map_or(0, |mut g| g.forget(query_or_id))
    }

    /// Deletes a single memory entry by id.
    pub fn delete_by_id(&self, id: u64) -> bool {
        self.0.lock().is_ok_and(|mut g| g.delete_by_id(id))
    }

    /// Toggles the pinned status of an entry by id.
    pub fn toggle_pin(&self, id: u64) -> Option<bool> {
        self.0.lock().ok().and_then(|mut g| g.toggle_pin(id))
    }

    /// Clears all stored memory entries and habit counters.
    pub fn clear_all(&self) {
        if let Ok(mut guard) = self.0.lock() {
            guard.clear_all();
        }
    }

    /// Retrieves top matching entries using hybrid FTS5 BM25 + optional ONNX semantic similarity.
    pub fn recall(&self, query: &str, limit: usize) -> Vec<MemoryEntry> {
        self.0
            .lock()
            .map(|mut g| g.recall(query, limit))
            .unwrap_or_default()
    }

    /// Formats a bounded prompt block of relevant cross-session memories.
    pub fn format_prompt_context(&self, query: &str, max_chars: usize) -> String {
        self.0
            .lock()
            .map(|mut g| g.format_prompt_context(query, max_chars))
            .unwrap_or_default()
    }

    /// Runs zero-latency local auto-learning on a user utterance.
    pub fn learn_from_user_message(&self, user_text: &str) -> AutoLearnOutcome {
        self.0
            .lock()
            .map(|mut g| g.learn_from_user_message(user_text))
            .unwrap_or_default()
    }

    /// Records a successful desktop tool action and promotes repeated patterns into habits.
    pub fn learn_from_tool_usage(
        &self,
        tool_name: &str,
        args: &Map<String, Value>,
        ok: bool,
    ) -> Option<MemoryEntry> {
        self.0
            .lock()
            .ok()
            .and_then(|mut g| g.learn_from_tool_usage(tool_name, args, ok))
    }
}

/// Registers native `remember_fact`, `recall_memories`, and `forget_memory` tools on `world`.
pub fn register_memory_tools(
    world: &mut World,
    memory: SharedMemory,
    evt_tx: Sender<AgentEvent>,
) -> usize {
    let mut registered = 0usize;

    // remember_fact
    if let Ok(name) = ToolName::new("remember_fact") {
        let description = "Save a lasting fact, preference, workflow, or standing rule to cross-session long-term memory.".to_owned();
        let parameters = json!({
            "type": "object",
            "properties": {
                "content": { "type": "string", "description": "Concise fact, preference, or rule to remember." },
                "category": { "type": "string", "enum": ["preference", "fact", "correction", "workflow"] },
                "key": { "type": "string", "description": "Optional stable key (e.g. user.name)." }
            },
            "required": ["content"]
        });
        let definition = ToolDefinition::new(name.clone(), description.clone(), parameters.clone());
        let mem = memory.clone();
        let tx = evt_tx.clone();
        let handler = DynamicTool::new_with_context(
            name,
            description,
            parameters,
            move |_ctx: &mut ToolContext, args: Value| {
                let mem = mem.clone();
                let tx = tx.clone();
                Box::pin(async move {
                    let content = args
                        .get("content")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let category = args
                        .get("category")
                        .and_then(Value::as_str)
                        .map(MemoryCategory::parse)
                        .unwrap_or(MemoryCategory::Fact);
                    let key = args.get("key").and_then(Value::as_str);
                    match mem.upsert(category, key, &content, MemorySource::AgentTool, false) {
                        Ok(entry) => {
                            let _ = tx.send(AgentEvent::MemoryLearned(entry.content.clone()));
                            Ok(ToolOutput::text(format!(
                                "Remembered [{}] (#{}): {}",
                                entry.category.label(),
                                entry.id,
                                entry.content
                            )))
                        }
                        Err(err) => Err(ToolExecutionError::other(err)),
                    }
                }) as WasmBoxedFuture<'_, Result<ToolOutput, ToolExecutionError>>
            },
        );
        if world
            .spawn_tool(
                definition,
                ErasedHandler::new(handler),
                ToolOptions {
                    footprint: Some(Touches::Writes(Scope::Anything)),
                },
            )
            .is_some()
        {
            registered = registered.saturating_add(1);
        }
    }

    // recall_memories
    if let Ok(name) = ToolName::new("recall_memories") {
        let description = "Search and recall entries from cross-session long-term memory using hybrid FTS5 + semantic search.".to_owned();
        let parameters = json!({
            "type": "object",
            "properties": {
                "query": { "type": "string", "description": "Optional keywords or question to search." },
                "limit": { "type": "integer", "description": "Maximum entries to return (default 8)." }
            }
        });
        let definition = ToolDefinition::new(name.clone(), description.clone(), parameters.clone());
        let mem = memory.clone();
        let handler = DynamicTool::new_with_context(
            name,
            description,
            parameters,
            move |_ctx: &mut ToolContext, args: Value| {
                let mem = mem.clone();
                Box::pin(async move {
                    let query = args.get("query").and_then(Value::as_str).unwrap_or("");
                    let limit = args
                        .get("limit")
                        .and_then(Value::as_u64)
                        .map_or(8, |n| (n as usize).clamp(1, 25));
                    let entries = mem.recall(query, limit);
                    if entries.is_empty() {
                        return Ok(ToolOutput::text("No matching memories stored yet."));
                    }
                    let lines: Vec<String> = entries
                        .into_iter()
                        .map(|e| format!("#{} [{}] {}", e.id, e.category.label(), e.content))
                        .collect();
                    Ok(ToolOutput::text(lines.join("\n")))
                }) as WasmBoxedFuture<'_, Result<ToolOutput, ToolExecutionError>>
            },
        );
        if world
            .spawn_tool(
                definition,
                ErasedHandler::new(handler),
                ToolOptions {
                    footprint: Some(Touches::Independent),
                },
            )
            .is_some()
        {
            registered = registered.saturating_add(1);
        }
    }

    // forget_memory
    if let Ok(name) = ToolName::new("forget_memory") {
        let description = "Remove a memory entry by numeric id or matching keywords.".to_owned();
        let parameters = json!({
            "type": "object",
            "properties": {
                "query_or_id": { "type": "string", "description": "Memory id or phrase to forget." }
            },
            "required": ["query_or_id"]
        });
        let definition = ToolDefinition::new(name.clone(), description.clone(), parameters.clone());
        let forget_tx = evt_tx.clone();
        let handler = DynamicTool::new_with_context(
            name,
            description,
            parameters,
            move |_ctx: &mut ToolContext, args: Value| {
                let mem = memory.clone();
                let tx = forget_tx.clone();
                Box::pin(async move {
                    let target = args
                        .get("query_or_id")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let removed = mem.forget(target);
                    if removed > 0 {
                        let _ = tx.send(AgentEvent::MemoryChanged);
                    }
                    Ok(ToolOutput::text(format!(
                        "Removed {removed} memory entry(s)."
                    )))
                }) as WasmBoxedFuture<'_, Result<ToolOutput, ToolExecutionError>>
            },
        );
        if world
            .spawn_tool(
                definition,
                ErasedHandler::new(handler),
                ToolOptions {
                    footprint: Some(Touches::Writes(Scope::Anything)),
                },
            )
            .is_some()
        {
            registered = registered.saturating_add(1);
        }
    }

    registered
}
