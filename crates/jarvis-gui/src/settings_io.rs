//! Portable beside-exe home directory, `settings.toml` IO, skills loader,
//! local model health checks, and provider detection.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use jarvis_desktop::DesktopControlConfig;
use jarvis_persona::JarvisPersonaSettings;
use jarvis_policy::JarvisPolicySettings;
use jarvis_voice::{JarvisVoiceSettings, ModelPaths};
use serde::{Deserialize, Serialize};

const SKILLS_README: &str = "# J.A.R.V.I.S. Skills\n\n\
Drop Markdown skill files directly in this folder (for example `notes.md`) or\n\
create a subfolder containing `SKILL.md` (for example `calendar/SKILL.md`).\n\n\
Every non-empty skill file (except this `README.md`) is loaded automatically\n\
into J.A.R.V.I.S.'s system prompt when the assistant starts.\n";

/// Portable directory layout rooted beside `jarvis.exe` (or `JARVIS_HOME`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortableHome {
    root: PathBuf,
}

impl PortableHome {
    /// Creates a [`PortableHome`] rooted at `root`.
    pub fn at(root: PathBuf) -> Self {
        Self { root }
    }

    /// Root folder containing `jarvis.exe`, `settings.toml`, `skills/`, `models/`, and `logs/`.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Path to `settings.toml` beside `jarvis.exe`.
    pub fn settings(&self) -> PathBuf {
        self.root.join("settings.toml")
    }

    /// Path to `hud_state.toml` storing the floating orb position.
    pub fn hud_state(&self) -> PathBuf {
        self.root.join("hud_state.toml")
    }

    /// Path to the portable `skills/` folder.
    pub fn skills_dir(&self) -> PathBuf {
        self.root.join("skills")
    }

    /// Path to the portable `models/` folder.
    pub fn models_dir(&self) -> PathBuf {
        self.root.join("models")
    }

    /// Path to the portable `logs/` folder.
    pub fn logs_dir(&self) -> PathBuf {
        self.root.join("logs")
    }

    /// Cross-process sentinel file created while Emergency Stop is engaged so
    /// child processes such as `--mcp-desktop` immediately halt desktop actions.
    pub fn emergency_stop_flag(&self) -> PathBuf {
        self.logs_dir().join("emergency_stop.flag")
    }

    /// Path to the portable `memory/` folder.
    pub fn memory_dir(&self) -> PathBuf {
        self.root.join("memory")
    }

    /// Path to the cross-session memory JSON file (`memory/memories.json`).
    pub fn memory_file(&self) -> PathBuf {
        self.memory_dir().join("memories.json")
    }

    /// Path to the hybrid SQLite FTS5 memory database (`memory/jarvis.db`).
    pub fn memory_db_file(&self) -> PathBuf {
        self.memory_dir().join("jarvis.db")
    }

    /// Path to the optional local ONNX semantic embedding model directory.
    pub fn embedding_model_dir(&self) -> PathBuf {
        self.models_dir().join("embeddings").join("all-MiniLM-L6-v2")
    }

    /// Ensures `skills/`, `models/`, `logs/`, and `memory/` exist beside `jarvis.exe`, writing a
    /// starter `skills/README.md` if `skills/` is empty.
    pub fn ensure_dirs(&self) {
        let skills = self.skills_dir();
        let models = self.models_dir();
        let logs = self.logs_dir();
        let memory = self.memory_dir();
        let _ = std::fs::create_dir_all(&skills);
        let _ = std::fs::create_dir_all(&models);
        let _ = std::fs::create_dir_all(&logs);
        let _ = std::fs::create_dir_all(&memory);

        let readme = skills.join("README.md");
        if !readme.exists() {
            let _ = std::fs::write(readme, SKILLS_README);
        }
    }
}

/// Resolves the portable home from `JARVIS_HOME`, or the folder containing `jarvis.exe`.
pub fn default_home() -> PortableHome {
    if let Some(root) = std::env::var_os("JARVIS_HOME").filter(|s| !s.is_empty()) {
        return PortableHome::at(PathBuf::from(root));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        return PortableHome::at(parent.to_path_buf());
    }
    PortableHome::at(PathBuf::from("."))
}

/// `[jarvis_hud]` section controlling floating HUD behavior in `settings.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HudConfig {
    /// Seconds of inactivity before the floating HUD hides itself. `0` disables auto-hide.
    pub auto_hide_seconds: u64,
    /// Global keybind that hides the HUD, stops speech/agent output, and exits listening mode
    /// back to wake-word standby (e.g. `"Escape"`, `"Alt+Q"`, `"F9"`, `"Ctrl+Shift+X"`). Empty disables it.
    pub dismiss_keybind: String,
}

impl Default for HudConfig {
    fn default() -> Self {
        Self {
            auto_hide_seconds: 10,
            dismiss_keybind: "Escape".to_owned(),
        }
    }
}

/// `[jarvis_memory]` section controlling cross-session memory and auto-learning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryConfig {
    /// Inject cross-session memory into prompts and enable memory tools.
    pub enabled: bool,
    /// Automatically learn user facts, preferences, corrections, and app/window habits.
    pub auto_learn: bool,
    /// Maximum stored memory entries before lowest-priority unpinned entries are pruned.
    pub max_entries: usize,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            auto_learn: true,
            max_entries: 120,
        }
    }
}

/// Optional `[model]` section stored in portable `settings.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelSection {
    /// Explicit catalog model id (for example `"openai/gpt-4o"` or `"gemini/gemini-2.5-flash"`).
    pub default: Option<String>,
}

/// Static preset metadata for an LLM provider shown in the Settings GUI and Setup Wizard.
#[derive(Debug, Clone, Copy)]
pub struct ProviderPreset {
    pub id: &'static str,
    pub label: &'static str,
    pub env_var: &'static str,
    pub default_model: &'static str,
    pub sample_models: &'static [&'static str],
    pub default_base_url: &'static str,
}

/// Supported LLM provider presets.
pub const LLM_PROVIDERS: &[ProviderPreset] = &[
    ProviderPreset {
        id: "auto",
        label: "Auto (from environment)",
        env_var: "",
        default_model: "",
        sample_models: &[],
        default_base_url: "",
    },
    ProviderPreset {
        id: "openai",
        label: "OpenAI",
        env_var: "OPENAI_API_KEY",
        default_model: "gpt-4o",
        sample_models: &["gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini"],
        default_base_url: "",
    },
    ProviderPreset {
        id: "gemini",
        label: "Google Gemini",
        env_var: "GEMINI_API_KEY",
        default_model: "gemini-2.5-flash",
        sample_models: &["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
        default_base_url: "",
    },
    ProviderPreset {
        id: "anthropic",
        label: "Anthropic Claude",
        env_var: "ANTHROPIC_API_KEY",
        default_model: "claude-sonnet-4-20250514",
        sample_models: &[
            "claude-sonnet-4-20250514",
            "claude-opus-4-20250514",
            "claude-3-5-haiku-20241022",
        ],
        default_base_url: "",
    },
    ProviderPreset {
        id: "openrouter",
        label: "OpenRouter",
        env_var: "OPENROUTER_API_KEY",
        default_model: "openai/gpt-4o",
        sample_models: &[
            "openai/gpt-4o",
            "anthropic/claude-sonnet-4",
            "google/gemini-2.5-flash",
        ],
        default_base_url: "",
    },
    ProviderPreset {
        id: "ollama",
        label: "Ollama (Local)",
        env_var: "OLLAMA_API_BASE_URL",
        default_model: "llama3.2",
        sample_models: &["llama3.2", "qwen2.5:7b", "mistral", "gemma3"],
        default_base_url: "http://localhost:11434/v1",
    },
    ProviderPreset {
        id: "agy",
        label: "Antigravity CLI (Subscription)",
        env_var: "",
        default_model: "gemini-helium-low",
        sample_models: &[
            "gemini-helium-low",
            "gemini-4-hydrogen-medium",
            "gemini-4-neon-medium",
            "gemini-4-carbon-medium",
            "claude-sonnet-5-5-medium",
        ],
        default_base_url: "",
    },
    ProviderPreset {
        id: "opencode",
        label: "OpenCode Zen",
        env_var: "OPENCODE_API_KEY",
        default_model: "deepseek-v4.1-flash-free",
        sample_models: &[
            "deepseek-v4.1-flash-free",
            "beam-free",
            "claude-opus-4-6",
            "big-pickle",
        ],
        default_base_url: "",
    },
    ProviderPreset {
        id: "opencode-go",
        label: "OpenCode Go",
        env_var: "OPENCODE_API_KEY",
        default_model: "claude-haiku-5-5",
        sample_models: &[
            "claude-haiku-5-5",
            "gpt-5.6-luna",
            "deepseek-v4.1-flash",
            "glm-5.3-flash",
        ],
        default_base_url: "",
    },
    ProviderPreset {
        id: "opencode-free",
        label: "OpenCode Free",
        env_var: "OPENCODE_API_KEY",
        default_model: "deepseek-v4.1-flash-free",
        sample_models: &[
            "deepseek-v4.1-flash-free",
            "big-pickle",
            "mimo-v2.6-flash-free",
            "nemotron-3.5-super-vl-free",
        ],
        default_base_url: "",
    },
];

const AUTO_PRESET: ProviderPreset = ProviderPreset {
    id: "auto",
    label: "Auto (from environment)",
    env_var: "",
    default_model: "",
    sample_models: &[],
    default_base_url: "",
};

/// Looks up the [`ProviderPreset`] matching `id`, falling back to `auto`.
pub fn provider_preset(id: &str) -> &'static ProviderPreset {
    let trimmed = id.trim();
    LLM_PROVIDERS
        .iter()
        .find(|p| p.id.eq_ignore_ascii_case(trimmed) || p.label.eq_ignore_ascii_case(trimmed))
        .or_else(|| LLM_PROVIDERS.first())
        .unwrap_or(&AUTO_PRESET)
}

fn default_true() -> bool {
    true
}

/// Whether LLM requests stay on this machine or leave for a cloud endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionBoundary {
    Local,
    Cloud,
}

/// High-level safety presets controlling cloud upload confirmations and risky PC actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafetyPreset {
    /// Confirm both cloud uploads (prompts, screenshots, UI trees) and risky PC actions.
    VerySafe,
    /// Allow cloud uploads without confirmation, but still confirm risky/destructive PC actions.
    LessSafe,
    /// Full autonomy: no cloud upload confirmations and no risky-action gates (Emergency Stop still works).
    CompleteTrust,
}

impl SafetyPreset {
    pub const ALL: &[Self] = &[Self::VerySafe, Self::LessSafe, Self::CompleteTrust];

    pub fn label(self) -> &'static str {
        match self {
            Self::VerySafe => "Very Safe",
            Self::LessSafe => "Less Safe",
            Self::CompleteTrust => "Complete Trust",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::VerySafe => {
                "Asks before sending prompts/screenshots/UI lists to cloud AND before risky PC actions."
            }
            Self::LessSafe => {
                "Allows cloud uploads automatically, but still confirms risky/destructive PC actions."
            }
            Self::CompleteTrust => {
                "Full autonomy: skips cloud upload & risky-action prompts (Emergency Stop still works)."
            }
        }
    }

    pub fn allow_risky_actions(self) -> bool {
        matches!(self, Self::CompleteTrust)
    }

    pub fn confirm_cloud_uploads(self) -> bool {
        matches!(self, Self::VerySafe)
    }

    pub fn detect(allow_risky_actions: bool, confirm_cloud_uploads: bool) -> Option<Self> {
        match (allow_risky_actions, confirm_cloud_uploads) {
            (false, true) => Some(Self::VerySafe),
            (false, false) => Some(Self::LessSafe),
            (true, false) => Some(Self::CompleteTrust),
            (true, true) => None,
        }
    }

    pub fn apply(self, cfg: &mut JarvisGuiConfig) {
        let risky = self.allow_risky_actions();
        let confirm_cloud = self.confirm_cloud_uploads();
        cfg.policy.allow_risky_actions = risky;
        cfg.desktop.allow_risky_actions = risky;
        cfg.llm.confirm_cloud_uploads = confirm_cloud;
    }
}

/// Returns true when `base_url` points to a loopback host (`localhost`, `127.0.0.1`, `::1`).
pub fn is_loopback_base_url(base_url: &str) -> bool {
    let trimmed = base_url.trim();
    if trimmed.is_empty() {
        return false;
    }
    let without_scheme = trimmed
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(trimmed);
    let authority = without_scheme.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority
        .rsplit_once('@')
        .map(|(_, h)| h)
        .unwrap_or(authority);
    let host = if let Some(rest) = host_port.strip_prefix('[') {
        rest.split(']').next().unwrap_or(rest)
    } else {
        host_port.split(':').next().unwrap_or(host_port)
    };
    matches!(
        host.trim().to_ascii_lowercase().as_str(),
        "localhost" | "127.0.0.1" | "::1"
    )
}

/// Describes local desktop context that a read-only inspection tool would upload
/// to a cloud LLM, returning `(short_label, explanation)`.
pub fn describe_cloud_tool_context(tool_name: &str) -> Option<(&'static str, &'static str)> {
    match tool_name {
        "capture_screen" => Some((
            "Screen capture",
            "Captures a JPEG screenshot of your primary monitor and uploads it to the cloud LLM.",
        )),
        "list_windows" => Some((
            "Open window list",
            "Sends the titles of all currently open windows on your PC to the cloud LLM.",
        )),
        "list_elements" => Some((
            "Desktop UI tree",
            "Sends visible UI labels, text, and controls from your desktop window to the cloud LLM.",
        )),
        "find_element" => Some((
            "Desktop UI search",
            "Inspects and sends matching UI element labels and text from your desktop to the cloud LLM.",
        )),
        "get_clipboard" => Some((
            "Clipboard text",
            "Reads your current clipboard text and sends it to the cloud LLM.",
        )),
        "find_files" => Some((
            "Local file search",
            "Searches Desktop, Documents, and Downloads and sends matching file paths to the cloud LLM.",
        )),
        "recognize_song" => Some((
            "Desktop audio recognition",
            "Sends a short clip of desktop audio to AudD to identify the song currently playing.",
        )),
        "generate_image" => Some((
            "AI image generation",
            "Sends your image-generation prompt to the configured cloud image provider.",
        )),
        _ => None,
    }
}

/// Describes any cloud upload implied by a concrete tool call, including
/// argument-dependent background task kinds.
pub fn describe_cloud_tool_call(
    tool_name: &str,
    args: &serde_json::Map<String, serde_json::Value>,
) -> Option<(&'static str, &'static str)> {
    if let Some(desc) = describe_cloud_tool_context(tool_name) {
        return Some(desc);
    }
    match tool_name {
        "spawn_background_task" => {
            let kind = args.get("kind").and_then(|v| v.as_str()).unwrap_or("");
            match kind.trim().to_ascii_lowercase().as_str() {
                "generate_image" => Some((
                    "Background AI image",
                    "Sends a background image-generation prompt to the configured cloud image provider.",
                )),
                "llm_subtask" => Some((
                    "Background LLM subtask",
                    "Sends the subtask prompt and system instructions to the configured cloud LLM provider.",
                )),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Portable reasoning-effort preference sent to models that support thinking/reasoning controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningStrength {
    /// Dynamically pick Off/Low/Medium/High based on prompt complexity and tool-call state.
    Adaptive,
    /// Defer to the provider/model default.
    #[default]
    Auto,
    /// Disable reasoning/thinking tokens for lowest latency.
    Off,
    /// Minimal reasoning effort.
    Minimal,
    /// Low reasoning effort.
    Low,
    /// Medium reasoning effort.
    Medium,
    /// High reasoning effort.
    High,
}

impl ReasoningStrength {
    /// Ordered list of all reasoning strength options shown in the UI.
    pub const ALL: &[Self] = &[
        Self::Adaptive,
        Self::Auto,
        Self::Off,
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
    ];

    /// Short display label for buttons and dropdowns.
    pub fn label(self) -> &'static str {
        match self {
            Self::Adaptive => "Smart Auto",
            Self::Auto => "Auto",
            Self::Off => "Off",
            Self::Minimal => "Minimal",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
        }
    }

    /// Converts this preference into `rig_core`'s portable [`rig_core::completion::Reasoning`] option.
    pub fn to_rig_reasoning(self) -> Option<rig_core::completion::Reasoning> {
        use rig_core::completion::Reasoning;
        use rig_core::completion::options::Effort;

        match self {
            Self::Adaptive | Self::Auto => None,
            Self::Off => Some(Reasoning::Off),
            Self::Minimal => Some(Reasoning::Effort(Effort::Minimal)),
            Self::Low => Some(Reasoning::Effort(Effort::Low)),
            Self::Medium => Some(Reasoning::Effort(Effort::Medium)),
            Self::High => Some(Reasoning::Effort(Effort::High)),
        }
    }

    /// Resolves the reasoning effort for a specific turn, picking dynamically when set to [`Self::Adaptive`].
    pub fn resolve_for_turn(
        self,
        query: &str,
        history: &[std::sync::Arc<rig_core::completion::Message>],
    ) -> Option<rig_core::completion::Reasoning> {
        match self {
            Self::Adaptive => Some(adaptive_reasoning_for_turn(query, history)),
            other => other.to_rig_reasoning(),
        }
    }
}

/// Chooses reasoning effort dynamically from the user prompt complexity and latest tool outcome.
pub fn adaptive_reasoning_for_turn(
    query: &str,
    history: &[std::sync::Arc<rig_core::completion::Message>],
) -> rig_core::completion::Reasoning {
    use rig_core::completion::Message;
    use rig_core::completion::Reasoning;
    use rig_core::completion::options::Effort;
    use rig_core::message::UserContent;

    if let Some(last) = history.last()
        && let Message::User { content } = last.as_ref()
    {
        let saw_tool_result = content
            .iter()
            .any(|item| matches!(item, UserContent::ToolResult(_)));
        if saw_tool_result {
            return Reasoning::Effort(Effort::Low);
        }
    }

    let lower = query.trim().to_ascii_lowercase();
    let word_count = lower.split_whitespace().count();

    const DEEP_CUES: &[&str] = &[
        "explain",
        "analyze",
        "compare",
        "debug",
        "refactor",
        "architecture",
        "implement",
        "write code",
        "step by step",
        "pros and cons",
        "why did",
        "how does",
        "calculate",
        "prove",
        "design",
        "plan",
    ];
    if DEEP_CUES.iter().any(|cue| lower.contains(cue)) {
        return if word_count >= 35 {
            Reasoning::Effort(Effort::High)
        } else {
            Reasoning::Effort(Effort::Medium)
        };
    }

    const MULTI_STEP_CUES: &[&str] = &[" and ", " then ", " after ", " before ", "also "];
    if MULTI_STEP_CUES.iter().any(|cue| lower.contains(cue)) || word_count > 12 {
        return Reasoning::Effort(Effort::Low);
    }

    Reasoning::Off
}

/// Optional `[llm]` section storing provider connection settings in `settings.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmProviderConfig {
    /// Provider id (`"auto"`, `"openai"`, `"gemini"`, `"anthropic"`, `"openrouter"`, `"ollama"`, `"agy"`, `"opencode"`, `"opencode-go"`, `"opencode-free"`).
    pub provider: String,
    /// Model identifier (for example `"gpt-4o"`, `"gemini-2.5-flash"`, or `"openai/gpt-4o"`).
    pub model: String,
    /// Optional API key override (when empty, falls back to the provider's env var).
    pub api_key: String,
    /// Optional base URL override (for Ollama or custom OpenAI-compatible endpoints).
    pub base_url: String,
    /// Ask before sending prompts or local PC context (screenshots, window titles, UI tree)
    /// to a cloud LLM.
    #[serde(default = "default_true")]
    pub confirm_cloud_uploads: bool,
    /// Reasoning effort sent to models that support thinking/reasoning controls.
    #[serde(default)]
    pub reasoning_strength: ReasoningStrength,
    /// API keys saved per normalized provider id after a successful connection.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub provider_api_keys: BTreeMap<String, String>,
}

impl Default for LlmProviderConfig {
    fn default() -> Self {
        Self {
            provider: String::new(),
            model: String::new(),
            api_key: String::new(),
            base_url: String::new(),
            confirm_cloud_uploads: true,
            reasoning_strength: ReasoningStrength::Auto,
            provider_api_keys: BTreeMap::new(),
        }
    }
}

impl LlmProviderConfig {
    /// Returns the saved API key for `provider`, or empty when none is stored.
    pub fn api_key_for_provider(&self, provider: &str) -> String {
        let normalized = provider.trim().to_ascii_lowercase();
        if normalized.is_empty() || normalized == "auto" {
            return String::new();
        }
        self.provider_api_keys
            .get(&normalized)
            .cloned()
            .unwrap_or_default()
    }

    /// Stores (or clears, when `api_key` is empty) the saved API key for `provider`.
    /// Returns true when the stored map changed.
    pub fn remember_api_key(&mut self, provider: &str, api_key: &str) -> bool {
        let normalized = provider.trim().to_ascii_lowercase();
        if normalized.is_empty() || normalized == "auto" {
            return false;
        }
        let key = api_key.trim();
        if key.is_empty() {
            self.provider_api_keys.remove(&normalized).is_some()
        } else if self
            .provider_api_keys
            .get(&normalized)
            .is_some_and(|existing| existing == key)
        {
            false
        } else {
            self.provider_api_keys
                .insert(normalized, key.to_owned());
            true
        }
    }

    /// Classifies whether the current provider configuration stays local or talks to the cloud.
    pub fn boundary(&self, connected_model: Option<&str>) -> ExecutionBoundary {
        if !self.base_url.trim().is_empty() {
            return if is_loopback_base_url(&self.base_url) {
                ExecutionBoundary::Local
            } else {
                ExecutionBoundary::Cloud
            };
        }
        let provider = self.normalized_provider();
        if provider == "ollama"
            && let Some(env_base) = std::env::var_os("OLLAMA_API_BASE_URL")
        {
            let env_str = env_base.to_string_lossy();
            if !env_str.trim().is_empty() {
                return if is_loopback_base_url(&env_str) {
                    ExecutionBoundary::Local
                } else {
                    ExecutionBoundary::Cloud
                };
            }
        }
        let effective = if provider == "auto" {
            connected_model
                .and_then(|m| m.split_once('/').map(|(v, _)| v.to_ascii_lowercase()))
                .unwrap_or_default()
        } else {
            provider
        };
        if effective == "ollama" {
            ExecutionBoundary::Local
        } else {
            ExecutionBoundary::Cloud
        }
    }

    /// Human-readable destination label shown in cloud boundary badges and prompts.
    pub fn boundary_destination(&self, connected_model: Option<&str>) -> String {
        if let Some(model) = connected_model.map(str::trim).filter(|s| !s.is_empty()) {
            return model.to_owned();
        }
        if let Some(model_ref) = self.effective_model_ref() {
            return model_ref;
        }
        provider_preset(&self.provider).label.to_owned()
    }
    /// Lowercase provider id, defaulting empty strings to `"auto"`.
    pub fn normalized_provider(&self) -> String {
        let trimmed = self.provider.trim().to_ascii_lowercase();
        if trimmed.is_empty() {
            "auto".to_owned()
        } else {
            trimmed
        }
    }

    /// Computes the catalog model reference (`vendor/model`) if one is configured.
    pub fn effective_model_ref(&self) -> Option<String> {
        let model = self.model.trim();
        let provider = self.normalized_provider();

        if provider != "auto" {
            let preset = provider_preset(&provider);
            let chosen = if !model.is_empty() {
                let prefix_with_slash = format!("{provider}/");
                let opencode_prefix = "opencode/";
                if model.len() >= prefix_with_slash.len()
                    && model
                        .get(..prefix_with_slash.len())
                        .is_some_and(|p| p.eq_ignore_ascii_case(&prefix_with_slash))
                {
                    model.get(prefix_with_slash.len()..).unwrap_or("").trim()
                } else if provider == "opencode-free"
                    && model.len() >= opencode_prefix.len()
                    && model
                        .get(..opencode_prefix.len())
                        .is_some_and(|p| p.eq_ignore_ascii_case(opencode_prefix))
                {
                    model.get(opencode_prefix.len()..).unwrap_or("").trim()
                } else if provider != "openrouter"
                    && let Some((head, _)) = model.split_once('/')
                    && LLM_PROVIDERS
                        .iter()
                        .any(|p| p.id != "auto" && p.id.eq_ignore_ascii_case(head.trim()))
                {
                    return Some(model.to_owned());
                } else {
                    model
                }
            } else {
                preset.default_model
            };
            if chosen.is_empty() {
                None
            } else {
                Some(format!("{provider}/{chosen}"))
            }
        } else if !model.is_empty() {
            Some(model.to_owned())
        } else {
            None
        }
    }
}

/// On-disk TOML representation of portable `settings.toml`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
struct PortableSettingsFile {
    configured: bool,
    model: ModelSection,
    llm: LlmProviderConfig,
    jarvis_voice: JarvisVoiceSettings,
    jarvis_policy: JarvisPolicySettings,
    jarvis_desktop: DesktopControlConfig,
    jarvis_persona: JarvisPersonaSettings,
    jarvis_hud: HudConfig,
    jarvis_memory: MemoryConfig,
}

/// Unified editable configuration rendered by the Setup Wizard and Settings tabs.
#[derive(Debug, Clone)]
pub struct JarvisGuiConfig {
    pub home_root: PathBuf,
    pub configured: bool,
    pub default_model: Option<String>,
    pub llm: LlmProviderConfig,
    pub voice: JarvisVoiceSettings,
    pub policy: JarvisPolicySettings,
    pub desktop: DesktopControlConfig,
    pub persona: JarvisPersonaSettings,
    pub hud: HudConfig,
    pub memory: MemoryConfig,
}

impl JarvisGuiConfig {
    /// Default J.A.R.V.I.S. configuration for `home`.
    pub fn default_for(home: &PortableHome) -> Self {
        Self {
            home_root: home.root().to_path_buf(),
            configured: false,
            default_model: None,
            llm: LlmProviderConfig::default(),
            voice: JarvisVoiceSettings::default(),
            policy: JarvisPolicySettings::default(),
            desktop: DesktopControlConfig::default(),
            persona: JarvisPersonaSettings::default(),
            hud: HudConfig::default(),
            memory: MemoryConfig::default(),
        }
    }
}

/// One row of the local model health check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelCheck {
    pub name: &'static str,
    pub present: bool,
    pub detail: String,
}

/// Snapshot of local ONNX/model files under `models_dir`.
#[derive(Debug, Clone)]
pub struct ModelHealth {
    pub models_dir: PathBuf,
    pub checks: Vec<ModelCheck>,
}

impl ModelHealth {
    /// Scans `models_dir` for every model required by `settings`.
    pub fn inspect(models_dir: &Path, settings: &JarvisVoiceSettings) -> Self {
        let paths = ModelPaths::resolve(models_dir, settings);
        let oww_fe = non_empty_file(&paths.mel_onnx) && non_empty_file(&paths.embedding_onnx);
        let oww_cls = non_empty_file(&paths.primary_wake_onnx);
        let vad_ok = non_empty_file(&paths.vad_onnx);
        let onnx_dir = paths.whisper_dir.join("onnx");
        let (parakeet_pre, parakeet_enc, parakeet_dec) =
            jarvis_voice::stt::resolve_parakeet_onnx_paths(&onnx_dir);
        let parakeet_ok = non_empty_file(&paths.whisper_dir.join("config.json"))
            && non_empty_file(&paths.whisper_dir.join("vocab.txt"))
            && parakeet_pre.is_some()
            && parakeet_enc.is_some()
            && parakeet_dec.is_some();
        let (whisper_enc, whisper_dec, whisper_past) =
            jarvis_voice::stt::resolve_whisper_onnx_paths(&onnx_dir);
        let whisper_has_onnx = whisper_enc.is_some() && whisper_dec.is_some();
        let whisper_has_safetensors = non_empty_file(&paths.whisper_dir.join("model.safetensors"));
        let whisper_has_kv_cache = whisper_past.is_some()
            || whisper_dec
                .as_deref()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.contains("merged"));
        let whisper_ok = parakeet_ok
            || (non_empty_file(&paths.whisper_dir.join("config.json"))
                && non_empty_file(&paths.whisper_dir.join("tokenizer.json"))
                && (whisper_has_onnx || whisper_has_safetensors));
        let piper_ok = non_empty_file(&paths.piper_onnx) && non_empty_file(&paths.piper_config);
        let kokoro_ok = non_empty_file(&paths.kokoro_onnx)
            && non_empty_file(&paths.kokoro_tokenizer)
            && non_empty_file(&paths.kokoro_voice);
        let ort_dll = jarvis_voice::ort_env::onnxruntime_dll_path();

        let alias_note = paths
            .alias_wake_onnx
            .as_ref()
            .filter(|p| non_empty_file(p))
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .map(|n| format!(" + alias {n}"))
            .unwrap_or_default();

        let whisper_detail = if whisper_ok {
            if parakeet_ok {
                format!("{} (Parakeet TDT ONNX)", paths.whisper_dir.display())
            } else if whisper_has_onnx && whisper_has_kv_cache {
                format!("{} (ONNX + KV-cache)", paths.whisper_dir.display())
            } else if whisper_has_onnx {
                format!("{} (ONNX)", paths.whisper_dir.display())
            } else {
                format!("{} (safetensors)", paths.whisper_dir.display())
            }
        } else {
            format!(
                "Missing config/vocab/ONNX weights in {}",
                paths.whisper_dir.display()
            )
        };

        let checks = vec![
            ModelCheck {
                name: "openWakeWord front-end",
                present: oww_fe,
                detail: if oww_fe {
                    "melspectrogram.onnx + embedding_model.onnx".to_owned()
                } else {
                    format!("Missing under {}", models_dir.join("openwakeword").display())
                },
            },
            ModelCheck {
                name: "Wake-word classifier",
                present: oww_cls,
                detail: if oww_cls {
                    let fname = paths
                        .primary_wake_onnx
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("hey_jarvis");
                    format!("{fname}{alias_note}")
                } else {
                    "Missing hey_jarvis_v0.1.onnx / jarvis_v2.onnx".to_owned()
                },
            },
            ModelCheck {
                name: "Silero VAD",
                present: vad_ok,
                detail: if vad_ok {
                    "vad/silero_vad.onnx".to_owned()
                } else {
                    "Missing vad/silero_vad.onnx".to_owned()
                },
            },
            ModelCheck {
                name: "Whisper STT",
                present: whisper_ok,
                detail: whisper_detail,
            },
            ModelCheck {
                name: "Piper JARVIS TTS",
                present: piper_ok,
                detail: if piper_ok {
                    paths
                        .piper_onnx
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("piper")
                        .to_owned()
                } else {
                    "Optional fallback missing (piper/jarvis-high.onnx)".to_owned()
                },
            },
            ModelCheck {
                name: "Kokoro British TTS",
                present: kokoro_ok,
                detail: if kokoro_ok {
                    paths
                        .kokoro_voice
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("kokoro")
                        .to_owned()
                } else {
                    "Optional fallback missing (kokoro/model_quantized.onnx)".to_owned()
                },
            },
            ModelCheck {
                name: "ONNX Runtime",
                present: ort_dll.is_some(),
                detail: match ort_dll {
                    Some(path) => path.display().to_string(),
                    None => "Missing onnxruntime.dll beside jarvis.exe".to_owned(),
                },
            },
        ];

        Self {
            models_dir: models_dir.to_path_buf(),
            checks,
        }
    }

    /// True when wake-word, VAD, Whisper STT, and at least one TTS voice are present.
    pub fn all_required_present(&self) -> bool {
        let has = |needle: &str| self.checks.iter().any(|c| c.name == needle && c.present);
        has("openWakeWord front-end")
            && has("Wake-word classifier")
            && has("Silero VAD")
            && has("Whisper STT")
            && (has("Piper JARVIS TTS") || has("Kokoro British TTS"))
    }
}

/// True if portable `settings.toml` (or `.bak` fallback) exists and has `configured = true`.
pub fn is_jarvis_configured(home: &PortableHome) -> bool {
    let settings_path = home.settings();
    let backup_path = settings_path.with_file_name("settings.toml.bak");
    let raw = match std::fs::read_to_string(&settings_path) {
        Ok(raw) => raw,
        Err(_) => match std::fs::read_to_string(&backup_path) {
            Ok(raw) => raw,
            Err(_) => return false,
        },
    };
    toml::from_str::<PortableSettingsFile>(&raw).is_ok_and(|f| f.configured)
}

/// Returns true when `path` exists as a regular file with non-zero size.
pub(crate) fn non_empty_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() > 0)
}

/// Loads [`JarvisGuiConfig`] from portable `settings.toml` (falling back to `.bak`
/// if missing, and preserving corrupt files as `.corrupt` before returning defaults).
pub fn load_gui_config(home: &PortableHome) -> JarvisGuiConfig {
    let mut cfg = JarvisGuiConfig::default_for(home);
    let settings_path = home.settings();
    let backup_path = settings_path.with_file_name("settings.toml.bak");
    let raw = match std::fs::read_to_string(&settings_path) {
        Ok(raw) => raw,
        Err(_) => match std::fs::read_to_string(&backup_path) {
            Ok(raw) => raw,
            Err(_) => return cfg,
        },
    };
    let file = match toml::from_str::<PortableSettingsFile>(&raw) {
        Ok(file) => file,
        Err(_) => {
            let corrupt_path = settings_path.with_file_name("settings.toml.corrupt");
            let _ = std::fs::copy(&settings_path, &corrupt_path);
            return cfg;
        }
    };

    cfg.configured = file.configured;
    cfg.default_model = file
        .model
        .default
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    cfg.llm = file.llm;
    if cfg.llm.model.trim().is_empty()
        && let Some(default_ref) = &cfg.default_model
    {
        if let Some((vendor, rest)) = default_ref.split_once('/') {
            if cfg.llm.provider.trim().is_empty()
                || cfg.llm.provider.trim().eq_ignore_ascii_case("auto")
            {
                cfg.llm.provider = vendor.to_ascii_lowercase();
            }
            cfg.llm.model = rest.to_owned();
        } else {
            cfg.llm.model = default_ref.clone();
        }
    }
    // Migrate the legacy single active API key into the per-provider store.
    let active_provider = cfg.llm.normalized_provider();
    let active_key = cfg.llm.api_key.trim().to_owned();
    if active_provider != "auto" && !active_key.is_empty() {
        cfg.llm
            .provider_api_keys
            .entry(active_provider)
            .or_insert(active_key);
    }
    cfg.voice = file.jarvis_voice;
    if cfg.voice.stt.repo_id != "istupakov/parakeet-tdt-0.6b-v2-onnx" {
        cfg.voice.stt.repo_id = "istupakov/parakeet-tdt-0.6b-v2-onnx".to_owned();
    }
    if matches!(
        cfg.voice.tts.voice.as_str(),
        "jarvis_piper" | "jarvis_piper_medium" | ""
    ) {
        cfg.voice.tts.voice = "jarvis_piper_high".to_owned();
    }
    cfg.policy = file.jarvis_policy;
    cfg.desktop = file.jarvis_desktop;
    cfg.persona = file.jarvis_persona;
    cfg.hud = file.jarvis_hud;
    cfg.memory = file.jarvis_memory;
    cfg
}

/// Saves all J.A.R.V.I.S. settings into portable `settings.toml` beside `jarvis.exe`.
pub fn save_gui_config(home: &PortableHome, cfg: &JarvisGuiConfig) -> Result<PathBuf, String> {
    home.ensure_dirs();
    let path = home.settings();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|err| format!("failed to create {}: {err}", parent.display()))?;
    }

    let synced_default = cfg.llm.effective_model_ref().or_else(|| {
        cfg.default_model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    });

    let file = PortableSettingsFile {
        configured: cfg.configured,
        model: ModelSection {
            default: synced_default,
        },
        llm: cfg.llm.clone(),
        jarvis_voice: cfg.voice.clone(),
        jarvis_policy: cfg.policy.clone(),
        jarvis_desktop: cfg.desktop.clone(),
        jarvis_persona: cfg.persona.clone(),
        jarvis_hud: cfg.hud.clone(),
        jarvis_memory: cfg.memory.clone(),
    };

    let body = toml::to_string_pretty(&file)
        .map_err(|err| format!("failed to serialize settings.toml: {err}"))?;
    atomic_write_file(&path, body.as_bytes())
        .map_err(|err| format!("failed to commit {}: {err}", path.display()))?;

    Ok(path)
}

/// Atomically writes `bytes` to `path` via a unique PID+sequence temp file + `sync_all()`.
pub(crate) fn atomic_write_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let pid = std::process::id();
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_file_name(format!("{file_name}.{pid}.{seq}.tmp"));
    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    let commit_res = commit_replacing_file(&tmp, path);
    if commit_res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    commit_res
}

/// Replaces `path` with `tmp` without ever deleting the live file before a
/// successful replacement. On Windows rename-over-existing fails, so the live
/// file is first moved to a side backup and restored on failure.
fn commit_replacing_file(tmp: &Path, path: &Path) -> std::io::Result<()> {
    match std::fs::rename(tmp, path) {
        Ok(()) => return Ok(()),
        Err(first_err) => {
            if !path.exists() {
                return Err(first_err);
            }
        }
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let backup = path.with_file_name(format!("{file_name}.bak"));
    let _ = std::fs::remove_file(&backup);
    std::fs::rename(path, &backup)?;
    match std::fs::rename(tmp, path) {
        Ok(()) => {
            let _ = std::fs::remove_file(&backup);
            Ok(())
        }
        Err(err) => {
            let _ = std::fs::rename(&backup, path);
            Err(err)
        }
    }
}

fn discover_skill_files(skills_dir: &Path) -> Vec<(String, PathBuf)> {
    let Ok(entries) = std::fs::read_dir(skills_dir) else {
        return Vec::new();
    };
    let mut skill_files: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() {
            let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if file_name.eq_ignore_ascii_case("README.md") {
                continue;
            }
            if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("md"))
            {
                let name = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or(file_name)
                    .to_owned();
                skill_files.push((name, path));
            }
        } else if path.is_dir() {
            let candidate = path.join("SKILL.md");
            if candidate.is_file() {
                let name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("skill")
                    .to_owned();
                skill_files.push((name, candidate));
            }
        }
    }
    skill_files.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    skill_files
}

/// Lists discovered skill names in `skills_dir` (`*.md` except `README.md`,
/// and `<subdir>/SKILL.md`), sorted alphabetically.
pub fn list_skill_names(skills_dir: &Path) -> Vec<String> {
    discover_skill_files(skills_dir)
        .into_iter()
        .map(|(name, _)| name)
        .collect()
}

/// Path to the persistent Control Center chat history JSON file.
pub fn chat_history_path(home: &PortableHome) -> PathBuf {
    home.logs_dir().join("chat_history.json")
}

/// Loads up to the latest 100 chat entries from `logs/chat_history.json`.
pub fn load_chat_history(home: &PortableHome) -> Vec<(String, String)> {
    let path = chat_history_path(home);
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(entries) = serde_json::from_str::<Vec<(String, String)>>(&raw) else {
        return Vec::new();
    };
    let skip = entries.len().saturating_sub(100);
    entries.into_iter().skip(skip).collect()
}

/// Saves up to the latest 100 chat entries atomically to `logs/chat_history.json`.
pub fn save_chat_history(home: &PortableHome, history: &[(String, String)]) {
    let _ = std::fs::create_dir_all(home.logs_dir());
    let skip = history.len().saturating_sub(100);
    let trimmed: Vec<&(String, String)> = history.iter().skip(skip).collect();
    if let Ok(json) = serde_json::to_string_pretty(&trimmed) {
        let path = chat_history_path(home);
        let _ = atomic_write_file(&path, json.as_bytes());
    }
}

/// Loads all non-empty skill Markdown files from `skills_dir` (`*.md` except
/// `README.md`, and `<subdir>/SKILL.md`) into a prompt section.
pub fn load_skills_prompt(skills_dir: &Path) -> String {
    let skill_files = discover_skill_files(skills_dir);

    const MAX_SKILL_BYTES: usize = 4_096;
    const MAX_TOTAL_SKILL_BYTES: usize = 16_384;
    let mut total_bytes = 0usize;
    let mut sections: Vec<String> = Vec::new();
    for (name, path) in skill_files {
        if total_bytes >= MAX_TOTAL_SKILL_BYTES {
            break;
        }
        let Ok(content) = std::fs::read_to_string(&path) else {
            continue;
        };
        let trimmed = content.trim();
        if trimmed.is_empty() {
            continue;
        }
        let budget = MAX_SKILL_BYTES.min(MAX_TOTAL_SKILL_BYTES - total_bytes);
        let mut slice = trimmed;
        if slice.len() > budget {
            let mut end = budget;
            while end > 0 && !slice.is_char_boundary(end) {
                end -= 1;
            }
            slice = &slice[..end];
        }
        total_bytes += slice.len();
        sections.push(format!("### Skill: {name}\n{slice}"));
    }

    if sections.is_empty() {
        String::new()
    } else {
        format!("Available Skills:\n\n{}", sections.join("\n\n"))
    }
}

/// Checks presence of common LLM provider environment variables (values are never exposed).
pub fn detected_provider_env_keys() -> Vec<(&'static str, bool)> {
    [
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENCODE_API_KEY",
        "OLLAMA_API_BASE_URL",
    ]
    .into_iter()
    .map(|var| {
        let present = std::env::var_os(var).is_some_and(|v| !v.is_empty());
        (var, present)
    })
    .collect()
}

/// Infers a default catalog model ID from configured environment variables.
pub fn auto_detect_model() -> Option<&'static str> {
    const CANDIDATES: &[(&str, &str)] = &[
        ("OPENAI_API_KEY", "openai/gpt-4o"),
        ("GEMINI_API_KEY", "gemini/gemini-2.5-flash"),
        ("ANTHROPIC_API_KEY", "anthropic/claude-sonnet-4-20250514"),
        ("OPENROUTER_API_KEY", "openrouter/openai/gpt-4o"),
        ("OPENCODE_API_KEY", "opencode/deepseek-v4.1-flash-free"),
        ("OLLAMA_API_BASE_URL", "ollama/llama3.2"),
    ];
    CANDIDATES
        .iter()
        .find(|(var, _)| std::env::var_os(var).is_some_and(|v| !v.is_empty()))
        .map(|(_, model)| *model)
}

/// Parses a comma-separated list from a text field into trimmed non-empty strings.
pub fn parse_csv_list(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Joins a string slice into a comma-separated text field value.
pub fn format_csv_list(items: &[String]) -> String {
    items.join(", ")
}

#[cfg(target_os = "windows")]
const STARTUP_RUN_KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";
#[cfg(target_os = "windows")]
const STARTUP_VALUE_NAME: &str = "J.A.R.V.I.S.";

/// Returns true when J.A.R.V.I.S. is registered to launch automatically at Windows sign-in.
pub fn is_launch_on_startup_enabled() -> bool {
    #[cfg(target_os = "windows")]
    {
        use winreg::RegKey;
        use winreg::enums::{HKEY_CURRENT_USER, KEY_READ};

        let hkcu = RegKey::predef(HKEY_CURRENT_USER);
        let Ok(exe) = std::env::current_exe() else {
            return false;
        };
        let exe_lower = exe.to_string_lossy().to_ascii_lowercase();
        hkcu.open_subkey_with_flags(STARTUP_RUN_KEY, KEY_READ)
            .ok()
            .and_then(|key| key.get_value::<String, _>(STARTUP_VALUE_NAME).ok())
            .is_some_and(|val| {
                let norm = val.trim().trim_matches('"').to_ascii_lowercase();
                !norm.is_empty() && norm == exe_lower
            })
    }
    #[cfg(not(target_os = "windows"))]
    {
        false
    }
}

/// Enables or disables automatic launch of the current `jarvis.exe` at Windows sign-in.
pub fn set_launch_on_startup(enabled: bool) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    {
        use winreg::RegKey;
        use winreg::enums::{HKEY_CURRENT_USER, KEY_SET_VALUE};

        let hkcu = RegKey::predef(HKEY_CURRENT_USER);
        if enabled {
            let (key, _) = hkcu
                .create_subkey(STARTUP_RUN_KEY)
                .map_err(|err| format!("failed to open Windows startup registry key: {err}"))?;
            let exe = std::env::current_exe()
                .map_err(|err| format!("failed to locate jarvis.exe: {err}"))?;
            let command = format!("\"{}\"", exe.display());
            key.set_value(STARTUP_VALUE_NAME, &command)
                .map_err(|err| format!("failed to enable Launch with Windows: {err}"))?;
        } else if let Ok(key) = hkcu.open_subkey_with_flags(STARTUP_RUN_KEY, KEY_SET_VALUE)
            && let Err(err) = key.delete_value(STARTUP_VALUE_NAME)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            return Err(format!("failed to disable Launch with Windows: {err}"));
        }
        Ok(())
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = enabled;
        Err("Launch with Windows is only supported on Windows.".to_owned())
    }
}
