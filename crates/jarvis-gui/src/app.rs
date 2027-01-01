//! Main Iced 0.14 application state, tabs, update loop, and views.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use iced::widget::{
    Space, button, canvas, checkbox, column, container, pick_list, row, scrollable,
    slider, text, text_input,
};
use iced::window::{self, Position};
use iced::{Alignment, Background, Element, Length, Point, Size, Subscription, Task, Theme, time};
use jarvis_desktop::CursorMode;
use jarvis_desktop::desktop_control::{self, DesktopAuditEntry, WindowInfo};
use jarvis_voice::audio::capture::list_input_devices;
use jarvis_voice::audio::playback::list_output_devices;
use jarvis_voice::worker::spawn_voice_worker;
use jarvis_voice::{
    DownloadEvent, ModelDownloadHandle, SentenceChunker, VoiceCommand, VoiceEvent, VoiceHandle,
    ensure_portable_onnxruntime, missing_download_specs, parse_voice_approval,
    spawn_bundle_models, spawn_model_download,
};

use crate::agent_bridge::{AgentCommand, AgentEvent, AgentHandle, spawn_agent_bridge};
use crate::arc_reactor::ReactorPhase;
use crate::memory::{MemoryCategory, MemorySource, SharedMemory};
use crate::floating_hud::{
    FloatingOrbCanvas, HudPlacement, configure_hud_window_native, hide_hud_window_native,
    hud_window_settings, load_hud_placement, save_hud_placement, show_hud_window_native,
};
use crate::floating_orb::{OrbAnimState, warm_up as warm_up_orb};
use crate::follow_up::reply_expects_follow_up;
use crate::settings_io::{
    JarvisGuiConfig, LLM_PROVIDERS, ModelHealth, PortableHome, format_csv_list,
    is_jarvis_configured, is_launch_on_startup_enabled, list_skill_names, load_chat_history,
    load_gui_config, load_skills_prompt, parse_csv_list, provider_preset, save_chat_history,
    save_gui_config, set_launch_on_startup,
};
use crate::theme::{
    AMBER, BG_DEEP, CYAN_CORE, GREEN_OK, RED_DANGER, TEXT_MUTED, TEXT_PRIMARY, alert_banner_style,
    assistant_bubble_style, badge_style, danger_button, divider_style, elevated_style,
    ghost_button, header_style, nav_button, pill_tab_button, primary_button, section_card_style,
    sidebar_style, subtle_panel_style, user_bubble_style,
};
use crate::tray::{TrayEvent, TrayHandle};
use crate::wake_reply::WakeGreeter;
use crate::wizard::{
    CURSOR_MODES, LlmWizardView, ModelTransferView, TTS_VOICES, WHISPER_MODEL_LABELS, WizardStep,
    cursor_mode_label, parse_cursor_mode, parse_whisper_model, view_wizard, whisper_model_label,
};

/// Startup launch mode for the unified system tray application.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaunchMode {
    /// Opens Floating HUD if configured, otherwise opens the Setup Wizard.
    Auto,
    /// Opens the Control Center dashboard (or Setup Wizard if not configured).
    ControlCenter,
    /// Opens directly to the Setup Wizard.
    SetupWizard,
    /// Opens directly to the floating orb HUD.
    HudOnly,
}

/// Top-level navigation tabs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Dashboard,
    Voice,
    Desktop,
    Settings,
    Wizard,
}

impl Tab {
    const ALL: &[Self] = &[
        Self::Dashboard,
        Self::Voice,
        Self::Desktop,
        Self::Settings,
        Self::Wizard,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Dashboard => "Home",
            Self::Voice => "Voice & Audio",
            Self::Desktop => "PC Control",
            Self::Settings => "Settings",
            Self::Wizard => "Setup Wizard",
        }
    }

    fn subtitle(self) -> &'static str {
        match self {
            Self::Dashboard => "Chat & live voice",
            Self::Voice => "Mic, wake word & speaker",
            Self::Desktop => "Windows, safety & audit",
            Self::Settings => "AI model, persona & logs",
            Self::Wizard => "Guided first-time setup",
        }
    }
}

/// Sub-sections inside the reorganized Settings tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsSection {
    LlmProvider,
    PersonaSkills,
    Memory,
    TrayPortable,
    Logs,
}

impl SettingsSection {
    const ALL: &[Self] = &[
        Self::TrayPortable,
        Self::LlmProvider,
        Self::PersonaSkills,
        Self::Memory,
        Self::Logs,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::TrayPortable => "General",
            Self::LlmProvider => "AI Model",
            Self::PersonaSkills => "Persona & Skills",
            Self::Memory => "Memory",
            Self::Logs => "Logs",
        }
    }
}

/// Filter categories for the Activity Logs panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogFilter {
    /// Show all log entries.
    All,
    /// Show voice, wake, user, AI, sleep, and barge-in entries.
    Voice,
    /// Show tool, timer, and skill entries.
    Tools,
    /// Show cloud escalation boundary entries.
    Cloud,
    /// Show emergency stop, error, and approval/denial entries.
    Alerts,
}

impl LogFilter {
    const ALL: &'static [LogFilter] = &[
        LogFilter::All,
        LogFilter::Voice,
        LogFilter::Tools,
        LogFilter::Cloud,
        LogFilter::Alerts,
    ];

    fn label(self) -> &'static str {
        match self {
            LogFilter::All => "All",
            LogFilter::Voice => "Voice",
            LogFilter::Tools => "Tools",
            LogFilter::Cloud => "Cloud",
            LogFilter::Alerts => "Alerts",
        }
    }

    fn matches(self, line: &str) -> bool {
        let lower = line.to_ascii_lowercase();
        match self {
            LogFilter::All => true,
            LogFilter::Voice => {
                line.contains("[VOICE]")
                    || line.contains("[WAKE]")
                    || line.contains("Wake:")
                    || line.contains("[USER]")
                    || line.contains("[AI]")
                    || line.contains("[BOT]")
                    || line.contains("[PROMPT")
                    || line.contains("[SLEEP]")
                    || line.contains("[INTERRUPT]")
                    || line.contains("[BARGE-IN]")
            }
            LogFilter::Tools => {
                line.contains("[TOOL")
                    || line.contains("[TIMER]")
                    || line.contains("[SKILLS]")
                    || line.contains("[MEMORY]")
            }
            LogFilter::Cloud => line.contains("[CLOUD"),
            LogFilter::Alerts => {
                line.contains("[STOP]")
                    || line.contains("[EMERGENCY STOP]")
                    || line.contains("[ERROR]")
                    || line.contains("[APPROVAL")
                    || line.contains("[DENIED]")
                    || lower.contains("failed")
                    || lower.contains("error")
            }
        }
    }
}

pub(crate) fn is_desktop_action_tool(name: &str) -> bool {
    matches!(
        name,
        "launch_app"
            | "focus_window"
            | "close_window"
            | "snap_window"
            | "maximize_window"
            | "minimize_window"
            | "resize_window"
            | "move_window_to_monitor"
            | "hide_other_windows"
            | "click_element"
            | "click_mark"
            | "type_mark"
            | "set_text"
            | "select_menu_item"
            | "mouse_move"
            | "mouse_click"
            | "mouse_drag"
            | "mouse_scroll"
            | "keyboard_type"
            | "keyboard_press"
            | "desktop_actions"
            | "undo_last_action"
            | "set_clipboard"
            | "system_media_control"
            | "system_power"
            | "set_timer"
            | "cancel_timer"
            | "draw_strokes"
            | "draw_shapes"
            | "render_picture"
            | "generate_image"
            | "arrange_workspace"
            | "spawn_background_task"
            | "cancel_background_task"
    )
}

pub(crate) fn is_pc_tool(name: &str) -> bool {
    is_desktop_action_tool(name)
        || matches!(
            name,
            "capture_screen"
                | "list_windows"
                | "find_element"
                | "list_elements"
                | "get_clipboard"
                | "get_system_status"
                | "get_now_playing"
                | "recognize_song"
                | "list_monitors"
                | "list_timers"
                | "find_files"
        )
}

pub(crate) fn format_desktop_confirmation(tool: &str, ok: bool, summary: &str) -> String {
    if !ok {
        return "I couldn't complete that desktop action, sir.".to_owned();
    }
    let cleaned = summary
        .trim()
        .strip_prefix("OK: ")
        .unwrap_or_else(|| summary.trim())
        .trim();
    if !cleaned.is_empty()
        && cleaned.chars().count() <= 90
        && !cleaned.contains('\n')
        && !cleaned.starts_with('{')
        && !cleaned.starts_with('[')
    {
        let mut msg = format!("Done, sir. {cleaned}");
        if !msg.ends_with('.') && !msg.ends_with('!') {
            msg.push('.');
        }
        return msg;
    }
    match tool {
        "launch_app" => "App launched, sir.",
        "focus_window"
        | "snap_window"
        | "maximize_window"
        | "minimize_window"
        | "resize_window"
        | "move_window_to_monitor"
        | "hide_other_windows"
        | "close_window" => "Window updated, sir.",
        "system_media_control" => "Media updated, sir.",
        "set_clipboard" => "Clipboard updated, sir.",
        "set_timer" | "cancel_timer" => "Timer updated, sir.",
        "undo_last_action" => "Undone, sir.",
        "draw_strokes" | "draw_shapes" => "Finished drawing, sir.",
        "render_picture" | "generate_image" => "Your picture is ready, sir.",
        "arrange_workspace" => "Workspace arranged, sir.",
        "spawn_background_task" => "Started that task in the background, sir.",
        "cancel_background_task" => "Background task cancelled, sir.",
        _ => "Done, sir.",
    }
    .to_owned()
}

fn log_line_color(line: &str) -> iced::Color {
    let lower = line.to_ascii_lowercase();
    if line.contains("[STOP]")
        || line.contains("[EMERGENCY STOP]")
        || line.contains("[ERROR]")
        || lower.contains("error")
        || lower.contains("denied")
    {
        RED_DANGER
    } else if line.contains("[CLOUD") || line.contains("[APPROVAL") {
        AMBER
    } else if line.contains("[TOOL")
        || line.contains("[TIMER]")
        || line.contains("[SKILLS]")
        || line.contains("[MEMORY]")
    {
        CYAN_CORE
    } else if line.contains("[USER]")
        || line.contains("[AI]")
        || line.contains("[BOT]")
        || line.contains("[VOICE]")
        || line.contains("[WAKE]")
    {
        GREEN_OK
    } else {
        TEXT_MUTED
    }
}

/// Messages driving the Iced Elm architecture loop.
#[derive(Debug, Clone)]
pub enum Message {
    Tick,
    SelectTab(Tab),
    SelectSettingsSection(SettingsSection),
    OpenControlCenter,
    OpenSetupWizard,
    ToggleHud,
    HudStartDrag,
    WindowOpened(window::Id),
    WindowRawId(window::Id, u64),
    WindowCloseRequested(window::Id),
    WindowMoved(window::Id, Point),
    WindowClosed(window::Id),
    QuitApp,
    LlmProviderSelected(String),
    LlmModelChanged(String),
    LlmApiKeyChanged(String),
    LlmBaseUrlChanged(String),
    ToggleShowApiKey,
    ConnectLlmProvider,
    ReasoningStrengthSelected(crate::settings_io::ReasoningStrength),
    ConfirmCloudUploadsToggled(bool),
    ApplySafetyPreset(crate::settings_io::SafetyPreset),
    ConfirmCloudPrompt { allow: bool, remember_session: bool },
    FetchModels,
    FetchedModels(u64, Result<Vec<String>, String>),
    OpenFolder(PathBuf),
    ClearLogs,
    ClearChat,
    UseStarterPrompt(String),
    LogSearchChanged(String),
    LogFilterSelected(LogFilter),
    ReloadSkills,
    MemoryEnabledToggled(bool),
    MemoryAutoLearnToggled(bool),
    MemoryInputChanged(String),
    AddManualMemory,
    TogglePinMemory(u64),
    DeleteMemory(u64),
    ClearAllMemories,
    DownloadEmbeddingModel,
    WizardNext,
    WizardPrev,
    WizardGoTo(WizardStep),
    FinishWizard,
    ModelsDirChanged(String),
    BrowseModelsDir,
    ModelsDirPicked(Option<PathBuf>),
    RescanModels,
    DownloadMissingModels,
    CancelModelDownload,
    BundleModelsFromFolder,
    BundleModelsFolderPicked(Option<PathBuf>),
    IncludeKokoroToggled(bool),
    WhisperModelSelected(String),
    InputDeviceSelected(String),
    OutputDeviceSelected(String),
    WakeWordEnabledToggled(bool),
    WakeThresholdChanged(f32),
    AliasThresholdChanged(f32),
    GoodbyeThresholdChanged(f32),
    WakePromptDelayChanged(f32),
    LowLatencyToggled(bool),
    FollowUpEnabledToggled(bool),
    TtsVoiceSelected(String),
    TtsSpeedChanged(f32),
    TtsVolumeChanged(f32),
    DesktopEnabledToggled(bool),
    CursorModeSelected(CursorMode),
    VoiceConciseToggled(bool),
    AllowRiskyToggled(bool),
    ScreenshotWidthChanged(f32),
    AppAllowlistChanged(String),
    AppDenylistChanged(String),
    UrlDenylistChanged(String),
    CustomPromptChanged(String),
    HudAutoHideSecondsChanged(f32),
    DismissKeybindChanged(String),
    LaunchOnStartupToggled(bool),
    SaveSettings,
    StartVoice,
    StopVoice,
    TestVoice,
    ListenNow,
    ToggleMute,
    StopSpeaking,
    TogglePause,
    ToggleEmergencyStop,
    RefreshWindows,
    RescanApps,
    AppSearchChanged(String),
    LaunchMappedApp(String),
    FocusWindow(String),
    PromptInputChanged(String),
    SendPrompt,
    AnswerAsk(bool),
    DismissBanner,
}

struct ModelTransferState {
    handle: Option<ModelDownloadHandle>,
    mode_label: &'static str,
    completed_files: usize,
    total_files: usize,
    current_file: String,
    file_downloaded: u64,
    file_total: Option<u64>,
    include_kokoro: bool,
    missing_count: usize,
}

impl ModelTransferState {
    fn new(missing_count: usize) -> Self {
        Self {
            handle: None,
            mode_label: "Download",
            completed_files: 0,
            total_files: 0,
            current_file: String::new(),
            file_downloaded: 0,
            file_total: None,
            include_kokoro: true,
            missing_count,
        }
    }

    fn as_view(&self) -> ModelTransferView<'_> {
        ModelTransferView {
            active: self.handle.is_some(),
            mode_label: self.mode_label,
            completed_files: self.completed_files,
            total_files: self.total_files,
            current_file: &self.current_file,
            file_downloaded: self.file_downloaded,
            file_total: self.file_total,
            include_kokoro: self.include_kokoro,
            missing_count: self.missing_count,
        }
    }
}

/// Full J.A.R.V.I.S. Iced GUI application state.
pub struct JarvisGuiApp {
    home: PortableHome,
    config: JarvisGuiConfig,
    model_health: ModelHealth,
    model_transfer: ModelTransferState,
    active_tab: Tab,
    settings_section: SettingsSection,
    launch_on_startup: bool,
    wizard_step: WizardStep,
    hud_window: Option<window::Id>,
    hud_raw_id: Option<u64>,
    hud_visible: bool,
    last_voice_hud_active: bool,
    hud_closing: bool,
    hud_hide_after_clear_frame: bool,
    hud_position: Option<Point>,
    control_window: Option<window::Id>,
    tray: Option<TrayHandle>,
    hud_presence: f32,
    orb_anim: OrbAnimState,
    orb_time: f32,
    last_frame: Instant,
    hud_last_activity: Instant,
    hud_status_text: String,
    hud_user_text: String,
    hud_ai_text: String,
    hud_caption_updated_at: Option<Instant>,
    hud_caption_alpha: f32,
    hud_active_tool: Option<String>,
    hud_active_tool_count: usize,
    agent_turn_active: bool,
    turn_desktop_action_outcome: Option<(String, bool, String)>,
    turn_action_acknowledged: bool,
    active_turn_id: u64,
    last_embedder_idle_check: Instant,
    hud_position_dirty: Option<Instant>,
    reactor_phase: ReactorPhase,
    voice_worker: Option<VoiceHandle>,
    spawned_voice_config: Option<jarvis_voice::JarvisVoiceSettings>,
    agent_bridge: Option<AgentHandle>,
    connected_model: Option<String>,
    llm_provider: String,
    llm_model_text: String,
    llm_api_key_text: String,
    llm_base_url_text: String,
    show_api_key: bool,
    llm_error: Option<String>,
    confirm_cloud_uploads: bool,
    cloud_prompt_session_approved: bool,
    pending_cloud_prompt: Option<(String, String, String)>,
    pending_cloud_prompt_is_voice: bool,
    fetched_models: Vec<String>,
    fetching_models: bool,
    fetch_models_seq: u64,
    pending_ask: Option<(String, String)>,
    speech_chunker: SentenceChunker,
    streaming_reply_idx: Option<usize>,
    turn_reply_text: String,
    input_devices: Vec<String>,
    output_devices: Vec<String>,
    open_windows: Vec<WindowInfo>,
    audit_entries: Vec<DesktopAuditEntry>,
    mapped_apps: Vec<jarvis_desktop::app_index::MappedApp>,
    mapped_apps_generation: u64,
    mapped_apps_scanning: bool,
    app_search_text: String,
    transcript: Vec<(String, String)>,
    prompt_input: String,
    logs: VecDeque<String>,
    log_search: String,
    log_filter: LogFilter,
    system_vitals: String,
    last_vitals_refresh: Instant,
    mic_vu_level: f32,
    loaded_skills: Vec<String>,
    memory: SharedMemory,
    cached_memory_count: usize,
    cached_memory_entries: Vec<crate::memory::MemoryEntry>,
    cached_memory_semantic_active: bool,
    memory_input: String,
    embedding_download: Option<ModelDownloadHandle>,
    emergency_stop: bool,
    paused: bool,
    status_banner: Option<(bool, String)>,
    models_dir_text: String,
    app_allowlist_text: String,
    app_denylist_text: String,
    url_denylist_text: String,
    dismiss_keybind_text: String,
    dismiss_keybind_vks: Vec<u16>,
    dismiss_keybind_was_down: bool,
    custom_prompt_text: String,
    wake_greeter: WakeGreeter,
}

impl JarvisGuiApp {
    /// Initializes the unified system tray application for `home` and `mode`.
    pub fn boot(home: PortableHome, mode: LaunchMode) -> (Self, Task<Message>) {
        home.ensure_dirs();
        // Clear any stale cross-process emergency stop sentinel from a previous run.
        let _ = std::fs::remove_file(home.emergency_stop_flag());
        desktop_control::clear_emergency_stop();
        jarvis_desktop::config::set_audit_logs_dir(home.logs_dir());
        let config = load_gui_config(&home);
        jarvis_desktop::set_cursor_mode(config.desktop.cursor_mode);
        let configured = is_jarvis_configured(&home);
        let resolved_models = config.voice.resolve_models_dir(Some(home.root()));
        let model_health = ModelHealth::inspect(&resolved_models, &config.voice);
        let initial_missing = missing_download_specs(&resolved_models, &config.voice, true).len();
        let model_transfer = ModelTransferState::new(initial_missing);
        let models_dir_text = config
            .voice
            .models_dir
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| resolved_models.display().to_string());

        let input_devices = list_input_devices();
        let output_devices = list_output_devices();
        let open_windows = desktop_control::list_windows();
        jarvis_desktop::app_index::ensure_watcher_started();
        let app_snap = jarvis_desktop::app_index::snapshot();
        let audit_entries = desktop_control::recent_desktop_audit(20);

        let app_allowlist_text = format_csv_list(&config.policy.app_allowlist);
        let app_denylist_text = format_csv_list(&config.policy.app_denylist);
        let url_denylist_text = format_csv_list(&config.desktop.url_denylist);
        let dismiss_keybind_text = config.hud.dismiss_keybind.clone();
        let dismiss_keybind_vks = {
            let trimmed = dismiss_keybind_text.trim();
            if trimmed.is_empty() {
                Vec::new()
            } else {
                desktop_control::parse_key_combo(trimmed).unwrap_or_default()
            }
        };
        let custom_prompt_text = config.persona.system_prompt.clone().unwrap_or_default();
        let llm_provider = config.llm.normalized_provider();
        let llm_model_text = config.llm.model.clone();
        let llm_api_key_text = config.llm.api_key.clone();
        let llm_base_url_text = config.llm.base_url.clone();

        let (open_hud, hud_visible_init, open_control, active_tab) = match mode {
            LaunchMode::Auto => {
                if configured {
                    (true, false, false, Tab::Dashboard)
                } else {
                    (false, false, true, Tab::Wizard)
                }
            }
            LaunchMode::ControlCenter => {
                if configured {
                    (true, false, true, Tab::Dashboard)
                } else {
                    (false, false, true, Tab::Wizard)
                }
            }
            LaunchMode::SetupWizard => (false, false, true, Tab::Wizard),
            LaunchMode::HudOnly => (true, true, false, Tab::Dashboard),
        };

        let mut logs = VecDeque::from([format!(
            "Initialized J.A.R.V.I.S. (Portable root: {})",
            home.root().display()
        )]);
        if !configured {
            logs.push_back("First-run detected: opened Setup Wizard.".to_owned());
        }
        let agent_bridge = match spawn_agent_bridge(home.clone()) {
            Ok(handle) => Some(handle),
            Err(err) => {
                logs.push_back(format!("Embedded agent failed to start: {err}"));
                None
            }
        };

        let tray = Some(TrayHandle::spawn());

        let (control_window, control_task) = if open_control {
            let (id, task) = open_control_window();
            (Some(id), task.map(Message::WindowOpened))
        } else {
            (None, Task::none())
        };

        warm_up_orb();
        let (hud_window, hud_task) = if open_hud {
            let (id, task) = open_hud_window(&home, hud_visible_init);
            (Some(id), task.map(Message::WindowOpened))
        } else {
            (None, Task::none())
        };
        let hud_position = load_hud_placement(&home).point();

        let confirm_cloud_uploads = config.llm.confirm_cloud_uploads;
        let initial_transcript = {
            let loaded = load_chat_history(&home);
            if loaded.is_empty() {
                vec![(
                    "J.A.R.V.I.S.".to_owned(),
                    "Good evening, sir. All local interface systems are standing by.".to_owned(),
                )]
            } else {
                loaded
            }
        };
        let initial_skills = list_skill_names(&home.skills_dir());
        let shared_memory = agent_bridge
            .as_ref()
            .map(AgentHandle::memory)
            .unwrap_or_else(|| {
                SharedMemory::load_with_embeddings(
                    home.memory_db_file(),
                    Some(home.memory_file()),
                    Some(home.embedding_model_dir()),
                    config.memory.max_entries,
                )
            });
        let mut app = Self {
            home,
            config,
            model_health,
            model_transfer,
            active_tab,
            settings_section: SettingsSection::TrayPortable,
            launch_on_startup: is_launch_on_startup_enabled(),
            wizard_step: WizardStep::Welcome,
            hud_window,
            hud_raw_id: None,
            hud_visible: hud_visible_init,
            last_voice_hud_active: false,
            hud_closing: false,
            hud_hide_after_clear_frame: false,
            hud_position,
            control_window,
            tray,
            hud_presence: 0.0,
            orb_anim: OrbAnimState::new(ReactorPhase::Standby),
            orb_time: 0.0,
            last_frame: Instant::now(),
            hud_last_activity: Instant::now(),
            hud_status_text: "Say \"Hey Jarvis\"".to_owned(),
            hud_user_text: String::new(),
            hud_ai_text: String::new(),
            hud_caption_updated_at: None,
            hud_caption_alpha: 1.0,
            hud_active_tool: None,
            hud_active_tool_count: 0,
            agent_turn_active: false,
            turn_desktop_action_outcome: None,
            turn_action_acknowledged: false,
            active_turn_id: 0,
            last_embedder_idle_check: Instant::now(),
            hud_position_dirty: None,
            reactor_phase: ReactorPhase::Standby,
            voice_worker: None,
            spawned_voice_config: None,
            agent_bridge,
            connected_model: None,
            llm_provider,
            llm_model_text,
            llm_api_key_text,
            llm_base_url_text,
            show_api_key: false,
            llm_error: None,
            confirm_cloud_uploads,
            cloud_prompt_session_approved: false,
            pending_cloud_prompt: None,
            pending_cloud_prompt_is_voice: false,
            fetched_models: Vec::new(),
            fetching_models: false,
            fetch_models_seq: 0,
            pending_ask: None,
            speech_chunker: SentenceChunker::new(10),
            streaming_reply_idx: None,
            turn_reply_text: String::new(),
            input_devices,
            output_devices,
            open_windows,
            audit_entries,
            mapped_apps: app_snap.apps,
            mapped_apps_generation: app_snap.generation,
            mapped_apps_scanning: app_snap.scanning,
            app_search_text: String::new(),
            transcript: initial_transcript,
            prompt_input: String::new(),
            logs,
            log_search: String::new(),
            log_filter: LogFilter::All,
            system_vitals: jarvis_desktop::system_tools::get_system_status_summary(),
            last_vitals_refresh: Instant::now(),
            mic_vu_level: 0.0,
            loaded_skills: initial_skills,
            cached_memory_count: shared_memory.len(),
            cached_memory_entries: shared_memory.snapshot_entries(),
            cached_memory_semantic_active: shared_memory.is_semantic_active(),
            memory: shared_memory,
            memory_input: String::new(),
            embedding_download: None,
            emergency_stop: desktop_control::emergency_stop_requested(),
            paused: desktop_control::is_paused(),
            status_banner: None,
            models_dir_text,
            app_allowlist_text,
            app_denylist_text,
            url_denylist_text,
            dismiss_keybind_text,
            dismiss_keybind_vks,
            dismiss_keybind_was_down: false,
            custom_prompt_text,
            wake_greeter: WakeGreeter::new(),
        };

        if (configured && app.model_health.all_required_present())
            || matches!(mode, LaunchMode::HudOnly)
        {
            app.ensure_voice_worker_started();
        }

        (app, Task::batch([control_task, hud_task]))
    }

    /// Per-window title for the multi-window system tray daemon.
    pub fn window_title(&self, id: window::Id) -> String {
        if self.hud_window == Some(id) {
            "J.A.R.V.I.S. HUD".to_owned()
        } else {
            "J.A.R.V.I.S. — Control Center".to_owned()
        }
    }

    /// Periodic tick driving animations, polling background events, and handling window events.
    pub fn subscription(&self) -> Subscription<Message> {
        let animating = self.hud_visible
            || matches!(
                self.reactor_phase,
                ReactorPhase::Listening | ReactorPhase::Thinking | ReactorPhase::Speaking
            )
            || (self.control_window.is_some() && self.active_tab == Tab::Dashboard);
        let interval = if animating {
            Duration::from_millis(16)
        } else if self.voice_worker.is_some()
            || self.model_transfer.handle.is_some()
            || self.embedding_download.is_some()
        {
            Duration::from_millis(50)
        } else {
            Duration::from_millis(200)
        };
        let tick = time::every(interval).map(|_| Message::Tick);
        let closes = window::close_requests().map(Message::WindowCloseRequested);
        let win_events = window::events().filter_map(|(id, event)| match event {
            window::Event::Moved(pos) => Some(Message::WindowMoved(id, pos)),
            window::Event::Closed => Some(Message::WindowClosed(id)),
            _ => None,
        });
        Subscription::batch([tick, closes, win_events])
    }

    /// Elm update handler.
    pub fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Tick => {
                let now = Instant::now();
                let dt = now
                    .duration_since(self.last_frame)
                    .as_secs_f32()
                    .clamp(0.001, 0.1);
                let current_app_gen = jarvis_desktop::app_index::generation();
                if current_app_gen != self.mapped_apps_generation {
                    let snap = jarvis_desktop::app_index::snapshot();
                    self.mapped_apps = snap.apps;
                    self.mapped_apps_generation = snap.generation;
                    self.mapped_apps_scanning = snap.scanning;
                } else {
                    self.mapped_apps_scanning = jarvis_desktop::app_index::is_scanning();
                }
                self.last_frame = now;
                let mut tasks: Vec<Task<Message>> = Vec::new();
                let voice_hud_active = self.has_active_interaction();
                if voice_hud_active != self.last_voice_hud_active
                    && let Some(worker) = &self.voice_worker
                {
                    worker.send(VoiceCommand::SetHudActive(voice_hud_active));
                    self.last_voice_hud_active = voice_hud_active;
                }
                if self.hud_visible {
                    if self.hud_closing {
                        if self.hud_hide_after_clear_frame {
                            self.hud_hide_after_clear_frame = false;
                            self.hud_closing = false;
                            self.hud_visible = false;
                            if !self.hud_raw_id.is_some_and(hide_hud_window_native)
                                && let Some(id) = self.hud_window
                            {
                                tasks.push(window::set_mode(id, window::Mode::Hidden));
                            }
                        } else {
                            self.hud_presence = (self.hud_presence - dt / 0.24).max(0.0);
                            if self.hud_presence <= 0.001 {
                                self.hud_presence = 0.0;
                                self.hud_hide_after_clear_frame = true;
                            }
                        }
                    } else {
                        self.hud_presence = (self.hud_presence + dt / 0.34).min(1.0);
                    }
                }
                let orb_visible = self.hud_visible
                    || (self.control_window.is_some() && self.active_tab == Tab::Dashboard);
                if orb_visible {
                    self.orb_time = (self.orb_time + dt) % (std::f32::consts::TAU * 1000.0);
                    let in_level = self
                        .voice_worker
                        .as_ref()
                        .map_or(0.0, VoiceHandle::input_level);
                    let out_level = self
                        .voice_worker
                        .as_ref()
                        .map_or(0.0, VoiceHandle::output_level);
                    self.orb_anim
                        .update(dt, self.reactor_phase, in_level, out_level);
                    let decay = 0.72_f32.powf(dt * 60.0);
                    self.mic_vu_level =
                        (self.mic_vu_level * decay).max((in_level * 3.5).clamp(0.0, 1.0));
                }
                if self.control_window.is_some()
                    && self.active_tab == Tab::Dashboard
                    && now.duration_since(self.last_vitals_refresh) >= Duration::from_secs(5)
                {
                    self.system_vitals = jarvis_desktop::system_tools::get_system_status_summary();
                    self.last_vitals_refresh = now;
                }
                let voice_task = self.poll_voice_events();
                let agent_task = self.poll_agent_events();
                self.sync_pause_state();
                self.poll_model_transfer_events();
                self.poll_embedding_download();
                if !self.dismiss_keybind_vks.is_empty() {
                    let down = desktop_control::is_key_combo_down(&self.dismiss_keybind_vks);
                    if down
                        && !self.dismiss_keybind_was_down
                        && self.has_active_interaction()
                    {
                        let label =
                            format!("dismiss keybind ({})", self.config.hud.dismiss_keybind);
                        tasks.push(self.handle_sleep_phrase(&label));
                    }
                    self.dismiss_keybind_was_down = down;
                } else {
                    self.dismiss_keybind_was_down = false;
                }
                if now.duration_since(self.last_embedder_idle_check) >= Duration::from_secs(10) {
                    self.memory.unload_idle_embedder();
                    self.last_embedder_idle_check = now;
                }
                let tray_task = self.poll_tray_events();
                tasks.push(voice_task);
                tasks.push(agent_task);
                tasks.push(tray_task);
                for due in jarvis_desktop::system_tools::take_due_timers() {
                    let msg = format!("Timer finished: {}.", due.label);
                    self.status_banner = Some((true, msg.clone()));
                    self.push_log(format!("[TIMER] {msg}"));
                    self.hud_ai_text = msg.clone();
                    self.hud_caption_updated_at = Some(now);
                    self.hud_caption_alpha = 1.0;
                    if let Some(worker) = &self.voice_worker {
                        worker.send(VoiceCommand::PlayChime(jarvis_voice::ChimeKind::Approval));
                        worker.send(VoiceCommand::Speak(msg));
                    }
                    tasks.push(self.show_hud_window());
                }
                if let Some(dirty_at) = self.hud_position_dirty
                    && now.duration_since(dirty_at) >= Duration::from_millis(400)
                {
                    self.hud_position_dirty = None;
                    self.persist_hud_position();
                }
                if self.hud_visible && (!self.hud_user_text.is_empty() || !self.hud_ai_text.is_empty()) {
                    let hold_caption = matches!(
                        self.reactor_phase,
                        ReactorPhase::Thinking | ReactorPhase::Speaking
                    ) || self.pending_ask.is_some()
                        || self.pending_cloud_prompt.is_some()
                        || self
                            .voice_worker
                            .as_ref()
                            .is_some_and(VoiceHandle::is_speaking);
                    if hold_caption {
                        self.hud_caption_updated_at = Some(now);
                        self.hud_caption_alpha = 1.0;
                    } else {
                        let elapsed = self
                            .hud_caption_updated_at
                            .map_or(0.0, |t| now.duration_since(t).as_secs_f32());
                        self.hud_caption_alpha = crate::floating_hud::hud_caption_alpha(elapsed);
                        if self.hud_caption_alpha <= 0.001 {
                            self.hud_user_text.clear();
                            self.hud_ai_text.clear();
                            self.hud_caption_updated_at = None;
                            self.hud_caption_alpha = 1.0;
                        }
                    }
                }
                if self.hud_visible && !self.hud_closing && self.config.hud.auto_hide_seconds > 0 {
                    let active = matches!(
                        self.reactor_phase,
                        ReactorPhase::Listening
                            | ReactorPhase::Thinking
                            | ReactorPhase::Speaking
                            | ReactorPhase::Paused
                    ) || self.emergency_stop
                        || self.paused
                        || self.agent_turn_active
                        || self.hud_active_tool.is_some()
                        || self.streaming_reply_idx.is_some()
                        || self.pending_ask.is_some()
                        || self.pending_cloud_prompt.is_some()
                        || self
                            .voice_worker
                            .as_ref()
                            .is_some_and(|w| w.is_speaking() || w.is_listening());
                    if active {
                        self.hud_last_activity = now;
                    } else if now.duration_since(self.hud_last_activity)
                        >= Duration::from_secs(self.config.hud.auto_hide_seconds)
                    {
                        tasks.push(self.hide_hud_window());
                    }
                }
                return Task::batch(tasks);
            }
            Message::SelectTab(tab) => {
                self.active_tab = tab;
                if tab == Tab::Desktop {
                    self.open_windows = desktop_control::list_windows();
                    self.audit_entries = desktop_control::recent_desktop_audit(20);
                } else if tab == Tab::Voice {
                    self.input_devices = list_input_devices();
                    self.output_devices = list_output_devices();
                }
            }
            Message::SelectSettingsSection(section) => {
                self.settings_section = section;
            }
            Message::OpenControlCenter => {
                return self.open_or_focus_control_center(None);
            }
            Message::OpenSetupWizard => {
                return self.open_or_focus_control_center(Some(Tab::Wizard));
            }
            Message::ToggleHud => {
                return self.toggle_hud_window();
            }
            Message::HudStartDrag => {
                self.hud_last_activity = Instant::now();
                if let Some(id) = self.hud_window {
                    return window::drag(id);
                }
            }
            Message::WindowOpened(id) => {
                if self.hud_window == Some(id) {
                    return window::raw_id::<Message>(id)
                        .map(move |raw| Message::WindowRawId(id, raw));
                }
            }
            Message::WindowRawId(id, raw_id) => {
                if self.hud_window == Some(id) {
                    self.hud_raw_id = Some(raw_id);
                    configure_hud_window_native(raw_id);
                }
            }
            Message::WindowCloseRequested(id) => {
                if self.hud_window == Some(id) {
                    if self.hud_visible {
                        return self.hide_hud_window();
                    }
                    return Task::none();
                } else if self.control_window == Some(id) {
                    self.control_window = None;
                }
                return window::close(id);
            }
            Message::WindowMoved(id, pos) => {
                if self.hud_window == Some(id)
                    && self.hud_visible
                    && pos.x.is_finite()
                    && pos.y.is_finite()
                    && pos.x > -10_000.0
                    && pos.y > -10_000.0
                {
                    self.hud_last_activity = Instant::now();
                    self.hud_position = Some(pos);
                    self.hud_position_dirty = Some(Instant::now());
                }
            }
            Message::WindowClosed(id) => {
                if self.hud_window == Some(id) {
                    self.persist_hud_position();
                    self.hud_window = None;
                    self.hud_raw_id = None;
                    self.hud_visible = false;
                } else if self.control_window == Some(id) {
                    self.control_window = None;
                }
            }
            Message::QuitApp => {
                self.persist_hud_position();
                let _ = std::fs::remove_file(self.home.emergency_stop_flag());
                desktop_control::clear_emergency_stop();
                if let Some(handle) = self.model_transfer.handle.take() {
                    handle.cancel();
                }
                if let Some(handle) = self.embedding_download.take() {
                    handle.cancel();
                }
                if let Some(mut agent) = self.agent_bridge.take() {
                    agent.shutdown();
                }
                if let Some(mut worker) = self.voice_worker.take() {
                    worker.shutdown();
                }
                if let Some(mut tray) = self.tray.take() {
                    tray.shutdown();
                }
                return iced::exit();
            }
            Message::LlmProviderSelected(provider_id) => {
                let preset = provider_preset(&provider_id);
                self.llm_provider = preset.id.to_owned();
                self.llm_api_key_text = self.config.llm.api_key_for_provider(preset.id);
                if !preset.default_model.is_empty() {
                    self.llm_model_text = preset.default_model.to_owned();
                } else if preset.id == "auto" {
                    self.llm_model_text.clear();
                }
                self.llm_base_url_text = preset.default_base_url.to_owned();
                self.llm_error = None;
                self.cloud_prompt_session_approved = false;
                self.pending_cloud_prompt = None;
                self.fetched_models.clear();
                self.fetching_models = false;
                self.fetch_models_seq = self.fetch_models_seq.wrapping_add(1);
            }
            Message::ApplySafetyPreset(preset) => {
                preset.apply(&mut self.config);
                self.confirm_cloud_uploads = self.config.llm.confirm_cloud_uploads;
                if !self.confirm_cloud_uploads {
                    self.cloud_prompt_session_approved = true;
                    let was_voice = std::mem::take(&mut self.pending_cloud_prompt_is_voice);
                    if let Some((text, _, _)) = self.pending_cloud_prompt.take() {
                        self.dispatch_user_message(text, if was_voice { "voice" } else { "approved-cloud" });
                    }
                } else {
                    self.cloud_prompt_session_approved = false;
                }
                let _ = save_gui_config(&self.home, &self.config);
                if let Some(agent) = &self.agent_bridge {
                    agent.send(AgentCommand::UpdatePolicy(self.config.policy.clone()));
                    agent.send(AgentCommand::UpdateCloudConfirm(self.confirm_cloud_uploads));
                    agent.send(AgentCommand::UpdateDesktop(self.config.desktop.clone()));
                }
                self.push_log(format!(
                    "[SAFETY] Applied safety preset: {} ({})",
                    preset.label(),
                    preset.description()
                ));
                self.status_banner = Some((
                    true,
                    format!("Safety preset set to {}.", preset.label()),
                ));
            }
            Message::ConfirmCloudUploadsToggled(enabled) => {
                self.confirm_cloud_uploads = enabled;
                self.config.llm.confirm_cloud_uploads = enabled;
                if enabled {
                    self.cloud_prompt_session_approved = false;
                    self.push_log("[CLOUD GUARD] Cloud upload confirmations ENABLED.");
                } else {
                    self.cloud_prompt_session_approved = true;
                    self.push_log("[CLOUD GUARD] Allow all cloud uploads ENABLED — prompts and desktop context will send to cloud without confirmation.");
                    let was_voice = std::mem::take(&mut self.pending_cloud_prompt_is_voice);
                    if let Some((text, _, _)) = self.pending_cloud_prompt.take() {
                        self.dispatch_user_message(text, if was_voice { "voice" } else { "approved-cloud" });
                    }
                }
                let _ = save_gui_config(&self.home, &self.config);
                if let Some(agent) = &self.agent_bridge {
                    agent.send(AgentCommand::UpdateCloudConfirm(self.confirm_cloud_uploads));
                }
            }
            Message::ConfirmCloudPrompt {
                allow,
                remember_session,
            } => {
                let pending = self.pending_cloud_prompt.take();
                let was_voice = std::mem::take(&mut self.pending_cloud_prompt_is_voice);
                if let Some((text, _, _)) = pending {
                    if allow {
                        if remember_session {
                            self.cloud_prompt_session_approved = true;
                            self.push_log("[CLOUD GUARD] Allowed cloud prompts for this session.");
                        } else {
                            self.push_log("[CLOUD GUARD] Allowed single cloud prompt.");
                        }
                        self.dispatch_user_message(text, if was_voice { "voice" } else { "approved-cloud" });
                    } else {
                        self.push_log(
                            "[CLOUD GUARD] Cancelled cloud upload — prompt kept local.".to_owned(),
                        );
                    }
                }
            }
            Message::FetchModels => {
                self.fetch_models_seq = self.fetch_models_seq.wrapping_add(1);
                let seq = self.fetch_models_seq;
                self.fetching_models = true;
                self.llm_error = None;
                let provider = self.llm_provider.clone();
                let api_key = self.llm_api_key_text.clone();
                let base_url = self.llm_base_url_text.clone();
                return Task::perform(
                    crate::agent_bridge::fetch_provider_models(provider, api_key, base_url),
                    move |res| Message::FetchedModels(seq, res),
                );
            }
            Message::FetchedModels(seq, result) => {
                if seq != self.fetch_models_seq {
                    return Task::none();
                }
                self.fetching_models = false;
                match result {
                    Ok(models) => {
                        self.push_log(format!(
                            "Fetched {} model(s) for {}.",
                            models.len(),
                            self.llm_provider
                        ));
                        self.fetched_models = models;
                    }
                    Err(err) => {
                        self.llm_error = Some(err.clone());
                        self.push_log(format!("Fetch models failed: {err}"));
                    }
                }
            }
            Message::LlmModelChanged(val) => {
                self.llm_model_text = val;
                self.llm_error = None;
            }
            Message::LlmApiKeyChanged(val) => {
                self.llm_api_key_text = val;
                self.llm_error = None;
            }
            Message::LlmBaseUrlChanged(val) => {
                self.llm_base_url_text = val;
                self.llm_error = None;
            }
            Message::ToggleShowApiKey => {
                self.show_api_key = !self.show_api_key;
            }
            Message::ReasoningStrengthSelected(strength) => {
                self.config.llm.reasoning_strength = strength;
                if let Some(agent) = &self.agent_bridge {
                    agent.send(AgentCommand::UpdateReasoningStrength(strength));
                }
                if let Err(err) = save_gui_config(&self.home, &self.config) {
                    self.push_log(&err);
                    self.status_banner = Some((false, err));
                }
            }
            Message::ConnectLlmProvider => {
                let previous_llm = self.config.llm.clone();
                self.sync_text_fields_into_config();
                if self.config.llm != previous_llm {
                    self.cloud_prompt_session_approved = false;
                    self.pending_cloud_prompt = None;
                    self.connected_model = None;
                }
                self.llm_error = None;
                if let Err(err) = save_gui_config(&self.home, &self.config) {
                    self.push_log(&err);
                    self.status_banner = Some((false, err));
                } else if let Some(agent) = &self.agent_bridge {
                    agent.send(AgentCommand::ConfigureProvider(self.config.llm.clone()));
                    let msg = "Applying LLM provider settings...".to_owned();
                    self.push_log(&msg);
                    self.status_banner = Some((true, msg));
                }
            }
            Message::OpenFolder(path) => {
                let _ = std::fs::create_dir_all(&path);
                if let Err(err) = open::that(&path) {
                    let msg = format!("Could not open {}: {err}", path.display());
                    self.push_log(&msg);
                    self.status_banner = Some((false, msg));
                }
            }
            Message::ClearLogs => {
                self.logs.clear();
            }
            Message::ClearChat => {
                self.active_turn_id = self.active_turn_id.wrapping_add(1);
                self.transcript.clear();
                self.streaming_reply_idx = None;
                self.turn_reply_text.clear();
                self.speech_chunker = SentenceChunker::new(10);
                self.hud_active_tool = None;
                self.hud_active_tool_count = 0;
                self.agent_turn_active = false;
                self.turn_desktop_action_outcome = None;
                self.turn_action_acknowledged = false;
                self.pending_cloud_prompt = None;
                self.hud_user_text.clear();
                self.hud_ai_text.clear();
                if !self.emergency_stop && !self.paused {
                    self.reactor_phase = self.idle_phase();
                }
                save_chat_history(&self.home, &self.transcript);
                if let Some(agent) = &self.agent_bridge {
                    agent.send(AgentCommand::ResetConversation);
                }
                if let Some(worker) = &self.voice_worker {
                    worker.send(VoiceCommand::StopSpeaking);
                }
                self.status_banner = Some((true, "Conversation history cleared.".to_owned()));
            }
            Message::UseStarterPrompt(prompt) => {
                self.prompt_input.clear();
                return self.submit_user_message(prompt, "typed");
            }
            Message::LogSearchChanged(val) => {
                self.log_search = val;
            }
            Message::LogFilterSelected(filter) => {
                self.log_filter = filter;
            }
            Message::ReloadSkills => {
                let skills_dir = self.home.skills_dir();
                self.loaded_skills = list_skill_names(&skills_dir);
                let prompt = load_skills_prompt(&skills_dir);
                if let Some(agent) = &self.agent_bridge {
                    agent.send(AgentCommand::ReloadSkills(prompt));
                }
                let count = self.loaded_skills.len();
                let msg = format!("Reloaded {count} skill(s).");
                self.push_log(format!("[SKILLS] {msg}"));
                self.status_banner = Some((true, msg));
            }
            Message::MemoryEnabledToggled(enabled) => {
                self.config.memory.enabled = enabled;
                let _ = save_gui_config(&self.home, &self.config);
                if let Some(bridge) = &self.agent_bridge {
                    bridge.send(AgentCommand::UpdateMemoryConfig(self.config.memory.clone()));
                }
            }
            Message::MemoryAutoLearnToggled(auto_learn) => {
                self.config.memory.auto_learn = auto_learn;
                let _ = save_gui_config(&self.home, &self.config);
                if let Some(bridge) = &self.agent_bridge {
                    bridge.send(AgentCommand::UpdateMemoryConfig(self.config.memory.clone()));
                }
            }
            Message::MemoryInputChanged(val) => {
                self.memory_input = val;
            }
            Message::AddManualMemory => {
                let text = self.memory_input.trim().to_owned();
                if !text.is_empty() {
                    match self
                        .memory
                        .upsert(MemoryCategory::Fact, None, &text, MemorySource::Manual, true)
                    {
                        Ok(entry) => {
                            self.memory_input.clear();
                            self.refresh_memory_cache();
                            self.push_log(format!("[MEMORY] Saved: {}", entry.content));
                            self.status_banner =
                                Some((true, "Saved to long-term memory.".to_owned()));
                        }
                        Err(err) => {
                            self.status_banner = Some((false, err));
                        }
                    }
                }
            }
            Message::TogglePinMemory(id) => {
                let _ = self.memory.toggle_pin(id);
                self.refresh_memory_cache();
            }
            Message::DeleteMemory(id) => {
                let _ = self.memory.delete_by_id(id);
                self.refresh_memory_cache();
            }
            Message::ClearAllMemories => {
                self.memory.clear_all();
                self.refresh_memory_cache();
                self.push_log("[MEMORY] Cleared all stored memories and habit counters.".to_owned());
                self.status_banner = Some((true, "Cleared all memories.".to_owned()));
            }
            Message::DownloadEmbeddingModel => {
                if self.embedding_download.is_none() {
                    let handle =
                        jarvis_voice::spawn_embedding_download(self.home.models_dir());
                    self.embedding_download = Some(handle);
                    self.push_log(
                        "[MEMORY] Downloading local semantic embedding model (~23 MB)...".to_owned(),
                    );
                    self.status_banner = Some((
                        true,
                        "Downloading local semantic memory model (~23 MB)...".to_owned(),
                    ));
                }
            }
            Message::WizardNext => {
                let prev = self.wizard_step;
                self.wizard_step = self.wizard_step.next();
                self.on_wizard_step_changed(prev, self.wizard_step);
            }
            Message::WizardPrev => {
                let prev = self.wizard_step;
                self.wizard_step = self.wizard_step.prev();
                self.on_wizard_step_changed(prev, self.wizard_step);
            }
            Message::WizardGoTo(step) => {
                let prev = self.wizard_step;
                self.wizard_step = step;
                self.on_wizard_step_changed(prev, self.wizard_step);
            }
            Message::FinishWizard => {
                let previous_llm = self.config.llm.clone();
                self.sync_text_fields_into_config();
                self.config.configured = true;
                if self.config.llm != previous_llm {
                    self.cloud_prompt_session_approved = false;
                    self.pending_cloud_prompt = None;
                    self.connected_model = None;
                }
                match save_gui_config(&self.home, &self.config) {
                    Ok(path) => {
                        let msg = format!("Saved configuration to {}", path.display());
                        self.push_log(&msg);
                        self.status_banner = Some((true, msg));
                        self.active_tab = Tab::Dashboard;
                        if let Some(agent) = &self.agent_bridge {
                            agent.send(AgentCommand::UpdatePolicy(self.config.policy.clone()));
                            agent.send(AgentCommand::UpdateCloudConfirm(self.confirm_cloud_uploads));
                            agent.send(AgentCommand::UpdatePersona(self.config.persona.clone()));
                            agent.send(AgentCommand::UpdateDesktop(self.config.desktop.clone()));
                            if self.config.llm != previous_llm || self.connected_model.is_none() {
                                agent.send(AgentCommand::ConfigureProvider(self.config.llm.clone()));
                            }
                        }
                        if self.voice_worker.is_some() {
                            self.restart_voice_worker_if_needed();
                        } else if self.model_health.all_required_present() {
                            self.ensure_voice_worker_started();
                        }
                    }
                    Err(err) => {
                        self.push_log(&err);
                        self.status_banner = Some((false, err));
                    }
                }
            }
            Message::ModelsDirChanged(val) => {
                self.models_dir_text = val.clone();
                let trimmed = val.trim();
                self.config.voice.models_dir = if trimmed.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(trimmed))
                };
            }
            Message::BrowseModelsDir => {
                return Task::perform(
                    async {
                        tokio::task::spawn_blocking(|| rfd::FileDialog::new().pick_folder())
                            .await
                            .ok()
                            .flatten()
                    },
                    Message::ModelsDirPicked,
                );
            }
            Message::ModelsDirPicked(picked) => {
                if let Some(dir) = picked {
                    self.models_dir_text = dir.display().to_string();
                    self.config.voice.models_dir = Some(dir);
                    self.rescan_models();
                }
            }
            Message::RescanModels => {
                self.rescan_models();
            }
            Message::DownloadMissingModels => {
                if self.model_transfer.handle.is_some() {
                    return Task::none();
                }
                let target_dir = self
                    .config
                    .voice
                    .resolve_models_dir(Some(self.home.root()));
                if let Some(note) = ensure_portable_onnxruntime(self.home.root()) {
                    self.push_log(note);
                }
                let missing = missing_download_specs(
                    &target_dir,
                    &self.config.voice,
                    self.model_transfer.include_kokoro,
                )
                .len();
                self.model_transfer.missing_count = missing;
                if missing == 0 {
                    self.rescan_models();
                    self.status_banner =
                        Some((true, "All selected voice models are already present.".to_owned()));
                } else {
                    let handle = spawn_model_download(
                        target_dir.clone(),
                        self.config.voice.clone(),
                        self.model_transfer.include_kokoro,
                    );
                    self.model_transfer.handle = Some(handle);
                    self.model_transfer.mode_label = "Download";
                    self.model_transfer.completed_files = 0;
                    self.model_transfer.total_files = missing;
                    self.model_transfer.current_file = "Preparing download...".to_owned();
                    self.model_transfer.file_downloaded = 0;
                    self.model_transfer.file_total = None;
                    self.push_log(format!(
                        "Starting download of {missing} model files into {}",
                        target_dir.display()
                    ));
                }
            }
            Message::CancelModelDownload => {
                if let Some(handle) = &self.model_transfer.handle {
                    handle.cancel();
                    self.push_log("Cancelling model transfer...");
                }
            }
            Message::BundleModelsFromFolder => {
                if self.model_transfer.handle.is_some() {
                    return Task::none();
                }
                return Task::perform(
                    async {
                        tokio::task::spawn_blocking(|| rfd::FileDialog::new().pick_folder())
                            .await
                            .ok()
                            .flatten()
                    },
                    Message::BundleModelsFolderPicked,
                );
            }
            Message::BundleModelsFolderPicked(picked) => {
                if self.model_transfer.handle.is_some() {
                    return Task::none();
                }
                if let Some(src_dir) = picked {
                    let target_dir = self.home.models_dir();
                    if let Some(note) = ensure_portable_onnxruntime(self.home.root()) {
                        self.push_log(note);
                    }
                    let handle = spawn_bundle_models(
                        src_dir.clone(),
                        target_dir.clone(),
                        self.config.voice.clone(),
                        self.model_transfer.include_kokoro,
                    );
                    self.models_dir_text = target_dir.display().to_string();
                    self.config.voice.models_dir = None;
                    self.model_transfer.handle = Some(handle);
                    self.model_transfer.mode_label = "Bundling";
                    self.model_transfer.completed_files = 0;
                    self.model_transfer.total_files = 0;
                    self.model_transfer.current_file = "Scanning source folder...".to_owned();
                    self.model_transfer.file_downloaded = 0;
                    self.model_transfer.file_total = None;
                    self.push_log(format!(
                        "Bundling models from {} into {}",
                        src_dir.display(),
                        target_dir.display()
                    ));
                }
            }
            Message::IncludeKokoroToggled(include) => {
                self.model_transfer.include_kokoro = include;
                self.rescan_models();
            }
            Message::WhisperModelSelected(repo) => {
                self.config.voice.stt.repo_id = repo;
                self.rescan_models();
            }
            Message::InputDeviceSelected(choice) => {
                self.config.voice.audio.input_device = if choice == "System Default" {
                    None
                } else {
                    Some(choice)
                };
            }
            Message::OutputDeviceSelected(choice) => {
                self.config.voice.audio.output_device = if choice == "System Default" {
                    None
                } else {
                    Some(choice)
                };
            }
            Message::WakeWordEnabledToggled(enabled) => {
                self.config.voice.wake_word.enabled = enabled;
            }
            Message::WakeThresholdChanged(val) => {
                self.config.voice.wake_word.threshold = val;
            }
            Message::AliasThresholdChanged(val) => {
                self.config.voice.wake_word.jarvis_alias_threshold = val;
            }
            Message::GoodbyeThresholdChanged(val) => {
                self.config.voice.wake_word.goodbye_threshold = val;
                if let Some(worker) = &self.voice_worker {
                    worker.send(VoiceCommand::SetGoodbyeThreshold(val));
                }
            }
            Message::WakePromptDelayChanged(val) => {
                self.config.voice.wake_word.prompt_delay_ms =
                    (val.round() as u64).clamp(200, 1500);
            }
            Message::LowLatencyToggled(enabled) => {
                self.config.voice.stt.low_latency = enabled;
            }
            Message::FollowUpEnabledToggled(enabled) => {
                self.config.voice.follow_up_enabled = enabled;
                if let Some(worker) = &self.voice_worker {
                    worker.send(VoiceCommand::SetFollowUp(enabled));
                }
            }
            Message::TtsVoiceSelected(voice) => {
                self.config.voice.tts.voice = voice.clone();
                if let Some(worker) = &self.voice_worker {
                    worker.send(VoiceCommand::SetVoice(voice));
                }
                self.rescan_models();
            }
            Message::TtsSpeedChanged(speed) => {
                self.config.voice.tts.speed = speed;
                if let Some(worker) = &self.voice_worker {
                    worker.send(VoiceCommand::SetTtsSpeed(speed));
                }
            }
            Message::TtsVolumeChanged(vol) => {
                self.config.voice.tts.volume = vol;
                if let Some(worker) = &self.voice_worker {
                    worker.send(VoiceCommand::SetTtsVolume(vol));
                }
            }
            Message::DesktopEnabledToggled(enabled) => {
                self.config.desktop.enabled = enabled;
                if let Some(agent) = &self.agent_bridge {
                    agent.send(AgentCommand::UpdateDesktop(self.config.desktop.clone()));
                }
            }
            Message::CursorModeSelected(mode) => {
                self.config.desktop.cursor_mode = mode;
                jarvis_desktop::set_cursor_mode(mode);
                if let Some(agent) = &self.agent_bridge {
                    agent.send(AgentCommand::UpdateDesktop(self.config.desktop.clone()));
                }
                self.push_log(format!(
                    "AI cursor mode set to: {}",
                    cursor_mode_label(mode)
                ));
            }
            Message::VoiceConciseToggled(enabled) => {
                self.config.persona.voice_concise = enabled;
            }
            Message::AllowRiskyToggled(allow) => {
                self.config.policy.allow_risky_actions = allow;
                self.config.desktop.allow_risky_actions = allow;
                if let Some(agent) = &self.agent_bridge {
                    agent.send(AgentCommand::UpdatePolicy(self.config.policy.clone()));
                    agent.send(AgentCommand::UpdateDesktop(self.config.desktop.clone()));
                }
            }
            Message::ScreenshotWidthChanged(w) => {
                self.config.desktop.screenshot_max_width = w.round().clamp(640.0, 1920.0) as u32;
                if let Some(agent) = &self.agent_bridge {
                    agent.send(AgentCommand::UpdateDesktop(self.config.desktop.clone()));
                }
            }
            Message::AppAllowlistChanged(val) => {
                self.app_allowlist_text = val;
                let parsed = parse_csv_list(&self.app_allowlist_text);
                self.config.policy.app_allowlist = parsed.clone();
                self.config.desktop.app_allowlist = parsed;
            }
            Message::AppDenylistChanged(val) => {
                self.app_denylist_text = val;
                let parsed = parse_csv_list(&self.app_denylist_text);
                self.config.policy.app_denylist = parsed.clone();
                self.config.desktop.app_denylist = parsed;
            }
            Message::UrlDenylistChanged(val) => {
                self.url_denylist_text = val;
                self.config.desktop.url_denylist = parse_csv_list(&self.url_denylist_text);
            }
            Message::CustomPromptChanged(val) => {
                self.custom_prompt_text = val.clone();
                let trimmed = val.trim();
                self.config.persona.system_prompt = if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_owned())
                };
            }
            Message::LaunchOnStartupToggled(enabled) => match set_launch_on_startup(enabled) {
                Ok(()) => {
                    self.launch_on_startup = enabled;
                    let msg = if enabled {
                        "J.A.R.V.I.S. will launch automatically when Windows starts."
                    } else {
                        "Removed J.A.R.V.I.S. from Windows startup."
                    };
                    self.push_log(msg);
                    self.status_banner = Some((true, msg.to_owned()));
                }
                Err(err) => {
                    self.status_banner = Some((false, err));
                }
            },
            Message::HudAutoHideSecondsChanged(seconds) => {
                self.config.hud.auto_hide_seconds =
                    seconds.round().clamp(0.0, 3600.0) as u64;
            }
            Message::DismissKeybindChanged(val) => {
                self.dismiss_keybind_text = val.clone();
                let trimmed = val.trim();
                if trimmed.is_empty() {
                    self.config.hud.dismiss_keybind.clear();
                    self.dismiss_keybind_vks.clear();
                } else if let Ok(vks) = desktop_control::parse_key_combo(trimmed) {
                    self.config.hud.dismiss_keybind = trimmed.to_owned();
                    self.dismiss_keybind_vks = vks;
                }
            }
            Message::SaveSettings => {
                let previous_llm = self.config.llm.clone();
                self.sync_text_fields_into_config();
                self.config.configured = true;
                if self.config.llm != previous_llm {
                    self.cloud_prompt_session_approved = false;
                    self.pending_cloud_prompt = None;
                    self.connected_model = None;
                }
                if let Some(agent) = &self.agent_bridge {
                    agent.send(AgentCommand::UpdatePolicy(self.config.policy.clone()));
                    agent.send(AgentCommand::UpdatePersona(self.config.persona.clone()));
                    agent.send(AgentCommand::UpdateCloudConfirm(self.confirm_cloud_uploads));
                    agent.send(AgentCommand::UpdateDesktop(self.config.desktop.clone()));
                    if self.config.llm != previous_llm {
                        agent.send(AgentCommand::ConfigureProvider(self.config.llm.clone()));
                    }
                }
                match save_gui_config(&self.home, &self.config) {
                    Ok(path) => {
                        self.restart_voice_worker_if_needed();
                        let msg = format!("Saved {}", path.display());
                        self.push_log(&msg);
                        self.status_banner = Some((true, msg));
                    }
                    Err(err) => {
                        self.push_log(&err);
                        self.status_banner = Some((false, err));
                    }
                }
            }
            Message::StartVoice => {
                self.ensure_voice_worker_started();
            }
            Message::StopVoice => {
                if let Some(mut worker) = self.voice_worker.take() {
                    self.spawned_voice_config = None;
                    let _ = std::thread::Builder::new()
                        .name("jarvis-voice-stop".to_owned())
                        .spawn(move || worker.shutdown());
                    self.reactor_phase = self.idle_phase();
                    self.push_log("Stopped local voice engine.");
                    self.status_banner = Some((true, "Voice engine stopped.".to_owned()));
                }
            }
            Message::TestVoice => {
                if self.voice_worker.is_none() {
                    self.ensure_voice_worker_started();
                }
                if let Some(worker) = &self.voice_worker {
                    worker.send(VoiceCommand::Speak(
                        "All systems operational, sir. Local voice synthesis is online.".to_owned(),
                    ));
                    self.push_log("Queued test voice line.");
                }
            }
            Message::ListenNow => {
                if self.emergency_stop {
                    self.push_log("[VOICE] ListenNow ignored while Emergency Stop is active.");
                    return Task::none();
                }
                if self.voice_worker.is_none() {
                    self.ensure_voice_worker_started();
                }
                if let Some(worker) = &self.voice_worker {
                    worker.send(VoiceCommand::ListenNow { timeout_ms: 8000 });
                    if !self.paused {
                        self.reactor_phase = ReactorPhase::Listening;
                    }
                    self.push_log("Listening for command...");
                }
            }
            Message::ToggleMute => {
                if let Some(worker) = &self.voice_worker {
                    let next = !worker.is_muted();
                    worker.send(VoiceCommand::SetMuted(next));
                    if !self.paused && !self.emergency_stop {
                        self.reactor_phase = if next {
                            ReactorPhase::Muted
                        } else {
                            ReactorPhase::Standby
                        };
                    }
                    self.push_log(if next {
                        "Microphone muted."
                    } else {
                        "Microphone unmuted."
                    });
                }
            }
            Message::StopSpeaking => {
                self.active_turn_id = self.active_turn_id.wrapping_add(1);
                self.speech_chunker = SentenceChunker::new(10);
                self.streaming_reply_idx = None;
                self.turn_reply_text.clear();
                self.hud_active_tool = None;
                self.hud_active_tool_count = 0;
                self.agent_turn_active = false;
                self.turn_desktop_action_outcome = None;
                self.turn_action_acknowledged = false;
                self.pending_cloud_prompt = None;
                if let Some(agent) = &self.agent_bridge {
                    agent.send(AgentCommand::StopTurn);
                }
                if let Some(worker) = &self.voice_worker {
                    worker.send(VoiceCommand::StopSpeaking);
                    if !self.paused && !self.emergency_stop {
                        self.reactor_phase = self.idle_phase();
                    }
                    self.push_log("[INTERRUPT] User stopped speech playback.");
                }
            }
            Message::TogglePause => {
                if self.emergency_stop {
                    self.push_log("[PAUSE] Pause ignored while Emergency Stop is active.");
                } else if desktop_control::is_paused() {
                    self.resume_paused_actions("hotkey or Control Center");
                } else {
                    desktop_control::request_pause("paused manually");
                    self.sync_pause_state();
                }
            }
            Message::ToggleEmergencyStop => {
                self.emergency_stop = !self.emergency_stop;
                let flag_path = self.home.emergency_stop_flag();
                if self.emergency_stop {
                    self.active_turn_id = self.active_turn_id.wrapping_add(1);
                    self.paused = false;
                    self.streaming_reply_idx = None;
                    self.turn_reply_text.clear();
                    self.speech_chunker = SentenceChunker::new(10);
                    desktop_control::request_emergency_stop();
                    if let Some(parent) = flag_path.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    let _ = std::fs::write(&flag_path, b"1");
                    if let Some(agent) = &self.agent_bridge {
                        agent.send(AgentCommand::SetEmergencyStop(true));
                    }
                    if let Some(worker) = &self.voice_worker {
                        worker.send(VoiceCommand::StopSpeaking);
                        worker.send(VoiceCommand::GoToStandby);
                        worker.send(VoiceCommand::PlayChime(jarvis_voice::ChimeKind::EmergencyStop));
                    }
                    self.hud_active_tool = None;
                    self.hud_active_tool_count = 0;
                    self.agent_turn_active = false;
                    self.turn_desktop_action_outcome = None;
                    self.turn_action_acknowledged = false;
                    self.pending_ask = None;
                    self.pending_cloud_prompt = None;
                    self.reactor_phase = ReactorPhase::EmergencyStop;
                    self.push_log("[EMERGENCY STOP] ENGAGED — active turn cancelled, speech stopped, desktop actions blocked.");
                    self.status_banner = Some((
                        false,
                        "Emergency stop engaged: desktop actions are blocked.".to_owned(),
                    ));
                } else {
                    desktop_control::clear_emergency_stop();
                    let _ = std::fs::remove_file(&flag_path);
                    if let Some(agent) = &self.agent_bridge {
                        agent.send(AgentCommand::SetEmergencyStop(false));
                    }
                    self.reactor_phase = self.idle_phase();
                    self.push_log("[EMERGENCY STOP] CLEARED — normal operation resumed.");
                    self.status_banner = Some((true, "Emergency stop cleared.".to_owned()));
                }
            }
            Message::RefreshWindows => {
                self.open_windows = desktop_control::list_windows();
                self.audit_entries = desktop_control::recent_desktop_audit(20);
                self.push_log(format!(
                    "Refreshed open windows ({}).",
                    self.open_windows.len()
                ));
            }
            Message::RescanApps => {
                jarvis_desktop::app_index::trigger_rescan_async();
                self.mapped_apps_scanning = true;
                self.push_log("Rescanning installed apps...".to_owned());
            }
            Message::AppSearchChanged(val) => {
                self.app_search_text = val;
            }
            Message::LaunchMappedApp(target) => match desktop_control::launch_app(&target) {
                Ok(()) => {
                    let msg = format!("Launched {target}.");
                    self.push_log(&msg);
                    self.status_banner = Some((true, msg));
                }
                Err(err) => {
                    let msg = format!("Failed to launch {target}: {err}");
                    self.push_log(&msg);
                    self.status_banner = Some((false, msg));
                }
            },
            Message::FocusWindow(title) => match desktop_control::focus_window(&title) {
                Ok(msg) => {
                    self.push_log(&msg);
                    self.status_banner = Some((true, msg));
                }
                Err(err) => {
                    let msg = format!("Focus failed: {err:#}");
                    self.push_log(&msg);
                    self.status_banner = Some((false, msg));
                }
            },
            Message::PromptInputChanged(val) => {
                self.prompt_input = val;
            }
            Message::SendPrompt => {
                let text = self.prompt_input.trim().to_owned();
                if !text.is_empty() {
                    self.prompt_input.clear();
                    return self.submit_user_message(text, "typed");
                }
            }
            Message::AnswerAsk(allow) => {
                if self.pending_ask.is_none() {
                    return Task::none();
                }
                self.pending_ask = None;
                self.push_log(format!(
                    "[APPROVAL] User {} action via UI.",
                    if allow { "ALLOWED" } else { "DENIED" }
                ));
                if let Some(agent) = &self.agent_bridge {
                    agent.send(AgentCommand::AnswerAsk(allow));
                }
            }
            Message::DismissBanner => {
                self.status_banner = None;
            }
        }
        Task::none()
    }

    /// Multi-window view dispatcher for the unified system tray daemon.
    pub fn view_window(&self, id: window::Id) -> Element<'_, Message> {
        if self.hud_window == Some(id) {
            self.view_hud()
        } else {
            self.view()
        }
    }

    fn view_hud(&self) -> Element<'_, Message> {
        let cloud_label = self
            .pending_cloud_prompt
            .as_ref()
            .map(|(_, dest, _)| format!("Send to {dest} (Cloud)?"));
        let (approval_label, on_allow, on_deny) = if let Some((title, _)) = &self.pending_ask {
            (
                Some(title.as_str()),
                Some(Message::AnswerAsk(true)),
                Some(Message::AnswerAsk(false)),
            )
        } else if let Some(label) = cloud_label.as_deref() {
            (
                Some(label),
                Some(Message::ConfirmCloudPrompt {
                    allow: true,
                    remember_session: false,
                }),
                Some(Message::ConfirmCloudPrompt {
                    allow: false,
                    remember_session: false,
                }),
            )
        } else {
            (None, None, None)
        };
        crate::floating_hud::view_hud_with_caption(
            FloatingOrbCanvas {
                anim: self.orb_anim,
                time: self.orb_time,
                presence: self.hud_presence,
                appearing: !self.hud_closing,
            },
            &self.hud_user_text,
            &self.hud_ai_text,
            self.hud_caption_alpha,
            approval_label,
            on_allow,
            on_deny,
            Message::HudStartDrag,
            Message::OpenControlCenter,
        )
    }

    /// Main Iced Control Center view.
    pub fn view(&self) -> Element<'_, Message> {
        let phase_color = self.reactor_phase.accent_color();
        let voice_running = self.voice_worker.is_some();
        let hud_open = self.hud_visible;
        let status_summary = if self.emergency_stop {
            "STOPPED"
        } else if !voice_running {
            "VOICE OFF"
        } else {
            self.reactor_phase.label()
        };
        let status_color = if self.emergency_stop {
            RED_DANGER
        } else if !voice_running {
            TEXT_MUTED
        } else {
            phase_color
        };

        let header = container(
            row![
                text("J.A.R.V.I.S.").size(20).color(CYAN_CORE),
                text("•").size(14).color(TEXT_MUTED),
                text(self.active_tab.label()).size(14).color(TEXT_PRIMARY),
                Space::new().width(Length::Fill),
                container(text(status_summary).size(11).color(status_color))
                    .padding([5, 12])
                    .style(badge_style(status_color)),
                button(text(if hud_open { "Hide Orb" } else { "Show Orb" }).size(12))
                    .on_press(Message::ToggleHud)
                    .padding([7, 14])
                    .style(ghost_button),
                button(
                    text(if self.paused {
                        "Resume Actions"
                    } else {
                        "Pause Actions"
                    })
                    .size(12),
                )
                .on_press(Message::TogglePause)
                .padding([7, 14])
                .style(if self.paused {
                    primary_button
                } else {
                    ghost_button
                }),
                button(
                    text(if self.emergency_stop {
                        "Clear Stop"
                    } else {
                        "Emergency Stop"
                    })
                    .size(12),
                )
                .on_press(Message::ToggleEmergencyStop)
                .padding([7, 14])
                .style(if self.emergency_stop {
                    primary_button
                } else {
                    danger_button
                }),
            ]
            .spacing(10)
            .align_y(Alignment::Center),
        )
        .padding([12, 20])
        .width(Length::Fill)
        .style(header_style);

        let mut nav = column![].spacing(6);
        for &tab in Tab::ALL {
            let active = self.active_tab == tab;
            nav = nav.push(
                button(
                    column![
                        text(tab.label())
                            .size(14)
                            .color(if active { CYAN_CORE } else { TEXT_PRIMARY }),
                        text(tab.subtitle()).size(11).color(TEXT_MUTED),
                    ]
                    .spacing(2),
                )
                .width(Length::Fill)
                .padding([10, 12])
                .on_press(Message::SelectTab(tab))
                .style(nav_button(active)),
            );
        }

        let model_status = match &self.connected_model {
            Some(m) => truncate_label(m, 26),
            None => "Not connected".to_owned(),
        };
        let model_color = if self.connected_model.is_some() {
            GREEN_OK
        } else {
            AMBER
        };
        let models_ok = self.model_health.all_required_present();
        let is_local = self.config.llm.boundary(self.connected_model.as_deref())
            == crate::settings_io::ExecutionBoundary::Local;

        let sidebar = container(
            column![
                nav,
                Space::new().height(Length::Fill),
                container(
                    column![
                        text("SYSTEM STATUS").size(10).color(TEXT_MUTED),
                        row![
                            text("AI Model").size(11).color(TEXT_MUTED).width(Length::Fill),
                            text(if self.connected_model.is_some() {
                                "Ready"
                            } else {
                                "Setup"
                            })
                            .size(11)
                            .color(model_color),
                        ],
                        text(model_status).size(11).color(TEXT_PRIMARY),
                        container(Space::new().height(1))
                            .width(Length::Fill)
                            .style(divider_style),
                        row![
                            text("Voice Models")
                                .size(11)
                                .color(TEXT_MUTED)
                                .width(Length::Fill),
                            text(if models_ok { "Ready" } else { "Missing" })
                                .size(11)
                                .color(if models_ok { GREEN_OK } else { AMBER }),
                        ],
                        container(Space::new().height(1))
                            .width(Length::Fill)
                            .style(divider_style),
                        row![
                            text("Boundary")
                                .size(11)
                                .color(TEXT_MUTED)
                                .width(Length::Fill),
                            text(if is_local { "LOCAL ONLY" } else { "CLOUD" })
                                .size(11)
                                .color(if is_local { GREEN_OK } else { AMBER }),
                        ],
                    ]
                    .spacing(6)
                )
                .padding(12)
                .width(Length::Fill)
                .style(subtle_panel_style),
                button(text("Quit J.A.R.V.I.S.").size(12))
                    .width(Length::Fill)
                    .padding([8, 12])
                    .on_press(Message::QuitApp)
                    .style(ghost_button),
            ]
            .spacing(12),
        )
        .padding(14)
        .width(232)
        .height(Length::Fill)
        .style(sidebar_style);

        let mut content_col = column![].spacing(14);
        if let Some((_, destination, context_summary)) = &self.pending_cloud_prompt {
            content_col = content_col.push(
                container(
                    row![
                        column![
                            text("CLOUD ESCALATION — CONTEXT LEAVING THIS PC")
                                .size(13)
                                .color(AMBER),
                            text(format!("Destination: {destination} (Cloud)"))
                                .size(11)
                                .color(TEXT_PRIMARY),
                            text(format!("Leaving this PC: {context_summary}"))
                                .size(11)
                                .color(TEXT_MUTED),
                        ]
                        .spacing(2)
                        .width(Length::Fill),
                        button(text("Send Once").size(12))
                            .on_press(Message::ConfirmCloudPrompt {
                                allow: true,
                                remember_session: false,
                            })
                            .padding([6, 12])
                            .style(primary_button),
                        button(text("Allow Session").size(12))
                            .on_press(Message::ConfirmCloudPrompt {
                                allow: true,
                                remember_session: true,
                            })
                            .padding([6, 12])
                            .style(ghost_button),
                        button(text("Allow All Cloud").size(12))
                            .on_press(Message::ConfirmCloudUploadsToggled(false))
                            .padding([6, 12])
                            .style(ghost_button),
                        button(text("Cancel").size(12))
                            .on_press(Message::ConfirmCloudPrompt {
                                allow: false,
                                remember_session: false,
                            })
                            .padding([6, 12])
                            .style(danger_button),
                    ]
                    .spacing(8)
                    .align_y(Alignment::Center),
                )
                .padding([10, 14])
                .width(Length::Fill)
                .style(alert_banner_style(false)),
            );
        }
        if let Some((title, body)) = &self.pending_ask {
            content_col = content_col.push(
                container(
                    row![
                        column![
                            text(format!("APPROVAL REQUIRED: {title}"))
                                .size(13)
                                .color(AMBER),
                            text(body).size(11).color(TEXT_MUTED),
                        ]
                        .spacing(2)
                        .width(Length::Fill),
                        button(text("Allow").size(12))
                            .on_press(Message::AnswerAsk(true))
                            .padding([6, 14])
                            .style(primary_button),
                        button(text("Deny").size(12))
                            .on_press(Message::AnswerAsk(false))
                            .padding([6, 14])
                            .style(danger_button),
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                )
                .padding([10, 14])
                .width(Length::Fill)
                .style(alert_banner_style(false)),
            );
        }
        if let Some((ok, msg)) = &self.status_banner {
            content_col = content_col.push(
                container(
                    row![
                        text(msg).size(13).width(Length::Fill),
                        button(text("Dismiss").size(11))
                            .on_press(Message::DismissBanner)
                            .padding([4, 10])
                            .style(ghost_button),
                    ]
                    .align_y(Alignment::Center),
                )
                .padding([10, 14])
                .width(Length::Fill)
                .style(alert_banner_style(*ok)),
            );
        }

        let page: Element<'_, Message> = match self.active_tab {
            Tab::Dashboard => self.view_dashboard(),
            Tab::Wizard => view_wizard(
                self.wizard_step,
                &self.config,
                &self.model_health,
                &self.models_dir_text,
                self.model_transfer.as_view(),
                LlmWizardView {
                    provider: &self.llm_provider,
                    model: &self.llm_model_text,
                    api_key: &self.llm_api_key_text,
                    show_api_key: self.show_api_key,
                    connected_model: self.connected_model.as_deref(),
                    error: self.llm_error.as_deref(),
                    fetched_models: &self.fetched_models,
                    fetching_models: self.fetching_models,
                    boundary: self.config.llm.boundary(self.connected_model.as_deref()),
                },
                &self.input_devices,
                &self.output_devices,
                &self.app_allowlist_text,
                &self.app_denylist_text,
            ),
            Tab::Voice => self.view_voice_tab(),
            Tab::Desktop => self.view_desktop_tab(),
            Tab::Settings => self.view_settings_tab(),
        };

        content_col = content_col.push(page);

        let body = row![
            sidebar,
            container(content_col)
                .padding(18)
                .width(Length::Fill)
                .height(Length::Fill),
        ]
        .height(Length::Fill);

        container(column![header, body].height(Length::Fill))
            .width(Length::Fill)
            .height(Length::Fill)
            .style(|_theme: &Theme| container::Style {
                background: Some(Background::Color(BG_DEEP)),
                text_color: Some(TEXT_PRIMARY),
                ..container::Style::default()
            })
            .into()
    }

    fn view_dashboard(&self) -> Element<'_, Message> {
        let phase_hint = if self.emergency_stop {
            "All voice & PC actions are paused."
        } else if self.voice_worker.is_none() {
            "Voice engine is off. Click Start Voice to listen."
        } else {
            match self.reactor_phase {
                ReactorPhase::Standby => "Say \"Jarvis\" or \"Hey Jarvis\" anytime.",
                ReactorPhase::Listening => "Listening for your command…",
                ReactorPhase::Thinking => "Working on your request…",
                ReactorPhase::Speaking => "Speaking reply… say \"Jarvis\" to interrupt.",
                ReactorPhase::Paused => {
                    "Paused — say \"Resume\" or \"Continue\" to keep going."
                }
                ReactorPhase::Error => "Check the banner or Activity Logs for details.",
                ReactorPhase::Muted => "Microphone is muted. Click Unmute Mic to listen.",
                ReactorPhase::EmergencyStop => "All voice & PC actions are paused.",
            }
        };
        let is_muted = self.voice_worker.as_ref().is_some_and(VoiceHandle::is_muted);

        let voice_card = container(
            column![
                canvas::Canvas::new(FloatingOrbCanvas {
                    anim: self.orb_anim,
                    time: self.orb_time,
                    presence: 1.0,
                    appearing: true,
                })
                .width(Length::Fill)
                .height(180),
                text(if self.emergency_stop {
                    "STOPPED"
                } else {
                    self.reactor_phase.label()
                })
                .size(18)
                .color(if self.emergency_stop {
                    RED_DANGER
                } else {
                    self.reactor_phase.accent_color()
                }),
                text(phase_hint).size(12).color(TEXT_MUTED),
                row![
                    if self.voice_worker.is_none() {
                        button(text("Start Voice").size(13))
                            .on_press(Message::StartVoice)
                            .padding([9, 18])
                            .width(Length::Fill)
                            .style(primary_button)
                    } else {
                        button(text("Stop Voice").size(13))
                            .on_press(Message::StopVoice)
                            .padding([9, 18])
                            .width(Length::Fill)
                            .style(danger_button)
                    },
                    button(text("Listen Now").size(13))
                        .on_press(Message::ListenNow)
                        .padding([9, 18])
                        .width(Length::Fill)
                        .style(ghost_button),
                ]
                .spacing(8)
                .width(Length::Fill),
                row![
                    button(text(if is_muted { "Unmute Mic" } else { "Mute Mic" }).size(13))
                        .on_press(Message::ToggleMute)
                        .padding([8, 16])
                        .width(Length::Fill)
                        .style(ghost_button),
                    button(text("Test Voice").size(13))
                        .on_press(Message::TestVoice)
                        .padding([8, 16])
                        .width(Length::Fill)
                        .style(ghost_button),
                ]
                .spacing(8)
                .width(Length::Fill),
                if self.voice_worker.is_some() {
                    let filled = (self.mic_vu_level * 100.0).round().clamp(0.0, 100.0) as u16;
                    let remaining = 100u16.saturating_sub(filled);
                    let bar_color = if filled >= 75 { AMBER } else { CYAN_CORE };
                    let mut bar_row = row![].width(Length::Fill).height(Length::Fixed(8.0));
                    if filled > 0 {
                        bar_row = bar_row.push(
                            container(Space::new().height(8))
                                .width(Length::FillPortion(filled))
                                .style(move |_| container::Style {
                                    background: Some(Background::Color(bar_color)),
                                    border: iced::Border {
                                        radius: 4.0.into(),
                                        ..Default::default()
                                    },
                                    ..Default::default()
                                }),
                        );
                    }
                    if remaining > 0 {
                        bar_row = bar_row.push(Space::new().width(Length::FillPortion(remaining)));
                    }
                    Element::from(
                        row![
                            text("Mic").size(11).color(TEXT_MUTED),
                            container(bar_row)
                                .width(Length::Fill)
                                .height(Length::Fixed(8.0))
                                .style(subtle_panel_style),
                        ]
                        .spacing(8)
                        .align_y(Alignment::Center)
                        .width(Length::Fill),
                    )
                } else {
                    Element::from(Space::new().height(0))
                },
            ]
            .spacing(10)
            .align_x(Alignment::Center),
        )
        .padding(18)
        .width(Length::Fill)
        .style(section_card_style);

        let model_label = self
            .connected_model
            .clone()
            .unwrap_or_else(|| "Not connected — configure in Settings".to_owned());
        let model_color = if self.connected_model.is_some() {
            CYAN_CORE
        } else {
            AMBER
        };

        let overview_card = container(
            column![
                text("Quick Overview").size(14).color(TEXT_PRIMARY),
                stat_chip("AI Model", model_label, model_color),
                container(Space::new().height(1))
                    .width(Length::Fill)
                    .style(divider_style),
                stat_chip("Voice", self.config.voice.tts.voice.as_str(), CYAN_CORE),
                container(Space::new().height(1))
                    .width(Length::Fill)
                    .style(divider_style),
                stat_chip(
                    "Open Windows",
                    self.open_windows.len().to_string(),
                    TEXT_PRIMARY,
                ),
                container(Space::new().height(1))
                    .width(Length::Fill)
                    .style(divider_style),
                stat_chip(
                    "Skills Loaded",
                    self.loaded_skills.len().to_string(),
                    CYAN_CORE,
                ),
                container(Space::new().height(1))
                    .width(Length::Fill)
                    .style(divider_style),
                stat_chip(
                    "Memories",
                    self.cached_memory_count.to_string(),
                    CYAN_CORE,
                ),
                container(Space::new().height(1))
                    .width(Length::Fill)
                    .style(divider_style),
                column![
                    text("System Vitals").size(11).color(TEXT_MUTED),
                    text(&self.system_vitals)
                        .size(11)
                        .wrapping(text::Wrapping::WordOrGlyph)
                        .color(CYAN_CORE),
                ]
                .spacing(3),
            ]
            .spacing(8),
        )
        .padding(16)
        .width(Length::Fill)
        .style(section_card_style);

        let left_col = scrollable(column![voice_card, overview_card].spacing(14))
            .width(Length::FillPortion(5))
            .height(Length::Fill);

        let transcript_area: Element<'_, Message> = if self.transcript.is_empty() {
            let starters = [
                "Check my system status",
                "What windows are open right now?",
                "Take a look at my screen",
                "Set a 5-minute timer for tea",
            ];
            let mut starter_col = column![
                text("No conversation yet").size(15).color(TEXT_PRIMARY),
                text("Click a starter below, speak, or type a message:")
                    .size(12)
                    .color(TEXT_MUTED),
                Space::new().height(6),
            ]
            .spacing(8)
            .align_x(Alignment::Center);
            for prompt in starters {
                starter_col = starter_col.push(
                    button(text(format!("\"{prompt}\"")).size(13).color(CYAN_CORE))
                        .on_press(Message::UseStarterPrompt(prompt.to_owned()))
                        .padding([8, 14])
                        .style(ghost_button),
                );
            }
            container(starter_col)
                .width(Length::Fill)
                .height(Length::Fill)
                .center_x(Length::Fill)
                .center_y(Length::Fill)
                .into()
        } else {
            let mut transcript_col = column![].spacing(10);
            for (role, line) in &self.transcript {
                let is_user = role == "You";
                let color = if is_user { CYAN_CORE } else { GREEN_OK };
                let bubble = if is_user {
                    user_bubble_style
                } else {
                    assistant_bubble_style
                };
                transcript_col = transcript_col.push(
                    container(
                        column![
                            text(role).size(11).color(color),
                            text(line)
                                .size(13)
                                .wrapping(text::Wrapping::WordOrGlyph)
                                .color(TEXT_PRIMARY),
                        ]
                        .spacing(3),
                    )
                    .padding([10, 14])
                    .width(Length::Fill)
                    .style(bubble),
                );
            }
            scrollable(transcript_col)
                .anchor_bottom()
                .height(Length::Fill)
                .into()
        };

        let conversation_card = container(
            column![
                row![
                    column![
                        text("Conversation").size(16).color(TEXT_PRIMARY),
                        text("Speak to J.A.R.V.I.S. or type a message below.")
                            .size(12)
                            .color(TEXT_MUTED),
                    ]
                    .spacing(2),
                    Space::new().width(Length::Fill),
                    if !self.transcript.is_empty() {
                        Element::from(
                            button(text("Clear").size(12))
                                .on_press(Message::ClearChat)
                                .padding([6, 12])
                                .style(ghost_button),
                        )
                    } else {
                        Element::from(Space::new().width(0))
                    },
                ]
                .align_y(Alignment::Center),
                container(Space::new().height(1))
                    .width(Length::Fill)
                    .style(divider_style),
                transcript_area,
                row![
                    text_input(
                        "Ask J.A.R.V.I.S. anything or give a command...",
                        &self.prompt_input,
                    )
                    .on_input(Message::PromptInputChanged)
                    .on_submit(Message::SendPrompt)
                    .padding(10)
                    .width(Length::Fill),
                    button(text("Send").size(13))
                        .on_press(Message::SendPrompt)
                        .padding([10, 20])
                        .style(primary_button),
                ]
                .spacing(8),
            ]
            .spacing(12),
        )
        .padding(18)
        .width(Length::FillPortion(7))
        .height(Length::Fill)
        .style(section_card_style);

        row![left_col, conversation_card]
            .spacing(14)
            .height(Length::Fill)
            .into()
    }

    fn view_voice_tab(&self) -> Element<'_, Message> {
        let mut in_opts = vec!["System Default".to_owned()];
        in_opts.extend(self.input_devices.iter().cloned());
        let selected_in = self
            .config
            .voice
            .audio
            .input_device
            .clone()
            .unwrap_or_else(|| "System Default".to_owned());

        let mut out_opts = vec!["System Default".to_owned()];
        out_opts.extend(self.output_devices.iter().cloned());
        let selected_out = self
            .config
            .voice
            .audio
            .output_device
            .clone()
            .unwrap_or_else(|| "System Default".to_owned());

        let page_header = row![
            column![
                text("Voice & Audio").size(20).color(TEXT_PRIMARY),
                text("Configure your microphone, wake word sensitivity, and speaking voice.")
                    .size(12)
                    .color(TEXT_MUTED),
            ]
            .spacing(2),
            Space::new().width(Length::Fill),
            button(text("Save Changes").size(13))
                .on_press(Message::SaveSettings)
                .padding([9, 18])
                .style(primary_button),
        ]
        .align_y(Alignment::Center);

        let devices_card = container(
            column![
                text("Audio Devices & Engines").size(15).color(CYAN_CORE),
                row![
                    column![
                        text("Microphone").size(12).color(TEXT_MUTED),
                        pick_list(in_opts, Some(selected_in), Message::InputDeviceSelected)
                            .width(Length::Fill),
                    ]
                    .spacing(6)
                    .width(Length::Fill),
                    column![
                        text("Speaker").size(12).color(TEXT_MUTED),
                        pick_list(out_opts, Some(selected_out), Message::OutputDeviceSelected)
                            .width(Length::Fill),
                    ]
                    .spacing(6)
                    .width(Length::Fill),
                ]
                .spacing(16),
                column![
                    text("Assistant Voice").size(12).color(TEXT_MUTED),
                    pick_list(
                        TTS_VOICES,
                        Some(self.config.voice.tts.voice.as_str()),
                        |v| Message::TtsVoiceSelected(v.to_owned()),
                    )
                    .width(Length::Fill),
                ]
                .spacing(6),
                {
                    let selected_whisper = whisper_model_label(&self.config.voice.stt.repo_id);
                    let transfer_active = self.model_transfer.handle.is_some();
                    let status_action: Element<'_, Message> = if transfer_active {
                        row![
                            container(text("DOWNLOADING...").size(10).color(CYAN_CORE))
                                .padding([5, 10])
                                .style(badge_style(CYAN_CORE)),
                            button(text("Cancel").size(12))
                                .on_press(Message::CancelModelDownload)
                                .padding([7, 12])
                                .style(danger_button),
                        ]
                        .spacing(8)
                        .align_y(Alignment::Center)
                        .into()
                    } else if self.model_transfer.missing_count > 0 {
                        button(
                            text(format!(
                                "Download Missing ({})",
                                self.model_transfer.missing_count
                            ))
                            .size(12),
                        )
                        .on_press(Message::DownloadMissingModels)
                        .padding([8, 14])
                        .style(primary_button)
                        .into()
                    } else {
                        container(text("READY").size(10).color(GREEN_OK))
                            .padding([5, 10])
                            .style(badge_style(GREEN_OK))
                            .into()
                    };
                    column![
                        text("Speech Recognition Model (Whisper STT)")
                            .size(12)
                            .color(TEXT_MUTED),
                        row![
                            if transfer_active {
                                Element::from(
                                    container(text(selected_whisper).size(13).color(TEXT_MUTED))
                                        .padding([8, 12])
                                        .width(Length::Fill)
                                        .style(elevated_style),
                                )
                            } else {
                                pick_list(WHISPER_MODEL_LABELS, Some(selected_whisper), |label| {
                                    Message::WhisperModelSelected(
                                        parse_whisper_model(label).to_owned(),
                                    )
                                })
                                .width(Length::Fill)
                                .into()
                            },
                            status_action,
                        ]
                        .spacing(10)
                        .align_y(Alignment::Center),
                    ]
                    .spacing(6)
                },
                row![
                    button(text("Test Voice").size(12))
                        .on_press(Message::TestVoice)
                        .padding([7, 14])
                        .style(ghost_button),
                    button(text("Stop Speaking").size(12))
                        .on_press(Message::StopSpeaking)
                        .padding([7, 14])
                        .style(ghost_button),
                ]
                .spacing(8),
            ]
            .spacing(14),
        )
        .padding(18)
        .width(Length::Fill)
        .style(section_card_style);

        let wake_card = container(
            column![
                column![
                    text("Wake Word & Listening").size(15).color(CYAN_CORE),
                    text("Lower threshold = easier to trigger  •  Higher threshold = stricter.")
                        .size(11)
                        .color(TEXT_MUTED),
                ]
                .spacing(2),
                checkbox(self.config.voice.wake_word.enabled)
                    .label("Hands-free wake word (\"Jarvis\" / \"Hey Jarvis\")")
                    .on_toggle(Message::WakeWordEnabledToggled),
                checkbox(self.config.voice.stt.low_latency)
                    .label("Faster response (shorter silence pause after you speak)")
                    .on_toggle(Message::LowLatencyToggled),
                checkbox(self.config.voice.follow_up_enabled)
                    .label("Auto-listen for follow-up after every reply (otherwise only when asked)")
                    .on_toggle(Message::FollowUpEnabledToggled),
                row![
                    text(format!(
                        "\"Hey Jarvis\" sensitivity: {:.2}",
                        self.config.voice.wake_word.threshold
                    ))
                    .size(13)
                    .width(230),
                    slider(
                        0.10..=0.95,
                        self.config.voice.wake_word.threshold,
                        Message::WakeThresholdChanged,
                    )
                    .step(0.01_f32),
                ]
                .spacing(12)
                .align_y(Alignment::Center),
                row![
                    text(format!(
                        "\"Jarvis\" sensitivity: {:.2}",
                        self.config.voice.wake_word.jarvis_alias_threshold
                    ))
                    .size(13)
                    .width(230),
                    slider(
                        0.10..=0.95,
                        self.config.voice.wake_word.jarvis_alias_threshold,
                        Message::AliasThresholdChanged,
                    )
                    .step(0.01_f32),
                ]
                .spacing(12)
                .align_y(Alignment::Center),
                row![
                    text(format!(
                        "Goodbye sensitivity: {:.2}",
                        self.config.voice.wake_word.goodbye_threshold
                    ))
                    .size(13)
                    .width(230),
                    slider(
                        0.45..=0.95,
                        self.config.voice.wake_word.goodbye_threshold,
                        Message::GoodbyeThresholdChanged,
                    )
                    .step(0.01_f32),
                ]
                .spacing(12)
                .align_y(Alignment::Center),
                text("Lower goodbye sensitivity catches more misheard closings like \"gudbye\" or \"goodby\"; higher values require exact wording.")
                    .size(11)
                    .color(TEXT_MUTED),
                row![
                    text(format!(
                        "Greeting delay: {} ms",
                        self.config.voice.wake_word.prompt_delay_ms
                    ))
                    .size(13)
                    .width(230),
                    slider(
                        200.0..=1500.0,
                        self.config.voice.wake_word.prompt_delay_ms as f32,
                        Message::WakePromptDelayChanged,
                    )
                    .step(50.0_f32),
                ]
                .spacing(12)
                .align_y(Alignment::Center),
                text("How long to wait after \"Jarvis\" before saying \"Yes, sir?\" (gives you time to speak a command without interruption).")
                    .size(11)
                    .color(TEXT_MUTED),
            ]
            .spacing(12),
        )
        .padding(18)
        .width(Length::Fill)
        .style(section_card_style);

        let output_card = container(
            column![
                text("Voice Output").size(15).color(CYAN_CORE),
                row![
                    text(format!("Speaking speed: {:.2}×", self.config.voice.tts.speed))
                        .size(13)
                        .width(230),
                    slider(
                        0.70..=1.50,
                        self.config.voice.tts.speed,
                        Message::TtsSpeedChanged,
                    )
                    .step(0.05_f32),
                ]
                .spacing(12)
                .align_y(Alignment::Center),
                row![
                    text(format!(
                        "Voice volume: {:.0}%",
                        self.config.voice.tts.volume * 100.0
                    ))
                    .size(13)
                    .width(230),
                    slider(
                        0.10..=1.40,
                        self.config.voice.tts.volume,
                        Message::TtsVolumeChanged,
                    )
                    .step(0.05_f32),
                ]
                .spacing(12)
                .align_y(Alignment::Center),
            ]
            .spacing(12),
        )
        .padding(18)
        .width(Length::Fill)
        .style(section_card_style);

        scrollable(
            column![page_header, devices_card, wake_card, output_card]
                .spacing(14)
                .width(Length::Fill),
        )
        .into()
    }

    fn view_desktop_tab(&self) -> Element<'_, Message> {
        let windows_body: Element<'_, Message> = if self.open_windows.is_empty() {
            container(
                text("No visible windows found. Click Refresh Windows to scan again.")
                    .size(12)
                    .color(TEXT_MUTED),
            )
            .padding(16)
            .width(Length::Fill)
            .center_x(Length::Fill)
            .into()
        } else {
            let mut windows_col = column![].spacing(6);
            for win in self.open_windows.iter().take(25) {
                let title = win.title.clone();
                windows_col = windows_col.push(
                    container(
                        row![
                            text(&win.title)
                                .size(13)
                                .color(TEXT_PRIMARY)
                                .width(Length::Fill),
                            text(format!("{}×{}", win.width, win.height))
                                .size(11)
                                .color(TEXT_MUTED),
                            button(text("Focus").size(11))
                                .on_press(Message::FocusWindow(title))
                                .padding([5, 12])
                                .style(ghost_button),
                        ]
                        .spacing(10)
                        .align_y(Alignment::Center),
                    )
                    .padding([8, 10])
                    .width(Length::Fill)
                    .style(subtle_panel_style),
                );
            }
            scrollable(windows_col).height(Length::Fill).into()
        };

        let audit_body: Element<'_, Message> = if self.audit_entries.is_empty() {
            text("No desktop actions recorded yet.")
                .size(12)
                .color(TEXT_MUTED)
                .into()
        } else {
            let mut audit_col = column![].spacing(6);
            for entry in &self.audit_entries {
                audit_col = audit_col.push(
                    container(
                        column![
                            text(format!("{} — {}", entry.tool, entry.summary))
                                .size(12)
                                .color(CYAN_CORE),
                            text(&entry.outcome).size(11).color(TEXT_MUTED),
                        ]
                        .spacing(2),
                    )
                    .padding([8, 10])
                    .width(Length::Fill)
                    .style(subtle_panel_style),
                );
            }
            scrollable(audit_col).height(Length::Fill).into()
        };

        let page_header = row![
            column![
                text("PC Control & Safety").size(20).color(TEXT_PRIMARY),
                text("See open windows, control what J.A.R.V.I.S. is allowed to do, and review recent actions.")
                    .size(12)
                    .color(TEXT_MUTED),
            ]
            .spacing(2),
            Space::new().width(Length::Fill),
            button(text("Refresh Windows").size(12))
                .on_press(Message::RefreshWindows)
                .padding([8, 14])
                .style(ghost_button),
            button(text("Save Policy").size(12))
                .on_press(Message::SaveSettings)
                .padding([8, 16])
                .style(primary_button),
        ]
        .spacing(10)
        .align_y(Alignment::Center);

        let windows_card = container(
            column![
                row![
                    text("Open Windows").size(15).color(CYAN_CORE),
                    Space::new().width(Length::Fill),
                    container(
                        text(format!("{}", self.open_windows.len()))
                            .size(11)
                            .color(TEXT_PRIMARY),
                    )
                    .padding([3, 9])
                    .style(badge_style(CYAN_CORE)),
                ]
                .align_y(Alignment::Center),
                windows_body,
            ]
            .spacing(10),
        )
        .padding(16)
        .width(Length::FillPortion(5))
        .height(Length::Fill)
        .style(section_card_style);

        let safety_card = container(
            column![
                text("Safety & Permissions").size(15).color(CYAN_CORE),
                self.view_safety_presets(),
                checkbox(self.config.desktop.enabled)
                    .label("Allow desktop control")
                    .on_toggle(Message::DesktopEnabledToggled),
                column![
                    text("Cursor Mode").size(12).color(TEXT_MUTED),
                    pick_list(
                        CURSOR_MODES,
                        Some(cursor_mode_label(self.config.desktop.cursor_mode)),
                        |label| Message::CursorModeSelected(parse_cursor_mode(label)),
                    )
                    .width(Length::Fill),
                ]
                .spacing(5),
                checkbox(self.config.policy.allow_risky_actions)
                    .label("Skip confirmation for risky actions")
                    .on_toggle(Message::AllowRiskyToggled),
                column![
                    text("Allowed Apps (comma-separated, optional)")
                        .size(11)
                        .color(TEXT_MUTED),
                    text_input("notepad, code, chrome", &self.app_allowlist_text)
                        .on_input(Message::AppAllowlistChanged)
                        .padding(8),
                ]
                .spacing(4),
                column![
                    text("Blocked Apps").size(11).color(TEXT_MUTED),
                    text_input("regedit, powershell", &self.app_denylist_text)
                        .on_input(Message::AppDenylistChanged)
                        .padding(8),
                ]
                .spacing(4),
                column![
                    text("Blocked Websites").size(11).color(TEXT_MUTED),
                    text_input("example.com", &self.url_denylist_text)
                        .on_input(Message::UrlDenylistChanged)
                        .padding(8),
                ]
                .spacing(4),
            ]
            .spacing(10),
        )
        .padding(16)
        .width(Length::Fill)
        .style(section_card_style);

        let query = self.app_search_text.trim().to_ascii_lowercase();
        let filtered_apps: Vec<&jarvis_desktop::app_index::MappedApp> = self
            .mapped_apps
            .iter()
            .filter(|a| {
                query.is_empty()
                    || a.name.to_ascii_lowercase().contains(&query)
                    || a.source.to_ascii_lowercase().contains(&query)
            })
            .take(80)
            .collect();
        let apps_body: Element<'_, Message> = if filtered_apps.is_empty() {
            text(if self.mapped_apps_scanning {
                "Scanning installed apps..."
            } else {
                "No matching apps found. Click Rescan Apps to refresh."
            })
            .size(12)
            .color(TEXT_MUTED)
            .into()
        } else {
            let mut apps_col = column![].spacing(6);
            for app in filtered_apps {
                let target = app.target.clone();
                apps_col = apps_col.push(
                    container(
                        row![
                            text(&app.name)
                                .size(13)
                                .color(TEXT_PRIMARY)
                                .width(Length::Fill),
                            container(text(&app.source).size(10).color(TEXT_MUTED))
                                .padding([2, 8])
                                .style(subtle_panel_style),
                            button(text("Launch").size(11))
                                .on_press(Message::LaunchMappedApp(target))
                                .padding([4, 12])
                                .style(ghost_button),
                        ]
                        .spacing(8)
                        .align_y(Alignment::Center),
                    )
                    .padding([6, 10])
                    .width(Length::Fill)
                    .style(subtle_panel_style),
                );
            }
            scrollable(apps_col).height(Length::Fixed(220.0)).into()
        };

        let apps_card = container(
            column![
                row![
                    column![
                        text("Installed Apps (Auto-Mapped)").size(15).color(CYAN_CORE),
                        text(format!(
                            "{} apps mapped • Auto-updates when new apps install",
                            self.mapped_apps.len()
                        ))
                        .size(11)
                        .color(TEXT_MUTED),
                    ]
                    .spacing(2),
                    Space::new().width(Length::Fill),
                    button(
                        text(if self.mapped_apps_scanning {
                            "Scanning..."
                        } else {
                            "Rescan Apps"
                        })
                        .size(12)
                    )
                    .on_press_maybe((!self.mapped_apps_scanning).then_some(Message::RescanApps))
                    .padding([6, 12])
                    .style(ghost_button),
                ]
                .align_y(Alignment::Center),
                text_input("Filter mapped apps...", &self.app_search_text)
                    .on_input(Message::AppSearchChanged)
                    .padding(8)
                    .width(Length::Fill),
                apps_body,
            ]
            .spacing(8),
        )
        .padding(16)
        .width(Length::Fill)
        .style(section_card_style);

        let audit_card = container(
            column![
                text("Recent Actions").size(15).color(CYAN_CORE),
                audit_body,
            ]
            .spacing(8),
        )
        .padding(16)
        .width(Length::Fill)
        .height(Length::Fill)
        .style(section_card_style);

        column![
            page_header,
            row![
                windows_card,
                scrollable(
                    column![apps_card, safety_card, audit_card]
                        .spacing(14)
                        .width(Length::Fill),
                )
                .width(Length::FillPortion(6))
                .height(Length::Fill),
            ]
            .spacing(14)
            .height(Length::Fill),
        ]
        .spacing(14)
        .height(Length::Fill)
        .into()
    }

    fn view_settings_tab(&self) -> Element<'_, Message> {
        let mut sub_nav = row![].spacing(8).align_y(Alignment::Center);
        for &section in SettingsSection::ALL {
            let active = self.settings_section == section;
            sub_nav = sub_nav.push(
                button(text(section.label()).size(13))
                    .on_press(Message::SelectSettingsSection(section))
                    .padding([8, 16])
                    .style(pill_tab_button(active)),
            );
        }

        let body: Element<'_, Message> = match self.settings_section {
            SettingsSection::LlmProvider => self.view_settings_llm(),
            SettingsSection::PersonaSkills => self.view_settings_persona(),
            SettingsSection::Memory => self.view_settings_memory(),
            SettingsSection::TrayPortable => self.view_settings_tray_portable(),
            SettingsSection::Logs => self.view_settings_logs(),
        };

        column![
            sub_nav,
            scrollable(body).height(Length::Fill),
        ]
        .spacing(14)
        .height(Length::Fill)
        .into()
    }

    fn view_settings_llm(&self) -> Element<'_, Message> {
        let provider_labels: Vec<&'static str> = LLM_PROVIDERS.iter().map(|p| p.label).collect();
        let preset = provider_preset(&self.llm_provider);

        let status_color = if self.connected_model.is_some() {
            GREEN_OK
        } else {
            AMBER
        };
        let status_text = match &self.connected_model {
            Some(m) => format!("CONNECTED: {m}"),
            None => "NOT CONNECTED".to_owned(),
        };

        let env_set = !preset.env_var.is_empty()
            && std::env::var_os(preset.env_var).is_some_and(|v| !v.is_empty());

        let mut model_chips = row![].spacing(6).align_y(Alignment::Center);
        for &sample in preset.sample_models {
            let active = self.llm_model_text.trim() == sample;
            model_chips = model_chips.push(
                button(text(sample).size(11))
                    .on_press(Message::LlmModelChanged(sample.to_owned()))
                    .padding([4, 10])
                    .style(if active { primary_button } else { ghost_button }),
            );
        }

        let key_hint = if preset.id == "agy" {
            "Authentication: Uses your signed-in Antigravity CLI subscription (`agy login`) — no API key needed.".to_owned()
        } else if preset.id == "opencode-free" {
            "API Key (optional — leave blank for free public access, or paste an OpenCode key / set OPENCODE_API_KEY)".to_owned()
        } else if preset.env_var.is_empty() {
            "API Key (optional — leave blank to use environment variable)".to_owned()
        } else if env_set {
            format!("API Key (optional override — {} is already set in env)", preset.env_var)
        } else {
            format!("API Key ({} not found in env — paste key here)", preset.env_var)
        };

        let model_placeholder = if preset.default_model.is_empty() {
            "e.g. openai/gpt-4o or gemini/gemini-2.5-flash"
        } else {
            preset.default_model
        };
        let base_url_placeholder = if preset.id == "agy" {
            "Optional path to agy.exe (auto-detected by default)"
        } else if preset.default_base_url.is_empty() {
            "Optional custom endpoint (e.g. https://api.openai.com/v1)"
        } else {
            preset.default_base_url
        };

        let mut card = column![
            row![
                text("LLM Provider Connection").size(20).color(CYAN_CORE),
                Space::new().width(Length::Fill),
                container(text(status_text).size(11).color(status_color))
                    .padding([4, 10])
                    .style(badge_style(status_color)),
            ]
            .align_y(Alignment::Center),
            text("Choose your AI provider, enter a model and API key (or rely on environment variables), then click Save & Connect.")
                .size(13)
                .color(TEXT_MUTED),
            row![
                column![
                    text("Provider").size(12).color(TEXT_MUTED),
                    pick_list(provider_labels, Some(preset.label), |label| {
                        Message::LlmProviderSelected(provider_preset(label).id.to_owned())
                    })
                    .width(Length::Fill),
                ]
                .spacing(6)
                .width(Length::Fill),
                column![
                    text("Model ID").size(12).color(TEXT_MUTED),
                    row![
                        text_input(model_placeholder, &self.llm_model_text)
                            .on_input(Message::LlmModelChanged)
                            .padding(9)
                            .width(Length::Fill),
                        button(
                            text(if self.fetching_models {
                                "Fetching..."
                            } else {
                                "Fetch Models"
                            })
                            .size(12)
                        )
                        .on_press_maybe((!self.fetching_models).then_some(Message::FetchModels))
                        .padding([9, 14])
                        .style(ghost_button),
                    ]
                    .spacing(8)
                    .align_y(Alignment::Center),
                ]
                .spacing(6)
                .width(Length::Fill),
            ]
            .spacing(14),
        ]
        .spacing(14);

        if !self.fetched_models.is_empty() {
            let selected = self
                .fetched_models
                .iter()
                .find(|m| m.as_str() == self.llm_model_text.trim())
                .cloned();
            card = card.push(
                pick_list(
                    self.fetched_models.as_slice(),
                    selected,
                    Message::LlmModelChanged,
                )
                .placeholder(format!(
                    "Available models ({})...",
                    self.fetched_models.len()
                ))
                .width(Length::Fill),
            );
        }

        let mut reasoning_buttons = row![].spacing(6).align_y(Alignment::Center);
        for &strength in crate::settings_io::ReasoningStrength::ALL {
            let active = self.config.llm.reasoning_strength == strength;
            reasoning_buttons = reasoning_buttons.push(
                button(text(strength.label()).size(12))
                    .on_press(Message::ReasoningStrengthSelected(strength))
                    .padding([6, 12])
                    .style(if active { primary_button } else { ghost_button }),
            );
        }
        card = card.push(
            column![
                text("Reasoning Strength").size(12).color(TEXT_MUTED),
                reasoning_buttons,
                text("Smart Auto adjusts reasoning by task complexity (Off for quick actions, Low for multi-step desktop tasks, Medium/High for coding or analysis).")
                    .size(11)
                    .color(TEXT_MUTED),
            ]
            .spacing(6),
        );

        card = card.push(self.view_safety_presets());
        card = card.push(
            checkbox(!self.confirm_cloud_uploads)
                .label("Allow all data to go to the cloud (skip cloud upload confirmations)")
                .on_toggle(|allow_all| Message::ConfirmCloudUploadsToggled(!allow_all)),
        );

        if !preset.sample_models.is_empty() {
            card = card.push(
                row![
                    text("Quick picks:").size(12).color(TEXT_MUTED),
                    model_chips,
                ]
                .spacing(8)
                .align_y(Alignment::Center),
            );
        }

        if preset.id == "agy" {
            card = card.push(text(key_hint).size(12).color(TEXT_MUTED));
        } else {
            card = card.push(
                column![
                    text(key_hint).size(12).color(TEXT_MUTED),
                    row![
                        text_input("sk-... / AIza... / key", &self.llm_api_key_text)
                            .on_input(Message::LlmApiKeyChanged)
                            .secure(!self.show_api_key)
                            .padding(9)
                            .width(Length::Fill),
                        button(text(if self.show_api_key { "Hide" } else { "Show" }).size(12))
                            .on_press(Message::ToggleShowApiKey)
                            .padding([9, 14])
                            .style(ghost_button),
                    ]
                    .spacing(8)
                    .align_y(Alignment::Center),
                ]
                .spacing(6),
            );
        }
        card = card.push(
            column![
                text("Base URL (optional)").size(12).color(TEXT_MUTED),
                text_input(base_url_placeholder, &self.llm_base_url_text)
                    .on_input(Message::LlmBaseUrlChanged)
                    .padding(9),
            ]
            .spacing(6),
        );

        if let Some(err) = &self.llm_error {
            card = card.push(
                container(text(err).size(12).color(RED_DANGER))
                    .padding(10)
                    .width(Length::Fill)
                    .style(elevated_style),
            );
        }

        card = card.push(
            row![
                text("API keys are saved per provider in settings.toml under [llm] after connecting. Leave blank to use env vars.")
                    .size(11)
                    .color(TEXT_MUTED)
                    .width(Length::Fill),
                button(text("Save & Connect").size(13))
                    .on_press(Message::ConnectLlmProvider)
                    .padding([9, 20])
                    .style(primary_button),
            ]
            .align_y(Alignment::Center),
        );

        container(card)
            .padding(20)
            .width(Length::Fill)
            .style(section_card_style)
            .into()
    }

    fn view_settings_persona(&self) -> Element<'_, Message> {
        container(
            column![
                row![
                    column![
                        text("Persona & Skills").size(18).color(TEXT_PRIMARY),
                        text("Customize how J.A.R.V.I.S. speaks and load custom Markdown skills.")
                            .size(12)
                            .color(TEXT_MUTED),
                    ]
                    .spacing(2),
                    Space::new().width(Length::Fill),
                    button(text("Save Settings").size(13))
                        .on_press(Message::SaveSettings)
                        .padding([8, 18])
                        .style(primary_button),
                ]
                .align_y(Alignment::Center),
                checkbox(self.config.persona.voice_concise)
                    .label("Use concise spoken-first J.A.R.V.I.S. persona in voice mode")
                    .on_toggle(Message::VoiceConciseToggled),
                column![
                    text("Custom System Prompt Override (optional)")
                        .size(12)
                        .color(TEXT_MUTED),
                    text_input(
                        "Leave empty to use built-in J.A.R.V.I.S. persona...",
                        &self.custom_prompt_text,
                    )
                    .on_input(Message::CustomPromptChanged)
                    .padding(9),
                ]
                .spacing(6),
                container(
                    row![
                        column![
                            text("Skills Folder").size(12).color(CYAN_CORE),
                            text(self.home.skills_dir().display().to_string())
                                .size(12)
                                .color(TEXT_PRIMARY),
                            text("Drop *.md or <name>/SKILL.md files here to extend J.A.R.V.I.S.")
                                .size(11)
                                .color(TEXT_MUTED),
                            text(if self.loaded_skills.is_empty() {
                                "No custom skills loaded yet.".to_owned()
                            } else {
                                format!(
                                    "Loaded skills ({}): {}",
                                    self.loaded_skills.len(),
                                    self.loaded_skills.join(", ")
                                )
                            })
                            .size(11)
                            .color(GREEN_OK),
                        ]
                        .spacing(3)
                        .width(Length::Fill),
                        row![
                            button(text("Reload Skills").size(12))
                                .on_press(Message::ReloadSkills)
                                .padding([8, 14])
                                .style(ghost_button),
                            button(text("Open Skills Folder").size(12))
                                .on_press(Message::OpenFolder(self.home.skills_dir()))
                                .padding([8, 14])
                                .style(ghost_button),
                        ]
                        .spacing(8),
                    ]
                    .align_y(Alignment::Center),
                )
                .padding(14)
                .width(Length::Fill)
                .style(subtle_panel_style),
            ]
            .spacing(14),
        )
        .padding(20)
        .width(Length::Fill)
        .style(section_card_style)
        .into()
    }

    fn view_settings_memory(&self) -> Element<'_, Message> {
        let entries = &self.cached_memory_entries;
        let semantic_active = self.cached_memory_semantic_active;
        let downloading_emb = self.embedding_download.is_some();
        let engine_label = if semantic_active {
            "SQLite FTS5 + ONNX Semantic"
        } else {
            "SQLite FTS5"
        };
        let engine_accent = if semantic_active {
            GREEN_OK
        } else {
            CYAN_CORE
        };
        let list_body: Element<'_, Message> = if entries.is_empty() {
            container(
                text("No memories stored yet. Chat naturally with J.A.R.V.I.S. or add one above.")
                    .size(12)
                    .color(TEXT_MUTED),
            )
            .padding(14)
            .width(Length::Fill)
            .style(subtle_panel_style)
            .into()
        } else {
            let mut col = column![].spacing(8);
            for entry in entries {
                let id = entry.id;
                let pin_label = if entry.pinned { "Unpin" } else { "Pin" };
                let meta = format!(
                    "{} · {} · ×{}",
                    entry.category.label(),
                    entry.source.label(),
                    entry.reinforcements
                );
                let accent = if entry.pinned { AMBER } else { CYAN_CORE };
                col = col.push(
                    container(
                        row![
                            column![
                                row![
                                    container(text(meta).size(10).color(accent))
                                        .padding([2, 8])
                                        .style(badge_style(accent)),
                                    if entry.pinned {
                                        container(text("PINNED").size(10).color(AMBER))
                                            .padding([2, 8])
                                            .style(badge_style(AMBER))
                                    } else {
                                        container(Space::new().width(0))
                                    },
                                ]
                                .spacing(6)
                                .align_y(Alignment::Center),
                                text(&entry.content)
                                    .size(13)
                                    .wrapping(text::Wrapping::WordOrGlyph)
                                    .color(TEXT_PRIMARY),
                            ]
                            .spacing(4)
                            .width(Length::Fill),
                            row![
                                button(text(pin_label).size(11))
                                    .on_press(Message::TogglePinMemory(id))
                                    .padding([5, 10])
                                    .style(ghost_button),
                                button(text("Delete").size(11))
                                    .on_press(Message::DeleteMemory(id))
                                    .padding([5, 10])
                                    .style(danger_button),
                            ]
                            .spacing(6)
                            .align_y(Alignment::Center),
                        ]
                        .spacing(12)
                        .align_y(Alignment::Center),
                    )
                    .padding(12)
                    .width(Length::Fill)
                    .style(subtle_panel_style),
                );
            }
            col.into()
        };

        container(
            column![
                row![
                    column![
                        row![
                            text("Cross-Session Memory & Auto-Learning")
                                .size(18)
                                .color(TEXT_PRIMARY),
                            container(text(engine_label).size(10).color(engine_accent))
                                .padding([2, 8])
                                .style(badge_style(engine_accent)),
                        ]
                        .spacing(8)
                        .align_y(Alignment::Center),
                        text("Persisted locally in memory/jarvis.db (SQLite FTS5 + optional local ONNX semantic search). Secrets are never stored.")
                            .size(12)
                            .color(TEXT_MUTED),
                    ]
                    .spacing(2),
                    Space::new().width(Length::Fill),
                    row![
                        if !semantic_active {
                            button(
                                text(if downloading_emb {
                                    "Downloading..."
                                } else {
                                    "Download Semantic Model (~23 MB)"
                                })
                                .size(12),
                            )
                            .on_press_maybe(
                                (!downloading_emb).then_some(Message::DownloadEmbeddingModel),
                            )
                            .padding([8, 14])
                            .style(ghost_button)
                        } else {
                            button(text("Semantic Ready").size(12))
                                .padding([8, 14])
                                .style(ghost_button)
                        },
                        button(text("Open Folder").size(12))
                            .on_press(Message::OpenFolder(self.home.memory_dir()))
                            .padding([8, 14])
                            .style(ghost_button),
                        button(text("Clear All").size(12))
                            .on_press(Message::ClearAllMemories)
                            .padding([8, 14])
                            .style(danger_button),
                    ]
                    .spacing(8),
                ]
                .align_y(Alignment::Center),
                checkbox(self.config.memory.enabled)
                    .label("Enable cross-session memory")
                    .on_toggle(Message::MemoryEnabledToggled),
                checkbox(self.config.memory.auto_learn)
                    .label("Auto-learn preferences, facts, corrections & app habits")
                    .on_toggle(Message::MemoryAutoLearnToggled),
                row![
                    text_input(
                        "Add a lasting fact, preference, or rule...",
                        &self.memory_input,
                    )
                    .on_input(Message::MemoryInputChanged)
                    .on_submit(Message::AddManualMemory)
                    .padding(9)
                    .width(Length::Fill),
                    button(text("Remember").size(13))
                        .on_press(Message::AddManualMemory)
                        .padding([9, 18])
                        .style(primary_button),
                ]
                .spacing(8)
                .align_y(Alignment::Center),
                list_body,
            ]
            .spacing(12),
        )
        .padding(20)
        .width(Length::Fill)
        .style(section_card_style)
        .into()
    }

    fn view_settings_tray_portable(&self) -> Element<'_, Message> {
        let auto_hide = self.config.hud.auto_hide_seconds;
        let path_row = |label: &'static str, path: String| {
            row![
                text(label).size(12).color(TEXT_MUTED).width(120),
                text(path).size(12).color(TEXT_PRIMARY).width(Length::Fill),
            ]
            .align_y(Alignment::Center)
        };

        let startup_card = container(
            column![
                text("Windows & Startup").size(16).color(CYAN_CORE),
                checkbox(self.launch_on_startup)
                    .label("Launch J.A.R.V.I.S. when Windows starts")
                    .on_toggle(Message::LaunchOnStartupToggled),
                text("Starts quietly in your Windows system tray. You can also toggle this from the tray right-click menu.")
                    .size(12)
                    .color(TEXT_MUTED),
            ]
            .spacing(8),
        )
        .padding(18)
        .width(Length::Fill)
        .style(section_card_style);

        let orb_card = container(
            column![
                text("Floating Orb").size(16).color(CYAN_CORE),
                text(format!(
                    "Auto-hide after {}s of inactivity (0 = stay open)",
                    auto_hide
                ))
                .size(12)
                .color(TEXT_MUTED),
                row![
                    slider(
                        0.0..=120.0,
                        auto_hide.min(120) as f32,
                        Message::HudAutoHideSecondsChanged,
                    )
                    .step(1.0_f32)
                    .width(Length::Fill),
                    button(text("Save").size(13))
                        .on_press(Message::SaveSettings)
                        .padding([8, 18])
                        .style(primary_button),
                ]
                .spacing(12)
                .align_y(Alignment::Center),
                container(Space::new().height(1))
                    .width(Length::Fill)
                    .style(divider_style),
                {
                    let trimmed_dkb = self.dismiss_keybind_text.trim();
                    let (dkb_hint, dkb_color) = if trimmed_dkb.is_empty() {
                        (
                            "Disabled — no dismiss keybind active",
                            TEXT_MUTED,
                        )
                    } else if desktop_control::parse_key_combo(trimmed_dkb).is_err() {
                        (
                            "Invalid keybind (try Escape, Alt+Q, F9, or Ctrl+Shift+X)",
                            AMBER,
                        )
                    } else {
                        (
                            "Hides the HUD, stops ongoing speech, and returns to standby. Saying \"Jarvis\" still wakes it normally.",
                            TEXT_MUTED,
                        )
                    };
                    let mut quick_row = row![].spacing(6).align_y(Alignment::Center);
                    for &preset_kb in &["Escape", "Alt+Q", "F9", "Ctrl+Shift+X"] {
                        let is_active = trimmed_dkb.eq_ignore_ascii_case(preset_kb);
                        quick_row = quick_row.push(
                            button(text(preset_kb).size(11))
                                .on_press(Message::DismissKeybindChanged(preset_kb.to_owned()))
                                .padding([4, 10])
                                .style(if is_active {
                                    primary_button
                                } else {
                                    ghost_button
                                }),
                        );
                    }
                    column![
                        text("Dismiss / Sleep Keybind (hide HUD, stop speech & listening)")
                            .size(12)
                            .color(TEXT_MUTED),
                        text_input(
                            "Escape, Alt+Q, F9, Ctrl+Shift+X...",
                            &self.dismiss_keybind_text,
                        )
                        .on_input(Message::DismissKeybindChanged)
                        .padding(8),
                        quick_row,
                        text(dkb_hint).size(11).color(dkb_color),
                    ]
                    .spacing(5)
                },
            ]
            .spacing(8),
        )
        .padding(18)
        .width(Length::Fill)
        .style(section_card_style);

        let files_card = container(
            column![
                row![
                    text("App & Portable Files").size(16).color(CYAN_CORE),
                    Space::new().width(Length::Fill),
                    button(text("Open App Folder").size(12))
                        .on_press(Message::OpenFolder(self.home.root().to_path_buf()))
                        .padding([7, 14])
                        .style(ghost_button),
                    button(text("Re-run Setup Wizard").size(12))
                        .on_press(Message::OpenSetupWizard)
                        .padding([7, 14])
                        .style(ghost_button),
                ]
                .spacing(8)
                .align_y(Alignment::Center),
                container(
                    column![
                        path_row("Config", self.home.settings().display().to_string()),
                        path_row("Models", self.home.models_dir().display().to_string()),
                        path_row("Skills", self.home.skills_dir().display().to_string()),
                        path_row("Logs", self.home.logs_dir().display().to_string()),
                    ]
                    .spacing(6),
                )
                .padding(12)
                .width(Length::Fill)
                .style(subtle_panel_style),
            ]
            .spacing(10),
        )
        .padding(18)
        .width(Length::Fill)
        .style(section_card_style);

        column![startup_card, orb_card, files_card]
            .spacing(14)
            .width(Length::Fill)
            .into()
    }

    fn view_settings_logs(&self) -> Element<'_, Message> {
        let needle = self.log_search.trim().to_ascii_lowercase();
        let filtered: Vec<&String> = self
            .logs
            .iter()
            .rev()
            .filter(|line| {
                self.log_filter.matches(line)
                    && (needle.is_empty() || line.to_ascii_lowercase().contains(&needle))
            })
            .take(150)
            .collect();

        let mut filter_pills = row![].spacing(6);
        for &filter in LogFilter::ALL {
            let active = self.log_filter == filter;
            filter_pills = filter_pills.push(
                button(text(filter.label()).size(12))
                    .on_press(Message::LogFilterSelected(filter))
                    .padding([6, 12])
                    .style(pill_tab_button(active)),
            );
        }

        let body: Element<'_, Message> = if filtered.is_empty() {
            text(if self.logs.is_empty() {
                "No activity logs yet."
            } else {
                "No log entries match your current filter."
            })
            .size(12)
            .color(TEXT_MUTED)
            .into()
        } else {
            let mut logs_col = column![].spacing(4);
            for line in filtered {
                logs_col = logs_col.push(text(line).size(12).color(log_line_color(line)));
            }
            scrollable(logs_col).height(340).into()
        };

        container(
            column![
                row![
                    column![
                        text("Activity Logs").size(20).color(TEXT_PRIMARY),
                        text("Recent voice, wake word, tool, cloud, and system events.")
                            .size(12)
                            .color(TEXT_MUTED),
                    ]
                    .spacing(2),
                    Space::new().width(Length::Fill),
                    button(text("Clear Logs").size(12))
                        .on_press(Message::ClearLogs)
                        .padding([7, 14])
                        .style(ghost_button),
                ]
                .align_y(Alignment::Center),
                row![
                    text_input("Filter logs...", &self.log_search)
                        .on_input(Message::LogSearchChanged)
                        .padding(8)
                        .width(Length::Fill),
                    filter_pills,
                ]
                .spacing(10)
                .align_y(Alignment::Center),
                body,
            ]
            .spacing(12),
        )
        .padding(20)
        .width(Length::Fill)
        .style(section_card_style)
        .into()
    }

    fn open_or_focus_control_center(&mut self, tab: Option<Tab>) -> Task<Message> {
        if let Some(t) = tab {
            self.active_tab = t;
        }
        if let Some(id) = self.control_window {
            window::gain_focus(id)
        } else {
            let (id, task) = open_control_window();
            self.control_window = Some(id);
            task.map(Message::WindowOpened)
        }
    }

    fn toggle_hud_window(&mut self) -> Task<Message> {
        if self.hud_visible {
            self.hide_hud_window()
        } else {
            self.show_hud_window()
        }
    }

    fn show_hud_window(&mut self) -> Task<Message> {
        if self.hud_visible && !self.hud_closing {
            return Task::none();
        }
        let was_visible = self.hud_visible;
        self.hud_closing = false;
        self.hud_hide_after_clear_frame = false;
        if let Some(id) = self.hud_window {
            self.hud_visible = true;
            self.hud_last_activity = Instant::now();
            if was_visible {
                if let Some(raw_id) = self.hud_raw_id {
                    let _ = show_hud_window_native(raw_id);
                }
                return Task::none();
            }
            self.hud_presence = 0.0;
            if self.hud_position.is_none() {
                self.hud_position = load_hud_placement(&self.home).point();
            }
            if self.hud_raw_id.is_some_and(show_hud_window_native) {
                return Task::none();
            }
            return Task::batch([
                window::set_mode(id, window::Mode::Windowed),
                window::set_level(id, window::Level::AlwaysOnTop),
            ]);
        }
        let (id, task) = open_hud_window(&self.home, true);
        self.hud_window = Some(id);
        self.hud_visible = true;
        self.hud_position = load_hud_placement(&self.home).point();
        self.hud_presence = 0.0;
        self.hud_last_activity = Instant::now();
        task.map(Message::WindowOpened)
    }

    fn hide_hud_window(&mut self) -> Task<Message> {
        self.persist_hud_position();
        if let Some(worker) = &self.voice_worker {
            worker.send(VoiceCommand::CancelListening);
        }
        if !self.emergency_stop && !self.paused && self.reactor_phase == ReactorPhase::Listening {
            self.reactor_phase = ReactorPhase::Standby;
            self.hud_status_text = "Say \"Hey Jarvis\"".to_owned();
        }
        if !self.hud_visible || self.hud_closing {
            return Task::none();
        }
        self.hud_closing = true;
        self.hud_hide_after_clear_frame = false;
        Task::none()
    }

    fn idle_phase(&self) -> ReactorPhase {
        if self.emergency_stop {
            ReactorPhase::EmergencyStop
        } else if self.paused {
            ReactorPhase::Paused
        } else if self
            .voice_worker
            .as_ref()
            .is_some_and(VoiceHandle::is_muted)
        {
            ReactorPhase::Muted
        } else {
            ReactorPhase::Standby
        }
    }

    fn has_active_interaction(&self) -> bool {
        (self.hud_visible && !self.hud_closing)
            || self.agent_turn_active
            || self.hud_active_tool.is_some()
            || self.streaming_reply_idx.is_some()
            || self.pending_ask.is_some()
            || self.pending_cloud_prompt.is_some()
            || self.paused
            || matches!(
                self.reactor_phase,
                ReactorPhase::Listening
                    | ReactorPhase::Thinking
                    | ReactorPhase::Speaking
                    | ReactorPhase::Paused
            )
            || self
                .voice_worker
                .as_ref()
                .is_some_and(|w| w.is_speaking() || w.is_listening())
    }

    fn handle_sleep_phrase(&mut self, text: &str) -> Task<Message> {
        self.active_turn_id = self.active_turn_id.wrapping_add(1);
        self.hud_last_activity = Instant::now();
        self.push_log(format!(
            "[INTERRUPT] Sleep phrase \"{text}\" — stopped active turn & speech."
        ));
        desktop_control::cancel_paused_actions();
        desktop_control::end_action_watch_session();
        self.speech_chunker = SentenceChunker::new(10);
        self.streaming_reply_idx = None;
        self.turn_reply_text.clear();
        self.hud_user_text.clear();
        self.hud_ai_text.clear();
        self.hud_active_tool = None;
        self.hud_active_tool_count = 0;
        self.agent_turn_active = false;
        self.turn_desktop_action_outcome = None;
        self.turn_action_acknowledged = false;
        self.pending_cloud_prompt = None;
        self.pending_ask = None;
        if let Some(agent) = &self.agent_bridge {
            agent.send(AgentCommand::StopTurn);
        }
        if let Some(worker) = &self.voice_worker {
            worker.send(VoiceCommand::GoToStandby);
        }
        if !self.emergency_stop && !self.paused {
            self.reactor_phase = self.idle_phase();
            self.hud_status_text = if self.reactor_phase == ReactorPhase::Muted {
                "Muted".to_owned()
            } else {
                "Say \"Hey Jarvis\"".to_owned()
            };
        }
        self.hide_hud_window()
    }

    /// Speaks a randomized wake-word acknowledgement and arms follow-up
    /// listening once playback finishes.
    fn greet_wake(&mut self) {
        let reply = self.wake_greeter.next_reply();
        self.hud_user_text.clear();
        self.hud_status_text = truncate_label(reply, 22);
        self.hud_ai_text = reply.to_owned();
        self.hud_caption_updated_at = Some(Instant::now());
        self.hud_caption_alpha = 1.0;
        self.push_log(format!("J.A.R.V.I.S.: {reply}"));
        if let Some(worker) = &self.voice_worker {
            worker.send(VoiceCommand::Speak(reply.to_owned()));
            worker.send(VoiceCommand::TurnFinished {
                expect_reply: true,
            });
        }
    }

    fn persist_hud_position(&self) {
        if let Some(pos) = self.hud_position {
            let _ = save_hud_placement(
                &self.home,
                HudPlacement {
                    x: Some(pos.x),
                    y: Some(pos.y),
                },
            );
        }
    }

    fn poll_tray_events(&mut self) -> Task<Message> {
        let events = match &self.tray {
            Some(tray) => tray.drain_events(),
            None => return Task::none(),
        };
        let mut tasks = Vec::new();
        for ev in events {
            match ev {
                TrayEvent::OpenControlCenter => {
                    tasks.push(self.open_or_focus_control_center(None));
                }
                TrayEvent::OpenSettings => {
                    tasks.push(self.open_or_focus_control_center(Some(Tab::Settings)));
                }
                TrayEvent::OpenSetupWizard => {
                    tasks.push(self.open_or_focus_control_center(Some(Tab::Wizard)));
                }
                TrayEvent::ToggleHud => {
                    tasks.push(self.toggle_hud_window());
                }
                TrayEvent::ListenNow => {
                    tasks.push(self.update(Message::ListenNow));
                    if !self.emergency_stop {
                        tasks.push(self.show_hud_window());
                    }
                }
                TrayEvent::ToggleMute => {
                    tasks.push(self.update(Message::ToggleMute));
                }
                TrayEvent::ToggleLaunchOnStartup => {
                    let next = !is_launch_on_startup_enabled();
                    tasks.push(self.update(Message::LaunchOnStartupToggled(next)));
                }
                TrayEvent::ToggleEmergencyStop => {
                    tasks.push(self.update(Message::ToggleEmergencyStop));
                }
                TrayEvent::Warning(msg) => {
                    self.push_log(msg);
                }
                TrayEvent::HotkeyInterrupt => {
                    self.push_log("[HOTKEY] Alt+Shift+J pause/resume triggered.");
                    tasks.push(self.update(Message::TogglePause));
                }
                TrayEvent::HotkeySummon => {
                    if self.emergency_stop {
                        self.push_log("[HOTKEY] Alt+J ignored while Emergency Stop is active.");
                    } else {
                        self.push_log("[HOTKEY] Alt+J summon triggered.");
                        self.ensure_voice_worker_started();
                        if let Some(worker) = &self.voice_worker {
                            if worker.is_speaking() {
                                worker.send(VoiceCommand::StopSpeaking);
                            }
                            worker.send(VoiceCommand::PlayChime(jarvis_voice::ChimeKind::Wake));
                            worker.send(VoiceCommand::ListenNow { timeout_ms: 8000 });
                        }
                        if !self.paused {
                            self.reactor_phase = ReactorPhase::Listening;
                            self.hud_status_text = "Listening...".to_owned();
                        }
                        self.hud_last_activity = Instant::now();
                        tasks.push(self.show_hud_window());
                    }
                }
                TrayEvent::Quit => {
                    tasks.push(self.update(Message::QuitApp));
                }
            }
        }
        Task::batch(tasks)
    }

    fn rescan_models(&mut self) {
        let dir = self
            .config
            .voice
            .resolve_models_dir(Some(self.home.root()));
        self.model_health = ModelHealth::inspect(&dir, &self.config.voice);
        self.model_transfer.missing_count = missing_download_specs(
            &dir,
            &self.config.voice,
            self.model_transfer.include_kokoro,
        )
        .len();
        self.push_log(format!(
            "Scanned models in {} (ready: {}, missing: {})",
            dir.display(),
            self.model_health.all_required_present(),
            self.model_transfer.missing_count
        ));
    }

    fn poll_model_transfer_events(&mut self) {
        let (was_finished, events) = match &self.model_transfer.handle {
            Some(handle) => {
                let finished = handle.is_finished();
                (finished, handle.drain_events())
            }
            None => return,
        };
        let mut done = was_finished;
        for event in events {
            match event {
                DownloadEvent::Started { total_files } => {
                    self.model_transfer.total_files = total_files;
                }
                DownloadEvent::Progress(p) => {
                    self.model_transfer.completed_files = p.completed_files;
                    self.model_transfer.total_files = p.total_files;
                    self.model_transfer.current_file = p.current_label;
                    self.model_transfer.file_downloaded = p.file_downloaded;
                    self.model_transfer.file_total = p.file_total;
                }
                DownloadEvent::FileCompleted {
                    label,
                    completed_files,
                    total_files,
                } => {
                    self.model_transfer.completed_files = completed_files;
                    self.model_transfer.total_files = total_files;
                    self.push_log(format!(
                        "Model ready ({completed_files}/{total_files}): {label}"
                    ));
                }
                DownloadEvent::Finished {
                    transferred_files,
                    target_dir,
                } => {
                    done = true;
                    let msg = format!(
                        "{} complete: {transferred_files} files ready in {}",
                        self.model_transfer.mode_label,
                        target_dir.display()
                    );
                    self.push_log(&msg);
                    self.status_banner = Some((true, msg));
                }
                DownloadEvent::Cancelled => {
                    done = true;
                    let msg = "Model transfer cancelled.".to_owned();
                    self.push_log(&msg);
                    self.status_banner = Some((false, msg));
                }
                DownloadEvent::Failed(err) => {
                    done = true;
                    let msg = format!("Model transfer failed: {err}");
                    self.push_log(&msg);
                    self.status_banner = Some((false, msg));
                }
            }
        }
        if done {
            self.model_transfer.handle = None;
            self.rescan_models();
        }
    }

    fn sync_text_fields_into_config(&mut self) {
        let trimmed_models = self.models_dir_text.trim();
        let portable_models = self.home.models_dir();
        self.config.voice.models_dir = if trimmed_models.is_empty()
            || std::path::Path::new(trimmed_models) == portable_models
        {
            None
        } else {
            Some(PathBuf::from(trimmed_models))
        };
        let allow = parse_csv_list(&self.app_allowlist_text);
        let deny = parse_csv_list(&self.app_denylist_text);
        self.config.policy.app_allowlist = allow.clone();
        self.config.desktop.app_allowlist = allow;
        self.config.policy.app_denylist = deny.clone();
        self.config.desktop.app_denylist = deny;
        self.config.desktop.url_denylist = parse_csv_list(&self.url_denylist_text);
        let dkb_trimmed = self.dismiss_keybind_text.trim();
        if dkb_trimmed.is_empty() {
            self.config.hud.dismiss_keybind.clear();
            self.dismiss_keybind_vks.clear();
        } else if let Ok(vks) = desktop_control::parse_key_combo(dkb_trimmed) {
            self.config.hud.dismiss_keybind = dkb_trimmed.to_owned();
            self.dismiss_keybind_vks = vks;
        }

        let prompt_trimmed = self.custom_prompt_text.trim();
        self.config.persona.system_prompt = if prompt_trimmed.is_empty() {
            None
        } else {
            Some(prompt_trimmed.to_owned())
        };

        self.config.llm.provider = self.llm_provider.trim().to_owned();
        self.config.llm.model = self.llm_model_text.trim().to_owned();
        self.config.llm.api_key = self.llm_api_key_text.trim().to_owned();
        self.config.llm.base_url = self.llm_base_url_text.trim().to_owned();
        self.config.default_model = self.config.llm.effective_model_ref();
    }

    fn on_wizard_step_changed(&mut self, prev: WizardStep, next: WizardStep) {
        if prev == WizardStep::Models && next != WizardStep::Models {
            self.rescan_models();
        }
        if prev != WizardStep::AudioVoice && next == WizardStep::AudioVoice {
            self.input_devices = list_input_devices();
            self.output_devices = list_output_devices();
        }
    }

    fn voice_restart_needed(&self) -> bool {
        let Some(prev) = &self.spawned_voice_config else {
            return false;
        };
        let cur = &self.config.voice;
        prev.models_dir != cur.models_dir
            || prev.audio.input_device != cur.audio.input_device
            || prev.audio.output_device != cur.audio.output_device
            || prev.audio.auto_switch_devices != cur.audio.auto_switch_devices
            || prev.wake_word.enabled != cur.wake_word.enabled
            || (prev.wake_word.threshold - cur.wake_word.threshold).abs() > f32::EPSILON
            || (prev.wake_word.jarvis_alias_threshold - cur.wake_word.jarvis_alias_threshold).abs()
                > f32::EPSILON
            || prev.wake_word.prompt_delay_ms != cur.wake_word.prompt_delay_ms
            || prev.stt.repo_id != cur.stt.repo_id
            || prev.stt.low_latency != cur.stt.low_latency
    }

    fn restart_voice_worker_if_needed(&mut self) {
        if self.voice_worker.is_none() || !self.voice_restart_needed() {
            return;
        }
        if let Some(mut old_worker) = self.voice_worker.take() {
            self.spawned_voice_config = None;
            let _ = std::thread::Builder::new()
                .name("jarvis-voice-stop".to_owned())
                .spawn(move || old_worker.shutdown());
        }
        self.push_log("Restarting voice engine to apply updated audio/STT/wake settings...");
        self.ensure_voice_worker_started();
    }

    fn ensure_voice_worker_started(&mut self) {
        if self.voice_worker.is_some() {
            return;
        }
        let models_root = self
            .config
            .voice
            .resolve_models_dir(Some(self.home.root()));
        let voice_cfg = self.config.voice.clone();
        match spawn_voice_worker(voice_cfg.clone(), models_root, None) {
            Ok(handle) => {
                self.voice_worker = Some(handle);
                self.last_voice_hud_active = false;
                self.spawned_voice_config = Some(voice_cfg);
                if !self.paused && !self.emergency_stop {
                    self.reactor_phase = ReactorPhase::Standby;
                }
                self.push_log("Started local voice worker.");
                self.status_banner = Some((true, "Local voice engine online.".to_owned()));
            }
            Err(err) => {
                self.push_log(format!("Failed to start voice engine: {err}"));
                self.status_banner = Some((false, err));
            }
        }
    }

    /// Mirrors the process-wide desktop pause flag into UI state, announcing
    /// the pause/resume transitions once.
    fn sync_pause_state(&mut self) {
        let now_paused = desktop_control::is_paused();
        if now_paused && self.emergency_stop {
            desktop_control::clear_pause();
            self.paused = false;
            if let Some(worker) = &self.voice_worker {
                worker.send(VoiceCommand::SetPaused(false));
            }
            return;
        }
        if now_paused && !self.paused {
            self.paused = true;
            self.reactor_phase = ReactorPhase::Paused;
            self.hud_status_text = "Paused — say \"resume\"".to_owned();
            self.hud_last_activity = Instant::now();
            let reason = desktop_control::pause_reason()
                .unwrap_or_else(|| "desktop action paused".to_owned());
            self.push_log(format!(
                "[PAUSE] Paused ({reason}). Say \"resume\" or \"continue\" to continue."
            ));
            if let Some(worker) = &self.voice_worker {
                worker.send(VoiceCommand::SetPaused(true));
                worker.send(VoiceCommand::PlayChime(jarvis_voice::ChimeKind::Approval));
                worker.send(VoiceCommand::Speak(
                    "Paused, sir. Say resume to continue.".to_owned(),
                ));
                // Arm follow-up listening after the pause prompt so a bare "resume"
                // works without requiring the wake word.
                worker.send(VoiceCommand::TurnFinished { expect_reply: true });
            }
        } else if !now_paused && self.paused {
            self.paused = false;
            if let Some(worker) = &self.voice_worker {
                worker.send(VoiceCommand::SetPaused(false));
            }
            if self.reactor_phase == ReactorPhase::Paused {
                self.reactor_phase = if self.emergency_stop {
                    ReactorPhase::EmergencyStop
                } else if self.hud_active_tool.is_some() {
                    ReactorPhase::Thinking
                } else {
                    ReactorPhase::Standby
                };
                self.hud_status_text = if self.emergency_stop {
                    "Emergency stop".to_owned()
                } else {
                    "Say \"Hey Jarvis\"".to_owned()
                };
            }
            self.push_log("[PAUSE] Resumed — continuing pending actions.");
        }
    }

    fn resume_paused_actions(&mut self, source: &str) {
        desktop_control::clear_pause();
        self.paused = false;
        self.reactor_phase = if self.emergency_stop {
            ReactorPhase::EmergencyStop
        } else if self.hud_active_tool.is_some() {
            ReactorPhase::Thinking
        } else {
            ReactorPhase::Standby
        };
        self.hud_status_text = if self.emergency_stop {
            "Emergency stop".to_owned()
        } else {
            "Resumed — continuing…".to_owned()
        };
        self.hud_last_activity = Instant::now();
        self.push_log(format!(
            "[PAUSE] Resumed via {source} — continuing pending actions."
        ));
        if !self.emergency_stop
            && let Some(worker) = &self.voice_worker
        {
            worker.send(VoiceCommand::PlayChime(jarvis_voice::ChimeKind::Approval));
            worker.send(VoiceCommand::Speak("Resuming.".to_owned()));
        }
    }

    fn poll_voice_events(&mut self) -> Task<Message> {
        let events = match &self.voice_worker {
            Some(worker) => worker.drain_events(),
            None => return Task::none(),
        };
        let mut tasks = Vec::new();
        for event in events {
            match event {
                VoiceEvent::Status(msg) => self.push_log(msg),
                VoiceEvent::Warning(msg) => self.push_log(format!("WARN: {msg}")),
                VoiceEvent::Wake { label, score_pct } => {
                    if !self.hud_visible {
                        self.hud_user_text.clear();
                        self.hud_ai_text.clear();
                        self.hud_active_tool = None;
        self.hud_active_tool_count = 0;
                    }
                    if !self.emergency_stop && !self.paused {
                        self.reactor_phase = ReactorPhase::Listening;
                        self.hud_status_text = "Listening...".to_owned();
                        self.hud_last_activity = Instant::now();
                        self.maybe_warm_turn1_screenshot();
                    }
                    self.push_log(format!("Wake: {label} ({score_pct}%)"));
                    tasks.push(self.show_hud_window());
                }
                VoiceEvent::WakePrompt => {
                    self.hud_last_activity = Instant::now();
                    tasks.push(self.show_hud_window());
                    if !self.emergency_stop && !self.paused {
                        self.greet_wake();
                    }
                }
                VoiceEvent::Sleep(text) => {
                    if !self.has_active_interaction() {
                        continue;
                    }
                    tasks.push(self.handle_sleep_phrase(&text));
                }
                VoiceEvent::BargeIn { label } => {
                    self.active_turn_id = self.active_turn_id.wrapping_add(1);
                    if !self.emergency_stop && !self.paused {
                        self.reactor_phase = ReactorPhase::Listening;
                    }
                    self.hud_last_activity = Instant::now();
                    self.hud_active_tool = None;
                    self.hud_active_tool_count = 0;
                    self.agent_turn_active = false;
                    self.speech_chunker = SentenceChunker::new(10);
                    self.streaming_reply_idx = None;
                    self.turn_reply_text.clear();
                    self.turn_desktop_action_outcome = None;
                    self.turn_action_acknowledged = false;
                    if let Some(agent) = &self.agent_bridge {
                        agent.send(AgentCommand::StopTurn);
                    }
                    self.push_log(format!(
                        "[INTERRUPT] User interrupted J.A.R.V.I.S. (barge-in: {label}) — cancelled active turn & speech."
                    ));
                    tasks.push(self.show_hud_window());
                }
                VoiceEvent::Utterance(text) => {
                    self.hud_last_activity = Instant::now();
                    if self.emergency_stop {
                        self.push_log(format!(
                            "[EMERGENCY STOP] Ignored voice input: \"{text}\""
                        ));
                        continue;
                    }
                    if jarvis_voice::is_sleep_phrase_with_threshold(
                        &text,
                        self.config.voice.wake_word.goodbye_threshold,
                    ) {
                        tasks.push(self.handle_sleep_phrase(&text));
                        continue;
                    }
                    if self.pending_cloud_prompt.is_some()
                        && let Some(allow) = parse_voice_approval(&text)
                    {
                        self.push_log(format!(
                            "[CLOUD GUARD] User {} cloud upload by voice (\"{text}\").",
                            if allow { "ALLOWED" } else { "CANCELLED" }
                        ));
                        let _ = self.update(Message::ConfirmCloudPrompt {
                            allow,
                            remember_session: false,
                        });
                        continue;
                    }
                    if self.pending_ask.is_some()
                        && let Some(allow) = parse_voice_approval(&text)
                    {
                        self.pending_ask = None;
                        self.push_log(format!(
                            "[APPROVAL] User {} action by voice (\"{text}\").",
                            if allow { "ALLOWED" } else { "DENIED" }
                        ));
                        if let Some(agent) = &self.agent_bridge {
                            agent.send(AgentCommand::AnswerAsk(allow));
                        }
                        self.push_transcript("You".to_owned(), text);
                        continue;
                    }
                    tasks.push(self.submit_user_message(text, "voice"));
                }
                VoiceEvent::Speaking(speaking) => {
                    self.hud_last_activity = Instant::now();
                    if !self.emergency_stop && !self.paused {
                        if speaking {
                            if self.hud_visible && self.hud_closing {
                                tasks.push(self.show_hud_window());
                            }
                            self.reactor_phase = ReactorPhase::Speaking;
                            self.hud_status_text = "Speaking...".to_owned();
                        } else if self.reactor_phase == ReactorPhase::Speaking {
                            if self.agent_turn_active || self.hud_active_tool.is_some() {
                                self.reactor_phase = ReactorPhase::Thinking;
                                self.hud_status_text = "Thinking…".to_owned();
                            } else {
                                self.reactor_phase = self.idle_phase();
                                self.hud_status_text = "Say \"Hey Jarvis\"".to_owned();
                            }
                        }
                    }
                }
                VoiceEvent::PartialUtterance(text) => {
                    self.hud_last_activity = Instant::now();
                    if !self.emergency_stop && !self.paused && !text.trim().is_empty() {
                        self.hud_user_text = text;
                        self.hud_caption_updated_at = Some(Instant::now());
                        self.hud_caption_alpha = 1.0;
                        self.maybe_warm_turn1_screenshot();
                    }
                }
                VoiceEvent::Resume => {
                    self.hud_last_activity = Instant::now();
                    if desktop_control::is_paused() {
                        self.resume_paused_actions("hands-free voice resume");
                    }
                }
                VoiceEvent::Listening(listening) => {
                    self.hud_last_activity = Instant::now();
                    if !self.emergency_stop && !self.paused {
                        if listening {
                            self.reactor_phase = ReactorPhase::Listening;
                            self.hud_status_text = "Listening...".to_owned();
                            self.maybe_warm_turn1_screenshot();
                            tasks.push(self.show_hud_window());
                        } else if self.reactor_phase == ReactorPhase::Listening {
                            self.reactor_phase = self.idle_phase();
                            self.hud_status_text = "Say \"Hey Jarvis\"".to_owned();
                        }
                    }
                }
            }
        }
        Task::batch(tasks)
    }

    fn maybe_warm_turn1_screenshot(&self) {
        if !self.emergency_stop
            && !self.paused
            && self.config.desktop.enabled
            && self.config.desktop.auto_screenshot_after_action
        {
            desktop_control::warm_turn1_screenshot_async();
        }
    }

    fn submit_user_message(&mut self, text: String, source: &str) -> Task<Message> {
        self.turn_desktop_action_outcome = None;
        self.turn_action_acknowledged = false;
        if desktop_control::is_paused() && jarvis_voice::is_resume_phrase(&text) {
            self.resume_paused_actions(&format!("voice/typed resume phrase \"{text}\""));
            return Task::none();
        }
        let boundary = self.config.llm.boundary(self.connected_model.as_deref());
        let needs_cloud_guard = self.confirm_cloud_uploads
            && boundary == crate::settings_io::ExecutionBoundary::Cloud
            && !self.cloud_prompt_session_approved;
        if needs_cloud_guard {
            // Only bypass Cloud Guard when a local fast command actually executes cleanly;
            // if it misses (app not found, disabled, blocked), still ask before calling the cloud LLM.
            if let Some((tool_name, reply)) = crate::fast_commands::try_execute_fast_command(
                &text,
                &self.config.desktop,
                &self.config.policy,
                &jarvis_policy::EmergencyStop(std::sync::Arc::new(
                    std::sync::atomic::AtomicBool::new(self.emergency_stop),
                )),
            ) {
                self.push_log(format!("[FAST LOCAL] {tool_name} -> {reply}"));
                self.push_transcript("You", text.clone());
                self.push_transcript("J.A.R.V.I.S.", reply.clone());
                self.hud_user_text = text;
                self.hud_last_activity = Instant::now();
                self.hud_ai_text = reply.clone();
                self.hud_caption_updated_at = Some(Instant::now());
                self.hud_caption_alpha = 1.0;
                if !self.emergency_stop && !self.paused {
                    self.reactor_phase = self.idle_phase();
                }
                save_chat_history(&self.home, &self.transcript);
                if let Some(worker) = &self.voice_worker {
                    worker.send(VoiceCommand::Speak(reply));
                    worker.send(VoiceCommand::TurnFinished {
                        expect_reply: false,
                    });
                }
                return Task::none();
            }
            self.pending_cloud_prompt_is_voice = source == "voice";
            let destination = self
                .config
                .llm
                .boundary_destination(self.connected_model.as_deref());
            let preview: String = text.trim().chars().take(120).collect();
            let has_skills = !self.loaded_skills.is_empty();
            let has_memory = self.config.memory.enabled
                && (self.cached_memory_count > 0 || self.config.memory.auto_learn);
            let context_summary = match (has_skills, has_memory) {
                (true, true) => format!(
                    "Prompt: \"{preview}\" + J.A.R.V.I.S. persona + local skills/ + local memory context"
                ),
                (true, false) => format!(
                    "Prompt: \"{preview}\" + J.A.R.V.I.S. persona + local skills/"
                ),
                (false, true) => format!(
                    "Prompt: \"{preview}\" + J.A.R.V.I.S. persona + local memory context"
                ),
                (false, false) => format!("Prompt: \"{preview}\" + J.A.R.V.I.S. persona"),
            };
            self.push_log(format!(
                "[CLOUD GUARD] Paused {source} prompt for approval -> {destination}: \"{preview}\""
            ));
            self.pending_cloud_prompt = Some((text, destination, context_summary));
            if source == "voice" {
                if let Some(worker) = &self.voice_worker {
                    worker.send(VoiceCommand::PlayChime(jarvis_voice::ChimeKind::Approval));
                    worker.send(VoiceCommand::Speak(
                        "This request goes to the cloud. Say yes to send or no to cancel.".to_owned(),
                    ));
                    worker.send(VoiceCommand::TurnFinished { expect_reply: true });
                }
                return self.show_hud_window();
            }
            return Task::none();
        }
        self.dispatch_user_message(text, source);
        Task::none()
    }

    fn push_transcript(&mut self, role: impl Into<String>, text: String) {
        self.transcript.push((role.into(), text));
        if self.transcript.len() > 200 {
            let excess = self.transcript.len() - 200;
            self.transcript.drain(..excess);
            self.streaming_reply_idx = self
                .streaming_reply_idx
                .and_then(|idx| idx.checked_sub(excess));
        }
    }

    fn dispatch_user_message(&mut self, text: String, source: &str) {
        self.active_turn_id = self.active_turn_id.wrapping_add(1);
        let turn_id = self.active_turn_id;
        self.push_log(format!("[PROMPT ({source})] {text}"));
        self.hud_user_text = text.clone();
        self.hud_ai_text.clear();
        self.hud_caption_updated_at = Some(Instant::now());
        self.hud_caption_alpha = 1.0;
        self.push_transcript("You", text.clone());
        save_chat_history(&self.home, &self.transcript);
        self.streaming_reply_idx = None;
        self.turn_reply_text.clear();
        self.hud_active_tool = None;
        self.hud_active_tool_count = 0;
        self.speech_chunker = SentenceChunker::new(10);
        let denied_pending_ask = self.pending_ask.take().is_some();
        if denied_pending_ask {
            self.push_log("[APPROVAL] Auto-denied pending approval due to new user prompt.");
        }
        if let Some(agent) = &self.agent_bridge {
            if denied_pending_ask {
                agent.send(AgentCommand::AnswerAsk(false));
                agent.send(AgentCommand::StopTurn);
            }
            self.agent_turn_active = true;
            if !self.emergency_stop && !self.paused {
                self.reactor_phase = ReactorPhase::Thinking;
            }
            agent.send(AgentCommand::SendMessage {
                text,
                turn_id,
                is_voice: source == "voice",
            });
        } else {
            self.push_transcript(
                "J.A.R.V.I.S.",
                "Embedded agent is offline. Check Settings & Logs.".to_owned(),
            );
        }
    }

    fn poll_embedding_download(&mut self) {
        let mut finished = false;
        let mut succeeded = false;
        let mut err_msg: Option<String> = None;
        if let Some(handle) = &self.embedding_download {
            if handle.is_finished() {
                finished = true;
            }
            for ev in handle.drain_events() {
                match ev {
                    DownloadEvent::Finished { .. } => {
                        finished = true;
                        succeeded = true;
                    }
                    DownloadEvent::Cancelled => {
                        finished = true;
                    }
                    DownloadEvent::Failed(err) => {
                        finished = true;
                        err_msg = Some(err);
                    }
                    _ => {}
                }
            }
        }
        if finished {
            self.embedding_download = None;
            if succeeded {
                let active = self.memory.reload_embedder();
                self.refresh_memory_cache();
                if active {
                    self.push_log(
                        "[MEMORY] Local ONNX semantic embedding model loaded and active.".to_owned(),
                    );
                    self.status_banner = Some((
                        true,
                        "Semantic memory model ready (hybrid FTS5 + ONNX active).".to_owned(),
                    ));
                } else {
                    self.status_banner = Some((
                        false,
                        "Downloaded semantic model files, but could not initialize ONNX session."
                            .to_owned(),
                    ));
                }
            } else if let Some(err) = err_msg {
                self.push_log(format!("[ERROR] Semantic model download failed: {err}"));
                self.status_banner = Some((false, format!("Semantic model download failed: {err}")));
            }
        }
    }

    fn poll_agent_events(&mut self) -> Task<Message> {
        let events = match &self.agent_bridge {
            Some(agent) => agent.drain_events(),
            None => return Task::none(),
        };
        let mut tasks: Vec<Task<Message>> = Vec::new();
        for event in events {
            match event {
                AgentEvent::Connected(model) => {
                    self.push_log(format!("Connected LLM: {model}"));
                    self.connected_model = Some(model.clone());
                    self.llm_error = None;
                    let provider = self.config.llm.normalized_provider();
                    let api_key = self.config.llm.api_key.clone();
                    if self.config.llm.remember_api_key(&provider, &api_key) {
                        let label = provider_preset(&provider).label;
                        match save_gui_config(&self.home, &self.config) {
                            Ok(_) => {
                                self.push_log(format!("Saved API key for {label}."));
                            }
                            Err(err) => {
                                self.push_log(format!("Failed to save API key for {label}: {err}"));
                            }
                        }
                    }
                    if !self.emergency_stop && !self.paused {
                        self.hud_status_text = truncate_label(&model, 22);
                    }
                }
                AgentEvent::Status(msg) => self.push_log(msg),
                AgentEvent::TextDelta { text: delta, turn_id } => {
                    if turn_id != self.active_turn_id {
                        continue;
                    }
                    if self.turn_reply_text.is_empty() {
                        self.hud_ai_text.clear();
                    }
                    self.turn_reply_text.push_str(&delta);
                    self.hud_ai_text.push_str(&delta);
                    self.hud_caption_updated_at = Some(Instant::now());
                    self.hud_caption_alpha = 1.0;
                    if let Some(idx) = self.streaming_reply_idx
                        && let Some((_, buf)) = self.transcript.get_mut(idx)
                    {
                        buf.push_str(&delta);
                    } else {
                        self.push_transcript("J.A.R.V.I.S.", delta.clone());
                        self.streaming_reply_idx = self.transcript.len().checked_sub(1);
                    }
                    if let Some(worker) = &self.voice_worker {
                        for sentence in self.speech_chunker.push(&delta) {
                            worker.send(VoiceCommand::Speak(sentence));
                        }
                    }
                }
                AgentEvent::ToolStarted {
                    name,
                    args,
                    turn_id,
                } => {
                    if turn_id == self.active_turn_id {
                        self.hud_last_activity = Instant::now();
                        self.hud_active_tool_count = self.hud_active_tool_count.saturating_add(1);
                        self.hud_active_tool = Some(name.clone());
                        if self.hud_visible && self.hud_closing {
                            tasks.push(self.show_hud_window());
                        }
                        if !self.emergency_stop
                            && !self.paused
                            && self.reactor_phase == ReactorPhase::Standby
                        {
                            self.reactor_phase = ReactorPhase::Thinking;
                        }
                        if !self.emergency_stop
                            && !self.paused
                            && let Some(tail) = self.speech_chunker.flush()
                            && let Some(worker) = &self.voice_worker
                        {
                            worker.send(VoiceCommand::Speak(tail));
                            self.turn_action_acknowledged = true;
                        }
                        if !self.turn_action_acknowledged
                            && is_pc_tool(&name)
                            && self.turn_reply_text.trim().is_empty()
                            && !self.emergency_stop
                            && !self.paused
                            && let Some(worker) = &self.voice_worker
                        {
                            self.turn_action_acknowledged = true;
                            let ack = self.wake_greeter.next_action_ack();
                            worker.send(VoiceCommand::Speak(ack.to_owned()));
                            self.hud_ai_text = ack.to_owned();
                            self.hud_caption_updated_at = Some(Instant::now());
                            self.hud_caption_alpha = 1.0;
                        }
                    }
                    if args.is_empty() {
                        self.push_log(format!("[TOOL CALL] {name}"));
                    } else {
                        self.push_log(format!("[TOOL CALL] {name} {args}"));
                    }
                }
                AgentEvent::ToolFinished {
                    name,
                    ok,
                    summary,
                    turn_id,
                    was_started,
                } => {
                    if turn_id == self.active_turn_id {
                        if was_started {
                            self.hud_active_tool_count =
                                self.hud_active_tool_count.saturating_sub(1);
                            if self.hud_active_tool_count == 0 {
                                self.hud_active_tool = None;
                            }
                        }
                        if is_desktop_action_tool(&name) {
                            self.turn_desktop_action_outcome =
                                Some((name.clone(), ok, summary.clone()));
                        }
                    }
                    let tag = if ok { "TOOL OK" } else { "TOOL BLOCKED/ERR" };
                    self.push_log(format!("[{tag}] {name} -> {summary}"));
                    if self.active_tab == Tab::Desktop {
                        self.audit_entries = desktop_control::recent_desktop_audit(20);
                    }
                }
                AgentEvent::TurnFinished { turn_id } => {
                    if turn_id != self.active_turn_id {
                        continue;
                    }
                    self.hud_active_tool = None;
                    self.hud_active_tool_count = 0;
                    self.agent_turn_active = false;
                    let desktop_outcome = self.turn_desktop_action_outcome.take();
                    self.turn_action_acknowledged = false;
                    let reply_trimmed = self.turn_reply_text.trim();
                    let had_reply = !reply_trimmed.is_empty();
                    if had_reply {
                        let preview: String = reply_trimmed.chars().take(240).collect();
                        self.push_log(format!("[BOT] {preview}"));
                    }
                    let expect_reply = reply_expects_follow_up(&self.turn_reply_text);
                    self.turn_reply_text.clear();
                    self.streaming_reply_idx = None;
                    let mut queued_tail = false;
                    if let Some(tail) = self.speech_chunker.flush()
                        && let Some(worker) = &self.voice_worker
                    {
                        worker.send(VoiceCommand::Speak(tail));
                        queued_tail = true;
                    }
                    if !had_reply
                        && !queued_tail
                        && let Some((tool, ok, summary)) = desktop_outcome
                    {
                        let confirmation = format_desktop_confirmation(&tool, ok, &summary);
                        self.push_log(format!("[BOT] {confirmation}"));
                        self.push_transcript("J.A.R.V.I.S.", confirmation.clone());
                        self.hud_ai_text = confirmation.clone();
                        self.hud_caption_updated_at = Some(Instant::now());
                        self.hud_caption_alpha = 1.0;
                        if let Some(worker) = &self.voice_worker {
                            worker.send(VoiceCommand::Speak(confirmation));
                            queued_tail = true;
                        }
                    }
                    save_chat_history(&self.home, &self.transcript);
                    if (self.hud_visible || expect_reply)
                        && let Some(worker) = &self.voice_worker
                    {
                        worker.send(VoiceCommand::TurnFinished { expect_reply });
                    }
                    let still_speaking = queued_tail
                        || self
                            .voice_worker
                            .as_ref()
                            .is_some_and(VoiceHandle::is_speaking);
                    if !self.emergency_stop && !self.paused && !still_speaking {
                        self.reactor_phase = self.idle_phase();
                    }
                }
                AgentEvent::MemoryChanged => {
                    self.refresh_memory_cache();
                }
                AgentEvent::AskPrompt { title, body } => {
                    self.push_log(format!("[APPROVAL REQUESTED] {title}: {body}"));
                    self.pending_ask = Some((title.clone(), body));
                    tasks.push(self.show_hud_window());
                    if let Some(worker) = &self.voice_worker {
                        worker.send(VoiceCommand::PlayChime(jarvis_voice::ChimeKind::Approval));
                        worker.send(VoiceCommand::Speak(format!(
                            "{title}. Say yes to allow or no to deny."
                        )));
                        worker.send(VoiceCommand::TurnFinished {
                            expect_reply: true,
                        });
                    }
                }
                AgentEvent::AskCleared => {
                    self.pending_ask = None;
                }
                AgentEvent::MemoryLearned(text) => {
                    self.refresh_memory_cache();
                    self.push_log(format!("[MEMORY] Learned: {text}"));
                }
                AgentEvent::BackgroundTaskFinished {
                    id,
                    title,
                    ok,
                    summary,
                } => {
                    let status = if ok { "DONE" } else { "FAILED" };
                    self.push_log(format!("[TASK #{id} {status}] {title} -> {summary}"));
                    let spoken = if ok {
                        format!("Sir, your background task '{title}' is complete.")
                    } else {
                        format!("Sir, your background task '{title}' failed.")
                    };
                    self.push_transcript(
                        "J.A.R.V.I.S.",
                        format!("Task #{id} ({title}): {summary}"),
                    );
                    save_chat_history(&self.home, &self.transcript);
                    self.hud_ai_text = spoken.clone();
                    self.hud_caption_updated_at = Some(Instant::now());
                    self.hud_caption_alpha = 1.0;
                    self.status_banner = Some((ok, format!("Task #{id} ({title}): {summary}")));
                    tasks.push(self.show_hud_window());
                    if let Some(worker) = &self.voice_worker {
                        worker.send(VoiceCommand::Speak(spoken));
                    }
                }
                AgentEvent::Error(err) => {
                    self.push_log(format!("AGENT ERROR: {err}"));
                    self.llm_error = Some(err.clone());
                    self.hud_active_tool = None;
                    self.hud_active_tool_count = 0;
                    self.agent_turn_active = false;
                    self.turn_desktop_action_outcome = None;
                    self.turn_action_acknowledged = false;
                    self.streaming_reply_idx = None;
                    self.turn_reply_text.clear();
                    self.hud_ai_text = err.clone();
                    self.hud_caption_updated_at = Some(Instant::now());
                    self.hud_caption_alpha = 1.0;
                    if !self.emergency_stop && !self.paused {
                        self.reactor_phase = ReactorPhase::Error;
                        self.hud_status_text = truncate_label(&err, 22);
                    }
                    self.status_banner = Some((false, err));
                }
            }
        }
        Task::batch(tasks)
    }

    fn view_safety_presets(&self) -> Element<'_, Message> {
        use crate::settings_io::SafetyPreset;

        let active = SafetyPreset::detect(
            self.config.policy.allow_risky_actions,
            self.confirm_cloud_uploads,
        );
        let mut btn_row = row![].spacing(8).align_y(Alignment::Center);
        for &preset in SafetyPreset::ALL {
            let is_active = active == Some(preset);
            btn_row = btn_row.push(
                button(text(preset.label()).size(12))
                    .on_press(Message::ApplySafetyPreset(preset))
                    .padding([6, 12])
                    .style(pill_tab_button(is_active)),
            );
        }
        let desc = match active {
            Some(preset) => preset.description(),
            None => "Custom mix of safety settings — pick a preset above to apply.",
        };
        column![
            text("Safety Preset").size(12).color(TEXT_MUTED),
            btn_row,
            text(desc).size(11).color(TEXT_MUTED),
        ]
        .spacing(6)
        .into()
    }

    fn refresh_memory_cache(&mut self) {
        let (entries, semantic_active) = self.memory.snapshot_ui_state();
        self.cached_memory_count = entries.len();
        self.cached_memory_entries = entries;
        self.cached_memory_semantic_active = semantic_active;
    }

    fn push_log(&mut self, msg: impl Into<String>) {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let h = (secs / 3600) % 24;
        let m = (secs / 60) % 60;
        let s = secs % 60;
        let line = format!("[{h:02}:{m:02}:{s:02}] {}", msg.into());
        self.logs.push_back(line.clone());
        while self.logs.len() > 500 {
            self.logs.pop_front();
        }
        let log_dir = self.home.logs_dir();
        let _ = std::fs::create_dir_all(&log_dir);
        let log_path = log_dir.join("jarvis_activity.log");
        if std::fs::metadata(&log_path).is_ok_and(|m| m.len() > 2 * 1024 * 1024) {
            let rotated = log_dir.join("jarvis_activity.log.old");
            let _ = std::fs::remove_file(&rotated);
            let _ = std::fs::rename(&log_path, &rotated);
        }
        use std::io::Write as _;
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
        {
            let _ = writeln!(file, "{line}");
        }
    }
}

fn stat_chip<'a>(
    label: &'static str,
    value: impl iced::widget::text::IntoFragment<'a>,
    accent: iced::Color,
) -> Element<'a, Message> {
    row![
        text(label).size(12).color(TEXT_MUTED).width(105),
        text(value)
            .size(12)
            .wrapping(text::Wrapping::WordOrGlyph)
            .color(accent)
            .width(Length::Fill),
    ]
    .align_y(Alignment::Center)
    .width(Length::Fill)
    .into()
}

fn open_control_window() -> (window::Id, Task<window::Id>) {
    window::open(window::Settings {
        size: Size::new(1180.0, 760.0),
        min_size: Some(Size::new(920.0, 620.0)),
        exit_on_close_request: false,
        ..window::Settings::default()
    })
}

fn open_hud_window(home: &PortableHome, visible: bool) -> (window::Id, Task<window::Id>) {
    let saved = load_hud_placement(home);
    let position = saved.point().map_or(Position::Centered, Position::Specific);
    window::open(hud_window_settings(position, visible))
}

fn truncate_label(input: &str, max_chars: usize) -> String {
    let trimmed = input.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_owned();
    }
    let mut out: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}
