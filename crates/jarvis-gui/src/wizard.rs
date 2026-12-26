//! 5-step guided Setup Wizard for configuring J.A.R.V.I.S. on Rig.

use iced::widget::{
    Space, button, checkbox, column, container, pick_list, progress_bar, row, scrollable, slider,
    text, text_input,
};
use iced::{Alignment, Element, Length};
use jarvis_desktop::CursorMode;
use jarvis_voice::SttComputeDevice;

use crate::app::Message;
use crate::settings_io::{
    JarvisGuiConfig, LLM_PROVIDERS, ModelHealth, detected_provider_env_keys, provider_preset,
};
use crate::theme::{
    AMBER, CYAN_CORE, GREEN_OK, RED_DANGER, TEXT_MUTED, TEXT_PRIMARY, badge_style, card_style,
    danger_button, elevated_style, ghost_button, primary_button, progress_bar_style,
};

/// Ordered steps in the first-run Setup Wizard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WizardStep {
    Welcome,
    Models,
    AudioVoice,
    SafetyDesktop,
    Finish,
}

impl WizardStep {
    /// All steps in order.
    pub const ALL: &[Self] = &[
        Self::Welcome,
        Self::Models,
        Self::AudioVoice,
        Self::SafetyDesktop,
        Self::Finish,
    ];

    /// Zero-based step index.
    pub fn index(self) -> usize {
        match self {
            Self::Welcome => 0,
            Self::Models => 1,
            Self::AudioVoice => 2,
            Self::SafetyDesktop => 3,
            Self::Finish => 4,
        }
    }

    /// Total number of steps.
    pub fn total() -> usize {
        Self::ALL.len()
    }

    /// Short display title for the stepper bar.
    pub fn title(self) -> &'static str {
        match self {
            Self::Welcome => "1. Welcome",
            Self::Models => "2. Models",
            Self::AudioVoice => "3. Voice & Audio",
            Self::SafetyDesktop => "4. PC & Safety",
            Self::Finish => "5. Save & Launch",
        }
    }

    /// Next step, clamped to `Finish`.
    pub fn next(self) -> Self {
        match self {
            Self::Welcome => Self::Models,
            Self::Models => Self::AudioVoice,
            Self::AudioVoice => Self::SafetyDesktop,
            Self::SafetyDesktop => Self::Finish,
            Self::Finish => Self::Finish,
        }
    }

    /// Previous step, clamped to `Welcome`.
    pub fn prev(self) -> Self {
        match self {
            Self::Welcome => Self::Welcome,
            Self::Models => Self::Welcome,
            Self::AudioVoice => Self::Models,
            Self::SafetyDesktop => Self::AudioVoice,
            Self::Finish => Self::SafetyDesktop,
        }
    }
}

/// Available TTS voice options shown in pick lists.
pub const TTS_VOICES: &[&str] = &[
    "jarvis_piper_high",
    "bm_daniel",
    "bm_george",
];

/// Supported Whisper STT models downloadable from Hugging Face.
pub const WHISPER_MODELS: &[&str] = &[
    "distil-whisper/distil-medium.en",
    "openai/whisper-small.en",
    "distil-whisper/distil-small.en",
    "openai/whisper-base.en",
    "openai/whisper-tiny.en",
];

/// Display labels for [`WHISPER_MODELS`], highlighting the recommended default.
pub const WHISPER_MODEL_LABELS: &[&str] = &[
    "distil-whisper/distil-medium.en (Recommended)",
    "openai/whisper-small.en",
    "distil-whisper/distil-small.en",
    "openai/whisper-base.en",
    "openai/whisper-tiny.en",
];

/// Maps a Hugging Face Whisper repo ID to its UI display label.
pub fn whisper_model_label(repo_id: &str) -> &str {
    match repo_id {
        "distil-whisper/distil-medium.en" => "distil-whisper/distil-medium.en (Recommended)",
        other => other,
    }
}

/// Maps a UI display label back to its canonical Hugging Face Whisper repo ID.
pub fn parse_whisper_model(label: &str) -> &str {
    label
        .strip_suffix(" (Recommended)")
        .unwrap_or(label)
        .trim()
}

/// Cursor mode options shown in pick lists.
pub const CURSOR_MODES: &[&str] = &[
    "Use my cursor",
    "Separate AI cursor (restore mine)",
];

pub fn cursor_mode_label(mode: CursorMode) -> &'static str {
    match mode {
        CursorMode::Shared => "Use my cursor",
        CursorMode::Separate => "Separate AI cursor (restore mine)",
    }
}

pub fn parse_cursor_mode(label: &str) -> CursorMode {
    match label {
        "Separate AI cursor (restore mine)" => CursorMode::Separate,
        _ => CursorMode::Shared,
    }
}

/// Read-only view of an active or idle model download/bundle transfer.
#[derive(Debug, Clone)]
pub struct ModelTransferView<'a> {
    pub active: bool,
    pub mode_label: &'a str,
    pub completed_files: usize,
    pub total_files: usize,
    pub current_file: &'a str,
    pub file_downloaded: u64,
    pub file_total: Option<u64>,
    pub include_kokoro: bool,
    pub missing_count: usize,
}

/// Compute device labels matching [`SttComputeDevice`].
pub const COMPUTE_DEVICES: &[&str] = &[
    "Auto (CPU INT8 / GPU)",
    "GPU (DirectML, FP32/FP16)",
    "CPU",
];

pub fn compute_device_label(dev: SttComputeDevice) -> &'static str {
    match dev {
        SttComputeDevice::Auto => "Auto (CPU INT8 / GPU)",
        SttComputeDevice::Gpu => "GPU (DirectML, FP32/FP16)",
        SttComputeDevice::Cpu => "CPU",
    }
}

pub fn parse_compute_device(label: &str) -> SttComputeDevice {
    match label {
        "GPU (DirectML)" | "GPU (DirectML, FP32/FP16)" => SttComputeDevice::Gpu,
        "CPU" => SttComputeDevice::Cpu,
        _ => SttComputeDevice::Auto,
    }
}

/// Read-only view of LLM provider connection fields shown in Wizard Step 1.
#[derive(Debug, Clone)]
pub struct LlmWizardView<'a> {
    pub provider: &'a str,
    pub model: &'a str,
    pub api_key: &'a str,
    pub show_api_key: bool,
    pub connected_model: Option<&'a str>,
    pub error: Option<&'a str>,
    pub fetched_models: &'a [String],
    pub fetching_models: bool,
    pub boundary: crate::settings_io::ExecutionBoundary,
}

/// Renders the complete Setup Wizard view.
#[allow(clippy::too_many_arguments)]
pub fn view_wizard<'a>(
    step: WizardStep,
    config: &'a JarvisGuiConfig,
    health: &'a ModelHealth,
    models_dir_text: &'a str,
    transfer: ModelTransferView<'a>,
    llm: LlmWizardView<'a>,
    input_devices: &'a [String],
    output_devices: &'a [String],
    app_allowlist_text: &'a str,
    app_denylist_text: &'a str,
) -> Element<'a, Message> {
    let mut stepper = row![].spacing(8).align_y(Alignment::Center);
    for &s in WizardStep::ALL {
        let active = s == step;
        let done = s.index() < step.index();
        let accent = if active {
            CYAN_CORE
        } else if done {
            GREEN_OK
        } else {
            TEXT_MUTED
        };
        let pill = container(text(s.title()).size(13).color(accent))
            .padding([6, 12])
            .style(badge_style(accent));
        stepper = stepper.push(
            button(pill)
                .on_press(Message::WizardGoTo(s))
                .style(|_theme, _status| button::Style::default())
                .padding(0),
        );
    }

    let body: Element<'a, Message> = match step {
        WizardStep::Welcome => view_welcome(config, health, llm),
        WizardStep::Models => view_models(config, health, models_dir_text, transfer),
        WizardStep::AudioVoice => view_audio_voice(config, input_devices, output_devices),
        WizardStep::SafetyDesktop => {
            view_safety_desktop(config, app_allowlist_text, app_denylist_text)
        }
        WizardStep::Finish => view_finish(config, health),
    };

    let nav_left: Element<'a, Message> = if step == WizardStep::Welcome {
        Space::new().width(Length::Shrink).into()
    } else {
        button(text("< Back").size(14))
            .on_press(Message::WizardPrev)
            .padding([10, 18])
            .style(ghost_button)
            .into()
    };

    let nav_right: Element<'a, Message> = if step == WizardStep::Finish {
        button(text("Save Settings & Open Dashboard").size(14))
            .on_press(Message::FinishWizard)
            .padding([10, 22])
            .style(primary_button)
            .into()
    } else {
        button(text("Next >").size(14))
            .on_press(Message::WizardNext)
            .padding([10, 22])
            .style(primary_button)
            .into()
    };

    let footer = row![
        nav_left,
        Space::new().width(Length::Fill),
        text(format!("Step {} of {}", step.index() + 1, WizardStep::total()))
            .size(12)
            .color(TEXT_MUTED),
        Space::new().width(16),
        nav_right,
    ]
    .align_y(Alignment::Center);

    column![
        stepper,
        scrollable(
            container(body)
                .width(Length::Fill)
                .padding(24)
                .style(card_style)
        )
        .height(Length::Fill),
        footer,
    ]
    .spacing(16)
    .into()
}

fn view_welcome<'a>(
    config: &'a JarvisGuiConfig,
    health: &'a ModelHealth,
    llm: LlmWizardView<'a>,
) -> Element<'a, Message> {
    let env_keys = detected_provider_env_keys();
    let mut key_rows = column![].spacing(6);
    for (name, present) in env_keys {
        let color = if present { GREEN_OK } else { TEXT_MUTED };
        let status = if present { "DETECTED" } else { "NOT SET" };
        key_rows = key_rows.push(
            row![
                text(name).size(12).color(TEXT_PRIMARY).width(Length::Fill),
                container(text(status).size(10).color(color))
                    .padding([2, 8])
                    .style(badge_style(color)),
            ]
            .align_y(Alignment::Center),
        );
    }

    let models_badge_color = if health.all_required_present() {
        GREEN_OK
    } else {
        AMBER
    };
    let models_label = if health.all_required_present() {
        "ALL LOCAL MODELS READY"
    } else {
        "SOME MODELS MISSING"
    };

    let provider_labels: Vec<&'static str> = LLM_PROVIDERS.iter().map(|p| p.label).collect();
    let preset = provider_preset(llm.provider);
    let llm_badge_color = if llm.connected_model.is_some() {
        GREEN_OK
    } else {
        AMBER
    };
    let llm_badge_text = match llm.connected_model {
        Some(m) => format!("CONNECTED: {m}"),
        None => "NOT CONNECTED".to_owned(),
    };
    let model_placeholder = if preset.default_model.is_empty() {
        "e.g. openai/gpt-4o or gemini/gemini-2.5-flash"
    } else {
        preset.default_model
    };
    let key_placeholder = if preset.env_var.is_empty() {
        "Optional API key override..."
    } else {
        "Paste API key (or leave blank to use env var)"
    };

    let auth_row: Element<'_, Message> = if preset.id == "agy" {
        row![
            text("Uses your signed-in Antigravity CLI subscription (`agy login`) — no API key needed.")
                .size(12)
                .color(TEXT_MUTED)
                .width(Length::Fill),
            button(text("Connect Now").size(12))
                .on_press(Message::ConnectLlmProvider)
                .padding([8, 14])
                .style(primary_button),
        ]
        .spacing(8)
        .align_y(Alignment::Center)
        .into()
    } else {
        row![
            text_input(key_placeholder, llm.api_key)
                .on_input(Message::LlmApiKeyChanged)
                .secure(!llm.show_api_key)
                .padding(8)
                .width(Length::Fill),
            button(text(if llm.show_api_key { "Hide" } else { "Show" }).size(12))
                .on_press(Message::ToggleShowApiKey)
                .padding([8, 12])
                .style(ghost_button),
            button(text("Connect Now").size(12))
                .on_press(Message::ConnectLlmProvider)
                .padding([8, 14])
                .style(primary_button),
        ]
        .spacing(8)
        .align_y(Alignment::Center)
        .into()
    };

    let (boundary_label, boundary_color) = match llm.boundary {
        crate::settings_io::ExecutionBoundary::Local => ("LOCAL ONLY", GREEN_OK),
        crate::settings_io::ExecutionBoundary::Cloud => ("CLOUD", AMBER),
    };

    let mut llm_card = column![
        row![
            text("Connect LLM Provider").size(14).color(CYAN_CORE),
            Space::new().width(Length::Fill),
            container(text(boundary_label).size(10).color(boundary_color))
                .padding([3, 8])
                .style(badge_style(boundary_color)),
            container(text(llm_badge_text).size(10).color(llm_badge_color))
                .padding([3, 8])
                .style(badge_style(llm_badge_color)),
        ]
        .spacing(8)
        .align_y(Alignment::Center),
        row![
            column![
                text("Provider").size(11).color(TEXT_MUTED),
                pick_list(provider_labels, Some(preset.label), |label| {
                    Message::LlmProviderSelected(provider_preset(label).id.to_owned())
                })
                .width(Length::Fill),
            ]
            .spacing(4)
            .width(Length::Fill),
            column![
                text("Model").size(11).color(TEXT_MUTED),
                row![
                    text_input(model_placeholder, llm.model)
                        .on_input(Message::LlmModelChanged)
                        .padding(8)
                        .width(Length::Fill),
                    button(
                        text(if llm.fetching_models {
                            "Fetching..."
                        } else {
                            "Fetch"
                        })
                        .size(12)
                    )
                    .on_press(Message::FetchModels)
                    .padding([8, 12])
                    .style(ghost_button),
                ]
                .spacing(6)
                .align_y(Alignment::Center),
            ]
            .spacing(4)
            .width(Length::Fill),
        ]
        .spacing(12),
        auth_row,
    ]
    .spacing(10);

    if !llm.fetched_models.is_empty() {
        let selected = llm
            .fetched_models
            .iter()
            .find(|m| m.as_str() == llm.model.trim())
            .cloned();
        llm_card = llm_card.push(
            pick_list(llm.fetched_models, selected, Message::LlmModelChanged)
                .placeholder(format!("Pick from {} fetched model(s)...", llm.fetched_models.len()))
                .width(Length::Fill),
        );
    }

    if let Some(err) = llm.error {
        llm_card = llm_card.push(text(err).size(11).color(RED_DANGER));
    }

    column![
        text("Welcome to J.A.R.V.I.S. Control Center")
            .size(24)
            .color(CYAN_CORE),
        text("This guided wizard configures your LLM provider, local voice models, audio devices, Windows PC control, and safety gates directly in your portable settings.toml.")
            .size(14)
            .color(TEXT_MUTED),
        container(llm_card)
            .padding(14)
            .width(Length::Fill)
            .style(elevated_style),
        container(
            column![
                row![
                    text("PORTABLE HOME").size(12).color(TEXT_MUTED),
                    Space::new().width(12),
                    text(config.home_root.display().to_string())
                        .size(13)
                        .color(TEXT_PRIMARY),
                ],
                row![
                    text("Local Models").size(12).color(TEXT_MUTED),
                    Space::new().width(12),
                    container(text(models_label).size(11).color(models_badge_color))
                        .padding([3, 8])
                        .style(badge_style(models_badge_color)),
                ]
                .align_y(Alignment::Center),
            ]
            .spacing(10)
        )
        .padding(14)
        .width(Length::Fill)
        .style(elevated_style),
        text("Detected Environment Keys")
            .size(13)
            .color(TEXT_PRIMARY),
        container(key_rows)
            .padding(12)
            .width(Length::Fill)
            .style(elevated_style),
        text("Tip: You can change providers, keys, or custom base URLs anytime in Settings -> LLM Provider.")
            .size(12)
            .color(TEXT_MUTED),
    ]
    .spacing(14)
    .into()
}

fn view_models<'a>(
    config: &'a JarvisGuiConfig,
    health: &'a ModelHealth,
    models_dir_text: &'a str,
    transfer: ModelTransferView<'a>,
) -> Element<'a, Message> {
    let mut rows = column![].spacing(8);
    for check in &health.checks {
        let color = if check.present { GREEN_OK } else { RED_DANGER };
        let status = if check.present { "OK" } else { "MISSING" };
        rows = rows.push(
            container(
                row![
                    container(text(status).size(11).color(color))
                        .padding([3, 8])
                        .style(badge_style(color)),
                    Space::new().width(12),
                    column![
                        text(check.name).size(13).color(TEXT_PRIMARY),
                        text(&check.detail).size(11).color(TEXT_MUTED),
                    ]
                    .spacing(2),
                ]
                .align_y(Alignment::Center),
            )
            .padding(10)
            .width(Length::Fill)
            .style(elevated_style),
        );
    }

    let selected_whisper = config.voice.stt.repo_id.as_str();

    let action_bar: Element<'a, Message> = if transfer.active {
        row![
            text(format!("{} in progress...", transfer.mode_label))
                .size(13)
                .color(CYAN_CORE),
            Space::new().width(Length::Fill),
            button(text("Cancel").size(13))
                .on_press(Message::CancelModelDownload)
                .padding([10, 18])
                .style(danger_button),
        ]
        .spacing(10)
        .align_y(Alignment::Center)
        .into()
    } else {
        let download_btn: Element<'a, Message> = if transfer.missing_count == 0 {
            button(text("All Voice Models Ready").size(13))
                .padding([10, 18])
                .style(ghost_button)
                .into()
        } else {
            button(
                text(format!(
                    "Download Missing Models ({})",
                    transfer.missing_count
                ))
                .size(13),
            )
            .on_press(Message::DownloadMissingModels)
            .padding([10, 18])
            .style(primary_button)
            .into()
        };
        row![
            download_btn,
            button(text("Bundle from Folder...").size(13))
                .on_press(Message::BundleModelsFromFolder)
                .padding([10, 14])
                .style(ghost_button),
            button(text("Re-scan").size(13))
                .on_press(Message::RescanModels)
                .padding([10, 14])
                .style(ghost_button),
        ]
        .spacing(10)
        .align_y(Alignment::Center)
        .into()
    };

    let mut content = column![
        text("Local Voice & Wake-Word Models")
            .size(20)
            .color(CYAN_CORE),
        text("Download all required openWakeWord, Silero VAD, Whisper ONNX, and Piper/Kokoro TTS models directly into your portable models/ folder, or bundle them from an existing local folder.")
            .size(13)
            .color(TEXT_MUTED),
        row![
            column![
                text("Whisper STT Model").size(12).color(TEXT_MUTED),
                if transfer.active {
                    Element::from(
                        container(text(whisper_model_label(selected_whisper)).size(13).color(TEXT_MUTED))
                            .padding([8, 12])
                            .width(Length::Fill)
                            .style(elevated_style),
                    )
                } else {
                    pick_list(
                        WHISPER_MODEL_LABELS,
                        Some(whisper_model_label(selected_whisper)),
                        |label| Message::WhisperModelSelected(parse_whisper_model(label).to_owned()),
                    )
                    .width(Length::Fill)
                    .into()
                },
            ]
            .spacing(6)
            .width(Length::Fill),
            Space::new().width(16),
            container(
                if transfer.active {
                    checkbox(transfer.include_kokoro)
                        .label("Include Kokoro British TTS fallback (~95 MB)")
                } else {
                    checkbox(transfer.include_kokoro)
                        .label("Include Kokoro British TTS fallback (~95 MB)")
                        .on_toggle(Message::IncludeKokoroToggled)
                },
            )
            .padding([18, 0]),
        ]
        .align_y(Alignment::Center),
        action_bar,
    ]
    .spacing(14);

    if transfer.active {
        let total_files = transfer.total_files.max(1);
        let file_frac = match transfer.file_total {
            Some(total) if total > 0 => (transfer.file_downloaded as f32 / total as f32).clamp(0.0, 1.0),
            _ => 0.0,
        };
        let overall_frac = ((transfer.completed_files as f32 + file_frac) / total_files as f32)
            .clamp(0.0, 1.0);
        let dl_mb = transfer.file_downloaded as f64 / (1024.0 * 1024.0);
        let size_label = match transfer.file_total {
            Some(total) if total > 0 => {
                let total_mb = total as f64 / (1024.0 * 1024.0);
                let pct = (file_frac * 100.0).round() as u32;
                format!("{dl_mb:.1} / {total_mb:.1} MB ({pct}%)")
            }
            _ => format!("{dl_mb:.1} MB"),
        };
        content = content.push(
            container(
                column![
                    row![
                        text(format!(
                            "File {} of {} — {}",
                            (transfer.completed_files + 1).min(total_files),
                            total_files,
                            transfer.current_file
                        ))
                        .size(12)
                        .color(TEXT_PRIMARY)
                        .width(Length::Fill),
                        text(size_label).size(12).color(CYAN_CORE),
                    ]
                    .align_y(Alignment::Center),
                    progress_bar(0.0..=1.0, overall_frac).style(progress_bar_style),
                ]
                .spacing(8),
            )
            .padding(14)
            .width(Length::Fill)
            .style(elevated_style),
        );
    }

    content = content
        .push(
            row![
                text_input("Path to models directory...", models_dir_text)
                    .on_input(Message::ModelsDirChanged)
                    .padding(10)
                    .width(Length::Fill),
                button(text("Browse...").size(13))
                    .on_press(Message::BrowseModelsDir)
                    .padding([10, 14])
                    .style(ghost_button),
            ]
            .spacing(10)
            .align_y(Alignment::Center),
        )
        .push(rows);

    content.into()
}

fn view_audio_voice<'a>(
    config: &'a JarvisGuiConfig,
    input_devices: &'a [String],
    output_devices: &'a [String],
) -> Element<'a, Message> {
    let mut in_opts = vec!["System Default".to_owned()];
    in_opts.extend(input_devices.iter().cloned());
    let selected_in = config
        .voice
        .audio
        .input_device
        .clone()
        .unwrap_or_else(|| "System Default".to_owned());

    let mut out_opts = vec!["System Default".to_owned()];
    out_opts.extend(output_devices.iter().cloned());
    let selected_out = config
        .voice
        .audio
        .output_device
        .clone()
        .unwrap_or_else(|| "System Default".to_owned());

    let selected_dev = compute_device_label(config.voice.stt.compute_device);
    let selected_voice = config.voice.tts.voice.as_str();

    column![
        text("Audio, Wake Word & Speech").size(20).color(CYAN_CORE),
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
        container(
            column![
                checkbox(config.voice.wake_word.enabled)
                    .label("Enable openWakeWord ('Hey Jarvis' / 'Jarvis')")
                    .on_toggle(Message::WakeWordEnabledToggled),
                row![
                    text(format!(
                        "Hey Jarvis Threshold: {:.2}",
                        config.voice.wake_word.threshold
                    ))
                    .size(13)
                    .width(230),
                    slider(
                        0.10..=0.95,
                        config.voice.wake_word.threshold,
                        Message::WakeThresholdChanged,
                    )
                    .step(0.01_f32),
                ]
                .spacing(12)
                .align_y(Alignment::Center),
                row![
                    text(format!(
                        "Jarvis Alias Threshold: {:.2}",
                        config.voice.wake_word.jarvis_alias_threshold
                    ))
                    .size(13)
                    .width(230),
                    slider(
                        0.10..=0.95,
                        config.voice.wake_word.jarvis_alias_threshold,
                        Message::AliasThresholdChanged,
                    )
                    .step(0.01_f32),
                ]
                .spacing(12)
                .align_y(Alignment::Center),
                row![
                    text(format!(
                        "Goodbye Sensitivity: {:.2}",
                        config.voice.wake_word.goodbye_threshold
                    ))
                    .size(13)
                    .width(230),
                    slider(
                        0.45..=0.95,
                        config.voice.wake_word.goodbye_threshold,
                        Message::GoodbyeThresholdChanged,
                    )
                    .step(0.01_f32),
                ]
                .spacing(12)
                .align_y(Alignment::Center),
            ]
            .spacing(10)
        )
        .padding(14)
        .width(Length::Fill)
        .style(elevated_style),
        row![
            column![
                text("Whisper Compute Device").size(12).color(TEXT_MUTED),
                pick_list(
                    COMPUTE_DEVICES,
                    Some(selected_dev),
                    |label| Message::ComputeDeviceSelected(parse_compute_device(label)),
                )
                .width(Length::Fill),
            ]
            .spacing(6)
            .width(Length::Fill),
            column![
                text("TTS Voice (Piper / Kokoro)").size(12).color(TEXT_MUTED),
                pick_list(TTS_VOICES, Some(selected_voice), |v| {
                    Message::TtsVoiceSelected(v.to_owned())
                })
                .width(Length::Fill),
            ]
            .spacing(6)
            .width(Length::Fill),
        ]
        .spacing(16),
        row![
            text(format!("TTS Speed: {:.2}x", config.voice.tts.speed))
                .size(13)
                .width(150),
            slider(0.70..=1.50, config.voice.tts.speed, Message::TtsSpeedChanged).step(0.05_f32),
            Space::new().width(16),
            text(format!("Volume: {:.0}%", config.voice.tts.volume * 100.0))
                .size(13)
                .width(120),
            slider(0.10..=1.40, config.voice.tts.volume, Message::TtsVolumeChanged).step(0.05_f32),
        ]
        .spacing(10)
        .align_y(Alignment::Center),
        row![
            checkbox(config.voice.stt.low_latency)
                .label("Low-latency VAD tail")
                .on_toggle(Message::LowLatencyToggled),
            Space::new().width(Length::Fill),
            button(text("Test Voice").size(13))
                .on_press(Message::TestVoice)
                .padding([8, 16])
                .style(primary_button),
        ]
        .align_y(Alignment::Center),
    ]
    .spacing(14)
    .into()
}

fn view_safety_desktop<'a>(
    config: &'a JarvisGuiConfig,
    app_allowlist_text: &'a str,
    app_denylist_text: &'a str,
) -> Element<'a, Message> {
    column![
        text("Windows PC Control & Safety Policy")
            .size(20)
            .color(CYAN_CORE),
        checkbox(config.desktop.enabled)
            .label("Enable native Windows PC control (24 tools: windows, UIA, input, capture_screen)")
            .on_toggle(Message::DesktopEnabledToggled),
        column![
            text("AI Cursor Mode").size(12).color(TEXT_MUTED),
            pick_list(
                CURSOR_MODES,
                Some(cursor_mode_label(config.desktop.cursor_mode)),
                |label| Message::CursorModeSelected(parse_cursor_mode(label)),
            )
            .width(Length::Fill),
            text("Separate mode displays a cyan AI cursor indicator and restores your real mouse pointer after each click, drag, or scroll.")
                .size(11)
                .color(TEXT_MUTED),
        ]
        .spacing(6),
        checkbox(config.persona.voice_concise)
            .label("Use concise spoken-first J.A.R.V.I.S. persona in voice mode")
            .on_toggle(Message::VoiceConciseToggled),
        container(
            column![
                checkbox(config.policy.allow_risky_actions)
                    .label("Allow risky actions without verbal confirmation (close_window, shell, delete)")
                    .on_toggle(Message::AllowRiskyToggled),
                text("Recommended: leave unchecked so J.A.R.V.I.S. asks 'Say yes to allow or no to deny' before risky operations.")
                    .size(12)
                    .color(AMBER),
            ]
            .spacing(8)
        )
        .padding(14)
        .width(Length::Fill)
        .style(elevated_style),
        row![
            text(format!(
                "Screenshot Max Width: {} px",
                config.desktop.screenshot_max_width
            ))
            .size(13)
            .width(240),
            slider(
                640.0..=1920.0,
                config.desktop.screenshot_max_width as f32,
                Message::ScreenshotWidthChanged,
            )
            .step(64.0_f32),
        ]
        .spacing(12)
        .align_y(Alignment::Center),
        column![
            text("App Allowlist (comma-separated, empty = allow all)")
                .size(12)
                .color(TEXT_MUTED),
            text_input("e.g. notepad, code, chrome", app_allowlist_text)
                .on_input(Message::AppAllowlistChanged)
                .padding(10),
        ]
        .spacing(6),
        column![
            text("App Denylist (comma-separated, always blocked)")
                .size(12)
                .color(TEXT_MUTED),
            text_input("e.g. regedit, powershell", app_denylist_text)
                .on_input(Message::AppDenylistChanged)
                .padding(10),
        ]
        .spacing(6),
    ]
    .spacing(14)
    .into()
}

fn view_finish<'a>(config: &'a JarvisGuiConfig, health: &'a ModelHealth) -> Element<'a, Message> {
    let settings_path = config.home_root.join("settings.toml");
    let feature_row = |name: &'static str, on: bool| {
        let color = if on { GREEN_OK } else { TEXT_MUTED };
        let label = if on { "ACTIVE" } else { "OFF" };
        row![
            text(name).size(13).color(TEXT_PRIMARY).width(Length::Fill),
            container(text(label).size(11).color(color))
                .padding([3, 8])
                .style(badge_style(color)),
        ]
        .align_y(Alignment::Center)
    };

    let mut content = column![
        text("Ready to Save & Launch").size(20).color(CYAN_CORE),
        text(format!(
            "Clicking 'Save Settings & Open Dashboard' writes your portable configuration to {}.",
            settings_path.display()
        ))
        .size(13)
        .color(TEXT_MUTED),
    ]
    .spacing(14);

    if !health.all_required_present() {
        content = content.push(
            container(
                row![
                    column![
                        text("Local voice models are incomplete")
                            .size(13)
                            .color(AMBER),
                        text("Some required wake-word, VAD, Whisper STT, or TTS files are still missing.")
                            .size(11)
                            .color(TEXT_MUTED),
                    ]
                    .spacing(2)
                    .width(Length::Fill),
                    button(text("Go to Step 2: Download Models").size(12))
                        .on_press(Message::WizardGoTo(WizardStep::Models))
                        .padding([8, 14])
                        .style(primary_button),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            )
            .padding(12)
            .width(Length::Fill)
            .style(elevated_style),
        );
    }

    content
        .push(
            container(
                column![
                    feature_row("J.A.R.V.I.S. Persona & Skills Loader", true),
                    feature_row("Safety Policy Gate & Emergency Stop", true),
                    feature_row("Windows PC Control (24 tools)", config.desktop.enabled),
                    feature_row("Local Wake Word (openWakeWord)", config.voice.wake_word.enabled),
                    feature_row("Local TTS (Piper / Kokoro)", config.voice.tts.enabled),
                ]
                .spacing(6)
            )
            .padding(14)
            .width(Length::Fill)
            .style(elevated_style),
        )
        .push(
            container(
                column![
                    text("Summary").size(13).color(CYAN_CORE),
                    text(format!("Models Dir: {}", health.models_dir.display()))
                        .size(12)
                        .color(TEXT_PRIMARY),
                    text(format!(
                        "TTS Voice: {} ({:.2}x, {:.0}% vol)",
                        config.voice.tts.voice,
                        config.voice.tts.speed,
                        config.voice.tts.volume * 100.0
                    ))
                    .size(12)
                    .color(TEXT_PRIMARY),
                    text(format!(
                        "Whisper Backend: {} ({})",
                        compute_device_label(config.voice.stt.compute_device),
                        config.voice.stt.repo_id
                    ))
                    .size(12)
                    .color(TEXT_PRIMARY),
                    text(format!(
                        "Risky Actions: {}",
                        if config.policy.allow_risky_actions {
                            "Allowed without confirmation"
                        } else {
                            "Require verbal/UI confirmation"
                        }
                    ))
                    .size(12)
                    .color(TEXT_PRIMARY),
                ]
                .spacing(4)
            )
            .padding(14)
            .width(Length::Fill)
            .style(elevated_style),
        )
        .push(
            text("After saving, future launches of jarvis.exe start silently in the Windows system tray. Right-click the cyan tray icon anytime to open Settings, Control Center, toggle the Floating HUD, or Quit.")
                .size(12)
                .color(TEXT_MUTED),
        )
        .into()
}
