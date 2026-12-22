//! The Agent panel: provider and model selectors, the conversation, and the composer.
//!
//! [`Chat`] owns the chat state and the agent host, and it is the only place that drains the host
//! event queue: [`Chat::poll`] applies finished host operations and dispatches pending requests
//! once per frame. Model lists load automatically on first panel expand and on provider switches;
//! sessions connect lazily on the first prompt and reconnect on the first prompt sent after a
//! provider or model change.

use combosight_agent::agent::{
    Conversation, ToolCallRecord, TranscriptMessage, TurnRecord, TurnStatus,
};
use egui::{Align, CentralPanel, Frame, Layout, Margin, Panel, RichText, ScrollArea, Ui};

use combosight::agent::dispatch::Dispatcher;
use combosight::agent::host::{AgentHost, ProviderChoice};
use combosight::config::AppConfig;
use combosight_utils::i18n::{LocalizedDynamicText, localized};
use combosight_workflow::Workbench;

use crate::gui::theme;

/// The panel state, the composer text, and the glue to the agent host.
pub struct Chat {
    pub host: AgentHost,
    dispatcher: Dispatcher,
    /// The provider and model the next connection uses; the panel edits them.
    provider: ProviderChoice,
    model: String,
    /// Whether the initial model list has already been requested when the panel was first expanded.
    models_loaded: bool,
    /// The provider and model of the open session, if any, so sending after a switch disconnects
    /// the old session and connects the new one.
    connected: Option<(ProviderChoice, String)>,
    /// The chat composer's text.
    input: String,
    /// A transient status message, such as a connection error.
    pub status: Option<LocalizedDynamicText>,
}

impl Chat {
    pub const AVAILABLE: bool = true;

    /// Creates the panel with the configured default provider and no open session.
    pub fn new(host: AgentHost) -> Self {
        let provider = host.config().default_provider();
        Self {
            host,
            dispatcher: Dispatcher::new(),
            provider,
            model: String::new(),
            models_loaded: false,
            connected: None,
            input: String::new(),
            status: None,
        }
    }

    pub fn show_fps(&self) -> bool {
        self.host.config().show_fps()
    }

    pub fn busy(&self) -> bool {
        self.host.busy()
    }

    pub fn status(&self) -> Option<&LocalizedDynamicText> {
        self.status.as_ref()
    }

    /// Refreshes the model list the first time the agent panel is expanded.
    pub fn ensure_models_loaded(&mut self) {
        if !self.models_loaded {
            self.models_loaded = true;
            self.host.load_models(self.provider);
        }
    }

    /// Applies updated configuration and refreshes the active provider's models if its connection
    /// settings changed after the panel was opened.
    pub fn update_config(&mut self, config: AppConfig) {
        let current_provider_changed = {
            let old = self.host.config().provider_section(self.provider);
            let new = config.provider_section(self.provider);
            old.base_url != new.base_url
                || old.api_key_env != new.api_key_env
                || old.timeout_secs != new.timeout_secs
                || old.max_response_bytes != new.max_response_bytes
        };
        self.host.update_config(config);
        if !self.models_loaded && self.connected.is_none() {
            self.provider = self.host.config().default_provider();
        } else if self.models_loaded && current_provider_changed {
            self.model.clear();
            self.host.load_models(self.provider);
        }
    }

    /// Applies everything that happened since the last frame: finished turns and checks, then
    /// every pending host request, which edits `bench`. Poll the workbench first, so a finished
    /// run is visible to the request waiting for it.
    pub fn poll(&mut self, bench: &mut Workbench) {
        let was_loading = self.host.loading_models;
        self.host.poll();
        if was_loading && !self.host.loading_models {
            self.sync_selected_model();
        }
        if let Some(runtime) = self.host.runtime() {
            let queue = runtime.host_event_queue();
            while let Some(event) = queue.try_recv() {
                self.dispatcher.handle(event, bench);
            }
        }
        self.dispatcher.complete_run(bench);
    }

    /// Whether the agent added or removed nodes since the last call.
    pub fn take_layout_changed(&mut self) -> bool {
        self.dispatcher.take_layout_changed()
    }

    /// Tells the chat that the workbench was swapped for another, so a run the agent is waiting
    /// for, which can no longer finish, is reported as failed.
    pub fn workbench_replaced(&mut self) {
        self.dispatcher.abandon_run();
    }

    /// Draws the panel into `ui`: the transcript and the composer.
    pub fn show(&mut self, ui: &mut Ui) {
        Panel::bottom("agent-composer")
            .frame(Frame::NONE.inner_margin(Margin {
                top: 6,
                ..Margin::ZERO
            }))
            .show_separator_line(false)
            .show(ui, |ui| self.composer(ui));
        CentralPanel::no_frame().show(ui, |ui| {
            ScrollArea::vertical()
                .id_salt("transcript")
                .auto_shrink([false, false])
                .stick_to_bottom(true)
                .show(ui, |ui| match self.conversation() {
                    Some(conversation) if !conversation.turns.is_empty() => {
                        transcript(ui, &conversation)
                    }
                    _ => self.empty_state(ui),
                });
        });
    }

    /// The open session's live conversation.
    fn conversation(&self) -> Option<Conversation> {
        let runtime = self.host.runtime()?;
        let session = self.host.session.as_deref()?;
        runtime.conversation(session)
    }

    fn has_ready_model(&self) -> bool {
        !self.host.busy()
            && !self.host.loading_models
            && !self.model.is_empty()
            && self.host.models.iter().any(|model| model == &self.model)
    }

    fn can_send(&self) -> bool {
        self.has_ready_model() && !self.input.trim().is_empty()
    }

    fn sync_selected_model(&mut self) {
        if self.host.models.is_empty() {
            self.model.clear();
            return;
        }
        if self.host.models.iter().any(|model| model == &self.model) {
            return;
        }
        if let Some((provider, model)) = &self.connected
            && *provider == self.provider
            && self.host.models.iter().any(|entry| entry == model)
        {
            self.model = model.clone();
            return;
        }
        if let Some(default) = self.host.config().default_model(self.provider)
            && let Some(matched) = self
                .host
                .models
                .iter()
                .find(|model| model.as_str() == default)
        {
            self.model = matched.clone();
            return;
        }
        self.model = self.host.models[0].clone();
    }

    fn switch_provider(&mut self, provider: ProviderChoice) {
        if self.provider == provider {
            return;
        }
        self.provider = provider;
        self.model.clear();
        self.models_loaded = true;
        self.host.load_models(provider);
    }

    fn send_prompt(&mut self, text: String) -> Result<(), String> {
        if text.trim().is_empty() {
            return Ok(());
        }
        if !self.has_ready_model() {
            return Err("Choose a model before sending".into());
        }
        let target = (self.provider, self.model.clone());
        let needs_connect = self.host.session.is_none() || self.connected.as_ref() != Some(&target);
        if needs_connect {
            if self.host.session.is_some() {
                self.host.disconnect()?;
                self.connected = None;
            }
            self.host.connect_environment(self.provider, &self.model)?;
            self.connected = Some(target);
        }
        self.host.status = None;
        self.host.send(text)?;
        self.status = None;
        Ok(())
    }

    /// What the transcript shows before the first message. Example prompts fill the composer when
    /// clicked.
    fn empty_state(&mut self, ui: &mut Ui) {
        const EXAMPLES: [combosight_workflow::LocalizedText; 2] = [
            combosight_workflow::LocalizedText::new(
                "What operators are available?",
                "有哪些可用的算子？",
            ),
            combosight_workflow::LocalizedText::new(
                "Blur a random image with a Gaussian filter and run it",
                "用高斯滤波模糊一张随机图像并运行",
            ),
        ];
        let palette = theme::palette();
        ui.add_space(10.0);
        ui.vertical_centered(|ui| {
            ui.label(RichText::new(localized!("No conversation yet", "还没有对话")).heading());
            ui.label(
                RichText::new(localized!(
                    "Ask the agent to build or run a workflow.",
                    "让智能体搭建或运行工作流。"
                ))
                .color(palette.text_dim),
            );
            ui.add_space(6.0);
            for example in EXAMPLES {
                let prompt = (example).render();
                let chip = egui::Button::new(RichText::new(prompt).color(palette.text_dim)).wrap();
                if ui.add(chip).clicked() {
                    self.input = prompt.to_owned();
                }
            }
        });
    }

    /// The provider and model pickers shown on the composer action row.
    fn model_selectors(&mut self, ui: &mut Ui) {
        let palette = theme::palette();
        let inactive = &mut ui.visuals_mut().widgets.inactive;
        inactive.bg_fill = palette.input_bg;
        inactive.weak_bg_fill = palette.input_bg;
        let mut selected_provider = self.provider;
        ui.add_enabled_ui(!self.host.busy(), |ui| {
            egui::ComboBox::from_id_salt("provider-choice")
                .width(100.0)
                .truncate()
                .selected_text(selected_provider.to_string())
                .show_ui(ui, |ui| {
                    for provider in ProviderChoice::ALL {
                        ui.selectable_value(&mut selected_provider, provider, provider.to_string());
                    }
                });
            let model_width = ui.available_width().clamp(110.0, 220.0);
            ui.add_enabled_ui(!self.host.loading_models, |ui| {
                egui::ComboBox::from_id_salt("model-choice")
                    .width(model_width)
                    .truncate()
                    .selected_text(if self.host.loading_models {
                        localized!("Loading models...", "正在加载模型…")
                    } else if self.model.is_empty() {
                        localized!("No models available", "没有可用模型")
                    } else {
                        &self.model
                    })
                    .show_ui(ui, |ui| {
                        if self.host.models.is_empty() {
                            ui.label(if self.host.loading_models {
                                localized!("Loading models...", "正在加载模型…")
                            } else {
                                localized!("No models listed", "没有可用模型")
                            });
                        }
                        for model in &self.host.models {
                            ui.selectable_value(&mut self.model, model.clone(), model);
                        }
                    });
            });
        });
        if selected_provider != self.provider {
            self.switch_provider(selected_provider);
        }
        if self.host.models.is_empty()
            && let Some(status) = &self.host.models_status
        {
            ui.add(
                egui::Label::new(
                    RichText::new(status.render())
                        .small()
                        .color(palette.text_faint),
                )
                .truncate(),
            );
        }
    }

    /// The message box, provider/model selectors, and Send/Stop buttons. Enter sends and Shift+Enter
    /// adds a line.
    fn composer(&mut self, ui: &mut Ui) {
        let palette = theme::palette();
        let input_id = egui::Id::unique("chat-composer");
        let can_send = self.can_send();
        // The Enter press must be consumed before the text edit is added below: the multiline
        // editor reads the same input events and would otherwise insert a newline. Focus is
        // checked from memory because the editor has not been shown yet this frame.
        let mut send =
            can_send && ui.memory(|memory| memory.has_focus(input_id)) && consume_submit_key(ui);
        Frame::NONE
            .fill(palette.surface)
            .corner_radius(theme::RADIUS_LG)
            .stroke(theme::stroke(1.0, palette.control_border))
            .inner_margin(Margin::same(8))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.add(
                    egui::TextEdit::multiline(&mut self.input)
                        .id(input_id)
                        .frame(Frame::NONE)
                        .hint_text(localized!("Message the agent", "给智能体发消息"))
                        .desired_rows(2)
                        .desired_width(f32::INFINITY),
                );
                let can_send = self.can_send();
                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if self.host.busy() {
                            let stop = egui::Button::new(
                                RichText::new(localized!("Stop", "停止")).color(palette.live),
                            )
                            .fill(palette.live_fill)
                            .stroke(theme::stroke(1.0, palette.live_border));
                            if ui.add(stop).clicked() {
                                self.host.stop_turn();
                            }
                            ui.add(egui::Spinner::new().size(15.0));
                        } else {
                            let send_hint = localized!(
                                "Enter sends · Shift+Enter adds a line",
                                "Enter 发送 · Shift+Enter 换行"
                            );
                            let button = if can_send {
                                egui::Button::new(
                                    RichText::new(localized!("Send", "发送"))
                                        .color(palette.on_accent),
                                )
                                .fill(palette.accent)
                                .stroke(egui::Stroke::NONE)
                            } else {
                                egui::Button::new(
                                    RichText::new(localized!("Send", "发送"))
                                        .color(palette.on_control_disabled),
                                )
                                .fill(palette.control_disabled_fill)
                                .stroke(theme::stroke(1.0, palette.border))
                            };
                            if ui
                                .add_enabled(can_send, button)
                                .on_hover_text(send_hint)
                                .on_disabled_hover_text(send_hint)
                                .clicked()
                            {
                                send = true;
                            }
                        }
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            self.model_selectors(ui);
                        });
                    });
                });
            });
        if send && !self.input.trim().is_empty() {
            match self.send_prompt(self.input.clone()) {
                Ok(()) => self.input.clear(),
                Err(error) => {
                    let message = LocalizedDynamicText::new(
                        format!("Error: {error}"),
                        format!("错误：{error}"),
                    );
                    self.host.status = Some(message.clone());
                    self.status = Some(message);
                }
            }
        }
        if let Some(status) = &self.host.status {
            ui.label(
                RichText::new(status.render())
                    .small()
                    .color(palette.text_dim),
            );
        }
    }
}

/// Consumes a plain Enter press so the composer submits instead of adding a newline.
///
/// Only a fresh press without modifiers counts, so Shift+Enter still reaches the editor and
/// holding the key does not send repeatedly. Returns whether one was consumed.
fn consume_submit_key(ui: &Ui) -> bool {
    ui.input_mut(|input| {
        let mut submit = false;
        input.events.retain(|event| {
            let matched = matches!(
                event,
                egui::Event::Key {
                    key: egui::Key::Enter,
                    pressed: true,
                    repeat: false,
                    modifiers,
                    ..
                } if modifiers.is_none()
            );
            submit |= matched;
            !matched
        });
        submit
    })
}

fn transcript(ui: &mut Ui, conversation: &Conversation) {
    if conversation.truncated {
        ui.label(
            RichText::new(localized!(
                "Earlier turns were trimmed.",
                "较早的对话已被裁剪。"
            ))
            .small()
            .color(theme::palette().text_faint),
        );
    }
    for turn in &conversation.turns {
        transcript_turn(ui, turn);
    }
}

fn transcript_turn(ui: &mut Ui, turn: &TurnRecord) {
    let palette = theme::palette();
    for message in &turn.messages {
        transcript_message(ui, message);
    }
    if let Some(error) = &turn.error {
        let error = error.to_string();
        Frame::NONE
            .fill(palette.error_wash)
            .corner_radius(theme::RADIUS_MD)
            .stroke(theme::stroke(1.0, palette.live_border))
            .inner_margin(Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new(error).small().color(palette.error));
            });
        ui.add_space(8.0);
    } else if !turn.status.is_final() {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(match turn.status {
                    TurnStatus::Thinking => localized!("Thinking", "思考中"),
                    TurnStatus::Streaming => localized!("Writing", "生成中"),
                    TurnStatus::AwaitingHost => {
                        localized!("Waiting for the workspace", "等待工作区")
                    }
                    TurnStatus::Repairing => localized!("Adjusting the proposal", "调整方案中"),
                    TurnStatus::Succeeded
                    | TurnStatus::Failed
                    | TurnStatus::Cancelled
                    | TurnStatus::TimedOut
                    | TurnStatus::BudgetExceeded => "",
                })
                .small()
                .color(palette.text_dim),
            );
        });
        ui.add_space(8.0);
    }
}

fn transcript_message(ui: &mut Ui, message: &TranscriptMessage) {
    let palette = theme::palette();
    let user = message.role == "user";
    if message.text.is_empty() && message.reasoning.is_empty() && message.tool_calls.is_empty() {
        return;
    }
    let width = ui.available_width();
    let layout = if user {
        Layout::top_down(Align::Max)
    } else {
        Layout::top_down(Align::Min)
    };
    ui.with_layout(layout, |ui| {
        ui.set_max_width(width);
        if !message.text.is_empty() {
            let fill = if user {
                palette.accent_tint
            } else {
                palette.surface
            };
            Frame::NONE
                .fill(fill)
                .corner_radius(theme::RADIUS_LG)
                .stroke(theme::stroke(1.0, palette.border))
                .inner_margin(Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.set_max_width(width * 0.9);
                    ui.label(&message.text);
                });
        }
        if !message.reasoning.is_empty() {
            egui::CollapsingHeader::new(
                RichText::new(localized!("Reasoning", "思维过程"))
                    .small()
                    .color(palette.text_dim),
            )
            .show(ui, |ui| {
                ui.label(
                    RichText::new(&message.reasoning)
                        .small()
                        .color(palette.text_dim),
                );
            });
        }
        for tool_call in &message.tool_calls {
            transcript_tool_call(ui, tool_call);
        }
    });
    ui.add_space(6.0);
}

fn transcript_tool_call(ui: &mut Ui, tool_call: &ToolCallRecord) {
    let palette = theme::palette();
    // The stable English state strings come from the agent's transcript; the interface text is
    // selected here, beside the color each state is shown in.
    let (color, state) = match tool_call.state.as_str() {
        "proposed" => (palette.warning, localized!("proposed", "已提出").into()),
        "published" => (palette.warning, localized!("published", "已发布").into()),
        "accepted" => (palette.warning, localized!("accepted", "已接收").into()),
        "awaiting_approval" => (
            palette.warning,
            localized!("awaiting_approval", "等待批准").into(),
        ),
        "running" => (palette.warning, localized!("running", "运行中").into()),
        "cancel_requested" => (
            palette.warning,
            localized!("cancel_requested", "已请求取消").into(),
        ),
        "completed" => (palette.ok, localized!("completed", "已完成").into()),
        "succeeded" => (palette.ok, localized!("succeeded", "成功").into()),
        "failed" => (palette.error, localized!("failed", "失败").into()),
        "rejected" => (palette.error, localized!("rejected", "已拒绝").into()),
        "cancelled" => (palette.error, localized!("cancelled", "已取消").into()),
        "timed_out" => (palette.error, localized!("timed_out", "已超时").into()),
        "indeterminate" => (
            palette.warning,
            localized!("indeterminate", "结果待定").into(),
        ),
        other => (palette.warning, other.to_owned()),
    };
    Frame::NONE
        .fill(palette.input_bg)
        .corner_radius(theme::RADIUS_MD)
        .stroke(theme::stroke(1.0, palette.border))
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().interact_size.y = 18.0;
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tool_call.name.replace("__", "."))
                        .monospace()
                        .small(),
                );
                ui.label(RichText::new(state).small().color(color));
            });
            egui::CollapsingHeader::new(
                RichText::new(localized!("Details", "详情"))
                    .small()
                    .color(palette.text_dim),
            )
            .id_salt(&tool_call.action_id)
            .show(ui, |ui| {
                ui.label(
                    RichText::new(
                        serde_json::to_string_pretty(&tool_call.arguments_summary)
                            .expect("JSON value"),
                    )
                    .monospace()
                    .small(),
                );
                if let Some(result) = &tool_call.result {
                    ui.label(
                        RichText::new(serde_json::to_string_pretty(result).expect("JSON value"))
                            .monospace()
                            .small()
                            .color(palette.text_result),
                    );
                }
            });
        });
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use combosight_agent::model::{
        ModelError, ModelProvider, ModelRequest, ModelResponse, ModelStream, Script,
        ScriptedProvider,
    };
    use combosight_workflow::Workflow;
    use egui::vec2;

    use super::*;

    struct ListedProvider {
        inner: ScriptedProvider,
        models: Vec<String>,
        list_calls: Arc<AtomicUsize>,
    }

    impl ModelProvider for ListedProvider {
        fn id(&self) -> &str {
            self.inner.id()
        }

        fn stream(&self, request: ModelRequest) -> Result<Box<dyn ModelStream>, ModelError> {
            self.inner.stream(request)
        }

        fn models(&self) -> Result<Option<Vec<String>>, ModelError> {
            self.list_calls.fetch_add(1, Ordering::Relaxed);
            Ok(Some(self.models.clone()))
        }
    }

    fn scripted_reply(text: &str) -> Script {
        Script::response(ModelResponse {
            text: text.into(),
            finish_reason: "stop".into(),
            ..ModelResponse::default()
        })
    }

    fn wait_for(chat: &mut Chat, bench: &mut Workbench, predicate: impl Fn(&Chat) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            chat.poll(bench);
            if predicate(chat) {
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        panic!("timed out waiting for chat state");
    }

    #[test]
    fn model_controls_keep_the_panel_height_and_width() {
        let executor = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let host = AgentHost::new(executor.handle().clone(), Arc::new(|| {})).unwrap();
        let mut chat = Chat::new(host);

        for height in [180.0, 260.0] {
            let context = egui::Context::default();
            theme::apply(&context);
            let draw = |chat: &mut Chat| {
                let mut actual_height = 0.0;
                let mut output = context.run_ui(
                    egui::RawInput {
                        screen_rect: Some(egui::Rect::from_min_size(
                            egui::Pos2::ZERO,
                            vec2(900.0, 700.0),
                        )),
                        ..Default::default()
                    },
                    |ui| {
                        actual_height = Panel::bottom("agent")
                            .frame(Frame::NONE.inner_margin(Margin::symmetric(12, 8)))
                            .default_size(height)
                            .size_range(160.0..=520.0)
                            .resizable(true)
                            .show(ui, |ui| chat.show(ui))
                            .response
                            .rect
                            .height();
                    },
                );
                output.textures_delta.clear();
                assert_eq!(actual_height, height);
            };

            chat.provider = ProviderChoice::DEFAULT;
            chat.model.clear();
            chat.host.models.clear();
            draw(&mut chat);

            chat.provider = ProviderChoice::DeepSeek;
            let long_model = "deepseek-flash-long-model-name-".repeat(12);
            chat.host.models = vec!["deepseek-flash".into(), long_model.clone()];
            chat.model = long_model;
            draw(&mut chat);
        }
    }

    #[test]
    fn first_expand_refreshes_once_and_provider_switch_refreshes_again() {
        let executor = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        let list_calls = Arc::new(AtomicUsize::new(0));
        let calls = list_calls.clone();
        let host = AgentHost::with_model_loader(
            executor.handle().clone(),
            Arc::new(|| {}),
            Arc::new(move |choice| {
                let models = match choice {
                    ProviderChoice::Ollama => vec!["llama3.2".into(), "qwen2.5".into()],
                    ProviderChoice::DeepSeek => vec!["deepseek-chat".into()],
                    ProviderChoice::OpenAi => vec!["gpt-4.1".into()],
                };
                Ok(Arc::new(ListedProvider {
                    inner: ScriptedProvider::new(vec![]),
                    models,
                    list_calls: calls.clone(),
                }))
            }),
        )
        .unwrap();
        let mut chat = Chat::new(host);
        let mut bench = Workbench::new(Workflow::new(), Arc::new(|| {}));

        assert_eq!(list_calls.load(Ordering::Relaxed), 0);
        chat.ensure_models_loaded();
        wait_for(&mut chat, &mut bench, |chat| !chat.host.loading_models);
        assert_eq!(list_calls.load(Ordering::Relaxed), 1);
        assert_eq!(chat.model, "llama3.2");

        // Expanding again does not trigger another refresh.
        chat.ensure_models_loaded();
        assert!(!chat.host.loading_models);
        assert_eq!(list_calls.load(Ordering::Relaxed), 1);

        // Switching provider refreshes the model list and picks from the new list.
        chat.switch_provider(ProviderChoice::DeepSeek);
        wait_for(&mut chat, &mut bench, |chat| !chat.host.loading_models);
        assert_eq!(list_calls.load(Ordering::Relaxed), 2);
        assert_eq!(chat.model, "deepseek-chat");
    }

    #[test]
    fn sending_auto_connects_and_reconnects_only_on_prompt_after_switch() {
        let executor = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        let list_calls = Arc::new(AtomicUsize::new(0));
        let calls = list_calls.clone();
        let host = AgentHost::with_model_loader(
            executor.handle().clone(),
            Arc::new(|| {}),
            Arc::new(move |choice| {
                let (models, scripts) = match choice {
                    ProviderChoice::Ollama => (
                        vec!["model-a".into(), "model-b".into()],
                        vec![scripted_reply("reply-1"), scripted_reply("reply-2")],
                    ),
                    ProviderChoice::DeepSeek => {
                        (vec!["ds-model".into()], vec![scripted_reply("reply-ds")])
                    }
                    ProviderChoice::OpenAi => (vec![], vec![]),
                };
                Ok(Arc::new(ListedProvider {
                    inner: ScriptedProvider::new(scripts),
                    models,
                    list_calls: calls.clone(),
                }))
            }),
        )
        .unwrap();
        let mut chat = Chat::new(host);
        let mut bench = Workbench::new(Workflow::new(), Arc::new(|| {}));

        chat.ensure_models_loaded();
        wait_for(&mut chat, &mut bench, |chat| !chat.host.loading_models);
        assert!(chat.host.session.is_none());
        assert!(!chat.can_send());
        chat.input = "   \n ".into();
        assert!(!chat.can_send());
        chat.input = "first".into();
        assert!(chat.can_send());
        chat.input.clear();

        // First prompt auto-connects to (Ollama, model-a).
        chat.send_prompt("first".into()).unwrap();
        let first_session = chat.host.session.clone().unwrap();
        assert_eq!(
            chat.connected,
            Some((ProviderChoice::Ollama, "model-a".into()))
        );
        wait_for(&mut chat, &mut bench, |chat| !chat.host.busy());

        // Second prompt with the same model reuses the session.
        chat.send_prompt("second".into()).unwrap();
        assert_eq!(chat.host.session.as_ref(), Some(&first_session));
        wait_for(&mut chat, &mut bench, |chat| !chat.host.busy());
        assert_eq!(chat.conversation().unwrap().turns.len(), 2);

        // Switching model does not disconnect until the next prompt is sent.
        chat.model = "model-b".into();
        assert_eq!(chat.host.session.as_ref(), Some(&first_session));
        assert_eq!(chat.conversation().unwrap().turns.len(), 2);

        // First prompt after switching model disconnects the old session and connects the new one.
        chat.send_prompt("third".into()).unwrap();
        let second_session = chat.host.session.clone().unwrap();
        assert_ne!(second_session, first_session);
        assert_eq!(
            chat.connected,
            Some((ProviderChoice::Ollama, "model-b".into()))
        );
        wait_for(&mut chat, &mut bench, |chat| !chat.host.busy());
        assert_eq!(chat.conversation().unwrap().turns.len(), 1);

        // Switching provider refreshes models without disconnecting the old session yet.
        chat.switch_provider(ProviderChoice::DeepSeek);
        wait_for(&mut chat, &mut bench, |chat| !chat.host.loading_models);
        assert_eq!(chat.host.session.as_ref(), Some(&second_session));
        assert_eq!(chat.model, "ds-model");

        // Sending after provider switch disconnects the old session and connects the new provider.
        chat.send_prompt("fourth".into()).unwrap();
        let third_session = chat.host.session.clone().unwrap();
        assert_ne!(third_session, second_session);
        assert_eq!(
            chat.connected,
            Some((ProviderChoice::DeepSeek, "ds-model".into()))
        );
        wait_for(&mut chat, &mut bench, |chat| !chat.host.busy());
        assert_eq!(chat.conversation().unwrap().turns.len(), 1);
    }
}
