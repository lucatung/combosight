//! Provider configuration, agent sessions, and turn lifecycle.
//!
//! [`AgentHost`] is the UI thread's handle to the agent runtime: it opens sessions, starts turns,
//! lists the provider's models, and checks the provider. Blocking calls run on the Tokio blocking
//! pool and report back through a channel plus a wake callback, so the UI never waits on the
//! network; the runtime's host event queue shares that callback.
//!
//! Sessions live in memory only, and the application shows a single chat, so connecting a new
//! session shuts the previous runtime down and discards its history. The workflow survives session
//! switches, and nothing is written to disk.

use std::path::PathBuf;
use std::sync::{Arc, mpsc};

use clap::Parser;
use combosight_agent::agent::{AgentLimits, SessionConfig, TurnRequest, TurnStatus};
use combosight_agent::cancellation::Cancellation;
use combosight_agent::model::{GenerationSettings, ModelProvider, ProviderStatus};
use combosight_agent::queue::WakeCallback;
use combosight_agent::runtime::{Runtime, RuntimeConfig};
use combosight_utils::i18n::{LocalizedDynamicText, LocalizedText};

use crate::config::AppConfig;

const HOST_INSTRUCTIONS: &str = "\
You operate the ComboSight vision workspace by proposing tool calls. The workspace is a graph of \
image operators: sources produce images, filters transform them, and every node has numbered \
identity, parameters, and one image output. Call workflow.list_operators to learn the operator \
ids and their parameters, and workflow.get_state before editing and whenever you need to confirm \
the current graph. Build a pipeline with workflow.add_node, workflow.set_param, and \
workflow.connect, referring to nodes by the id the workspace returned. Use workflow.run to \
evaluate the graph and read each node's status, image size, and statistics before telling the \
user it worked. The application owns the workflow and accepts or rejects each request, so only \
report a change as done after its outcome reports success. When the application rejects or fails \
a request, read the reason, adjust your proposal, and tell the user what happened rather than \
claiming success.";

/// The bundled model providers the application can connect to.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ProviderChoice {
    OpenAi,
    DeepSeek,
    Ollama,
}

impl ProviderChoice {
    /// Every provider, in the order the chat panel lists them.
    pub const ALL: [Self; 3] = [Self::Ollama, Self::DeepSeek, Self::OpenAi];

    /// The provider the chat panel starts with.
    pub const DEFAULT: Self = Self::Ollama;
}

impl std::fmt::Display for ProviderChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            Self::OpenAi => "OpenAI",
            Self::DeepSeek => "DeepSeek",
            Self::Ollama => "Ollama",
        };
        f.write_str(name)
    }
}

/// Startup settings parsed from the command line. The provider and model are chosen in the chat
/// panel, so nothing here contacts a provider.
#[derive(Clone)]
pub struct Options {
    /// Render a fixed number of frames, report the frame rate, then exit.
    pub smoke: bool,
    /// Optional path to a TOML configuration file, overriding `COMBOSIGHT_CONFIG` and the default
    /// user config location.
    pub config: Option<PathBuf>,
}

#[derive(Parser)]
#[command(
    name = "combosight",
    version,
    about = "ComboSight vision platform application",
    after_help = "Starts offline. Open the Agent panel to load models and send messages."
)]
struct Arguments {
    /// Render 120 frames, report the frame rate and the GPU, then exit.
    #[arg(long)]
    smoke_test: bool,
    /// Path to a TOML configuration file.
    #[arg(long, value_name = "PATH")]
    config: Option<PathBuf>,
}

impl Options {
    /// Parses arguments, excluding the program name.
    ///
    /// # Errors
    ///
    /// Returns clap's error for unknown flags, `--help`, and `--version`. The caller decides how
    /// to print it and exit.
    pub fn parse(args: impl IntoIterator<Item = String>) -> Result<Self, clap::Error> {
        let args = Arguments::try_parse_from(std::iter::once("combosight".to_owned()).chain(args))?;
        Ok(Self {
            smoke: args.smoke_test,
            config: args.config,
        })
    }
}

/// Builds the provider for `choice` from the environment and default config, without contacting it.
///
/// `OPENAI_API_KEY` and `DEEPSEEK_API_KEY` are required for their provider; `OLLAMA_BASE_URL`
/// overrides Ollama's API base URL, including any `/v1` suffix.
///
/// # Errors
///
/// Returns a user-facing message if an API key is missing or the settings are rejected.
pub fn environment_provider(choice: ProviderChoice) -> Result<Arc<dyn ModelProvider>, String> {
    AppConfig::default().build_provider(choice)
}

/// Creates a runtime for one session: the application's capabilities, turns/timers/HTTP I/O on the
/// window's Tokio runtime, and a wake callback on the host event queue. The callback only posts a
/// UI event; the UI thread drains the queue.
fn build_runtime(
    executor: &tokio::runtime::Handle,
    wake: &WakeCallback,
) -> Result<Arc<Runtime>, String> {
    let runtime = Arc::new(
        Runtime::builder(RuntimeConfig::default())
            .with_tokio_handle(executor.clone())
            .build()
            .map_err(|error| error.to_string())?,
    );
    runtime.set_capabilities(
        crate::agent::capabilities::catalogue().map_err(|error| error.to_string())?,
    );
    let wake = wake.clone();
    runtime
        .host_event_queue()
        .set_wake(Some(Arc::new(move || wake())));
    Ok(runtime)
}

/// Builds the provider a model-list request or a connection uses. Tests inject a loader so they
/// never read the environment or touch the network.
pub type ModelLoader =
    Arc<dyn Fn(ProviderChoice) -> Result<Arc<dyn ModelProvider>, String> + Send + Sync>;

/// A finished background operation, tagged with the session or provider it belongs to.
enum Completion {
    Turn(String, Result<TurnStatus, (TurnStatus, String)>),
    Check(String, Result<Option<ProviderStatus>, String>),
    Models(u64, ProviderChoice, Result<Option<Vec<String>>, String>),
}

/// Owns the session and provider state for the chat panel.
///
/// Call [`AgentHost::poll`] each frame to apply results from the background operations it starts.
/// Everything except those operations runs on the UI thread.
pub struct AgentHost {
    runtime: Option<Arc<Runtime>>,
    executor: tokio::runtime::Handle,
    wake: WakeCallback,
    sender: mpsc::Sender<Completion>,
    receiver: mpsc::Receiver<Completion>,
    /// Loaded application configuration.
    config: Arc<AppConfig>,
    /// ID of the open session, which belongs to the runtime currently held.
    pub session: Option<String>,
    /// The latest turn outcome or error, shown under the composer.
    pub status: Option<LocalizedDynamicText>,
    pub provider_status: LocalizedDynamicText,
    /// Whether a connection check is in flight.
    pub checking: bool,
    /// The model IDs the selected provider reported, for the chat panel's picker.
    pub models: Vec<String>,
    /// A message about the latest model-list request, shown under the picker.
    pub models_status: Option<LocalizedDynamicText>,
    /// Whether a model-list request is in flight.
    pub loading_models: bool,
    /// The provider the model list belongs to, so stale answers are ignored.
    models_for: Option<ProviderChoice>,
    /// The most recent model-list request, so an older answer cannot replace a newer one.
    models_request: u64,
    /// Builds providers from the environment, or from a test stub.
    loader: ModelLoader,
    /// Cancellation token of the running turn; present exactly while a turn runs.
    turn: Option<Cancellation>,
}

impl AgentHost {
    /// Creates a host with the startup runtime, default configuration, and no session.
    ///
    /// `wake` is called whenever a background operation finishes or the host event queue becomes
    /// readable, from the thread that finished the work, so it must be cheap and thread-safe.
    ///
    /// # Errors
    ///
    /// Fails if the runtime or the capability catalogue cannot be created.
    pub fn new(executor: tokio::runtime::Handle, wake: WakeCallback) -> Result<Self, String> {
        Self::with_config(executor, wake, AppConfig::default())
    }

    /// Like [`AgentHost::new`], using `config` for provider construction, model limits, and
    /// generation settings.
    ///
    /// # Errors
    ///
    /// Fails if the runtime or the capability catalogue cannot be created.
    pub fn with_config(
        executor: tokio::runtime::Handle,
        wake: WakeCallback,
        config: AppConfig,
    ) -> Result<Self, String> {
        let config = Arc::new(config);
        let loader_config = config.clone();
        let loader: ModelLoader = Arc::new(move |choice| loader_config.build_provider(choice));
        Self::with_config_and_loader(executor, wake, config, loader)
    }

    /// Like [`AgentHost::new`], but builds providers with `loader` instead of the environment.
    pub fn with_model_loader(
        executor: tokio::runtime::Handle,
        wake: WakeCallback,
        loader: ModelLoader,
    ) -> Result<Self, String> {
        Self::with_config_and_loader(executor, wake, Arc::new(AppConfig::default()), loader)
    }

    fn with_config_and_loader(
        executor: tokio::runtime::Handle,
        wake: WakeCallback,
        config: Arc<AppConfig>,
        loader: ModelLoader,
    ) -> Result<Self, String> {
        let runtime = build_runtime(&executor, &wake)?;
        let (sender, receiver) = mpsc::channel();
        Ok(Self {
            runtime: Some(runtime),
            executor,
            wake,
            sender,
            receiver,
            config,
            session: None,
            status: None,
            provider_status: LocalizedText::new(
                "Not connected (no turns sent)",
                "未连接（尚未发送请求）",
            )
            .into(),
            checking: false,
            models: Vec::new(),
            models_status: None,
            loading_models: false,
            models_for: None,
            models_request: 0,
            loader,
            turn: None,
        })
    }

    /// The loaded application configuration.
    pub fn config(&self) -> &AppConfig {
        &self.config
    }

    /// Replaces the configuration used for future model discovery and sessions.
    pub fn update_config(&mut self, config: AppConfig) {
        let config = Arc::new(config);
        self.config = config.clone();
        self.loader = Arc::new(move |choice| config.build_provider(choice));
    }

    /// Asks `choice`'s provider for its model list on the blocking pool. The result arrives
    /// through [`AgentHost::poll`], replacing any list for another provider.
    ///
    /// Every call sends a request, so call it on startup, on a provider change, and when the user
    /// asks to refresh, not once per frame.
    pub fn load_models(&mut self, choice: ProviderChoice) {
        self.models_request = self.models_request.wrapping_add(1);
        let request = self.models_request;
        self.models_for = Some(choice);
        self.models.clear();
        self.loading_models = true;
        self.models_status = Some(LocalizedText::new("Loading models...", "正在加载模型…").into());
        let sender = self.sender.clone();
        let wake = self.wake.clone();
        let loader = self.loader.clone();
        self.executor.spawn_blocking(move || {
            let result = loader(choice)
                .and_then(|provider| provider.models().map_err(|error| error.to_string()));
            publish(&sender, &wake, Completion::Models(request, choice, result));
        });
    }

    /// The runtime that currently owns the session, if the app has one.
    pub fn runtime(&self) -> Option<Arc<Runtime>> {
        self.runtime.clone()
    }

    /// Whether a turn is running.
    pub fn busy(&self) -> bool {
        self.turn.is_some()
    }

    /// Opens a session with `provider` and `model` using default limits and generation settings.
    /// The application shows a single chat, so connecting again installs a fresh runtime and closes
    /// the previous session.
    ///
    /// Sends no network request. Fails, leaving the existing session untouched, if a turn or
    /// check is running or the runtime or session cannot be created.
    pub fn connect(
        &mut self,
        provider: Arc<dyn ModelProvider>,
        model: String,
    ) -> Result<(), String> {
        self.connect_with_settings(
            provider,
            model,
            AgentLimits::default(),
            GenerationSettings::default(),
        )
    }

    /// Like [`AgentHost::connect`], with explicit `limits` and `generation_settings`.
    pub fn connect_with_settings(
        &mut self,
        provider: Arc<dyn ModelProvider>,
        model: String,
        limits: AgentLimits,
        generation_settings: GenerationSettings,
    ) -> Result<(), String> {
        self.require_idle()?;
        // The first session reuses the startup runtime; later ones need a fresh runtime.
        let runtime = match (&self.runtime, &self.session) {
            (Some(runtime), None) => runtime.clone(),
            _ => build_runtime(&self.executor, &self.wake)?,
        };
        let session_instructions = self
            .config
            .agent
            .session_instructions
            .clone()
            .unwrap_or_default();
        let id = runtime
            .create_session(SessionConfig {
                provider,
                model,
                host_instructions: HOST_INSTRUCTIONS.into(),
                session_instructions,
                generation_settings,
                limits,
            })
            .map_err(|error| error.to_string())?;
        // Install only after the new session exists, so a failed connect keeps the old one. The
        // old runtime is shut down last, once nothing can route new requests to it.
        let replaced = self.runtime.replace(runtime);
        let previous = self.session.replace(id);
        self.status = Some(
            LocalizedText::new(
                "Session opened. Check connection or send a message.",
                "会话已建立。请检测连接或发送消息。",
            )
            .into(),
        );
        self.provider_status = LocalizedText::new("Not checked", "未检测").into();
        if let (Some(previous), Some(replaced)) = (previous, replaced) {
            let _ = replaced.close_session(&previous);
            let _ = replaced.shutdown();
        }
        Ok(())
    }

    /// Closes the session, discards its history, and shuts its runtime down. Afterwards no session
    /// exists until the next connect. Disconnecting without a session does nothing.
    ///
    /// # Errors
    ///
    /// Fails, leaving the session untouched, if a turn or check is running.
    pub fn disconnect(&mut self) -> Result<(), String> {
        self.require_idle()?;
        let Some(session) = self.session.take() else {
            return Ok(());
        };
        if let Some(runtime) = self.runtime.take() {
            let _ = runtime.close_session(&session);
            let _ = runtime.shutdown();
        }
        self.status = Some(LocalizedText::new("Disconnected.", "已断开连接。").into());
        self.provider_status =
            LocalizedText::new("Not connected (no turns sent)", "未连接（尚未发送请求）").into();
        Ok(())
    }

    fn require_idle(&self) -> Result<(), String> {
        if self.busy() || self.checking {
            Err("Wait for the current turn or connection check".into())
        } else {
            Ok(())
        }
    }

    /// Like [`AgentHost::connect`], but builds the provider with the host's [`ModelLoader`] and
    /// applies the resolved configuration for `(choice, model)`.
    pub fn connect_environment(
        &mut self,
        choice: ProviderChoice,
        model: &str,
    ) -> Result<(), String> {
        self.require_idle()?;
        if model.trim().is_empty() {
            return Err("Choose a model before connecting".into());
        }
        let provider = (self.loader)(choice)?;
        let (limits, generation_settings) = self.config.resolve_session(choice, model);
        self.connect_with_settings(provider, model.to_owned(), limits, generation_settings)
    }

    /// Starts a model turn with `text` and the host context observed now.
    ///
    /// Returns immediately; the outcome arrives through [`AgentHost::poll`] and the chat panel.
    ///
    /// # Errors
    ///
    /// Fails if a turn is already running, the text is blank, or there is no session.
    pub fn send(&mut self, text: String) -> Result<(), String> {
        if self.busy() {
            return Err("A turn is already running".into());
        }
        if text.trim().is_empty() {
            return Err("Enter a message".into());
        }
        let runtime = self.runtime.clone().ok_or("Connect a provider first")?;
        let session = self.session.clone().ok_or("Connect a provider first")?;
        let cancellation = Cancellation::new();
        let handle = runtime
            .start_turn(TurnRequest {
                session_id: session.clone(),
                text,
                cancellation: cancellation.clone(),
            })
            .map_err(|error| error.to_string())?;
        self.turn = Some(cancellation);
        let sender = self.sender.clone();
        let wake = self.wake.clone();
        self.executor.spawn(async move {
            let result = handle
                .wait()
                .await
                .map_err(|error| (TurnStatus::Failed, error.to_string()));
            let result = result.and_then(|outcome| match &outcome.error {
                Some(error) => Err((outcome.status, error.to_string())),
                None => Ok(outcome.status),
            });
            publish(&sender, &wake, Completion::Turn(session, result));
        });
        Ok(())
    }

    /// Cancels the running turn, if any. The agent also asks the application to cancel the turn's
    /// current request; the turn still ends through [`AgentHost::poll`].
    pub fn stop_turn(&self) {
        if let Some(turn) = &self.turn {
            turn.cancel();
        }
    }

    /// Probes the provider in the background; the result arrives through [`AgentHost::poll`].
    ///
    /// # Errors
    ///
    /// Fails if a check is already running or there is no session.
    pub fn check(&mut self) -> Result<(), String> {
        if self.checking {
            return Err("A connection check is already running".into());
        }
        let runtime = self.runtime.clone().ok_or("Connect a provider first")?;
        let session = self.session.clone().ok_or("Connect a provider first")?;
        self.checking = true;
        self.provider_status = LocalizedText::new("Checking...", "正在检测…").into();
        let sender = self.sender.clone();
        let wake = self.wake.clone();
        self.executor.spawn_blocking(move || {
            let result = runtime
                .check_provider(&session)
                .map_err(|error| error.to_string());
            publish(&sender, &wake, Completion::Check(session, result));
        });
        Ok(())
    }

    /// Applies finished turns and checks. Call it on the UI thread once per frame.
    pub fn poll(&mut self) {
        while let Ok(completion) = self.receiver.try_recv() {
            match completion {
                Completion::Turn(session, result) if self.session.as_ref() == Some(&session) => {
                    self.turn = None;
                    self.status = Some(turn_status_text(result));
                }
                Completion::Check(session, result) if self.session.as_ref() == Some(&session) => {
                    self.checking = false;
                    self.provider_status = provider_status_text(result);
                }
                Completion::Models(request, choice, result)
                    if self.models_request == request && self.models_for == Some(choice) =>
                {
                    self.loading_models = false;
                    match result {
                        Ok(None) => {
                            self.models.clear();
                            self.models_status = Some(
                                LocalizedText::new(
                                    "The provider cannot list models",
                                    "服务商不支持列出模型",
                                )
                                .into(),
                            );
                        }
                        Ok(Some(models)) if models.is_empty() => {
                            self.models.clear();
                            self.models_status = Some(
                                LocalizedText::new(
                                    "The provider listed no models",
                                    "服务商未列出任何模型",
                                )
                                .into(),
                            );
                        }
                        Ok(Some(models)) => {
                            self.models_status = Some(model_count(models.len()));
                            self.models = models;
                        }
                        Err(error) => {
                            self.models.clear();
                            self.models_status = Some(LocalizedDynamicText::new(
                                format!("Models: {error}"),
                                format!("模型：{error}"),
                            ));
                        }
                    }
                }
                // The user connected or switched again meanwhile; older answers are stale.
                _ => {}
            }
        }
    }
}

/// Queues a completion for the UI thread and wakes it, so the result is seen without waiting for
/// other input.
fn publish(sender: &mpsc::Sender<Completion>, wake: &WakeCallback, completion: Completion) {
    if sender.send(completion).is_err() {
        eprintln!("Application closed before host operation completion");
    }
    wake();
}

fn turn_status_text(result: Result<TurnStatus, (TurnStatus, String)>) -> LocalizedDynamicText {
    match result {
        Ok(status) => turn_status(status).into(),
        Err((status, error)) => {
            eprintln!("{error}");
            let label = turn_status(status);
            LocalizedDynamicText::new(
                format!("Error: {}: {error}", label.english),
                format!("错误：{}：{error}", label.chinese),
            )
        }
    }
}

fn model_count(count: usize) -> LocalizedDynamicText {
    if count == 1 {
        LocalizedText::new("1 model listed", "已列出 1 个模型").into()
    } else {
        LocalizedDynamicText::new(
            format!("{count} models listed"),
            format!("已列出 {count} 个模型"),
        )
    }
}

/// The interface text for a turn status.
fn turn_status(status: TurnStatus) -> LocalizedText {
    match status {
        TurnStatus::Thinking
        | TurnStatus::Streaming
        | TurnStatus::AwaitingHost
        | TurnStatus::Repairing => LocalizedText::new("Running", "运行中"),
        TurnStatus::Succeeded => LocalizedText::new("Succeeded", "成功"),
        TurnStatus::Failed => LocalizedText::new("Failed", "失败"),
        TurnStatus::Cancelled => LocalizedText::new("Cancelled", "已取消"),
        TurnStatus::TimedOut => LocalizedText::new("TimedOut", "已超时"),
        TurnStatus::BudgetExceeded => LocalizedText::new("BudgetExceeded", "超出预算"),
    }
}

/// The interface text for a provider health check result.
///
/// `None` means the provider adapter has no health check to run.
fn provider_status_text(result: Result<Option<ProviderStatus>, String>) -> LocalizedDynamicText {
    match result {
        Ok(status) => match status {
            Some(ProviderStatus::Ready) => LocalizedText::new("Ready", "可用"),
            Some(ProviderStatus::Unreachable) => LocalizedText::new("Unreachable", "无法连接"),
            Some(ProviderStatus::Unauthorized) => LocalizedText::new("Unauthorized", "认证失败"),
            Some(ProviderStatus::ModelMissing) => LocalizedText::new("ModelMissing", "模型不存在"),
            Some(ProviderStatus::RateLimited) => LocalizedText::new("RateLimited", "请求过于频繁"),
            None => LocalizedText::new("Not checked", "未检测"),
        }
        .into(),
        Err(error) => {
            eprintln!("{error}");
            LocalizedDynamicText::new(format!("Error: {error}"), format!("错误：{error}"))
        }
    }
}

#[cfg(test)]
mod tests {
    use combosight_utils::i18n::Language;

    use super::*;

    fn host() -> (AgentHost, tokio::runtime::Runtime) {
        let executor = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        let wake: WakeCallback = Arc::new(|| {});
        let host = AgentHost::new(executor.handle().clone(), wake).unwrap();
        (host, executor)
    }

    #[test]
    fn a_stale_model_answer_is_ignored() {
        let (mut host, _executor) = host();
        host.models_for = Some(ProviderChoice::Ollama);
        host.models_request = 2;
        host.loading_models = true;
        host.models_status = Some(LocalizedText::new("Loading models...", "正在加载模型…").into());

        host.sender
            .send(Completion::Models(
                1,
                ProviderChoice::Ollama,
                Ok(Some(vec!["stale".into()])),
            ))
            .unwrap();
        host.poll();
        assert!(host.models.is_empty());
        assert!(host.loading_models);

        host.sender
            .send(Completion::Models(
                2,
                ProviderChoice::Ollama,
                Ok(Some(vec!["current".into()])),
            ))
            .unwrap();
        host.poll();
        assert_eq!(host.models, ["current"]);
        assert!(!host.loading_models);
        assert_eq!(
            host.models_status,
            Some(LocalizedText::new("1 model listed", "已列出 1 个模型").into())
        );
    }

    #[test]
    fn a_provider_without_model_listing_is_reported() {
        let (mut host, _executor) = host();
        host.models_for = Some(ProviderChoice::Ollama);
        host.models_request = 1;
        host.loading_models = true;

        host.sender
            .send(Completion::Models(1, ProviderChoice::Ollama, Ok(None)))
            .unwrap();
        host.poll();
        assert_eq!(
            host.models_status,
            Some(
                LocalizedText::new("The provider cannot list models", "服务商不支持列出模型")
                    .into()
            )
        );
    }

    #[test]
    fn host_completion_errors_keep_their_details_as_errors() {
        let (mut host, _executor) = host();
        host.session = Some("session".into());
        host.checking = true;
        host.sender
            .send(Completion::Check(
                "session".into(),
                Err("connection failed".into()),
            ))
            .unwrap();
        host.sender
            .send(Completion::Turn(
                "session".into(),
                Err((TurnStatus::Failed, "turn failed".into())),
            ))
            .unwrap();
        host.poll();

        assert!(!host.checking);
        assert_eq!(
            host.provider_status,
            LocalizedDynamicText::new("Error: connection failed", "错误：connection failed")
        );
        assert_eq!(
            host.status,
            Some(LocalizedDynamicText::new(
                "Error: Failed: turn failed",
                "错误：失败：turn failed",
            ))
        );
    }

    #[test]
    fn model_statuses_keep_translations_and_arguments() {
        let (mut host, _executor) = host();
        host.models_for = Some(ProviderChoice::Ollama);
        host.models_request = 1;

        for (result, expected) in [
            (
                Ok(Some(vec!["first".into(), "second".into()])),
                LocalizedDynamicText::new("2 models listed", "已列出 2 个模型"),
            ),
            (
                Ok(Some(vec![])),
                LocalizedText::new("The provider listed no models", "服务商未列出任何模型").into(),
            ),
            (
                Err("connection failed".into()),
                LocalizedDynamicText::new("Models: connection failed", "模型：connection failed"),
            ),
        ] {
            host.sender
                .send(Completion::Models(1, ProviderChoice::Ollama, result))
                .unwrap();
            host.poll();
            assert_eq!(host.models_status, Some(expected));
        }
    }

    #[test]
    fn stored_statuses_follow_language_changes() {
        Language::English.set();
        let host_status = turn_status_text(Ok(TurnStatus::Succeeded));
        let provider_status = provider_status_text(Ok(Some(ProviderStatus::Ready)));
        let error_status = turn_status_text(Err((TurnStatus::Failed, "connection failed".into())));

        assert_eq!(host_status.render(), "Succeeded");
        assert_eq!(provider_status.render(), "Ready");
        assert_eq!(error_status.render(), "Error: Failed: connection failed");

        Language::Chinese.set();
        assert_eq!(host_status.render(), "成功");
        assert_eq!(provider_status.render(), "可用");
        assert_eq!(error_status.render(), "错误：失败：connection failed");
        Language::English.set();
    }
}
