//! Provider-neutral streaming contract and a deterministic offline provider.
//!
//! [`ModelProvider`] and [`ModelStream`] are object-safe traits expressed only in `std::task` terms
//! (`Poll` and `Context`), so a host can implement them without an async runtime. A stream yields
//! text, reasoning, and tool-call fragments, then one authoritative [`ModelEvent::Finished`]
//! response, then `None`; it must not block the thread, and dropping it must release the underlying
//! request. Model diagnostics include the normalized requests and responses, never HTTP headers or
//! provider configuration. See [`ModelProvider`] for implementing a custom adapter.

use std::collections::VecDeque;
use std::fmt;
use std::future::Future;
use std::pin::pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value as Json;

use crate::cancellation::Cancellation;

/// A tool the model may call, described the way the provider receives it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    /// JSON Schema for the call's arguments object; providers receive it unmodified.
    pub parameters: Json,
}

/// A complete, parsed tool call from a model's final response.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolCall {
    /// Provider-assigned ID; an [`InputItem::FunctionCallOutput`] refers to it through `call_id`.
    pub id: String,
    pub name: String,
    pub arguments: Json,
}

/// One item in the Responses API `input` array sent to a model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum InputItem {
    /// A user or assistant message in the conversation.
    Message { role: String, content: String },
    /// A tool call previously issued by the model.
    FunctionCall {
        call_id: String,
        name: String,
        /// JSON-encoded object string, as required by the Responses API.
        arguments: String,
    },
    /// The outcome of one tool call, answering the [`FunctionCall`](Self::FunctionCall) with the
    /// same `call_id`.
    FunctionCallOutput { call_id: String, output: String },
    /// A provider-native reasoning item preserved verbatim from an earlier response.
    Reasoning {
        #[serde(flatten)]
        fields: serde_json::Map<String, Json>,
    },
}

impl InputItem {
    /// Builds a user message item.
    pub fn user(text: impl Into<String>) -> Self {
        Self::Message {
            role: "user".into(),
            content: text.into(),
        }
    }

    /// Builds an assistant message item.
    pub fn assistant(text: impl Into<String>) -> Self {
        Self::Message {
            role: "assistant".into(),
            content: text.into(),
        }
    }

    /// Builds a function-call item from a [`ToolCall`].
    pub fn function_call(call: &ToolCall) -> Self {
        Self::FunctionCall {
            call_id: call.id.clone(),
            name: call.name.clone(),
            arguments: call.arguments.to_string(),
        }
    }

    /// Builds a function-call output item from a JSON result.
    pub fn function_call_output(call_id: impl Into<String>, result: &Json) -> Self {
        Self::FunctionCallOutput {
            call_id: call_id.into(),
            output: result.to_string(),
        }
    }
}

/// Sampling and length controls for one request. `None` leaves the choice to the provider.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GenerationSettings {
    /// The bundled adapters accept only finite values from 0.0 to 2.0. Some models, such as
    /// OpenAI's reasoning models, reject a non-default value.
    pub temperature: Option<f32>,
    /// Upper bound on generated tokens; the bundled adapters reject zero.
    pub max_output_tokens: Option<u32>,
}

/// A normalized, provider-neutral Responses API request to generate the next assistant turn.
#[derive(Clone)]
pub struct ModelRequest {
    /// Model to generate with. Bundled adapters reject an empty name.
    pub model: String,
    /// System/developer instructions sent in the Responses API `instructions` field.
    pub instructions: String,
    /// Ordered conversation items sent in the Responses API `input` array.
    pub input: Vec<InputItem>,
    pub tools: Vec<ToolDefinition>,
    pub generation_settings: GenerationSettings,
    /// Cancelling it must end the stream with a `Cancelled` error. A stream observes the token
    /// but never cancels it.
    pub cancellation: Cancellation,
    /// Limit for the whole stream, from its creation to the end of the response body.
    pub timeout: Duration,
}

/// Token counts as reported by the provider.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

/// The authoritative result of one model request, delivered in [`ModelEvent::Finished`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ModelResponse {
    pub text: String,
    /// Empty when the provider exposes no reasoning or none was produced.
    pub reasoning: String,
    /// Only complete calls whose arguments parsed; never derived from the text.
    pub tool_calls: Vec<ToolCall>,
    /// Provider-native reasoning items returned in `response.output`, preserved verbatim in the
    /// transcript for subsequent calls.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasoning_items: Vec<InputItem>,
    /// The provider's own finish status or incomplete reason, such as `completed` or
    /// `max_output_tokens`.
    pub finish_reason: String,
    /// `None` when the provider did not report usage.
    pub usage: Option<Usage>,
}

/// One item yielded by a [`ModelStream`].
#[derive(Clone, Debug)]
pub enum ModelEvent {
    /// A piece of the reply text, in order.
    TextDelta(String),
    /// A piece of the model's reasoning, in order.
    ReasoningDelta(String),
    /// A diagnostic fragment of tool-call arguments. Only the complete calls in
    /// [`ModelEvent::Finished`] ever become requests.
    ToolCallDelta {
        /// Position of the call within the response.
        index: usize,
        /// Raw argument text; usually not valid JSON on its own.
        fragment: String,
    },
    /// The final response. It is the last event of a successful stream.
    Finished(ModelResponse),
}

/// What kind of failure a [`ModelError`] describes.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, Eq, PartialEq)]
pub enum ModelErrorKind {
    /// The connection failed or the body could not be read.
    Network,
    /// The provider is throttling requests.
    RateLimit,
    /// The provider rejected the credentials.
    Authentication,
    /// The request was invalid, either locally or according to the provider.
    InvalidRequest,
    /// The provider's response was malformed or broke the streaming contract.
    InvalidResponse,
    /// The provider's server failed (HTTP 5xx), which is usually transient.
    ServerError,
    /// The provider reported an error of its own, or answered with an unexpected status.
    Provider,
    /// The request's cancellation token fired.
    Cancelled,
    /// The request's time limit expired.
    Timeout,
    /// A fault inside the agent rather than the provider.
    Internal,
}

impl ModelErrorKind {
    /// Whether repeating the same request might succeed.
    pub fn is_retryable(self) -> bool {
        matches!(
            self,
            Self::Network | Self::RateLimit | Self::ServerError | Self::Timeout
        )
    }
}

/// A classified failure from a provider or stream.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelError {
    pub kind: ModelErrorKind,
    /// Bundled adapters never include URLs, headers, or HTTP bodies in it.
    pub message: String,
}

impl ModelError {
    /// Creates an error of the given kind.
    pub fn new(kind: ModelErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)
    }
}

impl std::error::Error for ModelError {}

/// A provider response stream, driven by the agent's internal worker threads.
///
/// Implement `poll_next` with `std::task` only—no async runtime is required. Returning `Pending`
/// parks the turn task; wake the context's waker when progress is possible, or rely on the agent
/// to wake the task on cancellation and deadline expiry. Poll implementations must not block the
/// thread for long, because it is a worker shared by the turns of every session. A stream may be
/// polled from a different worker each time, which is why it must be `Send`. Dropping a stream
/// must release/cancel the underlying provider request.
pub trait ModelStream: Send {
    /// Yields the next event, an error, or `None` once the stream has ended.
    ///
    /// A successful stream ends with one [`ModelEvent::Finished`] and then `None`.
    fn poll_next(&mut self, cx: &mut Context<'_>) -> Poll<Option<Result<ModelEvent, ModelError>>>;
}

/// The result of a provider health check.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ProviderStatus {
    /// The provider is reachable and serves the requested model.
    Ready,
    /// The connection to the provider failed.
    Unreachable,
    /// The provider rejected the credentials.
    Unauthorized,
    /// The provider is reachable but does not serve the requested model.
    ModelMissing,
    /// The provider is throttling requests.
    RateLimited,
}

/// Implement in the host or an adapter crate; sessions accept any provider using this contract.
#[cfg_attr(test, mockall::automock)]
pub trait ModelProvider: Send + Sync {
    /// A stable identifier for this adapter, such as `deepseek`.
    fn id(&self) -> &str;
    /// Validates the request and returns a stream for it.
    ///
    /// Construction must not perform I/O or block; connecting happens when the stream is first
    /// polled. Invalid settings are reported here as `InvalidRequest` errors.
    fn stream(&self, request: ModelRequest) -> Result<Box<dyn ModelStream>, ModelError>;
    /// Lists the model IDs the provider currently serves, for hosts that offer a model picker.
    ///
    /// Bundled adapters block the calling thread on network I/O, so hosts should not call it from
    /// a UI loop. An adapter that cannot list its models returns `None`. The backend may list
    /// models that cannot serve Responses API requests, so hosts should let users choose rather
    /// than selecting an entry automatically.
    fn models(&self) -> Result<Option<Vec<String>>, ModelError> {
        Ok(None)
    }
    /// Reports whether the provider can serve `model`, or `None` when the adapter has no health
    /// check.
    ///
    /// May block the calling thread on network I/O, so hosts should not call it from a UI loop.
    fn check(&self, _model: &str) -> Result<Option<ProviderStatus>, ModelError> {
        Ok(None)
    }
}

/// Parks the current thread until the stream yields its next event or ends.
///
/// A convenience for tests and tools that consume a [`ModelStream`] outside the agent's threads;
/// it must not be called on one of them or inside async contexts.
pub fn next_event_blocking(stream: &mut dyn ModelStream) -> Option<Result<ModelEvent, ModelError>> {
    block_on(std::future::poll_fn(|cx| stream.poll_next(cx)))
}

struct ThreadWaker(Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

/// Parks the calling thread until `future` completes. Provides no reactor or timers; for
/// synchronous helpers such as [`next_event_blocking`] and provider probes only. Never call it on
/// a Tokio worker thread.
pub(crate) fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    let waker = Waker::from(Arc::new(ThreadWaker(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        if let Poll::Ready(output) = future.as_mut().poll(&mut cx) {
            return output;
        }
        // `unpark` before `park` leaves a token, so a wake between `poll` and here is not lost;
        // spurious returns just poll again.
        std::thread::park();
    }
}

/// The prepared output of one scripted model request.
pub struct Script {
    /// Yielded in order. A script should end with [`ModelEvent::Finished`] unless it exercises
    /// an error or a truncated stream.
    pub events: Vec<Result<ModelEvent, ModelError>>,
    /// Real-time pause before each event, including the first. Zero delivers events immediately.
    pub delay: Duration,
}

impl Script {
    /// A script that yields only the final response, immediately.
    pub fn response(response: ModelResponse) -> Self {
        Self {
            events: vec![Ok(ModelEvent::Finished(response))],
            delay: Duration::ZERO,
        }
    }
}

/// Scripts are consumed in request order, including across sessions.
pub struct ScriptedProvider {
    scripts: Mutex<VecDeque<Script>>,
    requests: Mutex<Vec<ModelRequest>>,
}

impl ScriptedProvider {
    /// Creates a provider that serves `scripts` in order, one per request.
    ///
    /// A request made after the scripts run out fails with an `InvalidRequest` error.
    pub fn new(scripts: impl IntoIterator<Item = Script>) -> Self {
        Self {
            scripts: Mutex::new(scripts.into_iter().collect()),
            requests: Mutex::new(vec![]),
        }
    }

    /// Returns every request received so far, oldest first.
    ///
    /// Fails only if an internal lock was poisoned.
    pub fn requests(&self) -> Result<Vec<ModelRequest>, ModelError> {
        self.requests
            .lock()
            .map(|requests| requests.clone())
            .map_err(|_| ModelError::new(ModelErrorKind::Internal, "mock request lock poisoned"))
    }
}

impl ModelProvider for ScriptedProvider {
    fn id(&self) -> &str {
        "scripted"
    }

    fn stream(&self, request: ModelRequest) -> Result<Box<dyn ModelStream>, ModelError> {
        let cancellation = request.cancellation.clone();
        // `None` when the timeout overflows `Instant`, which means no deadline.
        let deadline = Instant::now().checked_add(request.timeout);
        self.requests
            .lock()
            .map_err(|_| ModelError::new(ModelErrorKind::Internal, "mock request lock poisoned"))?
            .push(request);
        let script = self
            .scripts
            .lock()
            .map_err(|_| ModelError::new(ModelErrorKind::Internal, "mock script lock poisoned"))?
            .pop_front()
            .ok_or_else(|| {
                ModelError::new(ModelErrorKind::InvalidRequest, "mock script exhausted")
            })?;
        Ok(Box::new(ScriptStream {
            events: script.events.into(),
            delay: script.delay,
            cancellation,
            deadline,
            next_ready_at: Instant::now().checked_add(script.delay),
            terminal: false,
        }))
    }

    fn check(&self, _model: &str) -> Result<Option<ProviderStatus>, ModelError> {
        Ok(Some(ProviderStatus::Ready))
    }
}

/// The [`ModelStream`] that replays one [`Script`].
struct ScriptStream {
    events: VecDeque<Result<ModelEvent, ModelError>>,
    delay: Duration,
    cancellation: Cancellation,
    deadline: Option<Instant>,
    /// When the next event becomes available; scripted delays elapse between events.
    next_ready_at: Option<Instant>,
    terminal: bool,
}

impl ModelStream for ScriptStream {
    fn poll_next(&mut self, cx: &mut Context<'_>) -> Poll<Option<Result<ModelEvent, ModelError>>> {
        if self.terminal {
            return Poll::Ready(None);
        }
        if self.cancellation.is_cancelled() {
            self.terminal = true;
            return Poll::Ready(Some(Err(ModelError::new(
                ModelErrorKind::Cancelled,
                "provider request cancelled",
            ))));
        }
        if let Some(ready_at) = self.next_ready_at
            && Instant::now() < ready_at
        {
            // Cancellation needs no waker here because the agent wakes the task itself. The
            // 1 ms floor avoids a zero-length timer re-polling in a tight loop.
            let wait = match self.deadline {
                Some(deadline) => ready_at
                    .min(deadline)
                    .saturating_duration_since(Instant::now()),
                None => ready_at.saturating_duration_since(Instant::now()),
            };
            crate::time::wake_after(wait.max(Duration::from_millis(1)), cx.waker().clone());
            return Poll::Pending;
        }
        if self
            .deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            self.terminal = true;
            return Poll::Ready(Some(Err(ModelError::new(
                ModelErrorKind::Timeout,
                "provider request timed out",
            ))));
        }
        // The delay restarts after each event so it separates consecutive events.
        self.next_ready_at = Some(Instant::now() + self.delay);
        match self.events.pop_front() {
            Some(event) => Poll::Ready(Some(event)),
            None => Poll::Ready(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn block_on_parks_until_woken_from_another_thread() {
        let (tx, rx) = tokio::sync::oneshot::channel();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            tx.send(7).unwrap();
        });
        assert_eq!(block_on(rx).unwrap(), 7);
    }

    #[test]
    fn a_provider_without_model_listing_returns_none() {
        let provider = ScriptedProvider::new([]);
        assert_eq!(provider.models().unwrap(), None);
    }
}
