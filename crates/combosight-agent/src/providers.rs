//! Bundled model provider adapters implementing the public [`crate::model`] contract.
//!
//! One adapter per service — [`OpenAiProvider`], [`DeepSeekProvider`], and [`OllamaProvider`] —
//! each speaking the stateless OpenAI Responses API (`POST /responses` with `store: false`). There
//! is no generic "OpenAI-compatible endpoint" adapter to configure. The host reads any environment
//! variables or API keys; the library never does. The bundled transport, built on `reqwest` and
//! `rustls`, runs requests on the active Tokio runtime (falling back to a lazy shared runtime when
//! called from a non-Tokio thread), so hosts need no async runtime, and [`HttpClient`] lets tests
//! inject their own transport.
//!
//! Protocol references: <https://platform.openai.com/docs/api-reference/responses>,
//! <https://api-docs.deepseek.com/guides/responses_api/>, and
//! <https://docs.ollama.com/api/openai-compatibility>.

mod deepseek;
mod ollama;
mod openai;

pub use deepseek::{DeepSeekConfig, DeepSeekProvider};
pub use ollama::{OllamaConfig, OllamaProvider};
pub use openai::{OpenAiConfig, OpenAiProvider};

use std::collections::{BTreeSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use reqwest::Url;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::cancellation::{Cancellation, WaitCancelled};
use crate::model::{
    InputItem, ModelError, ModelErrorKind, ModelEvent, ModelProvider, ModelRequest, ModelResponse,
    ModelStream, ProviderStatus, ToolCall, ToolDefinition, Usage, block_on,
};
use crate::time::{Clock, Sleep, SystemClock};

/// The default request limit shared by the bundled adapters.
pub(crate) const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);

/// The default wire-response limit shared by the bundled adapters.
pub(crate) const DEFAULT_MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

/// The HTTP methods the bundled adapters use.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HttpMethod {
    Get,
    Post,
}

/// A request handed to an [`HttpClient`].
#[derive(Clone)]
pub struct HttpRequest {
    pub method: HttpMethod,
    /// An absolute URL.
    pub url: String,
    /// Header name and value pairs, sent in order.
    pub headers: Vec<(String, String)>,
    pub body: Option<Vec<u8>>,
    /// Limit for the whole exchange through the end of the response body. Clients report
    /// expiry as [`HttpTransportError::Timeout`].
    pub timeout: Duration,
    /// Clients report a fired token as [`HttpTransportError::Cancelled`] and stop the request.
    pub cancellation: Cancellation,
}

/// A transport-level failure. It deliberately carries no URL, header, or body data.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HttpTransportError {
    /// The request's cancellation token fired.
    Cancelled,
    /// The request's timeout elapsed.
    Timeout,
    /// The connection could not be established.
    Unreachable,
    /// Any other failure, including a failed read of the response body.
    Network,
}

/// A one-shot HTTP request in flight, resolved when polled by the agent's event loop or a
/// synchronous convenience such as [`ModelProvider::models`].
pub type HttpSendFuture =
    Pin<Box<dyn Future<Output = Result<HttpResponse, HttpTransportError>> + Send>>;

/// A response body read in chunks as the provider streams it. Returning `Pending` parks the
/// caller; the connection stays open until the body ends or the stream is dropped.
pub trait HttpBody: Send {
    /// Copies the next bytes into `buffer` and returns how many were written.
    ///
    /// `Ok(0)` means the body has ended. A chunk larger than `buffer` is delivered over several
    /// calls without loss.
    fn poll_read_chunk(
        &mut self,
        cx: &mut Context<'_>,
        buffer: &mut [u8],
    ) -> Poll<Result<usize, HttpTransportError>>;
}

/// The head of an HTTP response, with its body still to be read.
pub struct HttpResponse {
    /// The numeric HTTP status code.
    pub status: u16,
    /// The raw `Content-Type` header value, or `None` if the server sent none.
    pub content_type: Option<String>,
    pub body: Box<dyn HttpBody>,
}

/// Pluggable HTTP transport used by the bundled providers.
///
/// Keeping HTTP I/O behind an object-safe trait lets tests inject mock responses without opening
/// sockets, and lets hosts with custom network stacks supply their own transport. Implementations
/// return a future instead of blocking; the agent drives it on its internal event loop.
#[cfg_attr(test, mockall::automock)]
pub trait HttpClient: Send + Sync {
    /// Starts `request` and returns a future that resolves once the response head arrives.
    ///
    /// The body is read afterwards through [`HttpResponse::body`]. Dropping the future before it
    /// resolves abandons the request.
    fn send(&self, request: HttpRequest) -> HttpSendFuture;
}

/// Default [`HttpClient`] backed by `reqwest` and `rustls`, with redirects and retries disabled.
#[derive(Clone)]
pub struct ReqwestHttpClient {
    client: reqwest::Client,
}

impl ReqwestHttpClient {
    /// Builds a client with its own connection pool.
    ///
    /// # Panics
    ///
    /// Panics if the TLS backend cannot initialize.
    pub fn new() -> Self {
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("reqwest TLS backend should initialize");
        Self { client }
    }
}

impl Default for ReqwestHttpClient {
    fn default() -> Self {
        Self::new()
    }
}

impl HttpClient for ReqwestHttpClient {
    fn send(&self, request: HttpRequest) -> HttpSendFuture {
        // Fail fast without touching the I/O runtime.
        if request.cancellation.is_cancelled() {
            return Box::pin(async { Err(HttpTransportError::Cancelled) });
        }
        if request.timeout.is_zero() {
            return Box::pin(async { Err(HttpTransportError::Timeout) });
        }
        let method = match request.method {
            HttpMethod::Get => reqwest::Method::GET,
            HttpMethod::Post => reqwest::Method::POST,
        };
        let mut builder = self
            .client
            .request(method, &request.url)
            .timeout(request.timeout);
        for (name, value) in &request.headers {
            builder = builder.header(name.as_str(), value.as_str());
        }
        if let Some(body) = request.body {
            builder = builder.body(body);
        }
        let cancellation = request.cancellation;
        // Spawn on the active Tokio runtime (or the crate's fallback runtime when called outside
        // Tokio) so the request observes cancellation independently of the caller's polling.
        let handle = crate::runtime::fallback_tokio_handle();
        let task = handle.spawn(async move {
            let mut cancelled = cancellation.cancelled();
            let mut send = Box::pin(builder.send());
            let sent = std::future::poll_fn(|cx| {
                // Checked before the send so cancellation wins when both are ready.
                if Pin::new(&mut cancelled).poll(cx).is_ready() {
                    return Poll::Ready(Err(HttpTransportError::Cancelled));
                }
                match send.as_mut().poll(cx) {
                    Poll::Ready(result) => Poll::Ready(result.map_err(classify_reqwest_error)),
                    Poll::Pending => Poll::Pending,
                }
            })
            .await;
            let response = sent?;
            let status = response.status().as_u16();
            let content_type = response
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned);
            Ok(HttpResponse {
                status,
                content_type,
                body: Box::new(ReqwestBody {
                    response,
                    pending: Vec::new(),
                    cancelled: cancellation.cancelled(),
                    cancellation,
                }),
            })
        });
        Box::pin(PendingRequest { task })
    }
}

/// Awaits a request running on Tokio and aborts it if the caller gives up first.
struct PendingRequest {
    task: tokio::task::JoinHandle<Result<HttpResponse, HttpTransportError>>,
}

impl Future for PendingRequest {
    type Output = Result<HttpResponse, HttpTransportError>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.task)
            .poll(cx)
            // A join error means the task panicked or the I/O runtime went away.
            .map(|joined| joined.unwrap_or(Err(HttpTransportError::Network)))
    }
}

impl Drop for PendingRequest {
    fn drop(&mut self) {
        self.task.abort();
    }
}

struct ReqwestBody {
    response: reqwest::Response,
    /// Bytes from a chunk that exceeded the caller's buffer, served first on the next read.
    pending: Vec<u8>,
    cancellation: Cancellation,
    cancelled: WaitCancelled,
}

impl HttpBody for ReqwestBody {
    fn poll_read_chunk(
        &mut self,
        cx: &mut Context<'_>,
        buffer: &mut [u8],
    ) -> Poll<Result<usize, HttpTransportError>> {
        // Polling `cancelled` registers this caller's waker, so a cancel interrupts a read that is
        // pending on the network; `is_cancelled` covers a token that fired before the first poll.
        if self.cancellation.is_cancelled() || Pin::new(&mut self.cancelled).poll(cx).is_ready() {
            return Poll::Ready(Err(HttpTransportError::Cancelled));
        }
        while self.pending.is_empty() {
            // `chunk` borrows the response for its future's lifetime, so the future is created
            // and polled inline. Dropping it between polls loses nothing because reading a frame
            // is cancel-safe: the response keeps its stream position.
            let mut chunk = Box::pin(self.response.chunk());
            match chunk.as_mut().poll(cx) {
                Poll::Ready(Ok(Some(bytes))) => self.pending.extend_from_slice(&bytes),
                Poll::Ready(Ok(None)) => return Poll::Ready(Ok(0)),
                Poll::Ready(Err(error)) => return Poll::Ready(Err(classify_reqwest_error(error))),
                Poll::Pending => return Poll::Pending,
            }
            if self.cancellation.is_cancelled() {
                return Poll::Ready(Err(HttpTransportError::Cancelled));
            }
        }
        let count = self.pending.len().min(buffer.len());
        buffer[..count].copy_from_slice(&self.pending[..count]);
        self.pending.drain(..count);
        Poll::Ready(Ok(count))
    }
}

fn classify_reqwest_error(error: reqwest::Error) -> HttpTransportError {
    if error.is_timeout() {
        HttpTransportError::Timeout
    } else if error.is_connect() {
        HttpTransportError::Unreachable
    } else {
        HttpTransportError::Network
    }
}

/// The endpoint, transport, clock, and limits every bundled adapter shares.
///
/// This is private plumbing, not a provider abstraction: the adapters differ in credentials, wire
/// body, and reasoning rules, and only agree on how a chat-completions exchange is carried out.
struct Endpoint {
    client: Arc<dyn HttpClient>,
    clock: Arc<dyn Clock>,
    base: Url,
    timeout: Duration,
    max_response_bytes: usize,
}

impl Endpoint {
    /// Validates the base URL and limits without touching the network.
    fn new(
        base_url: &str,
        timeout: Duration,
        max_response_bytes: usize,
        client: Arc<dyn HttpClient>,
        clock: Arc<dyn Clock>,
    ) -> Result<Self, ModelError> {
        let base = Url::parse(&format!("{}/", base_url.trim_end_matches('/')))
            .map_err(|_| invalid_request("invalid provider base URL"))?;
        if !matches!(base.scheme(), "http" | "https")
            || base.host_str().is_none()
            || !base.username().is_empty()
            || base.password().is_some()
            || base.query().is_some()
            || base.fragment().is_some()
        {
            return Err(invalid_request(
                "provider URL must be HTTP(S), without credentials, query, or fragment",
            ));
        }
        // The deadline sum is checked here so later `now() + timeout` arithmetic cannot overflow.
        if timeout.is_zero()
            || clock.now().checked_add(timeout).is_none()
            || max_response_bytes == 0
        {
            return Err(invalid_request(
                "provider timeout and response byte limit must be positive",
            ));
        }
        Ok(Self {
            client,
            clock,
            base,
            timeout,
            max_response_bytes,
        })
    }

    fn url(&self, path: &str) -> Result<Url, ModelError> {
        self.base
            .join(path)
            .map_err(|_| invalid_request("invalid endpoint URL"))
    }

    /// Builds the streaming Responses API request for `body`; it connects lazily on the first poll.
    fn responses_stream(
        &self,
        request: ModelRequest,
        body: Value,
        mut headers: Vec<(String, String)>,
    ) -> Result<Box<dyn ModelStream>, ModelError> {
        let body = serde_json::to_vec(&body)
            .map_err(|_| invalid_request("failed to serialize request body"))?;
        let url = self.url("responses")?.to_string();
        headers.push(("Accept".into(), "text/event-stream".into()));
        headers.push(("Content-Type".into(), "application/json".into()));
        Ok(Box::new(ResponsesStream::new(
            self.client.clone(),
            self.clock.clone(),
            url,
            headers,
            body,
            request.cancellation,
            // The stricter of the caller's and the provider's limits wins.
            request.timeout.min(self.timeout),
            self.max_response_bytes,
        )?))
    }

    /// The model IDs the endpoint serves. An unreachable, unauthorized, or rate-limited endpoint is
    /// reported as an error of the matching kind rather than an empty list.
    fn model_ids(&self, headers: &[(String, String)]) -> Result<Vec<String>, ModelError> {
        match self.fetch_models(headers)? {
            FetchedModels::Models(models) => Ok(models),
            FetchedModels::Status(status) => Err(models_status_error(status)),
        }
    }

    /// Whether the endpoint serves `model`, as a health-check status.
    fn status(
        &self,
        model: &str,
        headers: &[(String, String)],
    ) -> Result<ProviderStatus, ModelError> {
        Ok(match self.fetch_models(headers)? {
            FetchedModels::Models(models) if models.iter().any(|id| id == model) => {
                ProviderStatus::Ready
            }
            FetchedModels::Models(_) => ProviderStatus::ModelMissing,
            FetchedModels::Status(status) => status,
        })
    }

    /// A model-list response, or the provider status that stopped it. The outer error is a failure
    /// to talk to the endpoint; the inner status is something `check` surfaces as a status.
    fn fetch_models(&self, headers: &[(String, String)]) -> Result<FetchedModels, ModelError> {
        let deadline = self
            .clock
            .now()
            .checked_add(self.timeout)
            .ok_or_else(|| invalid_request("provider check timeout is too large"))?;
        let mut response = match block_on(self.client.send(HttpRequest {
            method: HttpMethod::Get,
            url: self.url("models")?.to_string(),
            headers: headers.to_vec(),
            body: None,
            timeout: self.timeout,
            cancellation: Cancellation::new(),
        })) {
            Ok(response) => response,
            Err(HttpTransportError::Unreachable) => {
                return Ok(FetchedModels::Status(ProviderStatus::Unreachable));
            }
            Err(error) => return Err(transport_error(error)),
        };
        if !(200..300).contains(&response.status) {
            match status_to_provider_status(response.status) {
                Some(status) => return Ok(FetchedModels::Status(status)),
                None => return Err(status_error(response.status)),
            }
        }
        let bytes = self.read_bounded_body(
            &mut *response.body,
            deadline,
            "models response exceeds byte limit",
        )?;
        #[derive(Deserialize)]
        struct Models {
            data: Vec<Model>,
        }
        #[derive(Deserialize)]
        struct Model {
            id: String,
        }
        let models: Models = serde_json::from_slice(&bytes)
            .map_err(|_| invalid_response("invalid models response"))?;
        Ok(FetchedModels::Models(
            models.data.into_iter().map(|model| model.id).collect(),
        ))
    }

    fn read_bounded_body(
        &self,
        body: &mut dyn HttpBody,
        deadline: Instant,
        overflow_message: &str,
    ) -> Result<Vec<u8>, ModelError> {
        let mut bytes = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            if self.clock.now() >= deadline {
                return Err(ModelError::new(
                    ModelErrorKind::Timeout,
                    "provider check timed out",
                ));
            }
            let count = block_on(std::future::poll_fn(|cx| {
                body.poll_read_chunk(cx, &mut chunk)
            }))
            .map_err(|error| match error {
                HttpTransportError::Timeout => {
                    ModelError::new(ModelErrorKind::Timeout, "provider check timed out")
                }
                other => transport_error(other),
            })?;
            if count == 0 {
                return Ok(bytes);
            }
            if count > self.max_response_bytes.saturating_sub(bytes.len()) {
                return Err(invalid_response(overflow_message));
            }
            bytes.extend_from_slice(&chunk[..count]);
        }
    }
}

/// A model-list response, or the provider status that stopped it.
enum FetchedModels {
    Models(Vec<String>),
    Status(ProviderStatus),
}

/// Builds the stateless Responses API request body every bundled adapter sends.
fn responses_body(request: &ModelRequest) -> Result<Value, ModelError> {
    if request.model.trim().is_empty() {
        return Err(invalid_request("a model name is required"));
    }
    if request.timeout.is_zero()
        || request.generation_settings.max_output_tokens == Some(0)
        || request
            .generation_settings
            .temperature
            .is_some_and(|t| !t.is_finite() || !(0.0..=2.0).contains(&t))
    {
        return Err(invalid_request(
            "invalid request timeout or generation settings",
        ));
    }
    if request.input.is_empty() {
        return Err(invalid_request("at least one input item is required"));
    }
    let mut body = json!({
        "model": request.model,
        "input": request.input,
        "stream": true,
        "store": false,
    });
    if !request.instructions.is_empty() {
        body["instructions"] = json!(request.instructions);
    }
    if !request.tools.is_empty() {
        body["tools"] = tools_json(&request.tools);
    }
    if let Some(temperature) = request.generation_settings.temperature {
        body["temperature"] = json!(temperature);
    }
    if let Some(max_tokens) = request.generation_settings.max_output_tokens {
        body["max_output_tokens"] = json!(max_tokens);
    }
    Ok(body)
}

fn tools_json(tools: &[ToolDefinition]) -> Value {
    json!(
        tools
            .iter()
            .map(|tool| json!({
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters
            }))
            .collect::<Vec<_>>()
    )
}

/// Validates an API key and builds the bearer header value, so a key with control characters
/// fails at construction instead of on every request.
fn bearer_header(api_key: &str) -> Result<String, ModelError> {
    if api_key.trim().is_empty() {
        return Err(invalid_request("API key must not be empty"));
    }
    let bearer = format!("Bearer {api_key}");
    reqwest::header::HeaderValue::from_str(&bearer)
        .map_err(|_| invalid_request("invalid API key header"))?;
    Ok(bearer)
}

/// The shared transport and clock a bundled adapter's public constructors use when the host does
/// not inject its own.
fn default_dependencies() -> (Arc<dyn HttpClient>, Arc<dyn Clock>) {
    (
        Arc::new(ReqwestHttpClient::new()),
        Arc::new(SystemClock::new()),
    )
}

struct PendingSend {
    client: Arc<dyn HttpClient>,
    request: HttpRequest,
    exchange: Option<HttpSendFuture>,
}

/// The [`ModelStream`] that reads one Responses API SSE stream.
struct ResponsesStream {
    pending: Option<PendingSend>,
    body: Option<Box<dyn HttpBody>>,
    clock: Arc<dyn Clock>,
    cancellation: Cancellation,
    cancelled: WaitCancelled,
    deadline: Instant,
    deadline_timer: Sleep,
    max_bytes: usize,
    received: usize,
    /// Raw bytes not yet split into lines. Lines are decoded as UTF-8 only once complete, so a
    /// multibyte character split across chunks is never misread.
    buffer: Vec<u8>,
    /// Set after a line ended in `\r`, so the `\n` of a CRLF pair is dropped instead of being
    /// read as a blank line that would end the event early.
    skip_lf: bool,
    /// A byte-order mark is only legal at the very start of the stream.
    first_line: bool,
    /// The `event:` field of the SSE event being assembled, if present.
    event_name: Option<String>,
    /// The `data:` lines of the event being assembled, each terminated by `\n`.
    data: String,
    /// Deltas decoded from one event and not yet handed to the caller.
    events: VecDeque<ModelEvent>,
    /// Completed output items received via `response.output_item.done`, tagged by `output_index`.
    done_items: Vec<(usize, Value)>,
    /// The final response, built up as events arrive.
    result: ModelResponse,
    /// Whether a terminal `response.completed` or `response.incomplete` event was received.
    completed: bool,
    terminal: bool,
}

impl ResponsesStream {
    #[allow(clippy::too_many_arguments)]
    fn new(
        client: Arc<dyn HttpClient>,
        clock: Arc<dyn Clock>,
        url: String,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
        cancellation: Cancellation,
        timeout: Duration,
        max_bytes: usize,
    ) -> Result<Self, ModelError> {
        let deadline = clock
            .now()
            .checked_add(timeout)
            .ok_or_else(|| invalid_request("request timeout is too large"))?;
        Ok(Self {
            pending: Some(PendingSend {
                client,
                request: HttpRequest {
                    method: HttpMethod::Post,
                    url,
                    headers,
                    body: Some(body),
                    timeout,
                    cancellation: cancellation.clone(),
                },
                exchange: None,
            }),
            body: None,
            deadline_timer: Sleep::new(clock.clone(), deadline),
            clock,
            cancelled: cancellation.cancelled(),
            cancellation,
            deadline,
            max_bytes,
            received: 0,
            buffer: vec![],
            skip_lf: false,
            first_line: true,
            event_name: None,
            data: String::new(),
            events: VecDeque::new(),
            done_items: Vec::new(),
            result: ModelResponse::default(),
            completed: false,
            terminal: false,
        })
    }

    fn check_interrupted(&self) -> Result<(), ModelError> {
        if self.cancellation.is_cancelled() {
            return Err(cancelled());
        }
        if self
            .deadline
            .saturating_duration_since(self.clock.now())
            .is_zero()
        {
            return Err(timed_out());
        }
        Ok(())
    }

    /// Registers the caller for cancellation and the deadline before it parks, so the stream
    /// wakes itself even when the transport cannot.
    fn park(&mut self, cx: &mut Context<'_>) -> Poll<Result<ModelEvent, ModelError>> {
        // Non-short-circuiting `|`: both futures must be polled so each one registers the waker.
        let interrupted = Pin::new(&mut self.cancelled).poll(cx).is_ready()
            | Pin::new(&mut self.deadline_timer).poll(cx).is_ready();
        if interrupted {
            cx.waker().wake_by_ref();
        }
        Poll::Pending
    }

    fn poll_event(&mut self, cx: &mut Context<'_>) -> Poll<Result<ModelEvent, ModelError>> {
        loop {
            // Interruption wins over queued events so a cancelled or expired turn ends promptly.
            self.check_interrupted()?;
            // Queued deltas are delivered before more input is read, which keeps wire order.
            if let Some(event) = self.events.pop_front() {
                return Poll::Ready(Ok(event));
            }
            if self.body.is_none() && self.poll_connect(cx)?.is_pending() {
                return self.park(cx);
            }
            if let Some(line) = self.take_line()? {
                if self.handle_line(&line)? {
                    return Poll::Ready(self.finish());
                }
                continue;
            }
            match self.poll_fill(cx)? {
                Poll::Pending => return self.park(cx),
                Poll::Ready(true) => return Poll::Ready(self.finish_at_eof()),
                Poll::Ready(false) => {}
            }
        }
    }

    /// Connects lazily on the first poll; the in-flight request parks the caller.
    fn poll_connect(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), ModelError>> {
        let Some(pending) = self.pending.as_mut() else {
            return Poll::Ready(Err(invalid_response("missing HTTP response")));
        };
        if pending.exchange.is_none() {
            let request = pending.request.clone();
            pending.exchange = Some(pending.client.send(request));
        }
        let exchange = pending.exchange.as_mut().expect("exchange created above");
        let response = match exchange.as_mut().poll(cx) {
            Poll::Ready(Ok(response)) => response,
            Poll::Ready(Err(error)) => return Poll::Ready(Err(transport_error(error))),
            Poll::Pending => return Poll::Pending,
        };
        if !(200..300).contains(&response.status) {
            return Poll::Ready(Err(status_error(response.status)));
        }
        let content_type = response.content_type.as_deref().unwrap_or("");
        if !content_type
            .split(';')
            .next()
            .is_some_and(|value| value.trim().eq_ignore_ascii_case("text/event-stream"))
        {
            return Poll::Ready(Err(invalid_response("expected text/event-stream response")));
        }
        self.body = Some(response.body);
        self.pending = None;
        Poll::Ready(Ok(()))
    }

    /// Removes the next complete line from the buffer, treating `\r`, `\n`, and `\r\n` as line
    /// endings and dropping a leading byte-order mark.
    fn take_line(&mut self) -> Result<Option<String>, ModelError> {
        // The `\n` of a CRLF pair may arrive in a later chunk, so it is dropped lazily here, once
        // there is a byte to inspect, rather than when the `\r` is consumed.
        if self.skip_lf && !self.buffer.is_empty() {
            self.skip_lf = false;
            if self.buffer[0] == b'\n' {
                self.buffer.remove(0);
            }
        }
        let Some(end) = self
            .buffer
            .iter()
            .position(|byte| matches!(byte, b'\n' | b'\r'))
        else {
            return Ok(None);
        };
        let line: Vec<_> = self.buffer.drain(..=end).collect();
        self.skip_lf = line.last() == Some(&b'\r');
        let line = std::str::from_utf8(&line[..line.len() - 1])
            .map_err(|_| invalid_response("SSE contains invalid UTF-8"))?;
        let line = if std::mem::take(&mut self.first_line) {
            line.strip_prefix('\u{feff}').unwrap_or(line)
        } else {
            line
        };
        Ok(Some(line.to_owned()))
    }

    /// Returns `true` once the server signalled the end of the stream.
    fn handle_line(&mut self, line: &str) -> Result<bool, ModelError> {
        if line.is_empty() {
            return self.dispatch();
        }
        if let Some(event) = line.strip_prefix("event:") {
            self.event_name = Some(event.strip_prefix(' ').unwrap_or(event).to_owned());
        } else if let Some(data) = line.strip_prefix("data:") {
            self.data.push_str(data.strip_prefix(' ').unwrap_or(data));
            self.data.push('\n');
        }
        Ok(false)
    }

    /// Reads more of the body into the buffer; `Ready(true)` means the body ended.
    fn poll_fill(&mut self, cx: &mut Context<'_>) -> Poll<Result<bool, ModelError>> {
        let body = self
            .body
            .as_mut()
            .ok_or_else(|| invalid_response("missing HTTP response"))?;
        let mut chunk = [0u8; 4096];
        match body.poll_read_chunk(cx, &mut chunk) {
            Poll::Ready(Ok(0)) => Poll::Ready(Ok(true)),
            Poll::Ready(Ok(count)) => {
                if count > self.max_bytes.saturating_sub(self.received) {
                    return Poll::Ready(Err(invalid_response(
                        "stream exceeds response byte limit",
                    )));
                }
                self.received += count;
                self.buffer.extend_from_slice(&chunk[..count]);
                Poll::Ready(Ok(false))
            }
            Poll::Ready(Err(error)) => Poll::Ready(Err(transport_error(error))),
            Poll::Pending => Poll::Pending,
        }
    }

    fn finish_at_eof(&mut self) -> Result<ModelEvent, ModelError> {
        self.check_interrupted()?;
        if !self.buffer.is_empty() || !self.data.is_empty() {
            return Err(invalid_response("truncated SSE event"));
        }
        self.finish()
    }

    fn dispatch(&mut self) -> Result<bool, ModelError> {
        let event_name = self.event_name.take();
        let data = std::mem::take(&mut self.data);
        let data = data.trim();
        // Events without data, such as keep-alives, are skipped.
        if data.is_empty() {
            return Ok(false);
        }
        if data == "[DONE]" {
            return Ok(true);
        }
        let raw: Value =
            serde_json::from_str(data).map_err(|_| invalid_response("invalid SSE JSON"))?;
        let kind = raw
            .get("type")
            .and_then(Value::as_str)
            .or(event_name.as_deref())
            .unwrap_or("");
        match kind {
            "response.output_text.delta" => {
                if let Some(delta) = string_field(&raw, "delta")?
                    && !delta.is_empty()
                {
                    self.result.text.push_str(delta);
                    self.events.push_back(ModelEvent::TextDelta(delta.into()));
                }
            }
            "response.reasoning_summary_text.delta"
            | "response.reasoning_text.delta"
            | "response.reasoning.delta" => {
                if let Some(delta) = string_field(&raw, "delta")?
                    && !delta.is_empty()
                {
                    self.result.reasoning.push_str(delta);
                    self.events
                        .push_back(ModelEvent::ReasoningDelta(delta.into()));
                }
            }
            "response.function_call_arguments.delta" => {
                if let Some(delta) = string_field(&raw, "delta")? {
                    let index = raw
                        .get("output_index")
                        .and_then(Value::as_u64)
                        .and_then(|n| usize::try_from(n).ok())
                        .unwrap_or(0);
                    self.events.push_back(ModelEvent::ToolCallDelta {
                        index,
                        fragment: delta.into(),
                    });
                }
            }
            "response.output_item.done" => {
                let item = raw
                    .get("item")
                    .filter(|v| v.is_object())
                    .ok_or_else(|| invalid_response("output_item.done missing item object"))?;
                let index = raw
                    .get("output_index")
                    .and_then(Value::as_u64)
                    .and_then(|n| usize::try_from(n).ok())
                    .unwrap_or(self.done_items.len());
                self.done_items.push((index, item.clone()));
            }
            "response.completed" | "response.incomplete" => {
                let response = raw
                    .get("response")
                    .filter(|v| v.is_object())
                    .ok_or_else(|| invalid_response("terminal event missing response object"))?;
                self.apply_terminal_response(response, kind == "response.incomplete")?;
                self.completed = true;
                return Ok(true);
            }
            "response.failed" => {
                return Err(ModelError::new(
                    ModelErrorKind::Provider,
                    "provider reported a failed response",
                ));
            }
            "error" => {
                return Err(ModelError::new(
                    ModelErrorKind::Provider,
                    "provider reported a streaming error",
                ));
            }
            _ => {
                if raw.get("error").is_some_and(|v| !v.is_null()) {
                    return Err(ModelError::new(
                        ModelErrorKind::Provider,
                        "provider reported a streaming error",
                    ));
                }
            }
        }
        Ok(false)
    }

    fn apply_terminal_response(
        &mut self,
        response: &Value,
        incomplete: bool,
    ) -> Result<(), ModelError> {
        if let Some(usage) = response.get("usage").filter(|v| v.is_object()) {
            let input_tokens = usage
                .get("input_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let output_tokens = usage
                .get("output_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            self.result.usage = Some(Usage {
                input_tokens,
                output_tokens,
            });
        }
        self.result.finish_reason = if incomplete {
            response
                .get("incomplete_details")
                .and_then(|d| d.get("reason"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("incomplete")
                .to_owned()
        } else {
            response
                .get("status")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("completed")
                .to_owned()
        };

        // Prefer `response.output_item.done` items (sorted by `output_index`) when present, since
        // streaming gateways sometimes omit or trim `response.output`; otherwise fall back to
        // `response.output`.
        let items: Vec<Value> = if !self.done_items.is_empty() {
            let mut sorted = std::mem::take(&mut self.done_items);
            sorted.sort_by_key(|(index, _)| *index);
            sorted.into_iter().map(|(_, item)| item).collect()
        } else if let Some(output) = response.get("output").and_then(Value::as_array) {
            output.clone()
        } else {
            Vec::new()
        };

        let mut call_ids = BTreeSet::new();
        for item in items {
            let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
            match item_type {
                "function_call" => {
                    let call_id = item
                        .get("call_id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let name = item
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let raw_args = item.get("arguments").and_then(Value::as_str).unwrap_or("");
                    if call_id.is_empty() || name.is_empty() || !call_ids.insert(call_id.clone()) {
                        return Err(invalid_response("incomplete or duplicate function_call"));
                    }
                    let arguments: Value = serde_json::from_str(raw_args).map_err(|_| {
                        invalid_response("function_call arguments are not complete JSON")
                    })?;
                    if !arguments.is_object() {
                        return Err(invalid_response(
                            "function_call arguments must be an object",
                        ));
                    }
                    self.result.tool_calls.push(ToolCall {
                        id: call_id,
                        name,
                        arguments,
                    });
                }
                "reasoning" => {
                    if let Some(mut map) = item.as_object().cloned() {
                        map.remove("type");
                        self.result
                            .reasoning_items
                            .push(InputItem::Reasoning { fields: map });
                    }
                }
                "message" if self.result.text.is_empty() => {
                    if let Some(parts) = item.get("content").and_then(Value::as_array) {
                        for part in parts {
                            if matches!(
                                part.get("type").and_then(Value::as_str),
                                Some("output_text" | "text")
                            ) && let Some(text) = part.get("text").and_then(Value::as_str)
                            {
                                self.result.text.push_str(text);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<ModelEvent, ModelError> {
        if !self.completed {
            return Err(invalid_response("stream ended before response.completed"));
        }
        Ok(ModelEvent::Finished(std::mem::take(&mut self.result)))
    }

    fn release(&mut self) {
        self.terminal = true;
        self.pending = None;
        self.body = None;
        self.buffer.clear();
        self.event_name = None;
        self.data.clear();
        self.events.clear();
        self.done_items.clear();
        self.result = ModelResponse::default();
    }
}

impl ModelStream for ResponsesStream {
    fn poll_next(&mut self, cx: &mut Context<'_>) -> Poll<Option<Result<ModelEvent, ModelError>>> {
        if self.terminal {
            return Poll::Ready(None);
        }
        let result = match self.poll_event(cx) {
            Poll::Pending => return Poll::Pending,
            Poll::Ready(result) => result,
        };
        // Free the connection as soon as the stream is over, even if the caller keeps it around.
        if result.is_err() || matches!(result, Ok(ModelEvent::Finished(_))) {
            self.release();
        }
        Poll::Ready(Some(result))
    }
}

fn string_field<'a>(value: &'a Value, field: &str) -> Result<Option<&'a str>, ModelError> {
    match value.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text)),
        _ => Err(invalid_response("stream delta field must be a string")),
    }
}

fn invalid_request(message: &str) -> ModelError {
    ModelError::new(ModelErrorKind::InvalidRequest, message)
}

fn invalid_response(message: &str) -> ModelError {
    ModelError::new(ModelErrorKind::InvalidResponse, message)
}

/// The interruption errors that both the transport and the stream itself report.
fn cancelled() -> ModelError {
    ModelError::new(ModelErrorKind::Cancelled, "provider request cancelled")
}

fn timed_out() -> ModelError {
    ModelError::new(ModelErrorKind::Timeout, "provider request timed out")
}

fn transport_error(error: HttpTransportError) -> ModelError {
    match error {
        HttpTransportError::Cancelled => cancelled(),
        HttpTransportError::Timeout => timed_out(),
        // Only the health check tells these apart, because it reports `Unreachable` as a status.
        HttpTransportError::Unreachable | HttpTransportError::Network => ModelError::new(
            ModelErrorKind::Network,
            "provider connection or body read failed",
        ),
    }
}

fn status_error(status: u16) -> ModelError {
    // The message carries only the status code; server bodies are deliberately left out.
    let kind = match status {
        401 | 403 => ModelErrorKind::Authentication,
        408 | 504 => ModelErrorKind::Timeout,
        429 => ModelErrorKind::RateLimit,
        400..=499 => ModelErrorKind::InvalidRequest,
        500..=599 => ModelErrorKind::ServerError,
        _ => ModelErrorKind::Provider,
    };
    ModelError::new(kind, format!("provider returned HTTP {status}"))
}

/// The endpoint status that `check` surfaces as a [`ProviderStatus`] instead of an error.
fn status_to_provider_status(status: u16) -> Option<ProviderStatus> {
    match status {
        401 | 403 => Some(ProviderStatus::Unauthorized),
        429 => Some(ProviderStatus::RateLimited),
        _ => None,
    }
}

/// The error `models` reports for a provider state that stopped a models fetch.
fn models_status_error(status: ProviderStatus) -> ModelError {
    match status {
        ProviderStatus::Unauthorized => ModelError::new(
            ModelErrorKind::Authentication,
            "provider rejected the API key",
        ),
        ProviderStatus::RateLimited => ModelError::new(
            ModelErrorKind::RateLimit,
            "provider is rate limiting requests",
        ),
        _ => ModelError::new(ModelErrorKind::Network, "provider is unreachable"),
    }
}

#[cfg(test)]
mod tests {
    use std::io::Read;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Wake, Waker};
    use std::time::Duration;

    use crate::model::{GenerationSettings, ModelEvent, next_event_blocking};
    use crate::time::ManualClock;

    use super::*;

    struct NeverRespond;

    impl HttpClient for NeverRespond {
        fn send(&self, _request: HttpRequest) -> HttpSendFuture {
            Box::pin(std::future::pending())
        }
    }

    #[derive(Default)]
    struct CountWakes(AtomicUsize);

    impl Wake for CountWakes {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn stalled_stream(clock: Arc<ManualClock>, cancellation: Cancellation) -> ResponsesStream {
        ResponsesStream::new(
            Arc::new(NeverRespond),
            clock,
            "http://localhost/v1/responses".into(),
            vec![],
            vec![],
            cancellation,
            Duration::from_secs(5),
            1024,
        )
        .unwrap()
    }

    #[test]
    fn a_stalled_stream_wakes_itself_at_its_deadline() {
        let clock = Arc::new(ManualClock::new());
        let mut stream = stalled_stream(clock.clone(), Cancellation::new());
        let wakes = Arc::new(CountWakes::default());
        let waker = Waker::from(wakes.clone());
        let mut cx = Context::from_waker(&waker);

        assert!(stream.poll_next(&mut cx).is_pending());
        assert_eq!(wakes.0.load(Ordering::SeqCst), 0);
        clock.advance(Duration::from_secs(5));
        assert_eq!(wakes.0.load(Ordering::SeqCst), 1);
        match stream.poll_next(&mut cx) {
            Poll::Ready(Some(Err(error))) => assert_eq!(error.kind, ModelErrorKind::Timeout),
            _ => panic!("expected a timeout"),
        }
    }

    #[test]
    fn a_stalled_stream_wakes_itself_on_cancellation() {
        let clock = Arc::new(ManualClock::new());
        let cancellation = Cancellation::new();
        let mut stream = stalled_stream(clock, cancellation.clone());
        let wakes = Arc::new(CountWakes::default());
        let waker = Waker::from(wakes.clone());
        let mut cx = Context::from_waker(&waker);

        assert!(stream.poll_next(&mut cx).is_pending());
        cancellation.cancel();
        assert_eq!(wakes.0.load(Ordering::SeqCst), 1);
        match stream.poll_next(&mut cx) {
            Poll::Ready(Some(Err(error))) => assert_eq!(error.kind, ModelErrorKind::Cancelled),
            _ => panic!("expected cancellation"),
        }
    }

    struct SliceBody(std::io::Cursor<Vec<u8>>);

    impl HttpBody for SliceBody {
        fn poll_read_chunk(
            &mut self,
            _cx: &mut Context<'_>,
            buffer: &mut [u8],
        ) -> Poll<Result<usize, HttpTransportError>> {
            Poll::Ready(Ok(self.0.read(buffer).unwrap()))
        }
    }

    fn respond(response: HttpResponse) -> HttpSendFuture {
        Box::pin(async move { Ok(response) })
    }

    #[test]
    fn mock_http_client_drives_sse_and_model_lists_without_sockets() {
        let mut client = MockHttpClient::new();
        client
            .expect_send()
            .times(2)
            .withf(|req| req.method == HttpMethod::Get && req.url.ends_with("/v1/models"))
            .returning(|_| {
                respond(HttpResponse {
                    status: 200,
                    content_type: Some("application/json".into()),
                    body: Box::new(SliceBody(std::io::Cursor::new(
                        br#"{"data":[{"id":"qwen3:8b"}]}"#.to_vec(),
                    ))),
                })
            });
        client
            .expect_send()
            .times(1)
            .withf(|req| req.method == HttpMethod::Post && req.url.ends_with("/v1/responses"))
            .returning(|_| {
                let sse = concat!(
                    "event: response.output_text.delta\n",
                    "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n",
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[]}}\n\n"
                );
                respond(HttpResponse {
                    status: 200,
                    content_type: Some("text/event-stream".into()),
                    body: Box::new(SliceBody(std::io::Cursor::new(sse.as_bytes().to_vec()))),
                })
            });

        let clock = Arc::new(ManualClock::new());
        let provider =
            OllamaProvider::with_dependencies(OllamaConfig::default(), Arc::new(client), clock)
                .unwrap();
        assert_eq!(
            provider.models().unwrap(),
            Some(vec!["qwen3:8b".to_owned()])
        );
        assert_eq!(
            provider.check("qwen3:8b").unwrap(),
            Some(ProviderStatus::Ready)
        );

        let mut stream = provider
            .stream(ModelRequest {
                model: "qwen3:8b".into(),
                instructions: String::new(),
                input: vec![InputItem::user("hello")],
                tools: vec![],
                generation_settings: GenerationSettings::default(),
                cancellation: Cancellation::new(),
                timeout: Duration::from_secs(5),
            })
            .unwrap();
        assert!(matches!(
            next_event_blocking(&mut *stream),
            Some(Ok(ModelEvent::TextDelta(text))) if text == "hi"
        ));
        assert!(matches!(
            next_event_blocking(&mut *stream),
            Some(Ok(ModelEvent::Finished(resp))) if resp.text == "hi"
        ));
        assert!(next_event_blocking(&mut *stream).is_none());
    }
}
