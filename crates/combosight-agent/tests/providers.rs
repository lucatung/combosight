use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use combosight_agent::cancellation::Cancellation;
use combosight_agent::model::{
    GenerationSettings, InputItem, ModelError, ModelErrorKind, ModelEvent, ModelProvider,
    ModelRequest, ModelResponse, ModelStream, ProviderStatus, ToolDefinition,
};
use combosight_agent::providers::{
    DeepSeekConfig, DeepSeekProvider, HttpBody, HttpClient, HttpRequest, HttpResponse,
    HttpSendFuture, HttpTransportError, OllamaConfig, OllamaProvider, OpenAiConfig, OpenAiProvider,
};
use combosight_agent::time::ManualClock;
use serde_json::{Value, json};

struct Captured {
    headers: String,
    body: Value,
}

struct Server {
    addr: SocketAddr,
    base: String,
    request: mpsc::Receiver<Captured>,
    disconnected: mpsc::Receiver<()>,
    stopped: Arc<AtomicBool>,
    accepted: Arc<AtomicBool>,
    peer: Arc<Mutex<Option<TcpStream>>>,
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        if let Some(socket) = self.peer.lock().unwrap().take() {
            let _ = socket.shutdown(Shutdown::Both);
        }
        if !self.accepted.load(Ordering::Acquire) {
            let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(50));
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Ending {
    Complete,
    HoldOpen,
}

impl Server {
    fn new(status: u16, mime: &str, chunks: Vec<Vec<u8>>) -> Self {
        Self::start(status, mime, chunks, Ending::Complete, Duration::ZERO)
    }

    /// Sends the chunks but never finishes the body, leaving the connection open.
    fn held_open(status: u16, mime: &str, chunks: Vec<Vec<u8>>) -> Self {
        Self::start(status, mime, chunks, Ending::HoldOpen, Duration::ZERO)
    }

    fn with_header_delay(status: u16, mime: &str, chunks: Vec<Vec<u8>>, delay: Duration) -> Self {
        Self::start(status, mime, chunks, Ending::Complete, delay)
    }

    fn start(
        status: u16,
        mime: &str,
        chunks: Vec<Vec<u8>>,
        ending: Ending,
        delay: Duration,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}/v1");
        let mime = mime.to_owned();
        let (request_tx, request) = mpsc::channel();
        let (disconnect_tx, disconnected) = mpsc::channel();
        let stopped = Arc::new(AtomicBool::new(false));
        let accepted = Arc::new(AtomicBool::new(false));
        let peer = Arc::new(Mutex::new(None));
        let worker_stopped = stopped.clone();
        let worker_accepted = accepted.clone();
        let worker_peer = peer.clone();
        std::thread::spawn(move || {
            let Ok((mut socket, _)) = listener.accept() else {
                return;
            };
            worker_accepted.store(true, Ordering::Release);
            if worker_stopped.load(Ordering::Acquire) {
                return;
            }
            if let Ok(cloned) = socket.try_clone() {
                *worker_peer.lock().unwrap() = Some(cloned);
            }
            let mut bytes = vec![];
            let (headers, offset, length) = loop {
                let mut buffer = [0; 4096];
                let Ok(count) = socket.read(&mut buffer) else {
                    return;
                };
                if count == 0 {
                    return;
                }
                bytes.extend_from_slice(&buffer[..count]);
                if let Some(end) = bytes.windows(4).position(|part| part == b"\r\n\r\n") {
                    let headers = String::from_utf8(bytes[..end].to_vec()).unwrap();
                    let length = headers
                        .lines()
                        .find_map(|line| {
                            line.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .map(|value| value.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    break (headers, end + 4, length);
                }
            };
            while bytes.len() < offset + length {
                let mut buffer = [0; 4096];
                let Ok(count) = socket.read(&mut buffer) else {
                    return;
                };
                if count == 0 {
                    return;
                }
                bytes.extend_from_slice(&buffer[..count]);
            }
            let body = if length == 0 {
                Value::Null
            } else {
                serde_json::from_slice(&bytes[offset..offset + length]).unwrap()
            };
            let _ = request_tx.send(Captured { headers, body });
            if !delay.is_zero() {
                std::thread::sleep(delay);
            }
            let headers = format!(
                "HTTP/1.1 {status} Test\r\nContent-Type: {mime}\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
            );
            if socket.write_all(headers.as_bytes()).is_err() {
                let _ = disconnect_tx.send(());
                return;
            }
            for chunk in chunks {
                if socket
                    .write_all(format!("{:x}\r\n", chunk.len()).as_bytes())
                    .is_err()
                    || socket.write_all(&chunk).is_err()
                    || socket.write_all(b"\r\n").is_err()
                {
                    let _ = disconnect_tx.send(());
                    return;
                }
            }
            if ending == Ending::Complete {
                let _ = socket.write_all(b"0\r\n\r\n");
                let _ = socket.shutdown(Shutdown::Write);
            }
            let mut buffer = [0; 1];
            let _ = socket.read(&mut buffer);
            let _ = disconnect_tx.send(());
        });
        Self {
            addr,
            base,
            request,
            disconnected,
            stopped,
            accepted,
            peer,
        }
    }

    fn sse(body: impl Into<Vec<u8>>) -> Self {
        Self::new(200, "text/event-stream; charset=utf-8", vec![body.into()])
    }

    fn ollama_config(&self) -> OllamaConfig {
        OllamaConfig {
            base_url: self.base.clone(),
            ..OllamaConfig::default()
        }
    }

    fn ollama(&self) -> OllamaProvider {
        OllamaProvider::new(self.ollama_config()).unwrap()
    }

    fn deepseek_config(&self) -> DeepSeekConfig {
        DeepSeekConfig {
            base_url: self.base.clone(),
            ..DeepSeekConfig::new("test-secret")
        }
    }

    fn deepseek(&self) -> DeepSeekProvider {
        DeepSeekProvider::new(self.deepseek_config()).unwrap()
    }

    fn openai_config(&self) -> OpenAiConfig {
        OpenAiConfig {
            base_url: self.base.clone(),
            ..OpenAiConfig::new("test-secret")
        }
    }

    fn openai(&self) -> OpenAiProvider {
        OpenAiProvider::new(self.openai_config()).unwrap()
    }
}

fn request() -> ModelRequest {
    ModelRequest {
        model: "test-model".into(),
        instructions: String::new(),
        input: vec![InputItem::user("Hello")],
        tools: vec![ToolDefinition {
            name: "test__echo".into(),
            description: "Echo".into(),
            parameters: json!({"type": "object"}),
        }],
        generation_settings: GenerationSettings::default(),
        cancellation: Cancellation::new(),
        timeout: Duration::from_secs(5),
    }
}

/// The JSON body that the Ollama adapter sends for `req` under `config`.
fn sent_body(config: impl FnOnce(&mut OllamaConfig), req: ModelRequest) -> Value {
    let server = Server::sse(reply("ok"));
    let mut provider_config = server.ollama_config();
    config(&mut provider_config);
    let provider = OllamaProvider::new(provider_config).unwrap();
    collect(provider.stream(req).unwrap()).unwrap();
    server
        .request
        .recv_timeout(Duration::from_secs(2))
        .unwrap()
        .body
}

/// The JSON body that the DeepSeek adapter sends for `req` under `config`.
fn sent_body_deepseek(config: impl FnOnce(&mut DeepSeekConfig), req: ModelRequest) -> Value {
    let server = Server::sse(reply("ok"));
    let mut provider_config = server.deepseek_config();
    config(&mut provider_config);
    let provider = DeepSeekProvider::new(provider_config).unwrap();
    collect(provider.stream(req).unwrap()).unwrap();
    server
        .request
        .recv_timeout(Duration::from_secs(2))
        .unwrap()
        .body
}

/// The JSON body that the OpenAI adapter sends for `req` under `config`.
fn sent_body_openai(config: impl FnOnce(&mut OpenAiConfig), req: ModelRequest) -> Value {
    let server = Server::sse(reply("ok"));
    let mut provider_config = server.openai_config();
    config(&mut provider_config);
    let provider = OpenAiProvider::new(provider_config).unwrap();
    collect(provider.stream(req).unwrap()).unwrap();
    server
        .request
        .recv_timeout(Duration::from_secs(2))
        .unwrap()
        .body
}

fn sse_event(kind: &str, payload: Value) -> String {
    format!("event: {kind}\ndata: {payload}\n\n")
}

fn text_delta(delta: &str) -> String {
    sse_event(
        "response.output_text.delta",
        json!({"type": "response.output_text.delta", "delta": delta}),
    )
}

fn completed(output: Value, usage: Option<Value>) -> String {
    let mut response = json!({"status": "completed", "output": output});
    if let Some(usage) = usage {
        response["usage"] = usage;
    }
    sse_event(
        "response.completed",
        json!({"type": "response.completed", "response": response}),
    )
}

fn reply(text: &str) -> String {
    format!("{}{}", text_delta(text), completed(json!([]), None))
}

fn collect(
    mut stream: Box<dyn ModelStream>,
) -> Result<(Vec<ModelEvent>, ModelResponse), ModelError> {
    let mut events = vec![];
    let mut finished = None;
    while let Some(item) = combosight_agent::model::next_event_blocking(&mut *stream) {
        let item = item?;
        if let ModelEvent::Finished(response) = &item {
            assert!(finished.is_none());
            finished = Some(response.clone());
        }
        events.push(item);
    }
    Ok((events, finished.expect("authoritative completion")))
}

#[test]
fn fragmented_sse_assembles_interleaved_calls_reasoning_and_usage() {
    let mut body = String::from(": keepalive\r\n\r\n");
    body.push_str(&text_delta("h\u{e9}"));
    body.push_str(&sse_event(
        "response.reasoning_summary_text.delta",
        json!({"type": "response.reasoning_summary_text.delta", "delta": "inspect"}),
    ));
    body.push_str(&sse_event(
        "response.function_call_arguments.delta",
        json!({"type": "response.function_call_arguments.delta", "output_index": 2, "delta": "{\"b\":"}),
    ));
    body.push_str(&sse_event(
        "response.function_call_arguments.delta",
        json!({"type": "response.function_call_arguments.delta", "output_index": 1, "delta": "{\"a\":1}"}),
    ));
    body.push_str(&sse_event(
        "response.output_item.done",
        json!({
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque"}
        }),
    ));
    body.push_str(&sse_event(
        "response.output_item.done",
        json!({
            "type": "response.output_item.done",
            "output_index": 2,
            "item": {"type": "function_call", "call_id": "second", "name": "other", "arguments": "{\"b\":2}"}
        }),
    ));
    body.push_str(&sse_event(
        "response.output_item.done",
        json!({
            "type": "response.output_item.done",
            "output_index": 1,
            "item": {"type": "function_call", "call_id": "first", "name": "test__echo", "arguments": "{\"a\":1}"}
        }),
    ));
    body.push_str(&completed(
        json!([]),
        Some(json!({"input_tokens": 12, "output_tokens": 8})),
    ));
    let body = body.replace('\n', "\r\n");
    let server = Server::new(
        200,
        "text/event-stream",
        body.bytes().map(|byte| vec![byte]).collect(),
    );
    let (events, result) = collect(server.ollama().stream(request()).unwrap()).unwrap();
    assert_eq!(result.text, "h\u{e9}");
    assert_eq!(result.reasoning, "inspect");
    assert_eq!(result.reasoning_items.len(), 1);
    assert_eq!(result.tool_calls.len(), 2);
    assert_eq!(result.tool_calls[0].id, "first");
    assert_eq!(result.tool_calls[0].name, "test__echo");
    assert_eq!(result.tool_calls[0].arguments, json!({"a": 1}));
    assert_eq!(result.tool_calls[1].id, "second");
    assert_eq!(result.tool_calls[1].arguments, json!({"b": 2}));
    assert_eq!(result.usage.as_ref().unwrap().input_tokens, 12);
    assert_eq!(result.usage.unwrap().output_tokens, 8);
    assert!(
        events
            .iter()
            .any(|event| matches!(event, ModelEvent::TextDelta(text) if text == "h\u{e9}"))
    );
    assert!(
        events
            .iter()
            .any(|event| matches!(event, ModelEvent::ReasoningDelta(text) if text == "inspect"))
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ModelEvent::ToolCallDelta { .. }))
            .count(),
        2
    );
}

#[test]
fn request_maps_history_tools_settings_and_secret_header() {
    let server = Server::sse(reply("ok"));
    let provider = server.deepseek();
    let mut req = request();
    req.instructions = "system".into();
    req.generation_settings = GenerationSettings {
        temperature: Some(0.25),
        max_output_tokens: Some(100),
    };
    let mut reasoning_fields = serde_json::Map::new();
    reasoning_fields.insert("id".into(), json!("rs_1"));
    reasoning_fields.insert("encrypted_content".into(), json!("opaque"));
    req.input = vec![
        InputItem::user("user"),
        InputItem::Reasoning {
            fields: reasoning_fields,
        },
        InputItem::FunctionCall {
            call_id: "call".into(),
            name: "test__echo".into(),
            arguments: "{\"a\":1}".into(),
        },
        InputItem::function_call_output("call", &json!({"ok": true})),
    ];
    collect(provider.stream(req).unwrap()).unwrap();
    let captured = server.request.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(captured.headers.starts_with("POST /v1/responses HTTP/1.1"));
    assert!(
        captured
            .headers
            .to_ascii_lowercase()
            .contains("authorization: bearer test-secret")
    );
    assert!(!captured.body.to_string().contains("test-secret"));
    assert_eq!(captured.body["model"], "test-model");
    assert_eq!(captured.body["instructions"], "system");
    assert_eq!(captured.body["store"], false);
    assert_eq!(captured.body["stream"], true);
    assert_eq!(captured.body["temperature"], 0.25);
    assert_eq!(captured.body["max_output_tokens"], 100);
    assert_eq!(captured.body["input"][1]["type"], "reasoning");
    assert_eq!(captured.body["input"][1]["encrypted_content"], "opaque");
    assert_eq!(captured.body["input"][2]["type"], "function_call");
    assert_eq!(captured.body["input"][2]["arguments"], "{\"a\":1}");
    assert_eq!(captured.body["input"][3]["type"], "function_call_output");
    assert_eq!(captured.body["input"][3]["call_id"], "call");
    assert_eq!(captured.body["input"][3]["output"], "{\"ok\":true}");
    assert_eq!(captured.body["tools"][0]["type"], "function");
    assert_eq!(captured.body["tools"][0]["name"], "test__echo");
}

#[test]
fn json_in_assistant_content_is_plain_text_not_tool_calls() {
    for content in [
        json!({"kind": "reply", "text": "Ready"}),
        json!({"kind": "actions", "actions": [
            {"id": "c1", "name": "test__echo", "arguments": {"a": 1}}
        ]}),
    ] {
        let text = content.to_string();
        let midpoint = text.len() / 2;
        let body = format!(
            "{}{}{}",
            text_delta(&text[..midpoint]),
            text_delta(&text[midpoint..]),
            completed(json!([]), None)
        );
        let server = Server::sse(body);
        let provider = server.ollama();
        let (events, response) = collect(provider.stream(request()).unwrap()).unwrap();
        let streamed: String = events
            .iter()
            .filter_map(|item| match item {
                ModelEvent::TextDelta(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(streamed, text);
        assert_eq!(response.text, text);
        assert!(response.tool_calls.is_empty());
        let captured = server.request.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(captured.body["tools"][0]["name"], "test__echo");
        assert!(captured.body.get("response_format").is_none());
    }
}

#[test]
fn tool_schemas_and_arguments_pass_through_unmodified() {
    let arguments = json!({"label": "x", "config": {"count": null, "tag": "fixed"}});
    let body = completed(
        json!([{
            "type": "function_call",
            "call_id": "call_1",
            "name": "test__echo",
            "arguments": arguments.to_string()
        }]),
        None,
    );
    let parameters = json!({
        "type": "object",
        "properties": {
            "label": {"type": "string", "minLength": 1, "maxLength": 40},
            "labels": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "config": {
                "type": "object",
                "properties": {
                    "count": {"type": "integer", "minimum": 0},
                    "tag": {"const": "fixed"}
                },
                "required": ["tag"]
            }
        },
        "required": ["label"],
        "oneOf": [{"required": ["labels"]}, {"required": ["config"]}]
    });
    // Each server must outlive the provider that talks to it.
    let ollama_server = Server::sse(body.clone());
    let deepseek_server = Server::sse(body.clone());
    let openai_server = Server::sse(body.clone());
    let providers: [Arc<dyn ModelProvider>; 3] = [
        Arc::new(ollama_server.ollama()),
        Arc::new(deepseek_server.deepseek()),
        Arc::new(openai_server.openai()),
    ];
    for provider in providers {
        let mut request = request();
        request.tools[0].parameters = parameters.clone();
        let (_, response) = collect(provider.stream(request).unwrap()).unwrap();
        assert_eq!(response.tool_calls[0].arguments, arguments);
    }
    let server = Server::sse(body);
    let provider = server.ollama();
    let mut request = request();
    request.tools[0].parameters = parameters.clone();
    collect(provider.stream(request).unwrap()).unwrap();
    let captured = server.request.recv_timeout(Duration::from_secs(2)).unwrap();
    let tool = &captured.body["tools"][0];
    assert!(tool.get("strict").is_none());
    assert_eq!(tool["parameters"], parameters);
}

#[test]
fn invalid_streams_fail_terminally_without_completed_calls() {
    let invalid_response = ModelErrorKind::InvalidResponse;
    let cases = [
        (
            "invalid JSON",
            "data: not-json\n\n".into(),
            invalid_response,
        ),
        (
            "done without completed",
            "data: [DONE]\n\n".into(),
            invalid_response,
        ),
        (
            "non-string delta",
            sse_event(
                "response.output_text.delta",
                json!({"type": "response.output_text.delta", "delta": 7}),
            ),
            invalid_response,
        ),
        (
            "EOF without completed",
            text_delta("partial"),
            invalid_response,
        ),
        (
            "provider error",
            sse_event(
                "error",
                json!({"type": "error", "error": {"message": "do not echo provider secrets"}}),
            ),
            ModelErrorKind::Provider,
        ),
        (
            "response failed",
            sse_event(
                "response.failed",
                json!({"type": "response.failed", "response": {"error": {"message": "do not echo"}}}),
            ),
            ModelErrorKind::Provider,
        ),
        (
            "incomplete arguments",
            completed(
                json!([{"type": "function_call", "call_id": "c", "name": "echo", "arguments": "{\"a\":"}]),
                None,
            ),
            invalid_response,
        ),
        (
            "duplicate call IDs",
            completed(
                json!([
                    {"type": "function_call", "call_id": "same", "name": "a", "arguments": "{}"},
                    {"type": "function_call", "call_id": "same", "name": "b", "arguments": "{}"}
                ]),
                None,
            ),
            invalid_response,
        ),
        (
            "non-object arguments",
            completed(
                json!([{"type": "function_call", "call_id": "c", "name": "echo", "arguments": "[]"}]),
                None,
            ),
            invalid_response,
        ),
        (
            "unterminated line",
            "data: {\"type\": \"response.created\"}".into(),
            invalid_response,
        ),
        (
            "unterminated event",
            "data: {\"type\": \"response.created\"}\n".into(),
            invalid_response,
        ),
    ];
    for (label, body, kind) in cases {
        let server = Server::sse(body);
        let mut stream = server.ollama().stream(request()).unwrap();
        let error = loop {
            match combosight_agent::model::next_event_blocking(&mut *stream)
                .expect("terminal error")
            {
                Err(error) => break error,
                Ok(ModelEvent::Finished(_)) => panic!("{label}: unexpected completion"),
                Ok(_) => {}
            }
        };
        assert_eq!(error.kind, kind, "{label}");
        if kind == ModelErrorKind::Provider {
            assert!(!error.to_string().contains("do not echo"), "{label}");
        }
        assert!(
            combosight_agent::model::next_event_blocking(&mut *stream).is_none(),
            "{label}"
        );
    }
}

#[test]
fn wrong_content_type_and_invalid_utf8_are_rejected() {
    for (mime, body) in [
        ("application/json", b"{}".to_vec()),
        ("text/event-stream", b"data: \xff\n\n".to_vec()),
    ] {
        let server = Server::new(200, mime, vec![body]);
        let error = collect(server.ollama().stream(request()).unwrap()).unwrap_err();
        assert_eq!(error.kind, ModelErrorKind::InvalidResponse);
    }
}

#[test]
fn multiline_sse_and_finish_without_done_are_supported() {
    let body = "data: {\"type\":\"response.output_text.delta\",\ndata: \"delta\":\"ok\"}\n\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[]}}\n\n";
    let server = Server::sse(body);
    let (_, response) = collect(server.ollama().stream(request()).unwrap()).unwrap();
    assert_eq!(response.text, "ok");
}

#[test]
fn sse_accepts_bom_and_cr_only_line_endings() {
    let body = format!("\u{feff}{}", reply("ok")).replace('\n', "\r");
    let server = Server::new(
        200,
        "text/event-stream",
        body.bytes().map(|byte| vec![byte]).collect(),
    );
    let (_, response) = collect(server.ollama().stream(request()).unwrap()).unwrap();
    assert_eq!(response.text, "ok");
}

/// Counts `send` calls and serves scripted responses without sockets.
struct CountingClient {
    responses: Mutex<Vec<HttpResponse>>,
    calls: AtomicUsize,
}

impl HttpClient for CountingClient {
    fn send(&self, _request: HttpRequest) -> HttpSendFuture {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let response = self
            .responses
            .lock()
            .unwrap()
            .pop()
            .expect("no scripted response");
        Box::pin(async move { Ok(response) })
    }
}

struct CursorBody(std::io::Cursor<Vec<u8>>);

impl HttpBody for CursorBody {
    fn poll_read_chunk(
        &mut self,
        _: &mut std::task::Context<'_>,
        buffer: &mut [u8],
    ) -> std::task::Poll<Result<usize, HttpTransportError>> {
        std::task::Poll::Ready(Ok(self.0.read(buffer).unwrap()))
    }
}

#[test]
fn stream_construction_is_lazy_until_first_next_call() {
    let client = Arc::new(CountingClient {
        responses: Mutex::new(vec![HttpResponse {
            status: 200,
            content_type: Some("text/event-stream".into()),
            body: Box::new(CursorBody(std::io::Cursor::new(
                reply("resumed").into_bytes(),
            ))),
        }]),
        calls: AtomicUsize::new(0),
    });
    let provider =
        OllamaProvider::with_http_client(OllamaConfig::default(), client.clone()).unwrap();
    let stream = provider.stream(request()).unwrap();
    assert_eq!(
        client.calls.load(Ordering::SeqCst),
        0,
        "stream construction must not connect"
    );
    let (_, response) = collect(stream).unwrap();
    assert_eq!(response.text, "resumed");
    assert_eq!(
        client.calls.load(Ordering::SeqCst),
        1,
        "the first poll must connect exactly once"
    );
}

#[test]
fn deadline_applies_while_waiting_for_headers() {
    let server = Server::with_header_delay(
        200,
        "text/event-stream",
        vec![reply("late").into_bytes()],
        Duration::from_secs(1),
    );
    let mut req = request();
    req.timeout = Duration::from_millis(50);
    let error = collect(server.ollama().stream(req).unwrap()).unwrap_err();
    assert_eq!(error.kind, ModelErrorKind::Timeout);
    assert!(server.request.recv_timeout(Duration::from_secs(2)).is_ok());
}

#[test]
fn deadline_that_elapses_before_the_first_poll_fails_without_connecting() {
    let client = Arc::new(CountingClient {
        responses: Mutex::new(vec![]),
        calls: AtomicUsize::new(0),
    });
    let clock = Arc::new(ManualClock::new());
    let provider =
        OllamaProvider::with_dependencies(OllamaConfig::default(), client.clone(), clock.clone())
            .unwrap();
    let mut req = request();
    req.timeout = Duration::from_millis(10);
    let stream = provider.stream(req).unwrap();
    clock.advance(Duration::from_millis(25));
    let error = collect(stream).unwrap_err();
    assert_eq!(error.kind, ModelErrorKind::Timeout);
    assert_eq!(
        client.calls.load(Ordering::SeqCst),
        0,
        "an expired deadline must not connect"
    );
}

#[test]
fn http_adapter_drives_agent_sessions() {
    use combosight_agent::agent::{AgentLimits, SessionConfig, TurnRequest, TurnStatus};
    use combosight_agent::runtime::{Runtime, RuntimeConfig};

    let server = Server::sse(reply("Connected"));
    let provider = Arc::new(server.ollama());
    let runtime = Runtime::new(RuntimeConfig::default()).unwrap();
    let session_id = runtime
        .create_session(SessionConfig {
            provider,
            model: "test-model".into(),
            host_instructions: String::new(),
            session_instructions: String::new(),
            generation_settings: GenerationSettings::default(),
            limits: AgentLimits::default(),
        })
        .unwrap();
    let outcome = runtime
        .start_turn(TurnRequest {
            session_id,
            text: "Hello".into(),
            cancellation: Cancellation::new(),
        })
        .unwrap()
        .outcome()
        .unwrap();
    assert_eq!(outcome.status, TurnStatus::Succeeded);
    assert_eq!(outcome.text, "Connected");
    runtime.shutdown().unwrap();
}

#[test]
fn response_byte_limit_is_exact() {
    let body = reply("bounded");
    for difference in [0, 1] {
        let server = Server::sse(body.clone());
        let mut config = server.ollama_config();
        config.max_response_bytes = body.len() - difference;
        let result = collect(
            OllamaProvider::new(config)
                .unwrap()
                .stream(request())
                .unwrap(),
        );
        if difference == 0 {
            assert_eq!(result.unwrap().1.text, "bounded");
        } else {
            assert_eq!(result.unwrap_err().kind, ModelErrorKind::InvalidResponse);
        }
    }
}

#[test]
fn http_errors_are_classified_and_never_echo_bodies() {
    for (status, kind, retryable) in [
        (400, ModelErrorKind::InvalidRequest, false),
        (401, ModelErrorKind::Authentication, false),
        (403, ModelErrorKind::Authentication, false),
        (404, ModelErrorKind::InvalidRequest, false),
        (408, ModelErrorKind::Timeout, true),
        (429, ModelErrorKind::RateLimit, true),
        (500, ModelErrorKind::ServerError, true),
        (503, ModelErrorKind::ServerError, true),
        (504, ModelErrorKind::Timeout, true),
        (302, ModelErrorKind::Provider, false),
    ] {
        let server = Server::new(status, "application/json", vec![b"test-secret".to_vec()]);
        let error = collect(server.ollama().stream(request()).unwrap()).unwrap_err();
        assert_eq!(error.kind, kind);
        assert_eq!(error.kind.is_retryable(), retryable);
        assert!(!error.to_string().contains("test-secret"));
    }
}

#[test]
fn checks_models_and_normalizes_provider_status() {
    for (status, body, requested, expected) in [
        (
            200,
            json!({"data": [{"id": "test-model"}]}),
            "test-model",
            ProviderStatus::Ready,
        ),
        (
            200,
            json!({"data": [{"id": "other"}]}),
            "test-model",
            ProviderStatus::ModelMissing,
        ),
        (401, json!({}), "test-model", ProviderStatus::Unauthorized),
        (403, json!({}), "test-model", ProviderStatus::Unauthorized),
        (429, json!({}), "test-model", ProviderStatus::RateLimited),
    ] {
        let server = Server::new(
            status,
            "application/json",
            vec![body.to_string().into_bytes()],
        );
        assert_eq!(
            server.ollama().check(requested).unwrap(),
            Some(expected),
            "{status} {body}"
        );
        let captured = server.request.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(captured.headers.starts_with("GET /v1/models HTTP/1.1"));
        assert!(
            !captured
                .headers
                .to_ascii_lowercase()
                .contains("authorization:")
        );
    }
}

#[test]
fn api_key_adapters_authenticate_model_lists() {
    for provider in ["deepseek", "openai"] {
        let server = Server::new(
            200,
            "application/json",
            vec![json!({"data": [{"id": "m"}]}).to_string().into_bytes()],
        );
        let models = match provider {
            "deepseek" => server.deepseek().models(),
            _ => server.openai().models(),
        };
        assert_eq!(models.unwrap(), Some(vec!["m".to_owned()]));
        let captured = server.request.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(
            captured
                .headers
                .to_ascii_lowercase()
                .contains("authorization: bearer test-secret"),
            "{provider}"
        );
        assert!(!captured.body.to_string().contains("test-secret"));
    }
}

#[test]
fn lists_models_and_classifies_failures() {
    let body = json!({"data": [{"id": "alpha"}, {"id": "beta"}]});
    let server = Server::new(200, "application/json", vec![body.to_string().into_bytes()]);
    assert_eq!(
        server.ollama().models().unwrap(),
        Some(vec!["alpha".to_owned(), "beta".to_owned()])
    );
    for (status, kind) in [
        (401, ModelErrorKind::Authentication),
        (429, ModelErrorKind::RateLimit),
    ] {
        let server = Server::new(status, "application/json", vec![b"{}".to_vec()]);
        let error = server.ollama().models().unwrap_err();
        assert_eq!(error.kind, kind);
    }
}

#[test]
fn invalid_models_responses_fail_explicitly() {
    for body in ["{}", "{\"data\":[{}]}", "not json"] {
        let server = Server::new(200, "application/json", vec![body.as_bytes().to_vec()]);
        assert_eq!(
            server.ollama().check("test-model").unwrap_err().kind,
            ModelErrorKind::InvalidResponse,
            "{body}"
        );
    }
}

#[test]
fn models_response_byte_limit_is_exact() {
    let body = json!({"data": [{"id": "test-model"}]}).to_string();
    for difference in [0, 1] {
        let server = Server::new(200, "application/json", vec![body.clone().into_bytes()]);
        let mut config = server.ollama_config();
        config.max_response_bytes = body.len() - difference;
        let result = OllamaProvider::new(config).unwrap().check("test-model");
        if difference == 0 {
            assert_eq!(result.unwrap(), Some(ProviderStatus::Ready));
        } else {
            assert_eq!(result.unwrap_err().kind, ModelErrorKind::InvalidResponse);
        }
    }
}

#[test]
fn cancellation_midstream_closes_connection_and_is_terminal() {
    let server = Server::held_open(
        200,
        "text/event-stream",
        vec![text_delta("partial").into_bytes()],
    );
    let req = request();
    let cancellation = req.cancellation.clone();
    let mut stream = server.ollama().stream(req).unwrap();
    assert!(matches!(
        combosight_agent::model::next_event_blocking(&mut *stream),
        Some(Ok(ModelEvent::TextDelta(_)))
    ));
    cancellation.cancel();
    assert_eq!(
        combosight_agent::model::next_event_blocking(&mut *stream)
            .unwrap()
            .unwrap_err()
            .kind,
        ModelErrorKind::Cancelled
    );
    assert!(combosight_agent::model::next_event_blocking(&mut *stream).is_none());
    server
        .disconnected
        .recv_timeout(Duration::from_secs(2))
        .unwrap();
}

#[test]
fn dropping_midstream_closes_connection_without_cancelling_parent() {
    let server = Server::held_open(
        200,
        "text/event-stream",
        vec![text_delta("partial").into_bytes()],
    );
    let req = request();
    let cancellation = req.cancellation.clone();
    let mut stream = server.ollama().stream(req).unwrap();
    assert!(matches!(
        combosight_agent::model::next_event_blocking(&mut *stream),
        Some(Ok(ModelEvent::TextDelta(_)))
    ));
    drop(stream);
    server
        .disconnected
        .recv_timeout(Duration::from_secs(2))
        .unwrap();
    assert!(!cancellation.is_cancelled());
}

#[test]
fn cancelled_requests_do_not_connect() {
    let server = Server::sse(reply("unused"));
    let req = request();
    req.cancellation.cancel();
    let error = collect(server.ollama().stream(req).unwrap()).unwrap_err();
    assert_eq!(error.kind, ModelErrorKind::Cancelled);
    assert!(matches!(
        server.request.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
}

#[test]
fn total_deadline_includes_streaming_and_provider_limit() {
    for provider_limit in [false, true] {
        let server = Server::held_open(
            200,
            "text/event-stream",
            vec![text_delta("partial").into_bytes()],
        );
        let mut config = server.ollama_config();
        let mut req = request();
        if provider_limit {
            config.timeout = Duration::from_millis(100);
        } else {
            req.timeout = Duration::from_millis(100);
        }
        let provider = OllamaProvider::new(config).unwrap();
        let mut stream = provider.stream(req).unwrap();
        assert!(matches!(
            combosight_agent::model::next_event_blocking(&mut *stream),
            Some(Ok(ModelEvent::TextDelta(_)))
        ));
        let error = combosight_agent::model::next_event_blocking(&mut *stream)
            .unwrap()
            .unwrap_err();
        assert_eq!(error.kind, ModelErrorKind::Timeout);
        assert!(error.kind.is_retryable());
        assert!(combosight_agent::model::next_event_blocking(&mut *stream).is_none());
        server
            .disconnected
            .recv_timeout(Duration::from_secs(2))
            .unwrap();
    }
}

#[test]
fn check_times_out_when_the_models_body_never_finishes() {
    let server = Server::held_open(200, "application/json", vec![]);
    let mut config = server.ollama_config();
    config.timeout = Duration::from_millis(50);
    let error = OllamaProvider::new(config)
        .unwrap()
        .check("test-model")
        .unwrap_err();
    assert_eq!(error.kind, ModelErrorKind::Timeout);
    assert!(error.kind.is_retryable());
}

#[test]
fn unreachable_endpoint_is_reported_by_check_and_fails_streams() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    drop(listener);
    let config = OllamaConfig {
        base_url: format!("http://{address}/v1"),
        ..OllamaConfig::default()
    };
    let provider = OllamaProvider::new(config).unwrap();
    assert_eq!(
        provider.check("test-model").unwrap(),
        Some(ProviderStatus::Unreachable)
    );
    let error = collect(provider.stream(request()).unwrap()).unwrap_err();
    assert_eq!(error.kind, ModelErrorKind::Network);
    assert!(error.kind.is_retryable());
}

#[test]
fn a_request_without_a_model_is_rejected() {
    let provider = OllamaProvider::new(OllamaConfig::default()).unwrap();
    let mut req = request();
    req.model.clear();
    let error = provider.stream(req).err().unwrap();
    assert_eq!(error.kind, ModelErrorKind::InvalidRequest);
}

#[test]
fn ollama_sends_no_credentials_or_thinking_control() {
    let server = Server::sse(reply("ok"));
    collect(server.ollama().stream(request()).unwrap()).unwrap();
    let captured = server.request.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(captured.body.get("thinking").is_none());
    assert!(captured.body.get("reasoning_effort").is_none());
    assert!(
        !captured
            .headers
            .to_ascii_lowercase()
            .contains("authorization:")
    );
}

#[test]
fn all_adapters_use_stateless_responses_api_and_max_output_tokens() {
    let mut req = request();
    req.generation_settings.max_output_tokens = Some(10);
    for body in [
        sent_body(|_| {}, req.clone()),
        sent_body_deepseek(|_| {}, req.clone()),
        sent_body_openai(|_| {}, req),
    ] {
        assert_eq!(body["stream"], true);
        assert_eq!(body["store"], false);
        assert_eq!(body["max_output_tokens"], 10);
        assert!(body.get("max_tokens").is_none());
        assert!(body.get("max_completion_tokens").is_none());
    }
}

#[test]
fn adapters_report_their_own_ids() {
    let deepseek = DeepSeekProvider::new(DeepSeekConfig::new("test-secret")).unwrap();
    assert_eq!(deepseek.id(), "deepseek");
    let ollama = OllamaProvider::new(OllamaConfig::default()).unwrap();
    assert_eq!(ollama.id(), "ollama");
    let openai = OpenAiProvider::new(OpenAiConfig::new("test-secret")).unwrap();
    assert_eq!(openai.id(), "openai");
}

#[test]
fn invalid_configuration_is_rejected_without_exposing_credentials() {
    for url in [
        "not a url",
        "file:///tmp",
        "https://user:secret@example.com",
        "https://example.com?key=secret",
        "https://example.com#fragment",
    ] {
        let error = DeepSeekProvider::new(DeepSeekConfig {
            base_url: url.into(),
            ..DeepSeekConfig::new("test-secret")
        })
        .err()
        .unwrap();
        assert_eq!(error.kind, ModelErrorKind::InvalidRequest);
        assert!(!error.to_string().contains("secret"));

        let error = OllamaProvider::new(OllamaConfig {
            base_url: url.into(),
            ..OllamaConfig::default()
        })
        .err()
        .unwrap();
        assert_eq!(error.kind, ModelErrorKind::InvalidRequest);

        let error = OpenAiProvider::new(OpenAiConfig {
            base_url: url.into(),
            ..OpenAiConfig::new("test-secret")
        })
        .err()
        .unwrap();
        assert_eq!(error.kind, ModelErrorKind::InvalidRequest);
    }
    for key in ["", " ", "test-secret\r\nheader"] {
        let error = DeepSeekProvider::new(DeepSeekConfig::new(key))
            .err()
            .unwrap();
        assert_eq!(error.kind, ModelErrorKind::InvalidRequest, "{key:?}");
        assert!(!error.to_string().contains("test-secret"), "{key:?}");

        let error = OpenAiProvider::new(OpenAiConfig::new(key)).err().unwrap();
        assert_eq!(error.kind, ModelErrorKind::InvalidRequest, "{key:?}");
        assert!(!error.to_string().contains("test-secret"), "{key:?}");
    }
    let error = OllamaProvider::new(OllamaConfig {
        timeout: Duration::ZERO,
        ..OllamaConfig::default()
    })
    .err()
    .unwrap();
    assert_eq!(error.kind, ModelErrorKind::InvalidRequest);
}

#[test]
fn invalid_generation_settings_fail_before_network_io() {
    let provider = OllamaProvider::new(OllamaConfig::default()).unwrap();
    for temperature in [f32::NAN, f32::INFINITY, -0.1, 2.1] {
        let mut req = request();
        req.generation_settings.temperature = Some(temperature);
        assert_eq!(
            provider.stream(req).err().unwrap().kind,
            ModelErrorKind::InvalidRequest
        );
    }
    let mut req = request();
    req.timeout = Duration::ZERO;
    assert_eq!(
        provider.stream(req).err().unwrap().kind,
        ModelErrorKind::InvalidRequest
    );
}

/// A model name for a live test: the environment variable, or the first model the service lists.
fn live_model(provider: &dyn ModelProvider, variable: &str) -> String {
    std::env::var(variable)
        .ok()
        .filter(|model| !model.trim().is_empty())
        .or_else(|| provider.models().ok().flatten()?.into_iter().next())
        .unwrap_or_else(|| panic!("set {variable} or publish a model on the service"))
}

fn live(provider: Arc<dyn ModelProvider>, model: &str) {
    assert_eq!(provider.check(model).unwrap(), Some(ProviderStatus::Ready));
    let mut req = request();
    req.model = model.into();
    req.timeout = Duration::from_secs(60);
    req.input = vec![InputItem::user("Reply with a short greeting.")];
    req.tools.clear();
    let (_, response) = collect(provider.stream(req).unwrap()).unwrap();
    assert!(!response.text.trim().is_empty());
}

#[test]
#[ignore = "requires DEEPSEEK_API_KEY; sends a greeting to DeepSeek"]
fn live_deepseek() {
    let provider = DeepSeekProvider::new(DeepSeekConfig::new(
        std::env::var("DEEPSEEK_API_KEY").expect("DEEPSEEK_API_KEY"),
    ))
    .unwrap();
    let model = live_model(&provider, "DEEPSEEK_MODEL");
    live(Arc::new(provider), &model);
}

#[test]
#[ignore = "requires OPENAI_API_KEY; sends a greeting to OpenAI"]
fn live_openai() {
    let provider = OpenAiProvider::new(OpenAiConfig::new(
        std::env::var("OPENAI_API_KEY").expect("OPENAI_API_KEY"),
    ))
    .unwrap();
    let model = live_model(&provider, "OPENAI_MODEL");
    live(Arc::new(provider), &model);
}

fn ollama_config_from_environment() -> OllamaConfig {
    match std::env::var("OLLAMA_BASE_URL") {
        Ok(base) => OllamaConfig {
            base_url: base,
            ..OllamaConfig::default()
        },
        Err(_) => OllamaConfig::default(),
    }
}

#[test]
#[ignore = "requires a running local Ollama and OLLAMA_MODEL"]
fn live_ollama() {
    let provider = OllamaProvider::new(ollama_config_from_environment()).unwrap();
    let model = std::env::var("OLLAMA_MODEL").expect("OLLAMA_MODEL");
    live(Arc::new(provider), &model);
}

#[test]
fn streams_first_chunk_before_second_chunk_is_sent() {
    use combosight_agent::agent::{AgentLimits, SessionConfig, TurnRequest};
    use combosight_agent::runtime::{Runtime, RuntimeConfig};
    use std::io::Write;
    use std::time::Instant;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (release_tx, release_rx) = mpsc::channel::<()>();

    let server = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut buf = [0u8; 4096];
        let _ = socket.read(&mut buf);
        let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        socket.write_all(headers.as_bytes()).unwrap();
        let chunk1 = b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\n";
        socket
            .write_all(format!("{:x}\r\n", chunk1.len()).as_bytes())
            .unwrap();
        socket.write_all(chunk1).unwrap();
        socket.write_all(b"\r\n").unwrap();
        socket.flush().unwrap();

        release_rx.recv_timeout(Duration::from_secs(5)).unwrap();

        let chunk2 = b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\" world\"}\n\nevent: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[]}}\n\n";
        socket
            .write_all(format!("{:x}\r\n", chunk2.len()).as_bytes())
            .unwrap();
        socket.write_all(chunk2).unwrap();
        socket.write_all(b"\r\n0\r\n\r\n").unwrap();
        socket.flush().unwrap();
    });

    let provider = Arc::new(
        OllamaProvider::new(OllamaConfig {
            base_url: format!("http://{addr}/v1"),
            ..OllamaConfig::default()
        })
        .unwrap(),
    );
    let runtime = Runtime::new(RuntimeConfig::default()).unwrap();
    let session_id = runtime
        .create_session(SessionConfig {
            provider,
            model: "test-model".into(),
            host_instructions: String::new(),
            session_instructions: String::new(),
            generation_settings: GenerationSettings::default(),
            limits: AgentLimits::default(),
        })
        .unwrap();

    let handle = runtime
        .start_turn(TurnRequest {
            session_id: session_id.clone(),
            text: "hi".into(),
            cancellation: Cancellation::new(),
        })
        .unwrap();

    let deadline = Instant::now() + Duration::from_secs(3);
    let mut got_hello = false;
    while Instant::now() < deadline {
        if let Some(conversation) = runtime.conversation(&session_id)
            && conversation
                .turns
                .back()
                .and_then(|turn| turn.messages.last())
                .is_some_and(|message| message.text == "hello")
        {
            got_hello = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        got_hello,
        "first chunk should stream before second chunk is sent"
    );
    release_tx.send(()).unwrap();
    let outcome = handle
        .outcome_timeout(Duration::from_secs(3))
        .unwrap()
        .unwrap();
    assert_eq!(outcome.text, "hello world");
    server.join().unwrap();
}
