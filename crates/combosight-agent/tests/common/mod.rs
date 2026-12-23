//! Shared fixtures: scripted model responses, session configuration, and a
//! scripted host that consumes the request queue the way an application dispatcher would.
// Each test crate uses a different subset of these helpers.
#![allow(dead_code)]

use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use combosight_agent::agent::{AgentLimits, SessionConfig, TurnHandle, TurnOutcome, TurnRequest};
use combosight_agent::broker::{CapabilityRequest, HostError};
use combosight_agent::capability::{CapabilityDescriptor, Catalogue};
use combosight_agent::model::{GenerationSettings, ModelProvider, ModelResponse, Script, ToolCall};
use combosight_agent::queue::{HostEvent, HostEventQueue};
use combosight_agent::runtime::{Runtime, RuntimeConfig, RuntimeError};
use serde_json::{Value as Json, json};

/// Instructions that must reach the model but never the session history.
pub const HOST_INSTRUCTIONS: &str = "private host instructions";
pub const SESSION_INSTRUCTIONS: &str = "private session instructions";

/// Bounds every wait so that a missed condition fails the test instead of hanging it.
pub const WAIT_LIMIT: Duration = Duration::from_secs(10);

pub fn config(provider: Arc<dyn ModelProvider>) -> SessionConfig {
    SessionConfig {
        provider,
        model: "offline".into(),
        host_instructions: HOST_INSTRUCTIONS.into(),
        session_instructions: SESSION_INSTRUCTIONS.into(),
        generation_settings: GenerationSettings::default(),
        limits: AgentLimits {
            host_cancellation_timeout: Duration::from_millis(5),
            ..AgentLimits::default()
        },
    }
}

pub fn turn(session_id: &str, text: &str) -> TurnRequest {
    TurnRequest {
        session_id: session_id.into(),
        text: text.into(),
    }
}

pub fn reply(text: &str) -> Script {
    Script::response(ModelResponse {
        text: text.into(),
        finish_reason: "stop".into(),
        ..ModelResponse::default()
    })
}

/// A response proposing one tool call.
pub fn action(id: &str, name: &str, arguments: Json) -> Script {
    Script::response(ModelResponse {
        tool_calls: vec![ToolCall {
            id: id.into(),
            name: name.into(),
            arguments,
        }],
        finish_reason: "tool_calls".into(),
        ..ModelResponse::default()
    })
}

/// A response proposing one `test.echo` request with the given input.
pub fn echo(input: Json) -> Script {
    action("call_1", "test__echo", input)
}

/// Polls `condition` until it holds, failing the test after [`WAIT_LIMIT`].
pub fn wait_until(mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + WAIT_LIMIT;
    while !condition() {
        assert!(Instant::now() < deadline, "condition not reached in time");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Waits for `handle` to settle within [`WAIT_LIMIT`].
pub fn outcome_within(handle: &TurnHandle) -> Result<Arc<TurnOutcome>, RuntimeError> {
    match handle.outcome_timeout(WAIT_LIMIT) {
        Ok(Some(outcome)) => Ok(outcome),
        Ok(None) => panic!("turn did not finish in time"),
        Err(error) => Err(error),
    }
}

/// Polls for the next host event until [`WAIT_LIMIT`] elapses.
pub fn recv_within(queue: &HostEventQueue) -> HostEvent {
    let deadline = Instant::now() + WAIT_LIMIT;
    loop {
        if let Some(event) = queue.try_recv() {
            return event;
        }
        assert!(Instant::now() < deadline, "host queue receive timed out");
        std::thread::sleep(Duration::from_millis(1));
    }
}

pub fn echo_descriptor(id: &str) -> CapabilityDescriptor {
    CapabilityDescriptor {
        id: id.into(),
        version: "1".into(),
        description: "Echo text through the host".into(),
        input_schema: json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["text"],
            "properties": {
                "text": {"type": "string"},
                "wait": {"type": "boolean"},
                "reject": {"type": "boolean"},
                "silent": {"type": "boolean"}
            }
        }),
        supports_cancellation: true,
        ..CapabilityDescriptor::default()
    }
}

pub fn catalogue(ids: &[&str]) -> Catalogue {
    let mut catalogue = Catalogue::new();
    for id in ids {
        catalogue.register(echo_descriptor(id)).unwrap();
    }
    catalogue
}

/// Records every request and how the host handled it.
#[derive(Clone, Default)]
pub struct HostLog {
    pub requests: Arc<Mutex<Vec<CapabilityRequest>>>,
    pub cancellations: Arc<Mutex<Vec<String>>>,
}

impl HostLog {
    pub fn count(&self) -> usize {
        self.requests.lock().unwrap().len()
    }

    pub fn request(&self, index: usize) -> CapabilityRequest {
        self.requests.lock().unwrap()[index].clone()
    }
}

/// A runtime with `test.echo` registered and no host consuming its queue.
pub fn runtime() -> Arc<Runtime> {
    Arc::new(
        Runtime::builder(RuntimeConfig::default())
            .with_capabilities(catalogue(&["test.echo"]))
            .build()
            .unwrap(),
    )
}

/// A runtime with `test.echo` registered and an echo host consuming its queue.
pub fn app() -> (Arc<Runtime>, HostLog) {
    let runtime = runtime();
    let log = spawn_echo_host(&runtime);
    (runtime, log)
}

/// Accepts every request, then completes, rejects, waits for cancellation, or stays silent
/// according to the request's input flags. The thread never holds the runtime; each request's own
/// responder reaches it.
pub fn spawn_echo_host(runtime: &Runtime) -> HostLog {
    let log = HostLog::default();
    let queue = runtime.host_event_queue();
    let host_log = log.clone();
    let (wake, woken) = mpsc::channel();
    queue.set_wake(Some(Arc::new(move || {
        let _ = wake.send(());
    })));
    std::thread::spawn(move || {
        loop {
            if woken.recv().is_err() {
                break;
            }
            while let Some(event) = queue.try_recv() {
                match event {
                    HostEvent::Request(request) => {
                        host_log.requests.lock().unwrap().push((*request).clone());
                        handle(*request);
                    }
                    HostEvent::CancelRequested { key, .. } => {
                        host_log.cancellations.lock().unwrap().push(key.request_id);
                    }
                }
            }
            if queue.is_closed() {
                break;
            }
        }
    });
    log
}

// A report after the runtime was dropped fails with `ReportError::Closed`, which a background
// host ignores.
fn handle(request: CapabilityRequest) {
    let flag = |name: &str| request.input[name].as_bool() == Some(true);
    if flag("silent") {
        return;
    }
    let responder = request.responder();
    if flag("reject") {
        let _ = responder.rejected(HostError::new("not_applicable", "the document is locked"));
        return;
    }
    let _ = responder.accepted(Some(format!("op_{}", request.request_id)));
    if flag("wait") {
        std::thread::spawn(move || {
            request.cancellation.wait();
            let _ = responder.cancelled();
        });
        return;
    }
    let _ = responder.completed(json!({"text": request.input["text"]}));
}
