//! Turns: one user message, repeated model calls, and one host request per complete tool call.
//!
//! The agent never runs host operations. A turn validates proposals, publishes requests, and
//! waits for the host's report before telling the model what happened.
//!
//! Every turn of every session runs on the runtime's shared worker pool, and its work between
//! awaits must stay short because it occupies a worker. Multi-step work is not transactional: a
//! later failure does not undo an earlier successful request. Only native tool calls become
//! requests; JSON in assistant text is ordinary text.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::future::Future;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};

use crate::broker::{
    Broker, CancelReason, Publication, PublishError, RequestHandle, RequestRecord, RequestStatus,
};
use crate::cancellation::{Cancellation, WaitCancelled};
use crate::capability::{Catalogue, SharedCatalogue};
use crate::model::{
    GenerationSettings, InputItem, ModelError, ModelErrorKind, ModelEvent, ModelProvider,
    ModelRequest, ModelResponse, ToolCall, ToolDefinition, Usage,
};
use crate::queue::{HostEvent, HostEventQueue};
use crate::runtime::{Executor, RuntimeError};
use crate::time::{Clock, Sleep};
use crate::wake::WakerSet;

// Process-wide, so two runtimes created in the same millisecond still get different session IDs.
static NEXT_SESSION: AtomicU64 = AtomicU64::new(1);

/// Bounds that keep one turn, and the turns of one session, finite.
///
/// Counters are per turn. Exceeding a count limit ends the turn with
/// [`TurnStatus::BudgetExceeded`]. A session is rejected if any required duration is zero
/// (except [`host_cancellation_timeout`](Self::host_cancellation_timeout)),
/// `max_concurrent_turns` or `max_model_calls` is zero, or a duration overflows the clock.
#[derive(Clone, Debug)]
pub struct AgentLimits {
    /// How many turns a session may run at the same time.
    pub max_concurrent_turns: usize,
    /// Model calls per turn, including repair calls.
    pub max_model_calls: usize,
    /// Consecutive repair attempts before failing with `budget`. Zero is valid and makes the first
    /// failure fatal. Resets after a successful action or clean model progress.
    pub max_repairs: usize,
    /// Deadline for a single model call, capped by any remaining turn deadline.
    pub request_timeout: Duration,
    /// Optional deadline for the whole turn, measured from when the turn is admitted. `None`
    /// imposes no overall wall-clock cutoff; per-request and host-request timeouts still apply.
    pub turn_timeout: Option<Duration>,
    /// How long the agent waits for the host to settle one capability request.
    pub host_request_timeout: Duration,
    /// How long a turn waits for the host to confirm cancellation of a capability request after
    /// the turn is cancelled or reaches its deadline. Zero skips this wait.
    pub host_cancellation_timeout: Duration,
    /// Maximum automatic retries for retryable provider errors (rate limits, network errors,
    /// server errors) before failing the turn. Zero disables automatic retries.
    pub max_provider_retries: usize,
}

impl Default for AgentLimits {
    fn default() -> Self {
        Self {
            max_concurrent_turns: 512,
            max_model_calls: 64,
            max_repairs: 5,
            request_timeout: Duration::from_secs(120),
            turn_timeout: None,
            host_request_timeout: Duration::from_secs(120),
            host_cancellation_timeout: Duration::from_secs(5),
            max_provider_retries: 2,
        }
    }
}

/// Everything a session needs to talk to a model: the provider, model, prompts, and limits.
///
/// The configuration is validated when the session is created and is fixed for its lifetime.
pub struct SessionConfig {
    pub provider: Arc<dyn ModelProvider>,
    /// Model name passed to the provider. Must not be blank.
    pub model: String,
    /// Instructions describing the host application, placed at the start of the system message.
    pub host_instructions: String,
    /// Additional instructions for this session, placed after `host_instructions`.
    pub session_instructions: String,
    pub generation_settings: GenerationSettings,
    pub limits: AgentLimits,
}

/// One user message to run as a turn in an existing session.
pub struct TurnRequest {
    pub session_id: String,
    /// The user's message. Must not be blank.
    pub text: String,
    /// Cancelling this token cancels the turn. The turn uses a child token, so cancelling the
    /// turn through its [`TurnHandle`] leaves this one untouched.
    pub cancellation: Cancellation,
}

/// Where a turn is in its lifecycle: what a running turn is doing, or how it ended.
///
/// A turn starts in `Thinking` and moves through the running statuses until one final status is
/// set, which never changes. The final status follows from the [`AgentError`] kind that stopped
/// the turn: `cancelled`, `turn_timeout`, and `budget` map to their own variants and every
/// other error is `Failed`. A per-call `request_timeout` is therefore `Failed`, not `TimedOut`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum TurnStatus {
    /// Preparing context or waiting for the model's first output.
    Thinking,
    /// Receiving text or reasoning deltas from the model.
    Streaming,
    /// A proposal was published and the turn waits for the host's outcome.
    AwaitingHost,
    /// A malformed response or failed action was fed back to the model for another attempt.
    Repairing,
    Succeeded,
    Failed,
    Cancelled,
    /// The turn deadline passed.
    TimedOut,
    /// An action, model call, repair, context, or response limit was reached.
    BudgetExceeded,
}

impl TurnStatus {
    /// Whether the turn has ended, so its status will not change again.
    pub fn is_final(self) -> bool {
        matches!(
            self,
            Self::Succeeded
                | Self::Failed
                | Self::Cancelled
                | Self::TimedOut
                | Self::BudgetExceeded
        )
    }
}

/// The transcript's view of one tool call the model proposed.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActionCard {
    pub action_id: String,
    /// Tool name as the model saw it, such as `viewer__set_color`.
    pub name: String,
    /// The call's arguments, or `{"omitted": true, "serialized_bytes": n}` when they are too
    /// large to keep in the transcript.
    pub arguments_summary: Json,
    /// `proposed`, then the request status once a request exists, ending in the host's final
    /// status. Actions without a request end as `succeeded`, `failed`, or `cancelled`.
    pub state: String,
    /// Set only for capability actions, once their request has been published.
    pub request_id: Option<String>,
    /// Present once the action has settled.
    pub result: Option<Json>,
}

/// One message in a turn's transcript.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TranscriptMessage {
    pub message_id: String,
    /// `user` or `assistant`.
    pub role: String,
    pub text: String,
    /// Model reasoning text; always empty for user messages and for replayed history.
    pub reasoning: String,
    /// Tool calls proposed in this message; only assistant messages have any.
    pub actions: Vec<ActionCard>,
    /// `false` while an assistant message is streaming or if it was cut short by a failure.
    pub completed: bool,
}

/// The live record of one turn: its messages, counters, and result.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TurnRecord {
    pub turn_id: String,
    pub status: TurnStatus,
    /// The user message first, then one assistant message per model call.
    pub messages: Vec<TranscriptMessage>,
    pub model_calls: usize,
    pub actions: usize,
    pub repairs: usize,
    /// Token usage summed over the turn's model calls.
    pub usage: Usage,
    pub error: Option<AgentError>,
}

/// Maximum turns retained in a live [`Conversation`] before the oldest are dropped.
const MAX_CONVERSATION_TURNS: usize = 256;

/// A session's live transcript, updated as turns run.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Conversation {
    pub session_id: String,
    pub closed: bool,
    /// Set once old turns were dropped from `turns` to stay within the retention cap.
    pub truncated: bool,
    /// Retained turns, oldest first.
    pub turns: VecDeque<TurnRecord>,
}

impl Conversation {
    fn new(session_id: &str) -> Self {
        Self {
            session_id: session_id.into(),
            closed: false,
            truncated: false,
            turns: VecDeque::new(),
        }
    }

    /// Replaces the turn with the same ID, or appends it, dropping the oldest turns beyond
    /// [`MAX_CONVERSATION_TURNS`].
    fn record_turn(&mut self, record: TurnRecord) {
        match self
            .turns
            .iter()
            .position(|turn| turn.turn_id == record.turn_id)
        {
            Some(index) => self.turns[index] = record,
            None => self.turns.push_back(record),
        }
        while self.turns.len() > MAX_CONVERSATION_TURNS {
            self.turns.pop_front();
            self.truncated = true;
        }
    }
}

/// A structured error that ended a turn or an action.
///
/// `kind` is a stable snake_case identifier meant for programmatic checks (for example
/// `cancelled`, `turn_timeout`, `request_timeout`, `budget`, `invalid_response`,
/// `host_timeout`, `session_history`); `message` is for people.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AgentError {
    pub kind: String,
    pub message: String,
    /// Extra structured context, such as the serialized model error for provider failures.
    pub details: Option<Json>,
}

impl AgentError {
    fn new(kind: &str, message: impl Into<String>) -> Self {
        Self {
            kind: kind.into(),
            message: message.into(),
            details: None,
        }
    }
}

impl fmt::Display for AgentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind, self.message)
    }
}

impl std::error::Error for AgentError {}

/// The final result of a turn, returned by [`TurnHandle`].
#[derive(Clone, Debug)]
pub struct TurnOutcome {
    pub turn_id: String,
    pub status: TurnStatus,
    /// The model's final reply. Empty unless the turn succeeded.
    pub text: String,
    /// Why the turn did not succeed; `None` on success.
    pub error: Option<AgentError>,
    pub model_calls: usize,
    pub actions: usize,
    pub repairs: usize,
    pub usage: Usage,
}

/// What the model sees of an outcome. Anything but completion carries an error for repair feedback.
fn request_result(record: &RequestRecord) -> Json {
    let mut result = json!({
        "request_id": record.request_id,
        "capability_id": record.capability_id,
        "status": record.status,
    });
    if let Some(id) = &record.host_operation_id {
        result["host_operation_id"] = json!(id);
    }
    match record.status {
        RequestStatus::Completed => result["output"] = json!(record.output),
        RequestStatus::TimedOut => {
            result["error"] = json!({
                "kind": "timed_out",
                "message": "the host did not settle the request before its deadline; its effect is unknown"
            });
        }
        RequestStatus::Cancelled => {
            result["error"] =
                json!({"kind": "cancelled", "message": "the host cancelled the request"});
        }
        _ => {
            // Rejected, failed, and indeterminate requests usually carry the host's error; fall
            // back to the bare status so the model always gets an error for a non-completed one.
            result["error"] = json!(record.error.clone().unwrap_or_else(|| {
                crate::broker::HostError::new(
                    record.status.as_str(),
                    "the request did not complete",
                )
            }));
        }
    }
    result
}

/// Keeps arguments of at most 4 KiB serialized; larger ones are replaced by their size so
/// transcripts and events stay small.
fn bounded_summary(value: &Json) -> Json {
    let bytes = value.to_string().len();
    if bytes <= 4096 {
        value.clone()
    } else {
        json!({"omitted": true, "serialized_bytes": bytes})
    }
}

/// The native tools offered to the model for one capability catalogue, plus the mapping back
/// from tool names to capability IDs.
///
/// The mapping is kept rather than reversed by string replacement: a capability ID may itself
/// contain `__`, so a valid tool name does not always identify exactly one capability.
pub struct ToolCatalogue {
    /// One definition per capability followed by the built-in discovery tools.
    pub definitions: Vec<ToolDefinition>,
    capabilities: BTreeMap<String, String>,
}

impl ToolCatalogue {
    /// Builds the tool set for `catalogue`.
    ///
    /// Fails if two capabilities map to the same tool name or one collides with a built-in tool
    /// name (`list_pending_requests`, `describe_capability`, `manage_context`).
    pub fn new(catalogue: &Catalogue) -> Result<Self, RuntimeError> {
        let mut capabilities = BTreeMap::new();
        let mut definitions = vec![];
        for descriptor in catalogue.descriptors() {
            let name = descriptor.id.replace('.', "__");
            if capabilities
                .insert(name.clone(), descriptor.id.clone())
                .is_some()
            {
                return Err(RuntimeError::Agent(format!("ambiguous tool name: {name}")));
            }
            definitions.push(ToolDefinition {
                name,
                description: descriptor.description.clone(),
                parameters: descriptor.input_schema.clone(),
            });
        }
        for (name, description, properties, required) in [
            (
                "list_pending_requests",
                "List this session's requests that the host has not settled yet.",
                json!({}),
                json!([]),
            ),
            (
                "describe_capability",
                "Read a capability's full descriptor, including its input schema.",
                json!({"capability_id": {"type": "string"}}),
                json!(["capability_id"]),
            ),
            (
                "manage_context",
                "Manage your own conversation transcript to keep context lean. Use 'compact' with a concise summary to replace earlier history, 'prune_tool_outputs' to strip large earlier tool results while keeping messages, or 'reset' to clear earlier history.",
                json!({
                    "action": {
                        "type": "string",
                        "enum": ["compact", "prune_tool_outputs", "reset"]
                    },
                    "summary": {
                        "type": "string",
                        "description": "Required when action is 'compact': concise summary of facts, decisions, and state to carry forward."
                    }
                }),
                json!(["action"]),
            ),
        ] {
            if capabilities.contains_key(name) {
                return Err(RuntimeError::Agent(format!("reserved tool name: {name}")));
            }
            definitions.push(ToolDefinition {
                name: name.into(), description: description.into(),
                parameters: json!({"type": "object", "additionalProperties": false, "properties": properties, "required": required}),
            });
        }
        Ok(Self {
            definitions,
            capabilities,
        })
    }

    /// Returns the capability a tool name stands for, or `None` for built-in and unknown tools.
    pub fn capability_id(&self, tool_name: &str) -> Option<&str> {
        self.capabilities.get(tool_name).map(String::as_str)
    }
}

// Turn completion slot and the handle hosts use to follow and cancel a running turn.

struct TurnSlotState {
    outcome: Option<Result<Arc<TurnOutcome>, String>>,
    waiters: BTreeMap<u64, Box<dyn Fn() + Send>>,
}

/// Write-once completion cell shared by the turn task and every handle waiting on it.
///
/// The outcome error is kept as a string so each waiter can build its own `RuntimeError`.
struct TurnSlot {
    /// Lock-free mirror of `state.outcome.is_some()` for cheap polling.
    finished: AtomicBool,
    state: Mutex<TurnSlotState>,
    condvar: Condvar,
    /// Tasks waiting in [`TurnHandle::poll_outcome`].
    wakers: WakerSet,
    clock: Arc<dyn Clock>,
    next_waiter: AtomicU64,
}

struct SettleGuard {
    slot: Option<Weak<TurnSlot>>,
    id: u64,
}

impl Drop for SettleGuard {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take().and_then(|weak| weak.upgrade())
            && let Ok(mut state) = slot.state.lock()
        {
            state.waiters.remove(&self.id);
        }
    }
}

impl TurnSlot {
    fn new(clock: Arc<dyn Clock>) -> Arc<Self> {
        Arc::new(Self {
            finished: AtomicBool::new(false),
            state: Mutex::new(TurnSlotState {
                outcome: None,
                waiters: BTreeMap::new(),
            }),
            condvar: Condvar::new(),
            wakers: WakerSet::default(),
            clock,
            next_waiter: AtomicU64::new(1),
        })
    }

    fn set(&self, result: Result<Arc<TurnOutcome>, String>) {
        // Callbacks run after the state lock is released: they take the host queue's lock, and
        // holding both would impose a lock order on every caller of `on_settle`.
        let callbacks = {
            let Ok(mut state) = self.state.lock() else {
                return;
            };
            if state.outcome.is_some() {
                return;
            }
            state.outcome = Some(result);
            self.finished.store(true, Ordering::Release);
            let callbacks: Vec<_> = std::mem::take(&mut state.waiters).into_values().collect();
            self.condvar.notify_all();
            callbacks
        };
        self.wakers.wake_all();
        for callback in callbacks {
            callback();
        }
    }

    fn poll_outcome(&self, cx: &mut Context<'_>) -> Poll<Result<Arc<TurnOutcome>, RuntimeError>> {
        let Ok(state) = self.state.lock() else {
            return Poll::Ready(Err(RuntimeError::Agent(
                "turn outcome lock poisoned".into(),
            )));
        };
        if let Some(result) = state.outcome.clone() {
            return Poll::Ready(result.map_err(RuntimeError::Agent));
        }
        // Register under the state lock: `set` stores the outcome under the same lock, so a
        // settlement cannot slip between the check and the registration.
        self.wakers.register(cx.waker());
        Poll::Pending
    }

    fn try_get(&self) -> Option<Result<Arc<TurnOutcome>, RuntimeError>> {
        if !self.finished.load(Ordering::Acquire) {
            return None;
        }
        self.state
            .lock()
            .ok()?
            .outcome
            .clone()
            .map(|res| res.map_err(RuntimeError::Agent))
    }

    fn wait(&self) -> Result<Arc<TurnOutcome>, RuntimeError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| RuntimeError::Agent("turn outcome lock poisoned".into()))?;
        loop {
            if let Some(result) = state.outcome.clone() {
                return result.map_err(RuntimeError::Agent);
            }
            state = self
                .condvar
                .wait(state)
                .map_err(|_| RuntimeError::Agent("turn outcome lock poisoned".into()))?;
        }
    }

    fn wait_timeout(
        self: &Arc<Self>,
        timeout: Duration,
    ) -> Result<Option<Arc<TurnOutcome>>, RuntimeError> {
        let Some(deadline) = self.clock.now().checked_add(timeout) else {
            return self.wait().map(Some);
        };
        let mut scheduled = false;
        let mut state = self
            .state
            .lock()
            .map_err(|_| RuntimeError::Agent("turn outcome lock poisoned".into()))?;
        loop {
            if let Some(result) = state.outcome.clone() {
                return result.map(Some).map_err(RuntimeError::Agent);
            }
            if self.clock.now() >= deadline {
                return Ok(None);
            }
            if !scheduled {
                scheduled = true;
                let weak = Arc::downgrade(self);
                // Taking the lock before notifying means the wake-up cannot land between the
                // deadline check above and the wait below and be lost.
                self.clock.schedule(
                    deadline,
                    Box::new(move || {
                        if let Some(slot) = weak.upgrade()
                            && let Ok(_guard) = slot.state.lock()
                        {
                            slot.condvar.notify_all();
                        }
                    }),
                );
            }
            state = self
                .condvar
                .wait(state)
                .map_err(|_| RuntimeError::Agent("turn outcome lock poisoned".into()))?;
        }
    }

    /// Runs `callback` once the turn settles, or immediately if it already has. Dropping the guard
    /// unregisters a callback that has not fired yet.
    fn on_settle(self: &Arc<Self>, callback: impl Fn() + Send + 'static) -> SettleGuard {
        let immediate = {
            let Ok(mut state) = self.state.lock() else {
                // A poisoned lock would never be notified, so wake the waiter right away.
                callback();
                return SettleGuard { slot: None, id: 0 };
            };
            if state.outcome.is_some() {
                true
            } else {
                let id = self.next_waiter.fetch_add(1, Ordering::Relaxed);
                state.waiters.insert(id, Box::new(callback));
                return SettleGuard {
                    slot: Some(Arc::downgrade(self)),
                    id,
                };
            }
        };
        if immediate {
            callback();
        }
        SettleGuard { slot: None, id: 0 }
    }
}

/// One step observed while driving a turn and its host queue on a single thread.
#[derive(Debug)]
pub enum TurnStep {
    /// The next event from the host queue; it has been removed from the queue.
    Host(HostEvent),
    /// The turn ended. An error means the turn task itself failed (for example a panic or an
    /// unrecordable result) rather than finishing with a [`TurnStatus`].
    Finished(Result<Arc<TurnOutcome>, RuntimeError>),
}

/// The host's handle to one running turn, used to wait for, poll, and cancel it.
///
/// Dropping the handle cancels the turn. Keep it alive until the turn is done if the turn should
/// keep running.
pub struct TurnHandle {
    pub turn_id: String,
    cancellation: Cancellation,
    slot: Arc<TurnSlot>,
}

impl TurnHandle {
    fn new(turn_id: String, cancellation: Cancellation, slot: Arc<TurnSlot>) -> Self {
        Self {
            turn_id,
            cancellation,
            slot,
        }
    }

    /// Requests cancellation and returns without waiting. The turn ends asynchronously, so use
    /// [`outcome`](Self::outcome) to observe the result. Calling it again has no effect.
    pub fn cancel(&self) {
        self.cancellation.cancel();
    }

    /// Whether the turn has settled. Does not block.
    pub fn is_finished(&self) -> bool {
        self.slot.finished.load(Ordering::Acquire)
    }

    /// Non-blocking poll for UI or main-loop hosts.
    pub fn try_outcome(&self) -> Option<Result<Arc<TurnOutcome>, RuntimeError>> {
        self.slot.try_get()
    }

    /// Polls for the turn outcome without blocking.
    ///
    /// Returns `Poll::Pending` while the turn is running; the waker is notified when it settles.
    pub fn poll_outcome(
        &self,
        cx: &mut Context<'_>,
    ) -> Poll<Result<Arc<TurnOutcome>, RuntimeError>> {
        self.slot.poll_outcome(cx)
    }

    /// Waits asynchronously until the turn finishes.
    pub async fn wait(&self) -> Result<Arc<TurnOutcome>, RuntimeError> {
        std::future::poll_fn(|cx| self.poll_outcome(cx)).await
    }

    /// Blocks until the turn finishes.
    pub fn outcome(&self) -> Result<Arc<TurnOutcome>, RuntimeError> {
        self.slot.wait()
    }

    /// Blocks up to `timeout`; returns `Ok(None)` if the turn is still running.
    pub fn outcome_timeout(
        &self,
        timeout: Duration,
    ) -> Result<Option<Arc<TurnOutcome>>, RuntimeError> {
        self.slot.wait_timeout(timeout)
    }

    /// Waits for either the next host queue event or this turn finishing.
    ///
    /// Blocks the calling thread and removes the returned event from `queue`, which is normally
    /// [`Runtime::host_event_queue`](crate::runtime::Runtime::host_event_queue).
    /// Queued events take priority over a finished turn. A queue serves every session it receives
    /// requests for, so an event may belong to another session's turn.
    pub fn next_step(&self, queue: &HostEventQueue) -> TurnStep {
        let notify_queue = queue.clone();
        // The queue only wakes for its own events, so the turn bumps its epoch when it settles.
        // Reading the epoch together with the poll means a settle that happens before the wait
        // starts is still noticed.
        let _guard = self.slot.on_settle(move || notify_queue.bump_epoch());
        loop {
            let (event, seen_epoch) = queue.poll_or_epoch();
            if let Some(event) = event {
                return TurnStep::Host(event);
            }
            if let Some(outcome) = self.try_outcome() {
                return TurnStep::Finished(outcome);
            }
            let _ = queue.wait_epoch(seen_epoch, None);
        }
    }

    /// Waits up to `timeout` for either the next host queue event or this turn finishing.
    ///
    /// Returns `None` if neither happened in time. See [`next_step`](Self::next_step).
    pub fn next_step_timeout(&self, queue: &HostEventQueue, timeout: Duration) -> Option<TurnStep> {
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            return Some(self.next_step(queue));
        };
        let notify_queue = queue.clone();
        let _guard = self.slot.on_settle(move || notify_queue.bump_epoch());
        loop {
            let (event, seen_epoch) = queue.poll_or_epoch();
            if let Some(event) = event {
                return Some(TurnStep::Host(event));
            }
            if let Some(outcome) = self.try_outcome() {
                return Some(TurnStep::Finished(outcome));
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return None;
            }
            if !queue.wait_epoch(seen_epoch, Some(remaining)) {
                // Re-check once: an event or the outcome may have arrived as the deadline hit.
                if let Some(event) = queue.try_recv() {
                    return Some(TurnStep::Host(event));
                }
                return self.try_outcome().map(TurnStep::Finished);
            }
        }
    }
}

impl Drop for TurnHandle {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

struct ActiveTurn {
    cancellation: Cancellation,
    outcome: Arc<TurnSlot>,
}

struct Session {
    config: Arc<SessionConfig>,
    /// Turns currently running, keyed by turn ID.
    active: BTreeMap<String, ActiveTurn>,
    closed: bool,
    last_turn: u64,
    /// Flat Responses API transcript shared across turns in this session.
    transcript: Arc<Mutex<Vec<InputItem>>>,
    /// Live conversation transcript read by the host.
    conversation: Arc<Mutex<Conversation>>,
}

/// Runs sessions and their turns: admission, scheduling on the internal executor, and shutdown.
#[derive(Clone)]
pub(crate) struct AgentEngine {
    broker: Broker,
    capabilities: SharedCatalogue,
    clock: Arc<dyn Clock>,
    executor: Arc<Executor>,
    /// The open sessions. This lock guards admission and each session's set of active turns; do
    /// not hold it while waiting on a turn.
    sessions: Arc<Mutex<BTreeMap<String, Session>>>,
    /// Set by `cancel_all` at shutdown; once set, no new session or turn is admitted.
    closed: Cancellation,
}

impl AgentEngine {
    pub fn new(
        broker: Broker,
        capabilities: SharedCatalogue,
        clock: Arc<dyn Clock>,
        executor: Arc<Executor>,
    ) -> Self {
        Self {
            broker,
            capabilities,
            clock,
            executor,
            sessions: Arc::default(),
            closed: Cancellation::new(),
        }
    }

    fn validate_config(
        &self,
        config: &SessionConfig,
        provider_id: &str,
    ) -> Result<(), RuntimeError> {
        let limits = &config.limits;
        let now = self.clock.now();
        if config.model.trim().is_empty()
            || provider_id.trim().is_empty()
            || limits.max_concurrent_turns == 0
            || limits.max_model_calls == 0
            || limits.request_timeout.is_zero()
            || limits
                .turn_timeout
                .is_some_and(|timeout| timeout.is_zero() || now.checked_add(timeout).is_none())
            || limits.host_request_timeout.is_zero()
            || now.checked_add(limits.request_timeout).is_none()
            || now.checked_add(limits.host_request_timeout).is_none()
            || now.checked_add(limits.host_cancellation_timeout).is_none()
            || config
                .generation_settings
                .temperature
                .is_some_and(|t| !t.is_finite() || t < 0.0)
            || config.generation_settings.max_output_tokens == Some(0)
        {
            return Err(RuntimeError::Agent("invalid session configuration".into()));
        }
        ToolCatalogue::new(&self.capabilities.snapshot().catalogue)?;
        Ok(())
    }

    pub fn open_session(&self, config: SessionConfig) -> Result<String, RuntimeError> {
        let provider_id = config.provider.id();
        self.validate_config(&config, provider_id)?;
        let mut sessions = self
            .sessions
            .lock()
            .map_err(|_| RuntimeError::Agent("session lock poisoned".into()))?;
        if self.closed.is_cancelled() {
            return Err(RuntimeError::Closed);
        }
        let id = format!(
            "session_{:x}_{:x}_{:x}",
            self.clock.wall_now().unix_ms(),
            std::process::id(),
            NEXT_SESSION.fetch_add(1, Ordering::Relaxed)
        );
        sessions.insert(
            id.clone(),
            Session {
                config: Arc::new(config),
                active: BTreeMap::new(),
                closed: false,
                last_turn: 0,
                transcript: Arc::new(Mutex::new(Vec::new())),
                conversation: Arc::new(Mutex::new(Conversation::new(&id))),
            },
        );
        Ok(id)
    }

    pub fn conversation(&self, id: &str) -> Option<Conversation> {
        let conversation = self.sessions.lock().ok()?.get(id)?.conversation.clone();
        let guard = conversation.lock().unwrap_or_else(PoisonError::into_inner);
        Some(guard.clone())
    }

    pub fn start(&self, request: TurnRequest) -> Result<TurnHandle, RuntimeError> {
        if request.text.trim().is_empty() {
            return Err(RuntimeError::Agent("user message must not be empty".into()));
        }
        let catalogue_snapshot = self.capabilities.snapshot();
        let catalogue = catalogue_snapshot.catalogue;
        let tools = Arc::new(ToolCatalogue::new(&catalogue)?);
        let mut sessions = self
            .sessions
            .lock()
            .map_err(|_| RuntimeError::Agent("session lock poisoned".into()))?;
        if self.closed.is_cancelled() {
            return Err(RuntimeError::Closed);
        }
        let state = sessions
            .get_mut(&request.session_id)
            .ok_or_else(|| RuntimeError::Agent("session not found".into()))?;
        if state.closed {
            return Err(RuntimeError::Agent("session is closed".into()));
        }
        if state.active.len() >= state.config.limits.max_concurrent_turns {
            return Err(RuntimeError::Agent(format!(
                "session already has {} active turns",
                state.config.limits.max_concurrent_turns
            )));
        }
        state.last_turn += 1;
        let turn_id = format!("turn_{}", state.last_turn);
        // A child token lets the caller's token cancel the turn without the handle's cancel
        // (or drop) cancelling the caller's token.
        let cancellation = request.cancellation.child();
        let slot = TurnSlot::new(self.clock.clone());
        let config = state.config.clone();
        let transcript = state.transcript.clone();
        let conversation = state.conversation.clone();
        // Registered before the task exists so cancel_session and close_session see the turn
        // from the moment it is admitted.
        state.active.insert(
            turn_id.clone(),
            ActiveTurn {
                cancellation: cancellation.clone(),
                outcome: slot.clone(),
            },
        );
        drop(sessions);
        let session_id = request.session_id.clone();
        let runner = TurnRunner {
            agents: self.clone(),
            record: TurnRecord {
                turn_id: turn_id.clone(),
                status: TurnStatus::Thinking,
                messages: vec![TranscriptMessage {
                    message_id: format!("{turn_id}_user"),
                    role: "user".into(),
                    text: request.text.clone(),
                    reasoning: String::new(),
                    actions: vec![],
                    completed: true,
                }],
                model_calls: 0,
                actions: 0,
                repairs: 0,
                usage: Usage::default(),
                error: None,
            },
            deadline: config
                .limits
                .turn_timeout
                .map(|timeout| self.clock.now() + timeout),
            cancellation: cancellation.clone(),
            config,
            catalogue,
            transcript,
            conversation,
            tools,
            request,
            current_response_start: 0,
            pending_call_ids: Vec::new(),
            consecutive_repairs: 0,
        };
        let worker_slot = slot.clone();
        // The turn runs as a task on the internal executor; panics are caught per poll so one
        // broken turn cannot take a worker down.
        let spawned = self.executor.spawn(async move {
            let mut turn = Box::pin(runner.run());
            let mut guarded = std::future::poll_fn(move |cx| {
                catch_unwind(AssertUnwindSafe(|| turn.as_mut().poll(cx))).unwrap_or_else(|_| {
                    Poll::Ready(Err(RuntimeError::Agent("agent turn panicked".into())))
                })
            });
            let result = (&mut guarded).await;
            worker_slot.set(result.map(Arc::new).map_err(|error| error.to_string()));
        });
        if spawned.is_err() {
            // The executor shut down after admission, so the turn will never run.
            if let Ok(mut sessions) = self.sessions.lock()
                && let Some(session) = sessions.get_mut(&session_id)
            {
                session.active.remove(&turn_id);
            }
            return Err(RuntimeError::Closed);
        }
        Ok(TurnHandle::new(turn_id, cancellation, slot))
    }

    pub fn cancel_session(&self, id: &str) -> Result<(), RuntimeError> {
        let cancellations = self
            .sessions
            .lock()
            .map_err(|_| RuntimeError::Agent("session lock poisoned".into()))?
            .get(id)
            .map(|session| {
                session
                    .active
                    .values()
                    .map(|active| active.cancellation.clone())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        for cancellation in cancellations {
            cancellation.cancel();
        }
        Ok(())
    }

    pub fn remove_session(&self, id: &str) -> Result<(), RuntimeError> {
        self.sessions
            .lock()
            .map_err(|_| RuntimeError::Agent("session lock poisoned".into()))?
            .remove(id);
        Ok(())
    }

    pub fn check_provider(
        &self,
        id: &str,
    ) -> Result<Option<crate::model::ProviderStatus>, RuntimeError> {
        let config = self
            .sessions
            .lock()
            .map_err(|_| RuntimeError::Agent("session lock poisoned".into()))?
            .get(id)
            .filter(|session| !session.closed)
            .ok_or_else(|| RuntimeError::Agent("session not found".into()))?
            .config
            .clone();
        if self.closed.is_cancelled() {
            return Err(RuntimeError::Closed);
        }
        // Enter the executor's Tokio context so bundled HTTP providers run on the same runtime
        // as turns and share their connection pool.
        let _guard = self.executor.enter();
        guarded(|| config.provider.check(&config.model))
            .map_err(|error| RuntimeError::Agent(error.to_string()))?
            .map_err(|error| RuntimeError::Agent(error.to_string()))
    }

    pub fn close_session(&self, id: &str) -> Result<(), RuntimeError> {
        let (active, conversation) = {
            let mut sessions = self
                .sessions
                .lock()
                .map_err(|_| RuntimeError::Agent("session lock poisoned".into()))?;
            let session = sessions
                .get_mut(id)
                .filter(|session| !session.closed)
                .ok_or_else(|| RuntimeError::Agent("session not found".into()))?;
            session.closed = true;
            let active = session
                .active
                .values()
                .map(|active| (active.cancellation.clone(), active.outcome.clone()))
                .collect::<Vec<_>>();
            (active, session.conversation.clone())
        };
        // Waiting happens outside the session lock because each finishing turn takes it to
        // deregister itself.
        for (cancellation, slot) in active {
            cancellation.cancel();
            slot.wait()?;
        }
        conversation
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .closed = true;
        Ok(())
    }

    pub fn cancel_all(&self) {
        // Set before snapshotting active turns: `start` checks it under the session lock, so no
        // turn can be admitted after the snapshot below and escape cancellation.
        self.closed.cancel();
        let cancellations = self.sessions.lock().ok().map(|sessions| {
            sessions
                .values()
                .flat_map(|session| session.active.values())
                .map(|active| active.cancellation.clone())
                .collect::<Vec<_>>()
        });
        for cancellation in cancellations.unwrap_or_default() {
            cancellation.cancel();
        }
    }

    pub fn shutdown(&self) -> Result<(), RuntimeError> {
        self.cancel_all();
        let slots = self
            .sessions
            .lock()
            .map_err(|_| RuntimeError::Agent("session lock poisoned".into()))?
            .values()
            .flat_map(|session| session.active.values())
            .map(|active| active.outcome.clone())
            .collect::<Vec<_>>();
        for slot in slots {
            slot.wait()?;
        }
        Ok(())
    }
}

/// The state of one turn, owned by the task that drives it.
struct TurnRunner {
    agents: AgentEngine,
    config: Arc<SessionConfig>,
    catalogue: Arc<Catalogue>,
    transcript: Arc<Mutex<Vec<InputItem>>>,
    conversation: Arc<Mutex<Conversation>>,
    tools: Arc<ToolCatalogue>,
    request: TurnRequest,
    record: TurnRecord,
    deadline: Option<Instant>,
    cancellation: Cancellation,
    /// Index in `transcript` where the current model response's items begin, so `manage_context`
    /// only rewrites earlier history and never breaks in-flight tool-call/output pairs.
    current_response_start: usize,
    /// Call IDs from the current model response that do not yet have a `FunctionCallOutput` in the
    /// transcript; paired with a synthetic error output if the turn ends early.
    pending_call_ids: Vec<String>,
    /// Consecutive repair attempts without intervening progress.
    consecutive_repairs: usize,
}

impl TurnRunner {
    async fn run(mut self) -> Result<TurnOutcome, RuntimeError> {
        // Contain provider panics without leaving a session permanently busy.
        let result = guarded_future(self.drive()).await;
        self.pair_abandoned_calls();
        self.record.error = result.as_ref().err().cloned();
        self.record.status = match &result {
            Ok(_) => TurnStatus::Succeeded,
            Err(error) => match error.kind.as_str() {
                "cancelled" => TurnStatus::Cancelled,
                "turn_timeout" => TurnStatus::TimedOut,
                "budget" => TurnStatus::BudgetExceeded,
                _ => TurnStatus::Failed,
            },
        };
        self.sync_conversation();
        if let Ok(mut sessions) = self.agents.sessions.lock()
            && let Some(session) = sessions.get_mut(&self.request.session_id)
        {
            session.active.remove(&self.record.turn_id);
        }
        Ok(TurnOutcome {
            turn_id: self.record.turn_id,
            status: self.record.status,
            text: result.unwrap_or_default(),
            error: self.record.error,
            model_calls: self.record.model_calls,
            actions: self.record.actions,
            repairs: self.record.repairs,
            usage: self.record.usage,
        })
    }

    /// Ensures any tool calls appended to the transcript before an early exit receive an error
    /// output so the next Responses API call does not fail with an orphaned `function_call`.
    fn pair_abandoned_calls(&mut self) {
        if self.pending_call_ids.is_empty() {
            return;
        }
        let output = json!({
            "error": {
                "kind": "cancelled",
                "message": "turn ended before this tool call completed"
            }
        });
        if let Ok(mut transcript) = self.transcript.lock() {
            for call_id in self.pending_call_ids.drain(..) {
                transcript.push(InputItem::function_call_output(call_id, &output));
            }
        }
    }

    /// Cancellation is checked before the deadline so an explicit cancel is never reported as a
    /// timeout.
    fn check(&self) -> Result<(), AgentError> {
        if self.cancellation.is_cancelled() {
            return Err(AgentError::new("cancelled", "turn cancelled"));
        }
        if self
            .deadline
            .is_some_and(|deadline| self.agents.clock.now() >= deadline)
        {
            return Err(AgentError::new("turn_timeout", "turn deadline exceeded"));
        }
        Ok(())
    }

    fn sync_conversation(&self) {
        self.conversation
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .record_turn(self.record.clone());
    }

    fn status(&mut self, status: TurnStatus) {
        self.record.status = status;
        self.sync_conversation();
    }

    /// Spends one consecutive repair attempt on `error`, or fails the turn with `budget` when none
    /// are left. The caller is responsible for giving the model the feedback it needs to correct
    /// itself.
    fn repair(&mut self, error: AgentError) -> Result<(), AgentError> {
        if self.consecutive_repairs >= self.config.limits.max_repairs {
            return Err(AgentError::new(
                "budget",
                format!("repair limit reached: {error}"),
            ));
        }
        self.consecutive_repairs += 1;
        self.record.repairs += 1;
        self.status(TurnStatus::Repairing);
        Ok(())
    }

    fn current_action(&mut self) -> &mut ActionCard {
        self.record
            .messages
            .last_mut()
            .expect("assistant message exists")
            .actions
            .last_mut()
            .expect("action exists")
    }

    fn update_action(&mut self, status: &str, result: Option<Json>) {
        let card = self.current_action();
        card.state = status.into();
        card.result = result;
        self.sync_conversation();
    }
}

impl TurnRunner {
    async fn drive(&mut self) -> Result<String, AgentError> {
        self.sync_conversation();
        self.push_transcript_item(InputItem::user(self.request.text.clone()))?;
        loop {
            self.check()?;
            if self.record.model_calls >= self.config.limits.max_model_calls {
                return Err(AgentError::new("budget", "model request limit reached"));
            }
            self.status(TurnStatus::Thinking);
            let input = self.snapshot_transcript()?;
            let instructions = self.instructions();
            self.record.model_calls += 1;
            let message_id = format!(
                "{}_assistant_{}",
                self.record.turn_id, self.record.model_calls
            );
            self.record.messages.push(TranscriptMessage {
                message_id,
                role: "assistant".into(),
                text: String::new(),
                reasoning: String::new(),
                actions: vec![],
                completed: false,
            });
            let response = match self.model(instructions, input).await {
                Ok(response) => response,
                // A malformed response is the only model failure the model can fix: keep what was
                // streamed, spend a repair, and tell the model what was wrong.
                Err(error) if error.kind == "invalid_response" => {
                    self.repair(error.clone())?;
                    self.push_transcript_item(InputItem::user(format!(
                        "Repair the malformed response: {error}"
                    )))?;
                    continue;
                }
                Err(error) => return Err(error),
            };
            // A response that completes after cancellation or the deadline is not acted on, and
            // no tool call from it is proposed.
            self.check()?;
            {
                let message = self
                    .record
                    .messages
                    .last_mut()
                    .expect("assistant message exists");
                message.text = response.text.clone();
                message.reasoning = response.reasoning.clone();
                message.completed = true;
            }
            self.sync_conversation();
            {
                let mut transcript = self
                    .transcript
                    .lock()
                    .map_err(|_| AgentError::new("internal", "transcript lock poisoned"))?;
                self.current_response_start = transcript.len();
                transcript.extend(response.reasoning_items.iter().cloned());
                if !response.text.is_empty() {
                    transcript.push(InputItem::assistant(response.text.clone()));
                }
                for call in &response.tool_calls {
                    transcript.push(InputItem::function_call(call));
                }
            }
            if response.tool_calls.is_empty() {
                self.consecutive_repairs = 0;
                return Ok(response.text);
            }
            self.pending_call_ids = response
                .tool_calls
                .iter()
                .map(|call| call.id.clone())
                .collect();
            for call in response.tool_calls {
                self.check()?;
                self.record.actions += 1;
                let action_id = format!("{}_action_{}", self.record.turn_id, self.record.actions);
                self.record
                    .messages
                    .last_mut()
                    .expect("assistant message exists")
                    .actions
                    .push(ActionCard {
                        action_id: action_id.clone(),
                        name: call.name.clone(),
                        arguments_summary: bounded_summary(&call.arguments),
                        state: "proposed".into(),
                        request_id: None,
                        result: None,
                    });
                self.status(TurnStatus::AwaitingHost);
                let result = self.action(&call, &action_id).await;
                let result = match result {
                    Ok(result) => result,
                    // These errors end the turn: the user or runtime stopped it. Every other
                    // action error goes back to the model as the tool result so it can correct
                    // itself.
                    Err(error) if matches!(error.kind.as_str(), "cancelled" | "turn_timeout") => {
                        self.update_action("cancelled", Some(json!({"error": error})));
                        return Err(error);
                    }
                    Err(error) => json!({"error": error}),
                };
                // Host outcomes carry their request status; validation and built-in tool errors
                // have none. Anything with an `error` field counts as failed and costs a repair.
                let failed = result.get("error").is_some();
                let state = match result.get("status").and_then(Json::as_str) {
                    Some(status) => status,
                    None if failed => "failed",
                    None => "succeeded",
                };
                self.update_action(state, Some(result.clone()));
                self.push_transcript_item(InputItem::function_call_output(&call.id, &result))?;
                if let Some(pos) = self.pending_call_ids.iter().position(|id| id == &call.id) {
                    self.pending_call_ids.remove(pos);
                }
                if failed {
                    self.repair(AgentError::new("action_failed", result.to_string()))?;
                } else {
                    self.consecutive_repairs = 0;
                }
            }
        }
    }

    fn instructions(&self) -> String {
        let mut parts = Vec::new();
        if !self.config.host_instructions.trim().is_empty() {
            parts.push(self.config.host_instructions.trim());
        }
        if !self.config.session_instructions.trim().is_empty() {
            parts.push(self.config.session_instructions.trim());
        }
        parts.push(
            "Each capability is a tool. Calling a tool proposes a request to the host application; \
             the host decides whether and how to execute it and reports the outcome as the tool \
             result. Do not assume an effect before its outcome arrives. Requests are not \
             transactional and are not retried automatically. Identify host objects only with \
             resource references the host returned. Use manage_context whenever earlier history \
             becomes large or irrelevant to compact, prune tool outputs, or reset your transcript.",
        );
        parts.join("\n")
    }

    fn snapshot_transcript(&self) -> Result<Vec<InputItem>, AgentError> {
        self.transcript
            .lock()
            .map(|items| items.clone())
            .map_err(|_| AgentError::new("internal", "transcript lock poisoned"))
    }

    fn push_transcript_item(&self, item: InputItem) -> Result<(), AgentError> {
        self.transcript
            .lock()
            .map_err(|_| AgentError::new("internal", "transcript lock poisoned"))?
            .push(item);
        Ok(())
    }
}

impl TurnRunner {
    async fn action(&mut self, call: &ToolCall, action_id: &str) -> Result<Json, AgentError> {
        if let Some(capability_id) = self.tools.capability_id(&call.name) {
            let descriptor = self
                .catalogue
                .get(capability_id)
                .ok_or_else(|| AgentError::new("internal", "tool maps to a missing capability"))?;
            // The broker enforces this deadline and settles the request as timed out, so it never
            // outlives the turn.
            let timeout = match self.deadline {
                Some(deadline) => self
                    .config
                    .limits
                    .host_request_timeout
                    .min(deadline.saturating_duration_since(self.agents.clock.now())),
                None => self.config.limits.host_request_timeout,
            };
            let handle = self
                .agents
                .broker
                .publish(Publication {
                    session_id: self.request.session_id.clone(),
                    turn_id: self.record.turn_id.clone(),
                    causation_id: Some(action_id.into()),
                    capability_id: descriptor.id.clone(),
                    capability_version: descriptor.version.clone(),
                    input: call.arguments.clone(),
                    timeout,
                    catalogue: self.catalogue.clone(),
                    turn_cancellation: self.cancellation.clone(),
                })
                .map_err(publish_error)?;
            return self.await_request(handle).await;
        }
        match call.name.as_str() {
            "list_pending_requests" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Args {}
                let _: Args = parse_args(&call.arguments)?;
                let pending: Vec<_> = self
                    .agents
                    .broker
                    .pending(&self.request.session_id)
                    .iter()
                    .map(request_summary)
                    .collect();
                Ok(json!({ "requests": pending }))
            }
            "describe_capability" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Args {
                    capability_id: String,
                }
                let args: Args = parse_args(&call.arguments)?;
                self.catalogue
                    .get(&args.capability_id)
                    .map(|descriptor| json!(descriptor))
                    .ok_or_else(|| AgentError::new("not_found", "capability not found"))
            }
            "manage_context" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Args {
                    action: String,
                    summary: Option<String>,
                }
                let args: Args = parse_args(&call.arguments)?;
                let mut transcript = self
                    .transcript
                    .lock()
                    .map_err(|_| AgentError::new("internal", "transcript lock poisoned"))?;
                let (result, new_start) = apply_manage_context(
                    &mut transcript,
                    self.current_response_start,
                    &args.action,
                    args.summary.as_deref(),
                )?;
                self.current_response_start = new_start;
                Ok(result)
            }
            _ => Err(AgentError::new(
                "unknown_action",
                format!("unknown action: {}", call.name),
            )),
        }
    }

    /// Waits for the host to settle a published request and returns its result for the model.
    ///
    /// If the turn is cancelled or runs out of time first, the request is cancelled with the
    /// matching reason and this fails with the error that ended the turn.
    async fn await_request(&mut self, handle: RequestHandle) -> Result<Json, AgentError> {
        self.current_action().request_id = Some(handle.key.request_id.clone());
        self.update_action(RequestStatus::Published.as_str(), None);
        if let Some(record) = self.settled(&handle, self.deadline).await {
            return Ok(request_result(&record));
        }
        // `settled` gave up without a record, so work out why. Shutdown outranks a turn
        // cancellation, which outranks the deadline.
        let (reason, error) = if self.agents.broker.is_closed() {
            (
                CancelReason::Shutdown,
                AgentError::new("cancelled", "runtime shut down"),
            )
        } else if self.cancellation.is_cancelled() {
            (
                CancelReason::TurnCancelled,
                AgentError::new("cancelled", "turn cancelled"),
            )
        } else {
            (
                CancelReason::DeadlineExceeded,
                AgentError::new("turn_timeout", "deadline exceeded"),
            )
        };
        self.agents.broker.cancel(&handle.key, reason);
        // Cancellation is cooperative: give the host a bounded chance to confirm it. The turn
        // has already stopped waiting, so this wait races only the cancellation deadline.
        let cancellation_deadline =
            self.agents.clock.now() + self.config.limits.host_cancellation_timeout;
        let _ = self.settled_before(&handle, cancellation_deadline).await;
        Err(error)
    }

    /// Awaits request settlement or the deadline, without racing the turn cancellation.
    async fn settled_before(
        &self,
        handle: &RequestHandle,
        deadline: Instant,
    ) -> Option<RequestRecord> {
        let mut deadline_sleep = Sleep::new(self.agents.clock.clone(), deadline);
        std::future::poll_fn(move |cx: &mut Context<'_>| {
            if let Poll::Ready(record) = handle.poll_settled(cx) {
                return Poll::Ready(Some(record));
            }
            if Pin::new(&mut deadline_sleep).poll(cx).is_ready() {
                return Poll::Ready(None);
            }
            Poll::Pending
        })
        .await
    }

    /// Awaits request settlement, racing the record against turn cancellation and any optional
    /// turn deadline. Returns `None` when the turn gave up waiting without the request settling.
    async fn settled(
        &self,
        handle: &RequestHandle,
        deadline: Option<Instant>,
    ) -> Option<RequestRecord> {
        let mut cancelled = self.cancellation.cancelled();
        let mut deadline_sleep = deadline.map(|d| Sleep::new(self.agents.clock.clone(), d));
        std::future::poll_fn(move |cx: &mut Context<'_>| {
            // Settlement is polled first so an outcome that arrives together with a cancellation
            // or the deadline is still delivered.
            if let Poll::Ready(record) = handle.poll_settled(cx) {
                return Poll::Ready(Some(record));
            }
            if Pin::new(&mut cancelled).poll(cx).is_ready() {
                return Poll::Ready(None);
            }
            if let Some(sleep) = deadline_sleep.as_mut()
                && Pin::new(sleep).poll(cx).is_ready()
            {
                return Poll::Ready(None);
            }
            Poll::Pending
        })
        .await
    }
}

impl TurnRunner {
    /// Performs one model call: streams into the current assistant message, accumulates usage,
    /// and retries transient retryable provider failures with exponential backoff.
    async fn model(
        &mut self,
        instructions: String,
        input: Vec<InputItem>,
    ) -> Result<ModelResponse, AgentError> {
        let mut retry_attempt = 0usize;
        loop {
            let now = self.agents.clock.now();
            let (timeout, turn_limited) = match self.deadline {
                Some(deadline) => {
                    let remaining_turn = deadline.saturating_duration_since(now);
                    let turn_limited = remaining_turn <= self.config.limits.request_timeout;
                    (
                        self.config.limits.request_timeout.min(remaining_turn),
                        turn_limited,
                    )
                }
                None => (self.config.limits.request_timeout, false),
            };
            let request = ModelRequest {
                model: self.config.model.clone(),
                instructions: instructions.clone(),
                input: input.clone(),
                tools: self.tools.definitions.clone(),
                generation_settings: self.config.generation_settings.clone(),
                cancellation: self.cancellation.child(),
                timeout,
            };
            let result = self.receive(request, turn_limited).await;
            match &result {
                Ok(response) => {
                    if let Some(usage) = &response.usage {
                        self.record.usage.input_tokens = self
                            .record
                            .usage
                            .input_tokens
                            .saturating_add(usage.input_tokens);
                        self.record.usage.output_tokens = self
                            .record
                            .usage
                            .output_tokens
                            .saturating_add(usage.output_tokens);
                    }
                    return result;
                }
                Err(error) => {
                    let retryable = error.kind == "model"
                        && error
                            .details
                            .as_ref()
                            .and_then(|details| details.get("kind"))
                            .and_then(|kind| ModelErrorKind::deserialize(kind).ok())
                            .is_some_and(ModelErrorKind::is_retryable);
                    let nothing_streamed = self.record.messages.last().is_some_and(|message| {
                        message.text.is_empty() && message.reasoning.is_empty()
                    });
                    if retryable
                        && nothing_streamed
                        && retry_attempt < self.config.limits.max_provider_retries
                    {
                        let delay = Duration::from_millis(200u64 << retry_attempt.min(4));
                        if self.sleep_retry(delay).await.is_ok() {
                            retry_attempt += 1;
                            continue;
                        }
                    }
                    return result;
                }
            }
        }
    }

    /// Waits for `delay` before a provider retry, stopping immediately on cancellation or turn
    /// deadline.
    async fn sleep_retry(&self, delay: Duration) -> Result<(), AgentError> {
        self.check()?;
        let target = self.agents.clock.now() + delay;
        let wake_at = match self.deadline {
            Some(deadline) if deadline <= target => deadline,
            _ => target,
        };
        let mut cancelled = self.cancellation.cancelled();
        let mut sleep = Sleep::new(self.agents.clock.clone(), wake_at);
        std::future::poll_fn(move |cx: &mut Context<'_>| {
            if Pin::new(&mut cancelled).poll(cx).is_ready() {
                return Poll::Ready(Err(AgentError::new("cancelled", "turn cancelled")));
            }
            if Pin::new(&mut sleep).poll(cx).is_ready() {
                return Poll::Ready(Ok(()));
            }
            Poll::Pending
        })
        .await?;
        self.check()
    }

    /// Reads the provider's stream until its final response, forwarding deltas as they arrive.
    ///
    /// Fails with `cancelled`, a timeout kind, the provider's own error, or `invalid_response`
    /// (stream ended early, or tool call IDs missing or duplicated).
    async fn receive(
        &mut self,
        request: ModelRequest,
        turn_limited: bool,
    ) -> Result<ModelResponse, AgentError> {
        let raw_deadline = self.agents.clock.now() + request.timeout;
        let request_deadline = match self.deadline {
            Some(deadline) => raw_deadline.min(deadline),
            None => raw_deadline,
        };
        // The turn deadline gets the blame whenever it is the one that cuts the request short.
        let timeout_code = if turn_limited
            || self
                .deadline
                .is_some_and(|deadline| deadline <= request_deadline)
        {
            "turn_timeout"
        } else {
            "request_timeout"
        };
        let request_cancel = request.cancellation.clone();
        // Cancels the provider's token on every exit, including this future being dropped, so an
        // abandoned stream does not keep running.
        struct CancelOnDrop(Cancellation);
        impl Drop for CancelOnDrop {
            fn drop(&mut self) {
                self.0.cancel();
            }
        }
        let _cancel = CancelOnDrop(request_cancel.clone());
        // The clock cancels the request token at the deadline, which wakes every await in this
        // loop; the explicit checks below then classify the timeout.
        {
            let timer_cancel = request_cancel;
            self.agents
                .clock
                .schedule(request_deadline, Box::new(move || timer_cancel.cancel()));
        }
        let mut stream = self.config.provider.stream(request).map_err(model_error)?;
        let mut cancelled = self.cancellation.cancelled();
        let mut deadline_sleep = Sleep::new(self.agents.clock.clone(), request_deadline);
        loop {
            let event = Self::next_event(
                &mut *stream,
                &mut cancelled,
                &mut deadline_sleep,
                timeout_code,
            )
            .await?
            .ok_or_else(|| {
                AgentError::new("invalid_response", "stream ended without final response")
            })?;
            match event {
                ModelEvent::Finished(response) => {
                    let mut ids = BTreeSet::new();
                    if response
                        .tool_calls
                        .iter()
                        .any(|call| call.id.is_empty() || !ids.insert(&call.id))
                    {
                        return Err(AgentError::new(
                            "invalid_response",
                            "tool call IDs must be nonempty and unique per response",
                        ));
                    }
                    return Ok(response);
                }
                ModelEvent::TextDelta(text) => self.delta(text, false),
                ModelEvent::ReasoningDelta(text) => self.delta(text, true),
                ModelEvent::ToolCallDelta { .. } => {}
            }
        }
    }

    /// Awaits the next stream event, racing the stream against turn cancellation and the request
    /// deadline so a hung provider never blocks cancellation or expiry. Cancellation and the
    /// deadline win over anything the stream reports at the same wake, matching the previous
    /// pre-poll checks.
    async fn next_event(
        stream: &mut dyn crate::model::ModelStream,
        cancelled: &mut WaitCancelled,
        deadline_sleep: &mut Sleep,
        timeout_code: &str,
    ) -> Result<Option<ModelEvent>, AgentError> {
        let mut stream_events = std::future::poll_fn(|cx| stream.poll_next(cx));
        let outcome = std::future::poll_fn(move |cx: &mut Context<'_>| {
            if Pin::new(&mut *cancelled).poll(cx).is_ready() {
                return Poll::Ready(Err(AgentError::new("cancelled", "turn cancelled")));
            }
            if Pin::new(&mut *deadline_sleep).poll(cx).is_ready() {
                return Poll::Ready(Err(AgentError::new(timeout_code, "deadline exceeded")));
            }
            if let Poll::Ready(event) = Pin::new(&mut stream_events).poll(cx) {
                return Poll::Ready(Ok(event));
            }
            Poll::Pending
        })
        .await;
        match outcome? {
            Some(result) => Ok(Some(result.map_err(model_error)?)),
            None => Ok(None),
        }
    }

    /// Appends a streamed fragment to the current assistant message and updates the live
    /// conversation.
    fn delta(&mut self, text: String, reasoning: bool) {
        if self.record.status != TurnStatus::Streaming {
            self.record.status = TurnStatus::Streaming;
        }
        let message = self
            .record
            .messages
            .last_mut()
            .expect("assistant message exists");
        if reasoning {
            message.reasoning.push_str(&text);
        } else {
            message.text.push_str(&text);
        }
        self.sync_conversation();
    }
}

/// Applies a model-initiated `manage_context` operation to the prefix of `transcript` strictly
/// before `active_start`, leaving the current response's items and tool calls intact.
///
/// Returns the JSON tool result and the updated index of the active response's first item.
fn apply_manage_context(
    transcript: &mut Vec<InputItem>,
    active_start: usize,
    action: &str,
    summary: Option<&str>,
) -> Result<(Json, usize), AgentError> {
    const MIN_PRUNABLE_BYTES: usize = 200;
    let prefix_end = active_start.min(transcript.len());
    let (removed_items, new_start) = match action {
        "compact" => {
            let summary = summary
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .ok_or_else(|| {
                    AgentError::new(
                        "invalid_arguments",
                        "manage_context action 'compact' requires a non-empty summary",
                    )
                })?;
            transcript.splice(
                ..prefix_end,
                std::iter::once(InputItem::user(format!("[Context summary]\n{summary}"))),
            );
            (prefix_end, 1)
        }
        "prune_tool_outputs" => {
            let mut pruned = 0usize;
            for item in &mut transcript[..prefix_end] {
                let InputItem::FunctionCallOutput { output, .. } = item else {
                    continue;
                };
                if output.len() <= MIN_PRUNABLE_BYTES {
                    continue;
                }
                if let Ok(parsed) = serde_json::from_str::<Json>(output)
                    && parsed.get("pruned").and_then(Json::as_bool) == Some(true)
                {
                    continue;
                }
                let original_bytes = output.len();
                *output = json!({
                    "pruned": true,
                    "original_bytes": original_bytes
                })
                .to_string();
                pruned += 1;
            }
            (pruned, prefix_end)
        }
        "reset" => {
            transcript.drain(..prefix_end);
            (prefix_end, 0)
        }
        other => {
            return Err(AgentError::new(
                "invalid_arguments",
                format!("unsupported manage_context action: {other}"),
            ));
        }
    };
    let estimated_bytes = serde_json::to_vec(transcript).map_or(0, |bytes| bytes.len());
    Ok((
        json!({
            "action": action,
            "removed_items": removed_items,
            "remaining_items": transcript.len(),
            "estimated_bytes": estimated_bytes,
        }),
        new_start,
    ))
}

fn request_summary(record: &RequestRecord) -> Json {
    json!({
        "request_id": record.request_id,
        "capability_id": record.capability_id,
        "status": record.status,
        "progress": record.progress,
        "approval_message": record.approval_message,
    })
}

fn parse_args<T: serde::de::DeserializeOwned>(value: &Json) -> Result<T, AgentError> {
    serde_json::from_value(value.clone())
        .map_err(|error| AgentError::new("invalid_arguments", error.to_string()))
}

/// Maps broker failures to error kinds. The kind decides what the turn does next: `cancelled`
/// ends it, while the others are returned to the model as action errors.
fn publish_error(error: PublishError) -> AgentError {
    let kind = match &error {
        PublishError::Invalid(_) => "invalid_arguments",
        PublishError::Closed | PublishError::Cancelled => "cancelled",
        PublishError::TimedOut => "host_timeout",
        _ => "host_unavailable",
    };
    AgentError::new(kind, error.to_string())
}

/// Only a malformed response (`invalid_response`) is repairable. Every other failure is `model`
/// and ends the turn.
fn model_error(error: ModelError) -> AgentError {
    AgentError {
        kind: if error.kind == ModelErrorKind::InvalidResponse {
            "invalid_response"
        } else {
            "model"
        }
        .into(),
        message: error.to_string(),
        details: Some(json!(error)),
    }
}

/// Runs a synchronous provider call and turns a panic into an `internal` error.
fn guarded<T>(operation: impl FnOnce() -> T) -> Result<T, AgentError> {
    catch_unwind(AssertUnwindSafe(operation))
        .map_err(|_| AgentError::new("internal", "agent/provider panicked"))
}

/// Polls `future` with panic containment: a panic during any poll resolves the future with an
/// internal error instead of unwinding into the event loop.
async fn guarded_future<T, F>(future: F) -> Result<T, AgentError>
where
    F: Future<Output = Result<T, AgentError>>,
{
    let mut future = Box::pin(future);
    std::future::poll_fn(move |cx| {
        catch_unwind(AssertUnwindSafe(|| future.as_mut().poll(cx))).unwrap_or_else(|_| {
            Poll::Ready(Err(AgentError::new("internal", "agent/provider panicked")))
        })
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_transcript() -> (Vec<InputItem>, usize) {
        let items = vec![
            InputItem::user("first task"),
            InputItem::FunctionCall {
                call_id: "call_old".into(),
                name: "workflow__get_state".into(),
                arguments: "{}".into(),
            },
            InputItem::function_call_output("call_old", &json!({"data": "x".repeat(500)})),
            InputItem::assistant("done with first task"),
            InputItem::user("second task"),
            // Active model response starts at index 5.
            InputItem::FunctionCall {
                call_id: "call_active".into(),
                name: "manage_context".into(),
                arguments: "{}".into(),
            },
        ];
        (items, 5)
    }

    #[test]
    fn manage_context_compact_replaces_prefix_and_preserves_active_response() {
        let (mut items, active_start) = sample_transcript();
        let (result, new_start) =
            apply_manage_context(&mut items, active_start, "compact", Some("kept state")).unwrap();
        assert_eq!(result["action"], "compact");
        assert_eq!(result["removed_items"], 5);
        assert_eq!(new_start, 1);
        assert_eq!(items.len(), 2);
        assert_eq!(items[0], InputItem::user("[Context summary]\nkept state"));
        assert!(matches!(
            &items[1],
            InputItem::FunctionCall { call_id, .. } if call_id == "call_active"
        ));
    }

    #[test]
    fn manage_context_compact_rejects_blank_summary() {
        let (mut items, active_start) = sample_transcript();
        let err =
            apply_manage_context(&mut items, active_start, "compact", Some("   ")).unwrap_err();
        assert_eq!(err.kind, "invalid_arguments");
    }

    #[test]
    fn manage_context_prune_tool_outputs_strips_only_large_earlier_outputs() {
        let (mut items, active_start) = sample_transcript();
        let (result, new_start) =
            apply_manage_context(&mut items, active_start, "prune_tool_outputs", None).unwrap();
        assert_eq!(result["removed_items"], 1);
        assert_eq!(new_start, active_start);
        let InputItem::FunctionCallOutput { output, .. } = &items[2] else {
            panic!("expected function_call_output");
        };
        let parsed: Json = serde_json::from_str(output).unwrap();
        assert_eq!(parsed["pruned"], true);
        assert!(parsed["original_bytes"].as_u64().unwrap() > 500);
    }

    #[test]
    fn manage_context_reset_clears_prefix_and_preserves_active_response() {
        let (mut items, active_start) = sample_transcript();
        let (result, new_start) =
            apply_manage_context(&mut items, active_start, "reset", None).unwrap();
        assert_eq!(result["removed_items"], 5);
        assert_eq!(new_start, 0);
        assert_eq!(items.len(), 1);
        assert!(matches!(
            &items[0],
            InputItem::FunctionCall { call_id, .. } if call_id == "call_active"
        ));
    }
}
