//! The host-facing [`Runtime`]: the capability catalogue, the request protocol, and agent sessions.
//!
//! A runtime owns the capability catalogue, which is fixed when the runtime is built, the host
//! event queue, the open sessions, and the executor that all sessions share. Dropping a runtime
//! signals cancellation without waiting, so it is safe on a UI thread; [`Runtime::shutdown`]
//! waits for turns to finish.

use std::fmt;
use std::future::Future;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

use crate::agent::{
    AgentEngine, Conversation, SessionConfig, ToolCatalogue, TurnHandle, TurnRequest,
};
use crate::broker::{Broker, CancelReason, HostReport, ReportError, RequestKey, RequestLimits};
use crate::capability::Catalogue;
use crate::model::ProviderStatus;
use crate::queue::HostEventQueue;
use crate::time::{Clock, SystemClock};

/// The settings a [`Runtime`] keeps for its whole lifetime.
#[derive(Clone, Debug)]
pub struct RuntimeConfig {
    pub request_limits: RequestLimits,
    /// Threads that run agent turns, shared by all sessions. Must be at least 1.
    ///
    /// With 1, every turn runs on a single worker thread. With more, turns are spread across a pool
    /// of that many workers, so CPU-bound work between awaits (building context, validating
    /// schemas, decoding streamed responses) in one session does not delay the others. The
    /// default is the number of available cores. Ignored when a Tokio handle is injected with
    /// [`RuntimeBuilder::with_tokio_handle`].
    pub worker_threads: usize,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            request_limits: RequestLimits::default(),
            worker_threads: std::thread::available_parallelism().map_or(1, |cores| cores.get()),
        }
    }
}

/// Builder for supplying the capability catalogue and injecting a custom [`Clock`] or an existing
/// Tokio runtime handle while keeping [`Runtime`] a concrete handle.
pub struct RuntimeBuilder {
    config: RuntimeConfig,
    capabilities: Catalogue,
    clock: Option<Arc<dyn Clock>>,
    tokio_handle: Option<tokio::runtime::Handle>,
}

impl RuntimeBuilder {
    /// Starts a builder with the given configuration, no capabilities, and the system clock.
    pub fn new(config: RuntimeConfig) -> Self {
        Self {
            config,
            capabilities: Catalogue::new(),
            clock: None,
            tokio_handle: None,
        }
    }

    /// Exposes `catalogue` to every session. The catalogue is fixed for the runtime's lifetime.
    pub fn with_capabilities(mut self, catalogue: Catalogue) -> Self {
        self.capabilities = catalogue;
        self
    }

    /// Uses `clock` for timestamps, deadlines, and timeouts instead of the system clock, so
    /// tests can control time.
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = Some(clock);
        self
    }

    /// Runs agent turns, timers, and bundled HTTP I/O on `handle` instead of starting a Tokio
    /// runtime of [`Runtime`]'s own. [`RuntimeConfig::worker_threads`] is then ignored.
    ///
    /// Shut the [`Runtime`] down before the host drops the runtime behind `handle`.
    pub fn with_tokio_handle(mut self, handle: tokio::runtime::Handle) -> Self {
        self.tokio_handle = Some(handle);
        self
    }

    /// Validates the configuration, starts the agent runtime unless a Tokio handle is injected,
    /// and returns the runtime.
    ///
    /// Fails with [`RuntimeError::InvalidConfig`] if any request limit is zero, if the worker
    /// thread count is zero and no Tokio handle is injected, or if two capabilities map to the
    /// same tool name or a capability takes a built-in tool's name.
    pub fn build(self) -> Result<Runtime, RuntimeError> {
        let limits = &self.config.request_limits;
        if limits.max_input_bytes == 0
            || limits.max_output_bytes == 0
            || limits.queue_capacity == 0
            || limits.recent_per_session == 0
        {
            return Err(RuntimeError::InvalidConfig(
                "request limits must be positive".into(),
            ));
        }
        if self.tokio_handle.is_none() && self.config.worker_threads == 0 {
            return Err(RuntimeError::InvalidConfig(
                "worker_threads must be positive".into(),
            ));
        }
        let tools = ToolCatalogue::new(&self.capabilities)?;
        let executor = Arc::new(match self.tokio_handle {
            Some(handle) => Executor::with_handle(handle),
            None => Executor::start(self.config.worker_threads),
        });
        let clock = self.clock.unwrap_or_else(|| {
            Arc::new(SystemClock::with_handle(executor.handle().clone())) as Arc<dyn Clock>
        });
        let broker = Broker::with_clock(self.config.request_limits, clock.clone());
        let agents = AgentEngine::new(
            broker.clone(),
            self.capabilities,
            tools,
            clock,
            executor.clone(),
        );
        Ok(Runtime {
            broker,
            agents,
            executor,
        })
    }
}

/// Why a [`Runtime`] operation failed.
#[derive(Debug)]
pub enum RuntimeError {
    /// A session ID was invalid.
    InvalidSession,
    /// The runtime configuration was rejected.
    InvalidConfig(String),
    /// The runtime is shutting down or has shut down and accepts no new work.
    Closed,
    /// A failure inside the agent, such as an invalid session configuration, an unknown or closed
    /// session, a turn limit, a provider error, or an internal fault. The text is for people.
    Agent(String),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSession => write!(f, "session ID must not be empty"),
            Self::InvalidConfig(message) => write!(f, "invalid configuration: {message}"),
            Self::Closed => write!(f, "runtime is shutting down"),
            Self::Agent(message) => write!(f, "agent: {message}"),
        }
    }
}

impl std::error::Error for RuntimeError {}

/// The host-facing entry point: owns the capability catalogue, the host queue, the open sessions,
/// and the agent executor.
///
/// All methods are synchronous and take `&self`, so a runtime can be shared between threads.
/// Methods that can block say so; the rest return after short in-memory work.
pub struct Runtime {
    broker: Broker,
    agents: AgentEngine,
    executor: Arc<Executor>,
}

impl Runtime {
    /// Creates a runtime with the system clock and its own Tokio worker pool.
    ///
    /// Fails with [`RuntimeError::InvalidConfig`] if a request limit or the worker thread count is
    /// zero.
    pub fn new(config: RuntimeConfig) -> Result<Self, RuntimeError> {
        RuntimeBuilder::new(config).build()
    }

    /// Starts a [`RuntimeBuilder`], for example to supply capabilities or inject a clock.
    pub fn builder(config: RuntimeConfig) -> RuntimeBuilder {
        RuntimeBuilder::new(config)
    }

    /// The capabilities exposed to every session, fixed when the runtime was built.
    pub fn capabilities(&self) -> &Catalogue {
        self.agents.catalogue()
    }

    /// Returns the queue on which the host receives requests and cancellation signals. Every call
    /// returns a handle to the same queue, and the handle does not keep the runtime alive: after
    /// the runtime is dropped or shut down, it delivers the events that were already queued and
    /// then `None`.
    ///
    /// The queue is shared by all sessions of the runtime, and its request capacity
    /// ([`RequestLimits::queue_capacity`]) is shared too. Each event names its session, so a host
    /// with several sessions dispatches on [`RequestKey::session_id`].
    pub fn host_event_queue(&self) -> HostEventQueue {
        self.broker.queue()
    }

    /// Applies a lifecycle change for a request the host has received.
    ///
    /// The change is recorded before the call returns. It never waits for a turn or a model call,
    /// and only takes the broker's short in-memory lock.
    ///
    /// Fails, leaving the request unchanged, for any reason [`ReportError`] lists. A completion
    /// whose output exceeds the size limit also marks the request failed and returns
    /// [`ReportError::InvalidOutput`].
    pub fn report(&self, key: &RequestKey, report: HostReport) -> Result<(), ReportError> {
        self.broker.report(key, report)
    }

    /// Returns a snapshot of the session's live conversation (turns, messages, and action cards),
    /// or `None` if the session is unknown or was closed.
    pub fn conversation(&self, session_id: &str) -> Option<Conversation> {
        self.agents.conversation(session_id)
    }

    /// Creates an independent in-memory session and returns its generated ID.
    ///
    /// A runtime hosts any number of sessions. Each has its own provider, limits, history, and
    /// turns, and none can see another's. Fails with [`RuntimeError::Agent`] if the configuration
    /// is invalid (blank model, zero limits or timeouts, or a catalogue whose tool names
    /// collide), and [`RuntimeError::Closed`] after shutdown.
    pub fn create_session(&self, config: SessionConfig) -> Result<String, RuntimeError> {
        self.agents.open_session(config)
    }

    /// Starts a turn on the agent executor and returns its handle without waiting for the model.
    /// Turns of the same or different sessions run concurrently. Cancel an individual turn
    /// through [`TurnHandle::cancel`] or by dropping its handle.
    ///
    /// The turn uses the catalogue current at this call. Fails with [`RuntimeError::Agent`] if the
    /// message is blank, the catalogue's tool names collide, the session is unknown or closed, or
    /// `max_concurrent_turns` turns are already running (the turn is refused, not queued); and
    /// with [`RuntimeError::Closed`] after shutdown.
    pub fn start_turn(&self, request: TurnRequest) -> Result<TurnHandle, RuntimeError> {
        self.agents.start(request)
    }

    /// Asks the session's provider whether its backend is ready.
    ///
    /// Blocks the calling thread for as long as the provider's check takes, which can include
    /// network I/O, so avoid it on a UI thread. Returns `None` if the provider has no readiness
    /// check. Fails with [`RuntimeError::Agent`] if the session is unknown or closed or the check
    /// fails, and with [`RuntimeError::Closed`] after shutdown.
    pub fn check_provider(&self, session_id: &str) -> Result<Option<ProviderStatus>, RuntimeError> {
        self.agents.check_provider(session_id)
    }

    /// Stops agent work, asks the host to cancel outstanding requests, and discards the session.
    ///
    /// Blocks until the session's running turns have finished, which can take up to
    /// [`host_cancellation_timeout`](crate::agent::AgentLimits::host_cancellation_timeout) if the
    /// host has not confirmed cancelling a request. Conversation and request state are then
    /// dropped. Other sessions are not affected. Fails with [`RuntimeError::Agent`] if the
    /// session is unknown or already closed.
    pub fn close_session(&self, session_id: &str) -> Result<(), RuntimeError> {
        // Both steps run even if the first fails, so the host is still asked to cancel.
        let closed = self.agents.close_session(session_id);
        self.broker
            .cancel_session(session_id, CancelReason::SessionClosed);
        closed?;
        self.broker.forget_session(session_id);
        self.agents.remove_session(session_id)
    }

    /// Cancels the session's running turns and asks the host to cancel its outstanding requests.
    ///
    /// Does not wait for either, and the session stays open for new turns. Fails with
    /// [`RuntimeError::InvalidSession`] if the ID is blank; an unknown ID cancels nothing.
    pub fn cancel_session(&self, session_id: &str) -> Result<(), RuntimeError> {
        if session_id.trim().is_empty() {
            return Err(RuntimeError::InvalidSession);
        }
        self.agents.cancel_session(session_id)?;
        self.broker
            .cancel_session(session_id, CancelReason::TurnCancelled);
        Ok(())
    }

    /// Stops admission, signals the active turns and outstanding requests, and waits for the turns
    /// to finish.
    ///
    /// Blocks until running turns and any owned worker threads have stopped, so do not call it
    /// from a UI thread; dropping the runtime is the non-blocking alternative. Afterwards
    /// `start_turn` and `create_session` fail with [`RuntimeError::Closed`].
    pub fn shutdown(&self) -> Result<(), RuntimeError> {
        // Closing the broker first makes Shutdown the reason the host sees; turns cancelled
        // afterwards find their requests already signalled.
        self.broker.close();
        self.agents.cancel_all();
        let finished = self.agents.shutdown();
        self.executor.close();
        self.executor.join();
        finished
    }
}

/// Dropping signals cancellation and shuts down any owned runtime in the background without
/// blocking, so it is safe on a UI thread; call [`Runtime::shutdown`] to wait. Afterwards, a
/// [`Responder`](crate::broker::Responder) fails with [`ReportError::Closed`].
impl Drop for Runtime {
    fn drop(&mut self) {
        self.broker.close();
        self.agents.cancel_all();
        self.broker.close_reports();
        self.executor.close();
    }
}

#[derive(Debug)]
pub(crate) struct Closed;

struct TrackerState {
    count: usize,
    closed: bool,
}

/// Counts running tasks and refuses new ones once closed. Admission and closing share one lock,
/// so a task is either counted before the executor looks or rejected, never silently dropped.
/// The tracker is finished once it is closed and no task is counted.
struct TaskTracker {
    state: Mutex<TrackerState>,
    idle: Condvar,
}

impl TaskTracker {
    fn new() -> Self {
        Self {
            state: Mutex::new(TrackerState {
                count: 0,
                closed: false,
            }),
            idle: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, TrackerState> {
        // The state is updated in whole steps, so it stays usable after a panic elsewhere.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn enter(self: &Arc<Self>) -> Result<TaskGuard, Closed> {
        let mut state = self.lock();
        if state.closed {
            return Err(Closed);
        }
        state.count += 1;
        Ok(TaskGuard {
            tracker: Arc::clone(self),
        })
    }

    fn close(&self) {
        let mut state = self.lock();
        state.closed = true;
        if state.count == 0 {
            self.idle.notify_all();
        }
    }

    fn exit(&self) {
        let mut state = self.lock();
        state.count = state.count.saturating_sub(1);
        if state.closed && state.count == 0 {
            self.idle.notify_all();
        }
    }

    /// Blocks the calling thread until the tracker is closed and no task is counted.
    fn wait_finished(&self) {
        let mut state = self.lock();
        while !(state.closed && state.count == 0) {
            state = self
                .idle
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

struct TaskGuard {
    tracker: Arc<TaskTracker>,
}

impl Drop for TaskGuard {
    fn drop(&mut self) {
        self.tracker.exit();
    }
}

/// Runs every agent turn, from every session, as a task on a Tokio runtime — either one this
/// crate owns or one the host shared via [`RuntimeBuilder::with_tokio_handle`].
pub(crate) struct Executor {
    handle: tokio::runtime::Handle,
    /// Present only when this executor created and owns its Tokio runtime.
    owned: Mutex<Option<tokio::runtime::Runtime>>,
    tasks: Arc<TaskTracker>,
}

impl Executor {
    pub(crate) fn start(worker_threads: usize) -> Self {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(worker_threads)
            .thread_name("combosight-worker")
            .enable_all()
            .build()
            .expect("failed to build the agent executor");
        let handle = runtime.handle().clone();
        Self {
            handle,
            owned: Mutex::new(Some(runtime)),
            tasks: Arc::new(TaskTracker::new()),
        }
    }

    pub(crate) fn with_handle(handle: tokio::runtime::Handle) -> Self {
        Self {
            handle,
            owned: Mutex::new(None),
            tasks: Arc::new(TaskTracker::new()),
        }
    }

    pub(crate) fn handle(&self) -> &tokio::runtime::Handle {
        &self.handle
    }

    pub(crate) fn enter(&self) -> tokio::runtime::EnterGuard<'_> {
        self.handle.enter()
    }

    pub(crate) fn spawn<F>(&self, future: F) -> Result<(), Closed>
    where
        F: Future + Send + 'static,
    {
        let guard = self.tasks.enter()?;
        drop(self.handle.spawn(async move {
            let _guard = guard;
            future.await;
        }));
        Ok(())
    }

    pub(crate) fn close(&self) {
        self.tasks.close();
    }

    pub(crate) fn join(&self) {
        self.tasks.wait_finished();
        if let Some(runtime) = self
            .owned
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            drop(runtime);
        }
    }
}

impl Drop for Executor {
    fn drop(&mut self) {
        // Non-blocking teardown so dropping a `Runtime` on a UI thread or inside another Tokio
        // runtime never blocks or panics.
        if let Some(runtime) = self
            .owned
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            runtime.shutdown_background();
        }
    }
}

/// Returns the active Tokio runtime handle when called inside a Tokio context, or lazily starts a
/// single shared fallback runtime for standalone synchronous callers (such as `ModelProvider`
/// probes or `SystemClock::new` outside any `Runtime`).
pub(crate) fn fallback_tokio_handle() -> tokio::runtime::Handle {
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        return handle;
    }
    static FALLBACK: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    FALLBACK
        .get_or_init(|| {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(1)
                .thread_name("combosight-fallback")
                .enable_all()
                .build()
                .expect("failed to build the fallback Tokio runtime")
        })
        .handle()
        .clone()
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;

    #[test]
    fn spawn_runs_tasks_and_rejects_them_once_closed() {
        let executor = Executor::start(1);
        let (done_tx, done_rx) = mpsc::channel();
        executor
            .spawn(async move { done_tx.send(()).unwrap() })
            .unwrap();
        done_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        executor.close();
        assert!(executor.spawn(async {}).is_err());
        executor.join();
    }

    #[test]
    fn a_worker_pool_runs_tasks_in_parallel() {
        let executor = Executor::start(2);
        // Each task waits for the other, so both only finish if they run at the same time.
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let (done_tx, done_rx) = mpsc::channel();
        for _ in 0..2 {
            let barrier = barrier.clone();
            let done_tx = done_tx.clone();
            executor
                .spawn(async move {
                    barrier.wait();
                    done_tx.send(()).unwrap();
                })
                .unwrap();
        }
        for _ in 0..2 {
            done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        executor.close();
        executor.join();
    }

    #[test]
    fn an_injected_handle_runs_tasks_and_rejects_them_once_closed() {
        let host = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let executor = Executor::with_handle(host.handle().clone());
        let (done_tx, done_rx) = mpsc::channel();
        executor
            .spawn(async move { done_tx.send(()).unwrap() })
            .unwrap();
        done_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        executor.close();
        assert!(executor.spawn(async {}).is_err());
        executor.join();
    }

    #[test]
    fn join_waits_for_an_injected_task_that_is_still_running() {
        let host = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let executor = Executor::with_handle(host.handle().clone());
        let (release_tx, release_rx) = tokio::sync::oneshot::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel();
        executor
            .spawn(async move {
                release_rx.await.ok();
                done_tx.send(()).unwrap();
            })
            .unwrap();
        executor.close();
        let joiner = std::thread::spawn(move || {
            executor.join();
        });
        // The task is still running on the host runtime, so the join must not have returned.
        std::thread::sleep(Duration::from_millis(30));
        assert!(!joiner.is_finished());
        release_tx.send(()).unwrap();
        joiner.join().unwrap();
        done_rx
            .try_recv()
            .expect("the task completed before join returned");
        drop(host);
    }

    #[test]
    fn close_lets_an_admitted_task_finish_before_the_thread_exits() {
        let executor = Executor::start(1);
        let (release_tx, release_rx) = tokio::sync::oneshot::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel();
        executor
            .spawn(async move {
                release_rx.await.ok();
                done_tx.send(()).unwrap();
            })
            .unwrap();
        executor.close();
        assert!(done_rx.recv_timeout(Duration::from_millis(30)).is_err());
        release_tx.send(()).unwrap();
        executor.join();
        done_rx.try_recv().expect("the task completed before exit");
    }
}
