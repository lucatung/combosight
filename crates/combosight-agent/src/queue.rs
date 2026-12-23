//! The host event queue: where the broker hands published requests and cancellation signals to the
//! host. Hosts drain it with [`HostEventQueue::try_recv`]; [`HostEventQueue::set_wake`] can notify
//! an event loop when work arrives or the runtime shuts down.
//!
//! The queue is shared by every session of the runtime and has one logical consumer. A host that
//! drains slower than turns publish receives
//! [`PublishError::QueueFull`](crate::broker::PublishError::QueueFull); cancellation signals are
//! never refused.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::broker::{CancelReason, CapabilityRequest, RequestKey};

/// Callback invoked when the host queue becomes readable or closes. It runs outside queue
/// locks, so it should return quickly.
pub type WakeCallback = Arc<dyn Fn() + Send + Sync>;

/// What the host receives from [`HostEventQueue`].
#[derive(Clone, Debug)]
pub enum HostEvent {
    /// A new request to execute (or reject).
    Request(Box<CapabilityRequest>),
    /// The agent wants the host to stop a request it has already received. Sent when the request
    /// moves to `CancelRequested` or `TimedOut`; the host still reports the outcome.
    CancelRequested {
        key: RequestKey,
        reason: CancelReason,
    },
}

/// The host's handle to published requests and cancellation signals. Cloning yields another
/// handle to the same queue.
#[derive(Clone)]
pub struct HostEventQueue {
    inner: Arc<Inner>,
}

struct Inner {
    state: Mutex<State>,
    capacity: usize,
}

struct State {
    events: VecDeque<HostEvent>,
    closed: bool,
    wake: Option<WakeCallback>,
}

impl HostEventQueue {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            inner: Arc::new(Inner {
                state: Mutex::new(State {
                    events: VecDeque::new(),
                    closed: false,
                    wake: None,
                }),
                capacity,
            }),
        }
    }

    /// Returns the next event without blocking, or `None` if the queue is empty.
    pub fn try_recv(&self) -> Option<HostEvent> {
        self.lock().events.pop_front()
    }

    /// Whether the runtime has shut down and no more requests will be published.
    ///
    /// Cancellation signals for outstanding requests may still be queued after shutdown.
    pub fn is_closed(&self) -> bool {
        self.lock().closed
    }

    /// The callback runs without the agent's locks held, for example to wake a UI event loop.
    ///
    /// A burst of events may run the callback once per event, and it also runs on shutdown, so it
    /// should be cheap and idempotent; posting one user event or requesting one redraw is enough.
    pub fn set_wake(&self, wake: Option<WakeCallback>) {
        self.lock().wake = wake;
    }

    /// Whether another request fits under the capacity. Callers must serialize producers, because
    /// the answer is stale as soon as someone else pushes.
    pub(crate) fn has_room(&self) -> bool {
        self.lock().events.len() < self.inner.capacity
    }

    /// Queues an event without a capacity check, so urgent signals such as cancellations are never
    /// refused. Returns the wake callback for the caller to run once its own locks are released.
    pub(crate) fn push(&self, event: HostEvent) -> Option<WakeCallback> {
        let mut state = self.lock();
        state.events.push_back(event);
        state.wake.clone()
    }

    /// Removes the queued events for which `keep` returns false.
    pub(crate) fn retain(&self, keep: impl FnMut(&HostEvent) -> bool) {
        self.lock().events.retain(keep);
    }

    /// Marks the queue closed and wakes the host so it can observe shutdown.
    pub(crate) fn close(&self) {
        let wake = {
            let mut state = self.lock();
            state.closed = true;
            state.wake.clone()
        };
        if let Some(wake) = wake {
            wake();
        }
    }

    // Every critical section is a short `VecDeque` operation that cannot leave the state
    // half-updated, so a poisoned lock is still consistent and is used as is.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.inner
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn queue(capacity: usize) -> HostEventQueue {
        HostEventQueue::new(capacity)
    }

    fn event(number: u32) -> HostEvent {
        HostEvent::CancelRequested {
            key: RequestKey::new("session", format!("request_{number}")),
            reason: CancelReason::Shutdown,
        }
    }

    fn number(event: HostEvent) -> String {
        match event {
            HostEvent::CancelRequested { key, .. } => key.request_id,
            HostEvent::Request(_) => unreachable!("tests queue only cancellations"),
        }
    }

    #[test]
    fn room_follows_the_capacity_and_frees_up_as_events_are_taken() {
        let queue = queue(1);
        assert!(queue.has_room());
        queue.push(event(1));
        assert!(!queue.has_room());
        queue.push(event(2));
        assert!(!queue.has_room());
        assert_eq!(number(queue.try_recv().unwrap()), "request_1");
        assert!(queue.try_recv().is_some());
        assert!(queue.has_room());
    }

    #[test]
    fn retain_removes_matching_events() {
        let queue = queue(8);
        queue.push(event(1));
        queue.push(event(2));
        queue.retain(|event| matches!(event, HostEvent::CancelRequested { key, .. } if key.request_id == "request_2"));
        assert_eq!(number(queue.try_recv().unwrap()), "request_2");
        assert!(queue.try_recv().is_none());
    }

    #[test]
    fn close_keeps_queued_events_and_wakes_the_host() {
        let queue = queue(1);
        let wakes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = wakes.clone();
        queue.set_wake(Some(Arc::new(move || {
            counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        })));
        queue.push(event(1));
        queue.close();
        assert!(queue.is_closed());
        assert_eq!(wakes.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(number(queue.try_recv().unwrap()), "request_1");
        assert!(queue.try_recv().is_none());
    }
}
