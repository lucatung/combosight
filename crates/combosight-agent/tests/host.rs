mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;

use combosight_agent::agent::{TurnHandle, TurnStatus};
use combosight_agent::broker::{
    CancelReason, CapabilityRequest, HostError, HostReport, ReportError, RequestLimits,
    RequestStatus,
};
use combosight_agent::model::{Script, ScriptedProvider};
use combosight_agent::queue::{HostEvent, HostEventQueue};
use combosight_agent::runtime::{Runtime, RuntimeConfig, RuntimeError};
use serde_json::json;

use common::{
    WAIT_LIMIT, action, catalogue, config, echo, outcome_within, recv_within, reply, runtime, turn,
};

fn session(runtime: &Runtime, scripts: Vec<Script>) -> String {
    runtime
        .create_session(config(Arc::new(ScriptedProvider::new(scripts))))
        .unwrap()
}

fn next_request(queue: &HostEventQueue) -> CapabilityRequest {
    match recv_within(queue) {
        Some(HostEvent::Request(request)) => *request,
        other => panic!("expected a request, got {other:?}"),
    }
}

#[test]
fn a_ui_thread_drains_the_queue_after_a_wake_and_reports_outcomes() {
    let runtime = runtime();
    let session_id = session(
        &runtime,
        vec![echo(json!({"text": "hello"})), reply("done")],
    );
    let (wake, woken) = mpsc::channel::<()>();
    let queue = runtime.host_event_queue();
    queue.set_wake(Some(Arc::new(move || {
        let _ = wake.send(());
    })));
    let ui = std::thread::spawn(move || {
        woken.recv().unwrap();
        let Some(HostEvent::Request(request)) = queue.try_recv() else {
            panic!("a request should be queued when the wake fires");
        };
        assert_eq!(request.input, json!({"text": "hello"}));
        let responder = request.responder();
        responder.accepted(Some("command_42".into())).unwrap();
        responder.completed(json!({"text": "hello"})).unwrap();
    });
    let handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status(), TurnStatus::Succeeded);
    ui.join().unwrap();
    let conversation = runtime.conversation(&session_id).unwrap();
    let tool_call = &conversation.turns[0].messages[1].tool_calls[0];
    assert_eq!(tool_call.request_id.as_deref(), Some("request_1"));
    assert_eq!(tool_call.state, "completed");
}

#[derive(Default)]
struct WakeCounter(AtomicUsize);

impl Wake for WakeCounter {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

fn counting_waker() -> (Arc<WakeCounter>, Waker) {
    let counter = Arc::new(WakeCounter::default());
    let waker = Waker::from(counter.clone());
    (counter, waker)
}

#[test]
fn a_turn_outcome_polls_with_a_waker() {
    let runtime = runtime();
    let session_id = session(
        &runtime,
        vec![echo(json!({"text": "hello"})), reply("done")],
    );
    let handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let request = next_request(&runtime.host_event_queue());
    let (counter, waker) = counting_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(matches!(handle.poll_outcome(&mut cx), Poll::Pending));
    assert_eq!(counter.0.load(Ordering::SeqCst), 0);
    runtime
        .report(
            &request.key(),
            HostReport::Completed {
                output: json!({"text": "hello"}),
            },
        )
        .unwrap();
    // The waker is only registered while the turn is pending, so it fires when the turn settles.
    common::wait_until(|| counter.0.load(Ordering::SeqCst) >= 1);
    let Poll::Ready(outcome) = handle.poll_outcome(&mut cx) else {
        panic!("woken before the turn settled");
    };
    let outcome = outcome.unwrap();
    assert_eq!(outcome.status(), TurnStatus::Succeeded);
}

#[test]
fn request_keys_keep_runtimes_with_the_same_request_id_apart() {
    let runtime = common::runtime();
    let other = common::runtime();
    let queue = runtime.host_event_queue();
    let first_id = session(&runtime, vec![echo(json!({"text": "a"})), reply("done")]);
    let second_id = session(&other, vec![echo(json!({"text": "b"}))]);
    let first_turn = runtime.start_turn(turn(&first_id, "go")).unwrap();
    let second_turn = other.start_turn(turn(&second_id, "go")).unwrap();
    let other_queue = other.host_event_queue();
    let first = next_request(&queue);
    let second = next_request(&other_queue);
    assert_eq!(first.request_id, "request_1");
    assert_eq!(second.request_id, "request_1");
    assert_eq!(second.session_id, second_id);
    // A request the host has not received cannot be reported on, even with a matching ID.
    assert!(matches!(
        runtime.report(&second.key(), HostReport::Cancelled),
        Err(ReportError::UnknownRequest)
    ));
    assert!(matches!(
        other.report(&first.key(), HostReport::Cancelled),
        Err(ReportError::UnknownRequest)
    ));

    runtime
        .report(
            &first.key(),
            HostReport::Completed {
                output: json!({"text": "a"}),
            },
        )
        .unwrap();
    assert_eq!(
        outcome_within(&first_turn).unwrap().status(),
        TurnStatus::Succeeded
    );
    assert!(matches!(
        runtime.report(&first.key(), HostReport::Running),
        Err(ReportError::AlreadyFinal(RequestStatus::Completed))
    ));

    second_turn.cancel();
    assert_eq!(
        outcome_within(&second_turn).unwrap().status(),
        TurnStatus::Cancelled
    );
    assert!(matches!(
        recv_within(&other_queue),
        Some(HostEvent::CancelRequested { key, reason: CancelReason::TurnCancelled })
            if key == second.key()
    ));
    assert!(second.cancellation.is_cancelled());
    assert!(!first.cancellation.is_cancelled());
    assert!(matches!(
        runtime.report(&first.key(), HostReport::Cancelled),
        Err(ReportError::AlreadyFinal(RequestStatus::Completed))
    ));
    other.report(&second.key(), HostReport::Cancelled).unwrap();
    assert!(matches!(
        other.report(&second.key(), HostReport::Running),
        Err(ReportError::AlreadyFinal(RequestStatus::Cancelled))
    ));
}

#[test]
fn closing_an_in_memory_session_cancels_its_requests_and_forgets_it() {
    let runtime = runtime();
    let session_id = session(&runtime, vec![echo(json!({"text": "slow"}))]);
    let queue = runtime.host_event_queue();
    let handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let request = next_request(&queue);
    runtime.report(&request.key(), HostReport::Running).unwrap();

    runtime.close_session(&session_id).unwrap();
    assert_eq!(
        outcome_within(&handle).unwrap().status(),
        TurnStatus::Cancelled
    );
    assert!(request.cancellation.is_cancelled());
    // The session is gone, but the host still needs to hear that it should stop.
    assert!(matches!(
        recv_within(&queue),
        Some(HostEvent::CancelRequested { key, .. }) if key == request.key()
    ));
    assert!(queue.try_recv().is_none());
    assert!(runtime.conversation(&session_id).is_none());
    assert!(matches!(
        runtime.report(&request.key(), HostReport::Cancelled),
        Err(ReportError::UnknownRequest)
    ));
    assert!(runtime.start_turn(turn(&session_id, "again")).is_err());
}

#[test]
fn shutdown_closes_the_queue_after_signalling_outstanding_work() {
    let runtime = runtime();
    let session_id = session(&runtime, vec![echo(json!({"text": "slow"}))]);
    let queue = runtime.host_event_queue();
    let handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let request = next_request(&queue);
    runtime.shutdown().unwrap();
    assert_eq!(
        outcome_within(&handle).unwrap().status(),
        TurnStatus::Cancelled
    );
    assert!(matches!(
        recv_within(&queue),
        Some(HostEvent::CancelRequested { key, reason: CancelReason::Shutdown })
            if key == request.key()
    ));
    assert!(recv_within(&queue).is_none());
}

#[test]
fn runtime_configuration_is_validated() {
    let config = RuntimeConfig {
        request_limits: RequestLimits {
            queue_capacity: 0,
            ..RequestLimits::default()
        },
        ..RuntimeConfig::default()
    };
    assert!(Runtime::new(config).is_err());

    let config = RuntimeConfig {
        worker_threads: 0,
        ..RuntimeConfig::default()
    };
    assert!(Runtime::new(config).is_err());

    let conflicting = Runtime::builder(RuntimeConfig::default())
        .with_capabilities(catalogue(&["a.b__c", "a__b.c"]))
        .build();
    assert!(matches!(conflicting, Err(RuntimeError::InvalidConfig(_))));
}

/// Starts a turn whose model proposes one call of `capability` (such as `test.echo`).
fn start_call(runtime: &Runtime, capability: &str) -> TurnHandle {
    let tool = capability.replace('.', "__");
    let session_id = session(
        runtime,
        vec![
            action("call_1", &tool, json!({"text": capability})),
            reply("done"),
        ],
    );
    runtime.start_turn(turn(&session_id, "go")).unwrap()
}

#[test]
fn refused_reports_are_returned_directly_and_leave_the_request_unchanged() {
    let runtime = runtime();
    let session_id = session(&runtime, vec![echo(json!({"text": "hi"})), reply("done")]);
    let queue = runtime.host_event_queue();
    let handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let request = next_request(&queue);

    runtime.report(&request.key(), HostReport::Running).unwrap();
    assert!(matches!(
        runtime.report(
            &request.key(),
            HostReport::Rejected(HostError::new("late", "too late"))
        ),
        Err(ReportError::InvalidTransition {
            from: RequestStatus::Running,
            report: "rejected",
        })
    ));
    assert!(queue.is_empty(), "a refusal is returned, not queued");

    request
        .responder()
        .completed(json!({"text": "hi"}))
        .unwrap();
    assert_eq!(
        outcome_within(&handle).unwrap().status(),
        TurnStatus::Succeeded
    );
}

#[test]
fn an_oversized_completion_fails_the_request_and_returns_the_violation() {
    let runtime = Arc::new(
        Runtime::builder(RuntimeConfig {
            request_limits: RequestLimits {
                max_output_bytes: 16,
                ..RequestLimits::default()
            },
            ..RuntimeConfig::default()
        })
        .with_capabilities(catalogue(&["test.echo"]))
        .build()
        .unwrap(),
    );
    let session_id = session(&runtime, vec![echo(json!({"text": "hi"})), reply("done")]);
    let queue = runtime.host_event_queue();
    let _handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let request = next_request(&queue);

    assert!(matches!(
        request
            .responder()
            .completed(json!({"text": "this output is far too large"})),
        Err(ReportError::InvalidOutput(_))
    ));
    assert!(matches!(
        runtime.report(&request.key(), HostReport::Running),
        Err(ReportError::AlreadyFinal(RequestStatus::Failed))
    ));
    assert!(queue.is_empty(), "nothing is bounced back to the queue");
}

#[test]
fn sequential_reports_apply_in_call_order() {
    let runtime = runtime();
    let session_id = session(&runtime, vec![echo(json!({"text": "hi"})), reply("done")]);
    let queue = runtime.host_event_queue();
    let handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let request = next_request(&queue);

    let responder = request.responder();
    responder.accepted(Some("op_7".into())).unwrap();
    responder.running().unwrap();
    responder.progress(Some(0.5), None).unwrap();
    responder.completed(json!({"text": "hi"})).unwrap();

    assert_eq!(
        outcome_within(&handle).unwrap().status(),
        TurnStatus::Succeeded
    );
    assert!(matches!(
        runtime.report(&request.key(), HostReport::Running),
        Err(ReportError::AlreadyFinal(RequestStatus::Completed))
    ));
    assert!(queue.is_empty(), "no refusal expected");
}

#[test]
fn a_receiving_thread_forwards_events_into_the_hosts_own_channel() {
    let runtime = runtime();
    let queue = runtime.host_event_queue();
    let (sender, receiver) = mpsc::channel();
    let forwarder = std::thread::spawn(move || {
        while let Some(event) = queue.recv() {
            if sender.send(event).is_err() {
                break;
            }
        }
    });

    let handle = start_call(&runtime, "test.echo");
    let Ok(HostEvent::Request(request)) = receiver.recv_timeout(WAIT_LIMIT) else {
        panic!("the request should arrive on the channel");
    };
    request.responder().completed(json!({"text": "x"})).unwrap();
    assert_eq!(
        outcome_within(&handle).unwrap().status(),
        TurnStatus::Succeeded
    );
    runtime.shutdown().unwrap();
    forwarder.join().unwrap();
    assert!(receiver.recv_timeout(WAIT_LIMIT).is_err());
}

#[test]
fn a_dispatcher_thread_ends_when_the_runtime_shuts_down() {
    let runtime = runtime();
    let handled = Arc::new(AtomicUsize::new(0));
    let counter = handled.clone();
    let queue = runtime.host_event_queue();
    let dispatcher = std::thread::spawn(move || {
        while let Some(event) = queue.recv() {
            if let HostEvent::Request(request) = event {
                counter.fetch_add(1, Ordering::SeqCst);
                request
                    .responder()
                    .completed(json!({"text": request.input["text"]}))
                    .unwrap();
            }
        }
    });

    let handle = start_call(&runtime, "test.echo");
    assert_eq!(
        outcome_within(&handle).unwrap().status(),
        TurnStatus::Succeeded
    );
    assert_eq!(handled.load(Ordering::SeqCst), 1);
    runtime.shutdown().unwrap();
    dispatcher.join().unwrap();
}
#[test]
fn an_async_host_awaits_events_and_answers_through_a_responder() {
    struct Unpark(Thread);
    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    fn block_on<T>(future: impl std::future::Future<Output = T>) -> T {
        let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
        let mut cx = Context::from_waker(&waker);
        let mut future = std::pin::pin!(future);
        loop {
            if let Poll::Ready(value) = future.as_mut().poll(&mut cx) {
                return value;
            }
            std::thread::park();
        }
    }

    let runtime = runtime();
    let queue = runtime.host_event_queue();
    let handle = start_call(&runtime, "test.echo");
    let event = block_on(std::future::poll_fn(|cx| queue.poll_recv(cx)));
    let Some(HostEvent::Request(request)) = event else {
        panic!("expected a request");
    };
    request
        .responder()
        .completed(json!({"text": "ok"}))
        .unwrap();
    assert_eq!(
        outcome_within(&handle).unwrap().status(),
        TurnStatus::Succeeded
    );
}

#[test]
fn shutdown_settles_confirmed_cancellations_and_refuses_later_reports() {
    let runtime = runtime();
    let session_id = session(&runtime, vec![echo(json!({"text": "slow"}))]);
    let queue = runtime.host_event_queue();
    let _handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let request = next_request(&queue);

    // The host confirms the cancellation before the runtime shuts down; the turn receives the
    // cancelled outcome on its own, so this test only follows the request record.
    request.responder().cancelled().unwrap();
    runtime.shutdown().unwrap();
    assert!(matches!(
        runtime.report(&request.key(), HostReport::Running),
        Err(ReportError::AlreadyFinal(RequestStatus::Cancelled))
    ));
}

#[test]
fn a_responder_outlives_the_runtime_but_only_reports_closed() {
    let runtime = runtime();
    let session_id = session(&runtime, vec![echo(json!({"text": "hi"}))]);
    let queue = runtime.host_event_queue();
    let _handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let request = next_request(&queue);
    let responder = request.responder();
    runtime.shutdown().unwrap();
    drop(runtime);
    assert!(matches!(
        responder.report(HostReport::Running),
        Err(ReportError::Closed)
    ));
    // Shutdown's cancel signal is still delivered, but nothing is bounced back.
    assert!(matches!(
        recv_within(&queue),
        Some(HostEvent::CancelRequested { key, .. }) if key == request.key()
    ));
    assert!(queue.try_recv().is_none());
}

#[test]
fn dropping_the_runtime_closes_responders_while_turns_still_unwind() {
    let runtime = runtime();
    let session_id = session(&runtime, vec![echo(json!({"text": "hi"}))]);
    let queue = runtime.host_event_queue();
    let _handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let request = next_request(&queue);
    let responder = request.responder();

    // The turn owns the broker while it unwinds, so a weak reference alone is not enough to
    // detect the drop.
    drop(runtime);
    assert!(matches!(
        responder.report(HostReport::Running),
        Err(ReportError::Closed)
    ));
}
