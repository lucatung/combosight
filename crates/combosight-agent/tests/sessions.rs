mod common;

use std::collections::BTreeSet;
use std::sync::Arc;

use combosight_agent::agent::TurnStatus;
use combosight_agent::broker::{HostReport, ReportError, RequestKey, RequestLimits, RequestStatus};
use combosight_agent::model::ScriptedProvider;
use combosight_agent::runtime::{Runtime, RuntimeConfig};
use serde_json::json;

use common::{app, config, echo, outcome_within, reply, runtime, turn, wait_until};

#[test]
fn session_conversation_is_recorded_and_discarded_on_close() {
    let runtime = runtime();
    let id = runtime
        .create_session(config(Arc::new(ScriptedProvider::new([reply("hello")]))))
        .unwrap();

    let handle = runtime.start_turn(turn(&id, "hi")).unwrap();
    assert_eq!(
        outcome_within(&handle).unwrap().result.as_deref().unwrap(),
        "hello"
    );
    let conversation = runtime.conversation(&id).unwrap();
    assert_eq!(conversation.session_id, id);
    assert_eq!(conversation.turns.len(), 1);
    assert_eq!(conversation.turns[0].status, TurnStatus::Succeeded);

    runtime.close_session(&id).unwrap();
    assert!(runtime.conversation(&id).is_none());
}

#[test]
fn a_runtime_hosts_many_sessions_and_can_create_more_after_a_close() {
    let runtime = runtime();
    let create = |text: &str| {
        runtime
            .create_session(config(Arc::new(ScriptedProvider::new([reply(text)]))))
            .unwrap()
    };
    let first = create("one");
    let second = create("two");
    assert_ne!(first, second);

    runtime.close_session(&first).unwrap();
    let third = create("three");
    assert_ne!(third, first);

    assert!(runtime.conversation(&first).is_none());
    assert!(runtime.conversation(&second).is_some());
    assert!(runtime.conversation(&third).is_some());
    assert_eq!(
        runtime
            .start_turn(turn(&second, "hi"))
            .unwrap()
            .outcome()
            .unwrap()
            .result
            .as_deref()
            .unwrap(),
        "two"
    );
    assert!(runtime.start_turn(turn(&first, "hi")).is_err());
}

#[test]
fn concurrent_creation_admits_every_session() {
    const SESSIONS: usize = 8;
    let runtime = runtime();
    let barrier = std::sync::Barrier::new(SESSIONS);
    let ids: BTreeSet<_> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..SESSIONS)
            .map(|_| {
                scope.spawn(|| {
                    barrier.wait();
                    runtime
                        .create_session(config(Arc::new(ScriptedProvider::new([]))))
                        .unwrap()
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect()
    });
    assert_eq!(ids.len(), SESSIONS);
    for id in &ids {
        assert!(runtime.conversation(id).is_some());
    }
}

#[test]
fn sessions_number_turns_and_requests_independently() {
    let (runtime, log) = app();
    let create = || {
        runtime
            .create_session(config(Arc::new(ScriptedProvider::new([
                echo(json!({"text": "hello"})),
                reply("done"),
            ]))))
            .unwrap()
    };
    let (first, second) = (create(), create());
    for id in [&first, &second] {
        let handle = runtime.start_turn(turn(id, "echo")).unwrap();
        assert_eq!(handle.turn_id, "turn_1");
        assert_eq!(
            outcome_within(&handle).unwrap().status(),
            TurnStatus::Succeeded
        );
    }
    assert_eq!(log.count(), 2);
    for (index, id) in [&first, &second].into_iter().enumerate() {
        let request = log.request(index);
        assert_eq!(request.request_id, "request_1");
        assert_eq!(request.session_id, *id);
        assert_eq!(runtime.conversation(id).unwrap().session_id, *id);
    }
}

#[test]
fn turns_in_different_sessions_run_at_the_same_time_on_one_worker() {
    turns_in_different_sessions_run_at_the_same_time(1);
}

#[test]
fn turns_in_different_sessions_run_at_the_same_time_on_a_worker_pool() {
    turns_in_different_sessions_run_at_the_same_time(4);
}

fn turns_in_different_sessions_run_at_the_same_time(worker_threads: usize) {
    const SESSIONS: usize = 6;
    let runtime = Arc::new(
        Runtime::builder(RuntimeConfig {
            worker_threads,
            ..RuntimeConfig::default()
        })
        .with_capabilities(common::catalogue(&["test.echo"]))
        .build()
        .unwrap(),
    );
    let log = common::spawn_echo_host(&runtime);
    let sessions: Vec<_> = (0..SESSIONS)
        .map(|_| {
            runtime
                .create_session(config(Arc::new(ScriptedProvider::new([
                    echo(json!({"text": "hold", "wait": true})),
                    reply("done"),
                ]))))
                .unwrap()
        })
        .collect();
    let handles: Vec<_> = sessions
        .iter()
        .map(|id| runtime.start_turn(turn(id, "go")).unwrap())
        .collect();

    // Every turn is waiting on the host at once; none is queued behind another.
    wait_until(|| log.count() == SESSIONS);
    let requested: BTreeSet<_> = (0..SESSIONS)
        .map(|index| log.request(index).session_id)
        .collect();
    assert_eq!(requested, sessions.iter().cloned().collect());

    // Cancelling one session leaves the others waiting.
    runtime.cancel_session(&sessions[0]).unwrap();
    assert_eq!(
        outcome_within(&handles[0]).unwrap().status(),
        TurnStatus::Cancelled
    );
    assert!(handles[1..].iter().all(|handle| !handle.is_finished()));
    for id in &sessions[1..] {
        runtime.cancel_session(id).unwrap();
    }
    for handle in &handles[1..] {
        assert_eq!(
            outcome_within(handle).unwrap().status(),
            TurnStatus::Cancelled
        );
    }
}

#[test]
fn closing_one_session_leaves_the_others_running() {
    let (runtime, log) = app();
    let create = || {
        runtime
            .create_session(config(Arc::new(ScriptedProvider::new([
                echo(json!({"text": "hold", "wait": true})),
                reply("done"),
            ]))))
            .unwrap()
    };
    let (closing, staying) = (create(), create());
    let closing_handle = runtime.start_turn(turn(&closing, "go")).unwrap();
    let staying_handle = runtime.start_turn(turn(&staying, "go")).unwrap();
    wait_until(|| log.count() == 2);

    runtime.close_session(&closing).unwrap();
    assert_eq!(
        outcome_within(&closing_handle).unwrap().status(),
        TurnStatus::Cancelled
    );
    assert!(!staying_handle.is_finished());
    assert!(runtime.conversation(&closing).is_none());
    assert!(runtime.conversation(&staying).is_some());

    runtime.cancel_session(&staying).unwrap();
    assert_eq!(
        outcome_within(&staying_handle).unwrap().status(),
        TurnStatus::Cancelled
    );
}

#[test]
fn settled_request_retention_is_tracked_per_session() {
    let runtime = Arc::new(
        Runtime::builder(RuntimeConfig {
            request_limits: RequestLimits {
                recent_per_session: 1,
                ..RequestLimits::default()
            },
            ..RuntimeConfig::default()
        })
        .with_capabilities(common::catalogue(&["test.echo"]))
        .build()
        .unwrap(),
    );
    let _log = common::spawn_echo_host(&runtime);
    let create = || {
        runtime
            .create_session(config(Arc::new(ScriptedProvider::new([
                echo(json!({"text": "a"})),
                echo(json!({"text": "b"})),
                reply("done"),
            ]))))
            .unwrap()
    };
    let (first, second) = (create(), create());
    let handles = [&first, &second].map(|id| runtime.start_turn(turn(id, "go")).unwrap());
    for handle in &handles {
        outcome_within(handle).unwrap();
    }
    // Both sessions reuse the IDs `request_1` and `request_2`, and each keeps its own newest one.
    for id in [&first, &second] {
        assert!(matches!(
            runtime.report(&RequestKey::new(id, "request_1"), HostReport::Running),
            Err(ReportError::UnknownRequest)
        ));
        assert!(matches!(
            runtime.report(&RequestKey::new(id, "request_2"), HostReport::Running),
            Err(ReportError::AlreadyFinal(RequestStatus::Completed))
        ));
    }
}
