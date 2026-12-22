mod common;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use combosight_agent::agent::{SessionConfig, ToolCatalogue, TurnHandle, TurnOutcome, TurnStatus};
use combosight_agent::broker::{HostError, HostReport, ReportError, RequestKey, RequestStatus};
use combosight_agent::cancellation::Cancellation;
use combosight_agent::model::{
    InputItem, ModelError, ModelErrorKind, ModelEvent, ModelProvider, ModelRequest, ModelResponse,
    ModelStream, ProviderStatus, Script, ScriptedProvider, ToolCall, Usage,
};
use combosight_agent::queue::HostEvent;
use combosight_agent::runtime::Runtime;
use serde_json::{Value as Json, json};

use common::{
    HOST_INSTRUCTIONS, SESSION_INSTRUCTIONS, WAIT_LIMIT, action, app, catalogue, config, echo,
    echo_descriptor, outcome_within, recv_within, reply, turn, wait_until,
};

fn create_session(runtime: &Runtime, config: SessionConfig) -> String {
    runtime.create_session(config).unwrap()
}

fn run_turn(runtime: &Runtime, session_id: &str, text: &str) -> Arc<TurnOutcome> {
    let handle = runtime.start_turn(turn(session_id, text)).unwrap();
    outcome_within(&handle).unwrap()
}

fn next_request(runtime: &Runtime) -> combosight_agent::broker::CapabilityRequest {
    match recv_within(&runtime.host_event_queue()) {
        Some(HostEvent::Request(request)) => *request,
        other => panic!("expected a request, got {other:?}"),
    }
}

fn last_tool_result(request: &ModelRequest) -> Json {
    let Some(InputItem::FunctionCallOutput { output, .. }) = request.input.last() else {
        panic!("tool result expected, got {:?}", request.input.last());
    };
    serde_json::from_str(output).expect("tool result JSON")
}

fn tool_names(request: &ModelRequest) -> Vec<String> {
    request.tools.iter().map(|tool| tool.name.clone()).collect()
}

/// Streams the given events, holding back the last one until released, so that a test can
/// observe the partial transcript deterministically.
struct GatedProvider {
    events: Mutex<Vec<ModelEvent>>,
    release: Cancellation,
}

impl ModelProvider for GatedProvider {
    fn id(&self) -> &str {
        "gated"
    }

    fn stream(&self, _: ModelRequest) -> Result<Box<dyn ModelStream>, ModelError> {
        Ok(Box::new(GatedStream {
            events: std::mem::take(&mut *self.events.lock().unwrap()).into(),
            release: self.release.clone(),
            wait: None,
        }))
    }
}

struct GatedStream {
    events: VecDeque<ModelEvent>,
    release: Cancellation,
    /// Held across polls so the release callback stays registered while parked.
    wait: Option<combosight_agent::cancellation::WaitCancelled>,
}

impl ModelStream for GatedStream {
    fn poll_next(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<ModelEvent, ModelError>>> {
        use std::pin::Pin;
        use std::task::Poll;
        if !self.events.is_empty() && self.events.len() == 1 {
            let wait = self.wait.get_or_insert_with(|| self.release.cancelled());
            if Pin::new(wait).poll(cx).is_pending() {
                return Poll::Pending;
            }
        }
        self.events
            .pop_front()
            .map_or(Poll::Ready(None), |event| Poll::Ready(Some(Ok(event))))
    }
}

#[test]
fn streaming_reply_updates_partial_transcript_and_authoritative_final() {
    let (runtime, _) = app();
    let release = combosight_agent::cancellation::Cancellation::new();
    let provider = Arc::new(GatedProvider {
        events: Mutex::new(vec![
            ModelEvent::ReasoningDelta("checking".into()),
            ModelEvent::TextDelta("hel".into()),
            ModelEvent::TextDelta("lo".into()),
            ModelEvent::Finished(ModelResponse {
                text: "hello!".into(),
                reasoning: "checked".into(),
                finish_reason: "completed".into(),
                usage: Some(Usage {
                    input_tokens: 10,
                    output_tokens: 3,
                }),
                ..ModelResponse::default()
            }),
        ]),
        release: release.clone(),
    });
    let session_id = create_session(&runtime, config(provider));
    assert!(runtime.conversation(&session_id).unwrap().turns.is_empty());
    let handle = runtime.start_turn(turn(&session_id, "hello")).unwrap();
    assert!(!handle.is_finished());
    assert!(handle.try_outcome().is_none());
    wait_until(|| {
        runtime
            .conversation(&session_id)
            .and_then(|conversation| conversation.turns.front().cloned())
            .and_then(|turn| turn.messages.last().cloned())
            .is_some_and(|message| message.text == "hello")
    });
    let partial = runtime.conversation(&session_id).unwrap().turns[0]
        .messages
        .last()
        .unwrap()
        .clone();
    assert!(!partial.completed);
    assert_eq!(partial.reasoning, "checking");
    assert_eq!(partial.text, "hello");

    release.cancel();
    let outcome = outcome_within(&handle).unwrap();
    assert!(handle.is_finished());
    assert!(handle.try_outcome().is_some());
    assert_eq!(outcome.status(), TurnStatus::Succeeded);
    assert_eq!(outcome.result.as_deref().unwrap(), "hello!");
    assert_eq!(outcome.usage.input_tokens, 10);
    let conversation = runtime.conversation(&session_id).unwrap();
    let message = conversation.turns[0].messages.last().unwrap();
    assert!(message.completed);
    assert_eq!(message.text, "hello!");
    assert_eq!(message.reasoning, "checked");
}

#[test]
fn an_empty_final_reply_is_still_a_success() {
    let (runtime, _) = app();
    let session_id = create_session(
        &runtime,
        config(Arc::new(ScriptedProvider::new([reply("")]))),
    );
    let outcome = run_turn(&runtime, &session_id, "hello");
    assert_eq!(outcome.status(), TurnStatus::Succeeded);
    assert_eq!(outcome.result.as_deref().unwrap(), "");
    let conversation = runtime.conversation(&session_id).unwrap();
    assert_eq!(conversation.turns[0].status, outcome.status());
    assert!(conversation.turns[0].error.is_none());
}

#[test]
fn the_model_request_includes_instructions_and_tools() {
    let (runtime, _) = app();
    let provider = Arc::new(ScriptedProvider::new([reply("hi")]));
    let session_id = create_session(&runtime, config(provider.clone()));
    run_turn(&runtime, &session_id, "hello");
    let requests = provider.requests().unwrap();
    assert!(requests[0].instructions.contains(HOST_INSTRUCTIONS));
    assert!(requests[0].instructions.contains(SESSION_INSTRUCTIONS));
    assert!(tool_names(&requests[0]).contains(&"test__echo".to_owned()));
    assert!(tool_names(&requests[0]).contains(&"manage_context".to_owned()));
    assert_eq!(
        runtime.check_provider(&session_id).unwrap(),
        Some(ProviderStatus::Ready)
    );
}

#[test]
fn instructions_are_sent_on_every_model_call_of_every_turn() {
    let (runtime, _) = app();
    // Turn 1 makes two model calls (a tool call then a reply); turn 2 makes one.
    let provider = Arc::new(ScriptedProvider::new([
        action("1", "test__echo", json!({"text": "first"})),
        reply("done first"),
        reply("done second"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    run_turn(&runtime, &session_id, "echo");
    run_turn(&runtime, &session_id, "again");
    let requests = provider.requests().unwrap();
    assert_eq!(requests.len(), 3);
    for request in &requests {
        assert!(
            request.instructions.contains(HOST_INSTRUCTIONS),
            "host instructions missing: {}",
            request.instructions
        );
        assert!(
            request.instructions.contains(SESSION_INSTRUCTIONS),
            "session instructions missing: {}",
            request.instructions
        );
    }
}

#[test]
fn tool_calls_publish_requests_and_return_host_outcomes() {
    let (runtime, host) = app();
    let provider = Arc::new(ScriptedProvider::new([
        action("1", "test__echo", json!({"text": "first"})),
        action("2", "test__echo", json!({"text": "second"})),
        reply("done"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    let outcome = run_turn(&runtime, &session_id, "echo twice");
    assert_eq!(outcome.status(), TurnStatus::Succeeded);
    assert_eq!(outcome.actions, 2);
    assert_eq!(host.count(), 2);
    let published = host.request(0);
    assert_eq!(published.capability_id, "test.echo");
    assert_eq!(published.turn_id.as_deref(), Some(outcome.turn_id.as_str()));
    assert_eq!(
        published.causation_id.as_deref(),
        Some(format!("{}_action_1", outcome.turn_id).as_str())
    );
    let requests = provider.requests().unwrap();
    let result = last_tool_result(&requests[1]);
    assert_eq!(result["output"]["text"], "first");
    assert_eq!(result["host_operation_id"], "op_request_1");
    let conversation = runtime.conversation(&session_id).unwrap();
    let tool_call = &conversation.turns[0].messages[1].tool_calls[0];
    assert_eq!(
        tool_call.request_id.as_deref(),
        result["request_id"].as_str()
    );
    assert_eq!(tool_call.state, "completed");
    let serialized = serde_json::to_value(&conversation).unwrap();
    let message = &serialized["turns"][0]["messages"][1];
    assert_eq!(message["tool_calls"][0]["state"], "completed");
    assert!(message.get("actions").is_none());
}

fn with_reasoning_item(mut script: Script, id: &str) -> Script {
    let Some(Ok(ModelEvent::Finished(response))) = script.events.last_mut() else {
        panic!("a finished response is expected");
    };
    let mut fields = serde_json::Map::new();
    fields.insert("id".into(), json!(id));
    fields.insert("encrypted_content".into(), json!("opaque"));
    response
        .reasoning_items
        .push(InputItem::Reasoning { fields });
    script
}

#[test]
fn reasoning_items_are_preserved_in_transcript() {
    let (runtime, _) = app();
    let provider = Arc::new(ScriptedProvider::new([
        with_reasoning_item(echo(json!({"text": "first"})), "rs_1"),
        with_reasoning_item(reply("done"), "rs_2"),
        reply("second answer"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    run_turn(&runtime, &session_id, "echo");
    run_turn(&runtime, &session_id, "again");

    let requests = provider.requests().unwrap();
    fn reasoning_ids(request: &ModelRequest) -> Vec<&str> {
        request
            .input
            .iter()
            .filter_map(|item| match item {
                InputItem::Reasoning { fields } => fields.get("id").and_then(Json::as_str),
                _ => None,
            })
            .collect()
    }
    assert!(reasoning_ids(&requests[0]).is_empty());
    assert_eq!(reasoning_ids(&requests[1]), ["rs_1"]);
    assert_eq!(reasoning_ids(&requests[2]), ["rs_1", "rs_2"]);
}

#[test]
fn invalid_proposals_are_repaired_without_reaching_the_host() {
    let (runtime, host) = app();
    let provider = Arc::new(ScriptedProvider::new([
        action("1", "test__echo", json!({"text": 5})),
        action("2", "test__missing", json!({"text": "unknown"})),
        reply("corrected"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    let outcome = run_turn(&runtime, &session_id, "invalid");
    assert_eq!(outcome.status(), TurnStatus::Succeeded);
    assert_eq!(outcome.repairs, 2);
    assert_eq!(host.count(), 0);
    let result = last_tool_result(&provider.requests().unwrap()[1]);
    assert_eq!(result["error"]["kind"], "invalid_arguments");
    let conversation = runtime.conversation(&session_id).unwrap();
    assert!(
        conversation.turns[0]
            .messages
            .iter()
            .flat_map(|message| &message.tool_calls)
            .all(|tool_call| tool_call.request_id.is_none())
    );
}

#[test]
fn host_rejections_reach_the_model_as_repairable_outcomes() {
    let (runtime, host) = app();
    let provider = Arc::new(ScriptedProvider::new([
        action("1", "test__echo", json!({"text": "x", "reject": true})),
        reply("the document is locked"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    let outcome = run_turn(&runtime, &session_id, "edit");
    assert_eq!(outcome.status(), TurnStatus::Succeeded);
    assert_eq!(outcome.repairs, 1);
    assert_eq!(host.count(), 1);
    let result = last_tool_result(&provider.requests().unwrap()[1]);
    assert_eq!(result["status"], "rejected");
    assert_eq!(result["error"]["kind"], "not_applicable");
    assert!(matches!(
        runtime.report(
            &RequestKey::new(&session_id, "request_1"),
            HostReport::Running
        ),
        Err(ReportError::AlreadyFinal(RequestStatus::Rejected))
    ));
}

#[test]
fn host_failures_reach_the_model_as_failed_results() {
    let runtime = common::runtime();
    let provider = Arc::new(ScriptedProvider::new([
        action("1", "test__echo", json!({"text": "a"})),
        reply("failed"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    let handle = runtime.start_turn(turn(&session_id, "echo")).unwrap();
    let failed = next_request(&runtime);
    runtime
        .report(
            &failed.key(),
            HostReport::Failed(HostError::new("disk_full", "no space left")),
        )
        .unwrap();
    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status(), TurnStatus::Succeeded);
    assert_eq!(outcome.actions, 1);

    let result = last_tool_result(&provider.requests().unwrap()[1]);
    assert_eq!(result["status"], "failed");
    assert_eq!(result["error"]["kind"], "disk_full");
}

#[test]
fn invalid_provider_responses_are_repaired_and_text_is_streamed() {
    let (runtime, _) = app();
    let provider = Arc::new(ScriptedProvider::new([
        Script {
            events: vec![Err(ModelError::new(
                ModelErrorKind::InvalidResponse,
                "incomplete tool-call arguments",
            ))],
            delay: Duration::ZERO,
        },
        Script {
            events: vec![
                Ok(ModelEvent::TextDelta("done".into())),
                Ok(ModelEvent::Finished(ModelResponse {
                    text: "done".into(),
                    finish_reason: "stop".into(),
                    ..ModelResponse::default()
                })),
            ],
            delay: Duration::ZERO,
        },
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    let outcome = run_turn(&runtime, &session_id, "reply");
    assert_eq!(outcome.repairs, 1);
    assert_eq!(outcome.result.as_deref().unwrap(), "done");
    let conversation = runtime.conversation(&session_id).unwrap();
    assert_eq!(conversation.turns[0].messages.last().unwrap().text, "done");
    let requests = provider.requests().unwrap();
    assert!(matches!(
        requests[1].input.last().unwrap(),
        InputItem::Message { role, content } if role == "user" && content.contains("Repair")
    ));
}

#[test]
fn incomplete_tool_fragments_never_publish_requests() {
    let (runtime, host) = app();
    let provider = Arc::new(ScriptedProvider::new([
        Script {
            events: vec![Ok(ModelEvent::ToolCallDelta {
                index: 0,
                fragment: "{\"text\":".into(),
            })],
            delay: Duration::ZERO,
        },
        reply("no action"),
    ]));
    let session_id = create_session(&runtime, config(provider));
    let outcome = run_turn(&runtime, &session_id, "test");
    assert_eq!(outcome.repairs, 1);
    assert_eq!(host.count(), 0);
}

#[test]
fn model_and_repair_budgets_are_exact() {
    for (limit, expected_actions, expected_calls, expected_repairs) in
        [("model", 1, 1, 0), ("repair", 2, 2, 1)]
    {
        let (runtime, _) = app();
        let name = if limit == "repair" {
            "unknown"
        } else {
            "test__echo"
        };
        let provider = Arc::new(ScriptedProvider::new([
            action("1", name, json!({"text": "x"})),
            action("2", name, json!({"text": "x"})),
            reply("should not reach"),
        ]));
        let mut configuration = config(provider);
        match limit {
            "model" => configuration.limits.max_model_calls = 1,
            _ => configuration.limits.max_repairs = 1,
        }
        let session_id = create_session(&runtime, configuration);
        let outcome = run_turn(&runtime, &session_id, "loop");
        assert_eq!(outcome.status(), TurnStatus::BudgetExceeded, "{limit}");
        assert_eq!(outcome.result.as_ref().unwrap_err().kind, "budget");
        assert_eq!(outcome.actions, expected_actions, "{limit}");
        assert_eq!(outcome.model_calls, expected_calls, "{limit}");
        assert_eq!(outcome.repairs, expected_repairs, "{limit}");
    }
}

#[test]
fn consecutive_repair_counter_resets_after_successful_action() {
    let (runtime, _) = app();
    let provider = Arc::new(ScriptedProvider::new([
        action("1", "unknown", json!({})),
        echo(json!({"text": "ok"})),
        action("2", "unknown", json!({})),
        reply("recovered"),
    ]));
    let mut configuration = config(provider);
    configuration.limits.max_repairs = 1;
    let session_id = create_session(&runtime, configuration);
    let outcome = run_turn(&runtime, &session_id, "recover");
    assert_eq!(outcome.status(), TurnStatus::Succeeded);
    assert_eq!(outcome.repairs, 2);
}

#[test]
fn model_request_and_total_turn_timeouts_are_distinct() {
    for total in [false, true] {
        let (runtime, _) = app();
        let provider = Arc::new(ScriptedProvider::new([Script {
            events: vec![Ok(ModelEvent::Finished(ModelResponse::default()))],
            delay: Duration::from_secs(5),
        }]));
        let mut configuration = config(provider.clone());
        configuration.limits.request_timeout = Duration::from_millis(if total { 100 } else { 10 });
        configuration.limits.turn_timeout =
            Some(Duration::from_millis(if total { 10 } else { 100 }));
        let session_id = create_session(&runtime, configuration);
        let outcome = run_turn(&runtime, &session_id, "wait");
        assert_eq!(
            outcome.status(),
            if total {
                TurnStatus::TimedOut
            } else {
                TurnStatus::Failed
            }
        );
        assert_eq!(
            outcome.result.as_ref().unwrap_err().kind,
            if total {
                "turn_timeout"
            } else {
                "request_timeout"
            }
        );
        assert!(provider.requests().unwrap()[0].cancellation.is_cancelled());
    }
}

/// Starts a turn whose model call stalls, and returns once the provider has been called.
fn turn_waiting_for_the_model() -> (Arc<Runtime>, Arc<ScriptedProvider>, String, TurnHandle) {
    let (runtime, _) = app();
    let provider = Arc::new(ScriptedProvider::new([
        Script {
            events: vec![Ok(ModelEvent::Finished(ModelResponse::default()))],
            delay: Duration::from_secs(60),
        },
        reply("next"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    let handle = runtime.start_turn(turn(&session_id, "wait")).unwrap();
    wait_until(|| !provider.requests().unwrap().is_empty());
    (runtime, provider, session_id, handle)
}

fn model_call_was_cancelled(provider: &ScriptedProvider) -> bool {
    provider.requests().unwrap()[0].cancellation.is_cancelled()
}

#[test]
fn cancelling_a_turn_cancels_the_model_call() {
    let (_runtime, provider, _, handle) = turn_waiting_for_the_model();
    handle.cancel();
    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status(), TurnStatus::Cancelled);
    assert_eq!(outcome.result.as_ref().unwrap_err().kind, "cancelled");
    assert!(model_call_was_cancelled(&provider));
}

#[test]
fn dropping_the_turn_handle_cancels_the_turn_and_frees_the_session() {
    let (runtime, provider, session_id, handle) = turn_waiting_for_the_model();
    drop(handle);
    let status = || runtime.conversation(&session_id).unwrap().turns[0].status;
    wait_until(|| status().is_final());
    assert_eq!(status(), TurnStatus::Cancelled);
    assert!(model_call_was_cancelled(&provider));
    assert_eq!(
        run_turn(&runtime, &session_id, "again")
            .result
            .as_deref()
            .unwrap(),
        "next"
    );
}

#[test]
fn cancelling_the_session_cancels_its_running_turn() {
    let (runtime, provider, session_id, handle) = turn_waiting_for_the_model();
    runtime.cancel_session(&session_id).unwrap();
    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status(), TurnStatus::Cancelled);
    assert!(model_call_was_cancelled(&provider));
}

#[test]
fn shutdown_cancels_running_turns_and_rejects_new_ones() {
    let (runtime, provider, session_id, handle) = turn_waiting_for_the_model();
    runtime.shutdown().unwrap();
    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status(), TurnStatus::Cancelled);
    assert!(model_call_was_cancelled(&provider));
    assert!(runtime.start_turn(turn(&session_id, "again")).is_err());
}

#[test]
fn dropping_the_runtime_cancels_running_turns() {
    let (runtime, provider, _, handle) = turn_waiting_for_the_model();
    drop(runtime);
    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status(), TurnStatus::Cancelled);
    assert!(model_call_was_cancelled(&provider));
}

#[test]
fn dropping_the_runtime_does_not_wait_for_a_silent_host() {
    let (runtime, host) = app();
    let provider = Arc::new(ScriptedProvider::new([echo(
        json!({"text": "x", "silent": true}),
    )]));
    let mut configuration = config(provider);
    configuration.limits.host_cancellation_timeout = common::WAIT_LIMIT;
    let session_id = create_session(&runtime, configuration);
    let _handle = runtime.start_turn(turn(&session_id, "wait")).unwrap();
    wait_until(|| host.count() == 1);
    let started = std::time::Instant::now();
    drop(runtime);
    assert!(started.elapsed() < common::WAIT_LIMIT / 2);
}

#[test]
fn turn_cancellation_waits_for_the_host_to_confirm() {
    let (runtime, host) = app();
    let provider = Arc::new(ScriptedProvider::new([echo(
        json!({"text": "x", "wait": true}),
    )]));
    let mut configuration = config(provider);
    // Long enough that only the host's confirmation, not the timeout, can end the wait.
    configuration.limits.host_cancellation_timeout = common::WAIT_LIMIT;
    let session_id = create_session(&runtime, configuration);
    let handle = runtime.start_turn(turn(&session_id, "wait")).unwrap();
    wait_until(|| host.count() == 1);
    handle.cancel();
    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status(), TurnStatus::Cancelled);
    assert!(matches!(
        runtime.report(
            &RequestKey::new(&session_id, "request_1"),
            HostReport::Running
        ),
        Err(ReportError::AlreadyFinal(RequestStatus::Cancelled))
    ));
    wait_until(|| !host.cancellations.lock().unwrap().is_empty());
    assert_eq!(host.cancellations.lock().unwrap().as_slice(), ["request_1"]);
    let conversation = runtime.conversation(&session_id).unwrap();
    let tool_call = &conversation.turns[0].messages[1].tool_calls[0];
    assert_eq!(tool_call.state, "cancelled");
}

#[test]
fn a_host_request_timeout_reaches_the_model_as_timed_out() {
    let (runtime, _) = app();
    let provider = Arc::new(ScriptedProvider::new([
        echo(json!({"text": "x", "silent": true})),
        reply("the host did not answer"),
    ]));
    let mut configuration = config(provider.clone());
    configuration.limits.host_request_timeout = Duration::from_millis(20);
    let session_id = create_session(&runtime, configuration);
    let outcome = run_turn(&runtime, &session_id, "slow");
    assert_eq!(outcome.status(), TurnStatus::Succeeded);
    let result = last_tool_result(&provider.requests().unwrap()[1]);
    assert_eq!(result["status"], "timed_out");
    assert_eq!(result["error"]["kind"], "timed_out");
}

#[test]
fn outstanding_requests_are_listed_in_context_and_by_action() {
    let (runtime, host) = app();
    let provider = Arc::new(ScriptedProvider::new([
        echo(json!({"text": "x", "silent": true})),
        action("2", "list_pending_requests", json!({})),
        reply("still pending"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    let first = runtime.start_turn(turn(&session_id, "start")).unwrap();
    wait_until(|| host.count() == 1);
    first.cancel();
    assert_eq!(
        outcome_within(&first).unwrap().status(),
        TurnStatus::Cancelled
    );
    let outcome = run_turn(&runtime, &session_id, "status?");
    assert_eq!(outcome.result.as_deref().unwrap(), "still pending");
    let requests = provider.requests().unwrap();
    // The cancelled turn paired its unanswered tool call with a cancelled output before turn 2.
    assert!(requests[1].input.iter().any(|item| matches!(
        item,
        InputItem::FunctionCallOutput { output, .. } if output.contains("cancelled")
    )));
    let result = last_tool_result(&requests[2]);
    assert_eq!(result["requests"][0]["request_id"], "request_1");
    assert_eq!(result["requests"][0]["status"], "cancel_requested");
}

#[test]
fn concurrent_turns_run_independently_until_the_cap() {
    let (runtime, _) = app();
    let slow = Arc::new(ScriptedProvider::new([
        Script {
            events: vec![],
            delay: Duration::from_secs(10),
        },
        Script {
            events: vec![],
            delay: Duration::from_secs(10),
        },
        reply("independent"),
    ]));
    let mut configuration = config(slow.clone());
    // The cap is observable: two concurrent turns fit, a third is rejected.
    configuration.limits.max_concurrent_turns = 2;
    let session_id = create_session(&runtime, configuration);
    let (other_runtime, _) = app();
    let other = Arc::new(ScriptedProvider::new([reply("independent")]));
    let other_id = create_session(&other_runtime, config(other));
    assert_ne!(session_id, other_id);
    let first = runtime.start_turn(turn(&session_id, "wait-1")).unwrap();
    wait_until(|| slow.requests().unwrap().len() == 1);
    let second = runtime.start_turn(turn(&session_id, "wait-2")).unwrap();
    wait_until(|| slow.requests().unwrap().len() == 2);
    assert!(runtime.start_turn(turn(&session_id, "overlap")).is_err());
    assert_eq!(
        run_turn(&other_runtime, &other_id, "go")
            .result
            .as_deref()
            .unwrap(),
        "independent"
    );
    first.cancel();
    second.cancel();
    outcome_within(&first).unwrap();
    outcome_within(&second).unwrap();
    assert_eq!(
        run_turn(&runtime, &session_id, "go")
            .result
            .as_deref()
            .unwrap(),
        "independent"
    );
}

#[test]
fn tool_catalogue_maps_names_deterministically_and_rejects_collisions() {
    let tools = ToolCatalogue::new(&catalogue(&["demo.colorize"])).unwrap();
    assert_eq!(tools.capability_id("demo__colorize"), Some("demo.colorize"));
    assert!(tools.capability_id("list_pending_requests").is_none());
    assert_eq!(
        tools.definitions[0].parameters,
        echo_descriptor("demo.colorize").input_schema
    );
    assert!(tools.definitions.iter().all(|tool| {
        tool.name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
    }));
    assert!(ToolCatalogue::new(&catalogue(&["a.b__c", "a__b.c"])).is_err());
}

#[test]
fn replaced_catalogues_apply_to_the_next_turn() {
    let (runtime, _) = app();
    let provider = Arc::new(ScriptedProvider::new([reply("one"), reply("two")]));
    let session_id = create_session(&runtime, config(provider.clone()));
    run_turn(&runtime, &session_id, "a");
    let version = runtime.set_capabilities(catalogue(&["test.echo", "test.other"]));
    assert_eq!(runtime.capabilities().version, version);
    run_turn(&runtime, &session_id, "b");
    let requests = provider.requests().unwrap();
    assert!(!tool_names(&requests[0]).contains(&"test__other".to_owned()));
    assert!(tool_names(&requests[1]).contains(&"test__other".to_owned()));
    assert_eq!(runtime.capabilities().catalogue.descriptors().count(), 2);
}

#[test]
fn a_running_turn_keeps_its_catalogue_when_capabilities_are_replaced() {
    let runtime = common::runtime();
    let provider = Arc::new(ScriptedProvider::new([
        action("1", "test__echo", json!({"text": "a"})),
        action("2", "test__echo", json!({"text": "b"})),
        reply("done"),
        reply("next"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    let handle = runtime.start_turn(turn(&session_id, "echo")).unwrap();
    for index in 0..2 {
        let request = next_request(&runtime);
        if index == 0 {
            runtime.set_capabilities(catalogue(&["test.other"]));
        }
        assert_eq!(request.capability_id, "test.echo");
        runtime
            .report(
                &request.key(),
                HostReport::Completed {
                    output: json!({"text": request.input["text"]}),
                },
            )
            .unwrap();
    }
    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status(), TurnStatus::Succeeded);
    assert_eq!(outcome.actions, 2);
    run_turn(&runtime, &session_id, "again");

    let requests = provider.requests().unwrap();
    for request in &requests[..3] {
        assert!(tool_names(request).contains(&"test__echo".to_owned()));
        assert!(!tool_names(request).contains(&"test__other".to_owned()));
    }
    assert!(tool_names(&requests[3]).contains(&"test__other".to_owned()));
    assert!(!tool_names(&requests[3]).contains(&"test__echo".to_owned()));
}

#[test]
fn transcript_carries_turns_verbatim_and_model_can_manage_context() {
    let (runtime, _) = app();
    let big_payload = "x".repeat(600);
    let provider = Arc::new(ScriptedProvider::new([
        action("c1", "test__echo", json!({"text": big_payload})),
        reply("first answer"),
        action(
            "c2",
            "manage_context",
            json!({"action": "prune_tool_outputs"}),
        ),
        action(
            "c3",
            "manage_context",
            json!({"action": "compact", "summary": "first task echoed a large payload"}),
        ),
        action("c4", "manage_context", json!({"action": "reset"})),
        reply("context managed"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    assert_eq!(
        run_turn(&runtime, &session_id, "first turn").status(),
        TurnStatus::Succeeded
    );
    assert_eq!(
        run_turn(&runtime, &session_id, "clean up context").status(),
        TurnStatus::Succeeded
    );

    let requests = provider.requests().unwrap();
    assert_eq!(requests.len(), 6);
    // Turn 2 starts with the full verbatim transcript from turn 1.
    assert!(
        serde_json::to_string(&requests[2].input)
            .unwrap()
            .contains(&big_payload)
    );
    // After `prune_tool_outputs`, the large earlier tool output is replaced with a stub.
    assert!(requests[3].input.iter().any(|item| matches!(
        item,
        InputItem::FunctionCallOutput { call_id, output }
            if call_id == "c1" && output.contains("\"pruned\":true") && !output.contains(&big_payload)
    )));
    assert_eq!(last_tool_result(&requests[3])["removed_items"], 1);
    // After `compact`, earlier history collapses into a single summary item.
    assert_eq!(
        requests[4].input[0],
        InputItem::user("[Context summary]\nfirst task echoed a large payload")
    );
    // After `reset`, earlier history is cleared while keeping the active manage_context pair.
    assert_eq!(requests[5].input.len(), 2);
    assert!(matches!(
        &requests[5].input[0],
        InputItem::FunctionCall { call_id, .. } if call_id == "c4"
    ));
    assert!(matches!(
        &requests[5].input[1],
        InputItem::FunctionCallOutput { call_id, .. } if call_id == "c4"
    ));
}

#[test]
fn provider_failures_are_classified_and_retried_up_to_limit() {
    let (runtime, _) = app();
    let provider = Arc::new(ScriptedProvider::new([
        Script {
            events: vec![Err(ModelError::new(ModelErrorKind::RateLimit, "slow down"))],
            delay: Duration::ZERO,
        },
        reply("recovered after retry"),
    ]));
    let mut configuration = config(provider.clone());
    configuration.limits.max_provider_retries = 1;
    let session_id = create_session(&runtime, configuration);
    let outcome = run_turn(&runtime, &session_id, "retry");
    assert_eq!(outcome.status(), TurnStatus::Succeeded);
    assert_eq!(outcome.result.as_deref().unwrap(), "recovered after retry");
    assert_eq!(provider.requests().unwrap().len(), 2);

    // With retries disabled, the first retryable error fails immediately.
    let provider_no_retry = Arc::new(ScriptedProvider::new([
        Script {
            events: vec![Err(ModelError::new(ModelErrorKind::RateLimit, "slow down"))],
            delay: Duration::ZERO,
        },
        reply("must not retry"),
    ]));
    let mut no_retry_cfg = config(provider_no_retry.clone());
    no_retry_cfg.limits.max_provider_retries = 0;
    let no_retry_session = create_session(&runtime, no_retry_cfg);
    let outcome = run_turn(&runtime, &no_retry_session, "fail");
    assert_eq!(outcome.status(), TurnStatus::Failed);
    assert_eq!(
        outcome
            .result
            .as_ref()
            .unwrap_err()
            .details
            .as_ref()
            .unwrap()["kind"],
        "RateLimit"
    );
    assert_eq!(provider_no_retry.requests().unwrap().len(), 1);
}

#[test]
fn malformed_completed_calls_are_repaired_before_any_request_is_published() {
    let (runtime, host) = app();
    let call = ToolCall {
        id: "duplicate".into(),
        name: "test__echo".into(),
        arguments: json!({"text": "never"}),
    };
    let provider = Arc::new(ScriptedProvider::new([
        Script::response(ModelResponse {
            tool_calls: vec![call.clone(), call],
            ..ModelResponse::default()
        }),
        reply("repaired"),
    ]));
    let session_id = create_session(&runtime, config(provider));
    let outcome = run_turn(&runtime, &session_id, "invalid");
    assert_eq!(outcome.status(), TurnStatus::Succeeded);
    assert_eq!(outcome.repairs, 1);
    assert_eq!(outcome.actions, 0);
    assert_eq!(host.count(), 0);
}

#[test]
fn total_deadline_times_out_the_host_request() {
    let (runtime, host) = app();
    // The host stays silent so that nothing but the deadline settles the request. The request
    // deadline is capped at the turn deadline; whichever timer fires first, the request times out.
    let provider = Arc::new(ScriptedProvider::new([echo(
        json!({"text": "wait", "silent": true}),
    )]));
    let mut configuration = config(provider);
    configuration.limits.turn_timeout = Some(Duration::from_millis(20));
    let session_id = create_session(&runtime, configuration);
    let handle = runtime.start_turn(turn(&session_id, "deadline")).unwrap();
    let outcome = outcome_within(&handle).unwrap();
    assert_eq!(outcome.status(), TurnStatus::TimedOut);
    assert_eq!(outcome.result.as_ref().unwrap_err().kind, "turn_timeout");
    wait_until(|| !host.cancellations.lock().unwrap().is_empty());
    assert_eq!(host.cancellations.lock().unwrap().as_slice(), ["request_1"]);
    assert!(host.request(0).cancellation.is_cancelled());
}

/// A provider written by the host: it answers by echoing the latest user message.
struct HostProvider;

impl ModelProvider for HostProvider {
    fn id(&self) -> &str {
        "host-owned"
    }

    fn stream(&self, request: ModelRequest) -> Result<Box<dyn ModelStream>, ModelError> {
        let question = request
            .input
            .iter()
            .rev()
            .find_map(|item| match item {
                InputItem::Message { role, content } if role == "user" => Some(content.as_str()),
                _ => None,
            })
            .unwrap_or_default();
        let text = format!("custom: {question}");
        Ok(Box::new(HostStream(VecDeque::from([
            ModelEvent::TextDelta(text.clone()),
            ModelEvent::Finished(ModelResponse {
                text,
                finish_reason: "stop".into(),
                ..ModelResponse::default()
            }),
        ]))))
    }
}

struct HostStream(VecDeque<ModelEvent>);

impl ModelStream for HostStream {
    fn poll_next(
        &mut self,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<ModelEvent, ModelError>>> {
        use std::task::Poll;
        self.0
            .pop_front()
            .map_or(Poll::Ready(None), |event| Poll::Ready(Some(Ok(event))))
    }
}

#[test]
fn host_defined_provider_runs_without_bundled_adapter_or_health_check() {
    let (runtime, _) = app();
    let provider: Arc<dyn ModelProvider> = Arc::new(HostProvider);
    assert_eq!(provider.id(), "host-owned");
    assert_eq!(provider.check("model").unwrap(), None);
    let session_id = create_session(&runtime, config(provider));
    let outcome = run_turn(&runtime, &session_id, "question");
    assert_eq!(outcome.status(), TurnStatus::Succeeded);
    assert_eq!(outcome.result.as_deref().unwrap(), "custom: question");
    assert_eq!(outcome.actions, 0);
    runtime.shutdown().unwrap();
}

struct PanickingProvider;

impl ModelProvider for PanickingProvider {
    fn id(&self) -> &str {
        "panic"
    }

    fn stream(&self, _: ModelRequest) -> Result<Box<dyn ModelStream>, ModelError> {
        panic!("test provider panic")
    }
}

#[test]
fn provider_panics_complete_turn_and_do_not_leave_session_busy() {
    let (runtime, _) = app();
    let session_id = create_session(&runtime, config(Arc::new(PanickingProvider)));
    for _ in 0..2 {
        let outcome = run_turn(&runtime, &session_id, "panic");
        assert_eq!(outcome.status(), TurnStatus::Failed);
        assert_eq!(outcome.result.as_ref().unwrap_err().kind, "internal");
    }
}

#[test]
fn describe_capability_returns_the_input_schema_and_validates_arguments() {
    let (runtime, _) = app();
    let provider = Arc::new(ScriptedProvider::new([
        action(
            "1",
            "describe_capability",
            json!({"capability_id": "test.echo"}),
        ),
        action("2", "describe_capability", json!({"id": "test.echo"})),
        reply("described"),
    ]));
    let session_id = create_session(&runtime, config(provider.clone()));
    let outcome = run_turn(&runtime, &session_id, "describe");
    assert_eq!(outcome.repairs, 1);
    let requests = provider.requests().unwrap();
    let result = last_tool_result(&requests[1]);
    assert_eq!(result["input_schema"]["type"], "object");
    let result = last_tool_result(&requests[2]);
    assert_eq!(result["error"]["kind"], "invalid_arguments");
}

mockall::mock! {
    Provider {}
    impl ModelProvider for Provider {
        fn id(&self) -> &str;
        fn stream(&self, request: ModelRequest) -> Result<Box<dyn ModelStream>, ModelError>;
        fn models(&self) -> Result<Option<Vec<String>>, ModelError>;
        fn check(&self, model: &str) -> Result<Option<ProviderStatus>, ModelError>;
    }
}

#[test]
fn next_step_drives_inline_dispatch_with_injected_mock_provider() {
    use combosight_agent::agent::TurnStep;

    let runtime = common::runtime();
    let mut mock = MockProvider::new();
    mock.expect_id().return_const("mock-provider".to_string());
    mock.expect_check()
        .times(1)
        .returning(|_| Ok(Some(ProviderStatus::Ready)));
    let step = AtomicUsize::new(0);
    mock.expect_stream().times(2).returning(move |_| {
        let index = step.fetch_add(1, Ordering::SeqCst);
        let response = if index == 0 {
            ModelResponse {
                tool_calls: vec![ToolCall {
                    id: "call_1".into(),
                    name: "test__echo".into(),
                    arguments: json!({"text": "inline"}),
                }],
                finish_reason: "tool_calls".into(),
                ..ModelResponse::default()
            }
        } else {
            ModelResponse {
                text: "done inline".into(),
                finish_reason: "stop".into(),
                ..ModelResponse::default()
            }
        };
        Ok(Box::new(HostStream(VecDeque::from([
            ModelEvent::Finished(response),
        ]))))
    });

    let session_id = create_session(&runtime, config(Arc::new(mock)));
    assert_eq!(
        runtime.check_provider(&session_id).unwrap(),
        Some(ProviderStatus::Ready)
    );
    let handle = runtime.start_turn(turn(&session_id, "go")).unwrap();
    let queue = runtime.host_event_queue();
    let mut dispatched = 0usize;
    let outcome = loop {
        match handle
            .next_step_timeout(&queue, WAIT_LIMIT)
            .expect("step within limit")
        {
            TurnStep::Host(HostEvent::Request(request)) => {
                dispatched += 1;
                request
                    .responder()
                    .completed(json!({"text": request.input["text"]}))
                    .unwrap();
            }
            TurnStep::Host(HostEvent::CancelRequested { .. }) => {}
            TurnStep::Finished(outcome) => break outcome.unwrap(),
        }
    };
    assert_eq!(dispatched, 1);
    assert_eq!(outcome.status(), TurnStatus::Succeeded);
    assert_eq!(outcome.result.as_deref().unwrap(), "done inline");
}
