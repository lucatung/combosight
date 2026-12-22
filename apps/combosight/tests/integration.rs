//! Headless contracts for the application: the capability catalogue, the dispatcher, and the host
//! wiring, driven the way the desktop loop drives them on its UI thread.
//!
//! Requests cannot be constructed by hand; they are published by a session. Each test therefore
//! connects a [`ScriptedProvider`], plays a scripted turn that proposes tool calls, and pumps the
//! fixture the way the window loop does: poll the workbench, drain the host queue through the
//! dispatcher, and apply finished host operations.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use combosight::agent::capabilities::catalogue;
use combosight::agent::dispatch::{Dispatcher, state_summary};
use combosight::agent::host::AgentHost;
use combosight_agent::agent::TurnStatus;
use combosight_agent::model::{ModelResponse, Script, ScriptedProvider, ToolCall};
use combosight_agent::queue::WakeCallback;
use combosight_workflow::operator::operators;
use combosight_workflow::{NodeId, ParamValue, Workbench, Workflow};
use serde_json::{Value as Json, json};

/// Plays the viewer's UI thread: dispatches host requests and applies finished work.
struct Fixture {
    host: AgentHost,
    bench: Workbench,
    dispatcher: Dispatcher,
    /// The provider of the current session, so tests can read what the model received.
    provider: Option<Arc<ScriptedProvider>>,
}

impl Fixture {
    fn new() -> Self {
        Self::with_wake(Arc::new(|| {}))
    }

    fn with_wake(wake: WakeCallback) -> Self {
        let host = AgentHost::new(tokio::runtime::Handle::current(), wake.clone()).expect("host");
        Self {
            host,
            bench: Workbench::new(Workflow::new(), wake),
            dispatcher: Dispatcher::new(),
            provider: None,
        }
    }

    fn connect(&mut self, scripts: Vec<Script>) {
        let provider = Arc::new(ScriptedProvider::new(scripts));
        self.host
            .connect(provider.clone(), "offline".into())
            .unwrap();
        self.provider = Some(provider);
    }

    /// Runs one frame the way the window loop does: collect the engine's report, drain the host
    /// queue through the dispatcher, complete a pending run, then apply finished host operations.
    fn pump(&mut self) {
        self.bench.poll();
        let queue = self
            .host
            .runtime()
            .expect("session runtime")
            .host_event_queue();
        while let Some(event) = queue.try_recv() {
            self.dispatcher.handle(event, &mut self.bench);
        }
        self.dispatcher.complete_run(&self.bench);
        self.host.poll();
    }

    /// Sends `text` and waits for the turn to end.
    async fn turn(&mut self, text: &str) {
        self.host.send(text.into()).unwrap();
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                self.pump();
                if !self.host.busy() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("host operation timed out");
    }

    /// The result the model saw for its `call`-th tool call, counted from zero.
    fn tool_result(&self, call: usize) -> Json {
        let requests = self
            .provider
            .as_ref()
            .expect("connected provider")
            .requests()
            .unwrap();
        match requests[call + 1].input.last() {
            Some(combosight_agent::model::InputItem::FunctionCallOutput { output, .. }) => {
                serde_json::from_str(output).expect("tool result JSON")
            }
            other => panic!("tool result expected, got {other:?}"),
        }
    }

    /// The current session's live conversation.
    fn conversation(&self) -> combosight_agent::agent::Conversation {
        let session = self.host.session.as_deref().expect("open session");
        self.host
            .runtime()
            .expect("session runtime")
            .conversation(session)
            .expect("session conversation")
    }
}

fn reply(text: &str) -> Script {
    Script::response(ModelResponse {
        text: text.into(),
        finish_reason: "stop".into(),
        ..ModelResponse::default()
    })
}

fn action(name: &str, arguments: Json) -> Script {
    Script::response(ModelResponse {
        tool_calls: vec![ToolCall {
            id: "action_1".into(),
            name: name.into(),
            arguments,
        }],
        finish_reason: "tool_calls".into(),
        ..ModelResponse::default()
    })
}

#[tokio::test(flavor = "multi_thread")]
async fn stopping_a_turn_cancels_the_model_and_clears_the_busy_state() {
    let mut fixture = Fixture::new();
    fixture.connect(vec![Script {
        delay: Duration::from_secs(60),
        ..reply("not delivered")
    }]);
    let provider = fixture.provider.as_ref().unwrap().clone();
    fixture.host.send("wait".into()).unwrap();
    tokio::time::timeout(Duration::from_secs(10), async {
        while provider.requests().unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("model call did not start");

    fixture.host.stop_turn();
    assert!(fixture.host.busy());
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            fixture.pump();
            if !fixture.host.busy() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("host operation timed out");
    assert_eq!(
        fixture.conversation().turns[0].status,
        TurnStatus::Cancelled
    );
    assert!(provider.requests().unwrap()[0].cancellation.is_cancelled());
}

#[tokio::test(flavor = "multi_thread")]
async fn the_catalogue_registers_the_workflow_capabilities() {
    let catalogue = catalogue().unwrap();
    let mut ids: Vec<_> = catalogue
        .descriptors()
        .map(|descriptor| descriptor.id.as_str())
        .collect();
    ids.sort_unstable();
    assert_eq!(
        ids,
        [
            "workflow.add_node",
            "workflow.connect",
            "workflow.disconnect",
            "workflow.get_state",
            "workflow.list_operators",
            "workflow.remove_node",
            "workflow.run",
            "workflow.set_param",
        ]
    );
    for descriptor in catalogue.descriptors() {
        assert_eq!(descriptor.input_schema["type"], "object");
    }
    let add_node = catalogue
        .descriptors()
        .find(|descriptor| descriptor.id == "workflow.add_node")
        .unwrap();
    let offered: Vec<&str> = add_node.input_schema["properties"]["operator"]["enum"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.as_str().unwrap())
        .collect();
    let known: Vec<&str> = operators().iter().map(|operator| operator.id).collect();
    assert_eq!(offered, known);
}

#[tokio::test(flavor = "multi_thread")]
async fn list_operators_describes_ports_and_parameters() {
    let mut fixture = Fixture::new();
    fixture.connect(vec![
        action("workflow__list_operators", json!({})),
        reply("Here they are."),
    ]);

    fixture.turn("what can I use?").await;

    let result = fixture.tool_result(0);
    assert_eq!(result["status"], json!("completed"));
    let listed = result["output"]["operators"].as_array().unwrap();
    assert_eq!(listed.len(), operators().len());
    let gaussian = listed
        .iter()
        .find(|operator| operator["id"] == "filter.gaussian")
        .unwrap();
    assert_eq!(
        gaussian["inputs"],
        json!([{"name": "image", "type": "image"}])
    );
    assert_eq!(
        gaussian["outputs"],
        json!([{"name": "image", "type": "image"}])
    );
    assert_eq!(gaussian["category"], json!("filter"));
    assert_eq!(gaussian["params"][0]["name"], json!("sigma"));
    assert_eq!(gaussian["params"][0]["type"], json!("float"));
    assert_eq!(gaussian["params"][0]["default"], json!(1.5));
    let serial = listed
        .iter()
        .find(|operator| operator["id"] == "comm.serial")
        .unwrap();
    assert_eq!(serial["params"][0]["type"], json!("serial_port"));
    let udp_client = listed
        .iter()
        .find(|operator| operator["id"] == "comm.udp_send")
        .unwrap();
    assert_eq!(udp_client["title"], json!("UDP client"));
    assert!(
        listed
            .iter()
            .any(|operator| operator["id"] == "export.image")
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn an_agent_builds_and_runs_a_pipeline() {
    let mut fixture = Fixture::new();
    fixture.connect(vec![
        action("workflow__add_node", json!({"operator": "source.random"})),
        action("workflow__add_node", json!({"operator": "filter.gaussian"})),
        action(
            "workflow__set_param",
            json!({"node": 1, "name": "width", "number": 32}),
        ),
        action(
            "workflow__set_param",
            json!({"node": 1, "name": "height", "number": 24}),
        ),
        action(
            "workflow__set_param",
            json!({"node": 2, "name": "sigma", "number": 2.5}),
        ),
        action("workflow__connect", json!({"from": 1, "to": 2})),
        action("workflow__run", json!({})),
        reply("The pipeline ran."),
    ]);

    fixture.turn("blur some noise").await;

    let workflow = fixture.bench.workflow();
    assert_eq!(workflow.len(), 2);
    assert_eq!(workflow.edges().count(), 1);
    let source = workflow.node(NodeId(1)).unwrap();
    assert_eq!(source.operator().id, "source.random");
    assert_eq!(source.params().int("width"), 32);
    assert_eq!(
        workflow.node(NodeId(2)).unwrap().params().float("sigma"),
        2.5
    );

    assert_eq!(fixture.tool_result(0)["output"]["node"], json!(1));
    assert_eq!(fixture.tool_result(1)["output"]["node"], json!(2));
    let run = fixture.tool_result(6);
    assert_eq!(run["status"], json!("completed"));
    let nodes = run["output"]["run"]["nodes"].as_array().unwrap();
    assert_eq!(nodes.len(), 2);
    for node in nodes {
        assert_eq!(node["status"], json!("done"));
        assert_eq!(node["width"], json!(32));
        assert_eq!(node["height"], json!(24));
        assert_eq!(node["sample_type"], json!("u8"));
        assert_eq!(node["channels"].as_array().unwrap().len(), 3);
    }
    assert!(fixture.bench.report().is_some());
    assert!(fixture.dispatcher.take_layout_changed());
    assert!(!fixture.dispatcher.take_layout_changed());
}

#[tokio::test(flavor = "multi_thread")]
async fn the_agent_sees_what_the_user_built() {
    let mut fixture = Fixture::new();
    let workflow = fixture.bench.workflow_mut();
    let source = workflow.add_node("source.random", [0.0, 0.0]).unwrap();
    let blur = workflow.add_node("filter.mean", [300.0, 0.0]).unwrap();
    workflow.connect(source, blur, 0).unwrap();
    workflow
        .set_param(blur, "radius", ParamValue::Int(5))
        .unwrap();
    fixture.connect(vec![
        action("workflow__get_state", json!({})),
        reply("I can see two nodes."),
    ]);

    fixture.turn("what is on the canvas?").await;

    let state = &fixture.tool_result(0)["output"];
    assert_eq!(state["engine"], json!("idle"));
    assert_eq!(state["last_run"], Json::Null);
    let nodes = state["graph"]["nodes"].as_array().unwrap();
    assert_eq!(nodes.len(), 2);
    assert_eq!(nodes[1]["operator"], json!("filter.mean"));
    assert_eq!(nodes[1]["enabled"], json!(true));
    assert_eq!(nodes[1]["params"]["radius"], json!(5));
    assert_eq!(nodes[1]["inputs"], json!([{"node": 1, "port": 0}]));
    assert_eq!(
        state["graph"]["connections"],
        json!([{"from": 1, "from_port": 0, "to": 2, "port": 0}])
    );
    assert_eq!(state_summary(&fixture.bench)["graph"], state["graph"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn rejections_reach_the_model_with_a_code_and_a_reason() {
    let mut fixture = Fixture::new();
    fixture.connect(vec![
        action("workflow__add_node", json!({"operator": "filter.mean"})),
        action("workflow__connect", json!({"from": 1, "to": 1})),
        action("workflow__connect", json!({"from": 9, "to": 1})),
        action(
            "workflow__set_param",
            json!({"node": 1, "name": "radius", "number": 500}),
        ),
        reply("None of that worked."),
    ]);

    fixture.turn("wire it to itself").await;

    let cycle = fixture.tool_result(1);
    assert_eq!(cycle["status"], json!("rejected"));
    assert_eq!(cycle["error"]["kind"], json!("not_applicable"));
    let missing = fixture.tool_result(2);
    assert_eq!(missing["error"]["kind"], json!("not_found"));
    assert!(missing["error"]["message"].as_str().unwrap().contains('9'));
    let range = fixture.tool_result(3);
    assert_eq!(range["error"]["kind"], json!("invalid_input"));
    assert_eq!(fixture.bench.workflow().edges().count(), 0);
    assert_eq!(
        fixture
            .bench
            .workflow()
            .node(NodeId(1))
            .unwrap()
            .params()
            .int("radius"),
        2
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_parameter_needs_exactly_one_value() {
    let mut fixture = Fixture::new();
    fixture.connect(vec![
        action("workflow__add_node", json!({"operator": "filter.mean"})),
        action(
            "workflow__set_param",
            json!({"node": 1, "name": "radius", "number": 3, "text": "3"}),
        ),
        reply("Sorry."),
    ]);

    fixture.turn("set the radius").await;

    let result = fixture.tool_result(1);
    assert_eq!(result["status"], json!("rejected"));
    assert_eq!(result["error"]["kind"], json!("invalid_input"));
}

#[tokio::test(flavor = "multi_thread")]
async fn running_an_empty_workflow_is_rejected() {
    let mut fixture = Fixture::new();
    fixture.connect(vec![
        action("workflow__run", json!({})),
        reply("There is nothing to run."),
    ]);

    fixture.turn("run it").await;

    let result = fixture.tool_result(0);
    assert_eq!(result["status"], json!("rejected"));
    assert_eq!(result["error"]["kind"], json!("not_applicable"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_while_live_is_rejected_and_failed_nodes_are_reported() {
    let mut fixture = Fixture::new();
    // A workflow that keeps running live: a failure would end live mode on its own before the
    // agent's run request could be refused.
    fixture
        .bench
        .workflow_mut()
        .add_node("source.random", [0.0, 0.0])
        .unwrap();
    fixture.connect(vec![action("workflow__run", json!({})), reply("Busy.")]);
    fixture.bench.start_live();
    fixture.turn("run it").await;
    fixture.bench.stop_live();

    let live = fixture.tool_result(0);
    assert_eq!(live["error"]["kind"], json!("not_applicable"));
    assert!(live["error"]["message"].as_str().unwrap().contains("live"));

    // A failed node does not hide the failure: the run completes and reports the node.
    let random = fixture.bench.workflow().nodes().next().unwrap().id();
    fixture.bench.workflow_mut().remove_node(random).unwrap();
    fixture
        .bench
        .workflow_mut()
        .add_node("source.file", [0.0, 0.0])
        .unwrap();
    fixture.connect(vec![
        action("workflow__run", json!({})),
        reply("The file source needs a path."),
    ]);
    fixture.turn("run it again").await;

    let run = fixture.tool_result(0);
    assert_eq!(run["status"], json!("completed"));
    let node = &run["output"]["run"]["nodes"][0];
    assert_eq!(node["status"], json!("failed"));
    assert_eq!(node["message"], json!("choose an image file or folder"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_proposal_outside_the_schema_is_never_applied() {
    let mut fixture = Fixture::new();
    fixture.connect(vec![
        // "filter.sharpen" is not in the schema's list of operators, so the agent rejects the
        // proposal before it reaches the dispatcher and feeds the reason back for a repair.
        action("workflow__add_node", json!({"operator": "filter.sharpen"})),
        reply("I cannot do that."),
    ]);

    fixture.turn("sharpen it").await;

    assert!(fixture.bench.workflow().is_empty());
    assert_eq!(
        fixture.tool_result(0)["error"]["kind"],
        json!("invalid_arguments")
    );
    let tool_calls = &fixture.conversation().turns[0].messages[1].tool_calls;
    assert!(
        tool_calls
            .iter()
            .all(|tool_call| tool_call.request_id.is_none())
    );
    assert!(fixture.host.session.is_some());
}

#[tokio::test(flavor = "multi_thread")]
async fn connecting_again_discards_the_previous_session() {
    let mut fixture = Fixture::new();
    fixture.connect(vec![reply("first")]);
    fixture.turn("hello").await;

    fixture.connect(vec![reply("second")]);
    fixture.turn("hello again").await;

    // The turn ran on the new session and its outcome is the new provider's reply.
    let transcript = fixture.conversation();
    assert_eq!(transcript.turns.len(), 1);
    assert_eq!(transcript.turns[0].messages[1].text, "second");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_host_request_wakes_the_window() {
    let wakes = Arc::new(AtomicUsize::new(0));
    let counter = wakes.clone();
    let wake: WakeCallback = Arc::new(move || {
        counter.fetch_add(1, Ordering::Relaxed);
    });
    let mut fixture = Fixture::with_wake(wake);
    fixture.connect(vec![
        action("workflow__add_node", json!({"operator": "source.random"})),
        reply("Done."),
    ]);

    fixture.turn("add a source").await;

    // The queue and the finished turn both reach the UI thread through the wake callback, so the
    // sleeping event loop learns about the request without polling.
    assert!(wakes.load(Ordering::Relaxed) > 0);
    assert_eq!(fixture.bench.workflow().len(), 1);
    assert_eq!(fixture.tool_result(0)["status"], json!("completed"));
}

#[tokio::test(flavor = "multi_thread")]
async fn an_agent_builds_and_runs_a_3d_plane_inspection_workflow() {
    let mut fixture = Fixture::new();
    fixture.connect(vec![
        action(
            "workflow__add_node",
            json!({"operator": "source.cloud_synthetic"}),
        ),
        action("workflow__add_node", json!({"operator": "cloud.fit_plane"})),
        action(
            "workflow__add_node",
            json!({"operator": "inspect.threshold_check"}),
        ),
        action(
            "workflow__set_param",
            json!({"node": 1, "name": "shape", "text": "plane"}),
        ),
        action(
            "workflow__set_param",
            json!({"node": 1, "name": "count", "number": 300}),
        ),
        action(
            "workflow__set_param",
            json!({"node": 3, "name": "metric", "text": "rmse"}),
        ),
        action(
            "workflow__set_param",
            json!({"node": 3, "name": "max_limit", "number": 0.2}),
        ),
        action("workflow__connect", json!({"from": 1, "to": 2})),
        // Port 2 of cloud.fit_plane is the `model` Metrics output.
        action(
            "workflow__connect",
            json!({"from": 2, "from_port": 2, "to": 3, "port": 0}),
        ),
        // Connecting PointCloud output (port 0) to Metrics input (port 0) is rejected.
        action(
            "workflow__connect",
            json!({"from": 2, "from_port": 0, "to": 3, "port": 0}),
        ),
        action("workflow__run", json!({})),
        reply("Plane flatness check passed."),
    ]);

    fixture.turn("fit a plane and check its RMSE").await;

    let bad_connect = fixture.tool_result(9);
    assert_eq!(bad_connect["status"], json!("rejected"));
    assert_eq!(bad_connect["error"]["kind"], json!("invalid_input"));

    let run = fixture.tool_result(10);
    assert_eq!(run["status"], json!("completed"));
    let nodes = run["output"]["run"]["nodes"].as_array().unwrap();
    assert_eq!(nodes.len(), 3);
    assert_eq!(nodes[0]["outputs"][0]["type"], json!("point_cloud"));
    assert_eq!(nodes[0]["outputs"][0]["point_count"], json!(300));
    assert_eq!(
        nodes[2]["outputs"][0]["values"]["entries"]["verdict"],
        json!("OK")
    );
}
