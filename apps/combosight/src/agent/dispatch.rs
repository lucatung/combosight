//! The host request dispatcher. It runs on the UI thread, decides whether to accept each request,
//! maps it onto the workbench, and reports what happened.
//!
//! Every operation except `workflow.run` is instant: it is applied to the workflow the canvas
//! edits and reported `Accepted` and `Completed` before returning, so a later cancellation request
//! is a no-op. `workflow.run` starts the engine, reports `Accepted` and `Running`, and
//! [`complete_run`](Dispatcher::complete_run) reports completion in the frame that collects the
//! run's report; at most one run is in flight, and an engine run cannot be interrupted. Requests
//! whose failure the document can foresee are rejected as host decisions, not protocol errors, and
//! the model receives them as repair feedback.

use combosight_agent::broker::{CapabilityRequest, HostError, HostReport, Responder};
use combosight_agent::queue::HostEvent;
use combosight_vision::preview;
use combosight_workflow::operator::operators;
use combosight_workflow::{
    EngineState, NodeId, NodeStatus, ParamKind, ParamValue, Payload, Report, Workbench, Workflow,
    WorkflowError,
};
use serde_json::{Value as Json, json};

use super::capabilities::{AddNodeInput, ConnectInput, DisconnectInput, NodeInput, SetParamInput};

/// Bounds the size of a result, which the agent limits to 64 KiB, however large the workflow is.
const MAX_LISTED_NODES: usize = 150;

fn rejection(kind: &str, message: impl Into<String>) -> HostError {
    HostError::new(kind, message)
}

fn workflow_rejection(error: WorkflowError) -> HostError {
    let kind = match &error {
        WorkflowError::UnknownOperator(_)
        | WorkflowError::UnknownNode(_)
        | WorkflowError::UnknownPort { .. }
        | WorkflowError::UnknownOutputPort { .. }
        | WorkflowError::UnknownParam { .. } => "not_found",
        WorkflowError::InvalidParam { .. } | WorkflowError::TypeMismatch { .. } => "invalid_input",
        WorkflowError::Cycle | WorkflowError::DuplicateNode(_) => "not_applicable",
    };
    rejection(kind, error.to_string())
}

fn parse<T: serde::de::DeserializeOwned>(request: &CapabilityRequest) -> Result<T, HostError> {
    request.input_as()
}

/// What a started request needs next.
enum Started {
    /// The operation finished; this is its output.
    Output(Json),
    /// An engine run was started and will finish with this ticket.
    Run(u64),
}

struct PendingRun {
    ticket: u64,
    responder: Responder,
}

/// Maps the agent's host requests onto the workbench.
///
/// All methods must be called on the UI thread, the one that edits the workbench.
#[derive(Default)]
pub struct Dispatcher {
    pending: Option<PendingRun>,
    layout_changed: bool,
}

impl Dispatcher {
    /// Creates a dispatcher.
    pub fn new() -> Self {
        Self::default()
    }

    /// Handles one event from the host queue. Call it on the UI thread with the workbench the
    /// requests edit.
    pub fn handle(&mut self, event: HostEvent, bench: &mut Workbench) {
        match event {
            HostEvent::Request(request) => {
                let responder = request.responder();
                match self.start(&request, bench) {
                    Ok(Started::Output(output)) => {
                        report_to(
                            &responder,
                            HostReport::Accepted {
                                host_operation_id: None,
                            },
                        );
                        report_to(&responder, HostReport::Completed { output });
                    }
                    Ok(Started::Run(ticket)) => {
                        report_to(
                            &responder,
                            HostReport::Accepted {
                                host_operation_id: Some(format!("run-{ticket}")),
                            },
                        );
                        report_to(&responder, HostReport::Running);
                        self.pending = Some(PendingRun { ticket, responder });
                    }
                    Err(error) => report_to(&responder, HostReport::Rejected(error)),
                }
            }
            // Instant operations have already finished, and an engine run cannot be interrupted.
            HostEvent::CancelRequested { .. } => {}
        }
    }

    /// Completes the pending `workflow.run` request once the workbench holds its report. Call it
    /// every frame after the workbench has been polled; it does nothing while no run is pending.
    pub fn complete_run(&mut self, bench: &Workbench) {
        let Some(pending) = &self.pending else {
            return;
        };
        let Some(report) = bench
            .report()
            .filter(|report| report.ticket == Some(pending.ticket))
        else {
            return;
        };
        let output = json!({"run": run_summary(report)});
        if let Some(pending) = self.pending.take() {
            report_to(&pending.responder, HostReport::Completed { output });
        }
    }

    /// Fails the pending `workflow.run` request, for when the workbench it was running on has been
    /// replaced and its report will never arrive.
    pub fn abandon_run(&mut self) {
        if let Some(pending) = self.pending.take() {
            report_to(
                &pending.responder,
                HostReport::Failed(rejection(
                    "workflow_replaced",
                    "the workflow was replaced before the run finished",
                )),
            );
        }
    }

    /// Whether the agent added or removed nodes since the last call, so the canvas can bring the
    /// new layout into view.
    pub fn take_layout_changed(&mut self) -> bool {
        std::mem::take(&mut self.layout_changed)
    }

    /// Runs one operation against the workbench and returns its output, or a rejection.
    fn start(
        &mut self,
        request: &CapabilityRequest,
        bench: &mut Workbench,
    ) -> Result<Started, HostError> {
        let output = match request.capability_id.as_str() {
            "workflow.list_operators" => operator_catalogue(),
            "workflow.get_state" => state_summary(bench),
            "workflow.add_node" => {
                let input: AddNodeInput = parse(request)?;
                let workflow = bench.workflow_mut();
                let position = input.position.unwrap_or_else(|| workflow.next_position());
                let node = workflow
                    .add_node(&input.operator, position)
                    .map_err(workflow_rejection)?;
                self.layout_changed = true;
                json!({"node": node, "graph": graph_summary(workflow)})
            }
            "workflow.remove_node" => {
                let input: NodeInput = parse(request)?;
                let workflow = bench.workflow_mut();
                workflow
                    .remove_node(NodeId(input.node))
                    .map_err(workflow_rejection)?;
                self.layout_changed = true;
                json!({"graph": graph_summary(workflow)})
            }
            "workflow.connect" => {
                let input: ConnectInput = parse(request)?;
                let workflow = bench.workflow_mut();
                workflow
                    .connect_ports(
                        NodeId(input.from),
                        input.from_port.unwrap_or(0),
                        NodeId(input.to),
                        input.port.unwrap_or(0),
                    )
                    .map_err(workflow_rejection)?;
                json!({"graph": graph_summary(workflow)})
            }
            "workflow.disconnect" => {
                let input: DisconnectInput = parse(request)?;
                let workflow = bench.workflow_mut();
                workflow
                    .disconnect(NodeId(input.node), input.port.unwrap_or(0))
                    .map_err(workflow_rejection)?;
                json!({"graph": graph_summary(workflow)})
            }
            "workflow.set_param" => {
                let input: SetParamInput = parse(request)?;
                let value = match (input.number, input.text, input.flag) {
                    (Some(number), None, None) => ParamValue::Float(number),
                    (None, Some(text), None) => ParamValue::Text(text),
                    (None, None, Some(flag)) => ParamValue::Bool(flag),
                    _ => {
                        return Err(rejection(
                            "invalid_input",
                            "give exactly one of number, text, or flag",
                        ));
                    }
                };
                let workflow = bench.workflow_mut();
                workflow
                    .set_param(NodeId(input.node), &input.name, value)
                    .map_err(workflow_rejection)?;
                json!({"graph": graph_summary(workflow)})
            }
            "workflow.run" => {
                match bench.state() {
                    EngineState::Idle => {}
                    EngineState::Running => {
                        return Err(rejection(
                            "not_applicable",
                            "a run is already in progress; try again when it finishes",
                        ));
                    }
                    EngineState::Live => {
                        return Err(rejection(
                            "not_applicable",
                            "the workflow is running live; ask the user to stop live mode first",
                        ));
                    }
                }
                if bench.workflow().is_empty() {
                    return Err(rejection(
                        "not_applicable",
                        "the workflow has no nodes; add some first",
                    ));
                }
                return Ok(Started::Run(bench.run_once()));
            }
            other => {
                return Err(rejection(
                    "unsupported",
                    format!("the application does not handle {other}"),
                ));
            }
        };
        Ok(Started::Output(output))
    }
}

/// Reports through the request's own responder, which reaches the runtime that issued the request
/// even if a new session replaced it. A lifecycle refusal is returned as an error and logged
/// here.
fn report_to(responder: &Responder, report: HostReport) {
    if let Err(error) = responder.report(report) {
        eprintln!("Failed to report {}: {error}", responder.key());
    }
}

/// The nodes and connections of `workflow`, bounded in size.
///
/// Angles and positions are in canvas units. Parameters appear by name with their current values.
pub fn graph_summary(workflow: &Workflow) -> Json {
    let nodes: Vec<Json> = workflow
        .nodes()
        .take(MAX_LISTED_NODES)
        .map(|node| {
            let params: serde_json::Map<String, Json> = node
                .params()
                .iter()
                .map(|(name, value)| (name.to_owned(), json!(value)))
                .collect();
            json!({
                "id": node.id(),
                "operator": node.operator().id,
                "enabled": node.is_enabled(),
                "params": params,
                "inputs": node.inputs(),
                "position": node.position(),
            })
        })
        .collect();
    let connections: Vec<Json> = workflow
        .edges()
        .take(MAX_LISTED_NODES * 4)
        .map(|edge| {
            json!({
                "from": edge.from,
                "from_port": edge.from_port,
                "to": edge.to,
                "port": edge.port,
            })
        })
        .collect();
    json!({
        "revision": workflow.revision(),
        "node_count": workflow.len(),
        "nodes": nodes,
        "connections": connections,
    })
}

/// The workflow, the engine state, and the last run, as `workflow.get_state` returns them.
pub fn state_summary(bench: &Workbench) -> Json {
    let engine = match bench.state() {
        EngineState::Idle => "idle",
        EngineState::Running => "running",
        EngineState::Live => "live",
    };
    json!({
        "graph": graph_summary(bench.workflow()),
        "engine": engine,
        "stale": bench.is_stale(),
        "last_run": bench.report().map(run_summary),
    })
}

/// What each node did in a run: status, timing, and for finished nodes the image shape and
/// per-channel statistics. Durations are in milliseconds.
pub fn run_summary(report: &Report) -> Json {
    let nodes: Vec<Json> = report
        .nodes
        .iter()
        .take(MAX_LISTED_NODES)
        .map(|(id, node)| {
            let mut entry = json!({
                "node": id,
                "duration_ms": round(node.duration.as_secs_f64() * 1000.0),
            });
            match &node.status {
                NodeStatus::Done => entry["status"] = json!("done"),
                NodeStatus::Failed(message) => {
                    entry["status"] = json!("failed");
                    entry["message"] = json!(message);
                }
                NodeStatus::Blocked(message) => {
                    entry["status"] = json!("blocked");
                    entry["message"] = json!(message);
                }
                NodeStatus::Skipped => {
                    entry["status"] = json!("skipped");
                }
                NodeStatus::Ended => {
                    entry["status"] = json!("ended");
                    entry["message"] = json!("the source has no more frames");
                }
            }
            if let Some(image) = node.image() {
                entry["width"] = json!(image.width());
                entry["height"] = json!(image.height());
                entry["sample_type"] = json!(image.sample_type().name());
                entry["frame"] = json!(node.frame);
                entry["channels"] = preview::statistics(image)
                    .iter()
                    .map(|stats| {
                        json!({
                            "min": round(stats.min),
                            "max": round(stats.max),
                            "mean": round(stats.mean),
                        })
                    })
                    .collect();
            }
            if !node.outputs.is_empty() {
                entry["outputs"] = node
                    .outputs
                    .iter()
                    .map(|payload| match payload {
                        Payload::Image(_) | Payload::AnnotatedImage(_) => json!({
                            "type": "image",
                            "summary": payload.summary(),
                            "annotation_count": payload.image_annotations().len(),
                        }),
                        Payload::PointCloud(cloud) => json!({
                            "type": "point_cloud",
                            "point_count": cloud.len(),
                            "has_normals": cloud.normals.is_some(),
                            "has_colors": cloud.colors.is_some(),
                            "has_intensities": cloud.intensities.is_some(),
                            "bounds": cloud.bounds().map(|b| json!({"min": b.min, "max": b.max})),
                        }),
                        Payload::Metrics(metrics) => json!({
                            "type": "metrics",
                            "values": metrics.as_ref(),
                        }),
                        Payload::Table(table) => json!({
                            "type": "table",
                            "columns": table.columns(),
                            "row_count": table.rows().len(),
                        }),
                    })
                    .collect();
            }
            entry
        })
        .collect();
    json!({
        "evaluation": report.sequence,
        "elapsed_ms": round(report.elapsed.as_secs_f64() * 1000.0),
        "nodes": nodes,
    })
}

/// The operator catalogue, as `workflow.list_operators` returns it.
pub fn operator_catalogue() -> Json {
    let operators: Vec<Json> = operators()
        .iter()
        .map(|operator| {
            let params: Vec<Json> = operator
                .params
                .iter()
                .map(|param| {
                    let mut entry = json!({
                        "name": param.name,
                        "description": param.description.english,
                        "default": param.default_value(),
                    });
                    match param.kind {
                        ParamKind::Int { min, max, .. } => {
                            entry["type"] = json!("int");
                            entry["min"] = json!(min);
                            entry["max"] = json!(max);
                        }
                        ParamKind::Float { min, max, .. } => {
                            entry["type"] = json!("float");
                            entry["min"] = json!(min);
                            entry["max"] = json!(max);
                        }
                        ParamKind::Bool(_) => entry["type"] = json!("bool"),
                        ParamKind::Choice(options, _) => {
                            entry["type"] = json!("choice");
                            entry["options"] =
                                json!(options.iter().map(|option| option.id).collect::<Vec<_>>());
                        }
                        ParamKind::SerialPort => entry["type"] = json!("serial_port"),
                        ParamKind::Path(_) => entry["type"] = json!("path"),
                        ParamKind::Text(_) => entry["type"] = json!("text"),
                    }
                    entry
                })
                .collect();
            let inputs: Vec<Json> = operator
                .inputs
                .iter()
                .map(|port| json!({"name": port.name, "type": port.kind.name()}))
                .collect();
            let outputs: Vec<Json> = operator
                .outputs
                .iter()
                .map(|port| json!({"name": port.name, "type": port.kind.name()}))
                .collect();
            json!({
                "id": operator.id,
                "title": operator.title.english,
                "category": format!("{:?}", operator.category).to_lowercase(),
                "description": operator.description.english,
                "inputs": inputs,
                "outputs": outputs,
                "params": params,
            })
        })
        .collect();
    json!({"operators": operators})
}

fn round(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}
