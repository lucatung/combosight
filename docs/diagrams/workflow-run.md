# Workflow run

These diagrams cover the native app build. It evaluates workflows on a worker thread. A run started
from the toolbar uses the same workbench as the agent's `workflow.run` capability, but only the
agent's run goes through the dispatcher. The browser build has no agent dispatcher and evaluates
workflows on the UI thread, stepping live runs from the workbench's poll.

```mermaid
sequenceDiagram
    participant Agent as Agent runtime
    participant Dispatcher as Dispatcher (UI thread)
    participant Bench as Workbench (UI thread)
    participant Engine as Engine worker thread
    participant Window as Window loop
    Agent->>Dispatcher: CapabilityRequest workflow.run (via the host event queue)
    Dispatcher->>Bench: state is idle and the workflow has nodes?
    alt Busy, live, or empty
        Dispatcher->>Agent: Rejected (not_applicable) with the reason
    else Idle and nonempty
        Dispatcher->>Bench: run_once
        Bench->>Engine: Enqueue workflow snapshot with a ticket
        par UI registers the pending run
            Bench-->>Dispatcher: Run ticket
            Dispatcher->>Agent: Report Accepted with run ID, then Running
            Dispatcher->>Dispatcher: Keep the Responder with the ticket
        and Worker evaluates independently
            Engine->>Engine: Evaluate workflow and publish report to the single slot
            Engine-->>Window: Wake callback after releasing the slot lock
        end
        Window->>Bench: poll
        Bench->>Engine: Take newest report
        Engine-->>Bench: Report with run ticket
        Window->>Dispatcher: complete_run
        Dispatcher->>Dispatcher: Match report ticket to pending run
        Dispatcher->>Agent: Report Completed with the run summary
    end
```

The summary includes per-node status and timing, plus image dimensions and statistics where
available. Live reports can replace uncollected reports in the same slot. If a live report
replaces a requested run's report, it inherits that report's ticket.

The dispatcher ignores `CancelRequested` because an in-flight evaluation cannot be interrupted.
It still reports completion when the matching report is collected. If the workbench is replaced
while the request is pending, the dispatcher reports `Failed` with `workflow_replaced` instead.

## Live mode and edits

Each UI poll sends the latest revision if live mode is active and the workflow has changed.
The worker drains pending updates before starting another evaluation, so intermediate revisions
may be skipped. A source keeps its stream position if its node, operator, and parameters are
unchanged. A changed source reopens when it is next evaluated.

```mermaid
sequenceDiagram
    participant UI as Canvas, inspector, or dispatcher
    participant Bench as Workbench
    participant Engine as Engine worker thread
    UI->>Bench: Edit the workflow (revision changes)
    Bench->>Bench: On poll, compare current and last-sent revisions
    Bench->>Engine: Send latest snapshot if live and changed
    Engine->>Engine: Apply queued updates before the next evaluation
    Engine->>Engine: Evaluate latest snapshot and publish report with its revision
    Bench->>Engine: Take newest report on poll
    Engine-->>Bench: Report
    Bench->>Bench: Report is fresh only if its revision matches the current workflow
```
