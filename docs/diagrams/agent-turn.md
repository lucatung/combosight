# Agent turn, repair, and cancellation

```mermaid
sequenceDiagram
    participant Host
    participant Agent
    participant Provider
    participant Broker as Request broker
    Host->>Agent: create_session and start_turn with the user's text
    Agent-->>Host: TurnHandle
    Agent->>Agent: Record user message in live Conversation
    loop Within model, action, repair, and time budgets
        Agent->>Agent: Snapshot session Responses API transcript
        Agent->>Provider: stream(instructions, input, tools, cancellation, timeout)
        Provider-->>Agent: Text and reasoning deltas, tool fragments
        Agent->>Agent: Update partial assistant message in live Conversation
        Provider-->>Agent: Authoritative completed response
        Agent->>Agent: Finalize assistant message in live Conversation
        alt Completed action
            Agent->>Agent: Add proposed ToolCallRecord to live Conversation
            alt Unknown tool or invalid arguments
                Agent->>Agent: Mark action failed, spend repair
                Agent->>Agent: Append function_call_output feedback
            else Built-in tool (manage_context, describe_capability, list_pending_requests)
                Agent->>Agent: Apply built-in action (e.g. compact/prune/reset earlier transcript)
                Agent->>Agent: Mark action succeeded with result
                Agent->>Agent: Append function_call_output result
            else Capability tool
                Agent->>Broker: Publish request
                Agent->>Agent: Mark action published with request_id
                Agent->>Broker: Wait until the host settles it
                Broker-->>Agent: Completed, rejected, failed, cancelled, or timed out
                Agent->>Agent: Mark action with settled status and result
                Agent->>Agent: Append function_call_output feedback and count repair unless completed
            end
        else Reply with no action
            Agent->>Agent: Finish turn
        end
    end
    Agent->>Agent: Commit final TurnRecord to Conversation and release turn slot
    Agent-->>Host: TurnOutcome
    Note over Host,Broker: Calling TurnHandle.cancel() or dropping the handle stops the stream and asks the host to cancel its request
    Host->>Agent: close_session or shutdown
    Agent->>Broker: Ask the host to cancel the session's outstanding requests
    Note over Host,Agent: Closing a session discards its in-memory Conversation and request state
```

The runtime creates the turn's cancellation token. The host supplies only the session ID and message
in `TurnRequest` and uses the returned `TurnHandle` to stop that turn.

`TurnOutcome.result` contains either the model's final reply (which may be empty) or the
`AgentError` that ended the turn. `TurnOutcome.status()` derives the final status from that result.
An outer `RuntimeError` means the turn task failed to produce an outcome at all.

All `Agent` and `Provider` steps above run as tasks on the runtime's shared worker pool, so turns from many sessions run concurrently while each turn's own sequence stays as shown. That pool is either the agent runtime's own Tokio runtime or, when the host calls `RuntimeBuilder::with_tokio_handle`, the host's Tokio runtime.
