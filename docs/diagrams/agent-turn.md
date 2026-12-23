# Agent turn, repair, and cancellation

The host supplies its capability catalogue through `RuntimeBuilder::with_capabilities`. Building
the runtime checks for tool-name collisions and builds the model-facing tool catalogue once.
All sessions and turns use that same catalogue.

```mermaid
sequenceDiagram
    participant Host
    participant Agent as Agent runtime
    participant Provider
    participant Broker as Request broker
    Host->>Agent: create_session
    Agent-->>Host: Session ID
    Host->>Agent: start_turn with session ID and text
    Agent-->>Host: TurnHandle
    Agent->>Agent: Record user message in Conversation and model transcript
    loop Until a reply, failure, or limit ends the turn
        Agent->>Agent: Snapshot session Responses API transcript
        Agent->>Provider: stream with model, instructions, input, tools, settings, cancellation, and timeout
        Provider-->>Agent: Text and reasoning deltas
        Agent->>Agent: Update partial assistant message in live Conversation
        Provider-->>Agent: Final response, stream error, or end of stream
        alt Valid final response
            Agent->>Agent: Finalize assistant message and append response items to transcript
            alt No tool calls
                Agent->>Agent: Finish with the reply
            else One or more tool calls
                loop For each tool call in order
                    Agent->>Agent: Add proposed ToolCallRecord to live Conversation
                    alt Built-in tool
                        Agent->>Agent: Run the built-in tool or return an argument error
                    else Capability tool
                        Agent->>Broker: Publish request
                        alt Publication accepted
                            Broker-->>Agent: RequestHandle
                            Agent->>Agent: Mark tool call published with request ID
                            Agent->>Broker: Wait for settlement
                            Note over Agent,Broker: Cancellation or the turn deadline can interrupt the wait
                            Broker-->>Agent: Settled record
                        else Publication refused
                            Broker-->>Agent: Publication error
                        end
                    else Unknown tool
                        Agent->>Agent: Produce a tool error
                    end
                    Agent->>Agent: Record result and append function_call_output
                    opt Tool result contains an error
                        Agent->>Agent: Spend a repair
                    end
                end
            end
        else Malformed response
            Agent->>Agent: Spend a repair and append a repair prompt
        else Other error after any retries
            Agent->>Agent: End the turn with the error
        end
    end
    Agent->>Agent: Record final turn state and free the session's active slot
    Agent-->>Host: TurnOutcome via TurnHandle
```

Only tool calls in a valid final response are executed; streamed tool fragments are ignored.
The agent can retry retryable provider failures before any text or reasoning has streamed.
Tool errors and malformed model responses spend the consecutive repair budget. Host operations
are not retried automatically.

The runtime creates the turn's cancellation token. Calling `TurnHandle::cancel` or dropping the
handle signals the turn without blocking. If cancellation or the turn deadline interrupts the
wait for a host request, the turn signals the request through the broker and waits at most
`host_cancellation_timeout` for settlement before ending. See
[cooperative cancellation](host-request.md#cooperative-cancellation).

`close_session` waits for that session's turns and discards its in-memory conversation and request
state. `shutdown` stops admission, signals outstanding requests across all sessions, and waits
for their turns.

`TurnOutcome.result` contains either the model's final reply (which may be empty) or the
`AgentError` that ended the turn. `TurnOutcome.status()` derives the final status from that result.
An outer `RuntimeError` means the turn task failed to produce an outcome at all.

`create_session` and `start_turn` run on the calling thread. Each admitted turn, including its
model I/O, runs as a task on the shared Tokio executor. The executor belongs to the agent runtime
unless the host supplies a handle with `RuntimeBuilder::with_tokio_handle`.
