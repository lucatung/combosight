# Host request

The broker validates and publishes each request. Events flow to the host on a one-way queue, and
the host reports back through `Runtime::report` or the request's `Responder`. The broker validates
and applies each report synchronously.

```mermaid
sequenceDiagram
    participant Agent
    participant Broker as Request broker
    participant Queue as Host event queue
    participant Host as Host dispatcher
    participant Ops as Host operation
    Agent->>Broker: Publish proposal with capability ID, version, input, and timeout
    Broker->>Broker: Validate capability, version, input schema, and size limit
    alt Publication refused (e.g. invalid input or full queue)
        Broker-->>Agent: Publication error (no request reaches the host)
    else Publication accepted
        Broker->>Queue: Enqueue CapabilityRequest
        Queue-->>Host: Wake waiting receivers
        opt Wake callback configured
            Broker-->>Host: Invoke callback after releasing locks
        end
        Host->>Queue: Receive next event
        Queue-->>Host: CapabilityRequest
        Host->>Host: Check application state, references, and policy
        opt Approval needed
            Host->>Broker: AwaitingApproval
        end
        alt Host declines before starting
            Host->>Broker: Rejected
        else Host accepts
            opt Host reports acceptance
                Host->>Broker: Accepted (optional host operation ID)
            end
            Host->>Ops: Dispatch on the host's own thread or worker
            opt Long-running work
                Host->>Broker: Running or Progress
            end
            Ops-->>Host: Operation outcome
            Host->>Broker: Completed, Failed, Cancelled, or Indeterminate
        end
        Broker-->>Agent: Settled record when the request stops being outstanding
    end
```

The queue's optional wake callback runs outside the broker and queue locks. A refused report
returns a `ReportError` and leaves the request unchanged, except that an oversized completion
records a failure as well as returning an error.

If an outstanding request reaches its deadline, the broker marks it `TimedOut` and sends
`CancelRequested`. Both `TimedOut` and `Indeterminate` let the agent stop waiting but leave the
outcome unknown. A later final report can still be recorded and is marked late.

## Cooperative cancellation

```mermaid
sequenceDiagram
    participant Agent
    participant Broker as Request broker
    participant Queue as Host event queue
    participant Host as Host dispatcher
    Agent->>Broker: Ask to cancel an outstanding request
    Broker->>Broker: Mark CancelRequested and signal the request token
    Broker->>Queue: Push CancelRequested (same queue that delivered the request)
    Queue-->>Host: Wake waiting receivers
    opt Wake callback configured
        Broker-->>Host: Invoke callback after releasing locks
    end
    Host->>Queue: Receive next event
    Queue-->>Host: CancelRequested
    opt Host can report an outcome
        alt Operation stopped
            Host->>Broker: Cancelled
        else Operation finished anyway
            Host->>Broker: Completed or Failed
        else Outcome unknown
            Host->>Broker: Indeterminate
        end
        Broker->>Broker: Apply the report at once
    end
```

Cancellation can come from the turn, the session, or runtime shutdown. The cancel event can go
into a full queue. If cancellation interrupts a turn's wait, the turn waits at most
`host_cancellation_timeout` for the request to settle before ending; the host can report later
while the request is still tracked. Cancellation alone does not establish whether the operation
had a side effect.
