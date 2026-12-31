# Manager capacity integration

This note defines the business adapter's admission, credit ownership, and error
contract. The [RPC reference](manager-rpc-readme.md) describes transport limits,
startup, and the stop-on-connection-loss policy.

## Admission and ownership

Orchestration reserves two reusable RPC credits for PUT/upsert or GET, and one
for Clear or SizeQuery, before local admission.
Local admission or routing failure drops the reservation; neither sends a request.
Capacity exhaustion returns Busy. Unavailable or obsolete bindings refuse admission.
Admission also checks the largest request in the operation's Global flow against
the negotiated frame limit. The bound includes full-width identifiers, an Upsert
base version, and GET metadata queries and completion messages. Too-large requests
return a local refusal and release their credits before creating an operation or
sending a message.

ManagerPort returns an opaque ManagerReservation. Each request moves a credit into
RPC; the adapter returns it to the reservation before routing the business reply.
Sequential requests reuse it. Dropping the reservation releases unused credits;
submitted exchanges keep theirs through response or shutdown. The initial StartPut
is already admitted when its shard submits it, so the reservation covers it too.

The adapter consumes WriteFailed acknowledgements. If the reservation owner is
gone when the adapter processes a successful placement/acquisition reply, it
reuses the returned credit for AbortPut or CompletionNotif and holds it through
acknowledgement.

With a live Manager session, connector teardown reports Aborted but does not retire
a PUT waiting for placement or a GET waiting for acquisition. The operation retains
its reservation until it consumes the reply. A successful reply then triggers
AbortPut or CompletionNotif under the original session, even though the connector
no longer needs the result. It produces no second terminal result or transfer.

The shard retains the reservation through retirement and cleanup dispatch. PUT
waits for AbortPut's response before retiring. A GET can retire while CompletionNotif
awaits acknowledgement, but its business completion credit and RPC credit stay with
the exchange until the acknowledgement. Normal shutdown waits for that acknowledgement.
A metadata reply received after retirement can be discarded; its exchange still
holds an RPC credit until the reply arrives or the connection stops.

Earlier retirement or arbitrary cancellation must preserve this ownership or carry
cleanup context and capacity through response delivery. A weak-owner check in the
adapter alone cannot guarantee cleanup after the response has been routed.
A GET completion can join the preceding completion while its frame is still at
the tail of the TCP send queue. Each frame carries up to 32 records and fits the
negotiated frame limit. The worker sends available completions without waiting
for a larger group. Each record keeps its business and RPC credits through the
shared acknowledgement or session teardown.

## Errors and temporary failure policy

| Condition | Behavior |
| --- | --- |
| Capacity unavailable before admission | Return Busy; retain no operation or permit and send nothing. |
| Key does not fit the negotiated request-size bound | Return ManagerMessageTooLarge; release the reservation and send nothing. |
| SessionMismatch or Unavailable for admitted work | Report ManagerSessionLost. The actual connection failure also stops the adapter and new admission. |
| QueueFull, InvalidRequest, or MessageTooLarge for admitted work | Log a contract violation and abort the NSClient process without unwinding. |

A task panic is insufficient: Tokio catches it, leaving other shards running.
The invariant-failure path uses std::process::abort in every build and writes a
stderr diagnostic in addition to tracing. Tests inject a recording fatal handler
and verify the real abort path in a subprocess.

A TCP close, generic acknowledgement, or fence completion is not proof of physical
reclamation. NSClient quarantines uncertain staging memory; Manager quarantines
Global destinations reported through WriteFailed before acknowledging them.
AbortPut removes the mutation but does not recover quarantined capacity.
Physical reclamation and Local write failure handling remain open.

## Integration status and verification

Tests cover admission rollback, sequential credit reuse, late-response cleanup,
acknowledgements after operation retirement, and session-loss termination. Real
Manager/NSClient business adapters exercise placement, metadata lookup, simulated
transfer completion, Commit, and Upsert with a two-credit budget, plus frame-size
refusal and Clear/SizeQuery responses. A failed simulated write exercises fencing,
WriteFailed acknowledgement, AbortPut, credit return, and staging/destination
quarantine. Native binary coverage and remaining integration gaps are listed in the
[RPC reference](manager-rpc-readme.md#code-and-tests).

Before enabling further flows, verify their maximum concurrent demand and cleanup
lifetimes. Keep response processing alive while normal shutdown drains work;
retain transfer-accessible memory until its own safety conditions are met.
