# NSClient Transfer Orchestration

Global PUT/upsert, GET, clear, and size query are implemented through the IPC
frontend and Manager adapter. Native tests cover the single-NSClient path;
remote-transfer and failure-path integration coverage remain incomplete.
With `local_proposals` on, a PUT proposes a Local slot of this NSClient. A
commit publishes the Local binding to its key shard, and a GET reads an
unfenced binding via `CopyingLocal`. The shard handles `InstallReadFence` and
`ResolveReadFence`, and `LocalSlots` physically frees a slot once both
`ReleaseAuthorization` and `local_ref_count == 0` hold. NSClient registration
still leaves Local segments out of `RegisterRequest`.

## Purpose

Define how the NSClient drives a connector PUT or GET, including upsert, and a
clear or size query, from
admission to its last reply and the release of its last resource. It covers:
- which component owns each piece of state;
- which thread runs it;
- which events move an operation forward;
- how resources stay bounded;
- how failures of the connector, the Manager and NIXL are handled.

Out of scope: wire and shared-record formats (IPC design), Manager internals,
the internal design of the IPC frontend and the Manager communication layer,
and epoch refresh and region re-registration.

## Goals

- **Safety:** no buffer is reused while a connector or a transfer may still
  access it, no Manager reference is leaked, and every operation gets exactly
  one terminal result.
- **Bounded resources:** memory, queues, staging and outstanding Manager
  requests are bounded by configuration, not by load.
- **Latency:** a local hit needs no Manager round trip, and peer metadata
  lookup overlaps the connector's copy.
- **Throughput:** independent keys progress in parallel, and no thread waits
  on I/O while holding a lock.

## Architecture

```mermaid
flowchart LR
    CON[NSConnector] <--> FE
    subgraph NSC[NSClient]
        FE[IPC frontend]
        SH["Key shards<br/>N tasks"]
        MS[Manager communication layer]
        TE["Transfer engine<br/>NIXL owner thread"]
        PT["NIXL progress thread"]
        SVC[("Shared services<br/>StorageHost, peer metadata cache,<br/>wait queues")]
    end
    MGR[Manager]

    FE -- "commands" --> SH
    SH -- "replies" --> FE
    SH -- "requests, notices, completions" --> MS
    MS -- "responses, Manager-initiated messages" --> SH
    MS <--> MGR
    SH -- "transfer plans" --> TE
    TE -- "transfer results" --> SH
    PT -. "UCX progress" .- TE
    SH -- "short calls inside a step" --> SVC
    SVC -- "wake-ups" --> SH
```

The IPC frontend and the Manager communication layer are separate
components. They send events to the shards and receive the shards' effects.

| Component | Owns | Runs on |
| --- | --- | --- |
| Key shard | The live operations of its keys, the Local bindings of its keys (`Published` or `Fenced`), and its waiting operations | One Tokio task per shard |
| Manager communication layer (RPC and `ManagerConnection`) | Manager session, request credits and pending request table | One dedicated OS thread (`nixl-store-rpc`) with a current-thread Tokio runtime. The adapter handles inbound messages inline: `ReleaseAuthorization` runs on `LocalSlots`, while `InstallReadFence`, `ResolveReadFence`, and operation responses route to shard mailboxes. |
| Transfer engine | The NIXL agent, loaded peer metadata, in-flight transfer requests | One dedicated OS thread (the NIXL owner) |
| NIXL progress thread | UCX progress for this agent's workers | A thread inside NIXL |
| StorageHost | Region allocators and the staging wait queue | Shared; one short mutex per region |
| `LocalSlots` | Each Local segment's allocator, slot states (including `local_ref_count` reader pins and `release_authorized`), and allocation serials | Shared; one short mutex per segment |
| Peer metadata cache | Validated remote segment metadata and in-flight metadata queries | Shared; one read-write lock |

The shard count, the Tokio worker count and the NIXL poll interval are
independent settings.

### Concurrency rules

1. An operation and the local binding of its key belong to exactly one shard,
   chosen by hashing the key. Only that shard reads or changes them, so they
   need no lock.
2. A shard handles one mailbox message at a time, as one synchronous step. A
   step never awaits and never performs I/O. Its effects are queued after the
   step.
3. Shared services are leaves. A step may call them, each call takes at most
   one short lock, and no lock is held while sending or awaiting.
4. All cross-component traffic goes through queues whose send never blocks.
   Queue sizes are bounded by admission (see below), not by the queues.
5. Only the NIXL owner calls the NIXL agent.

## State machines

### Step model

Each PUT, upsert and GET is a state machine owned by its key's shard. The
shard feeds it one event at a time. A step:
1. reads the event and the operation's current state;
2. may make short calls to the shared services, for example to allocate
   staging or look up peer metadata;
3. moves the operation to its next state;
4. returns effects: messages for the connector, the Manager or the transfer
   engine, and wake-ups for other operations.

Each state holds exactly the resources valid in it. A transition either passes
a resource to the next state or releases it, so a state never refers to a
resource it does not own. An event that the current state does not expect is
logged and ignored.

### Shard mailbox

Each shard has one mailbox: an unbounded FIFO channel. Every event for the
shard goes through it, and it is the shard's only queue.
- **Order:** the shard takes events in arrival order and finishes each step
  before taking the next. Events that arrive during a step wait in the
  mailbox.
- **Size:** the channel has no limit of its own. Admission bounds it (see
  "Admission and backpressure").
- **No deferred events:** the shard never holds an event back for a later
  state. An event the operation's state does not expect is logged and dropped.
  So is an event for an unknown or retired operation. A "staging available"
  wake-up is the exception: if its operation is gone or no longer in
  `AwaitingStaging`, for example because it moved to `Aborting`, the wake-up
  goes to the next waiter, so the freed staging is not lost and other waiters
  are not left blocked.
- **Waits live outside the shard:** operations waiting for staging are queued
  in the StorageHost's wait queue. Operations waiting for peer metadata are
  listed in the peer metadata cache. When a wait ends, a wake-up goes into the
  waiter's mailbox.

### What drives the transitions

| Event | Comes from | Reaches the shard through | Drives |
| --- | --- | --- | --- |
| `put`, `get`, `clear`, `size_query` | Connector, through the IPC frontend | Hash of the key; refused if invalid (see "Request validation"), or with `Busy` when local admission or RPC reservation capacity is exhausted | The first state |
| `copy_done(outcome)` | Connector | The shard recorded at admission | Leaving a copying state or `Proposed` |
| `abort` | Connector, once its protocol has a cancel message (not in the connector design yet) | The shard recorded at admission | Ending an operation that has not published a buffer |
| Staging-wait deadline | The shard's timer | The waiting operation's shard | Leaving `AwaitingStaging` |
| Manager response | Manager layer | The originating shard's mailbox, supplied at submission | Leaving an admitting, proposed, acquiring, committing or aborting state |
| Metadata answer | Manager layer | The querying shard's mailbox | Resolving the operation's peer metadata |
| `InstallReadFence`, `ResolveReadFence` | Manager layer | Hash of the key | Fencing, restoring, replacing or removing the key's Local binding |
| Manager session change | Manager layer | Every shard | Clearing Local bindings of the replaced session and ending its live operations |
| Wake-up: staging available | The step that released staging | The waiter's shard | Leaving `AwaitingStaging` |
| Wake-up: peer resolved | The step that handled the metadata answer | The waiter's shard | Leaving `ResolvingPeer`, or recording the peer during the copy |
| Transfer result | Transfer engine | The shard carried with the transfer | Leaving `Reading` or `Writing` |
| Fence result | Transfer engine | The shard carried with the fence | Leaving `Fencing` |
| Session teardown, connector exited | IPC frontend | Every shard | Fixing the outcome of the session's operations |

| Effect | Goes to |
| --- | --- |
| `Publish(grant)` or `Completed(outcome)` | The connector, through the IPC frontend |
| Manager request with an operation reply | The Manager layer, with this shard's reply route. Record the returned sequence before processing another message. |
| `WriteFailed` | The Manager layer, which handles the acknowledgement |
| `PublishLocal` | This shard's `local_bindings` map (`Published(slot_ref)` under the current Manager session) |
| `ReadFenceInstalled` (or `FAILURE`), `ReadFenceResolved` | The request's one-use RPC responder |
| GET completion | The Manager layer, which may send completions in batches as requests acknowledged by `GenericResponse` |
| Transfer plan or fence | The transfer engine |
| Wake-up | Another operation's shard |

Each shard tracks its keys' Local bindings as `Published(slot_ref)` or
`Fenced { slot_ref, fence_owner }` for the current Manager session.
`InstallReadFence` requires a current session and a matching `Published`
binding or an identical `Fenced` binding. `Hold` marks the binding `Fenced`,
`Remove` deletes it, and both reply `ReadFenceInstalled`; any mismatch rejects
with `GenericResponse` `FAILURE`. `ResolveReadFence` updates a binding only
when the session is current and `Fenced` matches `(slot_ref, fence_owner)`:
`RestoreOld` restores `Published(slot_ref)`, while `RemoveOld` and
`ReplaceWith` delete the fenced binding (a same-owner Update establishes its
replacement through its validated `LocalPublish` commit, which an arriving
`ResolveReadFence` preserves). Every call replies `ReadFenceResolved`. `ReleaseAuthorization` carries a `SlotRef`
without a key; `ManagerConnection` applies it inline on `LocalSlots` and
replies `GenericResponse` `SUCCESS`.

### Identities

- **`OperationRef`:** `(session, operation id)`. The connector mints the
  operation id. It names the operation inside the NSClient.
- **`request_seq`:** allocated during RPC request submission, under the RPC
  queue mutex, from a per-session counter that starts at one. Requests are
  written in allocation order; a rejected submission can leave a gap.
  The shard matches replies by RPC session and request sequence.
  `Commit` and `AbortPut` name the original `StartPut` through
  `mutation_request_seq`, independently of their own envelope sequences.
- **`acquire_seq_num`:** one per GET acquisition, unique for this peer. The
  GET completion releases it.

### Lifecycle milestones

Every operation moves through three milestones:
1. **Admitted:** it has an `OperationRef`, a shard and a slot in the
   admission counts.
2. **Terminal:** the connector has been sent its one `Completed` result.
3. **Retired:** it owns nothing, no Manager answer or transfer result is still
   expected, and its admission slot is returned.

Terminal and retired are separate. An aborted put, for example, is terminal at
once, but retires only after the Manager answers its `AbortPut`.

### Request validation

Before admission, the core validates each `put`, `upsert` and `get` and
refuses an invalid one at once, with no Manager contact and no operation
state:
- the namespace matches the session's attachment, and the key is within the
  key length limits;
- the copy mode (`CopySpec`) is supported: AUTO or CALLBACK in the MVP;
- the device is supported: CPU DRAM in the MVP;
- a PUT or upsert value is at least one byte, and a GET destination capacity
  is at least one byte;
- once the core has a baseline to compare against, every region epoch named
  in the request is current.

A clear or size query names only a key, so only the namespace and key length
are checked.

### PUT and upsert

A PUT places its value in a Global slot through a NIXL write, or proposes a
Local slot of this NSClient. Proposals are off by default; `local_proposals`
turns them on (see "Configuration"). At operation startup, a value larger
than the largest staging slot completes as `ValueTooLarge`, without sending
`StartPut` or `AbortPut`. Its admission permit and route are released before
the terminal reply is sent. The limit also applies with proposals on,
because a PUT finds no Local slot when every Local segment is full, and then
uses staging; a GET on this node also reads through staging.

With proposals on, the PUT first asks `LocalSlots` for a slot. `LocalSlots`
allocates one in the first Local segment, in segment ID order, whose
object-size limits admit the value and that has a free block, and marks it
PROPOSED. With a slot, the PUT sends `StartPut` with the slot as its
`local_proposal`, publishes the slot to the connector at once as its `ToStore`
buffer, and goes to `Proposed`. The connector's copy therefore overlaps the
Manager's round trip. If `StartPut` is not queued because the Manager session
is unavailable or has changed, the slot is freed without publishing `ToStore`
and the PUT ends as `ManagerSessionLost`. Without a slot, or with proposals
off, the PUT sends `StartPut` without a proposal and goes to `Admitting`.

```mermaid
stateDiagram-v2
    [*] --> Retired : value too large for staging
    [*] --> Proposed : Local slot free, send StartPut with proposal, publish slot
    [*] --> Admitting : no proposal, send StartPut
    Proposed --> Copying : Global placement before copy_done, look up peer
    Proposed --> Writing : Global placement after copy ok, peer known, submit write
    Proposed --> ResolvingPeer : Global placement after copy ok, peer pending
    Proposed --> Committing : accepted, copy ok, send Commit
    Proposed --> Retired : copy ended, rejected or Manager session lost
    Proposed --> Aborting : copy ended, otherwise
    Admitting --> Copying : Global placement, publish staging, look up peer
    Admitting --> AwaitingStaging : Global placement, no staging free
    Admitting --> Retired : rejected
    Admitting --> Aborting : slot-less Local grant, placement after abort or teardown, or Update for a plain put
    AwaitingStaging --> Copying : staging freed, publish staging
    AwaitingStaging --> Aborting : abort, staging-wait deadline, or session teardown
    Copying --> Writing : copy ok, peer known, submit write
    Copying --> ResolvingPeer : copy ok, peer pending
    Copying --> Aborting : copy failed, peer failed, or copy ended after teardown
    ResolvingPeer --> Writing : peer resolved, submit write
    ResolvingPeer --> Aborting : peer failed, or session teardown
    Writing --> Committing : write ok, connector session open, release source, send Commit
    Writing --> Aborting : write ok, connector session closed, release source, send AbortPut
    Writing --> Fencing : write failed, lost, or past deadline
    Fencing --> Aborting : fence done, quarantine source, send WriteFailed
    Committing --> Retired : committed or cancelled
    Committing --> Aborting : commit rejected
    Aborting --> Retired : AbortPut answer
    Retired --> [*]
```

The source of a write is the buffer the connector copied the value into:
staging, or a proposed Local slot that the Manager refused. `Copying`,
`ResolvingPeer`, `Writing` and `Fencing` hold either kind. Releasing a
source releases staging or frees the Local slot. Quarantining a source
quarantines staging or marks the Local slot QUARANTINED for good.

| State | Owns | Waits for | Transitions |
| --- | --- | --- | --- |
| `Proposed` | The proposed Local slot, published to the connector | The `StartPut` answer and `copy_done`, in either order | A usable Global placement refuses the proposal. The slot becomes the source of the write and the put leaves at once: to `Copying` while the copy runs, or as `Copying` would on `copy_done` once the copy has ended. Every other answer is kept until `copy_done`, and is then settled as below. Session teardown does not end this state: the slot stays pinned until `CopyDone`, `NotStarted` or proof that the connector exited. |
| `Admitting` | Nothing | The `StartPut` answer | A Global placement takes staging and publishes it, going to `Copying`, or waits in `AwaitingStaging`. A rejection ends the put; a `KeyAlreadyBound` rejection of an upsert breaks the Manager's contract and ends it as `Internal`. After an abort or session teardown, or on an `Update` answer for a plain put, the placement is cancelled, going to `Aborting`. A slot-less Local grant is not supported: it is cancelled with `AbortPut` for the reservation, ending as `Internal`, going to `Aborting`. |
| `AwaitingStaging` | The Manager placement | A staging wake-up, or the staging-wait deadline | Staging freed: publish staging, going to `Copying`. Deadline: cancel the wait, ending as `StagingExhausted`, going to `Aborting`. Abort or session teardown: cancel the wait, ending as `Aborted`, going to `Aborting`. |
| `Copying` | The source, the placement, the peer lookup | `copy_done`, and the peer answer | A peer answer, including a failure, is recorded and the state stays. Copy ok: with the peer known, submit the write (`Writing`); still pending, `ResolvingPeer`; failed, release the source and go to `Aborting`. Copy failed: release the source, going to `Aborting`. Session teardown does not end this state: the source stays pinned until `CopyDone`, `NotStarted` or proof that the connector exited, then it is released and the put aborts. |
| `ResolvingPeer` | The source, the placement | The peer answer | Resolved: submit the write, going to `Writing`. Failed: release the source, ending as `StalePlacement` or `PeerMetadataUnavailable`, going to `Aborting`. Session teardown: the copy has ended and no write was submitted, so release the source, ending as `Aborted`, going to `Aborting`. |
| `Writing` | The source, the placement, the peer | The transfer result | Ok: release the source and send `Commit` if the connector session is open, or `AbortPut` if it closed. Manager-session loss suppresses both messages. `PeerFenced`: no write was posted, so release the source and cancel the placement, going to `Aborting`, without fencing again or sending `WriteFailed`. Other failures, lost completion, or transfer deadline: retain the source, end as `TransferFailed`, fence the endpoint, going to `Fencing`. The fence is a temporary remediation until OD-009 is resolved. |
| `Fencing` | The source, the placement | The fence result | Quarantine the source regardless of the fence result: even a successful fence only blocks new transfers and does not prove the abandoned write stopped reading it. Send `WriteFailed`, then cancel the placement, going to `Aborting`. |
| `Committing` | The placement, and the Local slot of an accepted proposal | The `Commit` answer | Committed: for a Local slot, `ManagerConnection` and the shard require `LocalPublish` matching the committed key, slot reference, and value length, then bind the slot in `LocalSlots`, publish the Local binding in this shard, and end as `Stored`; for a Global slot, `LocalPublish` must be absent and the put ends as `Stored`. Any contradictory `CommitResponse` fails the Manager connection (or, if delivered directly to the shard, orphans an accepted Local slot and ends as `ManagerSessionLost` without publishing). Cancelled: free the accepted Local slot. Committed or cancelled: `Retired`. Rejected: the Manager may still hold the admission, so cancel the placement, going to `Aborting`, with the accepted Local slot still held. |
| `Aborting` | The Local slot of an accepted proposal, if any | The `AbortPut` answer | Classify the response as below, then retire local tracking. Retirement does not confirm physical reclamation. |

`Proposed` settles an answer once `copy_done` has arrived. No terminal
reply precedes `copy_done`, as for every published buffer. Once `copy_done`
has arrived, a failed copy ends the connector reply at once with the copy
outcome and a closed session ends it at once as `Aborted`, while a pending
`StartPut` keeps the put in `Proposed` to settle the slot and any placement:

- **Accepted** (`local_accepted` echoing the proposal): a good copy with the
  session open sends `Commit`, going to `Committing` with the slot. A failed
  copy or a closed session cancels the placement with `AbortPut`, going to
  `Aborting` with the slot.
- **Rejected** (a `StartPut` error): free the slot, end with the rejection if
  not already ended, and go to `Retired`.
- **`Update` for a plain put:** end as `KeyAlreadyBound` if not already ended,
  and cancel the placement, going to `Aborting`. An accepted slot is held
  there; a refused one is freed first.
- **Slot-less Local grant** (`local_segment`): not supported. Free the slot,
  cancel the reservation with `AbortPut`, end as `Internal` if not already
  ended, and go to `Aborting`.

The Manager connection checks each `local_accepted` against the proposal
that its `StartPut` carried. An echo that differs, or one for a `StartPut`
without a proposal, is a Manager protocol fault that fails the connection.
`Admitting` therefore never sees an accepted proposal; if one reaches it
regardless, the put cancels the placement and ends as `Internal`.

- **Placement:** a Global placement goes through a source buffer and a NIXL
  write. An accepted proposal places the value in the Local slot that the
  connector copied it into, with no NIXL write.
- **Local slot outcomes.** A bound slot is physically freed once the Manager
  authorizes release and `local_ref_count == 0`. An orphaned PUT slot frees
  immediately on matching authorization. Releasing the range removes the
  serial record. A proposed slot ends in one of these ways:
  - bound on `Committed`;
  - freed on an unsent `StartPut`, a `Cancelled` commit, an `Aborted` or
    `NotFound` abort, a rejected `StartPut`, a slot-less grant, an `Update`
    for a plain put that refuses the proposal, or the release of a refused
    slot as a source;
  - orphaned when the Manager may still bind it: on an `Internal` or
    `SessionExpired` abort, and on Manager-session loss while the answer is
    pending or the proposal accepted, including in `Committing` and
    `Aborting`;
  - marked QUARANTINED for good when it was the source of a failed NIXL
    write that may still be reading it (`Fencing`).
- **Upsert:** an `Update` admission carries `base_version`, which the commit
  sends back (`CommitRequest::new_upsert`).
- **Abort:** accepted in `Admitting` and `AwaitingStaging`, because no buffer
  is published there. Later it answers `TooLate`. It needs a cancel message
  that the connector protocol does not have yet. After publication, a failed
  `CopyDone` or `NotStarted` already ends the put.
- **Abort reply:** `Aborted` and `NotFound` retire local tracking; `NotFound`
  only says that no matching mutation or placement was found. Both free a
  held Local slot, because the Manager holds no mutation that could bind it.
  `SessionExpired` takes the Manager-session-loss path. `Internal` logs a
  cleanup error and retires local tracking without claiming cancellation or
  reclamation succeeded. `SessionExpired` and `Internal` orphan a held Local
  slot, because the Manager may still bind it. The connector's terminal
  result was already reported and is not replaced. No automatic retry is
  added here.

  TODO: implement bounded Manager-owned recovery for unfinished cancellation and
  release coordination, retaining cleanup progress across partial success.
  Cancellation may succeed before physical release fails; blindly repeating
  `AbortPut` can then return `NotFound` without recovering stranded capacity.
  Until recovery exists, an internal abort failure can leave Manager resources
  allocated even after the client operation retires.
- **Commit gate:** once the connector session closes, no new write or commit is
  submitted. A write already in flight finishes before its source is released
  and the placement is aborted. A commit already sent may have published, so
  its actual result is awaited rather than attempting to undo publication.

### GET

```mermaid
stateDiagram-v2
    [*] --> CopyingLocal : usable local binding that fits, take local reference, publish slot
    [*] --> Retired : usable local binding, too small
    [*] --> Acquiring : no usable local binding, send StartGet
    Acquiring --> ResolvingPeer : acquired, peer pending
    Acquiring --> AwaitingStaging : acquired, peer known, no staging free
    Acquiring --> Reading : acquired, peer known, submit read
    Acquiring --> Retired : rejected or too small, too large for staging, or aborted
    ResolvingPeer --> Reading : peer resolved, submit read
    ResolvingPeer --> AwaitingStaging : peer resolved, no staging free
    ResolvingPeer --> Retired : peer failed, abort, or session teardown
    AwaitingStaging --> Reading : staging freed, submit read
    AwaitingStaging --> Retired : abort, staging-wait deadline, or session teardown
    Reading --> CopyingStaging : read ok, release reference, publish staging
    Reading --> Retired : read failed, or read ended after abort or teardown
    CopyingStaging --> Retired : copy_done, release staging
    CopyingLocal --> Retired : copy_done, release local reference
    Retired --> [*]
```

| State | Owns | Waits for | Transitions |
| --- | --- | --- | --- |
| `CopyingLocal` | A local reader pin on the slot (`LocalPin`, `local_ref_count`) | `copy_done` | Release `LocalPin`, ending with the copy's result, `Retired`. If releasing `LocalPin` drops `local_ref_count` to zero after `ReleaseAuthorization`, `LocalSlots` removes the record and frees the slot. Session teardown does not end this state: `LocalPin` stays held until `CopyDone`, `NotStarted` or proof that the connector exited. |
| `Acquiring` | Nothing | The `StartGet` answer | Rejected, including `BufferTooSmall`: end, with no reference taken. Value larger than the staging capacity: release the reference, ending as `ValueTooLarge`. Otherwise resolve the peer: known, take staging and submit the read (`Reading`) or wait (`AwaitingStaging`); pending, `ResolvingPeer`. If already aborted or the session closed: release the reference, `Retired`. |
| `ResolvingPeer` | The Manager reference | The peer answer | Resolved: take staging and read, or wait. Failed: release the reference, ending as `StalePlacement` or `PeerMetadataUnavailable`. Abort or session teardown: cancel the wait, release the reference, `Retired`. |
| `AwaitingStaging` | The Manager reference, the peer | A staging wake-up, or the staging-wait deadline | Staging freed: submit the read, going to `Reading`. Deadline: cancel the wait, release the reference, ending as `StagingExhausted`, `Retired`. Abort or session teardown: cancel the wait, release the reference, `Retired`. |
| `Reading` | Staging, the Manager reference | The transfer result | Always release the reference first. Ok: publish staging, going to `CopyingStaging`, or, if already aborted or the session closed, release staging and retire. Failed: release staging only if the read was refused before it was posted (`PeerFenced`); otherwise quarantine it, because the read may still write it. Either way, end as `TransferFailed`. Quarantine is a temporary remediation until OD-009 is resolved. |
| `CopyingStaging` | Staging | `copy_done` | Release staging, ending with the copy's result, `Retired`. Session teardown does not end this state: staging stays pinned until `CopyDone`, `NotStarted` or proof that the connector exited. |

- **Local reads:** a GET reads locally only an unfenced `Published` binding of
  its reserved Manager session (still current when the shard starts it) whose
  segment, peer, pool epoch, serial, and `!release_authorized` state match in
  `LocalSlots`. Under the segment lock, `LocalSlots::acquire_local` checks the
  value length against the caller's capacity and increments `local_ref_count`
  (`LocalPin`), preventing release while the reader copies. A value that does
  not fit ends as `BufferTooSmall` without pinning the slot. A binding that
  fails the checks is a miss, and the GET goes to the Manager.
- **Size check:** `StartGet` carries the caller's capacity, a `u64`, and the
  Manager refuses a larger value with `BufferTooSmall` before taking a
  reference. The response carries the required value length. A zero capacity
  rejects every nonempty value. The NSClient separately checks staging capacity;
  that limit produces `ValueTooLarge` after releasing the acquired reference.
- **Reference release:** the Manager read reference is released, by queuing a
  GET completion, as soon as the read ends or the GET fails after `Acquired`.
- **Staging release:** staging is released before `Completed` is sent.
- **Abort:** accepted until a buffer is published, once the connector protocol
  has a cancel message. The GET answers `Aborted` at once.

### Clear and size query

Neither moves bytes. Each has its own small state machine, `ClearOperation`
or `SizeQueryOperation`, that sends one Manager request, `Clear` or
`SizeQuery`, and ends with its answer: `Cleared` or `Size(length)`, or the
Manager's refusal. It holds only its admission slot, and runs in the
key's shard like a PUT or GET, so routing, admission, session teardown and
Manager session loss work the same way.

- **Session teardown:** a clear already sent may take effect, so it ends with
  the Manager's answer, as a PUT does after `Commit`. A size query changes
  nothing, so it ends as `Aborted` at once, but waits for the answer before it
  retires.
- **Local bindings:** the Manager clears a Local binding by fencing the owner
  with `InstallReadFence` (`Remove`) before answering `ClearResponse::Completed`.

## Admission and backpressure

New work is bounded where it enters. Work already admitted always makes
progress.

- **Sessions:** a connector attaches by opening a session. Opening one is
  refused when the maximum number of sessions is open.
- **Manager reservation:** before admitting an operation, orchestration
  reserves reusable RPC credits through `ManagerPort`: two for a PUT/upsert or
  GET, and one for a clear or size query, which sends one request. Exhaustion
  returns `Busy` without sending anything. Local admission or routing failure
  releases the reservation. A `CopyingLocal` GET (or a GET that fails the local
  capacity check with `BufferTooSmall`) sends no Manager request and drops its
  reserved `ManagerReservation` and GET completion credit before publishing
  `FromStore` (or `BufferTooSmall`).
  Operations that contact the Manager capture its session and submit through an
  opaque `ManagerReservation`; responses restore its credit before reaching the
  shard. There is no queue watermark check. RPC continues reading during
  exhaustion.
- **Admission:** the core admits the new operation only if all of these have
  room, and otherwise answers `Busy` with no peer effect:
  - the session's configured limit;
  - the process-wide limit on active operations;
  - for a GET, a free GET completion credit.

  The counts drop when an operation retires, not when its connector gets its
  result. The session's limit therefore does not depend on the session's
  completion-record capacity. The records already bound the unfinished
  operations of a session, and the connector reuses a record once it has the
  result. A limit at the record capacity would refuse that reuse as `Busy`
  while an earlier operation still cleans up.
- **Progress traffic is never refused:** `copy_done`, `abort`, Manager answers,
  transfer results and session events always reach their shard. The connector
  design requires this, so that returning credits never waits behind new work.
  The Manager requests, notices and GET completions of an admitted operation
  use the capacity already reserved for them.
- **Why queues stay bounded:** an admitted operation has at most a fixed number
  of messages in flight at once: two Manager requests, one transfer, one
  publication and one terminal reply. So these queues are bounded by the
  admission limits times that constant, and need no limit of their own.
  RPC limits and operation reservations support these progress guarantees. See
  [RPC design](manager-rpc-readme.md#flow-control-and-limits)
  for response-credit reservations and peer flow limits.
- **Manager port contract:**
  Every reservation captures an RPC session: the one its operation started under.
  The layer refuses a message when that session is no longer
  current, and the core records no answer for it. Returning `QueueFull` for
  admitted work instead violates the port's capacity guarantee: the shard logs
  an error and aborts the entire NSClient process without Rust unwinding,
  including in release builds. A task panic would only stop one shard because
  Tokio catches it. Process abort does not synthesize Manager session loss or
  prove that outstanding transfers or Manager cleanup have finished. This guard
  does not replace the capacity guarantee: the real adapter enforces it through
  owned reservations. InvalidRequest for admitted work is also an invariant failure.
  See the
  [capacity integration requirement](manager-capacity-integration.md).
- **Manager session loss:** the initial integration stops on established
  connection loss and requires a deployment restart. It blocks new reservations
  and notifies the Router of the lost session; Manager retains domain allocations.
  Session replacement and recovery are deferred. The full design allows a new
  session, whose layer tells the orchestrator, which
  atomically replaces the current session id and tells every shard which
  session was replaced. Each shard clears its Local bindings recorded under
  that replaced session and sends one `ManagerSessionLost` event only to live
  operations that started under that replaced session. A delayed
  notification cannot cancel operations using a later session, even after
  multiple changes; repeating the current session produces no invalidation.
  A message refused with `SessionMismatch` gives its operation the same event;
  queue saturation does not.
  The shard checks the response against the orchestrator's current RPC
  session and its own outstanding requests. Cleanup removes only requests
  belonging to the operation's original session. See "Manager session loss"
  below. The peer metadata cache is kept because its entries are keyed by
  segment epoch.
- **GET completion credits:** a GET completion stays with the Manager layer
  after its GET retires, so the active-operation limit does not bound the
  completions the layer holds.
  A GET takes one credit at admission; a `CopyingLocal` hit or unacquired GET
  returns its credit at once, and an acquired GET returns its credit once the
  completion's delivery is resolved: the Manager acknowledged it, or session
  cleanup settled it. The credit pool has its own limit, larger than the
  active-operation limit.
- **Waiting for staging:** an operation that needs staging when none is free
  waits in `AwaitingStaging`, in a FIFO wait queue, instead of failing.
  - A release returns the slot to the allocator (where buddy allocation can
    merge it with free neighbours), grants a buffer to every queued waiter that
    now fits in queue order, and wakes each by sending a message to its shard.
    Each waiter takes its granted slot when the wake-up arrives, so it never
    races for it. A slot is free only when no waiter fits it, so a new request
    may take a free slot. Because smaller requests are served ahead of larger
    waiters that do not fit, a steady stream of small requests can starve a
    large waiter until its staging-wait deadline passes.
  - A waiter that ends its wait while holding a granted slot passes the slot to
    the next fitting waiter.
  - Allocation and queuing happen under the queue's lock, so no release can
    slip in between and be missed.
  - A wait ends when staging is released, when the staging-wait deadline
    passes, or when the session closes. Before a buffer is published nothing
    else can end it, because the connector protocol has no cancel message.
    The deadline is at least the transfer deadline, since a transfer can hold
    staging that long; it guards against an endless wait and a staging leak.
    Admission bounds how many operations can wait.
  - A value larger than the staging capacity never waits: a GET fails as
    `ValueTooLarge` after acquisition, and a Global PUT is rejected at
    `StartPut` as `ValueTooLarge`.

## Transfers

- **Ownership:** the NIXL owner thread constructs and owns the transfer backend
  using a shared handle to Core's agent after startup registration. Core retains
  the registered regions and agent until shutdown. The backend retains the
  addressing of the local regions, staging and each registered Local segment,
  keyed by region ID. The backend also retains the remote metadata loaded into
  the agent, one entry per peer segment incarnation. Every transfer plan
  carries a `local` range in one of the local regions: a GET reads into it, a
  PUT writes from it. Every transfer plan also carries the validated metadata
  of its remote segment, so the owner never reads shared state.
- **Progress and completion:** NIXL's progress thread runs with NIXL's default
  settings, so UCX progresses even when the NSClient is idle. That matters
  when other peers access this NSClient's segments. The owner learns
  completion by polling `get_xfer_status`. While transfers are running, it
  polls without sleeping for `transfer_spin` after progress, then waits up to
  `transfer_poll_interval` between rounds. With no running transfers, it waits
  for commands.
- **Transfers to self:** a value the Manager places on this NSClient's own
  global segment uses the same path, through its source and NIXL loopback. That
  keeps one completion and fencing path. A direct copy is a later optimization
  if measurements justify it.
- **Transfer deadline:** this and the staging-wait deadline are the core's
  only timeouts. A transfer still running after it is reported as
  `CompletionLost`, as the three-layer design requires for an indefinitely
  pending write. Read staging is quarantined. A write's source stays pinned
  while fencing is attempted, then is quarantined regardless of the fence
  result.
  Fencing blocks new transfers but does not prove outstanding accesses ended;
  the fenced endpoint cannot be loaded again by that transfer engine.
  Quarantined allocations remain unavailable for the life of the process.
  This is a temporary remediation until OD-009 is resolved.
- **Previously fenced peers:** submission returns `PeerFenced` before posting
  any NIXL transfer. The connector copy has already ended, so the PUT releases
  its source and sends ordinary `AbortPut`, without another fence or
  `WriteFailed`. A GET whose read is refused this way releases its staging.
  Earlier uncertain transfers remain quarantined. Other submission errors do
  not establish that no access occurred and remain conservative.
- **Peer metadata:** the peer metadata cache holds metadata by
  `(peer, segment, pool_epoch)`.
  - Concurrent misses for the same key are coalesced: the first sends one
    `StableMetadataQuery`, the others wait, and the answer wakes every waiter
    through its shard.
  - An answer for another epoch fails the operation as `StalePlacement`.
  - Entries are dropped on peer death or re-registration notices. The cache
    has a fixed capacity, and the least recently used entry is evicted first.
  - This NSClient's own segments are seeded at registration.

## Session teardown, connector exit and shutdown

Connection loss starts session teardown; there is no separate orphaned
state. The session stops admitting work, and every shard fixes each of the
session's operations:

| Phase at teardown | Outcome |
| --- | --- |
| No buffer published, including a GET still reading | Terminal as `Aborted` now; cleanup when pending answers or transfer results arrive |
| Buffer published, no copy report | Buffer stays pinned until `CopyDone`, `NotStarted` or proven exit, then the operation aborts |
| PUT with a proposed Local slot (`Proposed`) | The slot stays pinned until the copy report, which ends the connector reply at once as `Aborted` (or with the copy failure); a pending `StartPut` answer is still awaited to settle the slot and any placement. Then an accepted slot's placement is aborted and the slot held until the `AbortPut` answer; a refused slot takes the source path above; a rejected slot is freed; a slot-less Local grant frees the slot and aborts the reservation; an `Update` answer for a plain put is cancelled, as an accepted slot (placement aborted, slot held) or a refused one (slot freed first) |
| PUT copy ended, write not yet submitted (`ResolvingPeer`) | Aborts: the source is released and the placement cancelled |
| Write in flight | Waits for the write to finish. Success releases the source and aborts the placement without Commit; failure follows the fencing/abort path |
| Commit already sent | Waits for the actual result; publication may already have happened |

## Manager session loss

The current integration stops Manager and its connected adapters, without
reclaiming old allocations or registering their memory again. An operation sends
the Manager nothing more and ends as ManagerSessionLost. Recovery will need safe
reconciliation of old references and placements. A transfer cannot be cancelled,
so one under way finishes first.

| Phase at loss | Outcome |
| --- | --- |
| PUT or GET waiting for a Manager answer, or waiting for staging | Terminal now; staging wait cancelled; a held GET reference is queued as a completion |
| Clear or size query waiting for its answer | Terminal now; whether a clear took effect is unknown |
| PUT buffer published, no copy report | The source stays pinned until the copy report, then is released without a write |
| PUT with a proposed Local slot (`Proposed`) | The slot stays pinned until the copy report. Then a slot whose answer is pending or accepted is orphaned, and a refused or rejected slot is freed |
| PUT copy ended, write not yet submitted | The source released, no write |
| PUT write in flight | The write finishes. Ok: the source released, no `Commit`. Failed: fencing is attempted and the source is quarantined regardless of the fence result; no `WriteFailed` or `AbortPut` is sent |
| PUT commit or abort in flight | Terminal now; whether the commit took effect is unknown; an accepted Local slot is orphaned |
| GET read in flight | Terminal now; the read finishes and its data is discarded |
| GET buffer published | The copy finishes normally |

A PUT write that lands after the Manager reclaimed its slot could corrupt a
reused slot. The Manager must keep such slots out of reuse until the write
cannot land; the NSClient cannot tell it, because the new session does not
know the old placement.

Socket loss alone does not prove the connector stopped copying. When the
frontend has proof that the connector process exited, it reports
`ConnectorExited` for any still-pinned buffer. Unlike `NotStarted`, it does
not claim that the copy never ran, and it ends the operation as `Aborted`. The
session is freed when its last operation retires.

NSClient shutdown:
1. Close admission on every session.
2. Let admitted operations finish, or settle them through session teardown.
   Wait until no operation is active; there is no drain deadline.
3. Wait until the delivery of the last GET completions is resolved, which
   returns every completion credit.
4. Stop the shards and the transfer engine.
5. Deregister regions.

An NSClient restart is cold and currently requires a deployment restart. Safe
dead-peer cleanup and reclamation of old references and slots remain to be
implemented.

## Configuration

| Setting | Purpose |
| --- | --- |
| Shard count | Parallelism across keys, one worker task per shard |
| Maximum sessions | Bound the connector attachments open at once |
| Per-session and process-wide admission limits | Bound all queues and memory |
| GET completion credits | Bound GET completions waiting to be sent |
| RPC request credits | Reserved before admission; the initial budget is two per PUT or GET and one per clear or size query. Cleanup and completion owners retain the credits they need after retirement |
| Staging-wait deadline | End a wait for staging; at least the transfer deadline |
| Transfer deadline | Detect lost completions |
| Transfer poll interval | CPU versus completion latency |
| Transfer spin duration | How long to poll without sleeping after progress before using the poll interval; zero disables spinning |
| Peer metadata cache capacity | Bound cached metadata; startup constructs the cache using `OrchestrationConfig.peer_cache_capacity` |
| Local proposals | Whether a PUT proposes a Local slot (`OrchestrationConfig.local_proposals`); off by default, and on needs a Local segment |
