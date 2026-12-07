# NSClient IPC listener and session driver

The key words "MUST", "MUST NOT", "SHOULD", "SHOULD NOT" and "MAY" in this
document are to be interpreted as described in BCP 14 (RFC 2119, RFC 8174)
when, and only when, they appear in all capitals.

## Purpose and scope

The listener and the session driver of NSClient are specified here. The
listener binds the socket path of NSClient and runs the handshake for each
connection. The driver serves one attached connector session. The
`nixl-store-nsclient` crate implements both in the `frontend` module.
[NSClient process](#nsclient-process) states how the `nixl-store-nsclient`
binary starts and stops them.

The listener starts a driver after a completed
[attachment handshake](ipc-attach-handshake.md). The driver reads the
[session messages](ipc-session.md) of the connector and starts each request in
the orchestrator of the [transfer design](nsclient-transfer-orchestration.md).
The driver publishes buffers and terminal results in the
[shared completion records](ipc-shared-completion.md). The driver reports copy
outcomes of the connector to the orchestrator. The driver ends the session as
[Session failure and teardown](nsconnector-lifecycle.md#session-failure-and-teardown)
describes.

Not in scope:

- Region refresh and limits negotiation.

## Listener

The listener binds the socket path of NSClient, accepts connections and runs
the [attachment handshake](ipc-attach-handshake.md) for each one. The listener
then starts a session driver for the attached connector. The `IpcListener`
type implements the listener in the `frontend` module. The owner of the
listener is the code that creates it and stops it.

The listener has these settings:

| Setting | Default | Meaning |
| --- | --- | --- |
| Handshake deadline | 5 s | The time limit of one handshake |
| Maximum handshakes | 64 | The most handshakes in progress at once |
| Maximum records | 16384 | The most completion records for one attachment |

### Socket path

The listener MUST use a stream Unix socket bound to a filesystem path. The
listener MUST NOT change the permissions of the socket file. The listener
admits a connector by the same-uid check of the handshake.

When the path names no file, the listener MUST bind it. When the path names an
existing file, the listener MUST decide as follows:

| Existing file | Listener |
| --- | --- |
| A socket, and connecting fails with `ECONNREFUSED` | MUST unlink the file and bind |
| A socket, and connecting succeeds | MUST fail with an error for a path in use |
| A socket, and the connect would block because its accept queue is full | MUST fail with an error for a path in use |
| A socket, and connecting fails with another error | MUST fail with that error and leave the file in place |
| Not a socket | MUST fail with an error for a path that is no socket |

The listener MUST NOT unlink a file that is not a socket. The listener MUST
unlink its socket file when it stops. The listener MUST NOT unlink the path
when the path no longer names the socket that the listener bound.

Rationale:

- A connect that fails with `ECONNREFUSED` shows a stale socket file of an
  NSClient that is gone. A connect that succeeds shows a live NSClient.
- The probe connects without waiting. A full accept queue shows a live
  NSClient that is busy, and the probe never waits for it.
- Another error does not show that the socket is stale. Failing leaves the
  file for the operator.
- A newer NSClient can replace the file after this listener bound it. The
  listener then leaves the file of the newer NSClient in place.

The listener does not handle two NSClients that start at once on one stale
path. Both can see `ECONNREFUSED`, and the second can unlink the fresh socket
file of the first. There is no lock file.

### Handshakes

The listener MUST limit the handshakes in progress at once to the maximum
handshakes setting. The listener MUST take a permit before it starts a
handshake. The listener MUST wait for a permit when none is free. The listener
MUST NOT reject a connection for lack of a permit.

The handshake deadline starts when the handshake starts, after the connection
has taken a permit. The deadline covers the whole handshake, including the
wait for Attached. A connection that waits for a permit is not under the
deadline. A handshake that misses the deadline fails.

When a handshake fails, the listener MUST drop the connection. The listener
MUST release what it reserved for the handshake. The failure MUST leave
nothing pinned. The listener SHOULD log the failure with the peer credentials.

The listener MUST retry an accept that fails with `ECONNABORTED` or `EINTR`.
The listener MUST back off after an accept fails for lack of descriptors or
memory. The back-off starts at 5 ms and doubles up to 1 s.

When accept fails with another error, the listener MUST stop accepting. The
listener MUST report the error to its owner through a failure signal that the
owner can wait on. The listener MUST keep serving the sessions already
started and MUST keep ending them.

Rationale:

- A silent peer holds one permit until the deadline. The peer stalls no other
  connection while permits remain.

### Decision after Hello

After the listener reads Hello, the listener MUST decide in this order:

1. The listener is shutting down: the listener MUST refuse the attachment.
2. The sessions of the listener reach the session limit of the orchestrator:
   the listener MUST send Rejected with `Refused`. The listener counts the
   sessions being started and the sessions running.
3. The session IDs are exhausted: the listener MUST send Rejected with
   `Refused`.
4. Otherwise the listener MUST reserve a session and assign it a session ID.

A connector can see Rejected with `Refused` or end of file for a refusal
because of shutdown, since shutdown cuts the handshakes in progress. A
connector treats end of file during the handshake as a refused attachment, as
[Deadline and failure](ipc-attach-handshake.md#deadline-and-failure) requires.

The session limit is the `max_sessions` value of the orchestrator. The
listener MUST count a session until the session task has ended. The limit
counts the sessions of this listener only. One orchestrator has one listener.

Session IDs start at 1 and come from one counter per process. Session IDs MUST
be unique in one NSClient process. The listener MUST NOT reuse a session
ID.

The granted capacity MUST be the smaller of the requested capacity and the
maximum records setting. The listener MUST create the completion records for
the granted capacity. When the creation fails, the listener MUST release the
reservation and send Rejected with `Refused`.

The listener MUST offer the Staging region of the core first. The listener
MUST then offer the region of each registered Local segment, in segment ID
order, with kind Local. The listener MUST NOT offer a Global segment's region.
Each region entry MUST carry the ID, the length and the epoch of its region.
Each descriptor MUST be a duplicate of the memfd of its region.

Rationale:

- The listener decides before it sends Offer. The decision step keeps
  `open_session` from failing for too many sessions after the connector saw
  Attached.
- The orchestrator ends a session before the session task ends. The count of
  the listener never falls below the count of the orchestrator.
- The Staging entry comes from the region that the staging pool addresses.
  The buffer references of the pool lie inside the offered region.
- NSClient offers the Local regions so that a connector can copy a value
  into a Local slot directly. A PUT that proposes a Local slot publishes
  that slot to the connector. The connector therefore maps every Local
  segment's region, whether or not proposals are on.
- A Global segment's region is private anonymous memory of NSClient. A
  connector cannot map that region.

### Session start

The listener MUST start the session driver after the connector sent Attached.
When shutdown began after the reservation, the listener MUST either not
start the driver or stop the driver at once. The listener MUST release the reservation.
When the driver fails to start, the listener MUST release the reservation and
SHOULD log the failure. In every such case the connector sees end of file after
Attached, as [Failure of `open_session`](#failure-of-open_session) describes.

The listener releases the reservation of a session when the session task ends.
The listener MUST raise a panic of a session task again, in its own task and
in `shutdown`.

Rationale:

- The decision step of the listener keeps the failure of `open_session` for
  too many sessions out of this case.

### Listener stop

The owner stops the listener with `shutdown` and a grace period. From the
start of shutdown, the listener MUST NOT start a handshake. The listener MUST
drop a connection accepted after that point without a reply.

The listener MUST then do these things, in any order:

- The listener MUST cut short every handshake in progress. A handshake that is
  past the decision MUST end as [Session start](#session-start) describes.
- The listener MUST unlink its socket file, only when the path still names the
  socket that the listener bound.
- The listener MUST stop accepting and close its socket.
- The listener MUST stop every running session, as [Stop](#stop) describes.

The listener MUST then wait until the accept task, every handshake task and
every session task have ended, or until the grace period passes. The grace
period covers the whole of shutdown.

When the accept task, every handshake task and every session task have ended,
`shutdown` MUST report `Clean`. After `Clean`, no task of the listener holds
the orchestrator. When the grace period passes first, `shutdown` MUST report
`TimedOut` with the IDs of the sessions that the listener had not yet seen end.
The list can be empty, for instance when only a handshake outlived the grace
period. A session can still run when a connector pins a published buffer, as
[Connector exit](#connector-exit) describes. The owner decides what to do.

The listener MUST NOT close the admission of the orchestrator. The owner closes
it after the listener stopped.

Rationale:

- A handshake that is cut short ends at once. Waiting for its deadline would
  use up the grace period.
- Only the owner knows what else needs the orchestrator.

## NSClient process

The `nixl-store-nsclient` binary serves connectors on a socket path.

### Config file

The `--config` option names a TOML config file. The option is optional. The
[readme](nsclient-core-readme.md#startup) points to an example file with every
key.

NSClient MUST take each setting from its command-line option first. Without the
option, NSClient MUST take the setting from the config file. Without either,
NSClient MUST use its built-in value.

NSClient MUST take the socket path from `--socket` or from the `socket` key.
NSClient MUST NOT start without a socket path.

NSClient MUST reject a config file with an unknown key. NSClient MUST check the
whole config file before it sets up its memory. NSClient MUST exit with status
1 when the config file is invalid.

### Process start

NSClient MUST start in this order:

1. NSClient sets up its memory and registers the memory with NIXL.
2. NSClient registers with the Manager.
3. NSClient starts the orchestrator with the session reply queues as its
   connector port.
4. NSClient binds the socket path, as [Socket path](#socket-path) describes.

The listener offers each connector the staging region and the region of each
Local segment that step 1 registered, as
[Decision after Hello](#decision-after-hello) describes.

Rationale:

- The socket file appears only once NSClient can serve a session. A connector
  that connects earlier fails at once instead of waiting in a backlog.

### Process stop

NSClient MUST stop on the first of these events:

- NSClient receives SIGINT or SIGTERM.
- The connection to the Manager ends after registration.
- The listener stops accepting on an error that a retry cannot fix.

NSClient does not reconnect to the Manager after registration, as
[Registration and connection loss](manager-rpc-readme.md#registration-and-connection-loss)
describes. Before registration, NSClient retries the connection. The stop on
a lost Manager connection holds only until NSClient can rejoin the Manager.
[Open questions](#open-questions) covers rejoining.

NSClient MUST stop in this order:

1. NSClient stops the listener, as [Listener stop](#listener-stop) describes.
2. NSClient shuts the orchestrator down. The orchestrator closes its admission
   and waits until every operation has ended.
3. NSClient stops its Manager connection and deregisters its memory.

The `--shutdown-grace` option (in seconds) or the `shutdown_grace` key (a
duration such as `"10s"`) sets the grace period. The default grace period is
10 seconds. Steps 1 and 2 MUST share one grace period.

When the grace period passes before step 2 ends, NSClient MUST log the
sessions or operations that still run and exit with status 1. NSClient MUST
NOT deregister its memory after the grace period has passed. NSClient MUST exit
with status 1 after a stop on a failure. NSClient MUST exit with status 0
after a stop on a signal that ends within the grace period.

NSClient MUST abort the process on a panic in any thread.

Rationale:

- A session or a transfer that still runs past the grace period can still use
  registered memory. Deregistering the memory under a running transfer is
  unsafe. The exit of the process ends every session and transfer at once.
- NSClient cannot roll back a half-done change of its state after a panic.

## Session driver

NSClient MUST run one driver task per attached session. The task runs on the
runtime of the orchestrator. The task MUST use the completion records that
NSClient offered in the handshake of that session. The driver MUST refuse to
start with records of another session ID or record capacity. Dropping the handle of the task MUST NOT end the
task. The task ends only as [Session end](#session-end) describes.

The driver owns these parts of its session:

| Part | Role |
| --- | --- |
| `PeerRecords` | The NSClient role of the completion records |
| `SessionChannel` | The connected socket, read without waiting |
| `PeerLiveness` | The check of the liveness lock of the connector |
| Reply queue | The replies of the orchestrator for the session |
| Operation table | The map from operation ID to record index |
| Record tokens | One token per accepted record, kept by phase |

The driver MUST be the only owner of `PeerRecords` and of the record tokens.
Other tasks MUST NOT access the records of the session.

The driver consists of two parts. `SessionCore` is a state machine without
I/O. `SessionCore` calls the orchestrator through a port, `SessionPort`. The
session task owns `SessionCore` and performs all I/O. The task waits for these
events:

- The socket becomes readable.
- The notification eventfd of the records becomes readable.
- A reply of the orchestrator arrives.
- While a published buffer is pinned, the liveness timer fires.

The driver MUST NOT wait on the socket or on the records outside this event
loop. The driver MUST read the socket with a bounded message budget. The driver MUST
call `take_ready` with a bounded index budget. The driver MUST take again
before it waits on the eventfd, when `take_ready` reports more ready
records.

### Reply routing

`SessionReplies` implements `ConnectorPort`. `SessionReplies` holds a registry from the
session ID to the reply queue of the driver. The orchestrator takes
`SessionReplies` once, before any session exists.

The driver MUST register its queue when it starts. The driver MUST unregister
its queue when it ends. Other code MUST NOT register or unregister a queue. `SessionReplies` MUST drop a reply for a session that
is not registered, as the `ConnectorPort` contract allows. `SessionReplies` MUST
deliver a reply by a send that does not wait.

Rationale:

- The driver alone owns the records. Replies therefore reach it through a
  queue.
- An operation gets at most two replies, the last one `Completed`. Each
  operation with a reply to come holds a record, so the queue holds at most
  twice the record capacity of the session.

## Operation flow

The driver maps each operation ID to a record index. Replies name operations.
Records have indices. Each record goes through these steps:

1. NSClient receives a request item in a Requests message. The driver calls
   `PeerRecords::accept` for the item. The record becomes `Accepted`. The
   driver then starts the operation with `Orchestrator::put`,
   `Orchestrator::get`, `Orchestrator::size_query` or `Orchestrator::clear`.
   Put and Upsert both use `put`, with the matching `PutRequestKind`. A size
   query or a clear has no buffer: it skips steps 2 and 3.
2. The orchestrator replies `ToStore` or `FromStore` with a buffer grant. The
   driver calls `publish_buffer`. The record becomes `WaitingCopy`.
3. The connector copies and publishes CopyDone. The driver takes the ready
   record and polls its copy outcome. The outcome is `CopySucceeded` or
   `CopyNotSucceeded`. The driver passes the outcome to
   `Orchestrator::copy_done` as Success, Failed or NotStarted.
4. The orchestrator replies `Completed` with an outcome. The driver finishes
   the record by its phase. The operation is done.

The driver finishes a record by its phase as follows:

| Phase | Call |
| --- | --- |
| `Accepted` | `complete_without_buffer` with an `EarlyTerminal` |
| `Withheld` | `complete_without_buffer` with an `EarlyTerminal` |
| `CopySucceeded` | `complete` with a `StoreTerminal` |
| `CopyNotSucceeded` | `release` |
| `Abandoned` | None |

An operation can also be in a phase that only the driver tracks:

| Phase | Meaning |
| --- | --- |
| `Withheld` | The driver did not publish the buffer |
| `Abandoned` | The connector exited while the buffer was published |
| `Quarantined` | The connector broke the protocol on the record while the record was `WaitingCopy` |

The driver withholds a buffer when the socket ended or the records closed
before the buffer arrived. The driver also withholds a buffer when publication
failed before it wrote anything. The driver MUST call `copy_done` with
NotStarted when it withholds a buffer.

The driver MUST ignore a reply for an operation that it does not hold. The
exception is a buffer offer. The driver MUST call `copy_done` with NotStarted
for such a buffer and SHOULD log the event. The orchestrator does not send
such an offer.

Rationale:

- The orchestrator waits for a copy report before it releases the staging of
  a buffer.

The driver MUST NOT access the record of an `Abandoned` operation. The driver
MUST keep the buffer of a `Quarantined` operation pinned until exit proof, as
[Connector exit](#connector-exit) describes.

The driver MUST end a record at once with `complete_without_buffer` when the
orchestrator refuses the submission. Refusals are `SubmitError::Refused`, a
`NotAdmitted` error, and `Route(ShardStopped)`.

The driver MUST panic on a `Completed` reply for an operation that is in
`WaitingCopy` or `Quarantined`. The driver MUST panic on an outcome that the
mapping below does not allow for the phase and the kind of the record.

Rationale:

- Both cases break the contract of the orchestrator.

## Result mapping

### Submission refusals

The record is `Accepted`.

| Cause | Terminal |
| --- | --- |
| `RequestRefusal::KeyTooLong` | `ResolveRefusal(InvalidKey)` |
| `RequestRefusal::ManagerMessageTooLarge` (the key does not fit the Manager link) | `ResolveRefusal(InvalidKey)` |
| `RequestRefusal::NamespaceMismatch` | `ResolveRefusal(NamespaceMismatch)` |
| `RequestRefusal::UnsupportedDevice` | `ResolveRefusal(UnsupportedDevice)` |
| `RequestRefusal::UnsupportedCopySpec` | `ResolveRefusal(UnexpectedCopySpec)` |
| `RequestRefusal::EmptyValue` | `ResolveRefusal(InvalidValueSize)` |
| `RequestRefusal::EmptyDestination` | `ResolveRefusal(BufferTooSmall)` |
| `AdmissionError::Busy` | `ResolveRefusal(Busy)` |
| `AdmissionError::Closed` | `Cancelled` |
| Other `AdmissionError` | `ResolveRefusal(BackendFailure)` |
| `RouteError::ShardStopped` | `ResolveRefusal(BackendFailure)` |
| `RouteError::DuplicateOperation` | Protocol fault |

`AdmissionError::Closed` means nothing happened. The other `AdmissionError`
values are an unknown session, a duplicate session and too many sessions.

### Completed replies

The first column names the outcome of the `Completed` reply. The second
column gives the terminal when the record is `Accepted`. The third column
gives the terminal after a successful copy. A cell that names kinds applies
to those kinds only. A dash marks a combination that the orchestrator does
not produce.

| Outcome | Record `Accepted` | After a successful copy |
| --- | --- | --- |
| `Stored(slot)` | — | Put and Upsert: `Success` with the placement of `slot` |
| `Read(n)` | — | Get: `Success` with length `n` |
| `Size(n)` | SizeQuery: `Success` with length `n` | — |
| `Cleared` | Clear: `Success` | — |
| `PutRejected(KeyAlreadyBound)` | Put: `ResolveRefusal(KeyAlreadyBound)` | Put: `ResolveRefusal(KeyAlreadyBound)` |
| `PutRejected` with `RetainedGenerationLimit`, `InvalidValueSize`, `NoEligibleSegment`, `InsufficientCapacity` or `SessionExpired` | Put and Upsert: `ResolveRefusal` with the same detail | Put and Upsert: `ResolveRefusal` with the same detail |
| `PutRejected(MutationContention)` | Put and Upsert: `MutationContention` | Put and Upsert: `MutationContention` |
| `PutRejected(Internal)` | Put and Upsert: `ResolveRefusal(BackendFailure)` | Put and Upsert: `ResolveRefusal(BackendFailure)` |
| `GetRejected` with `MissingKey`, `StaleReference` or `SessionExpired` | Get: `ResolveRefusal` with the same detail | — |
| `GetRejected(Internal)` | Get: `ResolveRefusal(BackendFailure)` | — |
| `SizeQueryRejected` or `ClearRejected` with `MissingKey` or `SessionExpired` | SizeQuery or Clear: `ResolveRefusal` with the same detail | — |
| `SizeQueryRejected(Internal)` or `ClearRejected(Internal)` | SizeQuery or Clear: `ResolveRefusal(BackendFailure)` | — |
| `BufferTooSmall` | Get: `ResolveRefusal(BufferTooSmall)` | — |
| `ValueTooLarge` | Put, Upsert and Get: `ResolveRefusal(InvalidValueSize)` | — |
| `StagingExhausted` | Put, Upsert and Get: `ResolveRefusal(StagingExhausted)` | — |
| `TransferFailed(e)` | Get: `TransferFailed(e)` | Put and Upsert: `TransferFailed(e)` |
| `StalePlacement` | Get: `TransferFailed(StalePlacement)` | Put and Upsert: `TransferFailed(StalePlacement)` |
| `PeerMetadataUnavailable` | Get: `TransferFailed(PeerMetadataUnavailable)` | Put and Upsert: `TransferFailed(PeerMetadataUnavailable)` |
| `CommitRejected` with `StaleReference`, `BaseVersionMismatch` or `SessionExpired` | — | Put and Upsert: `CommitRejected` with the same detail |
| `CommitRejected(Internal)` | — | Put and Upsert: `CommitRejected(BackendFailure)` |
| `Cancelled` | Put and Upsert: `Cancelled` | Put and Upsert: `Cancelled` |
| `Aborted` | `Cancelled` | Put and Upsert: `Cancelled` |
| `CopyNotStarted` | Put, Upsert and Get: `Cancelled` | — |
| `ManagerSessionLost` | `ResolveRefusal(SessionExpired)` | Put and Upsert: `OutcomeUnknown` |

`CopyNotStarted` is the outcome of a `Withheld` operation. The operation
finishes as `Cancelled`.

The orchestrator publishes a proposed Local slot before the Manager answers
`StartPut`. `PutRejected` follows a successful copy into that slot when the
Manager rejects `StartPut`.

After a successful Get copy, the orchestrator MUST reply `Read(n)`. The value
`n` MUST equal the length of the published buffer. The orchestrator MUST do so
also after session teardown. The driver panics on any other outcome there.

Rationale:

- The records admit only `Success` with that length after a successful Get
  copy. The data already reached the connector.

After a failed or unstarted copy, the driver MUST call `release` for every
outcome. The connector supplies the status from its own copy outcome.

Rationale:

- The orchestrator ends a PUT whose copy did not start as `CopyNotStarted`,
  also after session teardown. A `Cancelled` terminal would tell the
  connector nothing more than `NotStarted`.

## Faults

The driver MUST treat each of these as a protocol fault:

- A `ChannelError` of the session channel. A message that fails
  `SessionMessage::check` is one.
- An error of `PeerRecords::accept`, such as a record in use or an index out
  of range.
- An item whose operation ID is not above the operation ID of every earlier
  item of the session. The driver MUST check this before it accepts the
  record of the item.
- `RouteError::DuplicateOperation`, which means the orchestrator still holds
  the operation ID.
- A record error while the driver publishes a buffer or finishes a record.
  The shared record state or the notification eventfd causes such an error.
- An error of `take_ready` other than EINTR.
- Any `PollError`.
- Detach while an operation is outstanding.

The driver MUST end the session after a protocol fault, as
[Session end](#session-end) describes.

The driver MUST panic when the records refuse a buffer grant or a terminal
of the orchestrator. Such an error breaks the contract of the orchestrator.

A refusal of the orchestrator is not a fault. The driver ends the record with a
terminal, as [Result mapping](#result-mapping) describes.

## Session end

A session has exactly one ending. The driver MUST call `close_session` at
most once per session. The driver ends when the orchestrator has sent a
`Completed` reply for every operation the driver submitted and no record token
remains.

### Detach

The connector sends Detach only after it retires every record. NSClient
therefore has nothing outstanding at Detach. The driver MUST call
`close_session`, unregister its queue and end.

### Socket end and protocol fault

The socket ends by EOF or by an error. The driver MUST call `close_session`
at once for a socket end and for a protocol fault. After a protocol fault,
the driver MUST shut down the socket in both directions at once.

The orchestrator aborts every operation that has not published a buffer. The
driver finishes each such record as `Cancelled` on the `Completed(Aborted)`
reply.

The driver MUST keep a published buffer pinned. The driver MUST keep the
record mapping and the notification eventfd. The driver MUST keep passing
CopyDone and NotStarted reports of the connector to `copy_done`. A surviving
connector reports the actual copy outcome after closure.

The driver MUST NOT publish a buffer that arrives after closure. The driver
MUST withhold the buffer, as [Operation flow](#operation-flow) describes. The
shard then releases the staging. The driver finishes the record when its
`Completed` reply arrives.

Rationale:

- The connector learns of the end of the session from EOF.

### Stop

NSClient MAY stop a session through the handle of its task. The driver MUST
then end the session as after a protocol fault: call `close_session` at once
and shut down the socket in both directions. Published buffers stay pinned,
as for a socket end.

Rationale:

- An aborted task could neither close the session nor release its pinned
  buffers. The handle therefore offers stop and no abort.

### Connector exit

A closed socket does not prove that the connector stopped accessing its
buffers. The connector holds its liveness lock until it exits.

The driver MUST check `PeerLiveness` while a published buffer is pinned. A
published buffer is pinned while its operation is `WaitingCopy` or
`Quarantined`. While the session is open, the driver MUST check once per
second. Once the session has ended, the driver MUST check for the first time
10 ms after the end. The driver MUST then double the interval after each
check, up to 1 s.

When the check reports Gone, the driver MUST take the ready records once
more first. The driver MUST pass every copy outcome they hold to
`copy_done`. If the session is still open, the driver MUST then end it as
after a protocol fault. The driver MUST then call `copy_done` with
`ConnectorExited` for each `WaitingCopy` or `Quarantined` operation. Each
such operation becomes `Abandoned`. The shards end those operations.

When the check reports `LivenessError::WrongLock`, the driver MUST keep the
buffers pinned and SHOULD log the event. A wrong lock is not proof of exit.

Rationale:

- A connector that closed its socket but still runs holds its lock. The
  buffers stay pinned until it exits.
- A copy of the socket descriptor can outlive the connector, for example in
  a child that `fork` created. The socket then does not end, and only the lock
  shows the exit.
- A copy report that the connector published just before it exited keeps
  its outcome.
- The [lifecycle design](nsconnector-lifecycle.md#session-failure-and-teardown)
  requires ended-access evidence before NSClient frees a published buffer.
  EOF is not such evidence.

### Records closed

The driver closes its records after any `take_ready` error other than EINTR
and after any `PollError`. The driver also closes them when the notification
eventfd fails. `PeerRecords` itself closes only after a
`PollError::PeerViolation` and after a `take_ready` error other than EINTR.
A local `PollError` leaves `PeerRecords` open.

The driver MUST NOT call `PeerRecords` after it closed its records. The driver
MUST NOT poll the notification eventfd after that. The driver drops request
items that arrive after that.

After the records close, the driver MUST withhold every buffer that the
orchestrator offers. On a `Completed` reply, the driver MUST forget the
operation without a record call. The record stays unfinished.

The driver can no longer read copy reports. A `WaitingCopy` or `Quarantined`
operation stays pinned until exit proof, as [Connector exit](#connector-exit)
describes.

Rationale:

- The session already has its fault. A further record call cannot help it.
- `PeerRecords` refuses calls after its own close.

### Failure of `open_session`

The driver calls `open_session` with the namespace and the limits of the
attachment. When `open_session` fails, the driver MUST end
at once and drop the socket. Failures are a duplicate session, too many
sessions and a closed orchestrator.

NSClient accepted no record, and nothing is pinned. The connector sees EOF.
The [listener](#decision-after-hello) keeps the too-many-sessions failure out
of this case.

## Open questions

- NSClient stops when the connection to the Manager ends after registration.
  NSClient could instead reconnect and rejoin within a deadline. Rejoining
  needs the Manager to keep the session of NSClient, which the Manager does
  not do yet.
- A connector can block the session task's worker thread, against the
  event loop rule of [Session driver](#session-driver). The two notification
  eventfds share their open file description, and so the `O_NONBLOCK` flag,
  between NSClient and the connector. A connector that clears the flag and
  fills the counter of the eventfd that wakes it blocks NSClient's next
  ring. A connector that also reads NSClient's eventfd can block the reset
  in `take_ready`. Each blocked session holds one worker of the runtime. Both
  cases need deliberate misuse; a connector that only clears the flag blocks
  nothing. Candidate fixes: pipes in place of the eventfds, since the two
  ends of a pipe have separate flags, or record calls outside the runtime's
  workers.
- `ManagerSessionLost` for a clear maps to `ResolveRefusal(SessionExpired)`,
  although a clear the Manager received may have taken effect. The records
  allow `OutcomeUnknown` for Put and Upsert only.
- After a successful Put or Upsert copy, `ManagerSessionLost` maps to
  `OutcomeUnknown` in every phase, because the orchestrator reports one
  outcome whether or not it sent a commit. The orchestrator could end the phases that
  sent no commit as `Aborted`. The driver would then report them as
  `Cancelled`.
