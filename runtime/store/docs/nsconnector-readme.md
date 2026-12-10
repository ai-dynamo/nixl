# NSConnector design

NSConnector is the application-side owner of a local session with NSClient.
It submits key-value operations, copies application bytes into or out of shared
memory, and exposes the operation's terminal result through a handle. NSClient
owns allocation, object publication and retention of the buffers it exposes.

The connector MVP covers GENERAL-mode `put`, `get`, `upsert`, `size_query`,
`clear`, their batched forms, CPU DRAM, AUTO and CALLBACK copying, concurrent
operations and multiple connectors. Every internal operation is asynchronous and
returns a result handle. MVP synchronous wrappers wait on those handles for put,
get, upsert and size query; clear exposes asynchronous observation. This document
defines the implemented fixed-region model and its IPC contracts. The current
Rust batch API is listed in [batched operations](nsconnector-operations.md#batched-operations).
Language bindings and safe borrowed asynchronous adapters remain separate work.

Data-region backing, geometry and epoch stay fixed for the life of an attachment.
Live region refresh is outside this MVP; changing those resources requires a
fresh validated attachment.

## Reading guide

| Document | Focus |
| --- | --- |
| [Operations](nsconnector-operations.md) | Submission, handles, copying, operation flows, admission, FIFO dispatch and batching |
| [Session and resource lifecycles](nsconnector-lifecycle.md) | Attachment resources, fixed regions, shared records, teardown and safe reuse |

These documents define connector behavior and required peer guarantees. Exact
shared-memory layouts and socket message encodings belong to the separate IPC
specification.

## One progress owner per session

Each connector attachment owns two dedicated background OS threads:

- A coordinator/progress thread drives socket traffic, shared-memory records,
  operation state and session control through a plain event loop.
- One copy-worker thread runs application copy functions and callbacks, then
  reports when their actual memory access has ended.

Cloning a connector shares the same attachment and both threads. Creating another
connector creates an independent attachment with its own pair. Concurrent
operations are records managed by the coordinator; they do not each get a thread.
The copy worker executes one copy at a time per attachment, while several
operations can remain in flight.

The connector imposes no limit on the number of connections per process. A
configurable per-process attachment limit is a possible extension; cloned handles
share a connection and do not increase that count.

In this example, all three caller threads belong to application process A.
Threads 1 and 2 share connector X through cloned handles. Thread 3 uses a separately
created connector Y. Both connect to the same NSClient.

```text
Application process A                                NSClient process
+----------------------------------------------+     +----------------------------+
| Thread 1 -- submit --+                       |     |                            |
| Thread 2 -- submit --+--> Connector X        |---->| Session X                  |
|                          coordinator X       |  X  | completion mapping X       |
|                          copy worker X       |     |                            |
|                                              |     |                            |
| Thread 3 -- submit -----> Connector Y        |---->| Session Y                  |
|                          coordinator Y       |  Y  | completion mapping Y       |
|                          copy worker Y       |     |                            |
+----------------------------------------------+     | Local and Staging regions  |
                 X and Y are separate sockets        +----------------------------+
```

An application in another process can create its own connectors. NSClient listens
on one Unix socket path; each accepted connection has its own connected socket
and session identity. Several attachments may map the same Local and Staging
regions. Each attachment has its own completion mapping. Separate sessions do
not imply separate physical data pools. NSClient arbitrates allocations and
same-key mutations across sessions.

The coordinator owns session metadata, record allocation and operation progress.
It retains each operation's execution context independently of result observers.
The copy worker performs permitted copies outside the IPC event loop and reports
when actual memory access ends. Application threads submit and observe results;
they do not execute the operation's copies in the MVP policy.

## Components and transport boundary

| Component | Responsibility |
| --- | --- |
| Submission and synchronous wrapper | Submit through the common core; the wrapper waits for its terminal result while preserving caller borrows |
| Operation context | Retain request metadata, selected copy context and access obligations independently of observers |
| Result handle | Observe private completion state through blocking waits or Rust Future polling; dropping it does not cancel execution |
| Copy-execution component | One worker per attachment executes permitted copies outside the IPC loop and reports actual ended access |
| Session coordinator | Admit logical calls, allocate record indices, track item phases, dispatch requests in FIFO order, save terminal results privately and coordinate drain |
| Transport interface | Expose submissions, validated buffer publications, completion observations and session control to the coordinator |
| IPC transport | Own socket framing, FD exchange, region mappings, completion records and eventfd notifications |
| Logical-batch tracker | Preserve input indices, bounded microbatch progress and ordered per-item results |

The transport interface exposes operation requests, buffer publications,
completion observations and session control. The IPC transport owns socket framing
and shared-memory implementation details. Interface events contain identifiers
and validated metadata; application copy work uses the copy-execution component.
A future embedded transport must preserve the same publication, completion and
retention rules without requiring cross-process FD handling or address translation.

The progress thread waits for socket readiness, peer notifications and local
submission/copy-report wakeups. It maintains several pending operations, handles
partial frame reads and writes, and never waits for one complete operation before
servicing another. Socket, notification and queue work have bounded processing
budgets so one ready source cannot prevent completion progress. Copying runs
outside this event loop.

## Asynchronous operation core

Every internal call returns a result handle after local validation and admission.
Accepted work progresses independently of waiting or Future polling. Dropping a
result handle does not cancel execution. MVP synchronous wrappers submit through
the same core and wait; clear exposes asynchronous observation.

Readiness requires a selected terminal outcome and the end of all connector access
to application buffers and callbacks. Caller-owned storage remains valid until
that point. See [submission and observation](nsconnector-operations.md#submission-observation-and-readiness)
for result ownership, local rejection and lifetime rules.

## Communication and memory

| Path | Contents | Transport |
| --- | --- | --- |
| Requests and control | Attach setup, then connector-to-NSClient Requests and Detach | Length-delimited postcard frames on the connected Unix socket |
| Data | Value bytes copied between application memory and NSClient-owned storage | Separately mapped Local and Staging memfds |
| Operation records | Buffer references and readiness, copy progress/outcome and terminal status/result | A dedicated shared completion memfd per attachment |
| Notification | A hint to inspect shared records | Two directed eventfds, one for each endpoint |

Copy outcomes and terminal results use shared records, with eventfds as wakeup
hints. After attach, only the connector sends socket session frames: Requests
and final Detach. NSClient sends no session frames or detach acknowledgement.
Values use data-region mappings separate from the per-attachment completion table.
See [attachment setup and memory](nsconnector-lifecycle.md#attachment-setup-and-memory)
and [shared completion records](nsconnector-lifecycle.md#shared-completion-records)
for resource ownership and notification rules.

## Copy execution

AUTO uses a built-in CPU byte copy or a selected registered function; CALLBACK
uses the caller-supplied copy context. One dedicated worker serializes ready copies
per attachment while the coordinator continues IPC progress. Independent
attachments may copy concurrently.

See [copy selection and execution](nsconnector-operations.md#copy-selection-and-execution)
for callback compatibility, scoped permissions, failure and execution-policy rules.

## Operation behavior

The common operation core handles put, get, upsert, size query, clear and their
batched forms. Writes reject empty values locally. Batches retain ordered per-item
results while valid items progress independently; requests dispatch in FIFO call
order and ready copies have their own FIFO.

See [operation flows](nsconnector-operations.md#operation-flows) for the put sequence
diagram and each operation's success conditions, and
[admission, validation and dispatch](nsconnector-operations.md#admission-validation-and-dispatch)
for bounds, invalid items, duplicate keys and blocked-head behavior.

## Implemented test coverage

[Controlled connector tests](../crates/nsconnector/tests/batches.rs) use a separate
peer process over real Unix sockets, shared records and eventfds. They force exact
slice/operation identities, a blocked FIFO head, independent grant and terminal
ordering, late grants and shutdown tails. Process tests also retain the
failure/unwind and ended-access checks.

[Real binary tests](../crates/nsclient/tests/binary/batches.rs) run one NSClient
process with the real in-process Manager and NIXL self transfers. They cover all
five batch kinds, metadata and CLEAR effects, record reuse, binary bytes and
unchanged tails, mixed failures, partial GET, one copy-function snapshot across
slices, dropped observers and borrowed GET/shutdown lifetimes.
With NIXL available to the test environment, run from `runtime/store`:

```sh
NIXL_STORE_REQUIRE_NIXL=1 cargo test --locked -p nixl-store-nsclient --test binary -- --nocapture
```

The required-NIXL flag makes an unavailable NIXL setup fail instead of silently
skipping the real test. This topology does not cover cross-NSClient transfers or establish production
reclamation or performance guarantees.

## Boundaries for extension

Serial and concurrent operations use the same records, coordinator and ownership
model. Independent sessions share NSClient's arbitration without sharing counters,
queues or coordinator/copy-worker threads. The transport boundary permits an
embedded backend; copy adapters and bindings must retain caller-memory and
actual-outcome guarantees.

Live region refresh or backing replacement within an attachment, warm restart,
EAGER mode, pop, GPU copies, streaming and direct transfers from registered
application memory are extensions. Failure never resumes the same attachment or
replays an operation automatically.
