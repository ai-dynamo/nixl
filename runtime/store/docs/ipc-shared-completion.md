# Shared completion ABI v3

This Linux IPC module implements the records specified by
[NSConnector lifecycle](nsconnector-lifecycle.md#shared-completion-records).

## Shared completion file layout

Each attachment uses one shared completion memfd, an anonymous file in memory.
The file contains one 64-byte header, N completion records and two directed
notification areas. N is the number of records. The header starts at byte 0.

Supported host layout code 1 is 64-bit little-endian Linux with lock-free native
64-bit atomics (`target_has_atomic = "64"`). Reject other host layouts.
Non-atomic scalars use little-endian encoding; atomic words use that native layout.
There are no pointers, Rust enum layouts or variable-length fields in the file.

The creator writes the header before sharing the file. The header stays unchanged.
The socket receiver uses `recvmsg` with `MSG_CMSG_CLOEXEC`, as specified in
[Receiving a shared memfd](ipc-shared-memory.md#receiving-a-shared-memfd).
The receiver checks the file seals and exact size. It then compares all 64 header
bytes with the expected header for the supplied session ID and record capacity.

| File offset | Width | Value |
| --- | ---: | --- |
| 0 | 8 | ASCII `NSCOMP03` |
| 8 | 4 | ABI version 3 |
| 12 | 4 | Host layout 1 |
| 16 | 8 | Session ID |
| 24 | 4 | Nonzero record capacity N |
| 28 | 4 | Record stride 128 |
| 32 | 8 | Checked total file size |
| 40 | 8 | Record table offset 64 |
| 48 | 8 | Notifications directed to connector |
| 56 | 8 | Notifications directed to peer |

The table occupies N * 128 bytes. Each following directed notification area
contains ceil(N/64) record words, padded to 64 bytes, then ceil(N/4096) summary
words, padded to 64 bytes. Areas immediately follow one another. All words are
AtomicU64, initially zero. Area 0 notifies the connector and area 1 the peer;
each mapping's eventfds use the same order.
If A is the padded byte size of one directed area, the complete file size is
`64 + N*128 + 2*A`. For N=1, A=128 and the file size is 448 bytes. For N=65,
A=128 and the file size is 8640 bytes. A changes with bitmap capacity.
Both endpoints need ABI v3. Files with another ABI version are rejected;
an existing table cannot be reinterpreted or changed in place.
All size/offset calculations are checked and the file is sealed against resizing.
Completion mappings use MADV_DONTFORK.
`SealedMemfd::map` applies this rule to every mapping. The fresh memfd supplies
zero-filled records and notification words; creation writes only the header.
The record's zero representation is checked at compile time and in ABI tests.

## Completion record layout

The offsets below are relative to the start of one completion record.

| Offset | Width | Owner and contents |
| --- | ---: | --- |
| 0 | 8 | Shared atomic state, passed between owners |
| 8 | 8 | Reserved, zero |
| 16 | 8 | Connector copy outcome: u32 code, u32 detail |
| 24 | 40 | Peer immutable grant |
| 64 | 64 | Peer terminal result |

The record is aligned to 64 bytes and uses two cache lines. Grant and terminal
storage do not overlap. Every byte has a defined use or is reserved as zero.
This size does not imply a fixed number of cache misses per handoff; that
requires measurement.

A state word is `(operation << 3) | phase`. The operation ID is the record's
tag: the connector mints it in `prepare`, nonzero, at most 2^61-1, strictly
increasing across all indices of the attachment, and never wrapping. Phases are
Assigned=1, BufferReady=2, CopyDone=3, Completed=4. Assigned and CopyDone pass
the turn to NSClient. BufferReady and Completed pass it to the connector. Bit 0
of the phase therefore names the owner: set (odd phases) means NSClient owns the
turn, clear (even phases, including the unused initial 0) means the connector
does. New phases must keep this rule. Only the current owner writes record
fields. Zero means unused initial storage. Phase 0 with a nonzero operation and
phases 5..7 are invalid. An earlier operation's word is not a publication for a
new assignment. Assignment identity also includes session and index. Assigned is
ownership publication, not peer acceptance. There is no shared Copying or
Consumed state. Copying is a local worker step.

Exhausting the operation ID closes admission for
the whole `ConnectorRecords` view. Every later `prepare` returns `Exhausted`,
including attempts to use another index. Existing inspection, copy reports,
retirement and unpublished Prepared abandonment remain available. Admission closure
does not end a copy or release its buffer. New work requires a fresh attachment;
the endpoint finishes or tears down existing work under the lifetime rules below.

The grant contains u64 region/offset/logical length/epoch at offsets 0/8/16/24,
u32 direction at 32 (ToStore=1, FromStore=2), then four zero bytes.
Copy codes: Success=1/detail 0; Failed=2/details 1 NoCopyFnRegistered,
2 CallbackFailed, 3 UnsupportedDevice, 4 UnexpectedCopySpec; NotStarted=3/detail 0.

Terminal tags occupy eight bytes: u16 kind, u16 status, u32 detail.
Kinds: Put=1, Upsert=2, Get=3, SizeQuery=4, Clear=5.
Statuses: Success=1, ResolveRefusal=2, MutationContention=3, CopyFailed=4,
NotStarted=5, TransferFailed=6, CommitRejected=7, Cancelled=8, Released=9,
OutcomeUnknown=10.
Released is peer-only, with detail 0 and all-zero metadata. NSClient writes it
after a failed or unstarted copy; it never reaches the application.
Details: None=0, MissingKey=1, KeyAlreadyBound=2, InvalidValueSize=3,
InsufficientCapacity=4, SessionExpired=5, BufferTooSmall=6, CopyFunctionMissing=7,
CallbackFailed=8, UnsupportedDevice=9, UnexpectedCopySpec=10,
RemoteDisconnected=11, BackendFailure=12, CompletionLost=13, StaleReference=14,
NoEligibleSegment=15, RetainedGenerationLimit=16, StalePlacement=17,
PeerMetadataUnavailable=18, Busy=19, StagingExhausted=20,
BaseVersionMismatch=21, InvalidKey=22, NamespaceMismatch=23, Unsupported=24.
Existing codes keep their numbers. Unknown codes are faults.
Details form one code space shared by the per-status enums `RefusalDetail`,
`CopyDetail`, `TransferDetail` and `CommitDetail`; a status without a detail
requires detail 0.

The remaining 56 bytes contain seven u64 fields for successful put/upsert:
slot peer, allocation serial, pool epoch, reserved zero, segment, offset, logical length.
Segment bit 63 preserves Manager allocation authority; remaining bits are its ID.
Successful get/size query uses a u64 length followed by 48 zero bytes.
Clear and failures use all-zero metadata. Success requires detail None.
Session failure is a local result of the connector, never a peer terminal code.
An unknown store outcome that NSClient observes is the peer terminal OutcomeUnknown.

## Grant and result validation

Both grant publication and decoding reject zero length and overflow of
`offset + length`. NSClient also checks direction against the accepted operation.
The connector calls `BufferGrant::validate(kind, region)` before data access,
with the request's kind and the current mapped `IpcRegionInfo`. This checks the
direction, region ID, epoch and range against the region length. Clear and size
query cannot have grants. Shape checks in the codec do not replace this check:
the codec has no region table or request context. The caller also checks its
application buffer capacity, local region readiness and copy-start permission.

A successful GET terminal must contain the same length as its published grant.
Both NSClient publication and connector inspection check this. For a failed
inspection, the connector does not mark the terminal as observed for retirement.

`CompletionStatus` nests the details valid for each status, so an invalid
status/detail pair cannot be built. `CompletionStatus::from_wire` is the only
decoder of the (status, detail) tags and rejects pairs no status allows.
`CompletionResult::validate` checks the kind and metadata rules: all failed
results require metadata None, and successful metadata has the form specified
above. The encoder and decoder use both checks. Numeric enums and their `TryFrom`
decoders use one code declaration. The allowed combinations are:

| Status | Kind | Allowed detail |
| --- | --- | --- |
| Success | Any | None |
| ResolveRefusal | Get, SizeQuery, Clear | MissingKey |
| ResolveRefusal | Put | KeyAlreadyBound |
| ResolveRefusal | Put, Upsert | NoEligibleSegment, RetainedGenerationLimit |
| ResolveRefusal | Put, Upsert, Get | InvalidValueSize, InsufficientCapacity, StalePlacement, PeerMetadataUnavailable, StagingExhausted |
| ResolveRefusal | Get | BufferTooSmall, StaleReference |
| ResolveRefusal | Any | SessionExpired, BackendFailure, Busy |
| ResolveRefusal | Any | InvalidKey, NamespaceMismatch, Unsupported |
| ResolveRefusal | Put, Upsert, Get | UnsupportedDevice, UnexpectedCopySpec |
| MutationContention | Put, Upsert | None |
| CopyFailed | Put, Upsert, Get | CopyFunctionMissing, CallbackFailed, UnsupportedDevice, UnexpectedCopySpec |
| NotStarted | Put, Upsert, Get | None |
| TransferFailed | Put, Upsert, Get | RemoteDisconnected, BackendFailure, CompletionLost, StalePlacement, PeerMetadataUnavailable |
| CommitRejected | Put, Upsert | StaleReference, BaseVersionMismatch, SessionExpired, BackendFailure |
| Cancelled | Any | None |
| OutcomeUnknown | Put, Upsert | None |

## Terminal after the copy outcome

The copy outcome has one owner: the connector, which ran or excluded the copy.
NSClient never restates it. NSClient reports only the store side, and the
connector combines that with its own outcome into the delivered status.
`combine_terminal` is the only definition of this rule.

| Connector state | NSClient may write | Delivered status |
| --- | --- | --- |
| No copy phase (Completed after Assigned) | SizeQuery/Clear: Success. Any kind: ResolveRefusal, Cancelled. Put/Upsert: MutationContention. Get: TransferFailed | As written |
| Copy outcome Success | Success. Put/Upsert only: ResolveRefusal, MutationContention, TransferFailed, CommitRejected, Cancelled, OutcomeUnknown | As written |
| Copy outcome Failed(e) | Released | CopyFailed with the detail of `e` |
| Copy outcome NotStarted | Released, or Cancelled | NotStarted, or Cancelled |

Nothing else is legal. In particular:

- CopyFailed and NotStarted are never written by NSClient. Without a copy phase
  they would be false; after one they would duplicate the connector's outcome.
- Cancelled means nothing observable happened: early, after NotStarted, or after
  a successful Put/Upsert copy whose publication was cancelled. Never after a
  failed copy, which may have partly written a GET destination, or after a
  successful GET copy, which wrote it. There is no race with a late outcome:
  after BufferReady, NSClient cannot complete before it acquires CopyDone.
- ResolveRefusal, MutationContention, TransferFailed and CommitRejected cannot
  follow a failed copy: nothing was copied to store, transfer or commit. A Put
  or Upsert that publishes a proposed Local slot before admission can be
  refused at resolution after its copy succeeds; nothing was stored. A GET
  resolves and transfers before its copy, so its ResolveRefusal and
  TransferFailed are early terminals.
- OutcomeUnknown means NSClient cannot tell whether the store applied the
  mutation. A Manager session that ends while a commit is outstanding gives
  this result. OutcomeUnknown follows only a successful Put/Upsert copy. It
  does not claim a rollback.
- Before a copy, NSClient reports an unsupported device or copy mode as
  ResolveRefusal with UnsupportedDevice or UnexpectedCopySpec. The CopyFailed
  details with the same codes come only from the connector's copy.

The connector enforces the rule on every terminal it reads, because only it
knows what its copy did; a violation is `PollError::PeerViolation`. NSClient
applies the same function before publishing, so a faulty NSClient fails at the
source, but the connector does not rely on that. The NSClient API is typed by
phase: `complete_without_buffer` takes an `EarlyTerminal`, `complete` takes a
`StoreTerminal` after a successful copy, and a failed or unstarted copy can only
be ended with `release` or, if unstarted, `cancel_unstarted`.

`Cancelled` means the safely `Aborted` operation in the NSClient transfer design.
It is not proof inferred from socket loss. `Busy` in a record is an NSClient
refusal after dispatch. Connector admission can return local `Busy` before any
record is dispatched.

`api::Status::from(status)` is infallible, because every status is valid by type:

| Shared result | Caller status |
| --- | --- |
| Success | Completed |
| MutationContention | MutationContention |
| NotStarted | NotStarted |
| CommitRejected + SessionExpired | SessionExpired |
| Other CommitRejected | CommitRejected |
| Cancelled | Cancelled |
| CopyFailed + CopyFunctionMissing | NoCopyFnRegistered |
| CopyFailed + CallbackFailed | CopyFailed |
| CopyFailed + UnsupportedDevice / UnexpectedCopySpec | UnsupportedDevice / UnexpectedCopySpec |
| TransferFailed + StalePlacement / PeerMetadataUnavailable | StalePlacement / PeerMetadataUnavailable |
| Other valid TransferFailed | TransferFailed |
| ResolveRefusal + MissingKey | MissingKey |
| ResolveRefusal + KeyAlreadyBound | PutReject |
| ResolveRefusal + InvalidValueSize | ValueTooLarge |
| ResolveRefusal + InsufficientCapacity / NoEligibleSegment / RetainedGenerationLimit / StagingExhausted | InsufficientCapacity |
| ResolveRefusal + SessionExpired | SessionExpired |
| ResolveRefusal + BufferTooSmall | BufferTooSmall |
| ResolveRefusal + StaleReference / StalePlacement | StalePlacement |
| ResolveRefusal + PeerMetadataUnavailable | PeerMetadataUnavailable |
| ResolveRefusal + Busy | Busy |
| ResolveRefusal + BackendFailure | BackendFailure |
| ResolveRefusal + InvalidKey | InvalidKey |
| ResolveRefusal + NamespaceMismatch | NamespaceMismatch |
| ResolveRefusal + Unsupported | Unsupported |
| ResolveRefusal + UnsupportedDevice / UnexpectedCopySpec | UnsupportedDevice / UnexpectedCopySpec |
| OutcomeUnknown | OutcomeUnknown |

The owned `CompletionResult` retains the exact detail when a caller status groups
several details. `StalePlacementFallback` remains a separate caller status for
successful fallback; a stale-placement failure does not map to it.

`HeaderMismatch` identifies a header that differs from the negotiated values.
`LayoutNotSupported` identifies invalid capacity, size arithmetic or host layout.
`IndexOutOfRange` and `RecordInUse` identify distinct preparation errors.
`AssignmentMismatch` identifies stale or mismatched identities.

## Publication and lifetime contract

Mapping constructors are unsafe: every alias, including fd writes and other
processes, must follow this protocol. Each constructor fixes its mapping's role:
`create` returns the NSClient role and `map_received` the connector role. Map a
received file once, so each role has exactly one serialized writer globally. A
dropped role cannot be reopened; mappings expose no payload references. Mutable
role methods scope all record access and return owned snapshots. Do not use or
drop inherited mappings/roles after fork.

`prepare(index, kind)` reserves local credit, mints the next operation ID and
resets the copy outcome. Minting inside the serialized role keeps IDs increasing
without a caller-side lock. It returns a Prepared token without publishing the
new assignment; the request carries its `assignment()`. The old Completed word
can remain until the next dispatch. `dispatch` consumes Prepared and
release-publishes Assigned before the first socket write. Peer accept reads no
payload: it rejects an operation ID outside 1..=2^61-1, which could alias another
word once shifted, then requires the acquired state word to equal the request's
Assigned word. A stale request never matches it.

Each payload precedes its release publication. Readers acquire a matching tag
before reading payload. Local tokens are private, non-Clone and non-Copy, and
each step consumes its input. The endpoint also checks local mapping identity,
assignment, request kind and phase. A rejected transition returns its input token
and copy report, when present. Dropping a token does not return credit.
Every token must end in retire or abandon; otherwise the attachment must be torn
down. `#[must_use]` does not catch a drop after binding, such as `let _` or an
early `?`.

Polls classify failures. Local misuse, such as a token of another endpoint or in
the wrong phase, returns the token in `PollError::Local`. A fault in
peer-published state (unexpected phase or tag, invalid encoding, kind or GET
length mismatch) is `PollError::PeerViolation`. Those bytes are immutable, so a
retry cannot succeed: the normal role closes and the token becomes
`Quarantined`. Normal calls then fail with `AttachmentClosed`. A quarantined token
exposes only its assignment, for attachment teardown. Closing the role is local
and does not notify the other side: on `PeerViolation`, the caller must start
attachment teardown (close the session/socket).

`prepare` and `dispatch` also check the state word of a record the connector
owns but has not published: free (zero) or Completed by an older operation. No
local token can change it, so any other word was written by the peer. They
return `PeerOutOfTurn` and close the role the same way.

The connector calls `ConnectorRecords::begin_cleanup` when starting attachment
teardown after a record, notification or socket fault. This transition is local
and irreversible. It disables `prepare`, `dispatch`, `queue_copy` and bitmap
reads. It permits direct `poll`/`poll_assigned`/`poll_done`, `finish_unstarted`,
`finish_copy` and `retire` on already tracked valid tokens, even if normal access
was closed by another record. Every mapping, assignment, local phase, acquired
tag and terminal-combination check still applies. Another corrupt token is
quarantined without blocking cleanup of the remaining tokens. The damaged token
itself cannot be read or retired through this API. No new wire phase is added.

This mode supports failure teardown of the whole attachment. It does not
recover the attachment or drive its outstanding operations to normal completion.
Before calling `begin_cleanup`, the caller stops admission and closes the socket.
It inspects known tokens to preserve valid `Completed` results, including those
without notification hints. It selects failure for the remaining operations
instead of waiting for new grants or peer terminal results. A quarantined token
stays unusable; it is not the only operation affected by attachment failure.

The caller must separately exclude queued copies through `CopyCancel`. A copy
that already won start permission must finish its actual memory access before
its caller buffers, mappings or attachment liveness can be released.
`begin_cleanup` itself neither cancels these permissions nor proves ended access.
Cleanup waits for that ended-access evidence, not for normal operation completion.

Cleanup can still publish truthful outcomes for old copies and retire valid
completed records; it is not strictly read-only. A successful old copy report
does not replace an operation failure already selected during teardown.
An already-dispatched mutation may have taken effect before failure; teardown
does not guarantee rollback. Cleanup never reopens admission or permits reuse
of the failed attachment. Normal requested shutdown can drain dispatched work;
this failure-cleanup mode is not that normal drain.

The normal handoff is Assigned -> BufferReady -> CopyDone -> Completed. An early
refusal, clear or size query can go from Assigned directly to Completed without
a grant. The terminal must follow the copy outcome; see "Terminal after the copy
outcome". After BufferReady, NSClient cannot complete until it acquires CopyDone.
There is one shared state word and no shared transition CAS: one serialized
owner checks the turn, writes its fields and passes the turn with a release store.

The connector's `poll_assigned` returns Waiting, Ready or Completed.
Ready owns a snapshot of the grant bytes. `queue_copy` validates grant shape,
operation direction, current region/epoch/range and application capacity before
making one worker item. The caller also checks request-specific logical length
and local region readiness, and retains actual data mappings and buffer holds.
A bad but safely correlated grant leaves Ready available for proven NotStarted;
its reference is not used to access data. The application then sees NotStarted, the
same as a cancellation, so `queue_copy` logs the rejected grant as a warning to
keep the NSClient fault visible.

Worker start and cancellation race on a private gate word, preallocated per record
index as `operation << 2 | decision`; a copy allocates nothing. Every gate CAS
includes the operation tag, so a stale handle cannot act on a reused index. The
worker alone tries Idle -> Started immediately before actual data access. The coordinator
tries Idle -> Excluded; success proves that no worker started or can start.
Exactly one succeeds. Exclusion can occur before BufferReady, but its report stays
private until the connector owns that turn. An early Completed needs no copy report.
After work is queued, exclusion still prevents its later start.

A Started worker calls unsafe `finish` only after all actual access ends, including
asynchronous access. Its opaque report holds Success or a specific copy error.
It cannot report NotStarted. The coordinator checks the report's gate and
assignment identity before publishing CopyDone. A report is not proof that arbitrary external
code has stopped: truthful ended-access reporting remains a caller obligation.
The worker has no shared-record writer role. A timeout or socket loss cannot
retract an acquired copy permission.

Grant, copy outcome and terminal remain immutable after their respective
publications until retirement. Completed is NSClient's final shared-record access;
later cleanup uses private snapshots. The connector saves a validated terminal,
ends old access and consumes Completed to retire once. Only then can it reserve
the index again. Out-of-turn reads are limited to tracked assignments and fields
whose publication was acquired. Reading a tag twice cannot protect a
non-atomic payload during concurrent reuse. Notifications remain hints.

Safe `abandon(Prepared)` returns unpublished credit once and does not roll back
the operation ID. No worker item exists before BufferReady. After dispatch, no token can
be abandoned, including after a failed or partial socket write. A send failure
after dispatch means session loss: NSClient may already hold the turn, so retain
the record for closing-attachment cleanup and never reuse it within the session.
Socket EOF, a deadline and an empty eventfd are not ended-access evidence.
Process-exit proof and concrete teardown remain caller responsibilities.

## Directed notifications

Each mapping owns its eventfds in [to connector, to peer] order. `create` makes
them with the table; NSClient sends the table fd and `eventfds()` to the
connector, and `map_received` validates them before mapping the table. Each
role reads only its own direction, so one mapping has exactly one reader per
eventfd. BufferReady and Completed automatically notify the connector; CopyDone
(including NotStarted) automatically notifies the peer. There is no public
table-only publication path.

Publication order is payload/state release, record-bit fetch_or Release,
summary-bit fetch_or Release, then an eventfd increment only if that summary bit
was clear. A set bit means an earlier publication already rang and the reader
has not claimed that group yet; a batch in one group costs one increment. After
a failed increment the writer increments on every publication until one
succeeds. The failure is already fatal (`PublicationError::After`), so this only
affects publications made during teardown: each still tries to wake the other
role and reports its own failure. Taking ready work first reads/resets the
eventfd, then swaps summary and selected record words to zero with Acquire. No
record payload is scanned to discover ordinary work.

Each role parks its waiting tokens in an `Outstanding` slab with one slot per
record index: `ConnectorWaiting` (Assigned or CopyDone) for the connector,
WaitingCopy for NSClient. For each ready index, `take` removes the token and the
role polls it; the connector's `poll` accepts either waiting token. Only a
Waiting reply returns the same token, which is parked again. Every other reply
has consumed it into the next phase, and a fault quarantines it. A wakeup can
arrive before its token is parked, after dispatch or after a publication that
notified the other role. `take` then records the miss, and the next `park` on
that index returns the token for an immediate poll. A stale hint costs at most
one extra poll.

A private VecDeque preallocated for N indices retains claims beyond the caller's
budget. Each claim starts with an empty queue and takes each bitmap word once,
so its indices are unique and bounded by table capacity. Queue insertion and
removal take constant time without growing the allocation. `take_ready` appends
at most the budget to a caller-owned Vec, which can be reused across wakeups.
Drain this queue before resetting wakeups or claiming fresh bits, so reused low
indices cannot starve older pending work. Unclaimed new signals remain readable.
A zero budget retains all claims. Service private pending work before sleeping;
an empty eventfd does not mean that this queue is empty. `take_ready` returns
`Taken::More` while claimed indices remain queued and `Taken::Drained` once
sleeping is safe. Reset and claims are serialized by the receiving role
(connector or NSClient).

Descriptors must be distinct nonblocking, CLOEXEC, non-semaphore eventfds.
NONBLOCK, CLOEXEC and read/write access checks are mandatory. Counter identity
and semaphore mode checks use Linux /proc/self/fdinfo on a best-effort basis:
unreadable metadata or absent fields do not prevent attachment. Present invalid
fields, enabled semaphore mode and equal known counter identities are rejected.
These checks detect mistakes between cooperative peers; the caller must supply
valid, distinct non-semaphore eventfds even when metadata cannot verify them. An
undetected shared counter can lose wakeups and stall operations; semaphore mode
can leave extra wakeups after the bitmap work is taken. Both endpoints share
each eventfd's file status flags, so a peer can clear O_NONBLOCK after
validation. The reader therefore resets its eventfd only after a zero-timeout
poll reports it readable. Only the reader reads its eventfd, so the counter
stays nonzero until the read, and the read cannot block. A peer that also reads
the reader's eventfd can still make the reset block; that is outside the
cooperative-peer model. EINTR is never retried. An EAGAIN increment means the
saturated counter is already readable. Other failures are fatal to the attachment. A `take_ready` error,
including a bitmap bit past capacity, closes the role like a peer violation: a
failed claim may already have dropped indices, so the caller must start
attachment teardown. The exception is EINTR, which comes from the reset before
any claim and leaves the role open for a retry.

Publishing methods return `PublicationError::Before(TransitionError { error,
input })` if validation failed before the shared state changed. The old token
and any copy report remain available. If the shared state changed and
notification then failed, they return `PublicationError::After { error,
published }`. For BufferReady, `published` is the new WaitingCopy token. For
CopyDone, it is the new CopyDone token. For Completed, it is `()`: NSClient has
finished its final record access and has no token to retry. These states can
already be read by the other endpoint. Do not roll back or repeat the
publication. `After` is fatal to the attachment, but the role stays open so that
cleanup can poll: start attachment teardown, and retain returned tokens only for
direct polling during cleanup. Teardown must directly inspect its tracked
assignments to preserve terminals published before a missing bitmap or eventfd
update. This module does not implement that endpoint.
