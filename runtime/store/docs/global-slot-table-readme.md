# Manager Global Slot Table

## Owned state

### `SlotTable`

`SlotTable` is the Manager's authority for object bindings, semantic slot
state, reservation lookup, Manager-mediated reader references,
and peer cleanup indexes.

- `object_shards` contain published `ObjectBinding` records,
  `PendingMutation` records, and per-key retained-generation counts.
- `slot_shards` key Global and Local records by segment and allocation serial.
  Each lookup validates the registered pool epoch stored with the record.
- `peer_shards` contain `PeerIndexes` used to release a departed peer's
  readers and invalidate objects hosted by that peer.
- `retained_generation_limit` is one Manager configuration value enforced
  independently against each object's retained-generation count.

The shard vectors are immutable after construction.

ManagerService supports Global and Local placement (Local slot proposals,
read-fence coordination, and Local release authorization). Global write
failures are quarantined; physical reclamation, Local write failure, and peer
cleanup remain open.

### Retained-generation accounting

`retained_generation_limit` is configured once for the Manager, but each key
has an independent count. Admission reserves one retained generation for the
key. A generation remains counted while its occupancy is pending, current, or
draining. Global occupancy is removed when SlotTable finalizes release, before
the slot is returned to the allocator. Local occupancy is removed when Manager
authorizes release, after which NSClient independently waits for local readers
before making the storage reusable.

If CLEAR cancels a mutation before any slot is installed, SlotTable releases
the retained-generation charge and mutation ownership immediately because
there is no physical occupancy. Installed writers move to `cancelled_writes`
until the exact owner acknowledges them through commit or abort.

### `MutationId`

`MutationId` identifies one PUT or upsert operation. It contains the requesting
`PeerId`, its `RpcSessionId`, and the originating request sequence.

Mutation records are always looked up by object key first and then checked
against `MutationId`. An identity is never used as a cross-shard lookup key.

### `PendingMutation`

`PendingMutation` is stored from admission until commit, abort, or CLEAR
transfers an installed writer to cancellation bookkeeping.

- `id` fences every transition to one RPC operation.
- `request_kind` distinguishes PUT from upsert.
- `resolved_mode` fixes an upsert as Put or Update at admission.
- `base_version` is the old `SlotRef` captured for Update.
- `stage` is `AwaitingPlacement`, `AwaitingAllocation`, or `Writing`.
- `update_fence_required` records whether an Update must install and hold a
  Local read fence on the old binding before committing.
- `commit_parked` records whether a client `Commit` is parked awaiting that
  read fence; while set, duplicate external `Commit` and `AbortPut` requests
  are rejected so the parked request remains the sole owner.
- `value_length` retains the length validated at mutation admission; Commit
  does not supply or redefine it.

### `ResolvedSlot`

`ResolvedSlot` carries the exact allocation reference, offset, and capacity. `begin_put_with_slot` and
`install_local_writing_slot` use it for Local proposals. For Global placement,
`install_global_reservation` derives it from the allocator's reservation and
keeps the reservation handle in the Global record. Commit checks the
installed reference and reads the matching record.

### `SlotEntry` and `ManagerSlotState`

The slot entry stores the object, epoch, geometry, reference count, and
backing, which determines the allocation authority. The key holds the segment
and serial. The stored epoch validates the segment incarnation, and the state
determines which operations are allowed.

- `Writing` is allocated and unpublished.
- `Readable` can be resolved by `acquire` and `size_query`.
- `Draining` retains existing references while the binding closes to new readers.
- Global release removes a drained record. A quarantined Global record
  becomes `Retired` and keeps its reservation.
- Local release removes the drained record when it issues authorization.

### `ObjectBinding` and `OpaqueMetadata`

`ObjectBinding` is inserted by `commit_mutation` and removed by CLEAR or peer
cleanup. It stores the exact slot, published value length, optional metadata,
and whether a Local CLEAR is waiting for a read-fence acknowledgement.

### `PeerIndexes`

`PeerIndexes` contains:

- active reads initiated by the peer, keyed by `AcquireSeqNum`;
- object bindings physically hosted by the peer;
- an irreversible `detached` fence.

`acquire` adds reader records, `complete` removes them, commit adds hosted
bindings, and CLEAR removes bindings. The planned `detach_peer` implementation
will drain both indexes.

### Result records

`acquire` returns the shared `SlotBufferRef` RPC type.

`CommitOutcome::Committed` is returned after successful publication.
ManagerService uses its canonical slot reference and value length for the
commit response and local publication instruction. `CommitOutcome::Cancelled`
returns the exact slot whose cancelled writer guard was removed; ManagerService
continues release processing for that slot and returns
`CommitResponse::Cancelled`.

`UpsertAdmission` returns the fixed mode, base, whether the old Local binding
required a fence, and replay status plus the installed buffer when an
in-progress retry reached `Writing`.
`CommitOutcome::UpdateCommitted` carries the committed slot and length;
`CommitAction::UpdateVisibility` carries ordered publication/drain work.
Cancellation/base mismatch carries the releasable hidden slot.

Commit callbacks use the shared `LocalPublish` RPC type and pass the draining
`SlotRef` directly.

`ClearOutcome` reports a cancelled reservation, an invalidated binding, or
`FenceRequired` for a Local binding awaiting fence acknowledgement.
`UpdateCancelled` reports both a cancelled hidden update and its independently
invalidated or fenced visible base.

`GlobalReleaseOutcome` reports either a successful release or a retired
quarantined record. A failed physical release returns an error and
ManagerService retains the reservation handle.

`ReleaseAuthorization` identifies a Local slot whose Manager references have
drained. It carries the exact reservation reference that the owner can release.

`PeerCleanup`, `LostBinding`, `CleanupFailure`, and `CleanupTarget` define the
planned `detach_peer` result: changes made and exact records that could not be
reconciled. A lost binding identifies memory hosted by the dead peer; it is not
an ordinary draining slot.

## Manager startup

ManagerService constructs SlotTable with:

```text
SlotTable::new(
    object_shards,
    slot_shards,
    peer_shards,
    retained_generation_limit,
)
```

`new` rejects zero shard counts and a zero retained-generation limit, then
creates empty object, slot, and peer shards. No slots are inserted until a PUT
supplies a concrete allocation.

## Peer registration

After a peer is provisionally accepted, ManagerService calls:

```text
SlotTable::register_peer(peer_id)
```

This creates the peer indexes required by later PUT, GET, CLEAR, and cleanup
calls. Registration of a live peer may be idempotent, but a detached peer
cannot be reactivated.

If a later registration step fails, ManagerService calls:

```text
SlotTable::abort_registration(peer_id)
```

This method removes the provisional peer indexes. It is only valid
before the peer has acquired readers or hosted bindings.

Heartbeat and transport-resume handling are planned separately.

## Manager-mediated Start PUT

After selecting a destination segment, ManagerService creates a `MutationId` and
calls:

```text
SlotTable::begin_put(object_id, owner, segment_ref, value_length)
```

`begin_put` checks that the writer and segment owner are registered and not
detached. It rejects a key that already has a binding or ongoing PUT, then
inserts a Put-mode `PendingMutation` without making the object readable. Allocation authority
is encoded by the selected segment; SlotTable has no catalog.

Physical allocation follows admission. Allocation or installation failure
rolls back the pending mutation and any allocation.

## Delegated Local PUT

NSClient allocates from its own pool before contacting Manager and starts the
local copy. Its request carries the slot as a Local slot proposal.
ManagerService checks the proposal against the writer's segment registration
under the catalog guard, constructs `ResolvedSlot`, and calls:

```text
SlotTable::begin_put_with_slot(object_id, owner, resolved_slot, value_length)
```

This atomically admits the key, activates the supplied occupancy as `Writing`,
and records its `SlotRef` in `PendingMutation`. This path does not call `begin_put`
or `install_local_writing_slot`. It records `NsClient` authority directly.

If admission fails for the key, the Put is rejected; if it fails for the slot,
ManagerService places the value Global instead. Either way NSClient frees the
allocation. If admission succeeds but the copy later fails, the abort and
local-release flow retires the recorded occupancy.

An Upsert with a proposal is admitted first, like any Upsert. ManagerService
then installs the proposed slot with `install_local_writing_slot` and falls
back to Global candidates if the slot is refused.

## Installing a global slot

After reserving a Global allocation, ManagerService calls:

```text
SlotTable::install_global_reservation(object_id, owner, reservation)
```

The method validates the same PUT owner and reserved segment, activates the
matching `SlotEntry` as `Writing`, and stores the resulting `SlotRef` in
`PendingMutation`. It returns the resolved slot to ManagerService.

If installation fails, the slot table returns the reservation to ManagerService
for release. ManagerService rolls back PUT admission. Upsert may retain its
admission to try another candidate.

## Installing a manager-authorized local fallback (planned service flow)

If no global destination fits, Manager may grant the requesting NSClient a
single-use local-placement permission. This manager-mediated operation already
has a slotless Put-mode `PendingMutation`. When NSClient reports its local allocation,
ManagerService resolves it into `ResolvedSlot` and calls:

```text
SlotTable::install_local_writing_slot(object_id, owner, resolved_slot)
```

`install_local_writing_slot` accepts only `NsClient`-owned slots.
`commit_mutation` requires the slot to have already been installed.

## Start UPSERT

`begin_upsert(object_id, mutation_id, value_length, fence_callback)` observes
the key once under its object-shard lock:

- an absent key resolves to `ResolvedMode::Put`;
- a readable key resolves to `ResolvedMode::Update` and captures its current
  `SlotRef` as `base_version`;
- another pending mutation or clearing binding returns `MutationContention`;
- while `PendingMutation` exists, the same identity replays its stored
  resolution, original value length, and installed buffer when available.

After terminal mutation state is removed, response replay will belong to the
planned RPC/session layer rather than SlotTable. This includes slotless
mutations cancelled by CLEAR: that layer must treat their `MutationId` as
terminal rather than submitting them again. RPC replay is not implemented.

Admission reserves the incoming retained generation. Each catalog-validated
candidate is installed with `install_global_reservation` for Global or
`install_local_writing_slot` for Local. A failed candidate leaves the branch in
`AwaitingPlacement` for retry. For Update, the
new slot stays hidden in `Writing` while GET sees the old binding.

For a Local old binding, `begin_upsert` invokes `fence_callback` with
`InstallReadFence` while the object lock is held, on the first admission only;
a replay does not invoke it again. Callbacks invoked under the object-shard
lock must only enqueue outbound messages or acquire leaf locks (such as
`ClearHandler`'s state mutex, which follows the `object_shard -> ClearHandler`
lock order): they must never block, perform network I/O, wait for a peer, or
re-enter `SlotTable`. Because `InstallReadFence`
and any subsequent `RestoreOld` (on abort, base mismatch, or post-abort fence
install) are both emitted under the object lock, a resolution never precedes its
install and never races a later `InstallReadFence` on the per-peer outbound
FIFO. Commit requires the exact acknowledgement via `acknowledge_read_fence`.
`UpsertAdmission::fence_required` reports that the Update's old Local binding
required a fence, including after it has been acknowledged; it does not report
that an acknowledgement is still outstanding.

## Commit UPSERT Update

The Update branch of `commit_mutation` requires the admitted mutation, hidden writing slot, exact
`base_version`, and any Local fence acknowledgement. A valid commit received
before that acknowledgement invokes `CommitAction::FencePending` under the
object-shard lock (so the caller parks the request before any concurrent
fence ack, fence failure, or Clear can run) and returns
`CommitOutcome::FencePending` without changing the writer. When
`acknowledge_read_fence` or `fail_read_fence` later finishes the fence, or when
`Clear` cancels the pending Update (taking over the installing `Hold` fence so
`Clear` waits for its installation and resolution while the parked `Commit`
resumes immediately with `CommitResponse::Cancelled`), `ManagerService` pops
the parked commit and resumes it through `commit_mutation` with
`CommitSource::Parked`. If `fail_read_fence` hits a live
Update, it removes `PendingMutation` immediately and retains any slotted writer
in `cancelled_writes` so the parked or late commit returns
`CommitOutcome::FenceFailed`. Under
the object shard, ordered slot shards, and ordered peer binding indexes, a
ready commit:

1. requires the published binding still to equal `base_version`;
2. changes the new slot from `Writing` to `Readable`;
3. atomically replaces the object binding and reverse peer binding;
4. changes the old slot from `Readable` to `Draining`, preserving its readers;
5. queues new-Local publication and old-generation drain work; and
6. removes the pending mutation.

It performs no I/O: an infallible callback queues work while the object lock is
still held, and delivery happens later. Base mismatch drains the hidden
generation without restoring a removed old binding, emitting
`CommitAction::RestoreOldFence` under the object lock when an installed Local
read fence must be restored.

## Commit PUT

ManagerService passes the `SlotRef` returned when the allocation was installed:

```text
SlotTable::commit_mutation(
    object_id,
    mutation_id,
    slot_ref,
    None,
    metadata,
    CommitSource::Request,
    publish_callback,
)
```

The Put branch:

1. validates the mutation identity and requires `PendingMutation` to contain that exact
   `SlotRef`;
2. validates the reference epoch and reads segment identity, offset, and
   capacity from the canonical `SlotEntry`;
3. requires the entry to be the reservation's `Writing` slot and validates the
   retained `StartPut` length against its capacity plus the Commit metadata;
4. changes the slot from `Writing` to `Readable`;
5. removes `PendingMutation`;
6. inserts `ObjectBinding`;
7. adds the object to the physical slot owner's binding index;
8. for an NSClient-allocated slot, invokes the nonblocking callback with
   `LocalPublish` while the object-shard lock remains held;
9. returns `CommitOutcome::Committed`.

Commit and CLEAR are serialized through the object shard. A commit whose
reservation is missing returns `PutNotFound`.
The callback queues publication before a subsequent CLEAR can acquire the
object lock and queue invalidation.

When CLEAR wins against an installed writer, SlotTable moves the writer to
`Draining`, removes the `PendingMutation`, and records the writer in
`cancelled_writes`, keyed by the exact `SlotRef` and `MutationId`. The key is
immediately available to new mutations. A later commit or abort from that exact
`MutationId` and slot consumes the entry and drops the writer reference. A
commit returns `CommitOutcome::Cancelled { releasable_slot }`; an abort returns
`release_ready: true`. ManagerService must continue release processing for the
exact slot. `commit_mutation` checks `cancelled_writes` before validating the
commit payload shape, so a malformed late commit still consumes the entry
instead of pinning the writer reference.

## Abort PUT

ManagerService uses `abort_put` for explicit aborts:

```text
SlotTable::abort_put(object_id, owner, slot_ref, restore_callback)
```

The method verifies the exact `MutationId` and optional installed `SlotRef`,
removes `PendingMutation`, and returns `ClearOutcome::ReservationCancelled`.
Aborting an Update instead returns `ClearOutcome::UpdateAborted`, invoking
`restore_callback` under the object lock when an installed old Local fence must
be restored (or deferring `RestoreOld` until `acknowledge_read_fence` if
`InstallReadFence` is still in flight).

- If no concrete slot had been installed, `slot_ref` is absent and retained
  admission accounting is released immediately.
- If a concrete slot existed, it moves to `Draining` and `release_ready`
  reports whether SlotTable reference accounting allows release processing.

ManagerService uses these results to start release processing (see Global
release and Local release below) and emits `ResolveReadFence(RestoreOld)` when
aborting an Update whose Local read fence was already installed (or marks an
in-flight fence to restore on install).

## Global write failure

ManagerService validates the registered epoch, then `SlotTable::write_failed`
validates the exact destination and reporting writer's peer/session. The writer
must own either the pending mutation or a write cancelled by Clear. The
destination owner can be a different NSClient.

Under the object and slot locks, the slot is marked quarantined and moved to
`Draining`. The slot table keeps the reservation handle, so its bytes
remain allocated. WriteFailed returns SUCCESS after this transition. The
writer guard and mutation remain until AbortPut or cancellation
acknowledgement. The failed value cannot be published. A failed Upsert leaves
its old binding unchanged unless Clear independently removes it.

When the writer guard drains, release processing removes the retention
charge and retires the slot while keeping the record and its reservation.
Quarantine state is bounded by the number of physical slots.

Quarantine is permanent for now. TCP closure, an acknowledgement, and endpoint
fencing do not prove a late transfer has stopped. Physical reclamation requires
transfer-safety tracking; Local write failure and session recovery remain open.

## Start GET

ManagerService handles a Manager-mediated GET by calling:

```text
SlotTable::acquire(object_id, reader_peer, acquire_seq, destination_capacity)
```

`acquire`:

1. finds the published `ObjectBinding`;
2. validates the referenced slot's epoch, object, and `Readable` state;
3. checks the value length against `destination_capacity` under the same locks;
4. records `(reader_peer, acquire_seq) -> slot_ref`;
5. increments `global_ref_count` exactly once;
6. returns `SlotBufferRef`.

An insufficient capacity returns `BufferTooSmall` with the required value length,
without recording an acquisition or incrementing references. It needs no completion.
Zero capacity is valid and rejects every nonempty value.

Repeating the same acquisition identity for the same slot is idempotent.
Reusing it for a different slot returns `AcquireSequenceConflict`.

GETs resolved entirely through an NSClient's local fast path do not call this
method.

## GET completion

When Manager receives a completion for a Manager-mediated GET, it calls:

```text
SlotTable::complete(reader_peer, acquire_seq)
```

`complete` removes the exact active-reader record and decrements the matching
slot's global reference count once.

It returns `Some(slot_ref)` only if that slot is already `Draining` and the
removed reader was its last global reference. ManagerService passes that slot
to the pending release workflow. Otherwise it returns `None`.

## Size query

ManagerService handles a size query (`handle_size_query`) by calling:

```text
SlotTable::size_query(object_id)
```

The method returns the published value length after validating that its slot
is still `Readable`. It does not acquire a reader reference.

`NotReadable` (no binding, or a slot that is not `Readable`) is reported to the
client as `SizeQueryRpcError::MissingKey`; every other error is reported as
`Internal`. The result is not atomic with a later GET, which validates against
the length of the generation it acquires.

## CLEAR

SlotTable supports CLEAR for both placement types, and ManagerService wires
both Global and Local Clear handlers (including takeover of an in-flight or
installed Update fence). It uses:

```text
SlotTable::clear(object_id, clear_owner, action_callback)
```

Published bindings follow one of two paths:

- A Global binding is removed immediately and returns
  `ClearOutcome::BindingInvalidated`.
- A Local binding gets a Clear fence that also removes the owner's entry for
  the key, emits `ClearAction::InstallFence` under lock, and returns
  `ClearOutcome::FenceRequired`. When the owner acknowledges the fence,
  `acknowledge_read_fence` removes the binding under the same object lock and
  moves the slot to `Draining`.
- If an Update's `Hold` fence is already active on the Local binding, Clear
  takes it over instead of installing a second fence:
  - When the Update fence is still `Installing`, Clear emits
    `ClearAction::TakeOverFence` and waits for `ReadFenceInstalled` before
    removing the binding and emitting `ResolveReadFence(RemoveOld)`.
  - When the Update fence is already `Installed`, Clear removes the binding
    immediately under the object-shard lock via `ClearAction::Drain` without
    waiting for a new `ReadFenceInstalled`, and emits
    `ResolveReadFence(RemoveOld)`.
  - In both takeover paths, the Clear requester is answered with `Completed`
    only after `ReadFenceResolved`.

Both removal paths invoke their callback with the draining `SlotRef` and the
`FenceOwner` to resolve with `RemoveOld` (and `ClearAction::Drain` also passes
the slot's `AllocationAuthority`). That owner is `None` unless the clear
took over an Update fence, whose owner still holds its entry. A repeated clear
while the fence is pending returns `AlreadyClearing`. If the acknowledged
binding cannot be removed, for example because its owner was detached, the ack
clears the fence, leaves the binding in place, and asks the caller to fail the
clear, so its requester is always answered.

For an ongoing Put-mode mutation, `clear` moves any installed writer to
`Draining` and returns `ClearOutcome::ReservationCancelled`. Installed writer
identity remains in `cancelled_writes` until exact late commit/abort
acknowledgement; slotless cancellation releases its charge and key ownership
immediately.

For a pre-swap Update, `clear` cancels the hidden generation and also
processes the still-visible base binding in one operation. It returns
`ClearOutcome::UpdateCancelled` with both the hidden mutation disposition and
either immediate Global invalidation or a required Local fence. An installed
hidden writer is recorded in `cancelled_writes` exactly as for a Put: for an
unparked writer, an exact late update commit or abort consumes it and removes
the hidden writer guard. If `clear` cancels a parked Commit, external Commit
and AbortPut requests are rejected even after the resumer pops the request from
`ParkedCommits`; only `CommitSource::Parked` can consume that record. If the
base-binding step is rejected, for example because its owner is detached, the
cancellation is rolled back: the mutation and its writer are left as they were
and `clear` returns the error.

After an Update swap, publication work is already queued before CLEAR can take
the object lock, so CLEAR performs ordinary removal of the new binding.

Once a binding is removed, new GETs cannot find it. ManagerService passes the
returned slot and `release_ready` state to `ClearHandler`.

## Global release

Once a Global slot's Manager references drain, ManagerService calls
`SlotTable::finalize_global_release` with the exact slot reference and a
callback that consumes the reservation. The slot table validates that the
record is `Draining` with zero references. For a reusable slot it removes
the serial-keyed record before the callback returns the bytes
to the allocator. The retention refund is serialized with release under
the object shard lock. If physical release fails, ManagerService keeps the
handle and the allocator keeps the bytes unavailable.

Quarantined slots become `Retired` and retain their exact reservation.

## Local release

After global references and local invalidation have completed for a Local
Segment, or after its writer's mutation was cancelled, aborted, or rejected,
ManagerService calls:

```text
SlotTable::authorize_local_release(slot_ref)
```

This removes the record from the slot table, refunds its retention charge, and
returns `ReleaseAuthorization`. For a drained binding, the owning NSClient
waits for its local references before releasing the range. An unpublished
Local writer frees its range once it receives a terminal outcome and the copy
has stopped. Any later allocation of those bytes receives a new serial.

The Manager can discard a Local record because the NSClient transport does
not replay the admission on the same session or after reconnect.

## Wire slot references

For either authority, a `SlotRef` identifies a reservation by segment, epoch,
and allocation serial. The Manager derives the lookup key from the segment
and serial and validates the epoch against the record.

## Peer cleanup (planned)

`detach_peer` is unimplemented. Losing a registered connection currently stops
the Manager without reclaiming memory. Planned peer cleanup will call:

```text
SlotTable::detach_peer(peer_id)
```

The planned method first sets the peer's detached fence, then:

1. removes that peer's active-reader records and decrements their exact slots;
2. removes bindings physically hosted by that peer and reports them as
   `LostBinding`, removing or retiring their unreachable slot records rather
   than moving them through ordinary `Draining`;
3. aborts pending mutations requested by or placed on that peer;
4. records healthy slots that became release-ready because a reader held by
   the dead peer was removed;
5. returns all successful changes and precise failures in `PeerCleanup`.

ManagerService will consume the result to continue release processing for
surviving segments. Cleanup must not authorize release or await completion for
memory hosted by the dead peer. A nonempty failure list must keep cleanup
incomplete so it can be retried.

## Error use

`SlotTableError` remains internal to Manager. ManagerService maps each error to
the operation's stable RPC status; callers must not depend on the diagnostic
text.

- `InvalidShardCount` and `InvalidRetainedGenerationLimit` are produced by
  `new`.
- `UnknownPeer` and `PeerDetached` guard peer-owned operations.
- `KeyAlreadyBound`, `MutationContention`, `RetainedGenerationLimit`,
  `PutNotFound`, `MutationIdMismatch`, `InvalidMutationMode`, and
  `SlotAlreadyAssigned` guard mutation admission.
- `BaseVersionMismatch` guards Update swap.
- `SlotUnavailable`, `StaleReference`, `SegmentMismatch`, and
  `InvalidSlotLayout` guard slot installation and transitions.
- `ValueTooLarge` and `MetadataTooLarge` are commit validation errors.
- `NotReadable`, `AcquireSequenceConflict`, and `CounterExhausted` guard GET
  and reader-reference processing.
- `AlreadyClearing` and `FenceNotHeld` guard Local CLEAR fencing.

An error must not leave only one side of an object/slot, reader/count, or
binding/peer-index relationship updated.

## SlotTable synchronization boundary

SlotTable methods synchronize their own object, slot, and peer indexes. When a
method touches multiple indexes, the intended lock order is:

```text
object shard -> slot shard(s) by shard index -> peer reader or binding indexes
```

An Update whose old and new slots hash to the same slot shard locks that shard
once. Otherwise it locks the lower shard index first. Old and new peer binding
indexes are locked by `PeerId`, or once when both slots have the same owner.

The planned `detach_peer` must set `PeerIndexes.detached` before draining
records. Operations that add a reader or binding recheck this fence while
holding the corresponding peer index lock.

The Put branch of `commit_mutation`, `clear`, and `acknowledge_read_fence` invoke infallible,
nonblocking callbacks with `LocalPublish` or the draining `SlotRef` while the
object shard remains locked. Callbacks only collect or enqueue work; network
I/O must happen outside the lock.

The Update branch invokes the same callback boundary after atomically updating
object, slot, and peer indexes and releasing slot and peer locks, but before
releasing the object lock.

Global release drops the slot shard before calling the allocator and keeps the
object shard locked through the retention refund. The acquisition order on a
failed release is object shard → allocator segment → failed-release mutex.
The allocator releases its locks before the failed-release mutex is acquired.
Drop allocator and failed-release guards before entering the slot table, and
drop the failed-release guard before calling the allocator.

Catalog eligibility and segment removal are synchronized by the catalog, not
by SlotTable. ManagerService holds the validated catalog guard through Global
mutation admission, allocation, and SlotTable installation. SlotTable provides
the additional peer-detachment, identity, owner, and state checks needed to
reject a stale installation. ManagerService validates pool epoch against the
authoritative segment registration before calling SlotTable.
