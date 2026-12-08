# Manager Global Slot Table

## Owned state

### `SlotTable`

`SlotTable` is the Manager's authority for object bindings, semantic slot
state, Global Segment slot generations, Manager-mediated reader references,
and peer cleanup indexes.

- `object_shards` contain published `ObjectBinding` records,
  `PendingMutation` records, and per-key retained-generation counts.
- `slot_shards` contain `SlotEntry` records keyed by stable `SlotId`.
- `peer_shards` contain `PeerIndexes` used to release a departed peer's
  readers and invalidate objects hosted by that peer.
- `retained_generation_limit` is one Manager configuration value enforced
  independently against each object's retained-generation count.

The shard vectors are immutable after construction.

ManagerService currently supports Global placement. SlotTable also contains
Local transition primitives described below; the Local service flows are not
integrated. Global write failures are quarantined; physical reclamation and peer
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
- `update_fence` records whether an old-Local fence install was queued or
  acknowledged.
- `value_length` retains the length validated at mutation admission; Commit
  does not supply or redefine it.

### `ResolvedSlot`

`ResolvedSlot` carries the physical allocation information needed when a slot
first enters SlotTable: `SegmentRef`, `PoolEpoch`, `SlotIndex`,
`SlotGeneration`, offset, and capacity. `begin_put_with_slot` consumes it for
allocate-first Local PUT, while `install_writing_slot` consumes it after
manager-mediated placement resolves an allocation.

Its caller constructs it from authoritative segment layout and allocation
information. `ResolvedSlot::slot_ref` derives the generation-fenced `SlotRef`
that SlotTable stores and returns. Commit does not reconstruct this data:
`commit_mutation` accepts the installed `SlotRef` and reads canonical geometry from
the matching `SlotEntry`.

### `SlotEntry` and `ManagerSlotState`

`SlotEntry` stores the current object, generation, segment, offset, capacity,
state, Manager reference count, and reserved last-access value for one
`SlotId`. The catalog remains the source of allocation authority;
`PendingMutation` and `ObjectBinding` cache it. Pool epoch remains a property of the
segment registration rather than being copied into every slot entry.

The normal state path is:

```text
Free -> Writing -> Readable -> Draining -> Free
            \-----------> Draining
                               \-------> Retired
```

- `Writing` is allocated but unpublished.
- `Readable` can be resolved by `acquire` and `size_query`.
- `Draining` cannot receive new readers but may retain existing references.
- `Free` has no live Manager occupancy.
- `Retired` is a Global Segment slot that cannot be reused because its
  generation was exhausted or its memory is quarantined.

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

`GlobalReleaseOutcome` tells the global release caller whether the
Manager-owned slot became reusable at `next_generation` or was permanently
retired. A reusable result also carries its canonical `SegmentId`;
ManagerService combines it with the slot owner when returning the physical slot
to `GlobalAllocator`.

`ReleaseAuthorization` identifies a Local slot whose Manager references have
drained. It carries no next generation because the NSClient advances
generation only when it physically frees the slot.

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
or `install_writing_slot`; it records `NsClient` authority directly.

If admission fails for the key, the Put is rejected; if it fails for the slot,
ManagerService places the value Global instead. Either way NSClient frees the
allocation. If admission succeeds but the copy later fails, the abort and
local-release flow retires the recorded occupancy.

An Upsert with a proposal is admitted first, like any Upsert. ManagerService
then installs the proposed slot with `install_writing_slot` (below) and falls
back to Global candidates if the slot is refused.

## Installing a global slot

After a global allocation is resolved, ManagerService calls:

```text
SlotTable::install_writing_slot(object_id, owner, resolved_slot)
```

The method validates the same PUT owner and reserved segment, activates the
matching `SlotEntry` as `Writing`, and stores the resulting `SlotRef` in
`PendingMutation`. It returns that canonical reference to ManagerService.

If installation fails, ManagerService releases the allocation and rolls back
PUT admission. Upsert may retain its admission to try another candidate.

## Installing a manager-authorized local fallback (planned service flow)

If no global destination fits, Manager may grant the requesting NSClient a
single-use local-placement permission. This manager-mediated operation already
has a slotless Put-mode `PendingMutation`. When NSClient reports its local allocation,
ManagerService resolves it into `ResolvedSlot` and calls:

```text
SlotTable::install_writing_slot(object_id, owner, resolved_slot)
```

`install_writing_slot` is therefore shared by global allocation and this
manager-authorized local fallback. `commit_mutation` requires the slot to have
already been installed.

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
candidate is installed directly with `install_writing_slot`; a failed
candidate leaves the branch in `AwaitingPlacement` for retry. For Update, the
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
before that acknowledgement returns `CommitOutcome::FencePending` without
changing the mutation or writer. Under the object shard, ordered slot shards,
and ordered peer binding indexes, a ready commit:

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
    publish_callback,
)
```

The Put branch:

1. validates the mutation identity and requires `PendingMutation` to contain that exact
   `SlotRef`;
2. validates the reference generation and reads segment identity, offset, and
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
release and Local release below). Fence restoration still needs service
integration.

## Global write failure

ManagerService validates the registered epoch, then `SlotTable::write_failed`
validates the exact destination and reporting writer's peer/session. The writer
must own either the pending mutation or a write cancelled by Clear. The
destination owner can be a different NSClient.

Under the object and slot locks, the slot is marked quarantined and moved to
`Draining`, and its allocator occupancy is quarantined. Only then is WriteFailed
acknowledged with SUCCESS. The writer guard and mutation remain until AbortPut
or cancellation acknowledgement; the failed value cannot be published. A failed
Upsert leaves its old binding unchanged unless Clear independently removes it.
A repeated report for a still-tracked writer is acknowledged without changing
capacity and logs at debug; a new quarantine logs the capacity loss at error.

Release processing removes mutation/retention bookkeeping and retires the
quarantined slot without advancing its generation or returning its physical
memory to the allocator. Quarantine state is bounded by the physical slot count.
If allocator quarantine fails, Manager stops and the slot stays protected.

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
2. validates the referenced slot's generation, object, and `Readable` state;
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
installed Update fence). Note that `ManagerService::register` still rejects
Local segments until Local registration is enabled; Local paths are currently
exercised by provisioning Local segments directly through `ClientCatalog` in
tests. It uses:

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
hidden writer is recorded in `cancelled_writes` exactly as for a Put, so a late
update commit or abort consumes it and removes the hidden writer guard. If the
base-binding step is rejected, for example because its owner is detached, the
cancellation is rolled back: the mutation and its writer are left as they were
and `clear` returns the error.

After an Update swap, publication work is already queued before CLEAR can take
the object lock, so CLEAR performs ordinary removal of the new binding.

Once a binding is removed, new GETs cannot find it. ManagerService passes the
returned slot and `release_ready` state to `ClearHandler`.

## Global release

Once a Global slot's Manager references drain, ManagerService calls:

```text
SlotTable::finalize_global_release(slot_ref)
```

The method validates that the exact slot is `Draining` with zero global
references. It removes retained-generation occupancy and either:

- advances the generation, changes the slot to `Free`, and returns
  `GlobalReleaseOutcome::Released`; or
- changes the slot to `Retired` and returns `GlobalReleaseOutcome::Retired`
  when it is quarantined or its generation cannot advance. Its generation and
  physical memory remain unchanged.

ManagerService combines `segment_id` from `Released` with the owner in
`slot_ref` when returning the Global Segment slot to its allocator.

## Local release

After global references and local invalidation have completed for a Local
Segment, or after its writer's mutation was cancelled, aborted, or rejected,
ManagerService calls:

```text
SlotTable::authorize_local_release(slot_ref)
```

This releases the completed occupancy from Manager retained-generation
accounting, changes the slot entry to `Free`, and returns
`ReleaseAuthorization`. It retains the pre-release generation so a delayed
duplicate allocation is rejected. It does not advance `slot_generation`.

For a drained binding, the authorization is sent to the owning NSClient. The
NSClient waits for its local references, physically frees the allocation, and
advances generation at that point. A Local writer whose mutation ended without
publishing frees its own slot on the answer it receives, so no authorization is
sent for it. A later Local PUT reports the client's current generation in a new
slot entry; allocation authority and generation validity are enforced by the
catalog and Local owner rather than duplicated in SlotTable.

## Global generation lookup

When ManagerService needs the authoritative generation for a concrete global
allocation, it calls:

```text
SlotTable::current_global_generation(slot_id)
```

The method returns the current generation, the initial generation for an
unseen slot, or an error when the slot is busy or retired.

The returned generation is used to construct `ResolvedSlot`.

There is no corresponding local-generation lookup: the allocating NSClient is
the authority for local physical reuse and reports the generation with its
allocation.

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

Catalog eligibility and segment removal are synchronized by the catalog, not
by SlotTable. ManagerService holds the validated catalog guard through Global
mutation admission, allocation, and SlotTable installation. SlotTable provides
the additional peer-detachment, generation, owner, and state checks needed to
reject a stale installation. ManagerService validates pool epoch against the
authoritative segment registration before calling SlotTable.
