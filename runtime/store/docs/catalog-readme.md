# Manager Catalog

`ClientCatalog` is the Manager's in-memory registry for peers, segment
registrations, liveness, placement eligibility, and NSClient-owned capacity.
`ManagerService` owns it and coordinates it with `SlotTable` and
`GlobalAllocator`. The business adapter manages the RPC connection lifecycle.

RPC records are transient inputs. The catalog normalizes `SegmentInfo` and
`CapacityReport`; it does not retain either DTO.

## Stored state

- `ClientCatalog`: synchronized peer map and next nonzero `PeerId`.
- `PeerCatalogEntry`: membership, liveness, connection metadata, and segments.
- `SegmentRegistration`: immutable region, epoch, memory type, allocation
  authority, constraints, capacity, and transport metadata.
- `CatalogSegmentEntry`: segment membership plus authority-specific capacity.
- `SegmentCapacityState::NsClient`: sequenced total/free counts keyed by
  reported `slot_size` and the largest allocatable extent.
- `SegmentCapacityState::ManagerOwned`: no mirrored capacity;
  `GlobalAllocator` is authoritative.

## Manager flows

### Construction

`business::Manager::start` constructs the service and an empty catalog.
`ManagerService::new` accepts already-constructed components. The catalog
creates no allocator or slot state.

### Registration

1. Service validates the protocol and rejects Local segments.
2. It calls `register(&RegisterRequest)`.
3. The catalog validates segment IDs, constraints, reports, and class layouts.
   It preserves each unique reported `slot_size` as the shared class identity.
4. It inserts a `Registering`/`Live` `PeerCatalogEntry` and returns its
   `PeerId`; registering peers are excluded from placement.
5. Service creates the peer's SlotTable indexes and builds Global slot layouts
   within the configured per-peer slot limit. It installs the segment allocators,
   calls `activate_segment` for each segment, and returns the provisional ID.
6. After RPC writes the complete successful Register response, it reports
   `Registered` to the business adapter, which calls `activate_peer`.
7. Failed setup or an expired handshake rolls back the provisional
   registration, indexes, and allocators.

### Rejoin (planned)

`rejoin` is unimplemented. The planned flow requires an active,
non-dead peer and the exact registered segment set, stable fields, and epochs.
On success it will refresh connection metadata, placement eligibility, newer
Local reports, and liveness. Otherwise it will return segment-specific minimum
epochs through `ReRegistrationRequired`, or `NewRegistrationRequired` when the
peer is unknown or removed.

### Heartbeat and peer cleanup (planned)

`heartbeat`, `mark_reconnecting`, and `declare_dead` are unimplemented. Losing a
registered connection currently stops the Manager without reclaiming memory;
recovery requires restarting the deployment. The planned recovery flow is:

- `heartbeat` validates the complete `(SegmentId, PoolEpoch)` set for an
  already-live peer. A reconnecting peer must use `rejoin`.
- On disconnect, service calls `mark_reconnecting(peer_id, deadline)`.
- When the external timer expires, service calls `declare_dead(peer_id)`.
- Peer cleanup calls `begin_draining`, which excludes every active segment
  from placement. It cleans up `SlotTable` and allocator state, removes each
  segment, then removes the peer. `SlotTable::detach_peer` is unimplemented.
- Independent segment removal calls `begin_segment_draining`, drains that
  segment's external state, then calls `remove_segment` without draining the
  peer.

The catalog draining/removal helpers exist; the coordinated cleanup flow does
not.

### Capacity reports

Catalog registration can normalize initial reports for NSClient-owned
segments. Operational Local reports use
`apply_capacity_report(segment_ref, expected_epoch, report)`. These are
lower-level capabilities: the current service rejects Local registration and
does not apply operational reports. Rejoin reports are planned. Manager-owned
capacity comes only from `GlobalAllocator`.

The method ignores stale sequences, rejects changed layouts or invalid report
data, rejects reports from another pool epoch, and updates advisory free
capacity. Reports provide free-ratio policy inputs on each candidate, but never
gate candidacy or reserve capacity; the NSClient allocator remains
authoritative. A candidate's advisory capacity is the sum of the reported free
bytes over the segment's total capacity. The catalog bounds each size class's
total, and the sum of the free bytes, by the segment's capacity.

### Start PUT

1. Service obtains Global candidates through `eligible_global_segments` and
   orders them with `PlacementPolicy`.
2. For each candidate, `with_validated_global_placement` repeats
   active/live/authority/epoch checks and holds the catalog guard through
   admission and allocation.
3. `SlotTable::begin_put` checks the key and records `PendingMutation` with the
   requested value length.
4. `GlobalAllocator::allocate` selects the physical slot, which service
   installs in SlotTable as `Writing`.
5. Allocation or installation failure rolls back the mutation and any
   allocation. An unavailable or full candidate is skipped.

The allocator is authoritative; Global capacity is never debited in the
catalog. Global candidates currently carry no advisory capacity, so `FreeRatio`
does not rank them by allocator free space.

A Local slot proposal is checked with `with_validated_local_allocation`, which
admits it in SlotTable under the catalog guard. Local fallback on Global OOM is
planned; the catalog already provides `local_placement_candidates` for it.
Advisory reports must not gate candidacy, because the NSClient allocator is
authoritative and reports cannot prove that a future allocation will fail.

### PUT commit

Commit publishes through `SlotTable` and does not mutate the catalog.

### PUT abort or write failure

Abort uses `SlotTable::abort_put` and releases an allocation when safe: a
Global slot returns to its allocator, and a Local slot leaves Manager
bookkeeping for its writer to free. Independently of whether the aborted
Update's hidden allocation was Global, Local, or absent, if the Update held a
read fence on an old Local binding, `abort_put` clears an installed fence and
emits `ResolveReadFence(RestoreOld)` under the object-shard lock (or defers
`RestoreOld` to `ReadFenceInstalled` if the `Hold` fence is still installing).

Global WriteFailed validates the registered pool epoch and reporting writer,
then quarantines the exact unpublished slot before acknowledging it. AbortPut
cancels the mutation without reclaiming quarantined memory. Physical reclamation
and Local write failure handling remain open. Transfer failure details are not
stored in the catalog.

### GET and completion

GET does not reserve capacity. `SlotTable` resolves the binding and tracks
readers. Service may use `segment_metadata(peer_id, segment_id)` for immutable
epoch and transport information. Completion updates only reader/slot state.

### Size query

Size query reads `SlotTable`; it does not consult or mutate capacity state.

### CLEAR and invalidation

CLEAR and invalidation mutate `SlotTable`, `ClearHandler`, and allocator state.
The catalog supplies registration/transport information when needed but does
not directly increment free capacity. For planned Local integration, a later
owner report will update advisory capacity.

## Validation

Registration rejects duplicate segments/classes, zero report sequences,
invalid constraints/counts/capacities, and incorrect largest extents.

New reports must preserve class sizes and total counts and match the segment's
pool epoch. Duplicate or older reports are idempotent no-ops.

## Integration gaps

Local integration still needs a way to identify the segment covered by a
piggybacked `StartPutRequest.capacity_report`, which carries no `SegmentId`.

RPC validation, physical allocation, object/slot state, transport, timers, and
coordinated peer-death cleanup remain outside the catalog. Session rejoin and
RPC replay are planned separately.
