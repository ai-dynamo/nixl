# Allocation identity

A `SlotRef` identifies one reservation by `SegmentRef`, `PoolEpoch`, and
`AllocationSerial`. Global and Local allocations use the same reference on
Manager RPC and connector IPC, both at protocol version 2. The segment includes
the peer, segment ID, and allocation authority. A descriptor also carries the
offset and byte length. A Local placement proposal advertises the reserved
capacity, while a copy uses the value length.

Each segment owner issues serials under its allocator lock. Serials are 64-bit
and increase within the registered epoch. Releasing an unpublished reservation
leaves its serial spent. Issuing the last serial logs a warning, and subsequent
allocations skip the exhausted segment. Fixed-size and buddy allocators use
private tokens to release their own blocks. The tokens stay within the owner.

The Manager keys its records by `(SegmentRef, AllocationSerial)` and validates
the stored epoch. For Local allocations the owner looks up the segment and
validates the epoch before looking up the serial. The owner also validates the
peer and state before granting a read pin or accepting release authorization.

## Global reservations

`GlobalAllocator::reserve` returns a `GlobalReservation` with the identity,
geometry, and private release token. `release_reservation` consumes the handle.
It checks the epoch and serial before returning the range to the allocator and
returns the handle with the error if release fails. The Manager stores the
Global handle in a box so Local records in the shared table need only a
pointer-sized field.

Clear and Upsert can retire an allocation while readers still hold it. Once its
references drain, the Manager removes the live record and releases the range
under the object shard lock, which also guards the retention refund. If
physical release fails, the Manager keeps the handle and the allocator keeps
the bytes reserved. Any allocation that later reuses the range has a fresh
serial.

## Local reservations

The NSClient issues the serial when it reserves a range for a proposal. The
Manager checks the proposal against the registered segment's authority, epoch,
alignment, and bounds. The owner controls allocation and guarantees that live
ranges are disjoint. Reports for different serials can arrive in any order.

For a published allocation the Manager removes its record and refunds
retention when it authorizes release. The owner frees the range when it has
received authorization and its local readers have drained. The owner discards
the live record with the released range. On an unpublished attempt, the owner
can release after the outcome is settled and the copy no longer accesses the
range.

Local admission relies on the current transport sending each request once per
session and opening a fresh session after reconnect. Admission must gain
deduplication before the transport can replay Local proposals.

**[Planned]** The owner will report whether it accepted a release authorization.
The Manager will use that acknowledgement to settle retention. Accounting for
aborted, unpublished Local writes is part of the same follow-up.

## Staging grants

A staging grant owns the `SlotAllocation` returned by the common
`SegmentAllocator` interface. The allocator uses that token to return the
buffer. Completion follows the operation identity even when another operation
uses the same bytes.

On release, the pool visits waiters in queue order and grants each request
that fits. A smaller request, queued or newly arriving, can take space before
an earlier request that does not fit yet. A large waiter can reach its staging
deadline while smaller requests continue to be served.

## Quarantine

The Manager quarantines an uncertain Global write in its slot table and keeps
the original serial and reservation. The NSClient also keeps Local and staging
reservations that a transfer may still access. Those bytes remain unavailable
for reuse while quarantined.

## Pool epoch replacement

Fresh Manager registration issues a new peer ID. That gives each segment a new
`SegmentRef`, with its initial epoch. The Global allocator permits a retired
`SegmentRef` to register again only with a newer epoch. The slot table requires
the old epoch's records to drain before a replacement starts issuing serials
under the same segment reference. An old descriptor then fails the epoch
check even when the new reservation has the same serial and range.
After the catalog permanently removes a peer and its allocators have been
unregistered, the Manager discards that peer's retired epoch records. This
also applies to registration rollback.
