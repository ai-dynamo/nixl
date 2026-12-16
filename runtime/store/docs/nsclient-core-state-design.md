# NSClient Core State Design

## Purpose

Define the minimum state and ownership model needed for an NSClient to own
fixed registered memory for staging and its segments and report usable segments
to the Manager, and the concurrency contract that state offers to the NSClient
runtime.

## Scope

This document covers:

- sidecar deployment;
- fixed-size CPU DRAM regions, each a separate allocation;
- one required staging region;
- zero or more regions exposed as Manager-visible segments, one per segment;
- one NIXL agent per NSClient;
- one independent NIXL registration and `PoolEpoch` per region;
- registration information sufficient for the MVP DRAM deployment;
- construction of the existing `RegisterRequest` and `SegmentInfo` records; and
- which Core state runtime tasks share after startup, and how it is
  synchronized.

Runtime startup creates, registers and allocates both Local and Global
segments. Local capacity reporting below describes the planned Local
extension; until it exists, Core does not advertise Local segments (see
"Manager reporting").

GENERAL is a placement mode, not a registration variant; its allocation-order
rules do not change the registration information constructed here.

It does not cover configuration-file parsing or format, region resize, HBM or
storage tiers, embedded deployment, peer connection management, transfer
execution, re-registration while the process is running, or the runtime task
structure itself (key-shard routing, Manager and connector I/O tasks, and the
NIXL owner's execution policy).

## Terms and relationships

The implementation uses the terms already present in the system design:

- A **region** is one standalone allocation of registered memory. It is the
  allocation, addressing, NIXL-registration, and epoch boundary. Regions never
  share memory with each other.
- A **segment** adds Manager-visible placement and persistent object-slot
  semantics to exactly one region.
- The staging area is a region but is not a segment. Its allocations are
  transient handles rather than key-addressable slots.

The cardinality is:

```text
SegmentId -> exactly one RegionId
RegionId  -> zero or one SegmentId
```

A segment does not span multiple regions, and a region does not contain
multiple segments. Each configured segment carries its own region and staging
carries one more, so every region is either staging or belongs to exactly one
segment.

Multiple NSClient-authority segments are permitted in configuration. The current
`StartPutRequest` has one optional `CapacityReport` without a `SegmentId`, so it
cannot identify which Local segment a piggybacked report describes. The planned
Local extension needs a map from `SegmentId` to `CapacityReport`, with at most
one report per segment. This requires changes to the shared types and wire
protocol before enabling Local capacity-report piggybacking. Registration-time
reports already identify their segments.

## Component ownership

The Core composes concrete components. A region is generic only over its
backing memory, any `NixlDescriptor`: staging and local segments use
`SharedMemory`, a sealed `memfd` mapping that connectors can also map, and
global segments use `PrivateMemory`, a page-aligned anonymous mapping.

```text
NsClientCore
  |- NixlAgent
  |- staging: Region<SharedMemory>
  |- segments: Map<SegmentId, Segment>
  |- staging_allocator: RegionAllocator
  `- local_slots: LocalSlots
```

The following Rust-like declarations describe ownership, not a required exact
API:

```rust
struct NsClientCore {
    config: NsClientConfig,
    staging: Region<SharedMemory>,
    // Local segments use SharedMemory; global segments use PrivateMemory.
    segments: HashMap<SegmentId, Segment<impl NixlDescriptor>>,
    // The staging region's slot allocator. Shared by runtime tasks; see
    // "Concurrency and runtime ownership".
    staging_allocator: RegionAllocator,
    // Each NSClient-authority segment's allocator and slot records. Every
    // Local allocation goes through them.
    local_slots: LocalSlots,
    nixl_agent: NixlAgent,
}

struct NsClientConfig {
    staging_region: RegionConfig,
    segments: HashMap<SegmentId, SegmentConfig>,
    segment_registration_failure_policy: SegmentRegistrationFailurePolicy,
    allocator: AllocatorConfig, // Buddy { staging_buffers } or SizeClasses { staging_classes, client_slot_layout }
}

enum SegmentRegistrationFailurePolicy {
    ContinueWithoutFailedSegments,
    FailStartup,
}

struct RegionConfig {
    id: RegionId,
    length: u64,
}

struct SegmentConfig {
    // Encodes the allocation authority, which selects whether the NSClient
    // has local allocation state or the Manager does.
    id: SegmentId,
    region: RegionConfig,
    allocation_constraints: AllocationConstraints,
    total_capacity_bytes: u64,
}

struct Region<D: NixlDescriptor> {
    config: RegionConfig,
    pool_epoch: PoolEpoch,
    // Owns the backing memory together with its registration.
    memory: RegisteredMemory<D>,
}

struct RegisteredMemory<D: NixlDescriptor> {
    descriptor: D,
    handle: nixl_sys::RegistrationHandle,
    metadata: NixlRegionMetadata,
}

struct Segment<D: NixlDescriptor> {
    config: SegmentConfig,
    region: Region<D>,
}

struct RegionAllocator {
    region_id: RegionId,
    // Internally synchronized; allocate, release, and snapshot take &self.
    arena: Mutex<SlotArena>,
}

struct LocalSlots {
    // In ascending segment ID order.
    segments: Vec<LocalSegmentSlots>,
}

struct LocalSegmentSlots {
    segment_id: SegmentId,
    pool_epoch: PoolEpoch,
    // One mutex per segment guards both the allocator and the slot records, so
    // a state change and its allocation change are atomic.
    state: Mutex<LocalSegmentState>,
}

struct LocalSegmentState {
    allocator: LocalSegmentAllocator,
    slots: HashMap<SlotIndex, SlotRecord>,
}

struct SlotRecord {
    state: SlotState, // FREE, PROPOSED, BOUND, ORPHANED or QUARANTINED
    generation: SlotGeneration,
}

struct NixlAgent {
    // The concrete NIXL agent. It registers and deregisters memory and runs
    // transfers, but does not own the registered regions.
    agent: nixl_sys::Agent,
}
```

The configuration types and the live types are intentionally separate:

- `RegionConfig` and `SegmentConfig` describe memory and Manager-facing
  placement. They are validated before anything is allocated or registered.
- `Region` owns one allocation's backing memory and its transport-specific
  runtime state.
- `Segment` pairs a segment's configuration with the region that holds its
  memory.
- `NixlAgent` registers and deregisters regions; Core owns them.

`SegmentRecord`, `PoolRegion`, and `RegionLayout` are not introduced.

`NsClientRuntime` is the startup composition. It retains the agent and regions
while runtime components use shared handles, as described in
"Concurrency and runtime ownership".

The Manager-connection composition layer owns `RegisterResponse` handling and
the `PeerId` and `RpcSessionId` minted by a successful registration. It binds
those identities to the completed Core snapshot for subsequent RPC use; they
are not `NsClientCore` state. Core never fabricates a peer identity. It admits
and validates Local `SlotIndex` ranges before a peer exists, then hands off only
the initial registration snapshot. Re-registration and its
runtime state transitions remain outside Core's scope.

Allocation ownership is authority-dependent. The staging region and every
`NsClient`-authority segment have NSClient-owned allocation state. A
`Manager`-authority (global) segment has Manager-owned allocation state; Core
does not create a local slot allocator or free-capacity state for it. Core still
owns and registers that segment's physical region, and advertises its static
placement information, including total capacity and allocation constraints, to
the Manager.

Slot identity is peer-wide: `SlotId` combines the Manager-minted `PeerId` with a
`SlotIndex` and has no segment component. The Manager assigns Global slots below
`SlotIndex::FIRST_LOCAL`; Core accepts Local ranges only at or above that boundary
and checks that they are pairwise disjoint. Staging allocations are transient,
have no peer slot identity, and may use indices on either side of the boundary.
Core validates that each Local segment's class indices lie within its assigned
range and its class byte extents lie within its actual region.

`RegisterRequest` does not carry slot layouts. The Manager builds Global slot
classes from the advertised total capacity and allocation constraints, within
the first `total_capacity_bytes` of the region, and assigns peer-wide indices
across Global segments. Core accepts no caller-supplied Global layouts.

`NsClientConfig` is the typed runtime configuration contract accepted by Core,
supplying behavior choices, staging geometry, and segment metadata. Its
`AllocatorConfig` picks the allocator of staging and the Local segments: buddy
blocks, with Local slots numbered from `SlotIndex::FIRST_LOCAL` in segment ID
order, or size classes with an explicit layout. With size classes its
`ClientSlotLayout` maps every configured Local segment to its assigned range and
classes; a Global-only configuration uses `ClientSlotLayout::default()`. Segment
constraints, capacity, and region identity are validated for both authorities.
The configuration contract is independent of its source. The binary's
[settings layer](nsclient-core-readme.md#startup) constructs this Rust value
from a TOML file, command-line overrides, and built-in defaults.

## Region addressing

Each region is its own allocation with its own mapping. A staging or
local-segment region is backed by a sealed `memfd`: the NSClient maps it and
passes its file descriptor to each attached NSConnector, which maps it too,
possibly at a different virtual address. Raw virtual addresses therefore never
cross IPC boundaries. Global-segment regions are not mapped by connectors.

A slot or staging allocation offset is relative to the start of its region. A
process derives a local pointer as:

```text
local region base + allocation offset
```

The region, rather than callers, performs this resolution with checked
arithmetic and bounds validation. NIXL registers each region using its local
base address and length, so every region has an independent registration
handle and epoch. For remote NIXL transfers, the Manager registration describes
each segment's region by its NSClient-local base address, device, memory type,
and agent name; this is NIXL addressing between peers, not IPC.

The epoch also fences staging across processes even though staging is never
advertised to the Manager. A published staging buffer handle names
`(region_id, offset, length, pool_epoch)`. Before resolving that handle to its
own local pointer, an NSConnector validates the region, bounds, access
direction, and epoch. A stale handle therefore cannot resolve into a later
registration of the same region. This is why `PoolEpoch` belongs to every
`Region`, including staging, rather than to a Manager-visible segment.

A shared region's `memfd` is sealed against shrinking and growing, so no process
holding its descriptor can resize it and make another process's mapping fault.
A `memfd` name is only a debugging label; connectors receive the descriptors
themselves over their Unix socket.

Resizing a region would replace its allocation and is deferred.

## Construction and registration lifecycle

Startup proceeds in this order:

1. Validate the complete configuration. Nothing is allocated or registered
   before it is admitted.
2. Create the single NIXL agent.
3. For staging and then each segment, create the region's backing memory and
   register it with the agent. Each successful registration yields a `Region`
   that retains the backing memory, the concrete registration handle, and the
   serialized per-region NIXL metadata. Each segment is built from its
   configuration and its region.
4. Construct the allocation state of staging and each NSClient-authority
   region. Local allocation state is not accessible until its region has a live
   registration.
5. Read the agent-wide NIXL metadata. It holds only the agent's connection
   information, not its registered memory, so a remote peer can address a
   region only through that region's own metadata. Staging's metadata is never
   shared, so staging stays unreachable by remote peers.
6. Build the Manager registration snapshot using only segments whose regions
   have live NIXL registrations.
7. Hand the completed snapshot to the Manager-connection composition layer.

The handoff is the boundary of this design. Manager RPC exchange and every
`RegisterResponse` outcome (`Registered`, `ReRegisterPool`, or `Rejected`) are
owned by that layer and are outside this snapshot-construction scope.

NIXL registration must precede Manager advertisement. A segment is never
reported before the epoch and transport metadata identifying its live
registration exist.

Each `Region` owns its backing memory together with its registration handle.
A `Region` is built only from a successful registration. Orderly teardown must
stop runtime accesses, deregister the handle while the region still owns the
memory, then release the memory. Deregistration takes `&mut` and is idempotent.
`Drop` attempts deregistration as a best-effort fallback. If it fails, it logs
the error, but Rust still releases the backing descriptor. Failed-deregistration
and partial-registration cleanup need stronger lifetime guarantees; the current
implementation does not guarantee registered memory is retained on every error
path. A registration handle keeps its NIXL agent alive, so a region may outlive
the `NixlAgent` value.

## Failure behavior

Configuration admission is atomic. Invalid size arithmetic, zero-length
regions, duplicate segment or region identities, or a segment that reuses the
staging region ID fail admission. Before any NIXL registration, Core also
rejects a zero segment ID and allocation constraints that the Manager would
reject: minimum object size must be nonzero, maximum object size must be at
least the minimum, alignment must be a nonzero power of two, and
`maximum_object_size_bytes + alignment_bytes - 1` must be representable. It
rejects a segment whose total capacity cannot hold its largest object:
`round_up(maximum_object_size_bytes, alignment_bytes) <= total_capacity_bytes`,
computed with checked rounding. These segment checks apply to both authorities;
a bad segment is not eligible for per-region degradation because the Manager
would reject the whole registration request.

Core rejects a missing Local layout, a layout for an unconfigured segment, or a
caller-supplied Global layout. Local ranges must start at or above
`SlotIndex::FIRST_LOCAL` and must not overlap. It rejects a staging or Local
layout that does not fit its actual region (see "Manager reporting"), or Local
classes that do not match their segment's allocation constraints:
every class's offset within its region and its stride must be multiples of
`alignment_bytes`, every class's slot capacity must be at least
`round_up(minimum_object_size_bytes, alignment_bytes)`, and the largest slot
capacity must be at least `round_up(maximum_object_size_bytes,
alignment_bytes)`, so every object length the Manager admits for the segment
fits some slot. The alignment check is relative to the region start. Staging
has no allocation constraints and is not checked against them.

Core rejects, with a typed error, a staging or Local layout with two slot classes
of the same slot capacity: a size class is identified by its slot size (see
"Manager reporting").

Core also rejects, with a typed error, a staging or NSClient-authority slot
class whose local allocator bookkeeping cannot be represented, for example
more free-list entries than the largest possible allocation holds.
Global segments have no local layout or allocator bookkeeping. Admitted input
therefore never reaches a panic while preparing local allocation state.

The staging region is required for the sidecar to operate. Failure to register
staging with NIXL is always fatal to NSClient startup and is not configurable.

Other segment-region registration failures follow
`NsClientConfig::segment_registration_failure_policy`:

- `ContinueWithoutFailedSegments` leaves each affected segment unavailable and
  omits it from the Manager registration request. Successfully registered
  segments remain usable. This is the default policy. It may omit every
  segment: an NSClient with live staging and an empty `RegisterRequest.segments`
  is a valid requester-only Core MVP participant. A configuration that
  deliberately supplies zero segments is valid under either policy and has the
  same requester-only meaning. If a failed segment-region had local allocation
  state, Core destroys that arena before making the segment unavailable.
- `FailStartup` makes any segment-region registration failure fatal. Startup
  cleans up registrations that succeeded earlier before returning the error.

In both modes, the failure is surfaced through logging and startup diagnostics
rather than being silently ignored, and an unregistered segment is never
advertised.

Allowing an empty segment advertisement is an explicit Core MVP choice. The
formal registration model bounds advertisements to be nonempty rather than
validating this API case, so this choice needs review by the design owner; it is
not presented as a property already established by that model.

## Manager reporting

The Manager-facing snapshot is built from each `Segment`, which already holds
its live `Region`; its capacity branch depends on allocation authority:

```text
SegmentConfig
   + Region (epoch, base address, registration metadata)
   + (NSClient authority: current local allocator capacity)
   -> SegmentInfo with CapacityReport

SegmentConfig
   + Region (epoch, base address, registration metadata)
   + (Manager authority: static capacity and constraints)
   -> SegmentInfo without CapacityReport
```

Current implementation: Core creates, registers and allocates Local
segments, but does not advertise them. The format of a Local capacity report
is not defined, so `manager_registration()` leaves Local segments out of the
request. Global segments register as described here. The Manager rejects Local
registration independently.

Each reported `SegmentInfo` contains the existing segment and region IDs,
region epoch, the region's NIXL remote descriptor (base address, device, memory
type, and agent name), allocation authority, total capacity, constraints, and
serialized per-region NIXL metadata. An `NsClient` segment additionally
contains its current available-capacity report; a `Manager` segment must omit
`capacity_report`, because its allocator state is Manager-owned. Staging is
never reported as placement capacity. Initial registration uses
`PoolEpoch::INITIAL`; each NSClient capacity report has a positive report sequence.
`CapacityReportSeq` is scoped per NSClient-authority segment: its initial
registration report is sequence 1, and each later report for that same segment
strictly increases the sequence independently of every other segment. Core must
not wrap the counter. If it cannot issue a next sequence, it stops reporting
capacity for that segment and surfaces a typed operational error; recovery by
re-registration is outside this fixed, initial-epoch design.

For either allocation authority, the advertised `total_capacity_bytes` is
derived from, or admission-validated against, the containing region and must
not exceed that region's length. The Manager builds Global layouts within that
capacity, so they also fit the registered region. Core validates staging and
Local class layouts against their actual region lengths. A layout's last byte
extent, calculated from its offset, count, stride, and slot capacity, must be
within the region; the packed sum of slot capacities is only an accounting
bound and cannot stand in for the byte extent when a layout has stride or
padding.

A size class is identified by its slot size: allocation rounds a request up
to the smallest class that fits, and the Manager accepts one `CapacityReport`
row per slot size. Core therefore rejects at admission a staging or Local
layout with two classes of the same slot capacity (see "Failure behavior"). The
rows of a Local capacity report are not defined (see "Current implementation"
above), so the rest of this paragraph describes the Manager's rules for a
report. Each row carries the class's total and free counts and
free bytes (`slot_size * free_count`), computed with checked arithmetic. Each
class's `slot_size * total_count` and the sum of the free bytes across classes
must not exceed segment total capacity. The report's largest allocatable
extent is the largest slot size with a nonzero free count, or `None` when all
free counts are zero.

Agent-wide NIXL metadata remains separate from per-region metadata in
`RegisterRequest`. The wire format remains bytes because NIXL metadata must
cross a process or network boundary, but semantic newtypes prevent accidental
interchange:

```rust
struct NixlAgentMetadata(Vec<u8>);
struct NixlRegionMetadata(Vec<u8>);
```

These newtypes remain Core-local. The existing `RegisterRequest` and
`SegmentInfo` constructors take `Vec<u8>`, so snapshot construction is the one
unprotected join: it explicitly unwraps agent metadata only for the request
and each selected region's metadata only for that region's `SegmentInfo`. This
does not widen the wire API. A focused snapshot contract test supplies distinct
sentinel bytes for the agent and for each of multiple regions, then verifies
that the request retains the agent sentinel and every `SegmentInfo` retains its
own region sentinel. It catches both an agent/region swap and a join that gives
a segment another region's metadata.

The local runtime registration is not represented by opaque bytes: it retains
the concrete `nixl_sys::RegistrationHandle`.

## Concurrency and runtime ownership

Construction, registration, and snapshot construction complete before the
NSClient serves any request. During operation, key shards own per-key state
and one transfer-engine thread drives the NIXL backend. The
[orchestration architecture](nsclient-transfer-orchestration.md#architecture)
describes the runtime components and routing. This section states their
sharing and lifetime requirements for Core state.

Core state falls into three classes after startup:

- **Immutable and shared.** `NsClientConfig`, region and segment
  configurations, each region's mapping and its checked address resolution,
  and each region's `PoolEpoch` and `NixlRegionMetadata`. These types are
  `Send + Sync` and are shared read-only, for example through `Arc`, rather
  than copied or locked. The absence of runtime resizing and re-registration
  is what keeps them immutable.
- **Per-region allocators, internally synchronized.** Staging and each
  registered NSClient-authority segment have one allocator; Manager-authority
  segments have none. Allocate, release, Local slot state changes, and
  snapshots take `&self`. The mechanism is one `Mutex` for staging, and one
  `Mutex` per NSClient-authority segment in `LocalSlots` guarding both its
  allocator and its slot records. A critical section covers one allocate,
  release, Local slot state change, or snapshot, so a Local state change and
  its allocation change happen atomically under a single lock. A critical
  section is never held across an `.await`, a channel send, or any other effect. Snapshots taken under the lock
  are exact. Every key shard allocates from the same per-region allocator, so
  capacity is not partitioned between shards: the Manager places by
  whole-segment capacity, and the key it places may belong to any shard.
- **Agent and registrations.** Core retains its agent and registered regions.
  `NixlTransferBackend::starter` captures a shared agent handle and constructs
  the backend on the transfer-engine thread. Runtime transfer and metadata
  calls run on that thread. Core deregisters its regions only after the runtime
  stops. Backing memory types are `Send + Sync`, as `NixlDescriptor` requires.

The allocation gate of invariant 13 is enforced by construction. An allocator
exists only for a region whose registration is live when startup completes; a
failed region's allocator is destroyed before the runtime starts; and nothing
re-registers or deregisters a region while the runtime serves requests. The
allocation path therefore needs no per-call registration check in this
version. Teardown stops the runtime tasks before any registration is
deregistered.

For the planned Local runtime, capacity reporting keeps one writer. A control
owner maintains each NSClient-authority segment's `CapacityReportSeq` and forms
reports from allocator snapshots while allocation is concurrent.

`LocalSlots` keeps per-slot state for NSClient-authority segments alongside
each segment's allocator: a state (FREE, PROPOSED, BOUND, ORPHANED or
QUARANTINED) and a slot generation. Both change under the segment's single lock. Freeing a
slot advances its generation and returns its block under that lock, so
a late duplicate release authorization cannot match a reallocated slot. A slot
index always names the same block or slot, so a generation stays with its index.
`LocalSlots` does not record the owning shard of a slot. Routing Manager messages that
name a `SlotRef` rather than a key (`InstallReadFence`, `ResolveReadFence`,
`ReleaseAuthorization`) remains part of the Local runtime work.

A PUT drives the Local slot states, as
[PUT and upsert](nsclient-transfer-orchestration.md#put-and-upsert) describes:

| State | Meaning |
| --- | --- |
| FREE | Not allocated |
| PROPOSED | Allocated for a PUT whose outcome is not settled |
| BOUND | Committed by the Manager; holds a value |
| ORPHANED | Allocated, but the Manager's view of the slot is unknown |
| QUARANTINED | Allocated for good; was the source of a failed NIXL write that may still read it |

The transitions are:

- FREE to PROPOSED: `propose` allocates a slot for a PUT's value in the
  first Local segment, in segment ID order, whose object-size limits admit
  the value and that has a free block.
- PROPOSED to FREE: `release_unpublished` releases the block and advances
  the generation, once nothing can access the slot and the Manager can no
  longer bind it. A slot whose generation cannot advance becomes ORPHANED
  instead.
- PROPOSED to BOUND: `bind`, after the Manager commits the slot.
- PROPOSED to ORPHANED: `orphan`, when the Manager may still bind the slot.
- PROPOSED to QUARANTINED: `quarantine`, for the source of a failed NIXL
  write to a remote slot, when NSClient cannot tell whether NIXL has
  stopped reading the slot.

A handle to a PROPOSED slot is move-only, and each transition consumes it.
BOUND and ORPHANED slots wait for the Local read side (release authorization,
local readers and fences); QUARANTINED slots remain allocated for the life of
the process.

## Contracts and invariants

Types use private fields and validated constructors so invalid state cannot be
constructed through the normal API. External invalid input returns typed
errors; assertions are reserved for broken internal assumptions.

The Core maintains these invariants:

1. Region and segment IDs are unique in their respective maps, and every
   segment ID is nonzero. Every segment's allocation constraints satisfy the
   Manager admission rules: nonzero minimum object size, maximum at least the
   minimum, power-of-two alignment, and a representable
   `maximum_object_size_bytes + alignment_bytes - 1`. Every segment's total
   capacity is at least its maximum object size rounded up to its alignment.
2. Every region has non-zero length, and the total length of all regions is
   representable.
3. Every region is a separate allocation; regions never share memory.
4. Exactly one region is designated as staging.
5. Every segment owns exactly one non-staging region, and every non-staging
   region belongs to a segment.
6. Region IDs are unique across staging and all segments.
7. Every live `Region` was registered for its own `RegionConfig`, and every
   `Segment`'s region matches the segment's configuration.
8. Every advertised segment has a live registration for its region.
9. Every live registration is owned together with its backing memory. Orderly
   teardown must stop accesses and deregister before freeing memory. `Drop` is
   best-effort and currently still releases the descriptor if deregistration
   fails, as described under "Construction and registration lifecycle".
10. An NSClient-authority segment's capacity report comes from the allocator
    associated with that same region, not cached or unrelated state; a
    Manager-authority segment has no local capacity report or local allocator
    state.
11. Local slot-index ranges start at or above `SlotIndex::FIRST_LOCAL` and are
    pairwise disjoint. The Manager assigns Global slots below that boundary;
    staging allocations have no peer slot identity.
12. Staging and every Local segment with size classes have at most one slot
    class per slot size. A Local slot index always names the same block or
    slot.
13. Core serves allocation only from a region with a live registration,
    including staging. This gate is enforced by Core's public allocation API;
    callers cannot obtain its raw local allocator to bypass it. A failed region's local allocation state is destroyed.
14. Every segment's advertised total capacity is no greater than its region
    length. Staging and Local class layouts have their last byte extent within
    their actual region. Local classes have region-relative offsets and strides
    that are multiples of the segment's alignment, slot capacities of at least
    its rounded minimum object size, and a largest slot capacity of at least its
    rounded maximum object size. Global layouts are built by the Manager within
    the advertised capacity.
15. After startup, Core state reachable from more than one runtime task is
    either immutable or internally synchronized. Staging and each Local segment
    in `LocalSlots` have one lock shared by all key shards. Each critical
    section covers one allocate, release, state change, or snapshot, and is
    never held across an `.await` or an effect.
16. During operation, only the transfer-engine thread drives the NIXL backend;
    Core retains the agent and registered regions until teardown.

Public APIs document their inputs, outputs, ownership transfer, and lifecycle
requirements. Fixed layout and absence of runtime resizing are explicit Core
contracts for this version.

`NsClientConfig` supplies behavior choices and static layout input to Core as
typed values. File loading, deserialization, defaults applied by a deployment
layer, and format selection are outside this design. The Rust-level default for
segment registration failure is `ContinueWithoutFailedSegments`.

## Testing policy

Tests are added where behavior or an invariant exists; passive identifiers and
records do not receive artificial tests merely for line coverage.

### Contract tests

Example-based tests cover each accepted boundary and each typed validation
error, including duplicate IDs, segment use of the staging region ID,
total-size overflow, out-of-bounds byte or peer-wide slot-index ranges, and
reporting without a registration. They cover both authority branches:
registration leaves NSClient-authority segments out, while Manager segments are
advertised without a capacity report and have no local allocator state. They
also reject an advertised capacity larger than its region for both authorities,
and reject a staging or Local layout whose final byte extent exceeds its region despite
its packed slot-capacity sum fitting.
For both authorities, tests check capacity at and below the bound when the
rounded minimum and maximum coincide. Separate Global tests cover a distinct
rounded maximum bound. Local class tests reject a misaligned offset or stride,
a slot capacity below the rounded minimum object size, and a largest slot
capacity below the rounded maximum object size, and accept each at its bound.
They reject staging and Local classes whose allocator
bookkeeping cannot be represented, and duplicate slot capacities. Global-only
configurations need no client layout; mixed configurations require only Local
layouts. Tests reject supplied Global layouts and Local ranges below
`SlotIndex::FIRST_LOCAL`, accept the boundary, and allow staging indices on
either side.
For both authorities, construction rejects zero segment IDs and every invalid
Manager-admission constraint case before invoking NIXL registration.
When StartPut piggybacking is implemented, contract tests must prove that the
Manager applies each piggybacked report to the segment its key names, and that
configurations with several NSClient-authority segments report each segment
under its own key with its own report sequence.
Capacity-report tests cover independently increasing per-segment sequences
starting at 1 and verify that sequence exhaustion returns an error without
emitting a wrapped report.
They also cover the default policy when all segment
registrations fail: live staging permits an empty requester-only registration,
whereas `FailStartup` rejects any configured segment-registration failure.
They cover deliberately configured zero segments under both policies as well as
the default policy's all-segment-registration-failed case.
They verify that allocation is refused before registration and after a failed
registration, including staging, and that a failed region's local arena is
destroyed with no public raw-allocator escape hatch.
Snapshot tests use distinct agent and multiple per-region metadata sentinels to
cover the intentionally untyped `Vec<u8>` wire-constructor boundary.
Lifecycle tests cover normal destruction, partial-startup failure, and
unwinding, verifying deregistration before the backing memory is released.

### Property-based tests

Property-based testing is used wherever a general property is stronger than a
list of examples. Initial properties include:

- the total memory of an accepted configuration is the sum of its region
  lengths.
- every advertised segment capacity is within its region, and every accepted
  layout's calculated last byte extent, for staging and Local segments, is
  within its region even when strides introduce padding.
- every accepted Local segment's classes are aligned to its alignment relative to
  the region start, and some slot holds every object length its constraints
  admit.
- pointer resolution never returns memory outside the selected region.
- allocation and release preserve capacity accounting.
- generated NSClient reports have a positive sequence and the initial epoch,
  as the Manager's validation rules require. The rows of a Local capacity
  report are not defined (see "Manager reporting").
- each NSClient-authority segment's report sequence starts at 1 and is strictly
  monotonic independently of other segments; no generated sequence transition
  wraps at `u64::MAX`.
- accepted client slot layouts contain only Local segments, whose assigned
  ranges start at or above `SlotIndex::FIRST_LOCAL` and are pairwise disjoint.
  Each local allocator stays within its assigned range; staging indices are
  independent.
- every segment in any generated report has exactly one live registered
  region, staging never appears, and Manager-authority segments have no capacity
  report.

Properties should also exercise checked arithmetic near integer boundaries.

### Concurrency tests

- Compile-time assertions that the immutable shared types and region allocators
  are `Send + Sync`, and that the backend starter can move to the transfer-engine
  thread, where it constructs the backend.
- Multi-threaded allocate/release stress on one region allocator: no slot is
  held by two callers at once, every release matches a prior allocation, and
  once all threads finish, the capacity accounting equals the initial state.
  Snapshots taken concurrently are internally consistent (free never exceeds
  total for any slot size).
- If the allocator moves beyond one `Mutex` per region, for example to
  per-size-class locks or per-shard free-slot caches, its interleavings are
  model-checked with `loom` before the change lands.

### Fuzz testing

Fuzz targets are added at hostile-input boundaries, including IPC/protobuf
decoding, region-layout validation, offset arithmetic, and configuration
parsing. Typed state transitions are primarily exercised with property tests;
arbitrary-byte fuzzing is not substituted for a useful semantic property.

### Mutation testing

Mutation testing is a periodic, targeted check for validation and lifecycle
code once those paths contain substantive behavior. It is not initially an
every-MR gate because of runtime cost and equivalent-mutant noise. Surviving
meaningful mutants lead to stronger contract or property tests.

NIXL calls require a narrow test boundary so state and failure behavior can be
tested without RDMA hardware. Production state still stores concrete NIXL
agent and registration handles; the boundary substitutes registration
operations, not the owned production representation.
