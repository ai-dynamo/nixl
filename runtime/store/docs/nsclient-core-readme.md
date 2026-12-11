# NSClient core foundations

The approved [NSClient core state design](nsclient-core-state-design.md) is the architectural source. The crate admits immutable Store geometry and provides a backing-independent NIXL registration primitive. Staging and each segment are separate allocations rather than slices of one pool, so a `RegionConfig` specifies its ID, length, and page size, and each `SegmentConfig` owns its `RegionConfig`. `NsClientRuntime` composes startup and builds the Manager registration request. The binary registers its Global pools through ManagerConnection, then starts the orchestration with a NIXL transfer backend and connects it to the Manager through the business adapter. It then binds the IPC socket path and serves connectors, as [NSClient process](nsclient-ipc-frontend.md#nsclient-process) describes.

## Admitting a configuration

The following compilable-style example uses a mixed-authority configuration: a 1024-byte staging region 1, an NSClient-owned segment in a 1024-byte region 2, and a Manager-owned segment in a 2048-byte region 3. `try_new` returns typed `CoreError` values for invalid input and creates no backing memory, allocator, or registration state. A segment's allocation authority is encoded in its `SegmentId`. With size classes, only Local (`NsClient`-authority) segments have caller-supplied layouts; the Manager builds Global layouts.

```rust,no_run
use nixl_store_allocator::SlotClassLayout;
use nixl_store_nsclient::{AllocatorConfig, NsClientConfig, ClientSlotLayout, RegionConfig, SegmentConfig, SegmentSlotLayout, SlotIndexRange};
use nixl_store_types::internal::{AllocationAuthority, AllocationConstraints, RegionId, SegmentId, SizeClassId, SlotIndex};

let class = |first, count, capacity, offset, length| SlotClassLayout::try_new(SlotIndex::new(first), count, capacity, offset, capacity, length).unwrap();
let first_local = SlotIndex::FIRST_LOCAL.get();
let config = NsClientConfig::try_new(
    RegionConfig::try_new(RegionId::new(1), 1024)?,
    AllocatorConfig::SizeClasses {
        staging_classes: vec![(SizeClassId::new(1), class(0, 8, 128, 0, 1024))],
        client_slot_layout: ClientSlotLayout::try_new(vec![
            SegmentSlotLayout::new(SegmentId::try_new(10, AllocationAuthority::NsClient).unwrap(), SlotIndexRange::try_new(SlotIndex::FIRST_LOCAL, 8)?, vec![(SizeClassId::new(1), class(first_local, 4, 128, 0, 1024)), (SizeClassId::new(2), class(first_local + 4, 4, 64, 512, 1024))]),
        ])?,
    },
    vec![
        SegmentConfig::try_new(SegmentId::try_new(10, AllocationAuthority::NsClient).unwrap(), RegionConfig::try_new(RegionId::new(2), 1024)?, AllocationConstraints::new(1, 128, 1), 1024)?,
        SegmentConfig::try_new(SegmentId::try_new(20, AllocationAuthority::Manager).unwrap(), RegionConfig::try_new(RegionId::new(3), 2048)?, AllocationConstraints::new(1, 256, 1), 2048)?,
    ],
)?;

assert_eq!(config.segments().count(), 2);
assert_eq!(config.total_memory_bytes(), 4096);
# Ok::<(), nixl_store_nsclient::CoreError>(())
```

Global-only size-class configurations pass `ClientSlotLayout::default()`. Mixed configurations supply a layout for each Local segment and none for Global segments. This example exercises configuration admission.

Admission requires unique segment IDs, a distinct region ID for staging and each segment, and a total memory size that fits in `u64`. For either authority, segment constraints must satisfy Manager admission rules and capacity must fit the region. Global segments and buddy Local segments must hold one slot of the largest power-of-two size (at or above the maximum object size and alignment); size-class Local segments need only the maximum object size rounded up to the alignment. A standalone `SegmentConfig` may carry zero total capacity; a complete configuration rejects it.

`AllocatorConfig` picks the allocator of staging and every Local segment: `SizeClasses`, described next, or `Buddy`, the default of the config file, which splits staging and each Local segment into buddy blocks and numbers Local slots from `SlotIndex::FIRST_LOCAL` in segment ID order. With size classes, local slot ranges start at or above `SlotIndex::FIRST_LOCAL` and are pairwise disjoint. Staging and Local classes must fit their actual regions, have unique class IDs and slot capacities, and have representable allocator bookkeeping: one `usize` free-list entry per slot. Local classes must also fit their assigned index range and segment capacity. Their offsets and strides are aligned relative to the region start; each slot holds the rounded minimum object, and the largest holds the rounded maximum object. Staging indices do not participate in peer identity and are not restricted by `FIRST_LOCAL`. Global layouts are built by the Manager from the advertised capacity and allocation constraints.

Run focused checks with:

```sh
cargo test --locked -p nixl-store-nsclient --test properties
cargo test --locked -p nixl-store-nsclient
```

Configure `NIXL_PREFIX`, `LD_LIBRARY_PATH`, and `NIXL_PLUGIN_DIR` for a UCX-enabled NIXL build from this checkout. See the [developer guide](../../../fern/docs/pages/development/nixl-store.md#building-with-nixl).

```sh
export NIXL_NO_STUBS_FALLBACK=1 NIXL_STORE_REQUIRE_NIXL=1
cargo test --locked -p nixl-store-nsclient
```

Set `NIXL_STORE_TEST_LOGS` to retain the logs of the binary smoke test and of NSClient in the binary Local segment test. NIXL asks UCX for peer failure handling, which needs a TCP device in `/sys/class/net`; without one, creating the UCX backend fails.

## Memory registration

`RegisteredMemory::register` accepts an existing NIXL agent and any owned `NixlDescriptor`. The native registration test creates the UCX backend and verifies DRAM support before registration; because UCX is the only initialized compatible backend, NIXL selects it for registration and descriptor-scoped metadata. The registered value retains the descriptor as the memory-lifetime guard. Orderly shutdown calls the idempotent `deregister`; `Drop` is a best-effort fallback.

`NixlAgent::register_region` is the Store-level composition: it takes a region's backing memory, validates that it describes exactly one configured `RegionConfig`, and returns a `Region` that assigns `PoolEpoch::INITIAL` and owns the `RegisteredMemory`, including the local NIXL handle. `Segment::new` pairs a `SegmentConfig` with the `Region` registered for its own `RegionConfig`. Staging and local segments use `SharedMemory`, a sealed `memfd` mapping that connectors can also map (the listener offers connectors staging and every registered Local segment); global segments use `PrivateMemory`, a page-aligned anonymous mapping.

Agent-wide metadata remains separate and holds only the agent's connection information, not its registered memory. A remote peer can address a region only through that region's own metadata, so staging, whose metadata is never shared, stays unreachable.

## Startup

Run the binary with the Manager address and the IPC socket path:

```sh
mkdir -p /run/nixl-store
nixl-store-nsclient --manager 127.0.0.1:50051 --socket /run/nixl-store/nsclient.sock
```

NSClient does not create the directory of the socket path; the directory must
exist and be writable by the user that runs NSClient.

The socket file appears once NSClient has registered with the Manager.
`--shutdown-grace` (seconds, default 10) bounds the stop after SIGINT or
SIGTERM.

`--read-ahead-bytes` and `--send-batch-bytes` set the RPC receive and reusable
send buffer capacities in bytes (32 KiB each by default).
`--send-batch-frames` sets the maximum frame count per send batch (default 32).
`--receive-batch-frames` sets how many received frames the RPC worker handles
before polling other work (default 32).
`--config` names a TOML file with the memory layout, the orchestration and
listener settings, and the keys `manager`, `socket`, `shutdown_grace`,
`rpc_read_ahead_bytes`, `rpc_send_batch_bytes`, `rpc_send_batch_frames`, and
`rpc_receive_batch_frames`.
The buffer sizes accept a byte count or a size string such as `"64KiB"`.

```sh
nixl-store-nsclient --config /etc/nixl-store/nsclient.toml --manager 127.0.0.1:50051
```

A command-line option overrides the file, and the file overrides the built-in
value. Every top-level key and table is optional; inside a table,
`[[staging.classes]]` needs `count` and `size`, and `[[global_segment]]` and
`[[local_segment]]` need `length`. The top-level `allocator` is `"buddy"` (the
default), which takes `length`, `min_buffer` and `max_buffer` in `[staging.buddy]`, or
`"size_classes"`, which takes `[[staging.classes]]`. A `[[local_segment]]` table
takes the keys and defaults of `[[global_segment]]`; there is none by default,
and Local segments need `allocator = "buddy"`. There are at most 249 Local
segments (`MAX_REGIONS` - 1), since each is offered to connectors beside staging.
Global segments take IDs from 1
and regions from 2. Local segments take NSClient-authority IDs from 1 and the
regions after the Global ones. An unknown key is an error, and NSClient exits
with status 1 on an invalid file before it sets up any memory. Relative paths
in the file are relative to the working directory, as for `--socket`.
Durations in the file are strings: `"<n>s"`, `"<n>ms"` or `"<n>us"`.
`local_proposals` in `[orchestration]` makes a PUT propose a Local slot to
the Manager. It is `false` by default, and `true` needs a `[[local_segment]]`.
[`crates/nsclient/nsclient.example.toml`](../crates/nsclient/nsclient.example.toml)
lists every key with its built-in value.

`NixlAgent::new` creates the client's single NIXL agent. It discovers the UCX plugin, verifies DRAM support, and creates the sole compatible backend. Core owns the agent and registered regions; the transfer backend uses a shared agent handle.

The binary generates a distinct agent name from creation time, process ID, and
hostname. Endpoint names must differ across nodes because NIXL metadata loading
and the transfer backend's connection cache use them as identities.

`NsClientRuntime::start` creates staging and each NSClient-authority (Local) segment in its own shared memory and each Manager-authority segment in private memory, registers them through the agent in stable ID order, and owns the resulting regions and segments. Staging failure is fatal, and segment failures follow `SegmentRegistrationFailurePolicy`. The shared `LocalAllocator` allocates staging, while the allocators of the Local segments whose registration succeeded are moved into `LocalSlots`. `local_slots()` returns the shared `LocalSlots`, through which every Local allocation goes. `LocalSlots` owns every Local slot: its segment allocator, its state (FREE, PROPOSED, BOUND, ORPHANED or QUARANTINED) and its generation, which advances when the slot is freed. One mutex per segment guards both the allocator and the slot records, so a state change and its allocation change are atomic. A PUT with Local proposals on takes its slot from `LocalSlots` (see [PUT and upsert](nsclient-transfer-orchestration.md#put-and-upsert)). At stop, NSClient logs each Local segment's PROPOSED, BOUND, ORPHANED and QUARANTINED counts and allocated bytes beside the staging counts. `manager_registration` builds, but does not send, the `RegisterRequest`: each registered global segment becomes a `SegmentInfo` with its region's base address and the agent name, and without a capacity report. Local segments are left out of the request, because the Local capacity report is not defined. Staging is never advertised. Without a config file, the binary starts from a small built-in configuration with one staging allocation and one global segment and no Local segment; the file's `[staging]`, `[[global_segment]]` and `[[local_segment]]` tables replace it.

## Manager RPC

The TCP RPC module `rpc` is independent of NIXL. Standalone callers receive
messages through queues. The integrated `ManagerConnection` receives them inline
on the RPC socket thread and provides operation-owned reservations, response routing, and
the temporary stop-on-session-loss policy. The shared wire contract,
threading, queues, limits, lifecycle, and current limitations are
recorded in [RPC design](manager-rpc-readme.md).
