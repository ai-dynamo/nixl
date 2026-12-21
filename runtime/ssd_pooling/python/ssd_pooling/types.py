# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed schemas for the NIXL SSD Pooling Python API."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable
from typing import Literal, NewType, TypeAlias

if sys.version_info >= (3, 11):
    from typing import NotRequired, TypedDict
else:
    # Python 3.10 has no NotRequired. With `from __future__ import annotations` the annotations
    # are never evaluated, so the name is only needed by type checkers (typing_extensions is not
    # a dependency of the wheel).
    from typing import TYPE_CHECKING, TypedDict

    if TYPE_CHECKING:
        from typing_extensions import NotRequired

TransferHandle = NewType("TransferHandle", int)
CloseMode: TypeAlias = Literal["CLEAN", "DISCARD"]
TransferStatus: TypeAlias = Literal["IN_PROG", "SUCCESS", "NOT_FOUND", "ERROR"]
TerminalStatus: TypeAlias = Literal[
    "SUCCESS", "NOT_FOUND", "ERROR", "FRAGMENTATION_FULL", "CAPACITY_FULL"
]
BatchStatus: TypeAlias = Literal["SUCCESS", "NOT_FOUND", "ERROR"]
PeerState: TypeAlias = Literal["connected", "connecting", "failed"]
EventKind: TypeAlias = Literal["STORED", "REMOVED"]
# (address, length, device_id) or, for register_memory, with the region's NUMA node.
BufferDescriptor: TypeAlias = (
    tuple[int, int, Literal[0]] | tuple[int, int, Literal[0], int | None]
)
ObjectIdentity: TypeAlias = tuple[str, bytes]
LocationHints: TypeAlias = dict[ObjectIdentity, list[str]]
PythonMetadataLookup: TypeAlias = Callable[[list[ObjectIdentity]], LocationHints]


class IndexRegionDevice(TypedDict):
    """Ordered opened-device identity and v2 geometry for an index region."""

    identity: bytes
    incarnation: bytes
    capacity_bytes: int
    unit_bytes: int
    min_object_bytes: int
    max_key_bytes: int
    data_units: int
    data_offset: int
    snapshot_region_bytes: int


class IndexRegionDescriptor(TypedDict):
    """Shared-region memfd and its assignment; the Agent duplicates ``fd``."""

    fd: int
    offset: int
    length: int
    group: bytes
    namespace: bytes
    compatibility_digest: bytes
    devices: list[IndexRegionDevice]


class ObjectDescriptor(TypedDict):
    """An opaque 1–256-byte key and an optional, case-sensitive namespace.

    Namespace defaults to "" and must match ``[A-Za-z0-9,.:_-]*``.
    Keys preserve all byte values, including embedded NUL bytes.
    """

    key: bytes
    buffer: NotRequired[BufferDescriptor]
    namespace: NotRequired[str]
    location_hints: NotRequired[list[str]]


class EtcdEndpoint(TypedDict):
    """etcd endpoint: the client URLs (http://host[:port])."""

    type: Literal["etcd"]
    hosts: list[str]


class TcpStoreEndpoint(TypedDict):
    """External TCPStore server; numeric IP and a namespace unique to this job run."""

    type: Literal["tcpstore"]
    host: str
    port: int
    namespace: str


class TransferMetadata(TypedDict):
    """What an owner needs to write into an Agent's registered memory.

    Exported once, after the Agent registered its memory. ``metadata`` is opaque to
    everything but the transport named by ``backend``. For "UCX" it contains
    native UCX metadata or, with multiple UCX contexts enabled, a versioned
    composite envelope. Applications preserve those bytes unchanged; context
    selection stays native.
    """

    backend: str
    metadata: bytes


class Endpoint(TypedDict):
    """How to reach a peer: its transfer metadata (``AgentInfo["transfer"]``)."""

    transfer: TransferMetadata


class AgentInfo(TypedDict):
    """Snapshot of the local identity and transfer metadata."""

    name: str
    incarnation: str
    transfer: NotRequired[TransferMetadata]


class PeerInfo(TypedDict):
    """A peer's endpoint and its control state."""

    endpoint: Endpoint
    state: PeerState


DiskStatus: TypeAlias = Literal["ok", "failed"]


class DiskCapacity(TypedDict):
    """Space accounting of one disk (all byte values are multiples of ``unit_bytes``)."""

    device_id: int
    disk_uuid: str
    generation: str
    status: DiskStatus
    unit_bytes: int
    capacity_bytes: int
    used_bytes: int
    reserved_bytes: int
    free_bytes: int
    pending_reclaim_bytes: int
    live_records: int


class PeerDisks(TypedDict):
    """The disks of an agent that answered ``disk_capacity``."""

    reachable: Literal[True]
    agent: str
    incarnation: str
    sampled_at_ms: int
    received_at_ms: int
    age_ms: int
    disks: list[DiskCapacity]


class UnreachableDisks(TypedDict):
    """An agent that did not answer ``disk_capacity``; its capacity is unknown."""

    reachable: Literal[False]
    reason: str


DiskCapacityEntry: TypeAlias = PeerDisks | UnreachableDisks


class DiskConfig(TypedDict):
    """One local disk: a file or block device path with optional sizing (see Agent.__init__).

    capacity_bytes and unit_bytes size the data area and its allocation unit; create allows
    creating the file; min_object_bytes bounds the minimum value size;
    key_bytes is the maximum key length; numa_node is a placement hint.
    """

    path: str
    capacity_bytes: NotRequired[int]
    unit_bytes: NotRequired[int]
    create: NotRequired[bool]
    min_object_bytes: NotRequired[int]
    key_bytes: NotRequired[int]
    numa_node: NotRequired[int]


class EvictionPolicyConfig(TypedDict):
    # Makes room on full local disks. None or "NONE": never evicts (default).
    # "LRU": evicts the keys accessed longest ago on a disk; a store or load refreshes a key.
    # The watermarks are fractions of a disk's capacity, 0 < low < high <= 1, or low == 1 (no background reclaiming, evicts only
    # what a store needs; high is ignored): stores that
    # leave a disk above the high one reclaim it in the background down to the low one;
    # a store that fits no disk evicts on demand.
    type: Literal["NONE", "LRU"] | None
    high_watermark: NotRequired[float]  # default 0.9
    low_watermark: NotRequired[float]  # default 0.8


class PlacementPolicyConfig(TypedDict):
    # Node of stores without location hints; a first hint always overrides it.
    # ALWAYS_LOCAL: this Agent's disks (default).
    # AUTO: automatic storage node selection; currently implemented as RR.
    # RR: round robin over this Agent and the connected peers, from a random start.
    type: Literal["ALWAYS_LOCAL", "AUTO", "RR"]


class UcxGroupConfig(TypedDict):
    """One context's physical NUMA node and one or more RDMA device names (optional :1)."""

    numa_node: int
    devices: list[str]


class UcxConfig(TypedDict):
    """Copied native UCX policy; all switches default True, groups defaults [].

    With grouped=True and no explicit groups, per-NIC scheduling selects one
    context per NIC and dispatches by the fewest cumulative useful payload bytes,
    without source-NUMA lookup or affinity. An explicit UCX_NET_DEVICES list of
    1-64 unique RDMA device:1 selectors names the NICs; otherwise automatic
    discovery selects every active accessible RDMA device (also up to 64),
    respecting standard UCX_TLS and UCX_NET_DEVICES restrictions, and TCP-only
    transports use one context. One NIC retains single-context metadata.
    Duplicate NICs or more than 64 raise ValueError. Explicit groups take
    precedence and grouped=False disables both policies.
    """

    grouped: NotRequired[bool]
    progress_threads: NotRequired[bool]
    pin_progress: NotRequired[bool]
    groups: NotRequired[list[UcxGroupConfig]]


# Peer discovery service: etcd or TCPStore (see Agent.__init__).
PeerDiscoveryMethod: TypeAlias = EtcdEndpoint | TcpStoreEndpoint
# Key lookup: etcd, TCPStore or a caller callable (see Agent.__init__).
KeyLookupMethod: TypeAlias = EtcdEndpoint | TcpStoreEndpoint | PythonMetadataLookup


class AgentConfig(TypedDict):
    name: str
    # How peers are discovered; None/absent: the application calls add_peer.
    peer_discovery_method: NotRequired[PeerDiscoveryMethod | None]
    # How owners of keys without location_hints are found; None/absent: no lookup, such
    # objects are served from the local disks only.
    key_lookup_method: NotRequired[KeyLookupMethod | None]
    key_change_callback: NotRequired[KeyChangeCallback]
    eviction_policy: NotRequired[EvictionPolicyConfig]
    placement_policy: NotRequired[PlacementPolicyConfig]
    max_inflight: NotRequired[int]
    staging_slots: NotRequired[int]
    staging_slot_bytes: NotRequired[int]
    # Default {} follows process memory policy. Otherwise maps every local disk ID
    # (1..N in disks-list order) to its staging NUMA node; independent of disk hints.
    # Native Agent copies/validates the map and splits slots by sorted unique nodes.
    staging_device_numa_nodes: NotRequired[dict[int, int]]
    direct_io: NotRequired[bool]
    # Kernel interface of disk I/O (default "aio"). "uring" needs io_uring_setup to be
    # permitted (kernel, seccomp); disk initialization fails otherwise.
    io_backend: NotRequired[Literal["aio", "uring"]]
    # Poll interval in microseconds of in-flight local disk transfers (default 0), after an
    # immediate first check; 0 re-polls on every event loop turn, which spins anyway while a
    # transfer is in flight (see loop_spin_tail_us). 0-1000000.
    disk_poll_interval_us: NotRequired[int]
    # Poll interval in microseconds of in-flight UCX transfers to and from peers (default 0),
    # after an immediate first check; as disk_poll_interval_us. 0-1000000.
    net_poll_interval_us: NotRequired[int]
    # Routine disk snapshots: 600000 ms by default; positive u64 integer. Clean disks skip writes.
    # Python time settings use integral milliseconds; Rust Duration has finer precision and a wider range.
    disk_snapshot_interval_ms: NotRequired[int]
    # Transient snapshot memory per device: 64 MiB default, 16 MiB minimum.
    disk_snapshot_memory_bytes: NotRequired[int]
    # Automatic per-NIC scheduling, UCX progress and explicit-group affinity default on.
    ucx: NotRequired[UcxConfig]
    # Owner read/write grouping threshold; default 64 MiB, 4096-byte multiples through 64 MiB.
    pipeline_group_bytes: NotRequired[int]
    # Native payload workers, 0-64 (default 0). Each owns a POSIX agent/kernel queue;
    # metadata stays on the Agent executor. UCX progress threads are separate.
    execute_threads: NotRequired[int]
    # The Agent thread never sleeps while work is outstanding (admitted batches, in-flight
    # transfers, served peer requests) and keeps polling this many microseconds after the work
    # ended or a handler ran, then sleeps (default 300). Cuts the hundreds of microseconds a
    # wake-up costs; an idle Agent uses no CPU. 0 sleeps as soon as no work is outstanding.
    # 0-1000000.
    loop_spin_tail_us: NotRequired[int]
    # Peer requests travel as NIXL notifications, polled on every turn of the busy Agent
    # thread; an Agent whose thread sleeps polls them at this interval in microseconds
    # (default 100, 1-1000000), which costs a few percent of a core when idle.
    net_control_idle_poll_us: NotRequired[int]
    # A peer request unanswered for ping_after_ms (default 500, 1-3600000) makes the Agent PING
    # the peer; without a PONG within ping_timeout_ms (default 2000, 1-3600000) the peer is gone
    # and its pending requests fail.
    ping_after_ms: NotRequired[int]
    ping_timeout_ms: NotRequired[int]
    # Default True: writes directly into caller buffers; False stages and copies.
    direct_receive: NotRequired[bool]
    load_timeout_ms: NotRequired[int | None]
    store_timeout_ms: NotRequired[int | None]
    # Where the Rust log records go once log_level enables them: "python" (default; the
    # `ssd_pooling.*` loggers of `logging`, which the app must configure) or "stderr". Process-wide:
    # "python" wins if any live Agent with a level other than "off" chose it.
    log_target: NotRequired[Literal["python", "stderr"]]
    # Most verbose Rust record that is emitted. Default "off": silent and free. The most verbose
    # of the live Agents applies. With "python" the Python logger levels filter further.
    log_level: NotRequired[Literal["off", "error", "warn", "info", "debug", "trace"]]
    replay_existing_keys: NotRequired[bool]
    # Start with empty local disks: no key is recovered and old checkpoints cannot revive keys.
    # Default False (recover the last checkpoint). Keys of other nodes are not touched.
    clean_start: NotRequired[bool]
    # Keep the local disk index in memory only: deletes complete without a checkpoint and the
    # space is reusable at once; no routine snapshot, checkpoint() fails, a crash loses every
    # local key, a CLEAN close still persists them. Requires clean_start. Default False.
    ephemeral_index: NotRequired[bool]
    # Refuse missing, resetting, legacy or unqualified media. Default False.
    require_existing_v2: NotRequired[bool]
    # Require creation of new regular files. Default False.
    require_new_media: NotRequired[bool]
    numa_node: NotRequired[int]
    disks: NotRequired[Iterable[DiskConfig]]


class KeyChangeEvent(TypedDict):
    """A key stored or removed on an Agent, as reported to key_change_callback."""

    kind: EventKind
    namespace: str
    key: bytes
    owner: str
    numa_node: int
    sequence: int


KeyChangeCallback: TypeAlias = Callable[[list[KeyChangeEvent]], None]


# Keys: retained_handles, in_progress_batches, registered_regions, staging_free_slots,
# staging_quarantined_slots, direct_quarantined_handles, key_change_callback_errors and
# outstanding_work (see Agent.stats).
AgentStats: TypeAlias = dict[str, object]


class ObjectResult(TypedDict):
    status: TerminalStatus
    owner: str | None


class BatchResult(TypedDict):
    """Results in submission order, retaining duplicate (namespace, key) identities."""

    status: BatchStatus
    objects: list[tuple[ObjectIdentity, ObjectResult]]
