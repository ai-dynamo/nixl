# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed Python wrapper over the native ``_native.Agent`` (Rust, PyO3)."""

from __future__ import annotations

from collections.abc import Iterable

from . import _native
from .types import (
    AgentConfig,
    AgentInfo,
    AgentStats,
    BatchResult,
    BufferDescriptor,
    CloseMode,
    DiskCapacityEntry,
    Endpoint,
    IndexRegionDescriptor,
    ObjectDescriptor,
    PeerInfo,
    TransferHandle,
    TransferStatus,
)


def _current_traceparent(explicit: str | None) -> str:
    """The traceparent for the native Agent: ``explicit``, else the context of the current
    OpenTelemetry span; "" (a new trace) without the opentelemetry package or a valid span.
    """
    if explicit is not None:
        return explicit
    try:
        from opentelemetry import propagate
    except ImportError:
        return ""
    carrier: dict[str, str] = {}
    propagate.inject(carrier)
    return carrier.get("traceparent", "")


class Agent:
    """Public client interface with peer discovery, asynchronous presence queries,
    loads and stores (local, or on another Agent's disks directed by location hints).

    ETCD, TCPStore or caller callbacks supply owner hints (key_lookup_method; peers are found
    by peer_discovery_method, the two are configured independently). Loads read the Agent's own disks, then
    other Agents' disks over NIXL UCX; stores write the Agent's own disks.
    Built-in providers publish stored keys; the key_change_callback reports them (see __init__).
    Methods are thread-safe; peer state runs on one agent thread.
    """

    def __init__(
        self, config: AgentConfig, *, index_region: IndexRegionDescriptor | None = None
    ) -> None:
        """Create the local Agent, start its peer control and optional peer discovery.

        index_region optionally supplies a size-sealed Linux memfd and an ordered
        existing-v2 disk assignment. The Agent duplicates the fd, attaches a valid
        clean shared image, or rebuilds an unusable image from disk authority.
        The caller must hold the exclusive G3 fence and prevent concurrent region
        access through successful close and reader retirement; retain the fence on
        close failure. Every intervening writer must maintain the region or invalidate
        and retire it before disk-only mutation or extent reuse. DISCARD is unavailable.

        peer_discovery_method may be {"type": "tcpstore", "host": numeric_ip, "port": port,
        "namespace": job_run_id}, {"type": "etcd", "hosts": [url, ...]} or None;
        key_lookup_method accepts the same dictionaries, a lookup callable or None.
        TCPStore uses native asynchronous TCP without PyTorch
        in the Agent. It polls membership every second, expires heartbeats after five
        seconds, and publishes keys before store completion. Like etcd, it identifies a disk
        by its persistent UUID, so keys published before a restart stay valid;
        replay_existing_keys additionally announces the recovered keys again.
        TCPStore is volatile and has no server failover; restart the job in a fresh
        namespace after server data loss. See docs/tcpstore.md for fencing and limits.

        Peer discovery (peer_discovery_method: how peers and their transfer metadata are
        learned) and key lookup (key_lookup_method: which owners hold a key without a location
        hint) are configured independently. An etcd key_lookup_method
        needs an etcd peer_discovery_method on the same hosts; TCPStore discovery needs the
        TCPStore lookup. With etcd discovery and no key_lookup_method the Agent joins the
        membership only: it publishes no key locations, loads and exists queries of objects
        without location_hints see the local disks only, and a remote object is read by naming
        its owner in location_hints; unhinted stores follow the placement policy over the
        discovered peers. See docs/discovery_key_lookup.md.

        Identity, peer discovery, key lookup, max_inflight, staging, remote load, NUMA,
        disk, direct_io, key_change_callback and replay_existing_keys settings are
        honoured; other keys are ignored. Disks back the local index, loads and stores;
        they take device IDs 1..N in list order. Unknown disk keys
        are rejected; the size of one local object is limited only by the disk's data area, and
        direct_io applies to every disk. A disk's path is a regular file or a block device (capacity_bytes
        at most the device size, create=False; a blank device is formatted only with clean_start). Disks are opened without O_SYNC; the snapshot protocol
        issues fdatasync barriers where it needs durability. io_backend ("aio" or "uring", default "aio") selects the kernel
        interface of disk I/O (uring needs io_uring_setup to be permitted by kernel and
        container seccomp); other strings raise ValueError. disk_poll_interval_us (0-1000000, default 0)
        is the interval at which in-flight disk transfers are polled after an immediate first check; 0
        re-polls on every event loop turn while a transfer is in flight (ValueError outside the range).
        disk_snapshot_interval_ms (positive integer, default 600000) sets the routine
        snapshot interval; unchanged disks write nothing. Deletes, reclamation and clean
        close can persist sooner. disk_snapshot_memory_bytes (default 67108864, minimum
        16777216) bounds transient snapshot memory per device. Invalid values raise
        ValueError; non-integers (including bool) raise TypeError.
        net_poll_interval_us (0-1000000, default 0) is the same for UCX transfers with peers. The
        Agent thread polls instead of sleeping in epoll (hundreds of microseconds per wake-up) while
        work is outstanding (admitted batches, in-flight transfers, served peer requests) and for
        loop_spin_tail_us (0-1000000, default 300) afterwards, which is why timer polls only add
        latency; a busy Agent burns a core, and an idle one wakes every net_control_idle_poll_us
        (1-1000000, default 100) to receive peer requests (NIXL notifications). A request to a
        peer that is unanswered for ping_after_ms (1-3600000, default 500) makes the Agent PING
        it; without a PONG within ping_timeout_ms (1-3600000, default 2000) the peer is gone. The Agent also starts a NIXL UCX agent and maps the staging pool
        (staging_slots * staging_slot_bytes) once. Without RDMA
        hardware, UCX_TLS=tcp (plus cuda_copy on GPU hosts) runs UCX over TCP.
        store_timeout_ms (default 300000, 1-2147483647 or None for no limit) limits each
        peer store request likewise; stores are less latency critical than loads.
        execute_threads selects native disk payload execution threads, 0-64 (default 0:
        Agent executor). Invalid values raise ValueError; non-integers (including bool)
        raise TypeError. Each worker serializes its own NIXL requests and polling and
        owns an independent POSIX agent and kernel queue; the Agent executor retains
        index/metadata state. Registration tokens and
        caller ownership remain unchanged while native registrations are mirrored to
        the payload agents. close() drains payload work before retiring mirrored
        registrations and joining workers. Zero uses the Agent executor; without disks
        no workers are created. Private UCX contexts are separate from this disk-worker
        count. The copied per-Agent ucx dictionary controls grouped,
        progress_threads and pin_progress; all three default True. With
        grouped=True and no explicit groups, per-NIC scheduling selects one
        context per NIC: an explicit UCX_NET_DEVICES list of 1-64 unique RDMA
        device:1 selectors names them, otherwise automatic discovery selects
        every active accessible RDMA device (also up to 64) respecting standard
        UCX_TLS and UCX_NET_DEVICES restrictions; TCP-only transports or one NIC
        use one context. Transfers dispatch by the fewest cumulative useful
        payload bytes, without source-NUMA selection or pin_progress affinity.
        Duplicate NICs or more than 64 reject construction with ValueError.
        Composite peers require matching context counts; a single-context peer
        uses child zero.
        Specify groups on hosts with multiple RDMA fabrics: discovery cannot infer
        the intended peer network.
        grouped=False uses one context. Explicit groups are 1-64 dictionaries,
        each with a nonnegative numa_node and one or more device names (groups may differ in
        size), with all devices unique across groups. Names may have a :1 suffix. Explicit groups are validated even when
        grouped=False, but only used when grouped=True. They select their named devices;
        with grouped=True, UCX_TLS must permit RDMA or construction raises RuntimeError.
        progress_threads also applies to the single-context fallback.
        Explicit groups select a context by source-NUMA locality,
        balancing among groups that share that node.
        pin_progress restricts each explicit group's constructor to allowed CPUs on
        its NUMA node; threads created there inherit this mask. It does not pin the
        later Agent executor, disk workers or memory. Unusable explicit affinity raises
        RuntimeError. Invalid native UCX settings raise ValueError; malformed Python
        shapes/types raise TypeError, and unknown or missing nested keys raise ValueError.
        The native Agent copies this policy at construction; later dictionary mutations
        do not affect it. Standard UCX transport environment settings are honoured.
        pipeline_group_bytes defaults to 67108864 (64 MiB) and must be a 4096-byte
        multiple from 4096 through 67108864. The native Agent copies it at construction.
        Owner reads and writes group whole objects until their cumulative padded length
        reaches the threshold, so a final object may exceed it. NUMA groups never cross
        staging slabs; logical payload lengths and slot lifetime remain unchanged.
        Invalid values raise ValueError; non-integers (including bool) raise TypeError.
        direct_receive (default True) lets owners write into caller buffers; False
        receives into staging and copies.
        Logging of the Rust code is off by default (silent, no cost). log_level ("off"
        (default), "error", "warn", "info", "debug", "trace") is the most verbose record
        emitted; log_target ("python", the default, or "stderr") routes the records to the
        ``ssd_pooling.*`` loggers of ``logging`` (the app must configure logging; "ssd_pooling" has a
        NullHandler) or to stderr. Both are process-wide: the most verbose level of the live
        Agents applies (no live Agent: off) and "python" wins over "stderr" among the Agents
        that are not "off". Non-strings raise TypeError, other strings
        ValueError. After changing a ``ssd_pooling.*`` logger level call
        ``nixl.ssd_pooling.reset_log_levels()`` (DEVELOPING.md, "Logging").
        staging_device_numa_nodes (default {}) maps every configured local disk ID
        (1..N in disks-list order) to a nonnegative staging NUMA node. A nonempty map
        must cover all local disks without extra IDs. Each slot is split equally by
        sorted unique nodes; every slab must be a positive multiple of 2 MiB. The native Agent copies and
        owns this map for its lifetime; changing the caller's dictionary afterward has
        no effect.
        The map is independent of disks[].numa_node placement hints. An empty map
        retains process memory policy and the ordinary staging layout. Slabs are
        bound before first touch and registration. Served objects are staged beside
        their located disk. Values below 2 MiB reserve an aligned power-of-two
        footprint of at least 4 KiB; larger values round up to 2 MiB. Direct-I/O disk
        reads round up to 4096 bytes; RDMA transfers and useful payload lengths retain
        the exact logical value length. Slab overflow returns NO_SPACE before payload
        I/O. Native validation rejects invalid disk coverage, nodes or slab geometry with
        ValueError; non-dict maps or non-integer IDs/nodes (including bool) raise
        TypeError. IDs outside unsigned 64-bit or nodes outside native int range
        raise ValueError. Memory-binding failure releases the pool mapping and
        raises RuntimeError.
        NUMA staging placement uses the explicit per-Agent map, without environment
        variables or a global policy cache.
        placement_policy {"type": ...} chooses the node of stores without location hints:
        "ALWAYS_LOCAL" (default) uses this Agent's disks; "AUTO" is automatic storage node
        selection, currently implemented as "RR"; "RR" is round robin over this Agent and
        the connected peers, each object taking the next node from a random start.
        eviction_policy {"type": ..., "high_watermark": f, "low_watermark": f} makes room on
        full local disks: type "NONE" or None (default) never evicts; "LRU" evicts the keys
        accessed longest ago on a disk. A store or load of a key, local or served for a
        peer, refreshes it; the order is kept in memory, so after a restart the recovered
        keys are the first to go. A disk holding more than high_watermark (default 0.9, a
        fraction of its data capacity) is reclaimed in the background after stores down to
        low_watermark (default 0.8), and a store that fits no disk evicts on demand, also
        down to low_watermark. Evicted keys (and deleted ones, see batch_delete) are reported as REMOVED to the key-change
        callback and selected provider.
        load_timeout_ms (default 30000) limits each peer load request, from waiting for a
        staging slot to the owner's reply; the owner is offered a third of the remaining
        time and, when serving, caps its own budget at a third of its setting. None waits
        without limit, for example on slow test systems.
        Agents reach each other with the transfer metadata (info()["transfer"]) of the peer,
        which register_memory exports once (one Agent, one metadata; an Agent is not reachable
        before it): with ETCD or TCPStore, Agents publish it in their member record; otherwise the application passes it
        to the other Agents' add_peer/update_peer, on both sides.
        Lookup callbacks run inline on the agent thread and must not block or reenter the Agent.
        key_change_callback receives lists of STORED KeyChangeEvent dicts for keys stored
        after construction, on a worker thread, in order and in bounded batches, outside
        all Agent locks; it never runs before this constructor has returned. It should
        return quickly and must not call close(). An exception is logged and counted
        (stats()["key_change_callback_errors"]); the batch is not retried. With
        replay_existing_keys=True every key recovered from the disks is additionally
        reported once as STORED and re-announced to ETCD (repeating a publication is
        harmless) by a worker after construction; batch_store, batch_load and
        batch_exists raise RuntimeError and peer requests are not served
        (peers wait for the handshake) until that finished, also when the callback
        raised. Raises ValueError for replay_existing_keys without key_change_callback and an etcd/TCPStore key_lookup_method,
        and TypeError for a key_change_callback that is not callable or a
        replay_existing_keys that is not a bool. clean_start=True (default False) starts with
        empty local disks: the keys of earlier runs are not recovered (nothing to replay) and an
        old checkpoint can never revive them, even after another restart without clean_start;
        a TypeError is raised for a value that is not a bool. Other nodes' keys and files that
        are not disk files are untouched; key lookup entries an earlier run of this node
        published stay until reconciled and load as NOT_FOUND (docs/store.md).
        require_new_media=True exclusively creates new regular files and rejects existing
        paths and block devices. It cannot be combined with require_existing_v2.
        require_existing_v2=True requires existing active v2 media with valid recovery
        authority, and forbids clean_start and disk creation. It rejects legacy or
        interrupted-reset media before any device is reset.
        ephemeral_index=True (default False, requires clean_start, else ValueError; TypeError
        for a value that is not a bool) keeps the local disk index in memory only: a delete
        completes after the index update without a checkpoint and its space is reusable at
        once, no routine snapshot is written and checkpoint() raises; after a crash every
        local disk opens empty, a CLEAN close still persists the keys (docs/store.md).
        Raises ValueError for staging_slots outside
        1-4096, staging_slot_bytes not a positive multiple of 4096, a pool size overflowing size_t,
        load_timeout_ms or store_timeout_ms outside 1-2147483647, a placement_policy type
        other than ALWAYS_LOCAL, AUTO or RR, an eviction_policy type other than NONE, LRU or None,
        eviction_policy watermarks outside 0 < low_watermark < high_watermark <= 1 (low_watermark 1 is valid: no background reclaiming, and on-demand eviction frees only what the store needs), a negative numa_node, disks
        a disk without path, an unknown disk key, an io_backend other than aio or uring or a negative
        disk size; KeyError for a placement_policy or eviction_policy without type; TypeError for a placement_policy that is not a dict or has a non-string type, an eviction_policy that is not a dict, has a type that is neither a string nor None, or a watermark that is not a number, a load_timeout_ms or store_timeout_ms that is neither an integer nor None, a
        numa_node, disk size or count that is not an integer, a disk path that is not a
        string, an io_backend that is not a string or a create or direct_io that is not a bool; RuntimeError if the UCX
        backend, staging registration or disk initialization fails.
        """
        self._agent = (
            _native.Agent(config)
            if index_region is None
            else _native.Agent(config, index_region=index_region)
        )

    def register_memory(self, regions: Iterable[BufferDescriptor]) -> None:
        """Register all caller-owned host DRAM regions for transfers, once.

        Call exactly once after construction, before any load or store; the list may be
        empty (an Agent that only serves peers has no caller memory). This also makes the
        Agent reachable: its transfer metadata is exported and published only here (one
        Agent, one metadata) and the NIXL peer channel starts then; before, it neither
        greets nor answers peers and remote operations (loads, stores, exists asking other
        Agents) raise RuntimeError. With disks, each region is registered with local G3,
        which loads into it and stores from it directly. It is also registered with UCX, so peers can
        write loads into it and read stores from it; then the transfer metadata covering staging and all regions is
        exported once and published (info()["transfer"], and the client-status record with
        ETCD or TCPStore). Regions stay registered until close; the Agent never dereferences or frees
        the memory, so keep it alive until then. If a region fails, the regions registered
        by this call are deregistered again and the call may be retried. Each region may
        name its NUMA node as a fourth element (default: the Agent's numa_node, if
        configured); stores from the region prefer disks on that node.
        Raises ValueError for more than 65536 regions, a nonzero device ID (host DRAM
        only), a negative NUMA node, a null address, a zero length, an overflowing or
        overlapping range, or a region local storage rejects; RuntimeError if closed,
        memory was already registered, or local storage or UCX registration fails.
        """
        self._agent.register_memory(list(regions))

    def batch_store(
        self, objects: Iterable[ObjectDescriptor], traceparent: str | None = None
    ) -> TransferHandle:
        """Submit a nonempty batch of distinct ASCII identities to store from caller buffers
        on this Agent's disks or, directed by location hints, on another Agent's disks.
        There is no fixed object-count limit.

        The caller can choose the destination with the first location hint.
        With this Agent's name first, the object is stored on a local disk. Without
        hints, the placement policy chooses the node (ALWAYS_LOCAL: a local disk; AUTO or
        RR: this Agent or a connected peer in turn; a selected peer that fails gives
        ERROR, as below). A first hint naming another Agent overrides the policy: the Agent pulls the value over UCX from the caller buffer and
        stores it on its disks. Later hints are ignored for stores. There is no fallback: an
        unknown, unconnected or failing destination, or one the Agent cannot reach over
        UCX, makes the object ERROR, without trying other hints or local disks. Owners need
        this Agent's transfer metadata (see the constructor). Remote objects are not
        looked up in the local index; the owner applies the disk rules below to its own
        disks, and a batch may mix local and remote objects. Each object goes to one disk:
        a disk already holding the identity, where the same length
        succeeds without I/O and a different length is ERROR; otherwise a disk on the NUMA
        node of the source's registered region in round-robin order, falling back to the
        other disks. Without NUMA node, all disks take turns, so the objects of one batch
        spread over the disks. A disk that is failed or lacks free space is skipped;
        after eligible disk fallback and configured eviction attempts, a store that fits no
        eligible disk reports CAPACITY_FULL when capacity is insufficient on every candidate,
        FRAGMENTATION_FULL when one candidate has enough free allocation units in total but
        no contiguous extent for the object rounded up to that disk's unit size, or ERROR for
        I/O and other failures. Failure owners are None. These are per-object results; batch
        and poll status are ERROR on any such failure.
        A batch with an identity
        that a nonterminal store is writing is rejected as a whole. SUCCESS names the Agent
        that stored the object: this Agent, or the hinted owner for a remote store; a store
        never reports NOT_FOUND. Without disks every local object is ERROR. The key-change
        callback and metadata announcement of a key come from the Agent that stored it: this
        Agent's callback sees only its local stores, the owner's callback its remote ones.

        Each peer store request is limited by store_timeout_ms (default 300000), counted from
        sending it to the owner's reply; the owner is offered a third of it and commits a
        value only if it read it within its budget. When the deadline passes without a reply
        the objects are ERROR and the batch is terminal, so the sources may be reused; ERROR
        means "unknown", because the owner may still have committed a value read in time.

        Buffers must lie within one registered region. They are not limited by
        staging_slot_bytes: values on local disks move between the buffer and the disk
        without a staging slot, and only the disk's data area and free contiguous space limit an
        object (a value longer than the data area is ERROR, and nothing is evicted for it). Stores to other Agents copy through staging slots: an object
        longer than one slot is ERROR there. If any configured disk uses direct I/O, the
        address must be 4096-byte aligned and the length a multiple of 4096; otherwise any
        address and length are accepted. Sources may overlap each other but not a buffer of a nonterminal load.
        Keep sources unchanged until terminal polling. Cancellation does not interrupt
        writes; completed objects keep their results. Poll to terminal, read results, then
        release; terminal polling returns buffer ownership and drops registration references.
        A descriptor without "buffer" raises KeyError. Raises ValueError for an empty
        or duplicate batch, invalid key, namespace, hint or device ID, a missing,
        oversized, unregistered or misaligned buffer or one overlapping a nonterminal load,
        or an identity of a nonterminal store; RuntimeError if closed, replaying existing keys,
        memory is not registered yet or max_inflight capacity is exhausted.

        traceparent is an optional W3C trace context ("00-<32 hex trace id>-<16 hex span id>-<2 hex
        flags>", lower case) that parents the spans of this batch when OpenTelemetry is enabled
        (docs/telemetry.md). An empty or invalid string starts a new trace instead (no error);
        it is ignored while telemetry is off. When None, the context of the current
        OpenTelemetry span is used if the opentelemetry package is importable, else a new trace.

        Pass "" to force a new trace.
        """
        return self._agent.batch_store(list(objects), _current_traceparent(traceparent))

    def batch_load(
        self, objects: Iterable[ObjectDescriptor], traceparent: str | None = None
    ) -> TransferHandle:
        """Submit a nonempty batch of distinct ASCII identities to load into caller buffers.

        There is no fixed object-count limit.

        Without hints, or with this Agent's name as a hint, the value is read from the
        Agent's disks; SUCCESS names this Agent and the buffer holds the complete value.
        Disks read a batch only if all its located values resolve, so a length mismatch also
        fails the other local objects of the batch.

        Values the local index does not hold are loaded from other Agents,
        concurrently with the local reads; so are values whose local read failed, afterwards.
        Candidates are the hinted Agents in hint order or, without hints, the owners the
        key lookup lists.
        Without hints and key lookup no remote owner is asked. Requests to one owner split
        at the wire count limit and when padded bytes exceed one staging slot. The owner
        reads into its staging and writes exactly the value length over UCX into the caller buffer
        (direct_receive) or into this Agent's staging, from which it is copied. SUCCESS
        names the Agent that delivered the value; NOT_FOUND means every source consulted
        confirmed absence; any other failure (storage, lookup, unknown or unreachable peer,
        length mismatch, owner timeout) yields ERROR.

        A peer request without a reply (peer gone, load_timeout_ms expired) leaves the
        destination in doubt. With staged receive the staging slot is retired and the object
        is ERROR. With direct_receive the batch stays IN_PROG and keeps its buffer
        reservations and registration references for the Agent's lifetime, because the
        owner may still write them; stats() counts it in direct_quarantined_handles.

        Implementation restriction: buffers must lie within one registered region. They are
        not limited by staging_slot_bytes: values read from local disks go straight into the
        buffer without a staging slot (only the disk's data area limits an object).
        Loads from other Agents copy through staging slots: an object longer than one slot is
        ERROR there. If any configured disk uses direct I/O, buffer
        addresses must be 4096-byte aligned and the length rounded up to 4096 bytes must lie
        within the region: that padded range is reserved and may be overwritten by a local
        read. Otherwise any address and length are accepted and only the buffer itself is
        written; peers never write beyond the buffer. The reserved range must not overlap
        another buffer of this batch or of a nonterminal load or store. Cancellation does
        not interrupt reads; completed objects keep their results. Poll to terminal, read
        results, then release; terminal polling returns buffer ownership and drops
        registration references.
        A descriptor without "buffer" raises KeyError. Raises ValueError for an empty
        or duplicate batch, invalid key, namespace, hint or device ID, a missing,
        oversized, unregistered or overlapping buffer, or a misaligned buffer with direct
        I/O; RuntimeError if closed, replaying existing keys, memory is not registered yet
        or max_inflight capacity is exhausted.

        traceparent is an optional W3C trace context ("00-<32 hex trace id>-<16 hex span id>-<2 hex
        flags>", lower case) that parents the spans of this batch when OpenTelemetry is enabled
        (docs/telemetry.md). An empty or invalid string starts a new trace instead (no error);
        it is ignored while telemetry is off. When None, the context of the current
        OpenTelemetry span is used if the opentelemetry package is importable, else a new trace.

        Pass "" to force a new trace.
        """
        return self._agent.batch_load(list(objects), _current_traceparent(traceparent))

    def local_contains(self, namespace: str, key: bytes) -> bool | None:
        """Wait for the Agent thread to inspect local membership without RPC or disk I/O.

        Returns True for a readable key, False when absent, and None when a key
        is being reserved or removed or an index is unavailable. Failed devices
        are skipped. A later load can still miss after eviction. Invalid identities
        raise ValueError and a closing or closed Agent raises RuntimeError.
        """
        return self._agent.local_contains(namespace, key)

    def batch_exists(
        self, objects: Iterable[ObjectDescriptor], traceparent: str | None = None
    ) -> TransferHandle:
        """Submit distinct ASCII identities asynchronously, borrowing no buffers.

        There is no fixed object-count limit; an empty batch is accepted.

        Fast, optimistic prediction of whether batch_load would succeed. Without hints,
        or with this Agent's name as a hint, the local index is checked first; a local
        hit on the Agent's configured disks yields SUCCESS with this Agent. Remotes
        are considered without hints or with another Agent's name as a hint, so hinting
        only this Agent is a local-only check. With a key lookup its owner list
        is authoritative and no peer is asked: without hints, a nonempty list yields
        SUCCESS with this Agent or the first listed owner; with hints, the first listed
        remote hint yields SUCCESS, otherwise NOT_FOUND; lookup failures yield ERROR.
        Without a provider, each remotely hinted peer is checked: a confirmation yields
        SUCCESS with that peer, an unknown, unready or failed peer yields ERROR,
        otherwise NOT_FOUND; unhinted identities are not checked remotely.
        Empty input yields SUCCESS.
        Invalid or duplicate descriptors raise ValueError; closed state, startup key replay or
        max_inflight capacity exhaustion raises RuntimeError. Poll to terminal, read results, then release.

        traceparent is an optional W3C trace context ("00-<32 hex trace id>-<16 hex span id>-<2 hex
        flags>", lower case) that parents the spans of this batch when OpenTelemetry is enabled
        (docs/telemetry.md). An empty or invalid string starts a new trace instead (no error);
        it is ignored while telemetry is off. When None, the context of the current
        OpenTelemetry span is used if the opentelemetry package is importable, else a new trace.

        Pass "" to force a new trace.
        """
        return self._agent.batch_exists(
            list(objects), _current_traceparent(traceparent)
        )

    def batch_delete(
        self, objects: Iterable[ObjectDescriptor], traceparent: str | None = None
    ) -> TransferHandle:
        """Delete distinct ASCII identities asynchronously; buffers, if given, are ignored.

        There is no fixed object-count limit; an empty batch is accepted (SUCCESS).

        The owners of a key are its location hints if there are any (the key lookup
        is not asked); otherwise the owners the key lookup returns plus this Agent's
        own disks (without a key lookup: only this Agent). This Agent deletes on its own disks
        directly; every other owner gets a delete request over the peer control channel. An
        owner stops serving the key at once, removes only itself from the key's location set
        in the metadata, announces REMOVED to its own key-change callback (asynchronously, in
        order) and then acknowledges. The batch ends after the owners answered.
        Per object: SUCCESS if an owner deleted the key and none failed; NOT_FOUND if no owner
        held it (a repeated delete is NOT_FOUND); ERROR if an owner failed, was not reachable
        or did not answer in time, or the owners could not be determined (the metadata lookup
        failed): the key may still be served and the call can be repeated. The result's owner
        is always None. cancel does not stop a delete.

        Keys are stable identifiers of their values: a deleted key may be stored again only
        with the same value. There is no point at which the key is guaranteed to be absent from
        the system: the metadata may name an owner that deleted the key for a short time, and
        an Agent that was offline during the delete brings the key back when it restarts from a
        checkpoint that still held it.
        Invalid or duplicate descriptors raise ValueError; closed state, startup key replay or
        max_inflight capacity exhaustion raises RuntimeError. Poll to terminal, read results, then release.

        traceparent is an optional W3C trace context ("00-<32 hex trace id>-<16 hex span id>-<2 hex
        flags>", lower case) that parents the spans of this batch when OpenTelemetry is enabled
        (docs/telemetry.md). An empty or invalid string starts a new trace instead (no error);
        it is ignored while telemetry is off. When None, the context of the current
        OpenTelemetry span is used if the opentelemetry package is importable, else a new trace.

        Pass "" to force a new trace.
        """
        return self._agent.batch_delete(
            list(objects), _current_traceparent(traceparent)
        )

    def poll(self, handle: TransferHandle) -> TransferStatus:
        """Return IN_PROG or the stable terminal status; unknown handles raise a value error."""
        return self._agent.poll(handle)

    def get_results(self, handle: TransferHandle) -> BatchResult:
        """Copy terminal results in submission order; pending handles raise a runtime error."""
        return self._agent.get_results(handle)

    def cancel(self, handle: TransferHandle) -> None:
        """Request cancellation; keep polling until terminal, then release the handle."""
        self._agent.cancel(handle)

    def release(self, handle: TransferHandle) -> None:
        """Release a terminal handle; unknown or pending handles raise value/runtime errors."""
        self._agent.release(handle)

    def add_peer(self, owner: str, endpoint: Endpoint) -> None:
        """Add a new owner and greet it in the background.

        endpoint["transfer"] is the peer's info()["transfer"]; the peer needs this Agent's
        too (add_peer on its side) to answer, unless a built-in provider announces it.
        Raises ValueError for an invalid endpoint or owner, or a duplicate peer;
        RuntimeError if the Agent is closed or peer capacity is exhausted.
        This call does not wait for the peer to answer.
        """
        self._agent.add_peer(owner, endpoint)

    def update_peer(self, owner: str, endpoint: Endpoint) -> None:
        """Replace a known owner's endpoint and greet it again.

        Raises ValueError for an invalid endpoint or owner, or an unknown peer;
        RuntimeError if the Agent is closed. This call does not wait for
        the peer to answer.
        """
        self._agent.update_peer(owner, endpoint)

    def remove_peer(self, owner: str) -> None:
        """Remove an owner; removing an unknown owner is harmless.

        Invalid owners raise a value error; closed state raises a runtime error.
        This call does not wait for pending requests.
        """
        self._agent.remove_peer(owner)

    def get_peers(self) -> dict[str, PeerInfo]:
        """Copy endpoints and connecting/connected/failed control states.

        Connected indicates a completed HELLO exchange over NIXL notifications. Endpoints
        hold the transfer metadata announced by ETCD, TCPStore or add_peer/update_peer.
        Closed state raises a runtime error.
        """
        return self._agent.get_peers()

    def disk_capacity(
        self, peers: list[str] | None = None, timeout_ms: int = 2000
    ) -> dict[str, DiskCapacityEntry]:
        """Report the space accounting of the disks of this Agent and of its peers.

        peers names the Agents to report on (None: this Agent and every peer of get_peers());
        timeout_ms bounds the wait for each peer's answer (the Rust method takes a Duration);
        peers are asked in parallel. This Agent answers from its own allocator without a
        request. Each result is {"reachable": True, "agent", "incarnation", "sampled_at_ms"
        (the owner's wall clock, display only), "received_at_ms" (this host's wall clock),
        "age_ms" (time between the arrival of the answer and the return of the call), "disks":
        [...]} or {"reachable": False, "reason": ...}. A peer that is not connected, unknown
        to the pool or does not answer in time is unreachable: its capacity is unknown, not
        free. A reply of another incarnation than the addressed one is never accepted. A peer
        that is busy refuses the request: it is unreachable with "refused by the peer: busy".
        A peer that does not know the request ignores it, so "timed out" can also mean an
        unsupporting peer (there is no capability check).

        A disk is {"device_id" (local to its Agent), "disk_uuid", "generation" (the stable
        identity), "status" ("ok" or "failed"), "unit_bytes" (extent size), "capacity_bytes" (the data area, not the file size),
        "used_bytes" (committed extents; whole extents, so it can exceed the logical value
        sizes), "reserved_bytes" (held by in-flight stores), "free_bytes" (allocatable now,
        not necessarily as one run), "pending_reclaim_bytes" (always 0 today: a removal frees
        at once), "live_records"}. For an "ok" disk used + reserved + free == capacity. A failed disk (status "failed", marked failed after an I/O error) keeps device_id, disk_uuid
        and generation; capacity, used, reserved, free and live_records are 0. free_bytes == 0 on a
        failed disk means unusable, not full: check status before reading the numbers. A device
        the owner does not know has no entry. The numbers are an
        advisory snapshot per Agent: stores, removals and eviction change them at any time.

        Works without a key lookup (peers added by add_peer). Closed state raises a
        runtime error; do not call it from a callback.
        """
        return self._agent.disk_capacity(peers, timeout_ms)

    def checkpoint(self) -> None:
        """Persist the current local index on every local device and wait for completion.

        Each device captures its own snapshot. Stores still in progress may be absent.
        An agent with no local disks succeeds immediately. Raises an error if any device
        fails to checkpoint (every device does with ephemeral_index), the agent is closing or
        closed, or the call is made from the agent thread (a callback).
        """
        self._agent.checkpoint()

    def close(self, mode: CloseMode = "CLEAN") -> None:
        """Stop discovery and drain the peer pool; repeated close is harmless.

        Drains accepted lookups. Callbacks must return promptly without blocking
        or calling back into the Agent. Completed exists results remain readable
        and releasable after close.
        CLEAN (default) persists remaining dirty disk mappings; DISCARD makes the next
        open reset to an empty cache. Other modes raise ValueError. A close failure raises
        RuntimeError. If shutdown cannot drain or retire native resources, keep affected buffers
        valid until process exit. A call from the Agent thread initiates shutdown without waiting;
        other threads wait for handlers to drain and join the thread.
        Blocking: a transfer to a peer that died is not cancelled, so close waits until
        UCX reports it failed. That takes up to the UCX timeout (about 15 s by default).
        """
        self._agent.close(mode)

    def info(self) -> AgentInfo:
        """Return a snapshot of the local name, incarnation UUID and transfer metadata.

        The name and incarnation stay fixed for this Agent's lifetime; "transfer" holds the
        current transfer metadata (register_memory changes it); without a built-in provider, pass this
        dict to the other Agents' add_peer/update_peer after register_memory. The snapshot remains
        readable after close. Modifying it does not change the Agent.
        """
        return self._agent.info()

    def stats(self) -> AgentStats:
        """Return eight counters/gauges as a dict: retained_handles, in_progress_batches,
        registered_regions, staging_free_slots, staging_quarantined_slots,
        direct_quarantined_handles (load handles quarantined by a direct receive without a
        reply), key_change_callback_errors (key-change callback batches that raised) and
        outstanding_work (units of work keeping the event loop spinning).
        """
        return self._agent.stats()
