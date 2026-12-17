# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Sequential is different from multi in that every rank processes only one TP at a time, but they can process different ones"""

import json
import logging
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum, auto
from itertools import chain
from pathlib import Path
from test.custom_traffic_perftest import (
    ROUND_ISOLATED,
    ROUND_WARMUP,
    CTPerftest,
    NixlBuffer,
    StorageXferHandle,
    notif_tag,
    rank_fill_byte,
    workload_round,
)
from test.storage_backend import FilesystemBackend, StorageBackend, StorageHandle
from test.traffic_pattern import TrafficPattern
from typing import Any, Dict, List, Optional

from runtime.etcd_rt import etcd_dist_utils as dist_rt
from tabulate import tabulate

from nixl._api import nixl_agent, nixl_agent_config
from nixl.logging import get_logger

logger = get_logger(__name__)


class StorageOpType(Enum):
    """Type of storage operation."""

    READ = auto()
    WRITE = auto()


@dataclass
class IterationReportData:
    """All the numbers needed to print the tables of one iteration.

    Every list has one entry per traffic pattern, except the *_by_ranks
    lists which have one entry per rank (each of those entries is itself
    one value per traffic pattern).
    """

    tp_sizes_gb: List[float]
    tp_latencies_ms: List[Optional[float]]
    storage_read_max_ms: List[float]
    storage_write_max_ms: List[float]
    storage_read_sizes_gb: List[float]
    storage_write_sizes_gb: List[float]
    isolated_rdma_stats_ms: List[Dict[str, float]]
    isolated_read_stats_ms: List[Dict[str, float]]
    isolated_write_stats_ms: List[Dict[str, float]]
    isolated_rdma_stats_by_ranks: List[List[Dict[str, float]]]
    isolated_read_stats_by_ranks: List[List[Dict[str, float]]]
    isolated_write_stats_by_ranks: List[List[Dict[str, float]]]
    tp_mean_bws: List[float]
    tp_starts_by_ranks: List[List[Optional[float]]]
    tp_ends_by_ranks: List[List[Optional[float]]]
    storage_read_by_ranks: List[List[float]]
    storage_write_by_ranks: List[List[float]]


@dataclass
class RunState:
    """State shared by the phases of run().

    It is created before the try block of run(), so _teardown() can always
    read the handle lists, even when _setup() raises in the middle.
    """

    # Filled by _setup()
    tp_handles: list[list] = field(default_factory=list)
    storage_read_handles: list[list] = field(default_factory=list)
    storage_write_handles: list[list] = field(default_factory=list)
    tp_bufs: list = field(default_factory=list)
    results: Dict[str, Any] = field(default_factory=dict)

    # Filled by _run_isolated_phase()
    isolated_rdma_stats_by_ranks: List[List[Dict[str, float]]] = field(
        default_factory=list
    )
    isolated_read_stats_by_ranks: List[List[Dict[str, float]]] = field(
        default_factory=list
    )
    isolated_write_stats_by_ranks: List[List[Dict[str, float]]] = field(
        default_factory=list
    )
    isolated_rdma_stats_ms: List[Dict[str, float]] = field(default_factory=list)
    isolated_read_stats_ms: List[Dict[str, float]] = field(default_factory=list)
    isolated_write_stats_ms: List[Dict[str, float]] = field(default_factory=list)

    # Filled by _run_workload_phase(): one entry per rank, each one entry per iteration
    all_ranks_timings: List[List[Dict[str, Any]]] = field(default_factory=list)


class SequentialCTPerftest(CTPerftest):
    """Extends CTPerftest to handle multiple traffic patterns sequentially.
    The patterns are executed in sequence, and the results are aggregated.

    Allows testing multiple communication patterns sequentially between distributed processes.
    """

    # fio-style latency stat keys (all values in seconds); copy per use.
    _EMPTY_STATS = {
        "avg": 0.0,
        "p50": 0.0,
        "p90": 0.0,
        "p99": 0.0,
        "min": 0.0,
        "max": 0.0,
    }

    def __init__(
        self,
        traffic_patterns: list[TrafficPattern],
        n_iters: int = 3,
        n_isolation_iters=30,
        warmup_iters=30,
        # Storage options (optional)
        storage_path: Optional[Path] = None,
        storage_nixl_backend: Optional[str] = None,
        storage_direct_io: Optional[bool] = None,
        storage_block_size: int = 0,
        storage_posix_api: str = "auto",
        storage_num_handles: int = 1,
    ) -> None:
        """Initialize multi-pattern performance test.

        Args:
            traffic_patterns: List of traffic patterns to test simultaneously
            storage_path: Optional base path for storage operations
            storage_nixl_backend: Storage backend type (POSIX, GDS, GDS_MT)
            storage_direct_io: Whether to use O_DIRECT for storage I/O
            storage_block_size: Split storage I/O into blocks of this size (bytes).
                               0 = no splitting. Recommended: 1048576 (1MB).
            storage_posix_api: POSIX async I/O API ("auto", "aio", "uring")
            storage_num_handles: Number of concurrent transfer handles per storage op.
                               1 = legacy single handle. 8 = recommended for POSIX/URING.
        """
        self.my_rank = dist_rt.get_rank()
        self.world_size = dist_rt.get_world_size()
        self.traffic_patterns = traffic_patterns
        self.n_iters = n_iters
        self.n_isolation_iters = n_isolation_iters
        self.warmup_iters = warmup_iters
        self._storage_num_handles = storage_num_handles

        # Storage setup. Wrap in bool() so this stays a boolean even if
        # storage_path is a Path/str rather than a plain truthy value.
        self._has_storage = bool(
            any(tp.storage_ops for tp in traffic_patterns) and storage_path
        )
        self._storage_backend: Optional[StorageBackend] = None
        self._storage_handles: Dict[str, StorageHandle] = {}
        self._storage_nixl_backend: Optional[str] = None

        # Check if any TP has RDMA (matrix is not None)
        self._has_rdma = any(tp.matrix is not None for tp in traffic_patterns)

        logger.debug("[Rank %d] Initializing Nixl agent", self.my_rank)
        if self._has_storage:
            # Create agent without auto UCX - we'll create GDS first, then UCX
            config = nixl_agent_config(backends=[])
            self.nixl_agent = nixl_agent(f"{self.my_rank}", config)
        else:
            self.nixl_agent = nixl_agent(f"{self.my_rank}")

        for tp in self.traffic_patterns:
            self._check_tp_config(tp)
        if not os.environ.get("CUDA_VISIBLE_DEVICES") and any(
            tp.mem_type == "cuda" for tp in self.traffic_patterns
        ):
            logger.warning(
                "Cuda buffers detected, but the env var CUDA_VISIBLE_DEVICES is not set, this will cause every process in the same host to use the same GPU device."
            )
        # UCX is required only if we have RDMA traffic patterns
        if self._has_rdma:
            assert (
                "UCX" in self.nixl_agent.get_plugin_list()
            ), "UCX plugin is not loaded"

        # NixlBuffer caches buffers and reuse them if they are big enough, let's initialize them once, with the largest needed size
        self.send_buf_by_mem_type: dict[str, NixlBuffer] = {}
        self.recv_buf_by_mem_type: dict[str, NixlBuffer] = {}

        # Initialize storage backend if needed
        if self._has_storage:
            nixl_backend = storage_nixl_backend or "POSIX"
            self._storage_nixl_backend = nixl_backend
            # Honor an explicit flag (main.py already resolves the auto-enable
            # rule); only fall back to backend-based auto-enable when unset.
            use_direct_io = (
                storage_direct_io
                if storage_direct_io is not None
                else nixl_backend in ("GDS", "GDS_MT")
            )

            # Build backend-specific params (e.g., io_uring selection)
            backend_params = {}
            if storage_posix_api == "uring":
                backend_params = {
                    "use_uring": "true",
                    "use_aio": "false",
                    "use_posix_aio": "false",
                }
            elif storage_posix_api == "aio":
                backend_params = {
                    "use_aio": "true",
                    "use_uring": "false",
                    "use_posix_aio": "false",
                }
            # "auto" = no params, backend picks best available (default: libaio)

            logger.info(
                "[Rank %d] Storage: %s, backend=%s, O_DIRECT=%s, block_size=%d, posix_api=%s",
                self.my_rank,
                storage_path,
                nixl_backend,
                use_direct_io,
                storage_block_size,
                storage_posix_api,
            )
            self._storage_backend = FilesystemBackend(
                agent=self.nixl_agent,
                base_path=storage_path,
                nixl_backend=nixl_backend,
                use_direct_io=use_direct_io,
                block_size=storage_block_size,
                backend_params=backend_params if backend_params else None,
            )
            self._storage_backend._num_handles = storage_num_handles
            # Only create UCX if we have RDMA traffic patterns
            if self._has_rdma:
                self.nixl_agent.create_backend("UCX")

    # =========================================================================
    # STORAGE METHODS
    # =========================================================================

    def _run_isolated_storage_benchmark(
        self,
        storage_handles: List[List[Any]],
        op_type: str,  # "read" or "write"
    ) -> List[Dict[str, float]]:
        """Run isolated storage benchmark for all TPs.

        Returns list of stat dicts per TP for this rank.
        Each dict has: avg, p50, p90, p99, min, max (all in seconds)
        """
        my_stats = [self._EMPTY_STATS.copy() for _ in self.traffic_patterns]

        for tp_ix in range(len(self.traffic_patterns)):
            handles = storage_handles[tp_ix]
            tp = self.traffic_patterns[tp_ix]

            # Get ranks that have storage ops for this TP
            storage_ranks = set()
            if tp.storage_ops:
                for rank, ops in tp.storage_ops.items():
                    size = ops.read_size if op_type == "read" else ops.write_size
                    if size > 0:
                        storage_ranks.add(rank)

            # Global barrier: ensure TPs run sequentially (one at a time)
            dist_rt.barrier()

            # Isolated storage: only first rank runs (true isolated perf, no contention)
            first_storage_rank = min(storage_ranks) if storage_ranks else None
            if self.my_rank != first_storage_rank:
                continue

            # Time the full storage transfer path (one handle per shard when
            # sharded) — not just the first handle, which would skip most of
            # the work whenever storage_num_handles > 1.
            if not handles:
                continue

            iter_latencies = []
            for _ in range(self.n_isolation_iters):
                t = time.time()
                self._run_tp(handles, blocking=True)
                iter_latencies.append(time.time() - t)

            stats = self._percentile_stats(iter_latencies)
            my_stats[tp_ix] = stats
            logger.info(
                "[Rank %d] Isolated %s TP %d: avg=%.3f p50=%.3f p90=%.3f p99=%.3f ms (min=%.3f max=%.3f)",
                self.my_rank,
                op_type,
                tp_ix,
                stats["avg"] * 1e3,
                stats["p50"] * 1e3,
                stats["p90"] * 1e3,
                stats["p99"] * 1e3,
                stats["min"] * 1e3,
                stats["max"] * 1e3,
            )

            # No end barrier - only one rank runs isolated storage

        return my_stats

    def _get_storage_key(self, tp_idx: int) -> str:
        """Get storage handle key for a traffic pattern index."""
        return f"{tp_idx}:{self.my_rank}"

    def _prepare_storage(self):
        """Prepare all storage handles for traffic patterns with storage ops."""
        if not self._has_storage or not self._storage_backend:
            return

        for tp_idx in range(len(self.traffic_patterns)):
            tp = self.traffic_patterns[tp_idx]
            if not tp.storage_ops:
                continue
            my_ops = tp.storage_ops.get(self.my_rank)
            if my_ops:
                self._storage_handles[self._get_storage_key(tp_idx)] = (
                    self._storage_backend.prepare(
                        tp_idx=tp_idx,
                        rank=self.my_rank,
                        read_size=my_ops.read_size,
                        write_size=my_ops.write_size,
                    )
                )
        logger.info(
            "[Rank %d] Prepared %d storage handles",
            self.my_rank,
            len(self._storage_handles),
        )

    def _prepare_storage_xfer(
        self, tp_idx: int, operation: StorageOpType
    ) -> List[StorageXferHandle]:
        """Prepare NIXL transfer handle(s) for storage read or write.

        When storage_num_handles > 1, creates multiple concurrent handles
        that split the file into regions. Each handle gets its own io_uring
        queue in the POSIX backend, enabling parallel async I/O.
        """
        if not self._storage_backend:
            return []
        storage_handle = self._storage_handles.get(self._get_storage_key(tp_idx))
        if not storage_handle:
            return []
        op_name = "read" if operation == StorageOpType.READ else "write"
        mem_type = self.traffic_patterns[tp_idx].mem_type
        if operation == StorageOpType.READ:
            if storage_handle.read_size == 0:
                return []
            size = storage_handle.read_size
            buf_offset = 0
            # READ: load from disk into send_buf so an RDMA send can ship it.
            buf = self.send_buf_by_mem_type.get(mem_type)
        else:
            if storage_handle.write_size == 0:
                return []
            size = storage_handle.write_size
            buf_offset = 0
            # WRITE: persist data that an RDMA receive just landed in
            # recv_buf. Sourcing from send_buf (the pre-fix behavior) would
            # write uninitialized bytes on the receiver side.
            buf = self.recv_buf_by_mem_type.get(mem_type)
        if not buf:
            return []

        buffer_chunk = buf.get_chunk(size, offset=buf_offset)
        file_path = str(
            storage_handle.backend_data.get(
                "file_path", f"tp_{tp_idx}_rank_{self.my_rank}"
            )
        )
        num_h = self._storage_num_handles

        if num_h > 1:
            if operation == StorageOpType.READ:
                raw_xfers = self._storage_backend.get_read_handles(
                    storage_handle, buffer_chunk, num_handles=num_h
                )
            else:
                raw_xfers = self._storage_backend.get_write_handles(
                    storage_handle, buffer_chunk, num_handles=num_h
                )
            return [
                StorageXferHandle(xfer, file_path, f"{op_name}_{i}")
                for i, xfer in enumerate(raw_xfers)
            ]
        else:
            if operation == StorageOpType.READ:
                raw_xfer = self._storage_backend.get_read_handle(
                    storage_handle, buffer_chunk
                )
            else:
                raw_xfer = self._storage_backend.get_write_handle(
                    storage_handle, buffer_chunk
                )
            if not raw_xfer:
                return []
            return [StorageXferHandle(raw_xfer, file_path, op_name)]

    def _prepare_storage_read(self, tp_idx: int) -> List[Any]:
        """Get storage read transfer handle."""
        return self._prepare_storage_xfer(tp_idx, StorageOpType.READ)

    def _prepare_storage_write(self, tp_idx: int) -> List[Any]:
        """Get storage write transfer handle."""
        return self._prepare_storage_xfer(tp_idx, StorageOpType.WRITE)

    # =========================================================================
    # RDMA NOTIFICATION METHODS (receiver-side)
    # =========================================================================

    def _get_expected_rdma_senders(self, tp: TrafficPattern) -> list[int]:
        """Get list of sender ranks that will send RDMA data to this rank.

        Based on the traffic pattern matrix, determine which ranks will
        send data to my_rank (i.e., rows with non-zero values in my column).
        """
        if tp.matrix is None:
            return []

        expected_senders = []
        for sender_rank in range(tp.matrix.shape[0]):
            if sender_rank == self.my_rank:
                continue
            # Check if sender_rank sends data to my_rank (column = my_rank)
            if tp.matrix[sender_rank][self.my_rank] > 0:
                expected_senders.append(sender_rank)
        return expected_senders

    def _wait_for_rdma_notifications(
        self,
        tp: TrafficPattern,
        expected_senders: list[int],
        round_tag: str,
        timeout_sec: float = 60.0,
        poll_interval_sec: float = 0.0001,
    ) -> dict[int, float]:
        """Wait for RDMA transfer completion notifications from all expected senders.

        Receivers call this to wait for notifications sent by senders when their
        RDMA WRITE transfers complete. The notification message format is:
        "{tp.id}_{sender_rank}_{receiver_rank}_{round_tag}"

        Args:
            tp: The traffic pattern
            expected_senders: List of sender ranks we expect notifications from
            round_tag: Round name the senders stamped on this transfer. Only
                notifications from this round match, so a leftover notification
                from warmup or from the isolated benchmark is never mistaken
                for the one this round is waiting for.
            timeout_sec: Maximum time to wait for all notifications
            poll_interval_sec: Time between notification polls

        Returns:
            Dict mapping sender_rank -> timestamp when notification was received
        """
        if not expected_senders:
            return {}

        pending_senders = set(expected_senders)
        notification_times: dict[int, float] = {}
        start_time = time.time()

        # Pre-compute tags and agent names to avoid per-poll allocation
        sender_tags = {
            rank: notif_tag(tp.id, rank, self.my_rank, round_tag)
            for rank in expected_senders
        }
        sender_agent_names = {rank: f"{rank}" for rank in expected_senders}

        logger.debug(
            "[Rank %d] Waiting for RDMA notifications from senders: %s",
            self.my_rank,
            expected_senders,
        )

        while pending_senders:
            elapsed = time.time() - start_time
            if elapsed > timeout_sec:
                # Raise instead of breaking: a silent break left
                # downstream stats and barriers in an inconsistent state
                # because the caller assumed all notifications arrived.
                raise TimeoutError(
                    f"[Rank {self.my_rank}] Timeout after {elapsed:.2f}s "
                    f"waiting for RDMA notifications from senders "
                    f"{sorted(pending_senders)}"
                )

            # Check for notifications from each pending sender
            for sender_rank in list(pending_senders):
                if self.nixl_agent.check_remote_xfer_done(
                    remote_agent_name=sender_agent_names[sender_rank],
                    lookup_tag=sender_tags[sender_rank],
                    tag_is_prefix=False,
                ):
                    recv_time = time.time()
                    notification_times[sender_rank] = recv_time
                    pending_senders.discard(sender_rank)
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(
                            "[Rank %d] Received RDMA notification from rank %d",
                            self.my_rank,
                            sender_rank,
                        )

            if pending_senders:
                time.sleep(poll_interval_sec)

        logger.debug(
            "[Rank %d] RDMA notification wait complete. Received %d/%d notifications",
            self.my_rank,
            len(notification_times),
            len(expected_senders),
        )

        return notification_times

    def _clear_stale_notifications(self) -> int:
        """Clear any stale notifications from the queue.

        This should be called before the workload benchmark to drain notifications
        left over from warmup and from the isolated RDMA benchmark. Both run RDMA
        transfers but receivers don't consume notifications during them.

        Each round stamps its own tag suffix, so a leftover notification can no
        longer be mistaken for a workload one. This drain is still worth doing:
        it stops those notifications from piling up in the agent queue for the
        whole run.

        Returns:
            Number of notifications cleared
        """
        # Get all pending notifications and discard them
        cleared_count = 0

        # For each TP, check for notifications from all possible senders
        for tp in self.traffic_patterns:
            expected_senders = self._get_expected_rdma_senders(tp)
            for sender_rank in expected_senders:
                for round_tag in (ROUND_WARMUP, ROUND_ISOLATED):
                    tag = notif_tag(tp.id, sender_rank, self.my_rank, round_tag)
                    # tag_is_prefix=False is required now that the tag carries a
                    # round suffix: the base tag is a prefix of every round's
                    # tag, so prefix matching here would also drain the workload
                    # notifications this drain is meant to leave alone.
                    # Keep checking until no more notifications with this tag.
                    while self.nixl_agent.check_remote_xfer_done(
                        remote_agent_name=f"{sender_rank}",
                        lookup_tag=tag,
                        tag_is_prefix=False,
                    ):
                        cleared_count += 1

        if cleared_count > 0:
            logger.info(
                "[Rank %d] Cleared %d stale notifications before workload benchmark",
                self.my_rank,
                cleared_count,
            )

        return cleared_count

    # =========================================================================
    # BUFFER METHODS (with storage support)
    # =========================================================================

    def _init_buffers(self):
        """Initialize buffers with aligned size calculation.

        Buffer size accounts for alignment padding between chunks.
        Uses max across all TPs since each TP reuses the same buffer.
        """
        from test.custom_traffic_perftest import NixlBuffer

        logger.debug("[Rank %d] Initializing buffers", self.my_rank)
        max_src_by_mem_type = defaultdict(int)
        max_dst_by_mem_type = defaultdict(int)

        for tp in self.traffic_patterns:
            # Calculate aligned RDMA buffer sizes
            if tp.matrix is not None:
                send_sizes = [
                    int(tp.matrix[self.my_rank][dst])
                    for dst in range(tp.matrix.shape[1])
                ]
                recv_sizes = [
                    int(tp.matrix[src][self.my_rank])
                    for src in range(tp.matrix.shape[0])
                ]
                rdma_send = NixlBuffer.aligned_total_size(send_sizes)
                rdma_recv = NixlBuffer.aligned_total_size(recv_sizes)
            else:
                rdma_send = rdma_recv = 0

            # Include storage sizes (already 4K aligned in main.py when
            # O_DIRECT is enabled).
            # READs land into send_buf (then an RDMA send ships them);
            # WRITEs source from recv_buf (where an RDMA recv just placed
            # the data we want to persist). Size each pool accordingly.
            my_ops = tp.storage_ops.get(self.my_rank) if tp.storage_ops else None
            storage_read_size = my_ops.read_size if my_ops else 0
            storage_write_size = my_ops.write_size if my_ops else 0

            max_src_by_mem_type[tp.mem_type] = max(
                max_src_by_mem_type[tp.mem_type], rdma_send, storage_read_size
            )
            max_dst_by_mem_type[tp.mem_type] = max(
                max_dst_by_mem_type[tp.mem_type], rdma_recv, storage_write_size
            )

        # If storage is enabled, also register buffers with storage backend
        storage_backends = (
            [self._storage_nixl_backend] if self._storage_nixl_backend else None
        )

        for mem_type, size in max_src_by_mem_type.items():
            if not size:
                continue
            self.send_buf_by_mem_type[mem_type] = NixlBuffer(
                size,
                mem_type=mem_type,
                nixl_agent=self.nixl_agent,
                backends=storage_backends,
            )
            self.send_buf_by_mem_type[mem_type].fill_bytes(rank_fill_byte(self.my_rank))

        for mem_type, size in max_dst_by_mem_type.items():
            if not size:
                continue
            self.recv_buf_by_mem_type[mem_type] = NixlBuffer(
                size,
                mem_type=mem_type,
                nixl_agent=self.nixl_agent,
                backends=storage_backends,
            )

    def _destroy_buffers(self):
        logger.debug("[Rank %d] Destroying buffers", self.my_rank)
        for buf in chain(
            self.send_buf_by_mem_type.values(), self.recv_buf_by_mem_type.values()
        ):
            buf.destroy()

    def _get_bufs(self, tp: TrafficPattern):
        """Get send/recv buffers for a traffic pattern with aligned offsets."""
        from test.custom_traffic_perftest import NixlBuffer

        logger.debug("[Rank %d] Getting buffers for TP %s", self.my_rank, tp.id)

        send_bufs = [None for _ in range(self.world_size)]
        recv_bufs = [None for _ in range(self.world_size)]

        # If no matrix, return empty buffers (storage-only pattern)
        if tp.matrix is None:
            return send_bufs, recv_bufs

        send_offset_by_memtype: dict[str, int] = defaultdict(int)
        recv_offset_by_memtype: dict[str, int] = defaultdict(int)

        for other_rank in range(self.world_size):
            send_size = tp.matrix[self.my_rank][other_rank]
            recv_size = tp.matrix[other_rank][self.my_rank]
            send_buf = recv_buf = None

            if send_size > 0:
                # Align offset before getting chunk
                send_offset_by_memtype[tp.mem_type] = NixlBuffer.align_up(
                    send_offset_by_memtype[tp.mem_type]
                )
                send_buf = self.send_buf_by_mem_type[tp.mem_type].get_chunk(
                    send_size, send_offset_by_memtype[tp.mem_type]
                )
                send_offset_by_memtype[tp.mem_type] += send_size
            if recv_size > 0:
                # Align offset before getting chunk
                recv_offset_by_memtype[tp.mem_type] = NixlBuffer.align_up(
                    recv_offset_by_memtype[tp.mem_type]
                )
                recv_buf = self.recv_buf_by_mem_type[tp.mem_type].get_chunk(
                    recv_size, recv_offset_by_memtype[tp.mem_type]
                )
                recv_offset_by_memtype[tp.mem_type] += recv_size

            send_bufs[other_rank] = send_buf
            recv_bufs[other_rank] = recv_buf

        return send_bufs, recv_bufs

    # =========================================================================
    # WARMUP AND BENCHMARK HELPERS
    # =========================================================================

    def _run_warmup(self, tp_handles, storage_read_handles, storage_write_handles):
        """Run RDMA and storage warmup iterations."""
        # RDMA Warmup
        warm_dsts: set[int] = set()
        for tp_ix, handles in enumerate(tp_handles):
            if not handles:  # Skip storage-only patterns (no RDMA handles)
                continue
            tp = self.traffic_patterns[tp_ix]
            dsts = set(tp.receivers_ranks(from_ranks=[self.my_rank]))
            if dsts.issubset(warm_dsts):
                # All the dsts have been warmed up
                continue
            for _ in range(self.warmup_iters):
                self._run_tp(handles, blocking=True, round_tag=ROUND_WARMUP)
            warm_dsts.update(dsts)

        # Storage warmup
        if self._has_storage:
            warmup_start = time.time()
            for tp_idx in range(len(self.traffic_patterns)):
                read_h = storage_read_handles[tp_idx]
                write_h = storage_write_handles[tp_idx]
                if read_h or write_h:
                    logger.info(
                        "[Rank %d] Starting warmup TP %d/%d, read=%s, write=%s",
                        self.my_rank,
                        tp_idx + 1,
                        len(self.traffic_patterns),
                        bool(read_h),
                        bool(write_h),
                    )
                for _ in range(self.warmup_iters):
                    if read_h:
                        self._run_tp(read_h, blocking=True)
                    if write_h:
                        self._run_tp(write_h, blocking=True)
                if read_h or write_h:
                    logger.info(
                        "[Rank %d] Warmup TP %d/%d done, elapsed=%.1fs",
                        self.my_rank,
                        tp_idx + 1,
                        len(self.traffic_patterns),
                        time.time() - warmup_start,
                    )

        dist_rt.barrier()
        if self.my_rank == 0:
            logger.info(
                "[Rank 0] All ranks finished warmup, starting isolated benchmark"
            )

    def _run_isolated_rdma_benchmark(self, tp_handles) -> List[Dict]:
        """Run isolated RDMA benchmark for all TPs.

        Only senders participate. Returns per-TP stats for this rank.
        Each stat dict has: avg, p50, p90, p99, min, max (all in seconds).
        """
        my_stats: List[Dict] = [self._EMPTY_STATS.copy() for _ in tp_handles]

        for tp_ix, handles in enumerate(tp_handles):
            tp = self.traffic_patterns[tp_ix]
            sender_ranks = tp.senders_ranks()

            if self.my_rank not in sender_ranks:
                continue

            self._barrier_tp(tp, include_storage=False)

            iter_latencies = []
            for iter_idx in range(self.n_isolation_iters):
                t = time.time()
                self._run_tp(handles, blocking=True, round_tag=ROUND_ISOLATED)
                iter_latency = time.time() - t
                iter_latencies.append(iter_latency)
                self._barrier_tp(tp, include_storage=False)
                if iter_idx < 3 or iter_idx == self.n_isolation_iters - 1:
                    logger.info(
                        "[Rank %d] Isolated RDMA TP %d iter %d: %.3f ms",
                        self.my_rank,
                        tp_ix,
                        iter_idx,
                        iter_latency * 1e3,
                    )

            stats = self._percentile_stats(iter_latencies)
            my_stats[tp_ix] = stats
            logger.info(
                "[Rank %d] Isolated RDMA TP %d: avg=%.3f p50=%.3f p90=%.3f p99=%.3f ms (min=%.3f max=%.3f)",
                self.my_rank,
                tp_ix,
                stats["avg"] * 1e3,
                stats["p50"] * 1e3,
                stats["p90"] * 1e3,
                stats["p99"] * 1e3,
                stats["min"] * 1e3,
                stats["max"] * 1e3,
            )

        return my_stats

    @staticmethod
    def _percentile_stats(iter_latencies) -> Dict[str, float]:
        """fio-style latency stats in seconds: avg, p50, p90, p99, min, max.

        Percentiles use the nearest-rank definition: pXX is the smallest
        sample with at least XX% of the samples at or below it, i.e. index
        ceil(XX * n / 100) - 1 of the sorted list. Integer math keeps the
        index exact (int(n * 0.9) picks one rank too high whenever 0.9 * n
        is a whole number, so p90 of 10 samples was the max).
        """
        sorted_lats = sorted(iter_latencies)
        n = len(sorted_lats)

        def nearest_rank(pct: int) -> float:
            return sorted_lats[max(-(-pct * n // 100) - 1, 0)]

        return {
            "avg": sum(iter_latencies) / n,
            "p50": nearest_rank(50),
            "p90": nearest_rank(90),
            "p99": nearest_rank(99),
            "min": sorted_lats[0],
            "max": sorted_lats[-1],
        }

    @staticmethod
    def _aggregate_stats(stats_by_ranks, tp_idx) -> Dict[str, float]:
        """Aggregate benchmark stats across ranks for a TP.

        Takes max across ranks (bottleneck determines performance).
        Returns dict with p50, p90, p99, min, max in milliseconds.
        """
        empty = {"p50": 0.0, "p90": 0.0, "p99": 0.0, "min": 0.0, "max": 0.0}
        p50s = [r[tp_idx]["p50"] for r in stats_by_ranks if r[tp_idx]["p50"] > 0]
        if not p50s:
            return empty
        p90s = [r[tp_idx]["p90"] for r in stats_by_ranks if r[tp_idx]["p90"] > 0]
        p99s = [r[tp_idx]["p99"] for r in stats_by_ranks if r[tp_idx]["p99"] > 0]
        mins = [r[tp_idx]["min"] for r in stats_by_ranks if r[tp_idx]["min"] > 0]
        maxs = [r[tp_idx]["max"] for r in stats_by_ranks if r[tp_idx]["max"] > 0]
        return {
            "p50": max(p50s) * 1e3,
            "p90": max(p90s) * 1e3 if p90s else 0.0,
            "p99": max(p99s) * 1e3 if p99s else 0.0,
            "min": min(mins) * 1e3 if mins else 0.0,
            "max": max(maxs) * 1e3 if maxs else 0.0,
        }

    # =========================================================================
    # WORKLOAD EXECUTION HELPERS
    # =========================================================================

    def _execute_workload_tp(self, iter_ix, tp_ix, tp, handles, read_h, write_h):
        """Execute one TP's phases: Storage READ, prefill COMPUTE, RDMA,
        Notifications, decode COMPUTE, Storage WRITE.

        Every RDMA notification in this call is tagged with this iteration's
        round name, so a receiver only ever matches the notification sent by
        this iteration.
        """
        round_tag = workload_round(iter_ix)
        result = {
            "rdma_start": None,
            "rdma_end": None,
            "read_time": 0.0,
            "write_time": 0.0,
            "read_start": None,
            "read_end": None,
        }
        is_sender = self.my_rank in tp.senders_ranks()
        is_receiver = self.my_rank in tp.receivers_ranks()

        # PHASE 1: Storage READ
        if read_h:
            read_start = time.time()
            self._run_tp(read_h, blocking=True)
            read_end = time.time()
            result["read_time"] = read_end - read_start
            result["read_start"] = read_start
            result["read_end"] = read_end

        # PHASE 2: PREFILL COMPUTE (sleep).
        # Simulates the compute for the part of the prefix that was NOT served
        # from storage. It runs after read_end has been captured and before
        # rdma_start is captured, so it sits inside no timed window.
        if tp.sleep_before_launch_sec is not None:
            logger.debug(
                "[Rank %d] Prefill compute sleep %.3f s (TP %d)",
                self.my_rank,
                tp.sleep_before_launch_sec,
                tp_ix,
            )
            time.sleep(tp.sleep_before_launch_sec)

        # No barrier between storage READ and RDMA SEND: each rank's RDMA
        # depends only on its own local read completion, not other ranks'.

        # PHASE 3: RDMA SEND
        if is_sender:
            logger.debug(
                "[Rank %d] Sender: Starting RDMA send (TP %d)", self.my_rank, tp_ix
            )
            tp_start_ts = time.time()
            self._run_tp(handles, blocking=True, round_tag=round_tag)
            tp_end_ts = time.time()
            result["rdma_start"] = tp_start_ts
            result["rdma_end"] = tp_end_ts
            logger.debug(
                "[Rank %d] Sender: RDMA send complete in %.3f ms (TP %d)",
                self.my_rank,
                (tp_end_ts - tp_start_ts) * 1e3,
                tp_ix,
            )

        # PHASE 4: Wait for RDMA notifications (receivers)
        if is_receiver:
            expected_senders = self._get_expected_rdma_senders(tp)
            if expected_senders:
                logger.debug(
                    "[Rank %d] Receiver: Waiting for notifications from %d senders (TP %d)",
                    self.my_rank,
                    len(expected_senders),
                    tp_ix,
                )
                recv_start_ts = time.time()
                notif_times = self._wait_for_rdma_notifications(
                    tp, expected_senders, round_tag
                )
                recv_end_ts = time.time()
                logger.debug(
                    "[Rank %d] Receiver: Got all %d notifications in %.3f ms (TP %d)",
                    self.my_rank,
                    len(notif_times),
                    (recv_end_ts - recv_start_ts) * 1e3,
                    tp_ix,
                )
                if not is_sender and notif_times:
                    result["rdma_start"] = recv_start_ts
                    result["rdma_end"] = recv_end_ts

            # No receiver barrier: storage WRITEs are independent per rank.

        # PHASE 5: DECODE COMPUTE (sleep).
        # Simulates the decode step that consumes the KV cache just received.
        # It runs after rdma_end has been captured and before write_start is
        # captured, so it sits inside no timed window.
        # Indented at method level on purpose: it must run on senders too, not
        # only inside the `if is_receiver:` block above.
        if tp.decode_compute_sec is not None:
            logger.debug(
                "[Rank %d] Decode compute sleep %.3f s (TP %d)",
                self.my_rank,
                tp.decode_compute_sec,
                tp_ix,
            )
            time.sleep(tp.decode_compute_sec)

        # PHASE 6: Storage WRITE
        if write_h:
            write_start = time.time()
            self._run_tp(write_h, blocking=True)
            result["write_time"] = time.time() - write_start

        return result

    # =========================================================================
    # RESULTS REPORTING
    # =========================================================================

    def _print_iteration_results(self, iter_ix: int, data: IterationReportData):
        """Print iteration results table and per-rank breakdown (rank 0 only).

        Prints only, no collective calls, so the early return on non-zero
        ranks is safe.
        """
        if self.my_rank != 0:
            return

        headers = [
            "RDMA (GB)",
            "RDMA (ms)",
            "Iso p50",
            "Iso p90",
            "RDMA BW",
            "Iso BW",
            "Read (GB)",
            "Read (ms)",
            "Rd p50",
            "Rd p90",
            "Read BW",
            "Iso Rd BW",
            "Write (GB)",
            "Write (ms)",
            "Wr p50",
            "Wr p90",
            "Write BW",
            "Iso Wr BW",
        ]
        table_rows = []
        for i, tp in enumerate(self.traffic_patterns):
            read_ms = data.storage_read_max_ms[i]
            write_ms = data.storage_write_max_ms[i]
            iso_rdma_stats = data.isolated_rdma_stats_ms[i]
            iso_read_stats = data.isolated_read_stats_ms[i]
            iso_write_stats = data.isolated_write_stats_ms[i]
            read_size = data.storage_read_sizes_gb[i]
            write_size = data.storage_write_sizes_gb[i]

            iso_read_p50 = iso_read_stats["p50"]
            iso_write_p50 = iso_write_stats["p50"]
            # Workload BW = workload-phase latency (read_ms / write_ms),
            # not the isolated medians. The "Iso Rd BW" / "Iso Wr BW"
            # columns below report the isolated numbers; reusing iso_*_p50
            # here would duplicate those columns and hide the contention
            # effect we care about.
            read_bw = (read_size / (read_ms / 1e3)) if read_ms > 0 else None
            write_bw = (write_size / (write_ms / 1e3)) if write_ms > 0 else None

            # Per-rank isolated BWs (bottleneck = min across ranks)
            rdma_bws = []
            for rank in tp.senders_ranks():
                if rank >= len(data.isolated_rdma_stats_by_ranks):
                    continue
                rank_stats = data.isolated_rdma_stats_by_ranks[rank][i]
                if rank_stats["p50"] > 0:
                    rank_size_gb = tp.total_src_size(rank) * 1e-9
                    rdma_bws.append(rank_size_gb / rank_stats["p50"])
            iso_rdma_bw = min(rdma_bws) if rdma_bws else None

            read_bws = []
            if tp.storage_ops:
                for rank, ops in tp.storage_ops.items():
                    if ops.read_size > 0 and rank < len(
                        data.isolated_read_stats_by_ranks
                    ):
                        rank_stats = data.isolated_read_stats_by_ranks[rank][i]
                        if rank_stats["p50"] > 0:
                            read_bws.append((ops.read_size * 1e-9) / rank_stats["p50"])
            iso_read_bw = min(read_bws) if read_bws else None

            write_bws = []
            if tp.storage_ops:
                for rank, ops in tp.storage_ops.items():
                    if ops.write_size > 0 and rank < len(
                        data.isolated_write_stats_by_ranks
                    ):
                        rank_stats = data.isolated_write_stats_by_ranks[rank][i]
                        if rank_stats["p50"] > 0:
                            write_bws.append(
                                (ops.write_size * 1e-9) / rank_stats["p50"]
                            )
            iso_write_bw = min(write_bws) if write_bws else None

            table_rows.append(
                [
                    data.tp_sizes_gb[i],
                    data.tp_latencies_ms[i],
                    iso_rdma_stats["p50"] if iso_rdma_stats["p50"] > 0 else None,
                    iso_rdma_stats["p90"] if iso_rdma_stats["p90"] > 0 else None,
                    data.tp_mean_bws[i],
                    iso_rdma_bw,
                    read_size if read_size > 0 else None,
                    read_ms if read_ms > 0 else None,
                    iso_read_p50 if iso_read_p50 > 0 else None,
                    iso_read_stats["p90"] if iso_read_stats["p90"] > 0 else None,
                    read_bw,
                    iso_read_bw,
                    write_size if write_size > 0 else None,
                    write_ms if write_ms > 0 else None,
                    iso_write_p50 if iso_write_p50 > 0 else None,
                    iso_write_stats["p90"] if iso_write_stats["p90"] > 0 else None,
                    write_bw,
                    iso_write_bw,
                ]
            )
        logger.info(
            f"Iteration {iter_ix + 1}/{self.n_iters}\n{tabulate(table_rows, headers=headers, floatfmt='.3f', missingval='-')}"
        )

        if iter_ix == self.n_iters - 1:
            self._print_per_rank_breakdown(
                data.tp_starts_by_ranks,
                data.tp_ends_by_ranks,
                data.storage_read_by_ranks,
                data.storage_write_by_ranks,
                data.isolated_rdma_stats_by_ranks,
            )

    def _print_per_rank_breakdown(
        self,
        tp_starts_by_ranks,
        tp_ends_by_ranks,
        storage_read_by_ranks,
        storage_write_by_ranks,
        isolated_rdma_stats_by_ranks,
    ):
        """Print per-rank performance breakdown (rank 0 only, last iteration)."""
        logger.info("Per-rank performance breakdown:")
        for tp_idx, tp in enumerate(self.traffic_patterns):
            rank_headers = [
                "Rank",
                "RDMA (GB)",
                "RDMA BW",
                "Iso BW",
                "Read (GB)",
                "Read BW",
                "Write (GB)",
                "Write BW",
            ]
            rank_data = []
            for rank in range(self.world_size):
                rdma_start = tp_starts_by_ranks[rank][tp_idx]
                rdma_end = tp_ends_by_ranks[rank][tp_idx]
                rdma_sec = (rdma_end - rdma_start) if rdma_start and rdma_end else 0
                iso_rdma_sec = isolated_rdma_stats_by_ranks[rank][tp_idx]["p50"]
                read_sec = storage_read_by_ranks[rank][tp_idx]
                write_sec = storage_write_by_ranks[rank][tp_idx]

                rdma_size_gb = (
                    tp.total_src_size(rank) * 1e-9 if rank in tp.senders_ranks() else 0
                )
                rdma_bw = (rdma_size_gb / rdma_sec) if rdma_sec > 0 else None
                iso_rdma_bw = (
                    (rdma_size_gb / iso_rdma_sec) if iso_rdma_sec > 0 else None
                )

                read_size_gb = (
                    (tp.storage_ops[rank].read_size * 1e-9)
                    if tp.storage_ops and rank in tp.storage_ops
                    else 0
                )
                read_bw = (read_size_gb / read_sec) if read_sec > 0 else None

                write_size_gb = (
                    (tp.storage_ops[rank].write_size * 1e-9)
                    if tp.storage_ops and rank in tp.storage_ops
                    else 0
                )
                write_bw = (write_size_gb / write_sec) if write_sec > 0 else None

                if any([rdma_bw, iso_rdma_bw, read_bw, write_bw]):
                    rank_data.append(
                        [
                            rank,
                            rdma_size_gb if rdma_size_gb > 0 else None,
                            rdma_bw,
                            iso_rdma_bw,
                            read_size_gb if read_size_gb > 0 else None,
                            read_bw,
                            write_size_gb if write_size_gb > 0 else None,
                            write_bw,
                        ]
                    )

            if rank_data:
                logger.info(
                    f"TP {tp_idx}:\n{tabulate(rank_data, headers=rank_headers, floatfmt='.3f', missingval='-')}"
                )

    # =========================================================================
    # MAIN RUN METHOD
    # =========================================================================

    def run(
        self,
        verify_buffers: bool = False,
        print_recv_buffers: bool = False,
        json_output_path: Optional[str] = None,
    ):
        """
        Args:
            verify_buffers: Whether to verify buffer contents after transfer
            print_recv_buffers: Whether to print receive buffer contents
            json_output_path: Path to save results in JSON format

        Returns:
            None. Results are logged, and written to json_output_path if given.

        This method initializes and executes multiple traffic patterns simultaneously,
        measures their performance, and optionally verifies the results.
        """
        logger.debug("[Rank %d] Running sequential CT perftest", self.my_rank)

        # Built before the try so the finally block can always read the handle
        # lists, even if setup (_init_buffers/_prepare_storage) raises.
        state = RunState()

        try:
            self._setup(state, verify_buffers)
            self._run_isolated_phase(state)
            self._run_workload_phase(state, verify_buffers, print_recv_buffers)
            self._postprocess(state, json_output_path)
        finally:
            self._teardown(state)

    def _setup(self, state: RunState, verify_buffers: bool = False) -> None:
        """Check that all ranks are alive, then allocate buffers and handles."""
        # Health check: fail fast (30s) if any ranks crashed at startup
        logger.info(
            "[Rank %d] Health check: verifying all %d ranks are alive...",
            self.my_rank,
            self.world_size,
        )
        try:
            dist_rt.barrier(timeout_sec=30)
            if self.my_rank == 0:
                logger.info(
                    "[Rank 0] Health check passed: all %d ranks are alive",
                    self.world_size,
                )
        except TimeoutError as e:
            logger.error(
                "[Rank %d] Health check FAILED: some ranks did not start. %s",
                self.my_rank,
                e,
            )
            raise RuntimeError(
                f"Health check failed: not all {self.world_size} ranks started. Check node health and container mounts."
            ) from e

        self._init_buffers()
        # Only exchange metadata if we have RDMA traffic patterns
        if self._has_rdma:
            self._share_md()
        if isinstance(self._storage_backend, FilesystemBackend):
            # Reused storage files only need their read region prefilled
            # again when the data is going to be checked.
            self._storage_backend.refresh_reused_read_region = verify_buffers
        self._prepare_storage()

        state.results = {
            "iterations_results": [],
            "metadata": {
                "ts": time.time(),
                "iters": [{} for _ in range(self.n_iters)],
                "storage_enabled": self._has_storage,
            },
        }

        s = time.time()
        logger.info("[Rank %d] Preparing TPs", self.my_rank)
        for i, tp in enumerate(self.traffic_patterns):
            handles, send_bufs, recv_bufs = self._prepare_tp(tp)
            state.tp_bufs.append((send_bufs, recv_bufs))
            state.tp_handles.append(handles)

        state.results["metadata"]["prepare_tp_time"] = time.time() - s

        if verify_buffers:
            # Outside prepare_tp_time: only verify runs pay for the markers.
            self._mark_all_recv_bufs_unwritten(
                [recv_bufs for _, recv_bufs in state.tp_bufs]
            )

        state.storage_read_handles = [
            self._prepare_storage_read(i) for i in range(len(self.traffic_patterns))
        ]
        state.storage_write_handles = [
            self._prepare_storage_write(i) for i in range(len(self.traffic_patterns))
        ]

    def _run_isolated_phase(self, state: RunState) -> None:
        """Warm up, then measure every pattern alone, without contention."""
        self._run_warmup(
            state.tp_handles, state.storage_read_handles, state.storage_write_handles
        )

        # Isolated mode -  Measure SOL for every matrix
        logger.info(
            "[Rank %d] Running isolated benchmark (to measure perf without noise)",
            self.my_rank,
        )
        my_isolated_read_stats: List[Dict] = [
            self._EMPTY_STATS.copy() for _ in state.tp_handles
        ]
        my_isolated_write_stats: List[Dict] = [
            self._EMPTY_STATS.copy() for _ in state.tp_handles
        ]

        state.results["metadata"]["sol_calculation_ts"] = time.time()

        my_isolated_rdma_stats = self._run_isolated_rdma_benchmark(state.tp_handles)

        # Barrier: sync all ranks after isolated RDMA, before storage benchmarks
        # This ensures non-senders (who skipped RDMA) wait for senders to finish
        dist_rt.barrier()

        # Isolated storage read/write measurements
        if self._has_storage:
            # _run_isolated_storage_benchmark() runs a per-TP dist_rt.barrier()
            # over ALL ranks, so whether to call it must be decided identically
            # on every rank. Derive it from the globally-replicated traffic
            # patterns, NOT this rank's local handles: gating on per-rank
            # handles makes ranks without storage skip the call and deadlocks
            # the barrier (mirrors the unconditional isolated RDMA benchmark).
            has_reads = any(
                op.read_size > 0
                for tp in self.traffic_patterns
                if tp.storage_ops
                for op in tp.storage_ops.values()
            )
            has_writes = any(
                op.write_size > 0
                for tp in self.traffic_patterns
                if tp.storage_ops
                for op in tp.storage_ops.values()
            )

            if has_reads:
                logger.info(
                    "[Rank %d] Running isolated storage read benchmark",
                    self.my_rank,
                )
                my_isolated_read_stats = self._run_isolated_storage_benchmark(
                    state.storage_read_handles, "read"
                )

            if has_writes:
                logger.info(
                    "[Rank %d] Running isolated storage write benchmark",
                    self.my_rank,
                )
                my_isolated_write_stats = self._run_isolated_storage_benchmark(
                    state.storage_write_handles, "write"
                )

        # Barrier: sync all ranks after isolated benchmarks
        # Only first rank runs isolated storage, others wait here
        if self.my_rank == 0:
            logger.info(
                "[Rank 0] Isolated benchmarks complete, syncing with other ranks"
            )
        # The isolated storage benchmarks run on a single rank only, so on a
        # slow filesystem they can legitimately take several minutes. Use a
        # generous timeout instead of no timeout, so one dead rank cannot
        # hang the whole job forever.
        dist_rt.barrier(timeout_sec=3600)

        # Store isolated results
        state.isolated_rdma_stats_by_ranks = dist_rt.allgather_obj(
            my_isolated_rdma_stats
        )
        state.isolated_read_stats_by_ranks = dist_rt.allgather_obj(
            my_isolated_read_stats
        )
        state.isolated_write_stats_by_ranks = dist_rt.allgather_obj(
            my_isolated_write_stats
        )

        # Process isolated stats per TP - aggregate across ranks
        for i in range(len(self.traffic_patterns)):
            state.isolated_rdma_stats_ms.append(
                self._aggregate_stats(state.isolated_rdma_stats_by_ranks, i)
            )
            state.isolated_read_stats_ms.append(
                self._aggregate_stats(state.isolated_read_stats_by_ranks, i)
            )
            state.isolated_write_stats_ms.append(
                self._aggregate_stats(state.isolated_write_stats_by_ranks, i)
            )

    def _run_workload_phase(
        self,
        state: RunState,
        verify_buffers: bool,
        print_recv_buffers: bool,
    ) -> None:
        """Run every iteration with all patterns together, then gather timings."""
        # Clear stale notifications from isolated RDMA benchmark before workload
        # (Isolated RDMA sends notifications but receivers don't consume them)
        self._clear_stale_notifications()
        dist_rt.barrier()  # Ensure all ranks have cleared before workload starts

        logger.info("[Rank %d] Running workload benchmark", self.my_rank)

        # Workload mode - Measure perf of the matrices while running the full workload
        # Phase 1: Run all iterations, collecting local timing data
        # (allgather is deferred to after all iterations to minimize etcd overhead)
        all_local_timings: list[dict] = []

        for iter_ix in range(self.n_iters):
            logger.debug(
                "[Rank %d] Running iteration %d/%d",
                self.my_rank,
                iter_ix + 1,
                self.n_iters,
            )
            iter_metadata = state.results["metadata"]["iters"][iter_ix]

            tp_starts: list[float | None] = [None] * len(state.tp_handles)
            tp_ends: list[float | None] = [None] * len(state.tp_handles)
            storage_read_times: list[float] = [0.0] * len(state.tp_handles)
            storage_write_times: list[float] = [0.0] * len(state.tp_handles)
            storage_read_starts: list[float | None] = [None] * len(state.tp_handles)
            storage_read_ends: list[float | None] = [None] * len(state.tp_handles)
            dist_rt.barrier()

            iter_metadata["start_ts"] = time.time()
            for tp_ix, handles in enumerate(state.tp_handles):
                tp = self.traffic_patterns[tp_ix]

                if self.my_rank not in tp.all_participating_ranks():
                    continue

                self._barrier_tp(tp)

                # Both compute sleeps now run inside _execute_workload_tp, so
                # they land between the right I/O phases.
                tp_result = self._execute_workload_tp(
                    iter_ix,
                    tp_ix,
                    tp,
                    handles,
                    state.storage_read_handles[tp_ix],
                    state.storage_write_handles[tp_ix],
                )
                tp_starts[tp_ix] = tp_result["rdma_start"]
                tp_ends[tp_ix] = tp_result["rdma_end"]
                storage_read_times[tp_ix] = tp_result["read_time"]
                storage_write_times[tp_ix] = tp_result["write_time"]
                storage_read_starts[tp_ix] = tp_result["read_start"]
                storage_read_ends[tp_ix] = tp_result["read_end"]

            iter_metadata["tps_start_ts"] = tp_starts.copy()
            iter_metadata["tps_end_ts"] = tp_ends.copy()

            # Store local timing for batch gathering later
            all_local_timings.append(
                {
                    "tp_starts": tp_starts,
                    "tp_ends": tp_ends,
                    "storage_read_times": storage_read_times,
                    "storage_write_times": storage_write_times,
                    "storage_read_starts": storage_read_starts,
                    "storage_read_ends": storage_read_ends,
                }
            )

            if verify_buffers:
                for i, tp in enumerate(self.traffic_patterns):
                    # Storage-only TPs have no RDMA matrix to validate.
                    if not tp.has_rdma():
                        continue
                    send_bufs, recv_bufs = state.tp_bufs[i]
                    self._verify_tp(tp, recv_bufs, print_recv_buffers)

        # Phase 2: Single batch allgather of all iterations' timing data
        # (replaces 6 * n_iters allgather calls with 1 total)
        state.all_ranks_timings = dist_rt.allgather_obj(all_local_timings)

    def _postprocess(self, state: RunState, json_output_path: Optional[str]) -> None:
        """Turn the gathered timings into tables, and save the JSON report."""
        all_ranks_timings = state.all_ranks_timings

        # Pre-compute constant values across iterations
        tp_sizes_gb = [
            self._get_tp_total_size(tp) / 1e9 for tp in self.traffic_patterns
        ]
        storage_read_sizes_gb: list[float] = []
        storage_write_sizes_gb: list[float] = []
        for tp in self.traffic_patterns:
            read_total = 0
            write_total = 0
            if tp.storage_ops:
                for ops in tp.storage_ops.values():
                    read_total += ops.read_size
                    write_total += ops.write_size
            storage_read_sizes_gb.append(read_total / 1e9)
            storage_write_sizes_gb.append(write_total / 1e9)

        # Phase 3: Post-process all iterations with cross-rank data
        for iter_ix in range(self.n_iters):
            # Reconstruct per-rank data for this iteration
            tp_starts_by_ranks = [
                all_ranks_timings[r][iter_ix]["tp_starts"]
                for r in range(self.world_size)
            ]
            tp_ends_by_ranks = [
                all_ranks_timings[r][iter_ix]["tp_ends"] for r in range(self.world_size)
            ]
            storage_read_by_ranks = [
                all_ranks_timings[r][iter_ix]["storage_read_times"]
                for r in range(self.world_size)
            ]
            storage_write_by_ranks = [
                all_ranks_timings[r][iter_ix]["storage_write_times"]
                for r in range(self.world_size)
            ]
            storage_read_starts_by_ranks = [
                all_ranks_timings[r][iter_ix]["storage_read_starts"]
                for r in range(self.world_size)
            ]
            storage_read_ends_by_ranks = [
                all_ranks_timings[r][iter_ix]["storage_read_ends"]
                for r in range(self.world_size)
            ]

            tp_latencies_ms: list[float | None] = []
            tp_mean_bws: list[float] = []
            storage_read_max_ms: list[float] = []
            storage_write_max_ms: list[float] = []

            for i, tp in enumerate(self.traffic_patterns):
                starts = [
                    tp_starts_by_ranks[rank][i] for rank in range(self.world_size)
                ]
                ends = [tp_ends_by_ranks[rank][i] for rank in range(self.world_size)]
                starts = [x for x in starts if x is not None]
                ends = [x for x in ends if x is not None]

                read_times = [
                    storage_read_by_ranks[r][i]
                    for r in range(self.world_size)
                    if storage_read_by_ranks[r][i] > 0
                ]
                write_times = [
                    storage_write_by_ranks[r][i]
                    for r in range(self.world_size)
                    if storage_write_by_ranks[r][i] > 0
                ]
                storage_read_max_ms.append(max(read_times) * 1e3 if read_times else 0.0)
                storage_write_max_ms.append(
                    max(write_times) * 1e3 if write_times else 0.0
                )

                tp_mean_bw = 0.0
                if not ends or not starts:
                    tp_latencies_ms.append(None)
                else:
                    tp_latencies_ms.append((max(ends) - min(starts)) * 1e3)

                    senders = tp.senders_ranks()
                    for rank in senders:
                        rank_start = tp_starts_by_ranks[rank][i]
                        rank_end = tp_ends_by_ranks[rank][i]
                        if not rank_start or not rank_end:
                            raise ValueError(
                                f"Rank {rank} has no start or end time, but participated in TP, this is not normal."
                            )
                        tp_mean_bw += (
                            tp.total_src_size(rank) * 1e-9 / (rank_end - rank_start)
                        )

                    if senders:
                        tp_mean_bw /= len(senders)
                tp_mean_bws.append(tp_mean_bw)

            self._print_iteration_results(
                iter_ix,
                IterationReportData(
                    tp_sizes_gb=tp_sizes_gb,
                    tp_latencies_ms=tp_latencies_ms,
                    storage_read_max_ms=storage_read_max_ms,
                    storage_write_max_ms=storage_write_max_ms,
                    storage_read_sizes_gb=storage_read_sizes_gb,
                    storage_write_sizes_gb=storage_write_sizes_gb,
                    isolated_rdma_stats_ms=state.isolated_rdma_stats_ms,
                    isolated_read_stats_ms=state.isolated_read_stats_ms,
                    isolated_write_stats_ms=state.isolated_write_stats_ms,
                    isolated_rdma_stats_by_ranks=state.isolated_rdma_stats_by_ranks,
                    isolated_read_stats_by_ranks=state.isolated_read_stats_by_ranks,
                    isolated_write_stats_by_ranks=state.isolated_write_stats_by_ranks,
                    tp_mean_bws=tp_mean_bws,
                    tp_starts_by_ranks=tp_starts_by_ranks,
                    tp_ends_by_ranks=tp_ends_by_ranks,
                    storage_read_by_ranks=storage_read_by_ranks,
                    storage_write_by_ranks=storage_write_by_ranks,
                ),
            )

            iter_results = []
            for i, tp in enumerate(self.traffic_patterns):
                starts = [
                    x
                    for x in (tp_starts_by_ranks[r][i] for r in range(self.world_size))
                    if x is not None
                ]
                ends = [
                    x
                    for x in (tp_ends_by_ranks[r][i] for r in range(self.world_size))
                    if x is not None
                ]
                stor_starts = [
                    storage_read_starts_by_ranks[r][i]
                    for r in range(self.world_size)
                    if storage_read_starts_by_ranks[r][i] is not None
                ]
                stor_ends = [
                    storage_read_ends_by_ranks[r][i]
                    for r in range(self.world_size)
                    if storage_read_ends_by_ranks[r][i] is not None
                ]
                iter_results.append(
                    {
                        "size": tp_sizes_gb[i],
                        "latency": tp_latencies_ms[i],
                        "isolated_rdma_p50_ms": state.isolated_rdma_stats_ms[i]["p50"],
                        "isolated_rdma_p90_ms": state.isolated_rdma_stats_ms[i]["p90"],
                        "isolated_rdma_p99_ms": state.isolated_rdma_stats_ms[i]["p99"],
                        "isolated_rdma_min_ms": state.isolated_rdma_stats_ms[i]["min"],
                        "isolated_rdma_max_ms": state.isolated_rdma_stats_ms[i]["max"],
                        "num_senders": len(tp.senders_ranks()),
                        "mean_bw": tp_mean_bws[i],
                        "min_start_ts": min(starts) if starts else None,
                        "max_end_ts": max(ends) if ends else None,
                        "storage_read_max_ms": storage_read_max_ms[i],
                        "storage_write_max_ms": storage_write_max_ms[i],
                        "storage_read_start_ts": (
                            min(stor_starts) if stor_starts else None
                        ),
                        "storage_read_end_ts": (max(stor_ends) if stor_ends else None),
                        "isolated_read_p50_ms": state.isolated_read_stats_ms[i]["p50"],
                        "isolated_read_p90_ms": state.isolated_read_stats_ms[i]["p90"],
                        "isolated_read_p99_ms": state.isolated_read_stats_ms[i]["p99"],
                        "isolated_read_min_ms": state.isolated_read_stats_ms[i]["min"],
                        "isolated_read_max_ms": state.isolated_read_stats_ms[i]["max"],
                        "isolated_write_p50_ms": state.isolated_write_stats_ms[i][
                            "p50"
                        ],
                        "isolated_write_p90_ms": state.isolated_write_stats_ms[i][
                            "p90"
                        ],
                        "isolated_write_p99_ms": state.isolated_write_stats_ms[i][
                            "p99"
                        ],
                        "isolated_write_min_ms": state.isolated_write_stats_ms[i][
                            "min"
                        ],
                        "isolated_write_max_ms": state.isolated_write_stats_ms[i][
                            "max"
                        ],
                        "storage_read_size_gb": storage_read_sizes_gb[i],
                        "storage_write_size_gb": storage_write_sizes_gb[i],
                    }
                )
            state.results["iterations_results"].append(iter_results)

        state.results["metadata"]["finished_ts"] = time.time()
        if json_output_path and self.my_rank == 0:
            logger.info("Saving results to %s", json_output_path)
            with open(json_output_path, "w") as f:
                # Use default=str to handle Path objects
                json.dump(state.results, f, default=str)

    def _teardown(self, state: RunState) -> None:
        """Release handles, buffers and the storage backend. Always runs."""
        # Cleanup: always release handles and close backends, even on exception
        logger.info("[Rank %d] Cleaning up resources", self.my_rank)
        all_handles = [
            h
            for hs in state.tp_handles
            + state.storage_read_handles
            + state.storage_write_handles
            for h in hs
        ]
        if all_handles:
            # _destroy() runs _destroy_buffers() as a side-effect.
            self._destroy(all_handles)
        else:
            # Storage-only runs allocate buffers but never go through
            # the handle teardown path, so the buffers would leak if
            # we didn't explicitly destroy them.
            self._destroy_buffers()

        if self._storage_backend:
            self._storage_backend.close()
