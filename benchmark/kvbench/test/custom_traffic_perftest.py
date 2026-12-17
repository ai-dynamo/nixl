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

import logging
import os
import time
from test.traffic_pattern import TrafficPattern
from typing import Optional, Tuple

import numpy as np
import torch
from runtime.etcd_rt import etcd_dist_utils as dist_rt
from tabulate import tabulate

from nixl._api import nixl_agent
from nixl.logging import get_logger

logger = get_logger(__name__)

BUFFER_ALIGNMENT = 4096  # 4K alignment for O_DIRECT

# Round names used as the notification-tag suffix. Warmup and the isolated
# benchmark send notifications that no receiver consumes, so without a suffix
# they are indistinguishable from workload notifications and a receiver can
# consume one of them instead of the notification it is actually waiting for.
ROUND_WARMUP = "warmup"
ROUND_ISOLATED = "isolated"


def workload_round(iter_ix: int) -> str:
    """Round name for one workload iteration."""
    return f"wl{iter_ix}"


def notif_tag(tp_id: int, src_rank: int, dst_rank: int, round_tag: str) -> bytes:
    """Build the notification tag for one transfer in one round.

    Sender and receiver must build this the same way, so both sides call this
    helper rather than formatting the string themselves.
    """
    return f"{tp_id}_{src_rank}_{dst_rank}_{round_tag}".encode()


def rank_fill_byte(rank: int) -> int:
    """Byte a rank writes into its send buffers.

    The receiver checks it with --verify-buffers to tell which rank the data
    came from. It is the same byte the storage backend prefills a rank's files
    with, so data read from storage into a send buffer carries it too.
    """
    return rank % 256


def recv_unwritten_byte(src_rank: int) -> int:
    """Byte a receive chunk holds before src_rank's data lands in it.

    It differs from rank_fill_byte(src_rank), so a chunk the transfer never
    wrote fails --verify-buffers instead of passing (rank 0's fill byte is 0,
    the same as a fresh zeroed buffer).
    """
    return (rank_fill_byte(src_rank) + 1) % 256


def fill_tensor_bytes(tensor: "torch.Tensor", value: int) -> None:
    """Set every byte of tensor to value (0 to 255), whatever its dtype.

    fill_ is async on the current CUDA stream and NIXL reads the pointer
    without ordering against it, so a CUDA fill is finished before returning.
    """
    tensor.view(torch.uint8).fill_(value)
    if tensor.is_cuda:
        torch.cuda.synchronize(tensor.device)


def allocate_aligned_buffer(
    size: int,
    device: torch.device,
    alignment: int = BUFFER_ALIGNMENT,
    fill_value: int = 0,
    dtype: torch.dtype = torch.int8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Allocate a buffer with guaranteed alignment.

    Args:
        size: Desired buffer size in bytes
        device: Torch device (cpu or cuda)
        alignment: Required alignment in bytes (default 4K for O_DIRECT)
        fill_value: Value to fill buffer with
        dtype: Torch dtype for buffer

    Returns:
        Tuple of (raw_buffer, aligned_view) where aligned_view is a slice
        of raw_buffer starting at an aligned address.
    """
    # `size` and `alignment` are in BYTES; tensor indexing is in ELEMENTS.
    # Convert via dtype's element size so non-int8 dtypes don't silently
    # over-/under-shoot the requested byte count.
    itemsize = torch.empty(0, dtype=dtype).element_size()
    assert (
        size % itemsize == 0
    ), f"size={size} must be a multiple of dtype itemsize={itemsize}"
    assert (
        alignment % itemsize == 0
    ), f"alignment={alignment} must be a multiple of dtype itemsize={itemsize}"

    # Over-allocate by alignment-1 bytes so we can always find an aligned start.
    alloc_bytes = size + alignment - 1
    alloc_elems = (alloc_bytes + itemsize - 1) // itemsize
    raw_buf = torch.full((alloc_elems,), fill_value, dtype=dtype, device=device)

    # Find aligned BYTE offset within the buffer, then convert to element index.
    raw_ptr = raw_buf.data_ptr()
    align_offset_bytes = (alignment - (raw_ptr % alignment)) % alignment
    align_offset_elems = align_offset_bytes // itemsize
    size_elems = size // itemsize

    # Create aligned view (element indices).
    aligned_buf = raw_buf[align_offset_elems : align_offset_elems + size_elems]

    # Verify alignment
    aligned_ptr = aligned_buf.data_ptr()
    assert (
        aligned_ptr % alignment == 0
    ), f"Buffer not aligned: ptr={aligned_ptr:#x}, alignment={alignment}"

    logger.debug(
        "Buffer aligned: raw_ptr=%#x, aligned_ptr=%#x, offset_bytes=%d",
        raw_ptr,
        aligned_ptr,
        align_offset_bytes,
    )

    return raw_buf, aligned_buf


class NixlHandle:
    """Base class for NIXL transfer handles."""

    def __init__(self, handle):
        self.handle = handle

    def __str__(self):
        return "NixlHandle"


class RDMAHandle(NixlHandle):
    """Handle for RDMA transfers to a remote rank."""

    def __init__(self, handle, remote_rank, traffic_pattern):
        super().__init__(handle)
        self.remote_rank = remote_rank
        self.tp = traffic_pattern

    def __str__(self):
        return f"RDMA→rank:{self.remote_rank}"


class StorageXferHandle(NixlHandle):
    """Handle for storage I/O transfer operations."""

    def __init__(self, handle, file_path: str, operation: str):
        super().__init__(handle)
        self.file_path = file_path
        self.operation = operation  # "read" or "write"

    def __str__(self):
        return f"Storage:{self.operation}:{self.file_path}"


class NixlBuffer:
    """Can be sharded. Allocates 4K-aligned buffers for O_DIRECT compatibility.

    When using get_chunk(), offsets should be pre-aligned using align_up().
    Use aligned_total_size() to calculate buffer size when chunks need alignment.
    """

    ALIGNMENT = BUFFER_ALIGNMENT

    @staticmethod
    def align_up(value: int, alignment: int = BUFFER_ALIGNMENT) -> int:
        """Round up value to next alignment boundary."""
        return ((value + alignment - 1) // alignment) * alignment

    @staticmethod
    def aligned_total_size(
        chunk_sizes: list[int], alignment: int = BUFFER_ALIGNMENT
    ) -> int:
        """Calculate total buffer size needed for aligned chunks.

        Each chunk starts at an aligned offset, so we need padding between chunks.
        Example: chunks [5000, 3000] with 4K alignment needs:
          - Chunk 0: offset=0, size=5000
          - Chunk 1: offset=8192 (next 4K boundary after 5000), size=3000
          - Total: 8192 + 3000 = 11192, rounded up to 12288
        """
        if not chunk_sizes:
            return 0
        offset = 0
        for size in chunk_sizes:
            if size > 0:
                # Align current offset before placing chunk
                offset = NixlBuffer.align_up(offset, alignment)
                offset += size
        # Final size aligned
        return NixlBuffer.align_up(offset, alignment)

    def __init__(
        self,
        size: int,
        mem_type: str,
        nixl_agent: nixl_agent,
        shards=1,
        fill_value=0,
        dtype: torch.dtype = torch.int8,
        backends: (
            list[str] | None
        ) = None,  # Additional backends to register with (e.g., ["POSIX"])
    ):
        self.nixl_agent = nixl_agent
        self._backends = backends
        if mem_type in ("cuda", "vram"):
            device = torch.device("cuda")
        elif mem_type in ("cpu", "dram"):
            device = torch.device("cpu")
        else:
            raise ValueError(f"Unsupported memory type: {mem_type}")

        if shards > 1:
            raise ValueError("Sharding is not supported yet")

        # 4K align the buffer size
        size = self.align_up(size, self.ALIGNMENT)
        self.size = size

        logger.debug(
            "[Rank %d] Initializing NixlBuffer with size %d, device %s, shards %d, fill_value %d",
            dist_rt.get_rank(),
            size,
            device,
            shards,
            fill_value,
        )

        # Allocate aligned buffer
        self._raw_buf, self.buf = allocate_aligned_buffer(
            size, device, self.ALIGNMENT, fill_value, dtype
        )

        logger.debug(
            "[Rank %d] Registering memory for buffer %s",
            dist_rt.get_rank(),
            self.buf,
        )
        self.reg_descs = nixl_agent.get_reg_descs(self.buf)
        # First register with default backend (UCX for RDMA)
        assert (
            nixl_agent.register_memory(self.reg_descs) is not None
        ), "Failed to register memory"
        # Also register with additional backends if specified (e.g., POSIX for storage)
        if self._backends:
            # If the backend registration fails, deregister the default one we
            # already made so we don't leak the registration.
            try:
                assert (
                    nixl_agent.register_memory(self.reg_descs, backends=self._backends)
                    is not None
                ), f"Failed to register memory with backends {self._backends}"
            except Exception:
                nixl_agent.deregister_memory(self.reg_descs)
                raise

    def get_chunk(
        self, size: int, offset: int, check_alignment: bool = True
    ) -> torch.Tensor:
        """Get a chunk of the buffer at the specified offset.

        Args:
            size: Size of the chunk in bytes
            offset: Offset into the buffer (should be aligned for O_DIRECT)
            check_alignment: If True, warn if offset is not aligned

        Returns:
            Tensor slice of the buffer

        Raises:
            ValueError: If chunk would exceed buffer bounds
        """
        if offset + size > self.size:
            raise ValueError(
                f"Chunk out of bounds: offset={offset} + size={size} = {offset + size} > buffer_size={self.size}"
            )
        if check_alignment and offset % self.ALIGNMENT != 0:
            logger.warning(
                "Chunk offset %d is not %d-byte aligned. This may cause performance issues with O_DIRECT.",
                offset,
                self.ALIGNMENT,
            )
        # size/offset are in BYTES; index in ELEMENTS via dtype itemsize.
        itemsize = self.buf.element_size()
        assert (
            offset % itemsize == 0 and size % itemsize == 0
        ), f"offset={offset}/size={size} must be multiples of itemsize={itemsize}"
        start = offset // itemsize
        return self.buf[start : start + size // itemsize]

    def fill_bytes(self, value: int) -> None:
        """Set every byte of the buffer to value (0 to 255), whatever its dtype."""
        fill_tensor_bytes(self.buf, value)

    def destroy(self):
        # Deregister from additional backends first
        if self._backends:
            self.nixl_agent.deregister_memory(self.reg_descs, backends=self._backends)
        # Deregister from default backend
        self.nixl_agent.deregister_memory(self.reg_descs)
        # Delete the raw buffer (buf is just a view into it)
        was_cuda = self._raw_buf.is_cuda
        del self.buf
        del self._raw_buf
        if was_cuda:
            torch.cuda.empty_cache()


class CTPerftest:
    def __init__(
        self, traffic_pattern: TrafficPattern, iters: int = 1, warmup_iters: int = 0
    ):
        """
        Args:
            traffic_pattern: The communication pattern to test
            iters: Number of test iterations
            warmup_iters: Number of warmup iterations before timing
        """
        self.my_rank = dist_rt.get_rank()
        self.world_size = dist_rt.get_world_size()
        self.traffic_pattern = traffic_pattern
        self.iters = iters
        self.warmup_iters = warmup_iters

        self.nixl_agent = nixl_agent(f"{self.my_rank}")

        if (
            not os.environ.get("CUDA_VISIBLE_DEVICES")
            and self.traffic_pattern.mem_type == "cuda"
        ):
            logger.warning(
                "Cuda buffers detected, but the env var CUDA_VISIBLE_DEVICES is not set, this will cause every process in the same host to use the same GPU device."
            )

        # Initialize the buffers with aligned size calculation.
        # One big send and recv buffer is used for all transfers, chunked per destination.
        # Buffer must be large enough for aligned chunks (padding between chunks).
        tp = self.traffic_pattern
        if tp.matrix is not None:
            # Get individual chunk sizes for aligned total calculation
            send_sizes = [
                int(tp.matrix[self.my_rank][dst]) for dst in range(tp.matrix.shape[1])
            ]
            recv_sizes = [
                int(tp.matrix[src][self.my_rank]) for src in range(tp.matrix.shape[0])
            ]
            send_total = NixlBuffer.aligned_total_size(send_sizes)
            recv_total = NixlBuffer.aligned_total_size(recv_sizes)
        else:
            send_total = recv_total = 0

        self.send_buf: NixlBuffer = NixlBuffer(
            send_total,
            mem_type=tp.mem_type,
            nixl_agent=self.nixl_agent,
            dtype=tp.dtype,
        )
        self.send_buf.fill_bytes(rank_fill_byte(self.my_rank))
        self.recv_buf: NixlBuffer = NixlBuffer(
            recv_total,
            mem_type=tp.mem_type,
            nixl_agent=self.nixl_agent,
            dtype=tp.dtype,
        )

        self._check_tp_config(traffic_pattern)
        # Storage-only patterns don't go through UCX; only assert when
        # there's RDMA traffic to set up.
        if traffic_pattern.has_rdma():
            assert (
                "UCX" in self.nixl_agent.get_plugin_list()
            ), "UCX plugin is not loaded"

    def _barrier_tp(self, tp: TrafficPattern, senders_only=True, include_storage=True):
        """Barrier for a traffic pattern (participating ranks only).

        Args:
            tp: The traffic pattern
            senders_only: If True, only RDMA senders. If False, all RDMA participants.
            include_storage: If True, also include ranks with storage ops.
        """
        if senders_only:
            ranks = set(tp.senders_ranks())
        else:
            ranks = set(tp.senders_ranks() + tp.receivers_ranks())

        # Include storage ranks if requested
        if include_storage and tp.storage_ops:
            ranks.update(tp.storage_ops.keys())

        if ranks:
            dist_rt.barrier(list(ranks))

    def _share_md(self) -> None:
        """Share agent metadata between all ranks. (Need to be run after registering buffers)"""
        # Storage-only patterns have no remote peers to talk to. Skipping
        # the metadata exchange both saves time and avoids requiring UCX.
        # Only CTPerftest binds a single self.traffic_pattern; SequentialCTPerftest
        # holds many patterns and gates this call on self._has_rdma instead, so
        # tolerate the attribute being absent there.
        single_tp = getattr(self, "traffic_pattern", None)
        if single_tp is not None and not single_tp.has_rdma():
            logger.debug(
                "[Rank %d] Storage-only pattern, skipping metadata exchange",
                self.my_rank,
            )
            return
        # Skip remote metadata when running single-rank or when no remote-capable backend is available
        if self.world_size == 1:
            logger.debug(
                "[Rank %d] Single-rank run, skipping metadata exchange", self.my_rank
            )
            return
        logger.debug("[Rank %d] Getting local agent metadata...", self.my_rank)
        try:
            md = self.nixl_agent.get_agent_metadata()
        except Exception as e:
            # RDMA metadata is required at this point (storage-only and
            # single-rank runs already returned above). Failing here and
            # continuing would leave remote agents unregistered and break
            # transfer initialization later, so surface the error now.
            logger.error(
                "[Rank %d] Failed to get local agent metadata: %s",
                self.my_rank,
                e,
            )
            raise

        logger.debug("[Rank %d] Exchanging metadata with all ranks...", self.my_rank)
        mds = dist_rt.allgather_obj(md)

        agent_names = []
        for other_rank, metadata in enumerate(mds):
            if other_rank == self.my_rank:
                agent_names.append(f"{other_rank}(local)")
                continue
            logger.debug(
                "[Rank %d] Adding remote agent: rank %d", self.my_rank, other_rank
            )
            self.nixl_agent.add_remote_agent(metadata)
            agent_names.append(f"{other_rank}")

        logger.info(
            "[Rank %d] Metadata exchange complete. Agents: [%s]",
            self.my_rank,
            ", ".join(agent_names),
        )
        dist_rt.barrier()

    def _share_recv_buf_descs(self, my_recv_bufs: list[Optional[torch.Tensor]]) -> list:
        """Share receive buffer descriptors between all ranks, in alltoall style.
        Args:
            my_recv_bufs: List of receive buffers for current rank
        Returns:
            List of buffer descriptors from all ranks
        """
        xfer_descs = [
            self.nixl_agent.get_xfer_descs(buf) if buf is not None else None
            for buf in my_recv_bufs
        ]

        my_recv_bufs_serdes = [
            self.nixl_agent.get_serialized_descs(xfer_descs)
            for xfer_descs in xfer_descs
        ]

        dst_bufs_serdes = dist_rt.alltoall_obj(my_recv_bufs_serdes)

        dst_bufs_descs = [
            self.nixl_agent.deserialize_descs(serdes) for serdes in dst_bufs_serdes
        ]
        return dst_bufs_descs

    def _get_bufs(self, tp: TrafficPattern):
        """Returns lists of buffers where bufs[i] is the send/recv buffer for rank i.

        Chunks are placed at aligned offsets for O_DIRECT compatibility.
        """
        send_bufs = [None for _ in range(self.world_size)]
        recv_bufs = [None for _ in range(self.world_size)]

        # No RDMA buffers needed if no matrix (storage-only pattern)
        if tp.matrix is None:
            return send_bufs, recv_bufs

        send_offset = recv_offset = 0

        for other_rank in range(self.world_size):
            send_size = tp.matrix[self.my_rank][other_rank]
            recv_size = tp.matrix[other_rank][self.my_rank]
            send_buf = recv_buf = None
            if send_size > 0:
                # Align offset before getting chunk
                send_offset = NixlBuffer.align_up(send_offset)
                send_buf = self.send_buf.get_chunk(send_size, send_offset)
                send_offset += send_size
            if recv_size > 0:
                # Align offset before getting chunk
                recv_offset = NixlBuffer.align_up(recv_offset)
                recv_buf = self.recv_buf.get_chunk(recv_size, recv_offset)
                recv_offset += recv_size

            send_bufs[other_rank] = send_buf
            recv_bufs[other_rank] = recv_buf

        return send_bufs, recv_bufs

    @staticmethod
    def _mark_recv_bufs_unwritten(recv_bufs: list[Optional[torch.Tensor]]) -> None:
        """Fill each receive chunk with a byte its sender never writes.

        Only needed for --verify-buffers, so a chunk no transfer wrote fails
        the check. Callers run it outside the timed setup and transfer loops.
        """
        for src_rank, recv_buf in enumerate(recv_bufs):
            if recv_buf is not None:
                fill_tensor_bytes(recv_buf, recv_unwritten_byte(src_rank))

    def _mark_all_recv_bufs_unwritten(
        self, recv_bufs_per_tp: list[list[Optional[torch.Tensor]]]
    ) -> None:
        """Mark every receive chunk, then wait for all ranks to do the same.

        Receive descriptors are already shared, so without the barrier a fast
        sender could write a chunk before its receiver marks it, and the
        marker would overwrite the delivered data.
        """
        for recv_bufs in recv_bufs_per_tp:
            self._mark_recv_bufs_unwritten(recv_bufs)
        dist_rt.barrier()

    def _prepare_tp(
        self, tp: TrafficPattern
    ) -> Tuple[
        list[NixlHandle], list[Optional[torch.Tensor]], list[Optional[torch.Tensor]]
    ]:
        """Timing everything in this function because it takes a lot of time"""

        send_bufs, recv_bufs = self._get_bufs(tp)

        # Storage-only TP: no RDMA handles to build, and the collective
        # _share_recv_buf_descs() alltoall would require UCX. Bail early
        # so storage-only runs don't drag in the RDMA-only path.
        if not tp.has_rdma():
            return [], send_bufs, recv_bufs

        logger.debug("[Rank %d] Sharing recv buf descs", self.my_rank)
        dst_bufs_descs = self._share_recv_buf_descs(recv_bufs)

        handles: list[NixlHandle] = []
        for other, buf in enumerate(send_bufs):
            if buf is None:
                continue

            xfer_desc = self.nixl_agent.get_xfer_descs(buf)

            logger.debug(
                "[Rank %d] Initializing xfer for %d - xfer desc: %s, dst buf desc: %s",
                self.my_rank,
                other,
                xfer_desc,
                dst_bufs_descs[other],
            )
            # Default notification tag, with no round suffix. _run_tp() replaces
            # it per transfer when a round_tag is given; ct-perftest does not
            # pass one and keeps this tag.
            handle = self.nixl_agent.initialize_xfer(
                "WRITE",
                xfer_desc,
                dst_bufs_descs[other],
                f"{other}",
                f"{tp.id}_{self.my_rank}_{other}",
            )
            handles.append(RDMAHandle(handle, other, tp))

        return handles, send_bufs, recv_bufs

    def _run_tp(
        self,
        handles: list[NixlHandle],
        blocking=False,
        round_tag: Optional[str] = None,
    ) -> list:
        """Post every handle, optionally stamping a per-round notification tag.

        Args:
            handles: Handles to post.
            blocking: If True, wait for all of them to complete.
            round_tag: Round name (warmup, isolated, one workload iteration).
                When given, RDMA transfers carry "<base>_<round_tag>" instead of
                the tag baked in at initialize_xfer(), so a receiver can tell
                rounds apart and never consumes a leftover notification from an
                earlier round. Storage handles send no notification and ignore
                it. nixl_agent.transfer() accepts a per-call notification
                message, so this needs no change to handle setup.
        """
        pending = []
        for h in handles:
            logger.debug("[Rank %d] Transfer: %s", self.my_rank, h)
            notif_msg = b""
            if round_tag is not None and isinstance(h, RDMAHandle):
                notif_msg = notif_tag(h.tp.id, self.my_rank, h.remote_rank, round_tag)
            status = self.nixl_agent.transfer(h.handle, notif_msg)
            assert status != "ERR", "Transfer failed"
            if status != "DONE":
                pending.append(h)

        logger.debug(
            "[Rank %d] Transfer: %d handles initiated, %d pending, blocking=%s",
            self.my_rank,
            len(handles),
            len(pending),
            blocking,
        )

        if not blocking:
            return pending
        else:
            self._wait(pending)
            return []

    def _wait(self, handles: list[NixlHandle]):
        """Wait for transfers to complete using in-place swap-remove."""
        if not handles:
            return
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[Rank %d] Waiting for %d handles to complete...",
                self.my_rank,
                len(handles),
            )
        # Make a mutable copy to avoid modifying caller's list
        remaining = list(handles)
        poll_count = 0
        while remaining:
            i = 0
            while i < len(remaining):
                state = self.nixl_agent.check_xfer_state(remaining[i].handle)
                if state == "ERR":
                    raise RuntimeError(
                        f"[Rank {self.my_rank}] Transfer {remaining[i]} got to Error state."
                    )
                if state == "DONE":
                    # Swap-remove: O(1) removal without shifting
                    remaining[i] = remaining[-1]
                    remaining.pop()
                else:
                    i += 1
            poll_count += 1
            if remaining:
                time.sleep(0)  # yield CPU timeslice

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[Rank %d] All handles completed (polled %d times)",
                self.my_rank,
                poll_count,
            )

    def _destroy(self, handles: list[NixlHandle]):
        logger.debug("[Rank %d] Releasing XFER handles", self.my_rank)
        for handle in handles:
            self.nixl_agent.release_xfer_handle(handle.handle)

        logger.debug("[Rank %d] Removing remote agents", self.my_rank)
        for other_rank in range(self.world_size):
            if other_rank == self.my_rank:
                continue
            self.nixl_agent.remove_remote_agent(f"{other_rank}")

        self._destroy_buffers()

    def _destroy_buffers(self):
        logger.debug("[Rank %d] Destroying buffers", self.my_rank)
        self.send_buf.destroy()
        self.recv_buf.destroy()

    def _check_tp_config(self, tp: TrafficPattern):
        # Matrix size should be world * world (if matrix exists)
        if tp.matrix is not None:
            assert tp.matrix.shape == (
                self.world_size,
                self.world_size,
            ), f"Matrix size is not the same as world size, got {tp.matrix.shape}, world_size={self.world_size}"
        elif not tp.storage_ops:
            raise ValueError(
                "Traffic pattern must have either RDMA matrix or storage ops"
            )

    def _verify_tp(
        self,
        tp: TrafficPattern,
        recv_bufs: list[Optional[torch.Tensor]],
        print_recv_buffers: bool = False,
    ):
        for r, recv_buf in enumerate(recv_bufs):
            if recv_buf is None:
                if tp.matrix[r][self.my_rank] > 0:
                    logger.error(
                        f"Rank {self.my_rank} expected {tp.matrix[r][self.my_rank]} bytes from rank {r}, but got 0"
                    )
                    raise RuntimeError("Buffer verification failed")
                continue

            if print_recv_buffers:
                logger.info("Recv buffer %d:\n%s", r, recv_buf)

            # recv_buf is the chunk rank r wrote into: it has to hold
            # matrix[r][my_rank] bytes, each one r's fill byte.
            recv_bytes = recv_buf.view(torch.uint8)
            expected_size = int(tp.matrix[r][self.my_rank])
            assert (
                recv_bytes.numel() == expected_size
            ), f"Recv buffer from rank {r} holds {recv_bytes.numel()} bytes, expected matrix[{r}][{self.my_rank}] = {expected_size}"
            expected_byte = rank_fill_byte(r)
            assert torch.all(
                recv_bytes == expected_byte
            ), f"Recv buffer from rank {r} is not all {expected_byte}, got {recv_bytes}"

    def _get_tp_total_size(self, tp: TrafficPattern) -> int:
        """Return total size of matrix in bytes (0 if no matrix)"""
        if tp.matrix is None:
            return 0
        return np.sum(tp.matrix, axis=(0, 1)) * tp.dtype.itemsize

    def run(
        self, verify_buffers: bool = False, print_recv_buffers: bool = False
    ) -> float:
        """Execute the performance test.

        Args:
            verify_buffers: Whether to verify buffer contents after transfer
            print_recv_buffers: Whether to print receive buffer contents

        Returns:
            Total execution time in seconds
        """
        logger.debug("[Rank %d] Running CT perftest", self.my_rank)
        self._share_md()

        handles, send_bufs, recv_bufs = self._prepare_tp(self.traffic_pattern)
        if verify_buffers:
            self._mark_all_recv_bufs_unwritten([recv_bufs])

        for _ in range(self.warmup_iters):
            pending_handles = self._run_tp(handles)
            self._wait(pending_handles)

        start = time.time()
        for i in range(self.iters):
            pending_handles = self._run_tp(handles)
            self._wait(pending_handles)
        end = time.time()

        # Metrics report
        start_times = dist_rt.allgather_obj(start)
        end_times = dist_rt.allgather_obj(end)

        global_time = max(end_times) - min(start_times)
        avg_time_per_iter_sec = global_time / self.iters

        total_size_gb = self._get_tp_total_size(self.traffic_pattern) / 1e9

        # Print metrics as a table
        if self.my_rank == 0:
            headers = [
                "Iters",
                "Total time (s)",
                "Avg latency/iter (s)",
                "Total size (GB)",
            ]
            data = [
                [
                    self.iters,
                    global_time,
                    avg_time_per_iter_sec,
                    total_size_gb,
                ]
            ]
            logger.info(
                "Performance metrics:\n%s",
                tabulate(data, headers=headers, floatfmt=".6f"),
            )

        if verify_buffers:
            self._verify_tp(self.traffic_pattern, recv_bufs, print_recv_buffers)

        # Destroy
        self._destroy(handles)

        return end - start
