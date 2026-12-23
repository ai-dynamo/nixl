# SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This file incorporates material from the DeepSeek project, licensed under the MIT License.
# The modifications made by NVIDIA are licensed under the Apache License, Version 2.0.
#
# SPDX-License-Identifier: MIT AND Apache-2.0

import functools
import uuid
from abc import ABC, abstractmethod
from typing import Dict, List, NamedTuple, Optional, Sequence, Set, Tuple, Union

import torch
import torch.distributed as dist

# noinspection PyUnresolvedReferences
from .. import _C

# noinspection PyUnresolvedReferences
from .._C import EventHandle
from ..utils.event import EventOverlap
from ..utils.nixl_bootstrap import exchange_records
from ..utils.nixl_fabric import inspect_fabric_device
from ..utils.nixl_topology import (
    _MODE_NAMES,
    _mode_code,
    build_rank_mapping,
    masks_of,
    mode_of,
)
from .handle import EPHandle


class _RuntimeArgs(NamedTuple):
    """Common positional arguments in native constructor order."""

    allow_multiple_reduction: bool
    use_fp8_dispatch: bool
    prefer_overlap_with_compute: bool
    num_cpu_timeout_secs: int
    num_gpu_timeout_secs: int
    explicitly_destroy: bool
    max_num_scaleout_ranks: int
    max_num_scaleup_ranks: int
    world_rank: int
    num_channels: int
    agent_name_prefix: str
    num_experts_per_rank: int
    num_launch_sms: int
    num_max_tokens_per_rank: int
    hidden: int
    num_topk: int
    num_zero_copy_slots: int


class _BufferBase(ABC):
    """Shared local runtime, peer discovery, topology and dispatch metadata."""

    def __init__(
        self,
        world_rank: int,
        max_num_scaleout_ranks: int,
        max_num_scaleup_ranks: int,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_experts_per_rank: int,
        num_topk: int,
        *,
        use_fp8_dispatch: bool,
        deterministic: bool,
        allow_multiple_reduction: bool,
        prefer_overlap_with_compute: bool,
        store: dist.Store,
        num_cpu_timeout_secs: int,
        num_gpu_timeout_secs: int,
        explicitly_destroy: bool,
        num_launch_sms: int,
        num_zero_copy_slots: int,
        num_channels: int,
    ):
        if store is None:
            raise ValueError(f"{type(self).__name__} requires a Store at construction")
        if (
            any(
                type(value) is not int
                for value in (world_rank, max_num_scaleout_ranks, max_num_scaleup_ranks)
            )
            or max_num_scaleout_ranks <= 0
            or max_num_scaleup_ranks <= 0
            or not 0 <= world_rank < max_num_scaleout_ranks * max_num_scaleup_ranks
        ):
            raise ValueError(
                "world_rank must lie in the declared maximum world, whose dimensions must be positive integers"
            )
        if type(num_experts_per_rank) is not int or num_experts_per_rank <= 0:
            raise ValueError("num_experts_per_rank must be a positive integer")
        if (
            type(num_launch_sms) is not int
            or not 2 <= num_launch_sms <= 64
            or num_launch_sms % 2
        ):
            raise ValueError("num_launch_sms must be an even integer between 2 and 64")
        min_channels = 1 if max_num_scaleout_ranks == 1 else 2
        if type(num_channels) is not int or not min_channels <= num_channels <= 64:
            raise ValueError(
                f"num_channels must be an integer between {min_channels} and 64"
            )
        self._validate_buffer_size_options(num_topk, num_zero_copy_slots)
        self._num_launch_sms = num_launch_sms
        self.num_experts_per_rank = num_experts_per_rank
        self.world_rank = world_rank
        self.max_num_scaleout_ranks = max_num_scaleout_ranks
        self.max_num_scaleup_ranks = max_num_scaleup_ranks
        self._prepared_mapping = {world_rank: 0}
        self._fabric_record: Optional[dict] = None
        self._fabric_records: Dict[int, dict] = {}
        self.allow_multiple_reduction = allow_multiple_reduction
        self.prefer_overlap_with_compute = prefer_overlap_with_compute
        self.deterministic = deterministic
        self.store = store
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.explicitly_destroy = explicitly_destroy
        args = _RuntimeArgs(
            allow_multiple_reduction,
            use_fp8_dispatch,
            prefer_overlap_with_compute,
            num_cpu_timeout_secs,
            num_gpu_timeout_secs,
            self.explicitly_destroy,
            max_num_scaleout_ranks,
            max_num_scaleup_ranks,
            world_rank,
            num_channels,
            uuid.uuid4().hex,
            num_experts_per_rank,
            num_launch_sms,
            num_max_tokens_per_rank,
            hidden,
            num_topk,
            num_zero_copy_slots,
        )
        self.runtime = self.create_runtime(args)
        self.num_bytes = self.runtime.num_bytes
        # Complete local initialization before callers use the buffer on another stream.
        torch.cuda.synchronize()

    @abstractmethod
    def create_runtime(self, args: _RuntimeArgs):
        """Construct the native runtime with the additional arguments for this buffer."""

    @property
    def num_launch_sms(self) -> int:
        """The fixed main dispatch/combine block count selected at construction."""
        return self._num_launch_sms

    def destroy(self) -> None:
        """Release this rank's runtime locally; requires `explicitly_destroy=True` at construction.

        Drain the old world and complete its host rendezvous before destruction.
        Peers must no longer access this buffer; other ranks need not call `destroy`.
        Cleanup failures are logged as warnings; the buffer cannot be reused after this call.
        """
        assert self.explicitly_destroy

        if self.runtime is not None:
            self.runtime.destroy()
            self.runtime = None  # Cannot use anymore

    @classmethod
    def _validate_buffer_size_options(
        cls, num_topk: int, num_zero_copy_slots: int
    ) -> None:
        if type(num_topk) is not int or not 1 <= num_topk <= 32:
            raise ValueError("num_topk must be an integer between 1 and 32")
        if type(num_zero_copy_slots) is not int or num_zero_copy_slots < 0:
            raise ValueError("num_zero_copy_slots must be a nonnegative integer")

    @classmethod
    def _get_buffer_size_hint(
        cls,
        max_num_scaleout_ranks: int,
        max_num_scaleup_ranks: int,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_topk: int,
        *,
        use_fp8_dispatch: bool,
        allow_multiple_reduction: bool,
        num_zero_copy_slots: int,
        role_args: Tuple,
    ) -> int:
        cls._validate_buffer_size_options(num_topk, num_zero_copy_slots)
        return _C.calculate_elastic_buffer_size(
            max_num_scaleout_ranks,
            max_num_scaleup_ranks,
            num_max_tokens_per_rank,
            hidden,
            num_topk,
            use_fp8_dispatch,
            allow_multiple_reduction,
            num_zero_copy_slots,
            *role_args,
        )

    def read_profile(self) -> Dict[str, torch.Tensor]:
        """Read and clear diagnostic timestamps; requires NIXL_EP_ADAPTIVE_PROFILE=1 before library initialization.

        Returns a mapping from native phase names to CPU int64 tensors indexed by [block, warp].
        Values are device global-timer nanoseconds; zero means that writer did not reach that phase.
        This call synchronizes the device and completes the reset before returning; it cannot run during capture.
        Discard warm-up samples with one read, then run one isolated dispatch/combine pair or graph replay per read.
        Instrumented phase boundaries are diagnostic samples, not uninstrumented kernel completion times.
        """
        timestamps, names = self.runtime.read_profile()
        return {name: timestamps[index] for index, name in enumerate(names)}

    def barrier(
        self, use_comm_stream: bool = True, with_cpu_sync: bool = False
    ) -> None:
        """
        Drain outstanding transport operations and barrier across the active ranks, optionally synchronizing the CPU.

        Arguments:
            use_comm_stream: whether to use the communication stream (otherwise uses the current compute stream).
            with_cpu_sync: whether to also call `cudaDeviceSynchronize` before and after the barrier.
        """
        self.runtime.barrier(use_comm_stream, with_cpu_sync)

    @staticmethod
    def capture() -> EventHandle:
        """Capture a CUDA event on the current stream."""
        return EventHandle()

    def get_comm_stream(self) -> torch.Stream:
        """Return the buffer's communication stream."""
        ts: torch.Stream = self.runtime.get_comm_stream()
        return torch.cuda.Stream(
            stream_id=ts.stream_id,
            device_index=ts.device_index,
            device_type=ts.device_type,
        )

    def _connect_ranks(
        self,
        world_ranks: List[int],
        store: Optional[dist.Store],
        key_prefix: str,
        timeout_secs: float,
        *,
        connected: Set[int],
        extra: Tuple = (),
        validate=None,
    ):
        """Exchange metadata and commit prepared state only after native setup succeeds."""
        store = self.store if store is None else store
        peers = set(world_ranks)
        if len(peers) != len(world_ranks):
            raise ValueError("Connect each new peer once")
        for rank in peers:
            if (
                not 0 <= rank < self.max_num_scaleout_ranks * self.max_num_scaleup_ranks
                or rank == self.world_rank
            ):
                raise ValueError(
                    "Connected ranks must be other ranks within the declared maximum world"
                )
        if self._fabric_record is None:
            self._fabric_record = inspect_fabric_device()
        known = {
            rank: evidence
            for rank, evidence in self._fabric_records.items()
            if rank in connected
        }
        known[self.world_rank] = self._fabric_record
        snapshot = {
            rank: slot
            for rank, slot in self._prepared_mapping.items()
            if connected and rank in known
        }
        connection_id = uuid.uuid4().hex
        with exchange_records(
            store,
            self.world_rank,
            world_ranks,
            (
                self.runtime.get_local_agent_name(),
                self.runtime.get_local_peer_info(),
                snapshot,
                known,
                self.runtime.get_local_metadata(),
                connection_id,
                *extra,
            ),
            key_prefix=key_prefix,
            timeout_seconds=timeout_secs,
        ) as records:
            snapshots = [snapshot]
            for record in records.values():
                peer_mapping, peer_records = record[2:4]
                snapshots.append(peer_mapping)
                for rank, evidence in peer_records.items():
                    if rank in known and known[rank] != evidence:
                        raise ValueError(
                            "Conflicting GPU discovery records; retire the old peer before reconnecting"
                        )
                    known[rank] = evidence
            mapping = build_rank_mapping(
                known,
                snapshots,
                self.max_num_scaleout_ranks,
                self.max_num_scaleup_ranks,
            )
            peer_fields = {rank: record[6:] for rank, record in records.items()}
            peer_fields[self.world_rank] = extra
            if any(peer_fields.values()) and not all(peer_fields.values()):
                raise ValueError(
                    "Cannot mix regular EP and AFD endpoints in a connection round"
                )
            result = (
                validate(peer_fields, mapping, self.max_num_scaleup_ranks)
                if validate
                else None
            )
            world_to_slot = [-1] * (
                self.max_num_scaleout_ranks * self.max_num_scaleup_ranks
            )
            for rank, slot in mapping.items():
                world_to_slot[rank] = slot
            self.runtime.connect_ranks(
                list(world_ranks),
                [records[rank][0] for rank in world_ranks],
                [tuple(records[rank][1]) for rank in world_ranks],
                world_to_slot,
                [records[rank][4] for rank in world_ranks],
                connection_id,
                [records[rank][5] for rank in world_ranks],
            )
            self._prepared_mapping = mapping
            self._fabric_records = known
            return result

    def disconnect_ranks(self, world_ranks: List[int]) -> None:
        """
        Exclude departing peers and retire their connections outside capture, after draining the old world and a host rendezvous.
        Every retained group member must retire each departing rank; departing ranks must retire all their peers.
        Complete retirement across the group before the next connection round.
        An active caller's remaining ranks must form a product of domains and positions; the mode follows that world.
        An inactive caller only retires connections, preserving its membership descriptor. An empty list does nothing.
        A live rank sitting a world out is only excluded with `set_active_ranks`.
        """
        world_ranks = list(world_ranks)
        if not world_ranks:
            return
        active = self.get_active_ranks()
        if self.world_rank in active:
            self._update_topology(
                active_ranks=sorted(set(active) - set(world_ranks)),
                disconnect_ranks=world_ranks,
            )
        else:
            self._update_topology(disconnect_ranks=world_ranks)
        for rank in world_ranks:
            self._fabric_records.pop(rank, None)

    def get_connected_ranks(self) -> List[int]:
        """World ranks of the connected peers (this rank excluded)."""
        return list(self.runtime.get_connected_ranks())

    def _masks_of(self, active_ranks: Sequence[int]) -> Tuple[int, int]:
        return masks_of(
            active_ranks, self._prepared_mapping, self.max_num_scaleup_ranks
        )

    def _update_topology(
        self,
        *,
        active_ranks: Optional[Sequence[int]] = None,
        disconnect_ranks: Sequence[int] = (),
        attention_ranks: Sequence[int] = (),
        ffn_ranks: Sequence[int] = (),
    ) -> None:
        scaleout_mask, scaleup_mask = (
            self._masks_of(active_ranks)
            if active_ranks is not None
            else self._get_topology_masks()
        )
        # The position mask crosses the extension as 64-bit words (a whole NVL72 domain needs more than 64 bits)
        words = [
            (scaleup_mask >> (64 * i)) & ((1 << 64) - 1)
            for i in range(max(1, (scaleup_mask.bit_length() + 63) // 64))
        ]
        self.runtime.update_topology_masks(
            _mode_code(mode_of(scaleout_mask)),
            scaleout_mask,
            words,
            disconnect_ranks,
            attention_ranks,
            ffn_ranks,
        )

    def _get_topology_masks(self) -> Tuple[int, int]:
        """Committed `(scaleout_mask, scaleup_mask)`: bit d / bit k denotes an active domain / position."""
        scaleout_mask, words = self.runtime.get_topology_masks()
        return scaleout_mask, sum(int(w) << (64 * i) for i, w in enumerate(words))

    def get_active_ranks(self) -> List[int]:
        """The world ranks of the committed active ranks, sorted."""
        return list(self.runtime.get_active_ranks())

    def _get_mode(self) -> str:
        """The committed communication mode."""
        return _MODE_NAMES[self.runtime.get_mode()]

    def _dispatch(
        self,
        x: torch.Tensor,
        sf: Optional[torch.Tensor],
        topk_idx: torch.Tensor,
        topk_weights: Optional[torch.Tensor],
        *,
        num_max_tokens_per_rank: int,
        expert_alignment: int,
        do_expand: bool,
        cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
        previous_event: Optional[EventHandle] = None,
        previous_event_before_epilogue: Optional[EventHandle] = None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
        do_handle_copy: bool = False,
        do_cpu_sync: bool = False,
        do_zero_padding: bool = False,
        use_tma_aligned_col_major_sf: bool = False,
        allow_zero_copy: bool = False,
        zero_copy_slot: int = 0,
        sort_received: bool = True,
    ) -> Tuple[
        Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        EPHandle,
        EventOverlap,
    ]:
        """Dispatch prepared tensors and build the handle for the matching combine."""
        (
            recv_x,
            recv_sf,
            recv_topk_idx,
            recv_topk_weights,
            cloned_topk_idx,
            num_recv_tokens,
            num_recv_tokens_per_expert_list,
            psum_num_recv_tokens_per_scaleup_rank,
            psum_num_recv_tokens_per_expert,
            num_unaligned_recv_tokens_per_expert,
            recv_src_metadata,
            token_metadata_at_forward,
            channel_linked_list,
            event,
        ) = self.runtime.dispatch(
            x,
            sf,
            topk_idx,
            topk_weights,
            cumulative_local_expert_recv_stats,
            num_max_tokens_per_rank,
            expert_alignment,
            previous_event,
            previous_event_before_epilogue,
            async_with_compute_stream,
            allocate_on_comm_stream,
            do_handle_copy,
            do_cpu_sync,
            do_expand,
            do_zero_padding,
            use_tma_aligned_col_major_sf,
            allow_zero_copy,
            zero_copy_slot,
        )
        handle = EPHandle(
            do_expand,
            expert_alignment,
            num_max_tokens_per_rank,
            cloned_topk_idx if cloned_topk_idx is not None else topk_idx,
            num_recv_tokens,
            num_recv_tokens_per_expert_list,
            psum_num_recv_tokens_per_scaleup_rank,
            psum_num_recv_tokens_per_expert,
            num_unaligned_recv_tokens_per_expert,
            recv_src_metadata,
            token_metadata_at_forward,
            channel_linked_list,
        )

        event_overlap = EventOverlap(event)

        if self.deterministic and sort_received:
            epilogue = functools.partial(
                handle.deterministic_sort,
                recv_x,
                recv_sf,
                recv_topk_idx,
                recv_topk_weights,
                _remap_channel_linked_list=self._get_mode() == "hybrid",
            )
            (
                event_overlap.register_hook_after_wait(epilogue)
                if async_with_compute_stream
                else epilogue()
            )

        # Packed NVFP4 codes use uint8, with four scale bytes per native int32.
        if x.dtype == torch.uint8 and recv_sf is not None:
            recv_sf = recv_sf.view(torch.float8_e4m3fn)
        recv_x = (recv_x, recv_sf) if recv_sf is not None else recv_x

        return recv_x, recv_topk_idx, recv_topk_weights, handle, event_overlap

    @staticmethod
    def _unpack_bias(
        bias: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        bias_0, bias_1 = None, None
        if isinstance(bias, torch.Tensor):
            bias_0 = bias
        elif isinstance(bias, tuple):
            assert len(bias) == 2
            bias_0, bias_1 = bias
        elif bias is not None:
            raise TypeError("bias must be a Tensor, a pair of Tensors, or None")
        return bias_0, bias_1

    def _combine(
        self,
        x: torch.Tensor,
        handle: EPHandle,
        bias: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]],
        *,
        previous_event: Optional[EventHandle] = None,
        previous_event_before_epilogue: Optional[EventHandle] = None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
        recv_count_is_exact: bool,
        out: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, EventOverlap]:
        bias_0, bias_1 = self._unpack_bias(bias)
        output, event = self.runtime.combine(
            x,
            bias_0,
            bias_1,
            handle.recv_src_metadata,
            handle.topk_idx,
            handle.psum_num_recv_tokens_per_scaleup_rank,
            handle.token_metadata_at_forward,
            handle.channel_linked_list,
            recv_count_is_exact,
            handle.num_max_tokens_per_rank,
            previous_event,
            previous_event_before_epilogue,
            async_with_compute_stream,
            allocate_on_comm_stream,
            handle.do_expand,
            out,
        )
        return output, EventOverlap(event)
