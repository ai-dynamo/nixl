# SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This file incorporates material from the DeepSeek project, licensed under the MIT License.
# The modifications made by NVIDIA are licensed under the Apache License, Version 2.0.
#
# SPDX-License-Identifier: MIT AND Apache-2.0

from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist

from .. import _C
from .._C import EventHandle, _BufferConfig
from ..utils.envs import check_torch_deterministic
from ..utils.event import EventOverlap
from ._base import _BufferBase
from .handle import EPHandle


class _AFDRole(str, Enum):
    ATTENTION = "attention"
    FFN = "ffn"


_AFD_LAYOUT_FIELDS = (
    "allow_multiple_reduction",
    "hidden",
    "num_topk",
    "num_experts_per_rank",
    "num_max_tokens_per_rank",
)


def _require_both_roles(roles):
    if set(roles.values()) != set(_AFDRole):
        raise ValueError("AFD requires both attention and FFN endpoints")


def _validate_afd_records(peers, mapping, max_positions):
    if any(
        len(info) != 5 + len(_AFD_LAYOUT_FIELDS) or type(info[2]) is not bool
        for info in peers.values()
    ):
        raise ValueError("Invalid AFD connection record")
    roles = {rank: _AFDRole(info[0]) for rank, info in peers.items()}
    _require_both_roles(roles)
    if len({info[1] for info in peers.values()}) != 1:
        raise ValueError("AFD endpoints must use the same dispatch format")
    if len({info[2] for info in peers.values()}) != 1:
        raise ValueError("AFD endpoints must use the same with_weights setting")
    for index, field in enumerate(_AFD_LAYOUT_FIELDS, start=5):
        values = {rank: info[index] for rank, info in peers.items()}
        if len(set(values.values())) != 1:
            raise ValueError(f"Incompatible AFD {field} by rank: {values}")
    # Only hybrid dispatch indexes the remote relay inbox by channel.
    if len({mapping[rank] // max_positions for rank in peers}) > 1:
        layouts = {rank: info[3:5] for rank, info in peers.items()}
        if len(set(layouts.values())) != 1:
            raise ValueError(
                f"Incompatible hybrid AFD (dispatch channels, launch SMs) by rank: {layouts}"
            )
    return roles


class _AFDBufferBase(_BufferBase):
    """Shared construction, sizing and fixed membership for AFD endpoints."""

    _role: _AFDRole

    def __init__(
        self, *, dispatch_format: str, with_weights: bool, max_peer_ranks: int, **kwargs
    ):
        if type(with_weights) is not bool:
            raise TypeError("with_weights must be a boolean")
        self._dispatch_format = dispatch_format
        self._with_weights = with_weights
        self._max_peer_ranks = max_peer_ranks
        # Compare the settings used to construct the native buffer on every connection round.
        self._layout = tuple(kwargs[field] for field in _AFD_LAYOUT_FIELDS)
        self._afd_roles: Dict[int, _AFDRole] = {}
        super().__init__(num_zero_copy_slots=0, **kwargs)

    @classmethod
    def _role_args(cls, max_num_ranks: int, max_peer_ranks: int):
        limit = max_num_ranks - 1
        if type(max_peer_ranks) is not int:
            raise TypeError("AFD rank limit must be an integer")
        if cls._role == _AFDRole.ATTENTION:
            return _C.AFDRole.ATTENTION, limit, max_peer_ranks
        return _C.AFDRole.FFN, max_peer_ranks, limit

    def create_runtime(self, config: _BufferConfig):
        role, attention, ffn = self._role_args(
            self.max_num_scaleout_ranks * self.max_num_scaleup_ranks,
            self._max_peer_ranks,
        )
        return _C.AFDBuffer(
            config, role, self._dispatch_format, attention, ffn, self._with_weights
        )

    @property
    def with_weights(self) -> bool:
        """Whether all endpoints exchange routing weights on this buffer."""
        return self.runtime.with_weights

    @classmethod
    def _get_afd_buffer_size_hint(
        cls,
        max_num_scaleout_ranks: int,
        max_num_scaleup_ranks: int,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_topk: int,
        dispatch_format: str,
        max_peer_ranks: int,
        allow_multiple_reduction: bool,
    ) -> int:
        shape = cls._make_buffer_shape(
            max_num_scaleout_ranks,
            max_num_scaleup_ranks,
            num_max_tokens_per_rank,
            hidden,
            num_topk,
            allow_multiple_reduction,
            num_zero_copy_slots=0,
        )
        role, attention, ffn = cls._role_args(
            max_num_scaleout_ranks * max_num_scaleup_ranks, max_peer_ranks
        )
        return _C.AFDBuffer.get_buffer_size_hint(
            shape, role, dispatch_format, attention, ffn
        )

    def _afd_dispatch_channels(self):
        return self.runtime.get_afd_dispatch_channels()

    def connect_ranks(
        self,
        world_ranks: List[int],
        store: Optional[dist.Store] = None,
        key_prefix: str = "NIXL_EP",
        timeout_secs: float = 120.0,
    ) -> None:
        """Connect the complete set of other attention and FFN ranks in one round."""
        connected = set(self.get_connected_ranks())
        world_ranks = [rank for rank in world_ranks if rank not in connected]
        if not world_ranks:
            return
        if connected:
            raise ValueError(
                "AFD peers must connect together in one round with fixed membership"
            )
        self._afd_roles = self._connect_ranks(
            world_ranks,
            store,
            key_prefix,
            timeout_secs,
            connected=connected,
            extra=(
                self._role.value,
                self._dispatch_format,
                self.with_weights,
                self._afd_dispatch_channels(),
                self.num_launch_sms,
                *self._layout,
            ),
            validate=_validate_afd_records,
        )

    def disconnect_ranks(self, world_ranks: List[int]) -> None:
        """Retire peers before activation.

        The remaining roster can activate if it includes both roles and forms
        a valid topology. Retire all peers before starting a new connection round.
        """
        world_ranks = list(world_ranks)
        if world_ranks and self.runtime.is_activated:
            raise ValueError("AFD membership is fixed after activation")
        super().disconnect_ranks(world_ranks)
        for rank in world_ranks:
            self._afd_roles.pop(rank, None)

    def set_active_ranks(self, active_ranks: Sequence[int]) -> None:
        """Activate the complete connected roster. Repeating the same activation is safe."""
        if sorted(active_ranks) != sorted(self._afd_roles):
            raise ValueError("AFD membership is fixed to the connected role roster")
        if self.runtime.is_activated:
            return
        _require_both_roles(self._afd_roles)
        attention = sorted(
            rank for rank, role in self._afd_roles.items() if role == _AFDRole.ATTENTION
        )
        ffn = sorted(
            rank for rank, role in self._afd_roles.items() if role == _AFDRole.FFN
        )
        self._update_topology(active_ranks=active_ranks, rosters=(attention, ffn))

    def _resolve_dispatch_bucket(
        self, bucket: Optional[int], num_tokens: int = 0
    ) -> int:
        bucket = self.num_max_tokens_per_rank if bucket is None else bucket
        if not 0 < bucket <= self.num_max_tokens_per_rank or num_tokens > bucket:
            raise ValueError("AFD token bucket outside configured capacity")
        return bucket

    def _validate_combine_handle(self, handle: EPHandle) -> None:
        if not 0 < handle.num_max_tokens_per_rank <= self.num_max_tokens_per_rank:
            raise ValueError("AFD token bucket outside configured capacity")


class AFDAttentionBuffer(_AFDBufferBase):
    """Send tokens to FFN experts and reduce their replies in input order.

    Connect all peers in one round, activate the complete roster and keep at most
    one exchange outstanding per buffer.
    """

    _role = _AFDRole.ATTENTION

    def __init__(
        self,
        world_rank: int,
        max_num_scaleout_ranks: int,
        max_num_scaleup_ranks: int,
        max_ffn_ranks: int,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_experts_per_rank: int,
        num_topk: int,
        *,
        store: dist.Store,
        dispatch_format: str = "bf16",
        with_weights: bool = False,
        allow_multiple_reduction: bool = True,
        prefer_overlap_with_compute: bool = True,
        num_cpu_timeout_secs: int = 300,
        num_gpu_timeout_secs: int = 100,
        explicitly_destroy: bool = False,
        num_launch_sms: int = 24,
        num_channels: int = 64,
    ):
        """Initialize the Attention endpoint locally.

        `max_ffn_ranks` limits the number of FFN destinations.
        The limit must be between 1 and the maximum world size minus one.
        Set `with_weights=True` on all endpoints to send routing weights on every dispatch.
        Match the hidden size, top-k, expert slots per FFN, token capacity,
        dispatch format and reduction setting across all endpoints. Hidden size must
        be divisible by 256. Supported formats are bf16, fp8, fp8_ue8m0, fp8_unscaled
        and nvfp4. Store, stream and timeout options follow `ElasticBuffer`.
        """
        super().__init__(
            world_rank=world_rank,
            max_num_scaleout_ranks=max_num_scaleout_ranks,
            max_num_scaleup_ranks=max_num_scaleup_ranks,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            hidden=hidden,
            num_experts_per_rank=num_experts_per_rank,
            num_topk=num_topk,
            store=store,
            dispatch_format=dispatch_format,
            with_weights=with_weights,
            max_peer_ranks=max_ffn_ranks,
            deterministic=False,
            allow_multiple_reduction=allow_multiple_reduction,
            prefer_overlap_with_compute=prefer_overlap_with_compute,
            num_cpu_timeout_secs=num_cpu_timeout_secs,
            num_gpu_timeout_secs=num_gpu_timeout_secs,
            explicitly_destroy=explicitly_destroy,
            num_launch_sms=num_launch_sms,
            num_channels=num_channels,
        )

    @classmethod
    def get_buffer_size_hint(
        cls,
        max_num_scaleout_ranks: int,
        max_num_scaleup_ranks: int,
        max_ffn_ranks: int,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_topk: int,
        *,
        dispatch_format: str = "bf16",
        allow_multiple_reduction: bool = True,
    ) -> int:
        """Return the Attention allocation in bytes, excluding workspace.

        Use the same `max_ffn_ranks` as in the constructor.
        Direct-only buffers reserve `min(max_ffn_ranks, num_topk)` reply slots per
        token with multiple reduction enabled and `num_topk` slots otherwise.
        Hybrid-capable buffers reserve space for the full declared topology.
        """
        return cls._get_afd_buffer_size_hint(
            max_num_scaleout_ranks,
            max_num_scaleup_ranks,
            num_max_tokens_per_rank,
            hidden,
            num_topk,
            dispatch_format,
            max_ffn_ranks,
            allow_multiple_reduction,
        )

    def dispatch_send(
        self,
        x,
        topk_idx,
        topk_weights=None,
        *,
        num_max_tokens_per_rank=None,
        do_expand=False,
        do_handle_copy: bool = True,
        previous_event: Optional[EventHandle] = None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> Tuple[EPHandle, EventOverlap]:
        """
        Send attention tokens to the selected FFN experts.

        Arguments:
            x: `[num_tokens, hidden]` activations or a pair of activations and scales in the
                configured AFD format. NVFP4 codes have shape `[num_tokens, hidden // 2]`.
            topk_idx: `[num_tokens, num_topk]` with `nixl.runtime.ep.topk_idx_t`. Expert IDs
                follow ascending FFN world-rank order. Select each expert ID at most once
                per token. Use `-1` for unused slots.
            topk_weights: supply a `[num_tokens, num_topk]` tensor of `torch.float` routing
                weights when the buffer uses `with_weights=True`, even for zero tokens.
                Otherwise omit it or pass `None`.
            num_max_tokens_per_rank: common per-rank capacity for this dispatch (defaults to the constructor value).
            do_expand: for each token, use one row per selected expert (`True`) or one
                per destination FFN rank (`False`). Match `dispatch_recv` on all FFN ranks.
                `combine_recv` uses this setting from the handle to decide which replies to sum.
            do_handle_copy: whether to clone `topk_idx` in the returned handle. Otherwise keep
                the indices unchanged until combine completes.
            previous_event: the event to wait for before executing the kernel.
                If set, `allocate_on_comm_stream` must also be `True`.
            async_with_compute_stream: the current stream will not wait for the communication kernels to finish if set.
            allocate_on_comm_stream: allocate tensors on the communication stream.

        Returns:
            handle: the communication handle for `combine_recv`.
            event: the event after executing the kernel (valid only if `async_with_compute_stream` is set).
        """
        check_torch_deterministic()
        x, sf = x if isinstance(x, tuple) else (x, None)
        bucket = self._resolve_dispatch_bucket(
            num_max_tokens_per_rank, x.size(0) if x.ndim else 0
        )
        fields, event = self.runtime.dispatch_send(
            x,
            sf,
            topk_idx,
            topk_weights,
            bucket,
            do_expand,
            do_handle_copy,
            _C._StreamOptions(
                previous_event, None, async_with_compute_stream, allocate_on_comm_stream
            ),
        )
        return EPHandle(do_expand, 1, bucket, *fields), EventOverlap(event)

    def combine_recv(
        self,
        handle: EPHandle,
        *,
        bias: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
        previous_event: Optional[EventHandle] = None,
        previous_event_before_epilogue: Optional[EventHandle] = None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
        out: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, EventOverlap]:
        """
        Reduce BF16 replies in the original attention token order.

        Arguments:
            handle: the communication handle from `dispatch_send`.
            bias: 0, 1 or 2 `[num_tokens, hidden]` tensors with `torch.bfloat16` added to the output.
            previous_event: the event to wait for before executing the kernel.
                If set, `allocate_on_comm_stream` must also be `True`.
            previous_event_before_epilogue: the event to wait for before executing the reduce epilogue.
            async_with_compute_stream: the current stream will not wait for the communication kernels to finish if set.
            allocate_on_comm_stream: allocate tensors on the communication stream.
            out: optional contiguous `torch.bfloat16` destination of shape `[num_tokens, hidden]`
                on the same device as `handle.topk_idx`. Its address must be 16-byte aligned.

        Returns:
            combined_x: the reduced token tensor with shape `[num_tokens, hidden]` and type `torch.bfloat16`.
                Uses the supplied `out` storage when provided.
            event: the event after executing the kernel (valid only if `async_with_compute_stream` is set).
        """
        check_torch_deterministic()
        self._validate_combine_handle(handle)
        output, event = self.runtime.combine_recv(
            handle.topk_idx,
            handle.psum_num_recv_tokens_per_scaleup_rank,
            handle.token_metadata_at_forward,
            handle.channel_linked_list,
            handle.num_max_tokens_per_rank,
            handle.do_expand,
            *self._unpack_bias(bias),
            _C._StreamOptions(
                previous_event,
                previous_event_before_epilogue,
                async_with_compute_stream,
                allocate_on_comm_stream,
            ),
            out,
        )
        return output, EventOverlap(event)


class AFDFFNBuffer(_AFDBufferBase):
    """Receive routed tokens and send BF16 expert replies to Attention ranks.

    Connect all peers in one round, activate the complete roster and keep at most
    one exchange outstanding per buffer.
    """

    _role = _AFDRole.FFN

    def __init__(
        self,
        world_rank: int,
        max_num_scaleout_ranks: int,
        max_num_scaleup_ranks: int,
        max_attention_ranks: int,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_experts_per_rank: int,
        num_topk: int,
        *,
        store: dist.Store,
        dispatch_format: str = "bf16",
        with_weights: bool = False,
        deterministic: bool = False,
        allow_multiple_reduction: bool = True,
        prefer_overlap_with_compute: bool = True,
        num_cpu_timeout_secs: int = 300,
        num_gpu_timeout_secs: int = 100,
        explicitly_destroy: bool = False,
        num_launch_sms: int = 24,
        num_channels: int = 64,
    ):
        """Initialize the FFN endpoint locally.

        `max_attention_ranks` limits the number of Attention senders.
        The limit must be between 1 and the maximum world size minus one.
        Set `with_weights=True` on all endpoints to receive routing weights on every dispatch.
        Set `deterministic=True` to sort received tokens in eager execution.
        Match the hidden size, top-k, expert slots per FFN, token capacity,
        dispatch format and reduction setting across all endpoints. Hidden size must
        be divisible by 256. Supported formats are bf16, fp8, fp8_ue8m0, fp8_unscaled
        and nvfp4. Store, stream and timeout options follow `ElasticBuffer`.
        """
        super().__init__(
            world_rank=world_rank,
            max_num_scaleout_ranks=max_num_scaleout_ranks,
            max_num_scaleup_ranks=max_num_scaleup_ranks,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            hidden=hidden,
            num_experts_per_rank=num_experts_per_rank,
            num_topk=num_topk,
            store=store,
            dispatch_format=dispatch_format,
            with_weights=with_weights,
            max_peer_ranks=max_attention_ranks,
            deterministic=deterministic,
            allow_multiple_reduction=allow_multiple_reduction,
            prefer_overlap_with_compute=prefer_overlap_with_compute,
            num_cpu_timeout_secs=num_cpu_timeout_secs,
            num_gpu_timeout_secs=num_gpu_timeout_secs,
            explicitly_destroy=explicitly_destroy,
            num_launch_sms=num_launch_sms,
            num_channels=num_channels,
        )

    @classmethod
    def get_buffer_size_hint(
        cls,
        max_num_scaleout_ranks: int,
        max_num_scaleup_ranks: int,
        max_attention_ranks: int,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_topk: int,
        *,
        dispatch_format: str = "bf16",
        allow_multiple_reduction: bool = True,
    ) -> int:
        """Return the FFN allocation in bytes, excluding workspace.

        Use the same `max_attention_ranks` as in the constructor.
        Direct-only buffers reserve dispatch rows for `max_attention_ranks` senders.
        Hybrid-capable buffers reserve space for the full declared topology.
        """
        return cls._get_afd_buffer_size_hint(
            max_num_scaleout_ranks,
            max_num_scaleup_ranks,
            num_max_tokens_per_rank,
            hidden,
            num_topk,
            dispatch_format,
            max_attention_ranks,
            allow_multiple_reduction,
        )

    def dispatch_recv(
        self,
        *,
        do_cpu_sync=True,
        do_expand=False,
        num_max_tokens_per_rank=None,
        expert_alignment: int = 1,
        cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
        do_zero_padding: bool = False,
        use_tma_aligned_col_major_sf: bool = False,
        previous_event: Optional[EventHandle] = None,
        previous_event_before_epilogue: Optional[EventHandle] = None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
    ):
        """
        Receive compact or expert-major tokens on an FFN rank.

        In compact mode, process rows below `handle.num_recv_tokens_device` and
        only slots with `recv_topk_idx >= 0`. Other slots can have nonzero weights.
        In expanded mode, expert `i` occupies rows `[end - count, end)`, where
        `end = handle.psum_num_recv_tokens_per_expert[i]` and
        `count = handle.num_unaligned_recv_tokens_per_expert[i]`.

        Arguments:
            do_cpu_sync: synchronize with the CPU for exact counts. For CUDA graph capture,
                set `do_cpu_sync=False` and leave deterministic sorting disabled.
            do_expand: for each token, use one row per selected local expert (`True`) or
                one row on this FFN rank (`False`). Match `dispatch_send` on all Attention
                ranks so `combine_recv` reads the reply slots that `combine_send` writes.
            num_max_tokens_per_rank: common per-rank capacity for this dispatch (defaults to the constructor value).
            expert_alignment: align each expert's received token count to this value.
                In compact mode only the per-expert counts and prefix sums are aligned.
            cumulative_local_expert_recv_stats: `[num_experts_per_rank]` with `torch.int`, cumulative
                local expert receive counts before alignment.
            do_zero_padding: whether to zero alignment gaps between experts in the expanded output.
                Only valid when `do_expand` is True.
            use_tma_aligned_col_major_sf: whether to use TMA-aligned column-major layout for
                received FP8 scale factors. Ignored without scales. NVFP4 requires row-major scales.
            previous_event: the event to wait for before executing the kernel.
                If set, `allocate_on_comm_stream` must also be `True`.
            previous_event_before_epilogue: the event to wait for before executing the copy epilogue.
            async_with_compute_stream: the current stream will not wait for the communication kernels to finish if set.
            allocate_on_comm_stream: allocate tensors on the communication stream.

        Returns:
            recv_x: received rows in the configured format, paired with scales for scaled formats.
            recv_topk_idx: `[num_recv_tokens, num_topk]` local expert indices, or `None` for expanded output.
            recv_topk_weights: one weight per expanded row or per compact row and top-k slot
                when the buffer uses `with_weights=True`, otherwise `None`.
            handle: the communication handle for `combine_send`.
            event: the event after executing the kernel (valid only if `async_with_compute_stream` is set).
        """
        check_torch_deterministic()
        if expert_alignment <= 0:
            raise ValueError("expert_alignment must be positive")
        bucket = self._resolve_dispatch_bucket(num_max_tokens_per_rank)
        result = self.runtime.dispatch_recv(
            do_cpu_sync,
            do_expand,
            bucket,
            expert_alignment,
            cumulative_local_expert_recv_stats,
            do_zero_padding,
            use_tma_aligned_col_major_sf,
            _C._StreamOptions(
                previous_event,
                previous_event_before_epilogue,
                async_with_compute_stream,
                allocate_on_comm_stream,
            ),
        )
        return self._finish_dispatch(
            result, do_expand, expert_alignment, bucket, async_with_compute_stream
        )

    def combine_send(
        self,
        x: torch.Tensor,
        handle: EPHandle,
        *,
        previous_event: Optional[EventHandle] = None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> EventOverlap:
        """
        Send BF16 replies to the originating attention ranks.
        Apply routing weights to the expert outputs before calling this method.

        Arguments:
            x: A contiguous `torch.bfloat16` CUDA tensor of shape `[num_rows, hidden]`.
                Match the row count and order of the activations returned by `dispatch_recv`,
                including padding and unused capacity. Expanded mode can use multiple rows
                per token. Use the full hidden width even for packed NVFP4 inputs.
            handle: the communication handle from `dispatch_recv`.
            previous_event: the event to wait for before executing the kernel.
                If set, `allocate_on_comm_stream` must also be `True`.
            async_with_compute_stream: the current stream will not wait for the communication kernels to finish if set.
            allocate_on_comm_stream: allocate tensors on the communication stream.

        Returns:
            event: the event after executing the kernel (valid only if `async_with_compute_stream` is set).
        """
        check_torch_deterministic()
        self._validate_combine_handle(handle)
        event = self.runtime.combine_send(
            x,
            handle.recv_src_metadata,
            handle.psum_num_recv_tokens_per_scaleup_rank,
            handle.token_metadata_at_forward,
            handle.channel_linked_list,
            handle._recv_count_is_exact,
            handle.num_max_tokens_per_rank,
            _C._StreamOptions(
                previous_event, None, async_with_compute_stream, allocate_on_comm_stream
            ),
            handle.do_expand,
        )
        return EventOverlap(event)
