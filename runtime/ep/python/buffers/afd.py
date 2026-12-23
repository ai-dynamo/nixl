# SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This file incorporates material from the DeepSeek project, licensed under the MIT License.
# The modifications made by NVIDIA are licensed under the Apache License, Version 2.0.
#
# SPDX-License-Identifier: MIT AND Apache-2.0

from enum import Enum
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist

from .. import _C
from .._C import EventHandle
from ..utils.envs import check_torch_deterministic
from ..utils.event import EventOverlap
from ._base import _BufferBase, _RuntimeArgs
from .handle import EPHandle


class _AFDRole(str, Enum):
    ATTENTION = "attention"
    FFN = "ffn"


class _DispatchLayout(NamedTuple):
    dtype: torch.dtype
    cols: int
    scale_dtype: Optional[torch.dtype] = None
    scale_cols: int = 0

    @property
    def quantized(self) -> bool:
        return self.dtype != torch.bfloat16


def _resolve_dispatch_layout(hidden: int, dispatch_format: str) -> _DispatchLayout:
    if hidden <= 0 or hidden % 256:
        raise ValueError("AFD requires hidden divisible by 256")
    if dispatch_format == "bf16":
        return _DispatchLayout(torch.bfloat16, hidden)
    if dispatch_format == "fp8":
        return _DispatchLayout(
            torch.float8_e4m3fn, hidden, torch.float32, hidden // 128
        )
    if dispatch_format == "fp8_ue8m0":
        return _DispatchLayout(
            torch.float8_e4m3fn, hidden, torch.int32, (hidden + 511) // 512
        )
    if dispatch_format == "fp8_unscaled":
        return _DispatchLayout(torch.float8_e4m3fn, hidden)
    if dispatch_format == "nvfp4":
        return _DispatchLayout(torch.uint8, hidden // 2, torch.int32, hidden // 64)
    raise ValueError(f"Unsupported AFD dispatch format: {dispatch_format!r}")


def _validate_afd_records(peers, mapping, max_positions):
    if any(len(info) != 4 for info in peers.values()):
        raise ValueError("Invalid AFD connection record")
    roles = {rank: _AFDRole(info[0]) for rank, info in peers.items()}
    if set(roles.values()) != set(_AFDRole):
        raise ValueError("AFD requires both attention and FFN endpoints")
    if len({info[1] for info in peers.values()}) != 1:
        raise ValueError("AFD endpoints must use the same dispatch format")
    # Only hybrid dispatch indexes the remote relay inbox by channel.
    if len({mapping[rank] // max_positions for rank in peers}) > 1:
        layouts = {rank: info[2:] for rank, info in peers.items()}
        if len(set(layouts.values())) != 1:
            raise ValueError(
                f"Incompatible hybrid AFD (dispatch channels, launch SMs) by rank: {layouts}"
            )
    return roles


class _AFDBufferBase(_BufferBase):
    """Shared construction, sizing and fixed membership for AFD endpoints."""

    _role: _AFDRole

    def __init__(self, *, dispatch_format: str, max_peer_ranks: int, **kwargs):
        self._dispatch_format = dispatch_format
        self._max_peer_ranks = max_peer_ranks
        self._layout = _resolve_dispatch_layout(kwargs["hidden"], dispatch_format)
        self._afd_configured = False
        self._afd_roles: Dict[int, _AFDRole] = {}
        super().__init__(
            use_fp8_dispatch=self._layout.quantized, num_zero_copy_slots=0, **kwargs
        )

    @classmethod
    def _role_args(cls, max_num_ranks: int, max_peer_ranks: int):
        limit = max_num_ranks - 1
        if type(max_peer_ranks) is not int:
            raise TypeError("AFD rank limit must be an integer")
        if not 1 <= max_peer_ranks <= limit:
            raise ValueError("AFD role bounds must leave space for each role")
        if cls._role == _AFDRole.ATTENTION:
            return _C.BufferRole.ATTENTION, limit, max_peer_ranks
        return _C.BufferRole.FFN, max_peer_ranks, limit

    def create_runtime(self, args: _RuntimeArgs):
        role_args = self._role_args(
            args.max_num_scaleout_ranks * args.max_num_scaleup_ranks,
            self._max_peer_ranks,
        )
        self._prepare_dispatch(args.hidden, args.num_topk)
        return _C.ElasticBuffer(*args, *role_args)

    def _prepare_dispatch(self, hidden: int, num_topk: int) -> None:
        self._afd_empty_x = torch.empty(
            (0, self._layout.cols if self._role == _AFDRole.FFN else hidden),
            dtype=self._layout.dtype if self._role == _AFDRole.FFN else torch.bfloat16,
            device="cuda",
        )
        if self._role == _AFDRole.FFN:
            self._afd_empty_sf = (
                torch.empty(
                    (0, self._layout.scale_cols),
                    dtype=self._layout.scale_dtype,
                    device="cuda",
                )
                if self._layout.scale_dtype is not None
                else None
            )
            self._afd_empty_ids = torch.empty(
                (0, num_topk), dtype=_C.topk_idx_t, device="cuda"
            )
            self._afd_empty_weights = torch.empty(
                (0, num_topk), dtype=torch.float32, device="cuda"
            )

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
        layout = _resolve_dispatch_layout(hidden, dispatch_format)
        return cls._get_buffer_size_hint(
            max_num_scaleout_ranks,
            max_num_scaleup_ranks,
            num_max_tokens_per_rank,
            hidden,
            num_topk,
            use_fp8_dispatch=layout.quantized,
            allow_multiple_reduction=allow_multiple_reduction,
            num_zero_copy_slots=0,
            role_args=cls._role_args(
                max_num_scaleout_ranks * max_num_scaleup_ranks, max_peer_ranks
            ),
        )

    def _afd_dispatch_channels(self):
        return self.runtime.get_afd_dispatch_channels(
            self._layout.cols * self._layout.dtype.itemsize, self._layout.scale_cols
        )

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
                self._afd_dispatch_channels(),
                self.num_launch_sms,
            ),
            validate=_validate_afd_records,
        )

    def disconnect_ranks(self, world_ranks: List[int]) -> None:
        """Retire connections before activation, for example to retry setup."""
        if world_ranks and self._afd_configured:
            raise ValueError("AFD membership is fixed after activation")
        super().disconnect_ranks(world_ranks)

    def set_active_ranks(self, active_ranks: Sequence[int]) -> None:
        """Activate the complete connected roster. Repeating the same activation is safe."""
        if sorted(active_ranks) != sorted(self._afd_roles):
            raise ValueError("AFD membership is fixed to the connected role roster")
        if self._afd_configured:
            return
        attention = sorted(
            rank for rank, role in self._afd_roles.items() if role == _AFDRole.ATTENTION
        )
        ffn = sorted(
            rank for rank, role in self._afd_roles.items() if role == _AFDRole.FFN
        )
        self._update_topology(
            active_ranks=active_ranks, attention_ranks=attention, ffn_ranks=ffn
        )
        self._afd_configured = True

    def _require_activation(self) -> None:
        if not self._afd_configured:
            raise ValueError(
                f"Operation requires an initialized AFD {self._role.value} role"
            )
        check_torch_deterministic()

    def _resolve_dispatch_bucket(
        self, bucket: Optional[int], expert_alignment: int, num_tokens: int = 0
    ) -> int:
        bucket = self.num_max_tokens_per_rank if bucket is None else bucket
        if expert_alignment <= 0:
            raise ValueError("expert_alignment must be positive")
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
        Match the capacities, format and reduction setting.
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
        expert_alignment: int = 1,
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
                follow ascending FFN world-rank order. Use `-1` for no selection.
            topk_weights: optional `[num_tokens, num_topk]` routing weights with `torch.float`.
            num_max_tokens_per_rank: common per-rank capacity for this dispatch (defaults to the constructor value).
            expert_alignment: align each expert's received token count to this value.
                In compact mode only the per-expert counts and prefix sums are aligned.
            do_expand: whether to use one slot per expert per token.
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
        self._require_activation()
        x, sf = x if isinstance(x, tuple) else (x, None)
        if (
            x.dtype != self._layout.dtype
            or x.ndim != 2
            or x.shape[1] != self._layout.cols
        ):
            raise ValueError(
                "AFD activations must match the configured dispatch format"
            )
        if self._layout.scale_dtype is not None and sf is None:
            raise ValueError(
                "This AFD dispatch format requires a pair of activations and scales"
            )
        if sf is not None and self._dispatch_format == "nvfp4":
            if (
                sf.dtype not in (torch.float8_e4m3fn, torch.uint8)
                or not sf.is_contiguous()
                or sf.shape != (len(x), self._layout.scale_cols * 4)
                or sf.storage_offset() % 4
            ):
                raise ValueError(
                    "NVFP4 scales require aligned contiguous e4m3 or uint8 blocks of 16 channels"
                )
            sf = sf.view(torch.int32)
        if sf is not None and (
            sf.dtype != self._layout.scale_dtype
            or sf.shape != (len(x), self._layout.scale_cols)
            or sf.device != x.device
            or not sf.is_contiguous()
        ):
            raise ValueError(
                "AFD scales must match the configured dispatch format and device"
            )
        bucket = self._resolve_dispatch_bucket(
            num_max_tokens_per_rank, expert_alignment, len(x)
        )
        _, _, _, handle, event = self._dispatch(
            x,
            sf,
            topk_idx,
            topk_weights,
            num_max_tokens_per_rank=bucket,
            expert_alignment=expert_alignment,
            do_expand=do_expand,
            do_handle_copy=do_handle_copy,
            sort_received=False,
            previous_event=previous_event,
            async_with_compute_stream=async_with_compute_stream,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )
        return handle, event

    def combine_recv(
        self,
        handle: EPHandle,
        *,
        bias: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
        previous_event: Optional[EventHandle] = None,
        previous_event_before_epilogue: Optional[EventHandle] = None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> Tuple[torch.Tensor, None, EventOverlap]:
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

        Returns:
            combined_x: the reduced token tensor with shape `[num_tokens, hidden]` and type `torch.bfloat16`.
            combined_topk_weights: always `None`.
            event: the event after executing the kernel (valid only if `async_with_compute_stream` is set).
        """
        self._require_activation()
        self._validate_combine_handle(handle)
        output, event = self._combine(
            self._afd_empty_x,
            handle,
            bias,
            recv_count_is_exact=True,
            previous_event=previous_event,
            previous_event_before_epilogue=previous_event_before_epilogue,
            async_with_compute_stream=async_with_compute_stream,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )
        return output, None, event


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
        Match the capacities, format and reduction setting.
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
        with_weights=False,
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

        Arguments:
            with_weights: whether to receive routing weights.
            do_cpu_sync: whether to synchronize with the CPU to get exact received token counts.
            do_expand: whether to use one slot per expert per token.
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
            recv_topk_weights: optional routing weights, one per expanded row or per compact row and top-k slot.
            handle: the communication handle for `combine_send`.
            event: the event after executing the kernel (valid only if `async_with_compute_stream` is set).
        """
        self._require_activation()
        bucket = self._resolve_dispatch_bucket(
            num_max_tokens_per_rank, expert_alignment
        )
        return self._dispatch(
            self._afd_empty_x,
            self._afd_empty_sf,
            self._afd_empty_ids,
            self._afd_empty_weights if with_weights else None,
            num_max_tokens_per_rank=bucket,
            expert_alignment=expert_alignment,
            do_expand=do_expand,
            do_cpu_sync=do_cpu_sync,
            cumulative_local_expert_recv_stats=cumulative_local_expert_recv_stats,
            do_zero_padding=do_zero_padding,
            use_tma_aligned_col_major_sf=use_tma_aligned_col_major_sf,
            previous_event=previous_event,
            previous_event_before_epilogue=previous_event_before_epilogue,
            async_with_compute_stream=async_with_compute_stream,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )

    def combine_send(
        self,
        x: torch.Tensor,
        handle: EPHandle,
        topk_weights: Optional[torch.Tensor] = None,
        *,
        previous_event: Optional[EventHandle] = None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> EventOverlap:
        """
        Send preweighted BF16 replies to the originating attention ranks.

        Arguments:
            x: `[num_recv_tokens, hidden]` with `torch.bfloat16`, in the compact or expanded
                row layout returned by `dispatch_recv`.
            handle: the communication handle from `dispatch_recv`.
            topk_weights: unsupported. Apply routing weights to `x` before calling `combine_send`.
            previous_event: the event to wait for before executing the kernel.
                If set, `allocate_on_comm_stream` must also be `True`.
            async_with_compute_stream: the current stream will not wait for the communication kernels to finish if set.
            allocate_on_comm_stream: allocate tensors on the communication stream.

        Returns:
            event: the event after executing the kernel (valid only if `async_with_compute_stream` is set).
        """
        self._require_activation()
        if topk_weights is not None:
            raise ValueError(
                "Apply routing weights to BF16 replies before combine_send"
            )
        self._validate_combine_handle(handle)
        _, event = self._combine(
            x,
            handle,
            None,
            recv_count_is_exact=handle._recv_count_is_exact,
            previous_event=previous_event,
            async_with_compute_stream=async_with_compute_stream,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )
        return event
