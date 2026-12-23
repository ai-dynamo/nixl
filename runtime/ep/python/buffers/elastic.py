# SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This file incorporates material from the DeepSeek project, licensed under the MIT License.
# The modifications made by NVIDIA are licensed under the Apache License, Version 2.0.
#
# SPDX-License-Identifier: MIT AND Apache-2.0

from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist

from .. import _C
from .._C import EventHandle, _BufferConfig
from ..utils.envs import check_torch_deterministic
from ..utils.event import EventOverlap
from ._base import _BufferBase
from .handle import EPHandle


class ElasticBuffer(_BufferBase):
    """
    Wide expert-parallel all-to-all with elastic membership over NVLink and/or RDMA.

    Attributes:
        store: the explicit `torch.distributed.Store` given to the constructor (the default of `connect_ranks`).
        allow_multiple_reduction: whether to allow multiple reductions in combine. If disabled,
            only one reduction will be done in the combine epilogue for best precision,
            but it may increase data transfer size.
        prefer_overlap_with_compute: whether to prefer overlapping communication with compute.
            Selects the kernel configuration for overlap without changing the launch grid.
        num_bytes: the allocated communication buffer size in bytes, excluding workspace.
        num_max_tokens_per_rank: the maximum tokens per rank for any dispatch.
        max_num_scaleout_ranks: the declared maximum number of scaleout ranks (NVLink domains) the buffer is sized for.
        max_num_scaleup_ranks: the declared maximum number of scaleup ranks (positions per domain).
        world_rank: this rank's caller-assigned ID within the maximum world's capacity; independent of physical topology.
        num_launch_sms: the fixed main dispatch/combine block count, selected at construction.
        runtime: the C++ runtime.

    Elasticity: active ranks must form a supported product of discovered NVLink domains and internal positions. `connect_ranks` prepares peers, `set_active_ranks` activates membership, and
    `disconnect_ranks` excludes and retires departing peers. The kernels read the topology descriptor (`EPTopology`).
    Only active ranks launch dispatch/combine. Construction initializes this rank alone.
    A single active rank can run dispatch/combine before connecting peers, including warm-up and graph capture.
    New-peer connections may run while the committed graph replays. Serialize
    control operations on each buffer; a background setup thread must select the buffer's CUDA device.
    Activation (`set_active_ranks`) runs outside capture, between complete dispatch/combine pairs.
    Order topology commits and graph replays on the same CUDA stream, or establish the dependencies explicitly.
    Before activation, peer retirement or destruction, every rank of the old world, including departing ranks, must finish
    its queued CUDA work, call `barrier` with `with_cpu_sync` enabled to drain the transport, and rendezvous on the host before
    any peer departs. The update and destruction methods do not establish that completion boundary.
    Invalid inputs and mapping refusals before peer retirement preserve active views; failures after retirement or view activation are fatal.

    World ranks and public expert IDs index the declared maximum world. Internal source metadata and the
    kernels' `rank_idx` still index the committed extent: `scaleout_rank_idx * num_scaleup_ranks + scaleup_rank_idx`.
    """

    def __init__(
        self,
        world_rank: int,
        max_num_scaleout_ranks: int,
        max_num_scaleup_ranks: int,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_experts_per_rank: int,
        num_topk: int,
        use_fp8_dispatch: bool = False,
        deterministic: bool = False,
        allow_multiple_reduction: bool = True,
        prefer_overlap_with_compute: bool = True,
        *,
        store: dist.Store,
        num_cpu_timeout_secs: int = 300,
        num_gpu_timeout_secs: int = 100,
        explicitly_destroy: bool = False,
        num_launch_sms: int = 24,
        num_zero_copy_slots: int = 1,
        num_channels: int = 64,
    ):
        """
        Initialize this rank's buffer without accessing a Store or waiting for peers.
        The initial topology contains this rank alone. Call `connect_ranks`, then `set_active_ranks` to join a world.
        Buffer capacity is calculated from the workload settings and declared maximum world.

        Arguments:
            world_rank: this rank's fixed caller-assigned ID, in `[0, max_num_scaleout_ranks * max_num_scaleup_ranks)`.
                It does not encode physical topology; the same IDs are passed to `connect_ranks`.
            max_num_scaleout_ranks: positive maximum number of NVLink domains, shared by all peers.
            max_num_scaleup_ranks: positive maximum positions per domain, at most 128, shared by all peers.
                These maxima size the buffer, handles and kernels; they do not describe current membership.
            num_max_tokens_per_rank: positive per-rank token capacity used to size the buffer and, for hybrid-capable
                buffers, the receive queues. Dispatch uses this capacity by default.
            hidden: required positive hidden dimension of each token.
            num_experts_per_rank: required positive integer giving the fixed physical routing slot capacity per GPU.
                Must match across peers, including joiners.
                Size it for the largest per-GPU expert placement across all intended topologies, not just the initial one.
                The caller supplies this fixed value; slots may remain unused. It is not the model's logical expert count.
                The caller assigns weights and maps logical experts to physical slots;
                the transport neither replicates experts nor creates weights.
            num_topk: integer from 1 through 32 giving the top-k capacity for buffer sizing.
            use_fp8_dispatch: reserve smaller dispatch arenas for FP8/NVFP4 inputs. The default reserves
                capacity for BF16, FP8 and NVFP4. Peers must use the same setting. Inputs are never cast.
            deterministic: whether to sort received tokens deterministically (eager execution only).
            allow_multiple_reduction: whether to allow multiple reductions in combine.
            prefer_overlap_with_compute: whether to prefer overlapping communication with compute.
            store: required Store used by default for `connect_ranks`. Construction does not access it.
            num_cpu_timeout_secs: timeout for CPU synchronization, in seconds.
            num_gpu_timeout_secs: timeout for GPU operations, in seconds.
            explicitly_destroy: require explicit `destroy()` instead of releasing resources in the destructor.
            num_launch_sms: fixed main dispatch/combine block count (default 24, even, from 2 through 64).
                Must match across peers and remains unchanged through topology changes.
            num_zero_copy_slots: registered output slots for automatic zero-copy dispatch. Defaults to 1.
                Set to 0 to disable zero copy.
                Use 2 for double buffering and select a slot with `dispatch(zero_copy_slot=...)`.
                Must match across peers. Slots are reserved only when capacity exceeds 1024 tokens per rank.
            num_channels: GPU RDMA channels per peer (default 64). Direct-only buffers accept 1–64.
                Hybrid-capable buffers accept 2–64 and reserve channel 0 for control traffic.
                Must match across peers, including joiners. Overrides UCX channel settings.
        """
        self._use_fp8_dispatch = use_fp8_dispatch
        self._num_zero_copy_slots = num_zero_copy_slots
        super().__init__(
            world_rank,
            max_num_scaleout_ranks,
            max_num_scaleup_ranks,
            num_max_tokens_per_rank,
            hidden,
            num_experts_per_rank,
            num_topk,
            deterministic=deterministic,
            allow_multiple_reduction=allow_multiple_reduction,
            prefer_overlap_with_compute=prefer_overlap_with_compute,
            store=store,
            num_cpu_timeout_secs=num_cpu_timeout_secs,
            num_gpu_timeout_secs=num_gpu_timeout_secs,
            explicitly_destroy=explicitly_destroy,
            num_launch_sms=num_launch_sms,
            num_zero_copy_slots=num_zero_copy_slots,
            num_channels=num_channels,
        )

    def create_runtime(self, config: _BufferConfig):
        return _C.ElasticBuffer(
            config, self._use_fp8_dispatch, self._num_zero_copy_slots
        )

    @staticmethod
    def get_buffer_size_hint(
        max_num_scaleout_ranks: int,
        max_num_scaleup_ranks: int,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_topk: int,
        use_fp8_dispatch: bool = False,
        allow_multiple_reduction: bool = True,
        *,
        num_zero_copy_slots: int = 1,
    ) -> int:
        """
        Query the communication buffer and output-slot size (excluding workspace) without constructing a buffer.

        Arguments:
            max_num_scaleout_ranks: the maximum number of NVLink domains.
            max_num_scaleup_ranks: the maximum positions per domain.
            num_max_tokens_per_rank: the maximum number of tokens per rank.
            hidden: the hidden dimension of each token.
            num_topk: integer from 1 through 32 giving the top-k capacity for buffer sizing.
            use_fp8_dispatch: reserve smaller dispatch arenas for FP8/NVFP4 inputs. Match the constructor setting.
            allow_multiple_reduction: whether to allow multiple reductions in combine.
            num_zero_copy_slots: output-slot reservation. Match the constructor setting (default 1).

        Returns:
            size: the total buffer size in bytes (2 MB-aligned, excluding workspace).
        """
        ElasticBuffer._validate_buffer_size_options(num_topk, num_zero_copy_slots)
        shape = _C._BufferShape(
            max_num_scaleout_ranks,
            max_num_scaleup_ranks,
            num_max_tokens_per_rank,
            hidden,
            num_topk,
            allow_multiple_reduction,
        )
        return _C.ElasticBuffer.get_buffer_size_hint(
            shape, use_fp8_dispatch, num_zero_copy_slots
        )

    def connect_ranks(
        self,
        world_ranks: List[int],
        store: Optional[dist.Store] = None,
        key_prefix: str = "NIXL_EP",
        timeout_secs: float = 120.0,
    ) -> None:
        """
        Exchange agent names, region descriptors and NIXL transport metadata through the supplied Store,
        and prepare memory views for activation by `set_active_ranks`.
        Discover NVLink domains and agree on internal rank coordinates without changing caller IDs.
        The caller must coordinate each expansion from one consistently mapped connected group and singleton joiners.
        Every retained group member, including inactive members retaining connections, requests every joiner;
        each joiner requests every retained member and every other joiner. A round may include one or multiple joiners.
        Calls within a round may run in parallel; finish it on all participants before another round or peer retirement.
        Merging groups with independently assigned mappings is unsupported.
        Preparation preserves established coordinates and leaves the live mapping unchanged until activation.
        Already-connected peers are ignored. Publish connection data under `{key_prefix}/{world_rank}`
        and delete it after all listed peers have read it and
        native preparation finishes. Complete each exchange on all participants before reusing its rank keys.
        Resets only new peers' barrier words on a setup stream. Native preparation releases the GIL so another
        Python thread can replay the committed graph; it does not change the live topology or active views.
        Failed native preparation restores local prepared state. Do not activate a failed round: finish all
        participants' calls and retire any new connections that succeeded before coordinating a retry.
        If local rollback cannot clean up the new endpoints, recreate the buffer before changing membership;
        the committed world may continue serving.

        Arguments:
            world_ranks: world ranks of the peers (not this rank); only new peers participate in the exchange.
            store: the Store for reciprocal connection-data exchange (default: the constructor's explicit `store`).
            key_prefix: the same Store key prefix on both sides; separate buffers using the same rank IDs need separate prefixes or Stores.
            timeout_secs: the bound for each Store wait for connection data or read acknowledgements;
                native wire-up uses `NIXL_EP_NIXL_CONNECT_TIMEOUT_SECS`.
        """
        connected = set(self.get_connected_ranks())
        world_ranks = [rank for rank in world_ranks if rank not in connected]
        if not world_ranks:
            return
        self._connect_ranks(
            world_ranks, store, key_prefix, timeout_secs, connected=connected
        )

    def set_active_ranks(self, active_ranks: Sequence[int]) -> None:
        """Validate and activate connected ranks forming a product of domains and positions; the mode follows the new world.

        Call after draining the old world and completing a host rendezvous.
        """
        self._update_topology(active_ranks=active_ranks)

    def dispatch(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        topk_idx: torch.Tensor,
        topk_weights: Optional[torch.Tensor] = None,
        cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
        num_max_tokens_per_rank: Optional[int] = None,
        expert_alignment: int = 1,
        previous_event: Optional[EventHandle] = None,
        previous_event_before_epilogue: Optional[EventHandle] = None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
        do_handle_copy: bool = True,
        do_cpu_sync: bool = True,
        do_expand: bool = False,
        do_zero_padding: bool = False,
        use_tma_aligned_col_major_sf: bool = False,
        *,
        zero_copy_slot: int = 0,
    ) -> Tuple[
        Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        EPHandle,
        EventOverlap,
    ]:
        """
        Dispatch tokens to different ranks. Supports both single-node and multi-node settings.

        Arguments:
            x: `torch.Tensor` or tuple of `torch.Tensor`, for the first type, the shape must be
                `[num_tokens, hidden]`, and type must be `torch.bfloat16`; for the second type (FP8 mode),
                the first element of the tuple must be `[num_tokens, hidden]` with type `torch.float8_e4m3fn`,
                the second is the scale factors. NVFP4 uses `(codes, scales)`: contiguous uint8 codes of shape
                `[num_tokens, hidden // 2]` (two e2m1 values per byte, even element in the low nibble) and contiguous
                float8_e4m3fn or uint8 block scales of shape `[num_tokens, hidden // 16]`, with `hidden % 64 == 0`
                and scale storage offset divisible by four; clone unaligned scale slices before dispatch.
                Dispatch transports bytes without quantizing or applying scales. The caller supplies any global scale
                to the consuming GEMM; a shared GEMM scale requires inputs quantized with that same global scale.
            topk_idx: `[num_tokens, num_topk]` with `nixl.runtime.ep.topk_idx_t` (typically `torch.int64`), the expert
                physical slot indices selected by each token, `-1` means no selection. With S = `num_experts_per_rank`,
                expert_id = world_rank * S + local_expert_idx, where `0 <= local_expert_idx < S`.
                Valid IDs are in `[0, max_num_scaleout_ranks * max_num_scaleup_ranks * S)` and stay fixed across
                membership and extent changes, including graph replay. Slot e belongs to world rank e // S,
                independent of physical topology. Selections of inactive ranks are dropped.
                The caller owns logical expert placement and routing weights; extent changes alone require no renumbering.
            topk_weights: `[num_tokens, num_topk]` with `torch.float`, the expert weights of each token to dispatch.
            cumulative_local_expert_recv_stats: `[num_experts_per_rank]` with `torch.int`, cumulative physical-slot
                receive counts. The local slot count and required allocation stay fixed across topology changes,
                including graph replay; unused slots receive no tokens.
            num_max_tokens_per_rank: common per-rank capacity for this dispatch (defaults to the constructor value).
                This may be smaller than the constructor value but cannot exceed it.
                Actual input lengths may differ across ranks.
            expert_alignment: align the number of tokens received by each local expert to this variable.
            previous_event: the event to wait before actually executing the kernel.
                If set, `allocate_on_comm_stream` must also be `True`.
            previous_event_before_epilogue: the event to wait before actually executing the copy epilogue.
            async_with_compute_stream: the current stream will not wait for the communication kernels to be
                finished if set.
            allocate_on_comm_stream: control whether all the allocated tensors' ownership to be on the
                communication stream.
            do_handle_copy: whether to clone `topk_idx` in the returned handle (to prevent user modification).
            do_cpu_sync: whether to synchronize with CPU to get exact received token counts.
            do_expand: whether to use the expanding layout (one slot per expert per token).
            do_zero_padding: whether to zero out the alignment padding slots in the expanded output.
                Only valid when `do_expand` is True. Ensures alignment gaps between experts are zeroed.
            use_tma_aligned_col_major_sf: whether to use TMA-aligned column-major layout for scale factors (FP8 only).
            zero_copy_slot: output slot for automatic zero-copy dispatch; all peers select the same slot.
                Eligible calls have more than 1024 local tokens, compact output with `expert_alignment=1`, row-major scales and
                deterministic sorting disabled. Outputs and handle source metadata borrow this slot: finish all
                readers, including combine, before reusing it or destroying the buffer; clone values to retain them.
                Direct mode skips the copy only when every peer is eligible. Otherwise the copy epilogue fills the
                same slot, including hybrid replays, so captured graphs can switch modes without changing addresses.
                Direct zero-copy writes to the slot can begin before `previous_event_before_epilogue` completes.

        Returns:
            recv_x: received tokens, the same type and tuple as the input `x`. NVFP4 returns uint8 codes and
                row-major float8_e4m3fn scales; GEMM-specific scale swizzling is left to the caller.
            recv_topk_idx: received expert indices
            recv_topk_weights: received expert weights (`None` if `topk_weights` was not provided).
            handle: the returned communication handle.
            event: the event after executing the kernel (valid only if `async_with_compute_stream` is set).
        """
        if expert_alignment <= 0:
            raise ValueError("expert_alignment must be positive")
        check_torch_deterministic()
        x, sf = x if isinstance(x, tuple) else (x, None)

        if sf is not None and sf.device != x.device:
            raise ValueError(
                "Dispatch scales must be on the same device as activations"
            )

        # NVFP4 scale bytes share storage with the int32 packs copied by the kernels.
        if sf is not None and x.dtype == torch.uint8:
            assert (
                x.ndim == 2
                and sf.dtype in (torch.float8_e4m3fn, torch.uint8)
                and x.shape[1] % 32 == 0
                and sf.shape == (x.shape[0], x.shape[1] // 8)
                and sf.is_contiguous()
            ), "NVFP4 requires codes [tokens, hidden / 2] uint8 and contiguous scales [tokens, hidden / 16] float8_e4m3fn or uint8, hidden divisible by 64"
            sf = sf.view(torch.int32)

        if num_max_tokens_per_rank is None:
            num_max_tokens_per_rank = self.num_max_tokens_per_rank
        if num_max_tokens_per_rank <= 0:
            raise ValueError("Token bucket must be positive")

        result = self.runtime.dispatch(
            x,
            sf,
            topk_idx,
            topk_weights,
            cumulative_local_expert_recv_stats,
            num_max_tokens_per_rank,
            expert_alignment,
            _C._StreamOptions(
                previous_event,
                previous_event_before_epilogue,
                async_with_compute_stream,
                allocate_on_comm_stream,
            ),
            do_handle_copy,
            do_cpu_sync,
            do_expand,
            do_zero_padding,
            use_tma_aligned_col_major_sf,
            not self.deterministic,
            zero_copy_slot,
        )
        return self._finish_dispatch(
            result,
            do_expand,
            expert_alignment,
            num_max_tokens_per_rank,
            async_with_compute_stream,
        )

    def combine(
        self,
        x: torch.Tensor,
        handle: EPHandle,
        bias: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
        previous_event: Optional[EventHandle] = None,
        previous_event_before_epilogue: Optional[EventHandle] = None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
        out: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, EventOverlap]:
        """
        Combine (reduce) tokens from different ranks back to their original ranks.
        Supports both single-node and multi-node settings.
        Upstream's optional top-k weight return, used for routing-weight gradients in dispatch backward, is unsupported.

        Arguments:
            x: `[num_tokens, hidden]` with `torch.bfloat16` and `hidden` divisible by 256, the tokens to send for
                reducing to their original ranks. This combine alignment also applies after FP8/NVFP4 dispatch.
            handle: a must-set communication handle, you can obtain this from the `dispatch` function.
            bias: 0, 1 or 2 `[num_combined_tokens, hidden]` with `torch.bfloat16` final bias to the output.
            previous_event: the event to wait before actually executing the kernel.
                If set, `allocate_on_comm_stream` must also be `True`.
            previous_event_before_epilogue: the event to wait before actually executing the reduce epilogue.
            async_with_compute_stream: the current stream will not wait for the communication kernels to be
                finished if set.
            allocate_on_comm_stream: control whether all the allocated tensors' ownership to be on the
                communication stream.
            out: optional `[num_combined_tokens, hidden]` with `torch.bfloat16`, the
                destination for the reduced tokens. Must be contiguous and 16-byte aligned on
                the same device as `x`.

        Returns:
            combined_x: the reduced token tensor, with shape `[num_combined_tokens, hidden]` and type `torch.bfloat16`.
                Uses the supplied `out` storage when provided.
            event: the event after executing the kernel (valid only if `async_with_compute_stream` is set).
        """
        if handle.num_max_tokens_per_rank <= 0:
            raise ValueError("Token bucket must be positive")
        check_torch_deterministic()

        output, event = self.runtime.combine(
            x,
            *self._unpack_bias(bias),
            handle.recv_src_metadata,
            handle.topk_idx,
            handle.psum_num_recv_tokens_per_scaleup_rank,
            handle.token_metadata_at_forward,
            handle.channel_linked_list,
            handle._recv_count_is_exact,
            handle.num_max_tokens_per_rank,
            _C._StreamOptions(
                previous_event,
                previous_event_before_epilogue,
                async_with_compute_stream,
                allocate_on_comm_stream,
            ),
            handle.do_expand,
            out,
        )
        return output, EventOverlap(event)
