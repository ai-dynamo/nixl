# SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This file incorporates material from the DeepSeek project, licensed under the MIT License.
# The modifications made by NVIDIA are licensed under the Apache License, Version 2.0.
#
# SPDX-License-Identifier: MIT AND Apache-2.0

from typing import Optional

import torch


class EPHandle:
    """
    Routing metadata shared by wide EP and AFD.
    Pass the handle returned by dispatch to the matching combine operation on the same rank.
    For AFD, pair `dispatch_send` with `combine_recv` and `dispatch_recv` with `combine_send`.

    Attributes:
        do_expand: whether the expanding (one-token-per-expert-slot) layout is used.
        expert_alignment: align the number of tokens received by each local expert to this variable.
        num_max_tokens_per_rank: the maximum number of tokens per rank, all the ranks must hold the same value.
        topk_idx: dispatch top-k stable expert IDs, `[num_tokens, num_topk]`; cloned when `do_handle_copy=True`.
        psum_num_recv_tokens_per_scaleup_rank: `[max_num_scaleup_ranks + 1]` inclusive prefix counts
            over the committed scaleup extent; unused entries before the fixed final total are zero.
            A token is counted once per rank even if multiple selected experts belong to that rank.
        psum_num_recv_tokens_per_expert: prefix sum of alignment-padded received token counts per local
            expert, shape `[num_experts_per_rank]`. Each expert's count is padded to `expert_alignment`.
            In non-expand mode, this is the inclusive prefix sum. In expand mode, `psum[i]` equals
            the aligned cumulative count of experts before `i` plus the actual (unaligned) token count
            of expert `i` — so `psum[i] - align(psum[i-1], expert_alignment)` recovers the real
            count for expert `i`, and `align(psum[i], expert_alignment)` gives expert `i+1`'s
            starting offset.
        num_recv_tokens_per_expert_list: CPU per-expert receive counts; empty without CPU synchronization.
        num_unaligned_recv_tokens_per_expert: the actual (unaligned) number of tokens received per local
            expert, shape `[num_experts_per_rank]` with `torch.int`, in both compact and expanded layouts.
        recv_src_metadata: source token indices and buffer slot indices.
        token_metadata_at_forward: hybrid forwarding metadata. Single-domain buffers use one device integer
            for the collective batch-size decision when the per-rank token capacity exceeds 256, otherwise empty.
        channel_linked_list: per-channel hybrid linked list over scaleup peers; empty when `max_num_scaleout_ranks` is one.
        num_recv_tokens: compact token count with CPU sync. Otherwise, capacity is
            `num_max_tokens_per_rank` times the maximum world size for wide EP or the number
            of Attention ranks for an FFN. Always zero on AFD Attention ranks.
        num_recv_tokens_device: 0-d `torch.int` device view of the real count, valid without a CPU sync and in graphs.
    """

    def __init__(
        self,
        do_expand: bool,
        expert_alignment: int,
        num_max_tokens_per_rank: int,
        topk_idx: torch.Tensor,
        num_recv_tokens: int,
        num_recv_tokens_per_expert_list: list,
        psum_num_recv_tokens_per_scaleup_rank: torch.Tensor,
        psum_num_recv_tokens_per_expert: torch.Tensor,
        num_unaligned_recv_tokens_per_expert: torch.Tensor,
        recv_src_metadata: torch.Tensor,
        token_metadata_at_forward: torch.Tensor,
        channel_linked_list: torch.Tensor,
    ):
        assert topk_idx is not None

        self.do_expand = do_expand
        self.expert_alignment = expert_alignment
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.topk_idx = topk_idx
        self.psum_num_recv_tokens_per_scaleup_rank = (
            psum_num_recv_tokens_per_scaleup_rank
        )
        self.psum_num_recv_tokens_per_expert = psum_num_recv_tokens_per_expert
        self.num_unaligned_recv_tokens_per_expert = num_unaligned_recv_tokens_per_expert
        self.num_recv_tokens_per_expert_list = num_recv_tokens_per_expert_list
        self.recv_src_metadata = recv_src_metadata
        self.token_metadata_at_forward = token_metadata_at_forward
        self.channel_linked_list = channel_linked_list

        self.num_recv_tokens = num_recv_tokens

    @property
    def _recv_count_is_exact(self) -> bool:
        # CPU sync returns one entry per expert slot, including zero counts.
        return bool(self.num_recv_tokens_per_expert_list)

    @property
    def num_recv_tokens_device(self) -> torch.Tensor:
        """The real receive count: a 0-d view of the fixed last prefix-sum slot."""
        return self.psum_num_recv_tokens_per_scaleup_rank[-1]

    def deterministic_sort(
        self,
        recv_x: torch.Tensor,
        recv_sf: Optional[torch.Tensor],
        recv_topk_idx: torch.Tensor,
        recv_topk_weights: torch.Tensor,
        *,
        _remap_channel_linked_list: bool = True,
    ):
        """
        Sort received tokens to guarantee deterministic dispatch output.
        The principle:
          - Non-expand mode: sort everything that depends on the receive order, including
            `recv_x`, `recv_sf`, `recv_topk_weights`, `recv_topk_idx`, and `self.recv_src_metadata`.
          - Expand mode: only sort the expanded arrays — `recv_x`, `recv_sf`, and `recv_topk_weights`.
            The slot pointers in `self.recv_src_metadata[:, 2:]` are updated to reflect the new positions, but `self.recv_src_metadata` itself is not permuted.
        """

        sort_keys = self.recv_src_metadata[:, 0]

        # Ignore trailing tokens by setting their `sort_keys` to max
        num_recv_tokens = (
            self.num_recv_tokens_device
            if not self._recv_count_is_exact
            else self.recv_src_metadata.shape[0]
        )
        if not self._recv_count_is_exact:
            oob_tokens_mask = (
                torch.arange(
                    0,
                    self.recv_src_metadata.shape[0],
                    device=self.recv_src_metadata.device,
                )
                >= num_recv_tokens
            )
            sort_keys = sort_keys.clone()
            sort_keys[oob_tokens_mask] = torch.iinfo(sort_keys.dtype).max
        orig_indices = torch.sort(sort_keys).indices

        def get_reverse_permutation(perm: torch.Tensor) -> torch.Tensor:
            assert perm.dim() == 1
            result = torch.empty_like(perm)
            result[perm] = torch.arange(
                0, perm.shape[0], dtype=perm.dtype, device=perm.device
            )
            return result

        def permute(tensor: Optional[torch.Tensor], orig_indices: torch.Tensor):
            if tensor is not None:
                tmp = tensor[orig_indices]
                tensor.copy_(tmp)

        if not self.do_expand:
            permute(recv_x, orig_indices)
            permute(recv_sf, orig_indices)
            permute(recv_topk_weights, orig_indices)
            permute(recv_topk_idx, orig_indices)
            permute(self.recv_src_metadata, orig_indices)

            if _remap_channel_linked_list:
                valid_mask = (self.channel_linked_list >= 0) & (
                    self.channel_linked_list < num_recv_tokens
                )
                to_indices = get_reverse_permutation(orig_indices)
                self.channel_linked_list[valid_mask] = to_indices[
                    self.channel_linked_list[valid_mask]
                ].to(self.channel_linked_list.dtype)

        else:
            # In expand mode, `recv_x`, `recv_sf`, and `recv_topk_weights` are grouped by expert ID, possibly with padding (expert alignment). We permute tokens within each expert and update `self.recv_src_metadata[:, 2:]` accordingly.

            # Now we're going to construct the sorting key, which is:
            #  - `expert_idx*src_token_global_index_max_x2 + (-src_token_global_index_max) + src_token_global_idx`, for valid tokens
            #  - `expert_idx * src_token_global_index_max_x2`, for padding slots
            # This guarantees a two-key sort: first by expert, then by order within each expert.
            # Valid tokens precede padding tokens, and valid tokens are sorted by `src_token_global_idx`.
            src_token_global_index_max_x2 = 10000000000  # 1e10
            tensor_dim0_after_expand = recv_x.shape[0]

            expert_token_idx_start = (
                self.psum_num_recv_tokens_per_expert
                - self.num_unaligned_recv_tokens_per_expert
            )
            token_idx2expert_idx = torch.bucketize(
                torch.arange(tensor_dim0_after_expand, device="cuda"),
                expert_token_idx_start[1:],
                right=True,
                out_int32=False,
            )
            sort_keys_for_expanded_tensors = (
                token_idx2expert_idx * src_token_global_index_max_x2
            )

            slots = self.recv_src_metadata[:, 2:]  # [num_recv_tokens, topk]
            src_global_idx = self.recv_src_metadata[:, 0]
            valid_mask = slots >= 0
            if not self._recv_count_is_exact:
                valid_mask[oob_tokens_mask] = False
            sort_keys_for_expanded_tensors.scatter_add_(
                0,
                slots[valid_mask],
                -src_token_global_index_max_x2 // 2
                + src_global_idx.unsqueeze(1)
                .expand_as(slots)[valid_mask]
                .to(torch.int64),
            )

            orig_indices_for_expanded_tensors = torch.sort(
                sort_keys_for_expanded_tensors, stable=True
            ).indices.to(torch.int32)
            permute(recv_x, orig_indices_for_expanded_tensors)
            permute(recv_sf, orig_indices_for_expanded_tensors)
            permute(recv_topk_weights, orig_indices_for_expanded_tensors)

            to_indices_for_expanded_tensors = get_reverse_permutation(
                orig_indices_for_expanded_tensors
            )
            self.recv_src_metadata[:, 2:][valid_mask] = to_indices_for_expanded_tensors[
                self.recv_src_metadata[:, 2:][valid_mask]
            ]
