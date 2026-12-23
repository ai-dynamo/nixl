# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compact FP8 AFD with BF16 replies on four GPUs in one NVLink domain.

Run with python tests/elastic/test_afd_fp8.py from runtime/ep.
"""

from unittest import TestCase

import torch
from test_afd import make_cohort

from nixl.runtime import ep  # type: ignore[attr-defined]

ATTENTION = (0, 2)
FFN = (1, 3)
HIDDEN = 512
CAPACITY = 4
TOPK = 3
EXPERTS_PER_FFN = 4
SCALE_BLOCK = 128


def inputs(source, round_idx):
    tokens = torch.arange(3 if source == 0 or round_idx else 2)
    channels = torch.arange(HIDDEN)
    blocks = torch.arange(HIDDEN // SCALE_BLOCK)
    values = ((channels[None, :] + tokens[:, None] + source) % 9 - 4).float()
    # This channel identifies each source row and is exactly representable in E4M3FN.
    values[:, 0] = 1 + source * CAPACITY + tokens
    rows = values.to(torch.float8_e4m3fn)
    scales = (
        1
        + blocks[None, :]
        + (source * CAPACITY + tokens[:, None] + round_idx) * len(blocks)
    ).float() / 32
    first = (source // 2 + tokens) % len(FFN)
    second = torch.where(tokens == 2, first, (first + 1) % len(FFN))
    ids = torch.stack(
        (
            first * EXPERTS_PER_FFN,
            first * EXPERTS_PER_FFN + 1,
            second * EXPERTS_PER_FFN + 2,
        ),
        dim=1,
    ).to(ep.topk_idx_t)
    weights = torch.tensor([0.25, 0.5, 1.0], dtype=torch.float32).repeat(len(rows), 1)
    return rows, scales, ids, weights


def dequantize(rows, scales):
    return (
        rows.float().reshape(len(rows), HIDDEN // SCALE_BLOCK, SCALE_BLOCK)
        * scales.unsqueeze(-1)
    ).reshape(len(rows), HIDDEN)


def expert_value(values, expert_ids):
    return values * (1 + expert_ids % 3) + expert_ids


def reference(rows, scales, ids, weights):
    values = dequantize(rows, scales)
    result = torch.zeros_like(values)
    for worker in range(len(FFN)):
        partial = torch.zeros_like(values)
        for slot in range(TOPK):
            expert_ids = ids[:, slot, None]
            coeff = weights[:, slot, None].masked_fill(
                expert_ids // EXPERTS_PER_FFN != worker, 0
            )
            partial += expert_value(values, expert_ids) * coeff
        # Round each worker's contribution at the BF16 wire boundary.
        result += partial.bfloat16().float()
    return result.bfloat16()


def worker_reply(rank, round_idx, rows, scales, ids, weights, count):
    worker = FFN.index(rank)
    expected = []
    for source in ATTENTION:
        x, sf, routes, coeff = inputs(source, round_idx)
        local = routes // EXPERTS_PER_FFN == worker
        keep = local.any(dim=1)
        local_ids = (routes % EXPERTS_PER_FFN).masked_fill(~local, -1)
        expected.append(
            (x.view(torch.uint8)[keep], sf[keep], local_ids[keep], coeff[keep])
        )
    expected_bits, expected_scales, expected_ids, expected_weights = map(
        torch.cat, zip(*expected, strict=True)
    )

    assert count == len(expected_bits)
    assert rows.dtype == torch.float8_e4m3fn and scales.dtype == torch.float32
    assert scales.shape == (len(rows), HIDDEN // SCALE_BLOCK)
    bits = rows[:count].view(torch.uint8)
    received_order = bits[:, 0].argsort()
    expected_order = expected_bits[:, 0].argsort()
    assert torch.equal(bits[received_order], expected_bits[expected_order])
    assert torch.equal(scales[:count][received_order], expected_scales[expected_order])
    assert torch.equal(ids[:count][received_order], expected_ids[expected_order])
    valid = expected_ids[expected_order] >= 0
    assert torch.equal(
        weights[:count][received_order][valid], expected_weights[expected_order][valid]
    )

    values = dequantize(rows[:count], scales[:count])
    partial = torch.zeros_like(values)
    for slot in range(TOPK):
        local_ids = ids[:count, slot, None]
        expert_ids = worker * EXPERTS_PER_FFN + local_ids
        coeff = weights[:count, slot, None].masked_fill(local_ids < 0, 0)
        partial += expert_value(values, expert_ids) * coeff
    replies = torch.full(rows.shape, float("nan"), dtype=torch.bfloat16)
    replies[:count] = partial.bfloat16()
    return replies


def run(rank):
    size = len(ATTENTION) + len(FFN)
    cohort = make_cohort(rank, size)
    if rank in ATTENTION:
        buffer_cls, limits = ep.AFDAttentionBuffer, dict(max_ffn_ranks=len(FFN))
    else:
        buffer_cls, limits = ep.AFDFFNBuffer, dict(max_attention_ranks=len(ATTENTION))
    options = {
        "world_rank": rank,
        "max_num_scaleout_ranks": 1,
        "max_num_scaleup_ranks": size,
        "store": cohort.store,
        "dispatch_format": "fp8",
        "hidden": HIDDEN,
        "num_topk": TOPK,
        "num_experts_per_rank": EXPERTS_PER_FFN,
        "num_max_tokens_per_rank": CAPACITY,
        "explicitly_destroy": True,
    }
    with TestCase().assertRaisesRegex(ValueError, "divisible by 256"):
        buffer_cls(**limits, **(options | {"hidden": HIDDEN + 16}))

    buf = buffer_cls(**limits, **options)
    buf.connect_ranks(list(cohort.peers))
    cohort.barrier("connected")
    buf.set_active_ranks(list(cohort.world_ranks))
    cohort.barrier("roles configured")
    bucket = 3
    for round_idx, do_cpu_sync in enumerate((True, False)):
        alignment = 4 if not do_cpu_sync else 1
        if rank in ATTENTION:
            rows, scales, ids, weights = inputs(rank, round_idx)
            if round_idx == 0:
                with TestCase().assertRaisesRegex(ValueError, "a pair"):
                    buf.dispatch_send(rows, ids, weights)
                for invalid_scales in (scales[:, :-1], scales.bfloat16()):
                    with TestCase().assertRaisesRegex(ValueError, "scales"):
                        buf.dispatch_send((rows, invalid_scales), ids, weights)
            handle, _ = buf.dispatch_send(
                (rows, scales),
                ids,
                weights,
                num_max_tokens_per_rank=bucket,
                expert_alignment=alignment,
            )
            assert handle.channel_linked_list.shape[0] == buf._afd_dispatch_channels()
            combined, _, _ = buf.combine_recv(handle)
            torch.testing.assert_close(
                combined, reference(rows, scales, ids, weights), rtol=0, atol=0
            )
        else:
            (rows, scales), ids, weights, handle, _ = buf.dispatch_recv(
                with_weights=True,
                do_cpu_sync=do_cpu_sync,
                num_max_tokens_per_rank=bucket,
                expert_alignment=alignment,
                use_tma_aligned_col_major_sf=not do_cpu_sync,
            )
            if do_cpu_sync:
                assert scales.is_contiguous()
            else:
                assert scales.stride(0) == 1 and scales.stride(1) >= len(rows)
                assert scales.stride(1) * scales.element_size() % 16 == 0
            count = int(handle.num_recv_tokens_device.item())
            assert len(rows) == (count if do_cpu_sync else len(ATTENTION) * bucket)
            counts = torch.stack(
                [(ids[:count] == i).sum() for i in range(EXPERTS_PER_FFN)]
            )
            aligned = (counts + alignment - 1) // alignment * alignment
            assert torch.equal(handle.num_unaligned_recv_tokens_per_expert, counts)
            assert torch.equal(
                handle.psum_num_recv_tokens_per_expert, aligned.cumsum(0)
            )
            buf.combine_send(
                worker_reply(rank, round_idx, rows, scales, ids, weights, count), handle
            )
    torch.cuda.synchronize()
    buf.barrier(with_cpu_sync=True)
    cohort.barrier("FP8 done")
    buf.destroy()
    if rank == 0:
        print("Compact FP8 AFD with BF16 replies passed", flush=True)


def packed_inputs(rank, wire, round_idx):
    code_cols = HIDDEN // 2 if wire == "nvfp4" else HIDDEN
    scale_cols = HIDDEN // 16 if wire == "nvfp4" else HIDDEN // 512
    codes = (torch.arange(2 * code_cols).reshape(2, code_cols) + rank).to(torch.uint8)
    codes[:, 0] = torch.arange(len(codes)) + 2 * rank
    # Flip the high bit each round, preserving the order of the two token IDs.
    codes.bitwise_xor_(round_idx << 7)
    if wire != "nvfp4":
        codes = codes.view(torch.float8_e4m3fn)
    if wire == "fp8_unscaled":
        return codes, None
    scales = torch.arange(2 * scale_cols).reshape(2, scale_cols) + rank
    dtype = torch.uint8 if wire == "nvfp4" else torch.int32
    return codes, (scales + round_idx).to(dtype)


def run_packed(rank, wire):
    attention, ffn = (0, 2), (1, 3)
    cohort = make_cohort(rank, len(attention) + len(ffn))
    sizing = dict(
        max_num_scaleout_ranks=1,
        max_num_scaleup_ranks=len(cohort.world_ranks),
        dispatch_format=wire,
        hidden=HIDDEN,
        num_topk=1,
        num_max_tokens_per_rank=CAPACITY,
    )
    if rank in attention:
        buffer_cls, limits = ep.AFDAttentionBuffer, dict(max_ffn_ranks=len(ffn))
    else:
        buffer_cls, limits = ep.AFDFFNBuffer, dict(max_attention_ranks=len(attention))
    buf = buffer_cls(
        **limits,
        **sizing,
        world_rank=rank,
        store=cohort.store,
        num_experts_per_rank=1,
        explicitly_destroy=True,
    )
    assert buf.num_bytes == buffer_cls.get_buffer_size_hint(**limits, **sizing)
    buf.connect_ranks(list(cohort.peers))
    cohort.barrier("connected")
    buf.set_active_ranks(list(cohort.world_ranks))
    for round_idx, sync in enumerate((True, False)):
        if rank in attention:
            codes, scales = packed_inputs(rank, wire, round_idx)
            routes = torch.full((2, 1), attention.index(rank), dtype=ep.topk_idx_t)
            handle, _ = buf.dispatch_send(
                codes if scales is None else (codes, scales), routes
            )
            assert handle.channel_linked_list.shape[0] == buf._afd_dispatch_channels()
            combined, _, _ = buf.combine_recv(handle)
            expected = codes.view(torch.uint8)[:, :1].bfloat16()
            torch.testing.assert_close(
                combined, expected.expand(len(codes), HIDDEN), rtol=0, atol=0
            )
        else:
            column_major = wire != "nvfp4" and not sync
            if wire == "nvfp4" and sync:
                with TestCase().assertRaisesRegex(
                    RuntimeError, "NVFP4 scales must use row-major layout"
                ):
                    buf.dispatch_recv(use_tma_aligned_col_major_sf=True)
            payload, _, _, handle, _ = buf.dispatch_recv(
                do_cpu_sync=sync, use_tma_aligned_col_major_sf=column_major
            )
            source = attention[ffn.index(rank)]
            expected_codes, expected_scales = packed_inputs(source, wire, round_idx)
            codes, scales = payload if isinstance(payload, tuple) else (payload, None)
            received = codes[:2].view(torch.uint8)
            expected = expected_codes.view(torch.uint8)
            order, expected_order = received[:, 0].argsort(), expected[:, 0].argsort()
            assert torch.equal(received[order], expected[expected_order])
            if expected_scales is not None:
                if column_major:
                    assert scales.stride(0) == 1 and scales.stride(1) >= len(codes)
                    assert scales.stride(1) * scales.element_size() % 16 == 0
                assert scales.dtype == (
                    torch.float8_e4m3fn if wire == "nvfp4" else torch.int32
                )
                if wire == "nvfp4":
                    scales = scales.view(torch.uint8)
                assert torch.equal(scales[:2][order], expected_scales[expected_order])
            else:
                assert scales is None
            replies = codes.view(torch.uint8)[:, :1].bfloat16()
            buf.combine_send(replies.expand(-1, HIDDEN).contiguous(), handle)
    torch.cuda.synchronize()
    buf.barrier(with_cpu_sync=True)
    cohort.barrier("packed done")
    buf.destroy()


if __name__ == "__main__":
    torch.multiprocessing.spawn(run, nprocs=len(ATTENTION) + len(FFN))
    for format_name in ("nvfp4", "fp8_ue8m0", "fp8_unscaled"):
        torch.multiprocessing.spawn(run_packed, args=(format_name,), nprocs=4)
