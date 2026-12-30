# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the last rows of role-specific AFD arenas on four NVLink peers.

Run with python tests/elastic/test_afd_sizing.py from runtime/ep.
"""

import torch
from test_afd import make_cohort

from nixl.runtime import ep  # type: ignore[attr-defined]

CAPACITY = 513
HIDDEN = 4096
TOPK = 4
EXPERTS_PER_FFN = 4
ALIGNMENT = 16
SCALE_BLOCK = 128
ARENA_ALIGNMENT = 2 * 1024 * 1024


def align_rows(count):
    return (count + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def inputs(source, ffn_count, fp8, skew):
    tokens = torch.arange(CAPACITY)
    channels = torch.arange(HIDDEN)
    rows = ((tokens[:, None] + channels[None, :] + source) % 7 + 1).float()
    # An exact key for every source row, including the last token in the bucket.
    rows[:, 0] = source
    rows[:, 1] = tokens // 256
    rows[:, 2] = tokens // 16 % 16
    rows[:, 3] = tokens % 16
    rows = rows.to(torch.float8_e4m3fn if fp8 else torch.bfloat16)
    scales = None
    if fp8:
        groups = torch.arange(HIDDEN // SCALE_BLOCK)
        scales = ((groups[None, :] + tokens[:, None] + source) % 4 + 1).float() / 16
    if skew:
        selected = torch.arange(TOPK) + (ffn_count - 1) * EXPERTS_PER_FFN
    else:
        selected = torch.tensor([0, 1, EXPERTS_PER_FFN, 2 * EXPERTS_PER_FFN])
    ids = selected.to(ep.topk_idx_t).repeat(CAPACITY, 1)
    # Unequal FP8 fan-out weights expose the extra BF16 rounding of an FFN subtotal.
    coeffs = [0.25, 0.5, 1.0, 0.125] if skew else [0.25390625, 0.5, 1.0, 0.125]
    weights = torch.tensor(coeffs, dtype=torch.float32).repeat(CAPACITY, 1)
    return rows, scales, ids, weights


def decode(rows, scales):
    values = rows.float()
    if scales is not None:
        values *= scales.repeat_interleave(SCALE_BLOCK, dim=1)
    return values


def reply(values, expert, weight):
    return ((values + expert % EXPERTS_PER_FFN + 1) * weight).bfloat16()


def reference(rows, scales, ids, weights, ffn_count, allow_multiple_reduction):
    values = decode(rows, scales)
    total = torch.zeros_like(values)
    for worker in range(ffn_count):
        local = torch.zeros_like(values)
        for slot in range(TOPK):
            expert = ids[:, slot, None]
            coeff = weights[:, slot, None].masked_fill(
                expert // EXPERTS_PER_FFN != worker, 0
            )
            local += reply(values, expert, coeff).float()
        total += local.bfloat16().float() if allow_multiple_reduction else local
    return total.bfloat16()


def prepare_replies(worker, attention, ffn_count, received, do_cpu_sync, fp8, skew):
    payload, ids, weights, handle, _ = received
    rows, scales = payload if fp8 else (payload, None)
    assert ids is None and weights.shape == (len(rows),)
    expected_compact = (
        len(attention) * CAPACITY if not skew or worker == ffn_count - 1 else 0
    )
    assert handle.num_recv_tokens_device.item() == expected_compact
    assert handle._recv_count_is_exact == do_cpu_sync

    source_inputs = [inputs(source, ffn_count, fp8, skew) for source in attention]
    replies = torch.full(rows.shape, float("nan"), dtype=torch.bfloat16)
    start = 0
    host_counts = []
    for local_expert in range(EXPERTS_PER_FFN):
        expert = worker * EXPERTS_PER_FFN + local_expert
        bits, scales_expected, weights_expected = [], [], []
        for codes, sf, routes, coeff in source_inputs:
            token, slot = torch.where(routes == expert)
            bits.append(codes.view(torch.uint8 if fp8 else torch.int16)[token])
            weights_expected.append(coeff[token, slot])
            if fp8:
                scales_expected.append(sf[token])
        count = sum(len(part) for part in bits)
        end = int(handle.psum_num_recv_tokens_per_expert[local_expert].item())
        assert end == start + count
        assert handle.num_unaligned_recv_tokens_per_expert[local_expert].item() == count

        actual = rows[start:end]
        key = actual[:, :4].float().int()
        order = (
            key[:, 0] * 4096 + key[:, 1] * 256 + key[:, 2] * 16 + key[:, 3]
        ).argsort()
        actual_bits = actual.view(torch.uint8 if fp8 else torch.int16)
        assert torch.equal(actual_bits[order], torch.cat(bits))
        assert torch.equal(weights[start:end][order], torch.cat(weights_expected))
        actual_scales = scales[start:end] if fp8 else None
        if fp8:
            assert torch.equal(actual_scales[order], torch.cat(scales_expected))
        replies[start:end] = reply(
            decode(actual, actual_scales), expert, weights[start:end, None]
        )
        host_counts.append(align_rows(count))
        start = align_rows(end)
        assert rows[end:start].view(torch.uint8).count_nonzero().item() == 0
        assert weights[end:start].count_nonzero().item() == 0
        if fp8:
            assert scales[end:start].count_nonzero().item() == 0

    if do_cpu_sync:
        assert len(rows) == start
        assert handle.num_recv_tokens_per_expert_list == host_counts
    else:
        expected_allocation = align_rows(
            len(attention) * CAPACITY * min(TOPK, EXPERTS_PER_FFN)
            + (ALIGNMENT - 1) * EXPERTS_PER_FFN
        )
        assert len(rows) == expected_allocation
        assert not handle.num_recv_tokens_per_expert_list

    return replies


def run(rank, layout, fp8):
    world = len(layout)
    cohort = make_cohort(rank, world)
    attention = [peer for peer, role in enumerate(layout) if role == "A"]
    ffn = [peer for peer, role in enumerate(layout) if role == "F"]
    if rank in attention:
        buffer_cls = ep.AFDAttentionBuffer
        bound, num_peers = "max_ffn_ranks", len(ffn)
    else:
        buffer_cls = ep.AFDFFNBuffer
        bound, num_peers = "max_attention_ranks", len(attention)
    maxima = {"max_num_scaleout_ranks": 1, "max_num_scaleup_ranks": world}
    for multiple in (False, True):
        sizing = {
            **maxima,
            "allow_multiple_reduction": multiple,
            "num_max_tokens_per_rank": CAPACITY,
            "hidden": HIDDEN,
            "num_topk": TOPK,
        }
        union = ep.ElasticBuffer.get_buffer_size_hint(
            **sizing, use_fp8_dispatch=fp8, num_zero_copy_slots=0
        )
        options = {
            **sizing,
            "dispatch_format": "fp8" if fp8 else "bf16",
            bound: num_peers,
        }
        token_bytes = buffer_cls.get_buffer_size_hint(**options)
        assert ARENA_ALIGNMENT < token_bytes < union
        # Compare the actual peer count with the largest possible opposite roster.
        max_bytes = buffer_cls.get_buffer_size_hint(**(options | {bound: world - 1}))
        if num_peers == 1 and (rank in ffn or multiple):
            assert token_bytes < max_bytes
        else:
            assert token_bytes == max_bytes
        construction = {
            **options,
            "num_experts_per_rank": EXPERTS_PER_FFN,
            "world_rank": rank,
            "store": cohort.store,
            "explicitly_destroy": True,
        }
        if rank in ffn:
            construction["deterministic"] = multiple
        buf = buffer_cls(**construction)
        buf.connect_ranks(list(cohort.peers))
        cohort.barrier("connected")
        buf.set_active_ranks(list(cohort.world_ranks))
        cohort.barrier("roles configured")
        registered_bytes = buf.runtime.get_local_peer_info()[3]
        workspace_bytes = registered_bytes - token_bytes
        assert workspace_bytes > 0 and workspace_bytes % ARENA_ALIGNMENT == 0
        assert buf.num_bytes == token_bytes
        rounds = [(True, True), (False, True)]
        if len(ffn) > 1:
            rounds.append((False, False))
        if rank in ffn:
            stats = torch.zeros(EXPERTS_PER_FFN, dtype=torch.int32)
            expected_stats = torch.zeros_like(stats)
        producer = torch.cuda.Stream()
        ready = torch.cuda.Event(enable_timing=True)
        done = torch.cuda.Event(enable_timing=True)
        for do_cpu_sync, skew in rounds:
            overlap = not do_cpu_sync

            def stream_options(*, receive=False):
                if not overlap:
                    return {}
                producer.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(producer):
                    # Delay only the dependency under test on an independent stream.
                    options = dict(
                        allocate_on_comm_stream=True, async_with_compute_stream=True
                    )
                    if receive:
                        options["previous_event"] = buf.capture()
                    torch.cuda._sleep(40_000_000 if receive else 10_000_000)
                    ready.record()
                    key = (
                        "previous_event_before_epilogue"
                        if receive
                        else "previous_event"
                    )
                    options[key] = buf.capture()
                    return options

            def wait(event):
                if overlap:
                    done.record(buf.get_comm_stream())
                    event.current_stream_wait()
                    done.synchronize()
                    ready.synchronize()
                    assert ready.elapsed_time(done) >= 0

            if rank in attention:
                rows, scales, ids, weights = inputs(rank, len(ffn), fp8, skew)
                payload = (rows, scales) if fp8 else rows
                receipt, event = buf.dispatch_send(
                    payload,
                    ids,
                    weights,
                    do_expand=True,
                    expert_alignment=ALIGNMENT,
                    do_handle_copy=not overlap,
                    **stream_options(),
                )
                wait(event)
                assert (receipt.topk_idx.data_ptr() == ids.data_ptr()) == overlap
                assert torch.equal(receipt.topk_idx, ids)
                result, event = buf.combine_recv(
                    receipt,
                    **stream_options(receive=True),
                )
                wait(event)
                expected = reference(rows, scales, ids, weights, len(ffn), multiple)
                if fp8 and not skew and not multiple:
                    rounded = reference(rows, scales, ids, weights, len(ffn), True)
                    assert not torch.equal(expected, rounded)
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
            else:
                received = buf.dispatch_recv(
                    with_weights=True,
                    do_expand=True,
                    expert_alignment=ALIGNMENT,
                    do_cpu_sync=do_cpu_sync,
                    cumulative_local_expert_recv_stats=stats,
                    do_zero_padding=True,
                    **stream_options(receive=True),
                )
                wait(received[-1])
                handle = received[-2]
                if buf.deterministic:
                    # Expanded rows are ordered by source within each expert.
                    metadata = handle.recv_src_metadata[
                        : int(handle.num_recv_tokens_device.item())
                    ]
                    slots = metadata[:, 2:]
                    sources = metadata[:, :1].expand_as(slots)
                    valid = slots >= 0
                    ordered = sources[valid][slots[valid].argsort()]
                    for group in ordered.split(
                        handle.num_unaligned_recv_tokens_per_expert.tolist()
                    ):
                        assert torch.equal(group, group.sort().values)
                expected_stats += handle.num_unaligned_recv_tokens_per_expert
                assert torch.equal(stats, expected_stats)
                replies = prepare_replies(
                    ffn.index(rank),
                    attention,
                    len(ffn),
                    received,
                    do_cpu_sync,
                    fp8,
                    skew,
                )
                event = buf.combine_send(replies, received[-2], **stream_options())
                wait(event)
        torch.cuda.synchronize()
        buf.barrier(with_cpu_sync=True)
        cohort.barrier("sizing done")
        buf.destroy()


if __name__ == "__main__":
    torch.multiprocessing.spawn(run, args=("AFAA", False), nprocs=4)
    torch.multiprocessing.spawn(run, args=("FAFF", True), nprocs=4)
