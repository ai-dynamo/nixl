# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hybrid AFD compact BF16 smoke on two or three NVLink domains.

On one node per domain, with four visible GPUs on each node, run:
    torchrun --nnodes=DOMAINS --nproc-per-node=4 --node-rank=NODE_RANK \
        --master-addr=HOST --master-port=8361 tests/elastic/test_afd_hybrid.py
"""

import os
from unittest import TestCase

import torch
import torch.distributed as dist
from test_afd import check_attention_counters, check_counter_exchange
from test_afd_fp8 import HIDDEN as PACKED_HIDDEN
from test_afd_fp8 import packed_inputs

from nixl.runtime import ep  # type: ignore[attr-defined]

HIDDEN = 7168
TOPK = 3
EXPERTS_PER_FFN = 4
BUCKET = 8


def source_inputs(source, targets, cpu_sync, device):
    count = min(2 + source, BUCKET) if cpu_sync or source == 0 else 0
    channels = torch.arange(HIDDEN, dtype=torch.int32, device=device) % 4
    rows = torch.arange(count, dtype=torch.int32, device=device)
    x = (1 + 8 * source + rows[:, None] + channels).bfloat16()
    first, second = (index * EXPERTS_PER_FFN for index in targets)
    ids = torch.stack(
        (first + rows % 2, second + (rows + 1) % 2, first + rows % 2 + 2), dim=1
    )
    return x, ids.to(ep.topk_idx_t)


def worker_targets(source, ffn, width):
    local = [i for i, worker in enumerate(ffn) if worker // width == source // width]
    remote = [i for i, worker in enumerate(ffn) if worker // width != source // width]
    if not remote:
        return local[0], local[-1]
    if local:
        return local[source % len(local)], remote[source % len(remote)]
    # If two remote domains own experts, each token reaches both domains.
    first_domain = ffn[remote[0]] // width
    first = [i for i in remote if ffn[i] // width == first_domain]
    second = [i for i in remote if ffn[i] // width != first_domain]
    if second:
        return first[source % len(first)], second[source % len(second)]
    return remote[source % len(remote)], remote[(source + 1) % len(remote)]


def check_exchange(buf, rank, attention, ffn, width, cpu_sync, device):
    inputs = [
        source_inputs(i, worker_targets(source, ffn, width), cpu_sync, device)
        for i, source in enumerate(attention)
    ]
    alignment = 4 if cpu_sync else 1
    if rank in attention:
        x, routes = inputs[attention.index(rank)]
        handle, event = buf.dispatch_send(
            x,
            routes,
            torch.ones_like(routes, dtype=torch.float32),
            async_with_compute_stream=not cpu_sync,
        )
        if not cpu_sync:
            event.current_stream_wait()
        check_attention_counters(buf, handle)
        torch.testing.assert_close(handle.topk_idx, routes)
        actual, event = buf.combine_recv(handle, async_with_compute_stream=not cpu_sync)
        if event.event is not None:
            event.current_stream_wait()
        # Each FFN rounds its subtotal before sending it back to Attention.
        expected = torch.zeros_like(x, dtype=torch.float32)
        for worker in sorted(set(worker_targets(rank, ffn, width))):
            local = routes // EXPERTS_PER_FFN == worker
            subtotal = x.float() * local.sum(dim=1, keepdim=True)
            subtotal += routes.masked_fill(~local, 0).sum(dim=1, keepdim=True)
            expected += subtotal.bfloat16()
        expected = expected.bfloat16()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return

    expected_rows, expected_ids = [], []
    for x, routes in inputs:
        local = routes // EXPERTS_PER_FFN == ffn.index(rank)
        keep = local.any(dim=1)
        expected_rows.append(x[keep])
        expected_ids.append((routes % EXPERTS_PER_FFN).masked_fill(~local, -1)[keep])
    expected_x = torch.cat(expected_rows)
    expected_idx = torch.cat(expected_ids)
    count = len(expected_x)

    stats = torch.zeros(EXPERTS_PER_FFN, dtype=torch.int32, device=device)
    received, ids, weights, handle, event = buf.dispatch_recv(
        do_cpu_sync=cpu_sync,
        expert_alignment=alignment,
        cumulative_local_expert_recv_stats=stats,
        async_with_compute_stream=not cpu_sync,
    )
    if event.event is not None:
        event.current_stream_wait()
    if buf.deterministic:
        sources = handle.recv_src_metadata[:count, 0]
        assert torch.equal(sources, sources.sort().values)
    assert handle._recv_count_is_exact == cpu_sync
    assert received.shape == (count if cpu_sync else len(attention) * BUCKET, HIDDEN)
    assert ids.shape == (len(received), TOPK)

    torch.testing.assert_close(weights[:count], torch.ones_like(weights[:count]))

    # Per-worker BF16 reduction, with a poisoned tail for the device-count path.
    valid = ids[:count] >= 0
    local_ids = ids[:count] + ffn.index(rank) * EXPERTS_PER_FFN
    replies = torch.full_like(received, float("nan"))
    replies[:count] = (
        received[:count].float() * valid.sum(dim=1, keepdim=True)
        + local_ids.masked_fill(~valid, 0).sum(dim=1, keepdim=True)
    ).bfloat16()
    event = buf.combine_send(replies, handle, async_with_compute_stream=not cpu_sync)
    if not cpu_sync:
        event.current_stream_wait()

    # Arrival order may vary across sources and across the NVLink and RDMA paths.
    order = received[:count, 0].argsort()
    torch.testing.assert_close(received[:count][order], expected_x, rtol=0, atol=0)
    torch.testing.assert_close(ids[:count][order], expected_idx, rtol=0, atol=0)
    assert handle.num_recv_tokens_device.item() == count
    assert torch.equal(stats, handle.num_unaligned_recv_tokens_per_expert)
    if cpu_sync:
        assert handle.num_recv_tokens_per_expert_list == [
            ((expected_idx == i).sum().item() + alignment - 1) // alignment * alignment
            for i in range(EXPERTS_PER_FFN)
        ]
    else:
        assert not handle.num_recv_tokens_per_expert_list


def check_hybrid_intervals(config, group):
    # AFFF|FFFA. Rank 4 stages the remote reply to 0, then receives from 7 over NVLink.
    rank = config["world_rank"]
    attention = (0, 7)
    ffn = range(1, 7)
    target = 4
    hidden = 4096
    sms = 24
    options = dict(
        config,
        hidden=hidden,
        num_topk=1,
        num_experts_per_rank=1,
        num_launch_sms=sms,
        num_max_tokens_per_rank=3 * sms * 8 + 1,  # At most eight channels per SM.
    )
    buf = (
        ep.AFDFFNBuffer(max_attention_ranks=len(attention), **options)
        if rank in ffn
        else ep.AFDAttentionBuffer(max_ffn_ranks=len(ffn), **options)
    )
    buf.connect_ranks([peer for peer in range(8) if peer != rank])
    dist.barrier(group=group)
    buf.set_active_ranks(list(range(8)))
    assert buf._get_mode() == "hybrid"

    # Every channel rings after three records. Channel zero also rings for a fourth.
    count = 3 * buf._afd_dispatch_channels() + 1
    assert count <= buf.num_max_tokens_per_rank
    tokens = torch.arange(count)

    def payload(step):
        rows = torch.full((count, hidden), step + 1, dtype=torch.bfloat16)
        # Keep the token key exact in BF16 even above 256.
        rows[:, 0] = tokens // 32
        rows[:, 1] = tokens % 32
        return rows

    # Queue each combine before the next dispatch without synchronizing between rounds.
    sources = attention * 4
    if rank in ffn:
        received = []
        for _ in sources:
            rows, ids, _, handle, _ = buf.dispatch_recv(do_cpu_sync=False)
            buf.combine_send(-rows, handle)
            received.append((rows, ids, handle.num_recv_tokens_device))
        expected_count = count if rank == target else 0
        for step, (rows, ids, total) in enumerate(received):
            assert total.item() == expected_count
            if rank == target:
                assert ids[:count].count_nonzero().item() == 0
                order = (rows[:count, 0].int() * 32 + rows[:count, 1].int()).argsort()
                assert torch.equal(rows[:count][order], payload(step))
    else:
        routes = torch.full((count, 1), ffn.index(target), dtype=ep.topk_idx_t)
        replies = []
        for step, source in enumerate(sources):
            n = count if rank == source else 0
            x = payload(step)[:n]
            handle, _ = buf.dispatch_send(x, routes[:n])
            result, _ = buf.combine_recv(handle)
            replies.append((result, x))
            if rank == source == 0:
                torch.cuda._sleep(100000)
        for result, x in replies:
            assert torch.equal(result, -x)
    buf.barrier(with_cpu_sync=True)
    dist.barrier(group=group)
    buf.destroy()
    if rank == 0:
        print(
            f"AFD hybrid full and partial intervals passed with {count} tokens",
            flush=True,
        )


def check_packed_hybrid(rank, world, width, store, group, device, wire):
    attention = tuple(range(0, world, width))
    ffn = tuple(rank for rank in range(world) if rank not in attention)
    # Send each Attention rank's rows over a rail to the next domain.
    targets = {source: (source + width) % world + 1 for source in attention}
    sources = {target: source for source, target in targets.items()}
    sizing = dict(
        max_num_scaleout_ranks=world // width,
        max_num_scaleup_ranks=width,
        dispatch_format=wire,
        hidden=PACKED_HIDDEN,
        num_topk=1,
        num_max_tokens_per_rank=8,
    )
    if rank in attention:
        buffer_cls, limits = ep.AFDAttentionBuffer, dict(max_ffn_ranks=len(ffn))
    else:
        buffer_cls, limits = ep.AFDFFNBuffer, dict(max_attention_ranks=len(attention))
    buf = buffer_cls(
        **limits,
        **sizing,
        world_rank=rank,
        store=store,
        num_experts_per_rank=1,
        explicitly_destroy=True,
    )
    assert buf.num_bytes == buffer_cls.get_buffer_size_hint(**limits, **sizing)
    buf.connect_ranks([peer for peer in range(world) if peer != rank])
    dist.barrier(group=group)
    buf.set_active_ranks(list(range(world)))
    with torch.device(device):
        for round_idx, sync in enumerate((True, False)):
            if rank in attention:
                codes, scales = packed_inputs(rank, wire, round_idx)
                routes = torch.full(
                    (2, 1), ffn.index(targets[rank]), dtype=ep.topk_idx_t
                )
                handle, _ = buf.dispatch_send(
                    codes if scales is None else (codes, scales),
                    routes,
                    num_max_tokens_per_rank=4,
                )
                combined, _ = buf.combine_recv(handle)
                expected = codes.view(torch.uint8)[:, :1].bfloat16()
                torch.testing.assert_close(
                    combined, expected.expand(len(codes), PACKED_HIDDEN), rtol=0, atol=0
                )
            else:
                payload, _, _, handle, _ = buf.dispatch_recv(
                    do_cpu_sync=sync, num_max_tokens_per_rank=4
                )
                codes, scales = (
                    payload if isinstance(payload, tuple) else (payload, None)
                )
                source = sources.get(rank)
                assert handle.num_recv_tokens_device.item() == (
                    2 if source is not None else 0
                )
                if source is not None:
                    expected_codes, expected_scales = packed_inputs(
                        source, wire, round_idx
                    )
                    bits = codes[:2].view(torch.uint8)
                    order = bits[:, 0].argsort()
                    assert torch.equal(bits[order], expected_codes.view(torch.uint8))
                    if expected_scales is not None:
                        assert torch.equal(
                            scales[:2].view(torch.uint8)[order],
                            expected_scales.view(torch.uint8),
                        )
                    else:
                        assert scales is None
                replies = codes.view(torch.uint8)[:, :1].bfloat16()
                buf.combine_send(replies.expand(-1, PACKED_HIDDEN).contiguous(), handle)
    torch.cuda.synchronize()
    buf.barrier(with_cpu_sync=True)
    dist.barrier(group=group)
    buf.destroy()


@torch.inference_mode()
def main():
    width = int(os.environ["LOCAL_WORLD_SIZE"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    assert (width >= 2 and world == 2 * width) or (width, world) == (4, 12), (
        world,
        width,
    )
    domains = world // width
    group = dist.new_group(list(range(world)))
    store = dist.TCPStore(
        os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]) + 1, world, rank == 0
    )
    config = dict(
        world_rank=rank,
        store=store,
        max_num_scaleout_ranks=domains,
        max_num_scaleup_ranks=width,
        num_max_tokens_per_rank=BUCKET,
        hidden=HIDDEN,
        num_topk=TOPK,
        num_experts_per_rank=EXPERTS_PER_FFN,
        explicitly_destroy=True,
    )
    # A buffer sized for several domains uses direct routing with a single active domain.
    local_ranks = tuple(range(rank // width * width, (rank // width + 1) * width))
    buf = (
        ep.AFDAttentionBuffer(max_ffn_ranks=width - 1, **config, with_weights=True)
        if rank % width == 0
        else ep.AFDFFNBuffer(
            max_attention_ranks=1, **config, with_weights=True, deterministic=True
        )
    )
    buf.connect_ranks([peer for peer in local_ranks if peer != rank])
    dist.barrier(group=group)
    buf.set_active_ranks(local_ranks)
    assert buf._get_mode() == "direct"
    assert buf.get_active_ranks() == list(local_ranks)
    assert buf.runtime.get_rank_mapping() == [
        r % width if r in local_ranks else -1 for r in range(world)
    ]
    for cpu_sync in (True, False):
        check_exchange(
            buf, rank, local_ranks[:1], local_ranks[1:], width, cpu_sync, device
        )
        torch.cuda.synchronize()
        dist.barrier(group=group)
    buf.barrier(with_cpu_sync=True)
    dist.barrier(group=group)
    buf.destroy()

    sizing = dict(
        max_num_scaleout_ranks=domains,
        max_num_scaleup_ranks=width,
        num_max_tokens_per_rank=BUCKET,
        hidden=HIDDEN,
        num_topk=TOPK,
    )
    # Here both FFN and regular EP need the full dispatch inbox plus combine send storage.
    for fp8 in (False, True):
        probe = dict(
            sizing,
            max_num_scaleup_ranks=4,
            num_max_tokens_per_rank=2048,
            num_topk=1,
        )
        wire = "fp8" if fp8 else "bf16"
        # Reserve one domain for FFNs and the remaining domains for Attention.
        num_ffn = probe["max_num_scaleup_ranks"]
        num_attention = (domains - 1) * num_ffn
        assert (
            ep.AFDAttentionBuffer.get_buffer_size_hint(
                max_ffn_ranks=num_ffn, **probe, dispatch_format=wire
            )
            < ep.AFDFFNBuffer.get_buffer_size_hint(
                max_attention_ranks=num_attention, **probe, dispatch_format=wire
            )
            == ep.ElasticBuffer.get_buffer_size_hint(
                **probe, use_fp8_dispatch=fp8, num_zero_copy_slots=0
            )
        )
    placements = [("dedicated", tuple(range(width)))]
    if domains == 3:
        placements = [
            ("AAAA|AAAF|FFFF", tuple(range(7))),
            ("AAAA|AAAA|FFFF", tuple(range(8))),
        ]
    elif width == 4:
        placements = [
            ("AAAF|AAFF", (0, 1, 2, 4, 5)),
            ("AAAF|AAAF", (0, 1, 2, 4, 5, 6)),
            *placements,
        ]
    else:
        placements.insert(0, ("mixed", (0, width)))
    # Attention position zero in the second domain relays even when it sends no local tokens.
    for placement, attention in placements:
        ffn = tuple(peer for peer in range(world) if peer not in attention)
        if rank in attention:
            limits = dict(max_ffn_ranks=len(ffn))
            buf = ep.AFDAttentionBuffer(**limits, **config, with_weights=True)
        else:
            limits = dict(max_attention_ranks=len(attention))
            buf = ep.AFDFFNBuffer(
                **limits, **config, with_weights=True, deterministic=True
            )
        assert buf.num_bytes == type(buf).get_buffer_size_hint(**limits, **sizing)
        buf.connect_ranks([peer for peer in range(world) if peer != rank])
        dist.barrier(group=group)
        buf.set_active_ranks(list(range(world)))
        assert buf._get_mode() == "hybrid"
        for cpu_sync in (True, False):
            check_exchange(buf, rank, attention, ffn, width, cpu_sync, device)
            torch.cuda.synchronize()
            dist.barrier(group=group)
            if rank == 0:
                print(
                    f"AFD hybrid {domains}x{width} compact BF16 {placement} {cpu_sync=} passed",
                    flush=True,
                )
        buf.barrier(with_cpu_sync=True)
        dist.barrier(group=group)
        buf.destroy()
    if (domains, width) == (2, 4):
        with torch.device(device):
            check_hybrid_intervals(config, group)
        # Both outgoing histograms fit (two FFNs). Each domain's count row
        # covers four positions, including encoded zeros for Attention ranks.
        layout = "AAFAAFAA"
        if layout[rank] == "A":
            buffer_cls, limits = ep.AFDAttentionBuffer, dict(
                max_ffn_ranks=layout.count("F")
            )
        else:
            buffer_cls, limits = ep.AFDFFNBuffer, dict(
                max_attention_ranks=layout.count("A")
            )
        for experts in (512, 513):
            wide = dict(config, hidden=512, num_topk=1, num_experts_per_rank=experts)
            buf = buffer_cls(**limits, **wide)
            buf.connect_ranks([peer for peer in range(world) if peer != rank])
            dist.barrier(group=group)
            if experts == 513:
                with TestCase().assertRaisesRegex(RuntimeError, "AFD hybrid expert"):
                    buf.set_active_ranks(list(range(world)))
                assert not buf.runtime.is_activated
            else:
                buf.set_active_ranks(list(range(world)))
                assert buf._get_mode() == "hybrid"
                with torch.device(device):
                    check_counter_exchange(buf, rank, layout, wide["hidden"])
                buf.barrier(with_cpu_sync=True)
            dist.barrier(group=group)
            buf.destroy()
    for wire in ("nvfp4", "fp8_ue8m0", "fp8_unscaled"):
        check_packed_hybrid(rank, world, width, store, group, device, wire)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
