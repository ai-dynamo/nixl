# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay a fixed ordinary-copy AFD decode graph with changing contents and routes."""

import argparse
import statistics
from unittest import TestCase

import torch
import torch.distributed as dist
from test_afd import make_cohort

from nixl.runtime import ep  # type: ignore[attr-defined]

CAPACITY = 4
HIDDEN = 7168
ALIGNMENT = 4
EXPERTS_PER_FFN = 2
TOP_K = 3


def inputs(n, fp8):
    token = torch.arange(n, dtype=torch.float32)[:, None]
    group = torch.arange(HIDDEN // 128)[None, :] % 3
    data = (1 + token + group).repeat_interleave(128, dim=1)
    scale = (1 + token + group).float() if fp8 else None
    data = data.to(torch.float8_e4m3fn if fp8 else torch.bfloat16)
    # Alternate the expert that receives the singleton selection on the second FFN.
    ids = torch.cat((token * 0, token * 0 + 1, 2 + token % 2), 1).to(ep.topk_idx_t)
    weights = (
        torch.tensor([0.25, 0.5, 0.125], dtype=torch.float32).expand(n, 3).contiguous()
    )
    return data, scale, ids, weights


def run_case(buf, rank, fp8, expand, bucket):
    x, scale, ids, weights = inputs(bucket, fp8)
    base_x = x.clone()
    routes = ids.clone()
    base_sf = scale.clone() if fp8 else None
    base_weights = weights.clone()
    source = rank == 1
    alignment = ALIGNMENT if expand else 1
    options = {
        "num_max_tokens_per_rank": bucket,
        "do_expand": expand,
        "expert_alignment": alignment,
    }

    def forward():
        if source:
            payload = (x, scale) if fp8 else x
            handle, _ = buf.dispatch_send(payload, ids, weights, **options)
            return buf.combine_recv(handle)[0]
        payload, local_ids, w, handle, _ = buf.dispatch_recv(
            with_weights=True, do_cpu_sync=False, **options
        )
        row_capacity = bucket
        if expand:
            max_rows = bucket * min(TOP_K, EXPERTS_PER_FFN)
            max_rows += (alignment - 1) * EXPERTS_PER_FFN
            row_capacity = (max_rows + alignment - 1) // alignment * alignment
        assert handle.num_recv_tokens == bucket
        assert handle.recv_src_metadata.shape == (bucket, TOP_K + 2)
        assert w.shape == ((row_capacity,) if expand else (row_capacity, TOP_K))
        if fp8:
            data, sf = payload
            assert sf.shape == (row_capacity, HIDDEN // 128)
            rows = data.float() * sf.repeat_interleave(128, 1)
        else:
            rows = payload.float()
        assert rows.shape == (row_capacity, HIDDEN)
        index = torch.arange(len(rows))
        offset = 0 if rank == 0 else 2
        if expand:
            reply = torch.full_like(rows, float("nan"))
            ends = handle.psum_num_recv_tokens_per_expert
            for expert in range(2):
                start = (
                    ends[expert] - handle.num_unaligned_recv_tokens_per_expert[expert]
                )
                select = ((index >= start) & (index < ends[expert]))[:, None]
                reply = torch.where(
                    select, (rows + offset + expert + 1) * w[:, None], reply
                )
        else:
            reply = torch.zeros_like(rows)
            for slot in range(3):
                expert = local_ids[:, slot, None]
                reply += torch.where(
                    expert >= 0, (rows + offset + expert + 1) * w[:, slot, None], 0
                )
            reply.masked_fill_(
                index[:, None] >= handle.num_recv_tokens_device, float("nan")
            )
        buf.combine_send(reply.bfloat16(), handle)
        return handle.num_recv_tokens_device

    def check(actual):
        if source:
            values = x.float()
            if fp8:
                values *= scale.repeat_interleave(128, 1)
            expected = torch.zeros_like(values)
            for slot in range(3):
                expert = ids[:, slot, None]
                expected += torch.where(
                    expert >= 0, (values + expert + 1) * weights[:, slot, None], 0
                )
            torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)
        else:
            lo = 0 if rank == 0 else 2
            expected = ((ids >= lo) & (ids < lo + 2)).any(dim=1).sum()
            assert actual.item() == expected.item()

    for _ in range(2):
        check(forward())
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = forward()
    dist.barrier()
    samples = {"eager": [], "graph": []}
    for phase in range(5):
        ids.copy_(routes)
        if phase in (0, 3):
            ids.fill_(-1)
        elif phase == 2:
            ids.copy_((routes + 1) % 4)
            ids[0].fill_(-1)
        x.copy_((base_x.float() + phase).to(x.dtype))
        weights.copy_(base_weights.roll(phase, 1))
        if fp8:
            scale.copy_(base_sf + phase)
        for mode, durations in samples.items():
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            dist.barrier()
            start.record()
            if mode == "eager":
                actual = forward()
            else:
                graph.replay()
                actual = output
            end.record()
            end.synchronize()
            check(actual)
            elapsed = torch.tensor(start.elapsed_time(end) * 1000, dtype=torch.float32)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            durations.append(elapsed.item())
    if source:
        print(
            f"AFD graph fp8={fp8} expanded={expand} bucket={bucket} rank-max median us "
            f"eager={statistics.median(samples['eager']):.2f} "
            f"replay={statistics.median(samples['graph']):.2f}",
            flush=True,
        )


def run(rank):
    size = 3
    cohort = make_cohort(rank, size)
    dist.init_process_group(
        "nccl",
        store=dist.PrefixStore("afd-graph", cohort.store),
        rank=rank,
        world_size=size,
    )
    for fp8 in (False, True):
        buf = ep.ElasticBuffer(
            store=cohort.store,
            world_rank=rank,
            max_num_scaleout_ranks=1,
            max_num_scaleup_ranks=size,
            role=ep.AFDRole.ATTENTION if rank == 1 else ep.AFDRole.FFN,
            use_fp8_dispatch=fp8,
            num_max_tokens_per_rank=CAPACITY,
            hidden=HIDDEN,
            num_topk=TOP_K,
            num_experts_per_rank=EXPERTS_PER_FFN,
            explicitly_destroy=True,
        )
        buf.connect_ranks(list(cohort.peers))
        cohort.barrier("connected")
        buf.set_active_ranks(list(cohort.world_ranks))
        cohort.barrier("roles configured")
        for expand in (False, True):
            for bucket in (1, CAPACITY):
                run_case(buf, rank, fp8, expand, bucket)
        dist.barrier()
        buf.destroy()
    dist.destroy_process_group()


def run_shared_bucket(rank, check_overflow):
    size = 3
    cohort = make_cohort(rank, size)
    dist.init_process_group(
        "nccl",
        store=dist.PrefixStore("afd-graph", cohort.store),
        rank=rank,
        world_size=size,
    )
    source = rank != 1
    count = 3 if rank == 2 else 1
    bucket = 3
    x = (torch.arange(count, dtype=torch.bfloat16) + 4 * rank + 1)[:, None]
    x = x.expand(-1, HIDDEN).contiguous()
    options = {"do_expand": True, "expert_alignment": 1}

    for fp8 in (False, True):
        routes = torch.zeros((count, 1), dtype=ep.topk_idx_t)
        if rank == 2:
            routes[-1] = -1
        buf = ep.ElasticBuffer(
            store=cohort.store,
            world_rank=rank,
            max_num_scaleout_ranks=1,
            max_num_scaleup_ranks=size,
            role=ep.AFDRole.ATTENTION if source else ep.AFDRole.FFN,
            use_fp8_dispatch=fp8,
            num_max_tokens_per_rank=CAPACITY,
            hidden=HIDDEN,
            num_topk=1,
            num_experts_per_rank=1,
            explicitly_destroy=True,
        )
        buf.connect_ranks(list(cohort.peers))
        cohort.barrier("connected")
        buf.set_active_ranks(list(cohort.world_ranks))
        cohort.barrier("roles configured")
        payload = (
            (
                x.to(torch.float8_e4m3fn),
                torch.ones((count, HIDDEN // 128), dtype=torch.float32),
            )
            if fp8
            else x
        )

        if check_overflow and rank == 2:
            with TestCase().assertRaisesRegex(ValueError, "bucket"):
                buf.dispatch_send(
                    payload, routes, num_max_tokens_per_rank=bucket - 1, **options
                )

        def forward():
            if source:
                handle, _ = buf.dispatch_send(
                    payload, routes, num_max_tokens_per_rank=bucket, **options
                )
                return buf.combine_recv(handle)[0]
            rows, _, _, handle, _ = buf.dispatch_recv(
                do_cpu_sync=False, num_max_tokens_per_rank=bucket, **options
            )
            assert handle.num_recv_tokens == 2 * bucket
            assert handle.recv_src_metadata.shape == (2 * bucket, 3)
            if fp8:
                rows, scales = rows
                assert scales.shape == (2 * bucket, HIDDEN // 128)
                rows = rows.float() * scales.repeat_interleave(128, dim=1)
            assert rows.shape == (2 * bucket, HIDDEN)
            buf.combine_send(rows.to(torch.bfloat16), handle)
            return (
                handle.psum_num_recv_tokens_per_scaleup_rank[:3],
                handle.recv_src_metadata[:3, 0],
            )

        def check(result, source_tokens):
            if source:
                expected = torch.where(routes >= 0, x, 0)
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
            else:
                counts, token_ids = result
                assert counts.tolist() == [1, 1, 3]
                expected_ids = [0] + [2 * bucket + token for token in source_tokens]
                assert sorted(token_ids.tolist()) == expected_ids

        check(forward(), (0, 1))
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = forward()
        if rank == 2:
            routes[-1] = 0
            routes[0] = -1
        dist.barrier()
        graph.replay()
        check(result, (1, 2))
        dist.barrier()
        # Reset before destroying the buffer whose allocations the graph references.
        graph.reset()
        buf.destroy()
        if rank == 0:
            print(
                f"AFD shared bucket with masked routes passed eager and graph: {fp8=}",
                flush=True,
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-overflow", action="store_true")
    args = parser.parse_args()
    if not args.check_overflow:
        torch.multiprocessing.spawn(run, nprocs=3)
    torch.multiprocessing.spawn(
        run_shared_bucket, args=(args.check_overflow,), nprocs=3
    )
