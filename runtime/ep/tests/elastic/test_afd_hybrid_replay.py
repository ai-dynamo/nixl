# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare direct and hybrid AFD dispatch/combine for the same five attention ranks.

Run eight torchrun processes on one NVLink fabric clique with
`--mode direct --output direct.json`. Then run four processes on each of two
NVLink domains with `--mode hybrid --output hybrid.json --reference direct.json`.
Both launches use attention ranks 0, 1, 2, 4, 5 and FFN ranks 3, 6, 7.
Hybrid swaps FFN world IDs 3 and 6 across domains to exercise expert routing
when physical placement differs from the FFN roster order.

Each launch checks eager and fixed-shape graph replay against its own oracle for
compact and expert-major receives, BF16 and FP8 payloads, and both reduction
settings. The optional reference compares all per-input observations across
topologies. Fabric records are written alongside each output.
"""

import argparse
import hashlib
import json
import os
from itertools import product
from pathlib import Path

import torch
import torch.distributed as dist
from afd_modes import check_afd_modes
from test_afd import check_attention_counters

from nixl.runtime import ep  # type: ignore[attr-defined]

ATTENTION = (0, 1, 2, 4, 5)
WORKERS = (3, 6, 7)
# Keep IDs sorted within each domain so rail peers use matching local GPUs.
HYBRID_WORLD_IDS = (0, 1, 2, 6, 3, 4, 5, 7)
BUCKET = 4
CAPACITY = 8
HIDDEN = 512
TOPK = 3
EXPERTS_PER_FFN = 4
ALIGNMENT = 4
SCALE_BLOCK = 128


def inputs(ordinal, phase, fp8, device, empty_relay):
    n = 0 if empty_relay and ATTENTION[ordinal] == 4 else BUCKET
    tokens = torch.arange(n, device=device)
    channels = torch.arange(HIDDEN, device=device)
    x = (channels + tokens[:, None] + ordinal + phase) % 5 - 2
    x[:, 0] = ordinal * BUCKET + tokens - 10
    x = x.to(torch.float8_e4m3fn if fp8 else torch.bfloat16)
    blocks = torch.arange(HIDDEN // SCALE_BLOCK, device=device)
    scales = (1 + (blocks + 2 * tokens[:, None] + ordinal + phase) % 4).float() / 8
    # Coalesce two expert assignments on even rows; odd rows reach all three FFNs.
    first = (tokens + ordinal + phase) % len(WORKERS)
    second = (first + 1) % len(WORKERS)
    third = torch.where(tokens % 2 == 0, first, (first + 2) % len(WORKERS))
    routes = torch.stack(
        (
            first * EXPERTS_PER_FFN,
            second * EXPERTS_PER_FFN + 1,
            third * EXPERTS_PER_FFN + 2 + tokens % 2,
        ),
        dim=1,
    )
    if phase == 1 and n:
        routes[0, 2] = -1
    if phase == 2:
        routes[ordinal:] = -1
    if phase == 3 and empty_relay:
        # In hybrid, idle FFN 3 and empty Attention 4 relay traffic from 0 and 1 to FFN 7.
        routes = routes % EXPERTS_PER_FFN + WORKERS.index(7) * EXPERTS_PER_FFN
    if phase == 4:
        routes.fill_(-1)
    weights = torch.tensor([0.5, 1, 1], dtype=torch.float32, device=device)
    weights = weights.roll(phase).repeat(n, 1)
    return x, scales, routes.to(ep.topk_idx_t), weights


def decode(rows, scales):
    rows = rows.float()
    if scales is not None:
        rows *= scales.repeat_interleave(SCALE_BLOCK, dim=1)
    return rows


def assert_exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def row_bits(rows, fp8):
    return rows.view(torch.uint8) if fp8 else rows


def tensor_hash(t):
    t = t.detach().contiguous()
    h = hashlib.sha256(f"{t.dtype}:{list(t.shape)}:".encode())
    h.update(t.reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def check_worker(output, sources, rank, fp8):
    records = []
    rows, scales, weights, handle = output
    assert (
        not handle._recv_count_is_exact and not handle.num_recv_tokens_per_expert_list
    )
    assert rows.shape[1] == HIDDEN and weights.shape == (len(rows),)
    assert rows.dtype == (torch.float8_e4m3fn if fp8 else torch.bfloat16)
    if fp8:
        assert scales.shape == (len(rows), HIDDEN // SCALE_BLOCK)
        assert scales.is_contiguous() and scales.dtype == torch.float32

    offset = (
        EXPERTS_PER_FFN * WORKERS.index(rank) if rank in WORKERS else -EXPERTS_PER_FFN
    )
    start = 0
    for local_expert in range(EXPERTS_PER_FFN):
        expert = offset + local_expert
        expected = []
        for x, sf, routes, w in sources:
            tokens, slots = torch.where(routes == expert)
            expected.append((row_bits(x, fp8)[tokens], sf[tokens], w[tokens, slots]))
        expected_x, expected_sf, expected_w = map(
            torch.cat, zip(*expected, strict=True)
        )
        count = len(expected_x)
        end = handle.psum_num_recv_tokens_per_expert[local_expert].item()
        assert start % ALIGNMENT == 0 and end == start + count
        assert handle.num_unaligned_recv_tokens_per_expert[local_expert].item() == count
        received = rows[start:end]
        order = received.float()[:, 0].argsort()
        assert_exact(row_bits(received, fp8)[order], expected_x)
        assert_exact(weights[start:end][order], expected_w)
        entry = dict(
            expert=expert,
            end=end,
            count=count,
            rows=tensor_hash(row_bits(received, fp8)[order]),
            weights=tensor_hash(weights[start:end][order]),
        )
        if fp8:
            assert_exact(scales[start:end][order], expected_sf)
            entry["scales"] = tensor_hash(scales[start:end][order])
        records.append(entry)
        start = (end + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT

    # Compact counts are distinct source rows, including rows selecting two local experts.
    compact_count = sum(
        ((routes >= offset) & (routes < offset + EXPERTS_PER_FFN)).any(1).sum().item()
        for _, _, routes, _ in sources
    )
    actual_count = handle.num_recv_tokens_device.item()
    assert actual_count == compact_count
    return {"expert_groups": records, "compact_count": actual_count}


def check_compact(output, sources, rank, fp8):
    rows, scales, weights, handle, local_ids = output
    offset = WORKERS.index(rank) * EXPERTS_PER_FFN
    expected = []
    for x, sf, routes, w in sources:
        local = (routes >= offset) & (routes < offset + EXPERTS_PER_FFN)
        keep = local.any(1)
        expected.append(
            (
                row_bits(x, fp8)[keep],
                sf[keep],
                (routes - offset).masked_fill(~local, -1)[keep],
                w[keep],
            )
        )
    x, sf, ids, w = map(torch.cat, zip(*expected, strict=True))
    count = handle.num_recv_tokens_device.item()
    assert count == len(x)
    assert (
        not handle._recv_count_is_exact and not handle.num_recv_tokens_per_expert_list
    )
    assert len(rows) == BUCKET * len(ATTENTION)
    assert local_ids.shape == weights.shape == (len(rows), TOPK)
    order = rows[:count, 0].float().argsort()
    actual = {
        "rows": row_bits(rows[:count], fp8)[order],
        "ids": local_ids[:count][order],
        "weights": weights[:count][order],
    }
    reference = {"rows": x, "ids": ids, "weights": w}
    if fp8:
        assert scales.dtype == torch.float32 and scales.is_contiguous()
        actual["scales"] = scales[:count][order]
        reference["scales"] = sf
    for name, tensor in actual.items():
        assert_exact(tensor, reference[name])
    return {
        "compact_count": count,
        **{name: tensor_hash(t) for name, t in actual.items()},
    }


def run_case(buf, rank, fp8, device, group, empty_relay, expanded):
    records = {}
    attention = rank in ATTENTION
    ordinal = ATTENTION.index(rank) if attention else None
    source = inputs(ordinal, 0, fp8, device, empty_relay) if attention else None
    offset = EXPERTS_PER_FFN * WORKERS.index(rank) if rank in WORKERS else 0

    def forward():
        if attention:
            x, sf, routes, weights = source
            handle, _ = buf.dispatch_send(
                (x, sf) if fp8 else x,
                routes,
                weights,
                num_max_tokens_per_rank=BUCKET,
                do_expand=expanded,
            )
            result, done = buf.combine_recv(handle)
            if done.event is not None:
                done.current_stream_wait()
            return result, handle
        payload, local_ids, weights, handle, _ = buf.dispatch_recv(
            do_cpu_sync=False,
            num_max_tokens_per_rank=BUCKET,
            do_expand=expanded,
            expert_alignment=ALIGNMENT if expanded else 1,
        )
        rows, scales = payload if fp8 else (payload, None)
        values = decode(rows, scales)
        row_idx = torch.arange(len(rows), device=device)
        reply = torch.full_like(values, float("nan"))
        if expanded:
            assert local_ids is None
            for expert in range(EXPERTS_PER_FFN):
                end = handle.psum_num_recv_tokens_per_expert[expert]
                count = handle.num_unaligned_recv_tokens_per_expert[expert]
                valid = ((row_idx >= end - count) & (row_idx < end))[:, None]
                contribution = (values + (offset + expert) / 8) * weights[:, None]
                reply = torch.where(valid, contribution, reply)
        else:
            contribution = torch.zeros_like(values)
            for k in range(TOPK):
                expert = local_ids[:, k, None]
                weighted = (values + (offset + expert) / 8) * weights[:, k, None]
                contribution += torch.where(expert >= 0, weighted.bfloat16().float(), 0)
            reply = torch.where(
                row_idx[:, None] < handle.num_recv_tokens_device, contribution, reply
            )
        if empty_relay and rank == 7:
            torch.cuda._sleep(100000)
        buf.combine_send(reply.bfloat16(), handle)
        return (
            (rows, scales, weights, handle)
            if expanded
            else (rows, scales, weights, handle, local_ids)
        )

    def check(output, sources):
        if attention:
            x, sf, routes, w = sources[ordinal]
            values = decode(x, sf if fp8 else None)
            expected = torch.zeros_like(values)
            for slot in range(TOPK):
                expert = routes[:, slot, None]
                reply = (values + expert / 8) * w[:, slot, None]
                # Each expert row crosses the reply wire as BF16.
                expected += torch.where(expert >= 0, reply.bfloat16().float(), 0)
            result, handle = output
            check_attention_counters(buf, handle)
            assert_exact(result, expected.bfloat16())
            return {
                "result": tensor_hash(result),
                "input": [tensor_hash(t) for t in (x, routes, w)],
                "input_scales": tensor_hash(sf) if fp8 else None,
            }
        return (check_worker if expanded else check_compact)(output, sources, rank, fp8)

    initial = [inputs(i, 0, fp8, device, empty_relay) for i in range(len(ATTENTION))]
    for eager in range(2):
        records[f"eager-{eager}"] = check(forward(), initial)
    torch.cuda.synchronize()
    dist.barrier(group=group)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = forward()
    torch.cuda.synchronize()
    dist.barrier(group=group)

    def load_phase(phase):
        sources = [
            inputs(i, phase, fp8, device, empty_relay) for i in range(len(ATTENTION))
        ]
        if attention:
            for dst, src in zip(source, sources[ordinal], strict=True):
                dst.copy_(src)
        return sources

    phases = (0, 1, 2, 3, 4, 0)
    # Finish eager execution with phase 1, so stale replies cannot satisfy the
    # first replay of phase 0. Both phases populate every FFN even with an empty relay.
    eager_steps = list(enumerate(phases))
    eager_steps.append(eager_steps.pop(1))
    for step, phase in eager_steps:
        sources = load_phase(phase)
        records[f"eager-{step}-phase-{phase}"] = check(forward(), sources)

    for step, phase in enumerate(phases):
        sources = load_phase(phase)
        graph.replay()
        replayed = check(captured, sources)
        eager = records[f"eager-{step}-phase-{phase}"]
        assert replayed == eager, (rank, step, phase, "eager/replay mismatch")
        records[f"replay-{step}-phase-{phase}"] = replayed
    torch.cuda.synchronize()
    dist.barrier(group=group)

    return records


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["direct", "hybrid"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    fabric_output = args.output.with_suffix(".fabric.json")
    if args.reference:
        for output in (args.output, fabric_output):
            if args.reference.resolve() == output.resolve() or (
                output.exists()
                and args.reference.exists()
                and output.samefile(args.reference)
            ):
                parser.error(
                    "--reference must differ from the replay and fabric outputs"
                )
    expected_topology = (
        (args.mode, 1, 8) if args.mode == "direct" else (args.mode, 2, 4)
    )
    local_size = int(os.environ["LOCAL_WORLD_SIZE"])
    assert local_size in ((4, 8) if args.mode == "direct" else (4,)), local_size
    records = {}
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 8
    group = dist.new_group(list(range(world)))
    store = dist.TCPStore(
        os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]) + 1, world, rank == 0
    )
    from nixl.runtime.ep.utils.nixl_fabric import (
        _validate_fabric_records,
        inspect_fabric_device,
    )

    devices = [None] * world
    dist.all_gather_object(devices, inspect_fabric_device(), group=group)
    if rank == 0:
        fabric_output.write_text(json.dumps(devices, indent=2) + "\n")
    observed = _validate_fabric_records(devices)
    assert tuple(observed) == expected_topology[1:], (observed, expected_topology)
    if args.mode == "direct" and local_size == 4:
        assert len({r["host_id"] for r in devices}) == 2
        assert all(r["fabric"] is not None for r in devices), devices
        assert (
            len(
                {
                    (r["fabric"]["cluster_uuid"], r["fabric"]["clique_id"])
                    for r in devices
                }
            )
            == 1
        ), devices

    # Fabric records and collectives stay in process order. AFD routes by world ID.
    afd_rank = HYBRID_WORLD_IDS[rank] if args.mode == "hybrid" else rank
    if afd_rank in ATTENTION:
        buffer_cls, limits = ep.AFDAttentionBuffer, dict(max_ffn_ranks=len(WORKERS))
    else:
        buffer_cls, limits = ep.AFDFFNBuffer, dict(max_attention_ranks=len(ATTENTION))
    for fp8 in (False, True):
        for multiple, weighted in product((False, True), repeat=2):
            buf = buffer_cls(
                **limits,
                world_rank=afd_rank,
                store=store,
                max_num_scaleout_ranks=expected_topology[1],
                max_num_scaleup_ranks=expected_topology[2],
                dispatch_format="fp8" if fp8 else "bf16",
                with_weights=weighted,
                allow_multiple_reduction=multiple,
                num_max_tokens_per_rank=CAPACITY,
                hidden=HIDDEN,
                num_topk=TOPK,
                num_experts_per_rank=EXPERTS_PER_FFN,
                explicitly_destroy=True,
            )
            buf.connect_ranks([peer for peer in range(world) if peer != afd_rank])
            dist.barrier(group=group)
            buf.set_active_ranks(list(range(world)))
            assert buf._get_mode() == args.mode
            if args.mode == "hybrid":
                mapping = buf.runtime.get_rank_mapping()
                assert mapping[afd_rank] == rank, mapping
                assert tuple(mapping[r] for r in WORKERS) == (4, 3, 7), mapping
            if weighted:
                for expanded, empty in product((False, True), repeat=2):
                    key = f"fp8={fp8},multiple={multiple},expanded={expanded},empty_relay_and_delay={empty}"
                    records[key] = run_case(
                        buf, afd_rank, fp8, device, group, empty, expanded
                    )
            check_afd_modes(buf, afd_rank, WORKERS, HIDDEN, EXPERTS_PER_FFN, fp8)
            buf.barrier(with_cpu_sync=True)
            dist.barrier(group=group)
            buf.destroy()
            if rank == 0:
                print(
                    f"AFD {args.mode} compact and expert-major replay {fp8=} {multiple=} {weighted=} passed",
                    flush=True,
                )
    all_records = [None] * world
    dist.all_gather_object(all_records, (afd_rank, records), group=group)
    if rank == 0:
        by_world_id = dict(all_records)
        data = {
            "role_ids": list(ATTENTION),
            "ffn_ids": list(WORKERS),
            "observations": [by_world_id[r] for r in range(world)],
        }
        if args.reference:
            expected = json.loads(args.reference.read_text())
            assert (
                data == expected
            ), f"{args.mode} replay observations differ from {args.reference}"
        args.output.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
        print(f"{args.mode} validated and wrote {args.output}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
