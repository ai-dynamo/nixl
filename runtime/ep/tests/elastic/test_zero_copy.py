# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zero-copy correctness for BF16 thresholds, slots and graphs, or quantized direct dispatch.

Launch one invocation per node with node-level WORLD_SIZE/RANK and MASTER_ADDR/MASTER_PORT,
with one worker per selected GPU. Hardware discovery determines the NVLink domains.
A multi-domain BF16 allocation additionally checks direct/hybrid graph reuse.
"""

import argparse
import os
from datetime import timedelta

import torch
import torch.distributed as dist
from buffer_setup import rank_coordinates
from test_elastic_ep import Case, GraphCase, check_dispatch, init_test_environment

from nixl.runtime.ep import ElasticBuffer
from nixl.runtime.ep.utils.nixl_bootstrap import NixlBootstrap


class ZeroCopyCase(Case):
    def __init__(self, buffer, args, counts, one_receiver=False):
        super().__init__(buffer, args)
        self.counts, self.one_receiver = counts, one_receiver

    def num_tokens_of(self, world_rank):
        return self.counts[world_rank]

    def routing(self, phase_idx, world_rank, phase):
        indices, weights = super().routing(phase_idx, world_rank, phase)
        if self.one_receiver:
            indices[:] = (
                torch.arange(self.num_topk)
                + phase[0] * self.buffer.num_experts_per_rank
            )
            weights.fill_(1 / self.num_topk)
        return indices, weights


def dispatch_checked(case, phase_idx, phase, *, do_cpu_sync=True, zero_copy_slot=0):
    indices, weights = case.routing(phase_idx, case.buffer.world_rank, phase)
    case.buffer.read_profile()
    result = case.buffer.dispatch(
        case.payload(case.payload_indices(case.buffer.world_rank)),
        indices,
        weights,
        zero_copy_slot=zero_copy_slot,
        **case.dispatch_kwargs(do_cpu_sync=do_cpu_sync),
    )
    profile = case.buffer.read_profile()
    assert profile["dispatch.copy_ready"].any(), "dispatch copy epilogue did not run"
    domains = {rank_coordinates(case.buffer, rank)[0] for rank in phase}
    expect_zero_copy = len(domains) == 1 and all(
        case.num_tokens_of(rank) > 1024 for rank in phase
    )
    used_zero_copy = not profile["dispatch.copy_submitted"].any().item()
    assert used_zero_copy == expect_zero_copy, (
        f"expected zero-copy={expect_zero_copy}, got {used_zero_copy}"
    )
    expected = case.expected_receive(
        phase, lambda src: case.routing(phase_idx, src, phase)
    )
    check_dispatch(
        case, phase, expected, *result[:4], "zero-copy eager", do_cpu_sync=do_cpu_sync
    )
    return result[:4]


def combine_checked(case, result, phase):
    _, indices, _, handle = result
    x = case.combine_input(
        handle.recv_src_metadata[:, 0], indices, handle.num_recv_tokens_device.item()
    )
    combined, _ = case.buffer.combine(x, handle)
    torch.cuda.synchronize()
    assert torch.equal(
        combined, case.combine_reference(phase, handle.topk_idx)
    ), "combine mismatch"


def check_quantized(buffer, args, full):
    assert len(full) > 1 and buffer._get_mode() == "direct"
    case = ZeroCopyCase(buffer, args, {r: args.num_tokens for r in full})
    first = dispatch_checked(case, 0, full)
    combine_checked(case, first, full)
    second = dispatch_checked(case, 1, full)
    combine_checked(case, second, full)
    for original, reused in zip(first[0], second[0]):
        assert (
            original.data_ptr() == reused.data_ptr()
        ), "quantized output did not reuse the slot"


@torch.inference_mode()
def worker(local_rank, num_local_ranks, args):
    num_nodes = int(os.getenv("WORLD_SIZE", "1"))
    node_rank = int(os.getenv("RANK", "0"))
    assert num_nodes > 0 and 0 <= node_rank < num_nodes
    rank = node_rank * num_local_ranks + local_rank
    size = num_nodes * num_local_ranks
    init_test_environment(local_rank, rank, args.seed)
    store = dist.TCPStore(
        os.getenv("MASTER_ADDR", "127.0.0.1"),
        int(os.getenv("MASTER_PORT", "8361")),
        world_size=size,
        is_master=rank == 0,
        timeout=timedelta(seconds=args.store_timeout_secs),
    )
    cohort = NixlBootstrap(store, rank, size, timeout_seconds=args.store_timeout_secs)

    def barrier():
        torch.cuda.synchronize()
        cohort.barrier("zero-copy")

    args.num_experts = 2 * size
    quantized = args.dtype != "bf16"
    buffer = ElasticBuffer(
        world_rank=rank,
        max_num_scaleout_ranks=cohort.num_scaleout_ranks,
        max_num_scaleup_ranks=cohort.num_scaleup_ranks,
        store=store,
        num_max_tokens_per_rank=args.num_tokens,
        hidden=args.hidden,
        num_topk=args.num_topk,
        num_experts_per_rank=2,
        num_launch_sms=args.num_sms,
        use_fp8_dispatch=quantized,
        num_zero_copy_slots=1 if quantized else 2,
        explicitly_destroy=True,
        num_cpu_timeout_secs=args.num_cpu_timeout_secs,
        num_gpu_timeout_secs=args.num_gpu_timeout_secs,
    )
    full = list(cohort.world_ranks)
    buffer.connect_ranks(cohort.peers, timeout_secs=args.store_timeout_secs)
    barrier()
    buffer.set_active_ranks(full)
    barrier()
    if quantized:
        check_quantized(buffer, args, full)
        buffer.barrier(with_cpu_sync=True)
        barrier()
    else:
        check_bf16(buffer, args, full, cohort, barrier)
    buffer.destroy()
    barrier()
    if rank == 0:
        print(
            f"{args.dtype} zero-copy correctness passed on {size} GPUs / {cohort.num_scaleout_ranks} domains",
            flush=True,
        )


def check_bf16(buffer, args, full, cohort, barrier):
    direct = [
        r for r in full if rank_coordinates(buffer, r)[0] == rank_coordinates(buffer)[0]
    ]

    def activate(phase):
        buffer.barrier(with_cpu_sync=True)
        barrier()
        buffer.set_active_ranks(phase)
        barrier()

    activate(direct)
    assert buffer._get_mode() == "direct"
    for batch in (1024, 1025, 4096):
        case = ZeroCopyCase(buffer, args, {r: batch for r in full})
        first = dispatch_checked(case, 0, direct)
        combine_checked(case, first, direct)
        first_tensors = (*first[:3], first[3].recv_src_metadata)
        snapshots = [tensor.clone() for tensor in first_tensors]

        second = dispatch_checked(case, 1, direct, zero_copy_slot=1)
        combine_checked(case, second, direct)
        assert first[0].data_ptr() != second[0].data_ptr(), "output slots alias"
        for tensor, snapshot in zip(first_tensors, snapshots):
            assert torch.equal(tensor, snapshot), "slot 1 overwrote a live slot 0 value"
        combine_checked(case, first, direct)

        third = dispatch_checked(case, 2, direct)
        combine_checked(case, third, direct)
        assert (third[0].data_ptr() == first[0].data_ptr()) == (
            batch > 1024
        ), "wrong slot eligibility"
        barrier()

    # Mixed input lengths fall back collectively; the second case has zero-token sources and receivers.
    for short_batch, one_receiver in ((1024, False), (0, True)):
        counts = {
            r: (1025 if rank_coordinates(buffer, r)[1] % 2 == 0 else short_batch)
            for r in full
        }
        case = ZeroCopyCase(buffer, args, counts, one_receiver=one_receiver)
        result = dispatch_checked(case, 3, direct)
        combine_checked(case, result, direct)
        if one_receiver and buffer.world_rank != direct[0]:
            assert result[3].num_recv_tokens == 0
        barrier()

    capture_phases = {r: full for r in full}
    case = ZeroCopyCase(buffer, args, {r: 1025 for r in full})
    graph = GraphCase(case, full, capture_phases, barrier)
    graph.capture()
    phases = [direct, full, direct] if cohort.num_scaleout_ranks > 1 else [direct]
    for phase in phases:
        activate(phase)
        graph.replay_and_check(phase, f"direct capture replayed {buffer._get_mode()}")
        barrier()
    graph.release()

    if cohort.num_scaleout_ranks > 1:
        activate(full)
        first = dispatch_checked(case, 0, full)
        combine_checked(case, first, full)
        second = dispatch_checked(case, 1, full, do_cpu_sync=False)
        combine_checked(case, second, full)
        if first[3].num_recv_tokens:
            assert (
                first[0].data_ptr() == second[0].data_ptr()
            ), "eager hybrid must reuse the selected slot"
            assert (
                first[3].recv_src_metadata.data_ptr()
                == second[3].recv_src_metadata.data_ptr()
            )
        graph = GraphCase(case, full, capture_phases, barrier)
        graph.capture()
        graph.replay_and_check(full, "hybrid capture")
        activate(direct)
        graph.replay_and_check(direct, "hybrid capture replayed direct")
        graph.release()

    activate(full)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("bf16", "fp8", "nvfp4"), default="bf16")
    parser.add_argument("--num-processes", type=int, default=4)
    parser.add_argument("--num-sms", type=int, default=24)
    parser.add_argument("--store-timeout-secs", type=int, default=300)
    parser.add_argument("--num-cpu-timeout-secs", type=int, default=100)
    parser.add_argument("--num-gpu-timeout-secs", type=int, default=100)
    parser.set_defaults(
        num_topk=2,
        seed=0,
        hot_rank_fraction=0.0,
    )
    args = parser.parse_args()
    args.num_tokens = 4096 if args.dtype == "bf16" else 2048
    args.hidden = 256 if args.dtype == "bf16" else 4096
    os.environ["NIXL_EP_ADAPTIVE_PROFILE"] = "1"
    torch.multiprocessing.spawn(
        worker, args=(args.num_processes, args), nprocs=args.num_processes
    )
