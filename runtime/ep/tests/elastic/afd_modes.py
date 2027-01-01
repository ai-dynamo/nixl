# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional AFD arguments shared by the direct and hybrid replay tests."""

from itertools import product
from typing import NamedTuple

import torch
import torch.distributed as dist

from nixl.runtime import ep  # type: ignore[attr-defined]


class AFDMode(NamedTuple):
    expand: bool
    copy: bool
    biases: int
    previous: bool
    before_epilogue: bool
    asynchronous: bool
    allocate: bool

    @property
    def weighted(self):
        # Include a weighted handle copy with a producer event.
        return self.copy != self.previous or self == AFDMode(
            expand=False,
            copy=True,
            biases=0,
            previous=True,
            before_epilogue=False,
            asynchronous=True,
            allocate=True,
        )


def enumerate_afd_modes():
    flags = (False, True)
    for mode in product(flags, flags, range(3), flags, flags, flags, flags):
        case = AFDMode(*mode)
        if not case.previous or case.allocate:
            yield case


def check_afd_modes(buf, rank, workers, hidden, experts, fp8):
    device = torch.device("cuda", torch.cuda.current_device())
    producer = torch.cuda.Stream()
    source = rank not in workers
    weighted = buf.with_weights
    # Two selections coalesce on the first FFN. The last gets one, others none.
    last = len(workers) * experts - 1
    ids = torch.tensor([[0, 1, last]], device=device, dtype=ep.topk_idx_t)
    original_ids = ids.clone()
    x = torch.full((1, hidden), rank + 1, dtype=torch.bfloat16, device=device)
    sf = torch.full((1, hidden // 128), 2.0, device=device)
    weights = torch.tensor([[0.25, 0.5, 1.0]], device=device) if weighted else None
    wire = torch.empty_like(x, dtype=torch.float8_e4m3fn if fp8 else torch.bfloat16)
    biases = (torch.empty_like(x), torch.full_like(x, -1))
    stats = torch.zeros(experts, device=device, dtype=torch.int32)
    expected_stats = torch.zeros_like(stats)
    counts = torch.zeros_like(stats)
    if rank == workers[0]:
        counts[:2] = dist.get_world_size() - len(workers)
    elif rank == workers[-1]:
        counts[-1] = dist.get_world_size() - len(workers)

    def run_mode(mode):
        # Rotate receive options across the stream, handle and bias combinations.
        column_major = fp8 and (mode.asynchronous != mode.before_epilogue)
        padding = mode.expand and (mode.allocate != mode.copy)
        alignment = 4 if padding or mode.previous else 1
        bias = (None, biases[0], biases)[mode.biases]

        def streams(receive=False):
            kwargs = dict(
                async_with_compute_stream=mode.asynchronous,
                allocate_on_comm_stream=mode.allocate,
            )
            if mode.previous or (receive and mode.before_epilogue):
                producer.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(producer):
                    if mode.previous:
                        if source and not receive:
                            wire.copy_(x)
                        kwargs["previous_event"] = buf.capture()
                    if receive and mode.before_epilogue:
                        if source and mode.biases:
                            biases[0].copy_(x)
                        kwargs["previous_event_before_epilogue"] = buf.capture()
            return kwargs

        def wait(event):
            if mode.asynchronous:
                event.current_stream_wait()

        def forward(sync=False, out=None):
            if source:
                if not mode.previous:
                    wire.copy_(x)
                payload = (wire, sf) if fp8 else wire
                handle, event = buf.dispatch_send(
                    payload,
                    ids,
                    weights,
                    do_expand=mode.expand,
                    do_handle_copy=mode.copy,
                    **streams(),
                )
                wait(event)
                assert handle.expert_alignment == 1
                assert (handle.topk_idx.data_ptr() != ids.data_ptr()) == mode.copy
                if mode.copy:
                    # Reuse the caller's routes before combine reads the saved copy.
                    ids.fill_(-1)
                if mode.biases and not mode.before_epilogue:
                    biases[0].copy_(x)
                result, event = buf.combine_recv(
                    handle, bias=bias, out=out, **streams(True)
                )
                wait(event)
                if out is not None:
                    assert result.data_ptr() == out.data_ptr()
                if mode.copy:
                    ids.copy_(original_ids)
                return result
            payload, local_ids, w, handle, event = buf.dispatch_recv(
                do_cpu_sync=sync,
                do_expand=mode.expand,
                expert_alignment=alignment,
                cumulative_local_expert_recv_stats=stats,
                do_zero_padding=padding,
                use_tma_aligned_col_major_sf=column_major,
                **streams(True),
            )
            wait(event)
            assert handle.expert_alignment == alignment
            assert (w is not None) == weighted
            rows, scales = payload if fp8 else (payload, None)
            values = rows.float()
            if fp8:
                assert scales.stride(0) == (1 if column_major else hidden // 128)
                values *= scales.repeat_interleave(128, 1)
            if mode.expand:
                reply = values * w[:, None] if weighted else values
            else:
                valid = local_ids >= 0
                factors = torch.where(valid, w, 0) if weighted else valid
                reply = values * factors.sum(1, keepdim=True)
            wait(buf.combine_send(reply.bfloat16(), handle, **streams()))
            return rows, scales, w, handle

        def check(output):
            if source:
                expected = x * (2 if fp8 else 1) * (1.75 if weighted else 3)
                if mode.biases:
                    expected += x
                if mode.biases == 2:
                    expected -= 1
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
                return
            rows, scales, w, handle = output
            assert torch.equal(handle.num_unaligned_recv_tokens_per_expert, counts)
            expected_stats.add_(counts)
            assert torch.equal(stats, expected_stats)
            if padding:
                for end in handle.psum_num_recv_tokens_per_expert.tolist():
                    stop = (end + alignment - 1) // alignment * alignment
                    for tensor in (rows, scales, w):
                        if tensor is not None:
                            assert tensor[end:stop].float().count_nonzero().item() == 0

        # Host counts and the variable-length deterministic sort stay outside capture.
        buf.deterministic = True
        check(forward(sync=True, out=torch.empty_like(x) if source else None))
        buf.deterministic = False
        check(forward())
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        graph_out = torch.empty_like(x) if source else None
        with torch.cuda.graph(graph):
            captured = forward(out=graph_out)
        dist.barrier()
        for value in (rank + 2, rank + 1):
            x.fill_(value)
            graph.replay()
            check(captured)
        torch.cuda.synchronize()
        graph.reset()

    for mode in enumerate_afd_modes():
        if mode.weighted != weighted:
            continue
        try:
            run_mode(mode)
        except AssertionError as exc:
            raise AssertionError(f"{rank=} {fp8=} {mode=}") from exc
