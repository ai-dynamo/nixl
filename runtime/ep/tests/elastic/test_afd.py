# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-domain eager BF16 AFD. Run with four visible GPUs.

python tests/elastic/test_afd.py
python tests/elastic/test_afd.py --layouts AF,AFA
"""

import argparse
import inspect
import os
import time
from unittest import TestCase

import torch
import torch.distributed as dist

from nixl.runtime import ep  # type: ignore[attr-defined]
from nixl.runtime.ep.buffers.afd import _validate_afd_records
from nixl.runtime.ep.utils.nixl_bootstrap import NixlBootstrap

HIDDEN = 7168
TOPK = 3
EXPERTS_PER_FFN = 4
BUCKET = 8


def inputs(source, round_idx, attention, ffn, weighted=True):
    """Regenerate each source independently, including empty producers and idle FFNs."""
    count = 1 + (source + round_idx) % 4
    if round_idx in (0, 3) or (round_idx == 2 and source == attention[0]):
        count = 0
    if round_idx == 6:
        count = BUCKET
    rows = torch.arange(count, dtype=torch.int32)
    channels = torch.arange(HIDDEN, dtype=torch.int32) % 4
    x = (
        4 * (1 + BUCKET * source + rows[:, None] + channels + round_idx % 3)
    ).bfloat16()
    first = (rows + source + round_idx) % len(ffn)
    other = (first + 1) % len(ffn)
    if round_idx == 4:
        first = torch.zeros_like(rows)
        other = first
    ids = torch.stack((4 * first, 4 * first + 1, 4 * other + 2), dim=1)
    weights = torch.tensor([0.25, 0.5, 1.0], dtype=torch.float32).repeat(count, 1)
    if not weighted or round_idx == 5:
        weights.fill_(1.0)
    return x, ids.to(ep.topk_idx_t), weights


def reference(source, round_idx, attention, ffn, weighted):
    x, ids, weights = inputs(source, round_idx, attention, ffn, weighted)
    # Sum all selected expert contributions in original token order.
    out = torch.zeros_like(x, dtype=torch.float32)
    for k in range(TOPK):
        out += (x.float() + 4 * ids[:, k, None]) * weights[:, k, None]
    return out.bfloat16()


def check_worker(
    me,
    round_idx,
    attention,
    ffn,
    received,
    local_ids,
    weights,
    weighted,
    *,
    bounded_bucket=None,
    deterministic_handle=None,
):
    ordinal = ffn.index(me)
    rows, indices, coeffs, sources = [], [], [], []
    for source in attention:
        x, ids, w = inputs(source, round_idx, attention, ffn, weighted)
        local = ids // EXPERTS_PER_FFN == ordinal
        keep = local.any(dim=1)
        if deterministic_handle is not None:
            bucket = deterministic_handle.num_max_tokens_per_rank
            sources.append(source * bucket + torch.where(keep)[0])
        rows.append(x[keep])
        indices.append((ids % EXPERTS_PER_FFN).masked_fill(~local, -1)[keep])
        coeffs.append(w[keep])

    x, ids, w = map(torch.cat, (rows, indices, coeffs))
    allocated = len(received)
    assert allocated == (
        len(attention) * bounded_bucket if bounded_bucket is not None else len(x)
    )
    assert len(local_ids) == allocated and (
        weights is None or len(weights) == allocated
    )
    received, local_ids = received[: len(x)], local_ids[: len(x)]
    if weights is not None:
        weights = weights[: len(x)]
    if deterministic_handle is not None:
        metadata = deterministic_handle.recv_src_metadata[: len(x)]
        assert torch.equal(metadata[:, 0], torch.cat(sources))
        order = expected_order = slice(None)
    else:
        # Without deterministic sorting, wire arrival order is free.
        order = received[:, 0].argsort()
        expected_order = x[:, 0].argsort()
    assert received.dtype == torch.bfloat16
    assert torch.equal(received[order], x[expected_order]), (
        me,
        round_idx,
        received.shape,
        x.shape,
    )
    assert torch.equal(local_ids[order], ids[expected_order]), (me, round_idx)
    valid = ids[expected_order] >= 0
    if weighted:
        assert torch.equal(weights[order][valid], w[expected_order][valid]), (
            me,
            round_idx,
        )
    else:
        assert weights is None
        weights = torch.ones_like(local_ids, dtype=torch.float32)

    out = torch.zeros_like(received, dtype=torch.float32)
    for k in range(TOPK):
        expert = ordinal * EXPERTS_PER_FFN + local_ids[:, k, None]
        weight = weights[:, k, None].masked_fill(local_ids[:, k, None] < 0, 0)
        out += (received.float() + 4 * expert) * weight
    # NaN tail rows expose a combine that consumes the allocation instead of the device count.
    replies = torch.full((allocated, HIDDEN), float("nan"), dtype=torch.bfloat16)
    replies[: len(x)] = out.bfloat16()
    return replies, len(x)


def check_fused_parity(rank, cohort, attention, ffn, directional_result):
    # Regular EP reserves expert slots on every rank, including attention ranks.
    full = sorted(attention + ffn)
    fused = make_buffer(rank, cohort, len(full))
    x, logical_ids, weights = inputs(rank, 1, attention, ffn)
    physical = torch.tensor(ffn)[logical_ids // EXPERTS_PER_FFN] * EXPERTS_PER_FFN
    physical = (physical + logical_ids % EXPERTS_PER_FFN).to(ep.topk_idx_t)
    if rank in ffn:
        x, physical, weights = x[:0], physical[:0], weights[:0]
    rows, ids, w, handle, _ = fused.dispatch(x, physical, weights)
    if rank in ffn:
        replies, _ = check_worker(rank, 1, attention, ffn, rows, ids, w, True)
    else:
        assert len(rows) == 0
        replies = rows
    result, _ = fused.combine(replies, handle)
    if rank in attention:
        assert torch.equal(result, directional_result)
    torch.cuda.synchronize()
    fused.barrier(with_cpu_sync=True)
    cohort.barrier("fused done")
    fused.destroy()


def check_attention_counters(buf, handle):
    assert handle.num_recv_tokens_device.shape == ()
    assert handle.num_recv_tokens == handle.num_recv_tokens_device.item() == 0
    for counts, size in (
        (handle.psum_num_recv_tokens_per_scaleup_rank, buf.max_num_scaleup_ranks + 1),
        (handle.psum_num_recv_tokens_per_expert, buf.num_experts_per_rank),
        (handle.num_unaligned_recv_tokens_per_expert, buf.num_experts_per_rank),
    ):
        assert counts.shape == (size,)
        assert counts.count_nonzero().item() == 0


def check_counter_exchange(buf, rank, layout, hidden):
    # Hit the last public expert, clear every route, then reuse the same counters.
    experts = buf.num_experts_per_rank
    ffn = [i for i, role in enumerate(layout) if role == "F"]
    last_expert = len(ffn) * experts - 1
    stats = torch.zeros(experts, dtype=torch.int32)
    totals = torch.zeros_like(stats)
    for expert in (last_expert, -1, 0, last_expert):
        if layout[rank] == "A":
            x = torch.full((BUCKET, hidden), rank + 1, dtype=torch.bfloat16)
            ids = torch.full((BUCKET, 1), expert, dtype=ep.topk_idx_t)
            handle, _ = buf.dispatch_send(x, ids)
            result, _ = buf.combine_recv(handle)
            assert torch.equal(result, x if expert >= 0 else torch.zeros_like(x))
            continue

        rows, local_ids, _, handle, _ = buf.dispatch_recv(
            cumulative_local_expert_recv_stats=stats
        )
        buf.combine_send(rows, handle)
        counts = torch.zeros_like(stats)
        if expert >= 0 and rank == ffn[expert // experts]:
            counts[expert % experts] = layout.count("A") * BUCKET
            assert (local_ids == expert % experts).all()
        totals += counts
        assert len(rows) == counts.sum().item()
        assert handle.num_recv_tokens_per_expert_list == counts.tolist()
        assert torch.equal(handle.num_unaligned_recv_tokens_per_expert, counts)
        assert torch.equal(handle.psum_num_recv_tokens_per_expert, counts.cumsum(0))
        assert torch.equal(stats, totals)


def check_partial_retirement(rank, cohort, config):
    # FAFA. First retire both FFNs, then reconnect and retire just FFN 0.
    peers = list(cohort.peers)
    attention = [1, 3]
    options = dict(config, max_num_scaleup_ranks=4, num_experts_per_rank=1024)
    buf = (
        ep.AFDAttentionBuffer(max_ffn_ranks=2, **options)
        if rank in attention
        else ep.AFDFFNBuffer(max_attention_ranks=2, **options)
    )
    buf.connect_ranks(peers)
    cohort.barrier("connected before retirement")
    buf.disconnect_ranks([0, 2] if rank in attention else peers)
    if rank in attention:
        with TestCase().assertRaisesRegex(ValueError, "both attention and FFN"):
            buf.set_active_ranks(attention)
        assert not buf.runtime.is_activated
        buf.disconnect_ranks(buf.get_connected_ranks())
    cohort.barrier("all peers retired")

    buf.connect_ranks(peers)
    cohort.barrier("reconnected before retirement")
    with TestCase().assertRaisesRegex(RuntimeError, "Duplicate peer"):
        buf.disconnect_ranks([peers[-1]] * 2)
    assert set(buf.get_connected_ranks()) == set(peers)
    buf.disconnect_ranks([0] if rank else peers)
    cohort.barrier("first FFN retired")
    if rank:
        with TestCase().assertRaisesRegex(ValueError, "connected role roster"):
            buf.set_active_ranks(cohort.world_ranks)
        buf.set_active_ranks([1, 2, 3])
        buf.disconnect_ranks([])
        check_counter_exchange(buf, rank, "-AFA", config["hidden"])
        buf.barrier(with_cpu_sync=True)
    cohort.barrier("partial retirement done")
    buf.destroy()


def check_counter_capacity(rank, cohort):
    config = dict(
        world_rank=rank,
        store=cohort.store,
        max_num_scaleout_ranks=1,
        num_max_tokens_per_rank=BUCKET,
        hidden=512,
        num_topk=1,
        explicitly_destroy=True,
    )
    # The declared 72 ranks would exceed the old 2,048-slot constructor limit.
    options = dict(config, max_num_scaleup_ranks=72, num_experts_per_rank=32)
    wide = (
        ep.AFDAttentionBuffer(max_ffn_ranks=8, **options)
        if rank % 2
        else ep.AFDFFNBuffer(max_attention_ranks=64, **options)
    )
    wide.destroy()

    # With four GPUs, 3 x 683 exceeds the limit by one in just one direction.
    for layout, experts, error in (
        ("FAAA", 682, None),
        ("FAAA", 683, "AFD incoming expert"),
        ("FFFA", 683, "AFD outgoing expert"),
        ("FAFA", 1024, None),
    ):
        options = dict(
            config, max_num_scaleup_ranks=len(layout), num_experts_per_rank=experts
        )
        buf = (
            ep.AFDAttentionBuffer(max_ffn_ranks=layout.count("F"), **options)
            if layout[rank] == "A"
            else ep.AFDFFNBuffer(max_attention_ranks=layout.count("A"), **options)
        )
        buf.connect_ranks(list(cohort.peers))
        cohort.barrier("counter peers connected")
        if error:
            with TestCase().assertRaisesRegex(RuntimeError, error):
                buf.set_active_ranks(cohort.world_ranks)
            assert not buf.runtime.is_activated
        else:
            buf.set_active_ranks(cohort.world_ranks)
            check_counter_exchange(buf, rank, layout, config["hidden"])
            buf.barrier(with_cpu_sync=True)
        cohort.barrier("counter checks done")
        buf.destroy()
    check_partial_retirement(rank, cohort, config)


def check_buffer_api():
    assert not hasattr(ep, "AFDBuffer")
    assert not hasattr(ep, "AFDRole")
    fused = {"dispatch", "combine"}
    attention = {"dispatch_send", "combine_recv"}
    ffn = {"dispatch_recv", "combine_send"}
    for cls, methods in (
        (ep.ElasticBuffer, fused),
        (ep.AFDAttentionBuffer, attention),
        (ep.AFDFFNBuffer, ffn),
        (ep._C.ElasticBuffer, fused),
        (ep._C.AFDBuffer, attention | ffn),
    ):
        for name in fused | attention | ffn:
            assert hasattr(cls, name) == (name in methods), (cls, name)
    assert (
        "topk_weights" not in inspect.signature(ep.AFDFFNBuffer.combine_send).parameters
    )
    send = inspect.signature(ep.AFDAttentionBuffer.dispatch_send)
    recv = inspect.signature(ep.AFDFFNBuffer.dispatch_recv)
    assert "expert_alignment" not in send.parameters
    assert "expert_alignment" in recv.parameters
    assert "with_weights" not in recv.parameters
    assert issubclass(ep._C.ElasticBuffer, ep._C._BufferBase)
    assert issubclass(ep._C.AFDBuffer, ep._C._BufferBase)
    assert not hasattr(ep._C.ElasticBuffer, "get_afd_dispatch_channels")
    assert not hasattr(ep._C.ElasticBuffer, "is_activated")
    with TestCase().assertRaises(TypeError):
        ep._C._BufferBase()

    sizing = dict(
        max_num_scaleout_ranks=1,
        max_num_scaleup_ranks=2,
        num_max_tokens_per_rank=2048,
        hidden=HIDDEN,
        num_topk=TOPK,
    )
    construction = dict(
        sizing,
        world_rank=0,
        store=dist.HashStore(),
        num_experts_per_rank=EXPERTS_PER_FFN,
    )
    for cls, bound, unused in (
        (ep.ElasticBuffer, None, None),
        (ep.AFDAttentionBuffer, "max_ffn_ranks", "max_attention_ranks"),
        (ep.AFDFFNBuffer, "max_attention_ranks", "max_ffn_ranks"),
    ):
        for api, kwargs in ((cls, construction), (cls.get_buffer_size_hint, sizing)):
            options = kwargs.copy()
            if bound is not None:
                with TestCase().assertRaisesRegex(TypeError, bound):
                    api(**kwargs)
                params = inspect.signature(api).parameters
                assert params[bound].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
                names = list(params)
                assert names.index(bound) == names.index("max_num_scaleup_ranks") + 1
                options[bound] = 1
            with TestCase().assertRaisesRegex(TypeError, "role"):
                api(**options, role="ffn")
            for topk in (0, 33, True):
                with TestCase().assertRaisesRegex(ValueError, "num_topk"):
                    api(**dict(options, num_topk=topk))
            if cls is ep.ElasticBuffer:
                for slots in (-1, 0.0, False):
                    with TestCase().assertRaisesRegex(
                        ValueError, "nonnegative integer"
                    ):
                        api(**options, num_zero_copy_slots=slots)
                continue

            for invalid_limit in (None, True, 1.0):
                with TestCase().assertRaisesRegex(TypeError, "rank limit"):
                    api(**kwargs, **{bound: invalid_limit})
            for key, value in (
                (unused, 1),
                ("num_zero_copy_slots", 0),
                ("use_fp8_dispatch", True),
                ("afd_dispatch_format", "fp8"),
            ):
                with TestCase().assertRaisesRegex(TypeError, key):
                    api(**options, **{key: value})
            with TestCase().assertRaisesRegex(
                ValueError, "Unsupported AFD dispatch format"
            ):
                api(**options, dispatch_format="unknown")
            with TestCase().assertRaisesRegex(ValueError, "hidden divisible by 256"):
                api(**dict(options, hidden=128))
            for invalid in (0, sizing["max_num_scaleup_ranks"]):
                with TestCase().assertRaisesRegex(ValueError, "role bounds"):
                    api(**kwargs, **{bound: invalid})

    with TestCase().assertRaisesRegex(TypeError, "deterministic"):
        ep.AFDAttentionBuffer(max_ffn_ranks=1, **construction, deterministic=True)
    for cls, limit in (
        (ep.AFDAttentionBuffer, dict(max_ffn_ranks=1)),
        (ep.AFDFFNBuffer, dict(max_attention_ranks=1)),
    ):
        size = cls.get_buffer_size_hint
        mode = inspect.signature(cls).parameters["with_weights"]
        assert mode.kind is inspect.Parameter.KEYWORD_ONLY and mode.default is False
        assert "with_weights" not in inspect.signature(size).parameters
        for invalid in (0, 1, None, "False"):
            with TestCase().assertRaisesRegex(TypeError, "with_weights"):
                cls(**construction, **limit, with_weights=invalid)
        assert size(1, 2, 1, 2048, HIDDEN, TOPK) == size(
            **sizing, **limit, dispatch_format="bf16"
        )

    # Direct FFN ranks reserve dispatch space for the chosen wire format.
    size = ep.AFDFFNBuffer.get_buffer_size_hint
    ffn = dict(sizing, max_attention_ranks=1)
    fp8_bytes = size(**ffn, dispatch_format="fp8")
    assert fp8_bytes < size(**ffn, dispatch_format="bf16")
    for wire in ("fp8_ue8m0", "fp8_unscaled", "nvfp4"):
        assert size(**ffn, dispatch_format=wire) == fp8_bytes


def check_connection_records():
    mapping = {0: 0, 1: 1}
    layout = (True, HIDDEN, TOPK, EXPERTS_PER_FFN, BUCKET)
    attention = ("attention", "bf16", False, 192, 24, *layout)
    ffn = ("ffn", *attention[1:])
    for invalid in (ffn[:4], ffn[:5], ("ffn", "bf16", 0, *ffn[3:])):
        with TestCase().assertRaisesRegex(ValueError, "Invalid AFD connection record"):
            _validate_afd_records({0: attention, 1: invalid}, mapping, 1)
    with TestCase().assertRaisesRegex(ValueError, "both attention and FFN"):
        _validate_afd_records({0: attention, 1: attention}, mapping, 1)
    roles = {0: "attention", 1: "ffn"}
    mismatches = (
        ("allow_multiple_reduction", False),
        ("hidden", HIDDEN + 256),
        ("num_topk", TOPK + 1),
        ("num_experts_per_rank", EXPERTS_PER_FFN + 1),
        ("num_max_tokens_per_rank", BUCKET + 1),
    )
    for width in (1, 2):  # Hybrid and direct.
        assert _validate_afd_records({0: attention, 1: ffn}, mapping, width) == roles
        for index, (field, value) in enumerate(mismatches, start=5):
            peer = (*ffn[:index], value, *ffn[index + 1 :])
            with TestCase().assertRaisesRegex(ValueError, field):
                _validate_afd_records({0: attention, 1: peer}, mapping, width)
        weighted = ("ffn", "bf16", True, *ffn[3:])
        with TestCase().assertRaisesRegex(ValueError, "with_weights"):
            _validate_afd_records({0: attention, 1: weighted}, mapping, width)
        with TestCase().assertRaisesRegex(ValueError, "same dispatch format"):
            _validate_afd_records(
                {0: attention, 1: (ffn[0], "fp8", *ffn[2:])}, mapping, width
            )
    for channels, sms in ((144, 24), (192, 32)):
        records = {0: attention, 1: (*ffn[:3], channels, sms, *layout)}
        with TestCase().assertRaisesRegex(ValueError, "Incompatible hybrid AFD"):
            _validate_afd_records(records, mapping, 1)
        assert _validate_afd_records(records, mapping, 2) == roles


def check_native_receive_rejected(buf):
    streams = ep._C._StreamOptions(None, None, False, False)
    with TestCase().assertRaisesRegex(ValueError, "initialized AFD ffn"):
        buf.runtime.dispatch_recv(True, False, BUCKET, 1, None, False, False, streams)


def make_buffer(
    rank,
    cohort,
    size,
    buffer_cls=ep.ElasticBuffer,
    *,
    with_weights=False,
    reconnect_before_activation=False,
    **limits,
):
    sizing = dict(
        max_num_scaleout_ranks=1,
        max_num_scaleup_ranks=size,
        num_max_tokens_per_rank=BUCKET,
        hidden=HIDDEN,
        num_topk=TOPK,
    )
    config = dict(
        sizing,
        world_rank=rank,
        store=cohort.store,
        num_experts_per_rank=EXPERTS_PER_FFN,
        explicitly_destroy=True,
    )
    peers = list(cohort.peers)
    if reconnect_before_activation:
        # Both endpoints must reject a mixed round before native connection.
        mixed = (
            ep.ElasticBuffer(**config) if rank == 0 else buffer_cls(**config, **limits)
        )
        with TestCase().assertRaisesRegex(ValueError, "Cannot mix"):
            mixed.connect_ranks(peers)
        assert not mixed.get_connected_ranks()
        mixed.destroy()
        cohort.barrier("mixed round rejected")
    if buffer_cls is not ep.ElasticBuffer:
        config["with_weights"] = with_weights
    buf = buffer_cls(**config, **limits)
    if reconnect_before_activation:
        # Retry each rejected round on the same Attention buffer.
        for field, value in (
            ("with_weights", not with_weights),
            ("allow_multiple_reduction", False),
        ):
            candidate = buf
            if buffer_cls is ep.AFDFFNBuffer:
                candidate = buffer_cls(**(config | {field: value}), **limits)
            with TestCase().assertRaisesRegex(ValueError, field):
                candidate.connect_ranks(peers)
            assert not candidate.get_connected_ranks()
            assert not candidate.runtime.is_activated
            if candidate is not buf:
                candidate.destroy()
            cohort.barrier(f"{field} mismatch rejected")
    assert buf.num_bytes == buffer_cls.get_buffer_size_hint(**sizing, **limits)
    if buffer_cls is ep.ElasticBuffer:
        assert isinstance(buf.runtime, ep._C.ElasticBuffer)
    else:
        assert isinstance(buf.runtime, ep._C.AFDBuffer)
        assert buf.with_weights is with_weights
        with TestCase().assertRaises(AttributeError):
            buf.with_weights = not with_weights
        assert not buf.runtime.is_activated
        with TestCase().assertRaises(AttributeError):
            buf.runtime.is_activated = True
        # Native receives require activation even when the caller bypasses Python.
        check_native_receive_rejected(buf)
    buf.connect_ranks(peers)
    cohort.barrier("connected")
    # Prepared peer slots must not replace the committed singleton until activation.
    assert buf.get_active_ranks() == [rank]
    assert buf.runtime.get_rank_mapping() == [
        0 if r == rank else -1 for r in range(size)
    ]
    if reconnect_before_activation:
        # A connected peer does not activate either side of the exchange.
        assert not buf.runtime.is_activated
        with TestCase().assertRaisesRegex(ValueError, "initialized AFD"):
            if buffer_cls is ep.AFDAttentionBuffer:
                buf.dispatch_send(*inputs(rank, 1, [rank], peers))
            else:
                buf.dispatch_recv()
        buf.disconnect_ranks(peers)
        assert not buf.get_connected_ranks()
        assert not buf.runtime.is_activated
        assert buf.get_active_ranks() == [rank]
        check_native_receive_rejected(buf)
        cohort.barrier("retired before activation")
        buf.connect_ranks(peers)
        assert set(buf.get_connected_ranks()) == set(peers)
        cohort.barrier("reconnected before activation")
    buf.set_active_ranks(list(cohort.world_ranks))
    if buffer_cls is not ep.ElasticBuffer:
        assert buf.runtime.is_activated
    assert buf.get_active_ranks() == list(range(size))
    assert buf.runtime.get_rank_mapping() == list(range(size))
    return buf


def make_cohort(rank, size):
    torch.cuda.set_device(rank)
    torch.set_default_device("cuda")
    store = dist.TCPStore(
        os.getenv("MASTER_ADDR", "127.0.0.1"),
        int(os.getenv("MASTER_PORT", "29501")),
        size,
        rank == 0,
    )
    return NixlBootstrap(store, rank, size)


def check_invalid_combine_outputs(buf, handle, x):
    # Each rejection must happen before launching communication for this handle.
    misaligned = x.new_empty((x.numel() + 1,))[1:].view_as(x)
    for out in (
        x.flatten(),
        x[:-1],
        x.new_empty(x.shape, dtype=torch.float32),
        x.new_empty(x.shape, device="cpu"),
        x.new_empty((HIDDEN, len(x))).t(),
        x._neg_view(),
        misaligned,
    ):
        with TestCase().assertRaisesRegex(RuntimeError, "out->"):
            buf.combine_recv(handle, out=out)


def run(rank, layout, weighted):
    cohort = make_cohort(rank, len(layout))
    attention = [r for r, role in enumerate(layout) if role == "A"]
    ffn = [r for r, role in enumerate(layout) if role == "F"]
    if rank in attention:
        buffer_cls, limits = ep.AFDAttentionBuffer, dict(max_ffn_ranks=len(ffn))
    else:
        buffer_cls, limits = ep.AFDFFNBuffer, dict(max_attention_ranks=len(attention))
    buf = make_buffer(
        rank,
        cohort,
        len(layout),
        buffer_cls,
        with_weights=weighted,
        reconnect_before_activation=layout == "AF" and weighted,
        **limits,
    )
    cohort.barrier("roles configured")
    if layout == "AF" and weighted:
        buf.set_active_ranks(list(cohort.world_ranks))
        with TestCase().assertRaisesRegex(ValueError, "fixed"):
            buf.set_active_ranks([rank])
        with TestCase().assertRaisesRegex(ValueError, "fixed"):
            buf.disconnect_ranks(list(cohort.peers))
    streams = [torch.cuda.current_stream(), torch.cuda.Stream()]
    directional_result = None
    # Round 7 reuses the asymmetric counters after the repeated combine in round 6.
    for r in range(8):
        bucket = 4 if r in (1, 4) else BUCKET
        bounded = r in (3, 4, 6)
        stream = streams[r % 2]
        stream.wait_stream(streams[(r - 1) % 2])
        with torch.cuda.stream(stream):
            if rank in attention:
                x, ids, weights = inputs(rank, r, attention, ffn, weighted)
                topk_weights = weights if weighted else None
                if r == 1 and rank == attention[0]:
                    time.sleep(0.1)
                if r in (0, 1):
                    # Reject both empty and nonempty mismatches before a valid send.
                    with TestCase().assertRaisesRegex(
                        ValueError, "topk_weights.*with_weights"
                    ):
                        buf.dispatch_send(x, ids, None if weighted else weights)
                if r == 0:
                    check_native_receive_rejected(buf)
                    with TestCase().assertRaisesRegex(ValueError, "bucket"):
                        buf.dispatch_send(
                            x, ids, topk_weights, num_max_tokens_per_rank=BUCKET + 1
                        )
                    with TestCase().assertRaises(ValueError):
                        buf.dispatch_send(x.float(), ids, topk_weights)
                handle, _ = buf.dispatch_send(
                    x, ids, topk_weights, num_max_tokens_per_rank=bucket
                )
                if r == 1 and layout == "AF" and weighted:
                    check_invalid_combine_outputs(buf, handle, x)
                if r == 4 and rank == attention[-1]:
                    time.sleep(0.1)
                assert handle.num_max_tokens_per_rank == bucket
                if r == 5:
                    buf.barrier()
                if r == 6:
                    # FFNs must finish the first combine before Attention enters it.
                    cohort.barrier("replies sent")
                result, _ = buf.combine_recv(handle)
                if r == 6:
                    repeated, _ = buf.combine_recv(handle)
                    assert torch.equal(repeated, -result)
                check_attention_counters(buf, handle)
                if r == 1 and layout == "FAFA":
                    directional_result = result
                assert torch.equal(
                    result, reference(rank, r, attention, ffn, weighted)
                ), (rank, r)
            else:
                if r == 2 and rank == ffn[-1]:
                    time.sleep(0.1)
                if r == 0:
                    with TestCase().assertRaisesRegex(ValueError, "bucket"):
                        buf.dispatch_recv(num_max_tokens_per_rank=BUCKET + 1)
                    with TestCase().assertRaises(ValueError):
                        buf.dispatch_recv(do_expand=True, expert_alignment=0)
                buf.deterministic = r in (3, 6, 7)
                overlap = buf.deterministic and bounded
                received, ids, weights, handle, event = buf.dispatch_recv(
                    do_cpu_sync=not bounded,
                    async_with_compute_stream=overlap,
                    num_max_tokens_per_rank=bucket,
                )
                assert handle.num_max_tokens_per_rank == bucket
                assert handle.topk_idx.shape == (0, TOPK)
                assert handle.topk_idx.dtype == ep.topk_idx_t
                assert handle.topk_idx.device == received.device
                if overlap:
                    event.current_stream_wait()
                assert handle._recv_count_is_exact == (not bounded)
                if bounded:
                    assert not handle.num_recv_tokens_per_expert_list
                replies, count = check_worker(
                    rank,
                    r,
                    attention,
                    ffn,
                    received,
                    ids,
                    weights,
                    weighted,
                    bounded_bucket=bucket if bounded else None,
                    deterministic_handle=handle if buf.deterministic else None,
                )
                if r == 5:
                    buf.barrier()
                    if rank == ffn[0]:
                        time.sleep(0.1)
                buf.combine_send(replies, handle)
                if r == 6:
                    torch.cuda.synchronize()
                    cohort.barrier("replies sent")
                    buf.combine_send(-replies, handle)
                assert handle.num_recv_tokens_device.item() == count
    torch.cuda.synchronize()
    buf.barrier(with_cpu_sync=True)
    cohort.barrier("directional done")
    buf.destroy()
    if layout == "FAFA":
        check_fused_parity(rank, cohort, attention, ffn, directional_result)
        check_counter_capacity(rank, cohort)
    if rank == 0:
        print(f"AFD {layout} weighted={weighted} passed", flush=True)


if __name__ == "__main__":
    check_buffer_api()
    check_connection_records()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layouts", default="AF,FAF,AFA,FAFA")
    args = parser.parse_args()
    for layout in args.layouts.split(","):
        assert set(layout) == {"A", "F"}, layout
        torch.multiprocessing.spawn(run, args=(layout, True), nprocs=len(layout))
        if layout == "AF":
            torch.multiprocessing.spawn(run, args=(layout, False), nprocs=len(layout))
