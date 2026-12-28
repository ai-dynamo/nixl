# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Logical Python batches through the real Manager, NSClient and NIXL/UCX."""

import asyncio

import nixl_store as ns
import pytest


def test_metadata_batches_real_store(real_store):
    store = ns.Connector.connect(real_store, b"metadata-batches")
    try:
        assert store.put(b"a", b"data").status == ns.Status.COMPLETED
        assert store.put(b"b", b"longer").status == ns.Status.COMPLETED
        result = store.size_query_many([b"b", b"missing", b"a"])
        assert [(value.status, value.size) for value in result] == [
            (ns.Status.COMPLETED, 6),
            (ns.Status.MISSING_KEY, None),
            (ns.Status.COMPLETED, 4),
        ]
        future = store.clear_many([b"a", b"missing", b"b"])

        async def observe():
            return await future

        expected = [ns.Status.COMPLETED, ns.Status.MISSING_KEY, ns.Status.COMPLETED]
        assert asyncio.run(observe()) == expected
        assert future.wait() == expected
        assert [v.status for v in store.size_query_many([b"a", b"b"])] == [
            ns.Status.MISSING_KEY,
            ns.Status.MISSING_KEY,
        ]
    finally:
        store.close()


def test_data_batches_real_store(real_store):
    store = ns.Connector.connect(real_store, b"data-batches")
    try:
        result = store.put_many(
            [ns.PutItem(b"a", b"A\0\xff"), ns.PutItem(b"b", b"BBBB")]
        )
        assert [value.status for value in result] == [ns.Status.COMPLETED] * 2
        assert (
            store.upsert_many([ns.PutItem(b"a", b"edited")])[0].status
            == ns.Status.COMPLETED
        )
        targets = [bytearray(b"????????") for _ in range(3)]
        result = store.get_many(
            [
                ns.GetItem(b"b", ns.BufferRef.from_buffer(targets[0])),
                ns.GetItem(b"missing", targets[1]),
                ns.GetItem(b"a", targets[2]),
            ]
        )
        assert [value.status for value in result] == [
            ns.Status.COMPLETED,
            ns.Status.MISSING_KEY,
            ns.Status.COMPLETED,
        ]
        assert [value.bytes_copied for value in result] == [4, None, 6]
        assert targets == [b"BBBB????", b"????????", b"edited??"]
    finally:
        store.close()


def test_large_get_batch_preserves_mixed_results_real_store(real_store):
    # With the Rust connector defaults, the record capacity and microbatch
    # item limit are both 64. The item limit per slice is min(64 // 2, 64) = 32.
    # These small values reach the item limit before the encoded byte limit.
    values = {
        str(index).encode(): bytes([index]) * (4 + index % 9) for index in range(65)
    }
    sentinel = b"\xff"
    store = ns.Connector.connect(real_store, b"large-batch")
    try:
        writes = store.put_many(
            [ns.PutItem(key, value) for key, value in values.items()]
        )
        for result, value in zip(writes, values.values(), strict=True):
            assert result.status == ns.Status.COMPLETED
            assert result.placement_descriptor is not None
            assert result.placement_descriptor.length == len(value)

        read_keys = list(reversed(values))
        missing_key = b"missing"
        # With 32 items per slice, zero-based indexes 63 and 64 are on
        # opposite sides of the second slice boundary.
        read_keys.insert(63, missing_key)
        short_key = read_keys[64]
        targets = [
            bytearray(sentinel * (2 if key == short_key else 16)) for key in read_keys
        ]
        results = store.get_many(
            [
                ns.GetItem(key, target)
                for key, target in zip(read_keys, targets, strict=True)
            ]
        )

        for key, target, result in zip(read_keys, targets, results, strict=True):
            if key == missing_key or key == short_key:
                expected_status = (
                    ns.Status.MISSING_KEY
                    if key == missing_key
                    else ns.Status.BUFFER_TOO_SMALL
                )
                assert result.status == expected_status, key
                assert result.destination_state == ns.DestinationState.UNTOUCHED, key
                assert result.bytes_copied is None, key
                assert target == sentinel * len(target), key
            else:
                assert result.status == ns.Status.COMPLETED, key
                assert result.destination_state == ns.DestinationState.COMPLETE, key
                assert result.bytes_copied == len(values[key]), key
                assert target == values[key].ljust(len(target), sentinel), key
    finally:
        store.close()


@pytest.mark.parametrize("explicit", [False, True])
def test_callback_batches_real_store(real_store, cpu_copy, explicit):
    store = ns.Connector.connect(real_store, b"callback-batches")
    calls = []

    def auto(dst, src, size):
        calls.append("auto")
        return cpu_copy(dst, src, size)

    def callback(dst, src, size):
        calls.append("explicit")
        return cpu_copy(dst, src, size)

    try:
        cpu = ns.MemoryType.CPU_DRAM
        store.register_copy_fn(cpu, cpu, auto)
        result = store.put_many(
            [ns.PutItem(b"a", b"A\0\xff"), ns.PutItem(b"b", b"BBBB")]
        )
        assert [v.status for v in result] == [ns.Status.COMPLETED] * 2
        assert (
            store.upsert_many([ns.PutItem(b"a", b"edited")])[0].status
            == ns.Status.COMPLETED
        )
        targets = [bytearray(b"????????") for _ in range(3)]
        result = store.get_many(
            [
                ns.GetItem(key, target)
                for key, target in zip([b"b", b"missing", b"a"], targets)
            ],
            copy=callback if explicit else None,
        )
        assert [v.status for v in result] == [
            ns.Status.COMPLETED,
            ns.Status.MISSING_KEY,
            ns.Status.COMPLETED,
        ]
        assert targets == [b"BBBB????", b"????????", b"edited??"]
        assert calls == ["auto"] * 3 + (["explicit"] if explicit else ["auto"]) * 2
    finally:
        store.close()
