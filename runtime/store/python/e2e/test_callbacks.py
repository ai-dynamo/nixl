# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python callbacks through real Manager, NSClient and NIXL/UCX."""

import ctypes
import threading

import nixl_store as ns
import pytest


def test_registered_auto_real_store(real_store, cpu_copy):
    store = ns.Connector.connect(real_store, b"callback-auto")
    seen = []
    caller = threading.get_ident()

    def copy(dst, src, size):
        seen.append((size, threading.get_ident()))
        return cpu_copy(dst, src, size)

    try:
        store.register_copy_fn(ns.MemoryType.CPU_DRAM, ns.MemoryType.CPU_DRAM, copy)
        assert store.put(b"key", b"a\0\xffb").status == ns.Status.COMPLETED
        assert store.upsert(b"key", b"long\0\xff").status == ns.Status.COMPLETED
        destination = bytearray(b"?" * 10)
        result = store.get(b"key", destination)
        assert result.status == ns.Status.COMPLETED
        assert result.bytes_copied == 6
        assert destination == b"long\0\xff????"
        assert [size for size, _ in seen] == [4, 6, 6]
        assert all(worker != caller for _, worker in seen)
        store.register_copy_fn(ns.MemoryType.CPU_DRAM, ns.MemoryType.CPU_DRAM, None)
        assert store.size_query(b"key") == 6
    finally:
        store.close()


def test_explicit_callback_real_store(real_store, cpu_copy):
    store = ns.Connector.connect(real_store, b"callback-explicit")
    calls = []

    def unexpected(dst, src, size):
        calls.append("auto")
        return ns.Status.COPY_FAILED

    try:
        assert store.put(b"key", b"data").status == ns.Status.COMPLETED
        store.register_copy_fn(
            ns.MemoryType.CPU_DRAM, ns.MemoryType.CPU_DRAM, unexpected
        )
        destination = bytearray(b"??????")
        result = store.get(
            b"key",
            destination,
            copy=cpu_copy,
        )
        assert result.status == ns.Status.COMPLETED
        assert result.bytes_copied == 4
        assert destination == b"data??"
        assert calls == []
    finally:
        store.close()


def test_explicit_failure_real_store_keeps_session_usable(real_store):
    store = ns.Connector.connect(real_store, b"callback-failure")

    def partial(dst, src, size):
        ctypes.memmove(dst.ptr, src.ptr, 2)
        raise ValueError("partial copy")

    try:
        assert store.put(b"key", b"data").status == ns.Status.COMPLETED
        destination = bytearray(b"??????")
        buffer = ns.BufferRef.from_buffer(destination)
        result = store.get(b"key", buffer, copy=partial)
        assert result.status == ns.Status.COPY_FAILED
        assert result.destination_state == ns.DestinationState.MAY_BE_PARTIAL
        assert destination == b"da????"
        assert store.get(b"key", buffer).status == ns.Status.COMPLETED
        assert destination == b"data??"
    finally:
        store.close()


def test_async_callback_rejection_preserves_real_store(real_store, cpu_copy):
    store = ns.Connector.connect(real_store, b"callback-admission")
    called = []
    cpu = ns.MemoryType.CPU_DRAM

    async def invalid(dst, src, size):
        called.append("async")
        return cpu_copy(dst, src, size)

    def previous(dst, src, size):
        called.append("previous")
        return cpu_copy(dst, src, size)

    try:
        assert store.put(b"key", b"data").status == ns.Status.COMPLETED
        store.register_copy_fn(cpu, cpu, previous)
        destination = bytearray(b"????")
        buffer = ns.BufferRef.from_buffer(destination)
        with pytest.raises(TypeError, match="synchronous"):
            store.register_copy_fn(cpu, cpu, invalid)
        with pytest.raises(TypeError, match="synchronous"):
            store.get(b"key", buffer, copy=invalid)
        assert called == []
        assert destination == b"????"
        assert store.get(b"key", buffer).status == ns.Status.COMPLETED
        assert destination == b"data"
        assert called == ["previous"]
        store.register_copy_fn(cpu, cpu, None)
        assert store.get(b"key", buffer).status == ns.Status.COMPLETED
        assert called == ["previous"]
    finally:
        store.close()


@pytest.fixture
def fail_middle_copy(cpu_copy):
    def copy(dst, src, size):
        if ctypes.string_at(src.ptr, size) == b"middle":
            ctypes.memmove(dst.ptr, src.ptr, 2)
            raise ValueError("partial copy")
        return cpu_copy(dst, src, size)

    return copy


def test_upsert_many_callback_failure_and_same_client_retry_real_store(
    real_store, fail_middle_copy
):
    store = ns.Connector.connect(real_store, b"callback-upsert-many-failure")
    try:
        assert store.put(b"b", b"original").status == ns.Status.COMPLETED
        upsert_results = store.upsert_many(
            [
                ns.PutItem(b"a", b"left"),
                ns.PutItem(b"b", b"middle"),
                ns.PutItem(b"c", b"right"),
            ],
            copy=fail_middle_copy,
        )
        assert [v.status for v in upsert_results] == [
            ns.Status.COMPLETED,
            ns.Status.COPY_FAILED,
            ns.Status.COMPLETED,
        ]
        targets = [bytearray(b"????????") for _ in range(3)]
        readback = store.get_many(
            [
                ns.GetItem(key, target)
                for key, target in zip([b"a", b"b", b"c"], targets, strict=True)
            ]
        )
        assert [v.status for v in readback] == [ns.Status.COMPLETED] * 3
        assert targets == [b"left????", b"original", b"right???"]

        assert store.upsert(b"b", b"retried").status == ns.Status.COMPLETED
        retried_target = bytearray(b"???????")
        retried = store.get(b"b", retried_target)
        assert retried.status == ns.Status.COMPLETED
        assert retried_target == b"retried"
    finally:
        store.close()


def test_put_many_callback_failure_and_same_client_retry_real_store(
    real_store, fail_middle_copy
):
    store = ns.Connector.connect(real_store, b"callback-put-many-failure")
    try:
        put_results = store.put_many(
            [
                ns.PutItem(b"fresh_ok", b"ok"),
                ns.PutItem(b"fresh_fail", b"middle"),
            ],
            copy=fail_middle_copy,
        )
        assert [v.status for v in put_results] == [
            ns.Status.COMPLETED,
            ns.Status.COPY_FAILED,
        ]
        assert [
            v.status for v in store.size_query_many([b"fresh_ok", b"fresh_fail"])
        ] == [ns.Status.COMPLETED, ns.Status.MISSING_KEY]

        assert store.put(b"fresh_fail", b"fixed").status == ns.Status.COMPLETED
        fixed_target = bytearray(b"?????")
        fixed = store.get(b"fresh_fail", fixed_target)
        assert fixed.status == ns.Status.COMPLETED
        assert fixed_target == b"fixed"
    finally:
        store.close()
