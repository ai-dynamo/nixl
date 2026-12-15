# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python callbacks through real Manager, NSClient and NIXL/UCX."""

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
    import ctypes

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
