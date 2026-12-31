# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Registered copies execute through Rust's selected AUTO function."""

import ctypes
import gc
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import nixl_store as ns
import pytest

CPU = ns.MemoryType.CPU_DRAM


@pytest.fixture
def connected(peer_factory):
    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")
    yield store, peer
    store.close()


def test_registered_auto_copies_native_writes_and_exact_read_ranges(
    connected, cpu_copy
):
    store, _ = connected
    calls, escaped = [], []
    caller = threading.get_ident()

    def copy(dst, src, size):
        assert dst.device == src.device == CPU
        calls.append((size, threading.get_ident()))
        escaped.extend((dst, src))
        return cpu_copy(dst, src, size)

    store.register_copy_fn(CPU, CPU, copy)
    assert store.put(b"key", b"a\0\xffb").status == ns.Status.COMPLETED
    assert store.upsert(b"key", b"long\0\xff").status == ns.Status.COMPLETED
    destination = bytearray(b"?" * 10)
    result = store.get(b"key", destination)
    assert result.status == ns.Status.COMPLETED
    assert result.bytes_copied == 6
    assert destination == b"long\0\xff????"
    assert [size for size, _ in calls] == [4, 6, 6]
    assert len({thread for _, thread in calls}) == 1
    assert all(thread != caller for _, thread in calls)
    for view in escaped:
        with pytest.raises(RuntimeError):
            _ = view.ptr
        with pytest.raises(RuntimeError):
            _ = view.device


def test_replacement_and_none_follow_native_auto_selection(connected):
    store, _ = connected
    assert store.put(b"key", b"data").status == ns.Status.COMPLETED
    calls = []

    def selected(label):
        def copy(dst, src, size):
            calls.append(label)
            ctypes.memset(dst.ptr, ord(label), size)
            return ns.Status.COMPLETED

        return copy

    destination = bytearray(6)
    buffer = ns.BufferRef.from_buffer(destination)
    for label in ("x", "y"):
        store.register_copy_fn(CPU, CPU, selected(label))
        assert store.get(b"key", buffer).status == ns.Status.COMPLETED
        assert destination == label.encode() * 4 + b"\0\0"
    store.register_copy_fn(CPU, CPU, None)
    assert store.get(b"key", buffer).status == ns.Status.COMPLETED
    assert destination == b"data\0\0"
    assert calls == ["x", "y"]


@pytest.mark.parametrize(
    "returned, expected",
    [
        (ns.Status.COPY_FAILED, ns.Status.COPY_FAILED),
        (ns.Status.NO_COPY_FN_REGISTERED, ns.Status.NO_COPY_FN_REGISTERED),
        (ns.Status.UNSUPPORTED_DEVICE, ns.Status.UNSUPPORTED_DEVICE),
        (ns.Status.UNEXPECTED_COPY_SPEC, ns.Status.UNEXPECTED_COPY_SPEC),
        (ns.Status.TRANSFER_FAILED, ns.Status.COPY_FAILED),
        (None, ns.Status.COPY_FAILED),
        (0, ns.Status.COPY_FAILED),
    ],
)
def test_callback_return_maps_only_to_native_copy_outcomes(
    connected, returned, expected
):
    store, _ = connected
    store.put(b"key", b"data")
    store.register_copy_fn(CPU, CPU, lambda dst, src, size: returned)
    destination = bytearray(b"????")
    result = store.get(b"key", destination)
    assert result.status == expected
    assert result.destination_state == ns.DestinationState.MAY_BE_PARTIAL
    assert result.bytes_copied is None
    assert destination == b"????"


def test_exception_preserves_partial_destination_and_expires_views(connected):
    store, _ = connected
    store.put(b"key", b"data")
    escaped = []

    def copy(dst, src, size):
        escaped.extend((dst, src))
        ctypes.memmove(dst.ptr, src.ptr, 2)
        raise ValueError("copy stopped")

    store.register_copy_fn(CPU, CPU, copy)
    destination = bytearray(b"??????")
    result = store.get(b"key", destination)
    assert result.status == ns.Status.COPY_FAILED
    assert result.destination_state == ns.DestinationState.MAY_BE_PARTIAL
    assert destination == b"da????"
    for view in escaped:
        with pytest.raises(RuntimeError):
            _ = view.ptr


def test_close_releases_self_capturing_registered_callable(connected, cpu_copy):
    store, _ = connected

    class Copy:
        def __init__(self):
            self.connector = store

        def __call__(self, dst, src, size):
            return cpu_copy(dst, src, size)

    callback = Copy()
    retained = weakref.ref(callback)
    store.register_copy_fn(CPU, CPU, callback)
    del callback
    gc.collect()
    assert retained() is not None
    store.close()
    gc.collect()
    assert retained() is None


def test_replaced_callable_finalizer_can_enter_outside_native_registry_lock(
    connected, cpu_copy, disposable_callback_case
):
    if disposable_callback_case():
        return
    store, _ = connected
    store.put(b"key", b"data")
    finalized = []

    class Copy:
        def __call__(self, dst, src, size):
            return cpu_copy(dst, src, size)

        def __del__(self):
            finalized.append(store.size_query(b"key"))

    store.register_copy_fn(CPU, CPU, Copy())
    store.register_copy_fn(CPU, CPU, None)
    assert finalized == [4]


def test_registered_snapshot_survives_replacement_while_queued(
    connected, cpu_copy, disposable_callback_case
):
    if disposable_callback_case():
        return
    store, peer = connected
    store.put(b"a", b"A")
    peer.done(1)
    store.put(b"b", b"B")
    peer.done(2)
    entered, release = threading.Event(), threading.Event()
    calls = []

    class Old:
        def __call__(self, dst, src, size):
            calls.append("old")
            entered.set()
            assert release.wait(5)
            return cpu_copy(dst, src, size)

    callback = Old()
    retained = weakref.ref(callback)
    store.register_copy_fn(CPU, CPU, callback)
    del callback
    a, b = bytearray(1), bytearray(1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            first = pool.submit(store.get, b"a", a)
            assert entered.wait(5)
            second = pool.submit(store.get, b"b", b)
            while not peer.event().startswith("REQUEST 4 "):
                pass
            store.register_copy_fn(CPU, CPU, cpu_copy)
            assert retained() is not None
        finally:
            release.set()
        assert first.result(5).status == second.result(5).status == ns.Status.COMPLETED
    assert (a, b) == (b"A", b"B")
    assert calls == ["old", "old"]
    assert retained() is None


def test_registration_rejects_noncallables_without_changing_default(connected):
    store, _ = connected
    store.put(b"key", b"data")
    with pytest.raises(TypeError):
        store.register_copy_fn(CPU, CPU, object())
    destination = bytearray(4)
    assert store.get(b"key", destination).status == ns.Status.COMPLETED
    assert destination == b"data"


def test_worker_releases_last_callable_inside_native_reentry_scope(connected, cpu_copy):
    store, _ = connected
    store.put(b"key", b"data")
    finalized = []

    class Copy:
        def __call__(self, dst, src, size):
            store.register_copy_fn(CPU, CPU, None)
            return cpu_copy(dst, src, size)

        def __del__(self):
            try:
                store.size_query(b"key")
            except ns.StoreError as error:
                finalized.append(error.status)

    store.register_copy_fn(CPU, CPU, Copy())
    destination = bytearray(4)
    assert store.get(b"key", destination).status == ns.Status.COMPLETED
    assert destination == b"data"
    assert finalized == [ns.Status.REENTRY]


def test_callback_views_expose_exact_length_and_cannot_be_get_destinations(
    connected, peer_type, tmp_path, cpu_copy
):
    store, _ = connected
    store.put(b"key", b"data")
    directory = tmp_path / "other"
    directory.mkdir()
    peer = peer_type(directory)
    other = ns.Connector.connect(peer.socket, b"tenant")
    try:
        other.put(b"key", b"data")

        def checked(dst, src, size):
            assert dst.nbytes == src.nbytes == size == 4
            with pytest.raises(ValueError):
                other.get(b"key", src)
            with pytest.raises(ValueError):
                other.get(b"key", dst)
            return cpu_copy(dst, src, size)

        store.register_copy_fn(CPU, CPU, checked)
        destination = bytearray(b"?" * 8)
        result = store.get(b"key", destination)
        assert result.status == ns.Status.COMPLETED
        assert destination == b"data????"
    finally:
        other.close()
        peer.stop()
