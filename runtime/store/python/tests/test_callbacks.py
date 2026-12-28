# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit callbacks preserve native selection, failure and drain semantics."""

import asyncio
import ctypes
import gc
import os
import signal
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor, TimeoutError

import nixl_store as ns
import pytest

CPU = ns.MemoryType.CPU_DRAM


@pytest.fixture
def connected(peer_factory):
    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")
    yield store, peer
    store.close()


def test_explicit_callback_bypasses_registered_auto(connected, cpu_copy):
    store, _ = connected
    store.put(b"key", b"data")
    calls = []

    def auto(dst, src, size):
        calls.append("auto")
        return cpu_copy(dst, src, size)

    def explicit(dst, src, size):
        calls.append(("explicit", size))
        ctypes.memset(dst.ptr, ord("x"), size)
        return ns.Status.COMPLETED

    store.register_copy_fn(CPU, CPU, auto)
    destination = bytearray(b"??????")
    buffer = ns.BufferRef.from_buffer(destination)
    result = store.get(b"key", buffer, copy=explicit)
    assert result.status == ns.Status.COMPLETED
    assert result.bytes_copied == 4
    assert destination == b"xxxx??"
    assert calls == [("explicit", 4)]
    assert store.get(b"key", buffer, copy=None).status == ns.Status.COMPLETED
    assert destination == b"data??"
    assert calls == [("explicit", 4), "auto"]


@pytest.mark.parametrize("entry", ["get", "GetItem"])
def test_callback_views_cannot_be_get_destinations(connected, cpu_copy, entry):
    store, _ = connected
    rejected = []

    def copy(dst, src, size):
        try:
            if entry == "GetItem":
                ns.GetItem(b"seed", dst)
            else:
                # Same-attachment reentry prevents native access if the binding
                # check is missing.
                store.get(b"seed", dst)
        except ValueError as error:
            rejected.append(str(error))
        return cpu_copy(dst, src, size)

    result = store.put(b"outer", b"value", copy=copy)
    assert result.status == ns.Status.COMPLETED
    assert rejected == ["callback BufferRef cannot be used as a GET destination"]


def test_noncallable_copy_does_not_submit(connected):
    store, peer = connected
    destination = bytearray(b"????")
    with pytest.raises(TypeError, match="^copy must be callable or None$"):
        store.get(b"seed", destination, copy=object())
    assert destination == b"????"
    assert store.size_query(b"seed") == 4
    assert peer.event().startswith("REQUEST 1 ")
    assert peer.event() == "DONE 1"


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt, SystemExit])
def test_explicit_exception_keeps_partial_destination(connected, error):
    store, _ = connected
    store.put(b"key", b"data")

    def copy(dst, src, size):
        ctypes.memmove(dst.ptr, src.ptr, 2)
        raise error("callback failed")

    destination = bytearray(b"??????")
    result = store.get(
        b"key",
        destination,
        copy=copy,
    )
    assert result.status == ns.Status.COPY_FAILED
    assert result.destination_state == ns.DestinationState.MAY_BE_PARTIAL
    assert result.bytes_copied is None
    assert destination == b"da????"


def test_invalid_result_cleanup_sees_expired_views_without_await_hooks(connected):
    store, _ = connected
    store.put(b"key", b"data")
    expired, hooks = [], []

    def copy(dst, src, size):
        class Invalid:
            def __getattribute__(self, name):
                if name in ("__await__", "close"):
                    hooks.append(name)
                return object.__getattribute__(self, name)

            def __del__(self):
                try:
                    _ = dst.ptr
                except RuntimeError:
                    expired.append(True)
                else:
                    expired.append(False)

        return Invalid()

    result = store.get(
        b"key",
        bytearray(4),
        copy=copy,
    )
    assert result.status == ns.Status.COPY_FAILED
    assert expired == [True]
    assert hooks == []


def test_coroutine_return_is_closed_without_running_async_work(connected):
    store, _ = connected
    store.put(b"key", b"data")
    executed = []

    async def async_copy(dst, src, size):
        executed.append(True)
        return ns.Status.COMPLETED

    def copy(dst, src, size):
        return async_copy(dst, src, size)

    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        result = store.get(
            b"key",
            bytearray(4),
            copy=copy,
        )
        gc.collect()
    assert result.status == ns.Status.COPY_FAILED
    assert executed == []
    assert not any(issubclass(w.category, RuntimeWarning) for w in observed)


def test_completed_asyncio_future_is_not_a_synchronous_status(connected):
    store, _ = connected
    store.put(b"key", b"data")
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        future.set_result(ns.Status.COMPLETED)
        result = store.get(
            b"key",
            bytearray(4),
            copy=lambda *args: future,
        )
        assert result.status == ns.Status.COPY_FAILED
    finally:
        loop.close()


def test_callback_rejects_native_reentry_and_pending_handle_waits(
    peer_factory, cpu_copy, disposable_callback_case
):
    if disposable_callback_case():
        return
    peer = peer_factory("held-record-fault")
    store = ns.Connector.connect(peer.socket, b"tenant")
    auto_calls = []

    def auto(dst, src, size):
        auto_calls.append(size)
        return cpu_copy(dst, src, size)

    store.register_copy_fn(CPU, CPU, auto)
    pending = store.clear(b"seed")
    assert peer.event().startswith("REQUEST 1 ")
    assert not pending.done()

    def copy(dst, src, size):
        with pytest.raises(ns.StoreError) as error:
            store.size_query(b"seed")
        assert error.value.status == ns.Status.REENTRY
        assert store.put(b"recursive", b"x").status == ns.Status.REENTRY
        assert store.clear(b"recursive").wait() == ns.Status.REENTRY
        with pytest.raises(RuntimeError):
            store.close()
        for observe in (
            pending.done,
            pending.wait,
            lambda: pending.wait(0),
            lambda: pending.wait(0.01),
        ):
            with pytest.raises(RuntimeError):
                observe()
        return cpu_copy(dst, src, size)

    try:
        destination = bytearray(b"????????")
        result = store.get(
            b"seed",
            destination,
            copy=copy,
        )
        assert result.status == ns.Status.COMPLETED
        assert destination == b"\0\xff\x02\x03????"
        assert store.get(b"seed", destination).status == ns.Status.COMPLETED
        assert auto_calls == [4], "failed reentrant close changed AUTO registration"
    finally:
        peer.command("all")
        assert pending.wait(3) == ns.Status.COMPLETED
        store.close()


def test_close_waits_for_explicit_callback_and_buffer_release(
    connected, cpu_copy, disposable_callback_case
):
    if disposable_callback_case():
        return
    store, _ = connected
    store.put(b"key", b"data")
    entered, release, closing = threading.Event(), threading.Event(), threading.Event()

    def copy(dst, src, size):
        entered.set()
        assert release.wait(5)
        return cpu_copy(dst, src, size)

    def close():
        closing.set()
        store.close()

    destination = bytearray(b"????????")
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            read = pool.submit(
                store.get,
                b"key",
                destination,
                copy=copy,
            )
            assert entered.wait(5)
            with pytest.raises(BufferError):
                destination.extend(b"x")
            drained = pool.submit(close)
            assert closing.wait(5)
            with pytest.raises(TimeoutError):
                drained.result(0.05)
        finally:
            release.set()
        assert read.result(5).status == ns.Status.COMPLETED
        assert drained.result(5) is None
    assert destination == b"data????"
    destination.extend(b"x")


def test_inherited_callback_entries_reject_without_native_execution(
    connected, cpu_copy
):
    store, _ = connected
    store.put(b"key", b"data")
    store.register_copy_fn(CPU, CPU, cpu_copy)
    buffer = ns.BufferRef.from_buffer(bytearray(4))
    child = os.fork()
    if child == 0:
        signal.alarm(3)
        try:
            operations = (
                lambda: store.register_copy_fn(CPU, CPU, None),
                lambda: store.get(b"key", buffer, copy=cpu_copy),
                store.close,
            )
            for operation in operations:
                try:
                    operation()
                except RuntimeError:
                    continue
                os._exit(2)
        except BaseException:
            os._exit(3)
        os._exit(0)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    assert store.get(b"key", buffer).status == ns.Status.COMPLETED


def test_registration_is_per_connector_and_python_progresses(
    connected, peer_type, tmp_path, cpu_copy, disposable_callback_case
):
    if disposable_callback_case():
        return
    store, _ = connected
    store.put(b"key", b"A")
    directory = tmp_path / "other"
    directory.mkdir()
    peer = peer_type(directory)
    other = ns.Connector.connect(peer.socket, b"tenant")
    entered, release = threading.Event(), threading.Event()

    def held(dst, src, size):
        entered.set()
        assert release.wait(5)
        return cpu_copy(dst, src, size)

    try:
        store.register_copy_fn(CPU, CPU, held)
        destination = bytearray(1)
        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                pending = pool.submit(
                    store.get,
                    b"key",
                    destination,
                    copy=held,
                )
                assert entered.wait(5)
                assert other.put(b"key", b"B").status == ns.Status.COMPLETED
                independent = bytearray(1)
                assert other.get(b"key", independent).status == ns.Status.COMPLETED
                assert independent == b"B"
            finally:
                release.set()
            assert pending.result(5).status == ns.Status.COMPLETED
        assert destination == b"A"
    finally:
        release.set()
        other.close()
        peer.stop()
