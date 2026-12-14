# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One native copy selection per logical Python batch."""

import ctypes
import gc
import threading
import weakref

import nixl_store as ns
import pytest

CPU = ns.MemoryType.CPU_DRAM


@pytest.mark.parametrize("method", ["put_many", "upsert_many", "get_many"])
def test_registered_auto_snapshot_covers_every_native_slice(
    peer_factory, cpu_copy, method
):
    peer = peer_factory(capacity=3)
    store = ns.Connector.connect(peer.socket, b"tenant")
    keys = [str(n).encode() for n in range(5)]
    targets = [bytearray(b"??") for _ in keys]
    if method == "get_many":
        assert all(
            v.status == ns.Status.COMPLETED
            for v in store.put_many(
                [ns.PutItem(key, bytes([n])) for n, key in enumerate(keys)]
            )
        )
    entered, release = threading.Event(), threading.Event()
    calls, errors = [], []
    caller = threading.get_ident()

    class Copy:
        def __init__(self, label):
            self.label = label

        def __call__(self, dst, src, size):
            calls.append(self.label)
            assert threading.get_ident() != caller
            if self.label == "old" and len(calls) == 1:
                entered.set()
                assert release.wait(5)
            return cpu_copy(dst, src, size)

    old = Copy("old")
    retained = weakref.ref(old)
    store.register_copy_fn(CPU, CPU, old)
    del old

    def replace():
        try:
            assert entered.wait(5)
            store.register_copy_fn(CPU, CPU, Copy("new"))
            gc.collect()
            assert retained() is not None
        except BaseException as error:
            errors.append(error)
        finally:
            release.set()

    helper = threading.Thread(target=replace)
    helper.start()
    try:
        items = (
            [ns.GetItem(key, target) for key, target in zip(keys, targets)]
            if method == "get_many"
            else [ns.PutItem(key, bytes([n])) for n, key in enumerate(keys)]
        )
        result = getattr(store, method)(items)
        helper.join(timeout=8)
        assert not helper.is_alive() and not errors
        assert [v.status for v in result] == [ns.Status.COMPLETED] * 5
        assert calls == ["old"] * 5
        if method == "get_many":
            assert targets == [bytes([n]) + b"?" for n in range(5)]
        gc.collect()
        assert retained() is None
        if method == "get_many":
            assert store.get_many(items[:1])[0].status == ns.Status.COMPLETED
        else:
            assert store.upsert_many(items[:1])[0].status == ns.Status.COMPLETED
        assert calls == ["old"] * 5 + ["new"]
    finally:
        release.set()
        helper.join(timeout=8)
        store.close()


def test_explicit_get_batch_bypasses_auto_and_expires_each_view(peer_factory, cpu_copy):
    peer = peer_factory(capacity=3)
    store = ns.Connector.connect(peer.socket, b"tenant")
    escaped, lengths = [], []

    def copy(dst, src, size):
        lengths.append(size)
        escaped.extend((dst, src))
        return cpu_copy(dst, src, size)

    try:
        assert store.put(b"other", b"value").status == ns.Status.COMPLETED
        store.register_copy_fn(CPU, CPU, lambda *args: ns.Status.COPY_FAILED)
        targets = [bytearray(b"???????") for _ in range(3)]
        result = store.get_many(
            [
                ns.GetItem(key, target)
                for key, target in zip([b"other", b"missing", b"seed"], targets)
            ],
            copy=copy,
        )
        assert [v.status for v in result] == [
            ns.Status.COMPLETED,
            ns.Status.MISSING_KEY,
            ns.Status.COMPLETED,
        ]
        assert [v.bytes_copied for v in result] == [5, None, 4]
        assert targets == [b"value??", b"???????", b"\0\xff\x02\x03???"]
        assert lengths == [5, 4]
        for view in escaped:
            with pytest.raises(RuntimeError):
                _ = view.ptr
            with pytest.raises(RuntimeError):
                _ = view.nbytes
        assert store.get_many([], copy=copy) == []
    finally:
        store.close()


def test_partial_callback_failure_keeps_order_and_destination_state(
    peer_factory, cpu_copy
):
    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")

    def copy(dst, src, size):
        if ctypes.string_at(src.ptr, 1) == b"\0":
            ctypes.memmove(dst.ptr, src.ptr, 2)
            raise ValueError("partial copy")
        return cpu_copy(dst, src, size)

    try:
        assert store.put(b"other", b"good").status == ns.Status.COMPLETED
        targets = [bytearray(b"??????") for _ in range(3)]
        items = [
            ns.GetItem(key, target)
            for key, target in zip([b"seed", b"missing", b"other"], targets)
        ]
        result = store.get_many(items, copy=copy)
        assert [v.status for v in result] == [
            ns.Status.COPY_FAILED,
            ns.Status.MISSING_KEY,
            ns.Status.COMPLETED,
        ]
        assert [v.destination_state for v in result] == [
            ns.DestinationState.MAY_BE_PARTIAL,
            ns.DestinationState.UNTOUCHED,
            ns.DestinationState.COMPLETE,
        ]
        assert [v.bytes_copied for v in result] == [None, None, 4]
        assert targets == [b"\0\xff????", b"??????", b"good??"]
        assert store.get_many(items[:1])[0].status == ns.Status.COMPLETED
    finally:
        store.close()


def test_partial_upsert_failure_preserves_old_value_and_allows_retry(
    peer_factory, cpu_copy
):
    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")

    def copy(dst, src, size):
        if ctypes.string_at(src.ptr, size) == b"new!":
            ctypes.memmove(dst.ptr, src.ptr, 2)
            raise ValueError("partial copy")
        return cpu_copy(dst, src, size)

    try:
        assert store.put(b"b", b"old").status == ns.Status.COMPLETED
        items = [
            ns.PutItem(b"a", b"left"),
            ns.PutItem(b"b", b"new!"),
            ns.PutItem(b"c", b"right"),
        ]
        results = store.upsert_many(items, copy=copy)
        assert [v.status for v in results] == [
            ns.Status.COMPLETED,
            ns.Status.COPY_FAILED,
            ns.Status.COMPLETED,
        ]

        targets = [bytearray(b"?????") for _ in items]
        reads = store.get_many(
            [ns.GetItem(key, buf) for key, buf in zip([b"a", b"b", b"c"], targets)]
        )
        assert [v.status for v in reads] == [ns.Status.COMPLETED] * 3
        assert [v.bytes_copied for v in reads] == [4, 3, 5]
        assert targets == [b"left?", b"old??", b"right"]

        assert store.upsert_many(items[1:2])[0].status == ns.Status.COMPLETED
        assert store.get(b"b", targets[1]).status == ns.Status.COMPLETED
        assert targets[1] == b"new!?"
    finally:
        store.close()


def test_noncallable_batch_copy_does_not_submit(peer_factory):
    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")
    try:
        with pytest.raises(TypeError, match="callable"):
            store.get_many([ns.GetItem(b"seed", bytearray(4))], copy=object())
        assert store.size_query(b"seed") == 4
        assert peer.event().startswith("REQUEST 1 ")
        assert peer.event() == "DONE 1"
    finally:
        store.close()


@pytest.mark.parametrize("raises", [False, True])
@pytest.mark.usefixtures("python_buffer_flags")
def test_callback_batch_failed_conversion_cleanup_preserves_pid(
    peer_factory, cpu_copy, raises
):
    import os
    import signal

    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")
    parent = os.getpid()
    children = []

    class Exporter:
        def __buffer__(self, flags):
            return memoryview(bytearray(4))

        def __release_buffer__(self, view):
            child = os.fork()
            if child == 0:
                signal.alarm(3)
            else:
                children.append(child)

    class Items:
        def __len__(self):
            return 2

        def __getitem__(self, index):
            if index == 0:
                return ns.GetItem(b"seed", ns.BufferRef.from_buffer(Exporter()))
            if raises:
                raise ValueError("sequence conversion stopped")
            return object()

    try:
        try:
            store.get_many(Items(), copy=cpu_copy)
        except RuntimeError:
            if os.getpid() != parent:
                os._exit(0)
            raise
        except (TypeError, ValueError) as error:
            if os.getpid() != parent:
                os._exit(2)
            assert isinstance(error, ValueError if raises else TypeError)
        else:
            if os.getpid() != parent:
                os._exit(3)
            pytest.fail("the malformed sequence must raise")
        assert len(children) == 1
        assert os.waitstatus_to_exitcode(os.waitpid(children[0], 0)[1]) == 0
        assert store.size_query(b"seed") == 4
        assert peer.event().startswith("REQUEST 1 ")
        assert peer.event() == "DONE 1"
    finally:
        store.close()


@pytest.mark.parametrize(
    "opaque_items", [False, True], ids=["items", "unprobed-sequence"]
)
def test_async_get_batch_rejects_before_conversion_or_submission(
    peer_factory, cpu_copy, opaque_items
):
    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")
    called = []

    async def invalid(dst, src, size):
        called.append("async")
        return cpu_copy(dst, src, size)

    def auto(dst, src, size):
        called.append("auto")
        return cpu_copy(dst, src, size)

    class Unprobed:
        def __len__(self):
            raise AssertionError("invalid callback must be rejected before len")

        def __getitem__(self, index):
            raise AssertionError("invalid callback must be rejected before getitem")

    try:
        assert store.put(b"key", b"data").status == ns.Status.COMPLETED
        peer.done(1)
        store.register_copy_fn(CPU, CPU, auto)
        destination = bytearray(b"????")
        item = ns.GetItem(b"key", destination)
        with pytest.raises(TypeError, match="synchronous"):
            store.get_many(
                Unprobed() if opaque_items else [item],
                copy=invalid,
            )
        assert destination == b"????"
        assert called == []
        result = store.get_many([item])
        assert [value.status for value in result] == [ns.Status.COMPLETED]
        assert destination == b"data"
        assert called == ["auto"]
        peer.done(2)
    finally:
        store.close()
