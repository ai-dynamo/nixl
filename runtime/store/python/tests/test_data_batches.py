# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import gc
import os
import signal

import nixl_store as ns
import pytest


@pytest.mark.parametrize("item_type", [ns.PutItem, ns.GetItem])
def test_inherited_batch_item_drops_references_only_in_parent(item_type):
    released = []

    class Key(bytes):
        def __del__(self):
            released.append("key")

    class Buffer(bytearray):
        def __del__(self):
            released.append("buffer")

    item = item_type(Key(b"key"), Buffer(b"data"))
    pid = os.fork()
    if pid == 0:
        try:
            has_referents = bool(gc.get_referents(item))
            del item
            gc.collect()
            os._exit(int(has_referents or bool(released)))
        finally:
            os._exit(2)

    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert {type(ref) for ref in gc.get_referents(item)} == {Key, Buffer}
    del item
    gc.collect()
    assert sorted(released) == ["buffer", "key"]


@pytest.mark.usefixtures("python_buffer_flags")
@pytest.mark.parametrize("method", ["put_many", "upsert_many", "get_many"])
def test_child_connector_rejects_inherited_item_before_buffer_export(
    peer_factory, method
):
    exports = []

    class Exporter:
        def __buffer__(self, flags):
            exports.append(flags)
            return memoryview(bytearray(4))

    item_type = ns.GetItem if method == "get_many" else ns.PutItem
    item = item_type(b"seed", Exporter())
    peer = peer_factory()
    pid = os.fork()
    if pid == 0:
        signal.alarm(5)
        try:
            store = ns.Connector.connect(peer.socket, b"tenant")
            with pytest.raises(RuntimeError, match="after fork"):
                getattr(store, method)([item])
            assert not exports
            store.close()
        except BaseException:
            os._exit(1)
        os._exit(0)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0


def test_native_data_batches_keep_bytes_and_input_order_across_slices(peer_factory):
    assert hasattr(ns, "PutItem"), "native data batch binding is missing"
    peer = peer_factory(capacity=3)
    store = ns.Connector.connect(peer.socket, b"tenant")
    keys = [str(n).encode() for n in range(65)]
    result = store.put_many(
        [ns.PutItem(key, bytes([n]) * 4) for n, key in enumerate(keys)]
    )
    assert [v.status for v in result] == [ns.Status.COMPLETED] * 65
    targets = [bytearray(b"????????") for _ in keys]
    result = store.get_many(
        [ns.GetItem(key, target) for key, target in zip(reversed(keys), targets)]
    )
    assert [v.status for v in result] == [ns.Status.COMPLETED] * 65
    assert [bytes(v) for v in targets] == [
        bytes([n]) * 4 + b"????" for n in reversed(range(65))
    ]
    assert (
        store.upsert_many([ns.PutItem(keys[0], b"edit")])[0].status
        == ns.Status.COMPLETED
    )
    mixed = store.put_many(
        [
            ns.PutItem(keys[0], b"new"),
            ns.PutItem(b"empty", b""),
            ns.PutItem(b"new", b"ok"),
        ]
    )
    assert [v.status for v in mixed] == [
        ns.Status.PUT_REJECT,
        ns.Status.INVALID_VALUE_SIZE,
        ns.Status.COMPLETED,
    ]
    assert store.put_many([]) == [] and store.get_many([]) == []
    store.close()


def test_overlapping_get_ranges_refused_before_any_admission(peer_factory):
    assert hasattr(ns, "GetItem"), "native data batch binding is missing"
    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")
    target = bytearray(8)
    items = [
        ns.GetItem(b"seed", memoryview(target)[:4]),
        ns.GetItem(b"other", memoryview(target)[2:6]),
    ]
    with pytest.raises(ValueError):
        store.get_many(items)
    assert store.size_query(b"seed") == 4
    assert peer.event().startswith("REQUEST 1 ")
    assert peer.event() == "DONE 1"
    store.close()


@pytest.mark.usefixtures("python_buffer_flags")
def test_temporary_batch_export_cycles_survive_gc_until_native_readiness(peer_factory):
    assert hasattr(ns, "GetItem"), "native data batch binding is missing"
    import gc
    import threading
    import weakref

    peer = peer_factory("pin-read")
    store = ns.Connector.connect(peer.socket, b"tenant")
    targets = [bytearray(8), bytearray(8)]
    observed, released, errors = [], [], []

    class Exporter:
        def __init__(self, target):
            self.target = target

        def __buffer__(self, flags):
            return memoryview(self.target)

        def __release_buffer__(self, view):
            released.append(True)

    class Items:
        def __len__(self):
            return 2

        def __getitem__(self, index):
            exporter = Exporter(targets[index])
            item = ns.GetItem([b"seed", b"missing"][index], exporter)
            exporter.item = item
            observed.append(weakref.ref(exporter))
            return item

    def release():
        try:
            assert peer.event().startswith("REQUEST 1 ")
            assert peer.event() == "PIN 1"
            gc.collect()
            assert len(observed) == 2 and all(value() is not None for value in observed)
            assert not released
        except Exception as error:
            errors.append(error)
        finally:
            peer.command("release")

    helper = threading.Thread(target=release)
    helper.start()
    result = store.get_many(Items())
    helper.join(timeout=8)
    assert not helper.is_alive() and not errors
    assert [v.status for v in result] == [ns.Status.COMPLETED, ns.Status.MISSING_KEY]
    gc.collect()
    assert all(value() is None for value in observed) and len(released) == 2
    assert targets[0][:4] == b"\x00\xff\x02\x03" and targets[1] == bytearray(8)
    store.close()


@pytest.mark.parametrize("method", ["put_many", "get_many"])
def test_unrepresentable_data_sequence_length_is_not_a_rust_panic(peer_factory, method):
    import sys

    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")

    class Huge:
        def __len__(self):
            return sys.maxsize

        def __getitem__(self, index):
            raise AssertionError("unrepresentable storage must not be indexed")

    with pytest.raises(MemoryError):
        getattr(store, method)(Huge())
    store.close()


@pytest.mark.parametrize("method", ["put_many", "upsert_many", "get_many"])
@pytest.mark.parametrize("invalid", ["record", "buffer"])
def test_malformed_data_batch_is_not_partially_submitted(peer_factory, method, invalid):
    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")
    try:
        buffer = bytearray(b"????")
        item = ns.GetItem if method == "get_many" else ns.PutItem
        valid = item(b"seed" if method == "get_many" else b"new", buffer)
        if invalid == "buffer":
            bad_buffer = (
                b"readonly" if method == "get_many" else memoryview(bytearray(8))[::2]
            )
            with pytest.raises(BufferError, match="batch item 1"):
                getattr(store, method)([valid, item(b"invalid", bad_buffer)])
        else:
            with pytest.raises(TypeError):
                getattr(store, method)([valid, object()])
        assert buffer == b"????"
        buffer.extend(b"x")
        assert store.size_query(b"seed") == 4
        assert peer.event().startswith("REQUEST 1 ")
        assert peer.event() == "DONE 1"
    finally:
        store.close()


def test_batch_reports_buffer_error_from_lazy_item_construction(peer_factory):
    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")

    class Items:
        def __len__(self):
            return 2

        def __getitem__(self, index):
            if index == 0:
                return ns.GetItem(b"seed", bytearray(4))
            return ns.GetItem(b"other", ns.BufferRef.from_buffer(b"readonly"))

    try:
        with pytest.raises(BufferError, match="batch item 1") as failure:
            store.get_many(Items())
        assert isinstance(failure.value.__cause__, BufferError)
        assert str(failure.value.__cause__) == "destination buffer must be writable"
        assert store.size_query(b"seed") == 4
        assert peer.event().startswith("REQUEST 1 ")
        assert peer.event() == "DONE 1"
    finally:
        store.close()


@pytest.mark.parametrize("method", ["put_many", "upsert_many"])
def test_native_data_batch_limit_rejects_the_whole_call(peer_factory, method):
    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")
    try:
        with pytest.raises(ns.StoreError) as error:
            getattr(store, method)(
                [ns.PutItem(str(n).encode(), b"data") for n in range(4097)]
            )
        assert error.value.status == ns.Status.INVALID_INPUT
        assert store.size_query(b"seed") == 4
        assert peer.event().startswith("REQUEST 1 ")
        assert peer.event() == "DONE 1"
    finally:
        store.close()


def test_duplicate_write_keys_are_rejected_across_native_slices(peer_factory):
    peer = peer_factory(capacity=3)
    store = ns.Connector.connect(peer.socket, b"tenant")
    try:
        result = store.put_many(
            [
                ns.PutItem(b"dup", b"A"),
                ns.PutItem(b"middle", b"B"),
                ns.PutItem(b"dup", b"C"),
            ]
        )
        assert [value.status for value in result] == [
            ns.Status.DUPLICATE_KEY,
            ns.Status.COMPLETED,
            ns.Status.DUPLICATE_KEY,
        ]
        assert store.size_query(b"middle") == 1
        with pytest.raises(ns.StoreError) as error:
            store.size_query(b"dup")
        assert error.value.status == ns.Status.MISSING_KEY
    finally:
        store.close()
