# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real Python-to-Manager/NSClient/NIXL checks for the AUTO data surface."""

import array
import ctypes
from concurrent.futures import ThreadPoolExecutor

import nixl_store as ns
import pytest


def _read(store, key, expected):
    target = bytearray(b"?" * (len(expected) + 13))
    result = store.get(key, target)
    assert result.status == ns.Status.COMPLETED
    assert result.destination_state == ns.DestinationState.COMPLETE
    assert result.bytes_copied == len(expected)
    assert target == expected + b"?" * 13


def test_native_smoke(real_store):
    store = ns.Connector(real_store, b"native-smoke")
    try:
        key = b"round-trip"
        payload = b"Store smoke\x00\xff"
        assert store.put(key, payload).status == ns.Status.COMPLETED
        _read(store, key, payload)
        assert store.clear(key).wait(5) == ns.Status.COMPLETED
        assert store.get(key, bytearray(len(payload))).status == ns.Status.MISSING_KEY
    finally:
        store.close()


@pytest.mark.parametrize("use_constructor", [False, True])
def test_real_store_binary_put_and_upsert(real_store, use_constructor):
    # Broken submission/copy, PUT-as-UPSERT, or early success fails readback.
    factory = ns.Connector if use_constructor else ns.Connector.connect
    store = factory(real_store, b"python-data")
    try:
        key = b"key\0\xff"
        first = bytes(range(256)) * 17
        assert store.put(key, first).status == ns.Status.COMPLETED
        assert store.put(key, b"must not replace").status == ns.Status.PUT_REJECT
        _read(store, key, first)
        replacement = b"\xff\0replacement" * 4096
        assert store.upsert(key, replacement).status == ns.Status.COMPLETED
        _read(store, key, replacement)
        assert store.upsert(b"new", b"created").status == ns.Status.COMPLETED
        _read(store, b"new", b"created")
    finally:
        store.close()


def test_real_store_exported_and_raw_destinations(real_store):
    # Wrong byte lengths or failure disposition corrupt tails or these assertions.
    store = ns.Connector.connect(real_store, b"python-buffers")
    try:
        expected = b"\0\xff\x02\x03"
        assert store.put(b"key", expected).status == ns.Status.COMPLETED
        typed = array.array("I", [0, 0])
        result = store.get(b"key", typed)
        assert result.status == ns.Status.COMPLETED
        assert memoryview(typed).cast("B").tobytes() == expected + b"\0" * 4
        raw = (ctypes.c_ubyte * 8)(*[63] * 8)
        view = ns.BufferRef.from_address(ctypes.addressof(raw), ctypes.sizeof(raw))
        assert store.get(b"key", view).status == ns.Status.COMPLETED
        assert bytes(raw) == expected + b"????"
        small = bytearray(b"??")
        result = store.get(b"key", small)
        assert result.status == ns.Status.BUFFER_TOO_SMALL
        assert result.destination_state == ns.DestinationState.UNTOUCHED
        assert small == b"??"
    finally:
        store.close()


def test_real_store_concurrent_callers_and_close(real_store):
    # Lost GIL release/native progress or premature close breaks concurrent readback.
    store = ns.Connector.connect(real_store, b"python-concurrent")

    def round_trip(index):
        key = f"key-{index}".encode()
        value = bytes([index, 255]) * 2049
        assert store.put(key, value).status == ns.Status.COMPLETED
        _read(store, key, value)

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(round_trip, range(8)))
    finally:
        store.close()
    store.close()
    assert store.put(b"after", b"closed").status == ns.Status.CLOSED


def test_real_store_inherited_connector_rejects_and_parent_progresses(real_store):
    # A missing PID guard can enter unavailable mappings/threads in the child.
    import os
    import signal

    store = ns.Connector.connect(real_store, b"python-fork")
    try:
        assert store.put(b"key", b"parent").status == ns.Status.COMPLETED
        child = os.fork()
        if child == 0:
            signal.alarm(3)
            try:
                store.put(b"child", b"must reject")
            except RuntimeError:
                os._exit(0)
            os._exit(2)
        assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
        _read(store, b"key", b"parent")
        assert store.put(b"after", b"alive").status == ns.Status.COMPLETED
        _read(store, b"after", b"alive")
    finally:
        store.close()


def test_real_store_buffer_writes(real_store, cpu_copy):
    store = ns.Connector.connect(real_store, b"python-buffer-writes")
    try:
        source = memoryview(b"prefix-unused")[:6]
        assert store.put(b"single", source).status == ns.Status.COMPLETED
        _read(store, b"single", b"prefix")

        raw = ctypes.create_string_buffer(b"replacement")
        pointer = ns.BufferRef.from_address(ctypes.addressof(raw), len(raw.value))
        explicit = {"copy": cpu_copy}
        result = store.upsert(b"single", pointer, **explicit)
        assert result.status == ns.Status.COMPLETED
        _read(store, b"single", b"replacement")

        items = [
            ns.PutItem(b"a", ns.BufferRef.from_buffer(memoryview(b"first-extra")[:5])),
            ns.PutItem(b"b", bytearray(b"second")),
        ]
        assert [item.status for item in store.put_many(items)] == [
            ns.Status.COMPLETED
        ] * 2
        updates = [
            ns.PutItem(b"a", pointer),
            ns.PutItem(b"new", source),
        ]
        result = store.upsert_many(updates, **explicit)
        assert [item.status for item in result] == [ns.Status.COMPLETED] * 2
        _read(store, b"a", b"replacement")
        _read(store, b"b", b"second")
        _read(store, b"new", b"prefix")
    finally:
        store.close()
