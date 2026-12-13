# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified writes use the production connector for all Python source types."""

import ctypes
import os
import signal
import threading
from inspect import Parameter, signature

import nixl_store as ns
import pytest


@pytest.fixture
def store(peer_factory, request):
    peer = peer_factory(getattr(request, "param", "values"), capacity=3)
    connector = ns.Connector.connect(peer.socket, b"tenant")
    try:
        yield connector, peer
    finally:
        connector.close()


@pytest.mark.parametrize(
    ("operation", "data_argument"),
    [
        ("put", "value"),
        ("upsert", "value"),
        ("get", "dest"),
        ("PutItem", "value"),
        ("GetItem", "dest"),
    ],
)
def test_data_arguments_are_positional_only(operation, data_argument):
    owner = ns.Connector if operation.islower() else ns
    parameters = [
        parameter
        for parameter in signature(getattr(owner, operation)).parameters.values()
        if parameter.name != "self"
    ]
    assert [(parameter.name, parameter.kind) for parameter in parameters[:2]] == [
        ("key", Parameter.POSITIONAL_ONLY),
        (data_argument, Parameter.POSITIONAL_ONLY),
    ]


@pytest.mark.parametrize(
    "source_kind", ["bytes", "readonly", "writable", "reference", "address"]
)
@pytest.mark.parametrize("copy_mode", ["AUTO", "CALLBACK"])
def test_buffer_writes_use_source_extent(store, cpu_copy, source_kind, copy_mode):
    connector, _ = store
    put = connector.put
    upsert = connector.upsert
    seen = []

    def copy(dst, src, size):
        seen.append(size)
        return cpu_copy(dst, src, size)

    cpu = ns.MemoryType.CPU_DRAM
    if copy_mode == "AUTO":
        connector.register_copy_fn(cpu, cpu, copy)
        options = {"copy": None}
    else:
        options = {"copy": copy}

    def source(data, nbytes):
        if source_kind == "address":
            owner = ctypes.create_string_buffer(data)
            return owner, ns.BufferRef.from_address(ctypes.addressof(owner), nbytes)
        if source_kind == "reference":
            return data, ns.BufferRef.from_buffer(memoryview(data)[:nbytes])
        if source_kind == "readonly":
            return data, memoryview(data)[:nbytes]
        if source_kind == "writable":
            return data, bytearray(data[:nbytes])
        return data, data[:nbytes]

    _first_owner, first = source(b"\0\xffabignored", 4)
    _replacement_owner, replacement = source(b"new value ignored", 9)
    assert put(b"key", first, **options).status == ns.Status.COMPLETED
    assert put(b"key", first, **options).status == ns.Status.PUT_REJECT
    assert upsert(b"key", replacement, **options).status == ns.Status.COMPLETED
    assert seen == [4, 9]
    connector.register_copy_fn(cpu, cpu, None)
    target = bytearray(b"?" * 12)
    result = connector.get(b"key", target)
    assert result.status == ns.Status.COMPLETED
    assert result.bytes_copied == 9
    assert target == b"new value???"


def test_buffer_write_batch_uses_one_callback_across_slices(store, cpu_copy):
    connector, _ = store
    put = connector.put_many
    upsert = connector.upsert_many
    keys = [str(index).encode() for index in range(5)]
    recorded = []

    def copy(dst, src, size):
        recorded.append(size)
        return cpu_copy(dst, src, size)

    items = [
        ns.PutItem(keys[0], b"a0"),
        ns.PutItem(keys[1], memoryview(b"a1unused")[:2]),
        ns.PutItem(keys[2], ns.BufferRef.from_buffer(memoryview(b"a2unused")[:2])),
        ns.PutItem(keys[3], bytearray(b"a3")),
        ns.PutItem(keys[4], b"a4"),
    ]
    options = {"copy": copy}
    assert [item.status for item in put(items, **options)] == [ns.Status.COMPLETED] * 5
    updates = [ns.PutItem(key, bytearray(b"up" + key)) for key in keys]
    assert [item.status for item in upsert(updates, **options)] == [
        ns.Status.COMPLETED
    ] * 5
    assert recorded == [2] * 5 + [3] * 5
    targets = [bytearray(3) for _ in keys]
    reads = connector.get_many(
        [ns.GetItem(key, target) for key, target in zip(keys, targets)]
    )
    assert [item.status for item in reads] == [ns.Status.COMPLETED] * 5
    assert targets == [b"up0", b"up1", b"up2", b"up3", b"up4"]


def test_typed_source_uses_byte_length(store):
    connector, _ = store
    source = memoryview(b"abcdefgh").cast("I")
    assert len(source) == 2 and source.nbytes == 8
    assert connector.put(b"wide", source).status == ns.Status.COMPLETED
    assert connector.size_query(b"wide") == source.nbytes


@pytest.mark.usefixtures("python_buffer_flags")
def test_direct_writes_accept_simple_only_exporters(store):
    connector, _ = store

    class SimpleBuffer:
        def __buffer__(self, flags):
            if flags != 0:  # PyBUF_SIMPLE
                raise BufferError("only contiguous bytes are available")
            return memoryview(b"value")

    source = SimpleBuffer()
    assert connector.put(b"single", source).status == ns.Status.COMPLETED
    result = connector.put_many([ns.PutItem(b"batch", source)])
    assert result[0].status == ns.Status.COMPLETED
    assert connector.size_query(b"single") == connector.size_query(b"batch") == 5


@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
@pytest.mark.parametrize("exporter_error", [BufferError, ValueError])
def test_full_readonly_exporters_can_be_wrapped_in_a_memoryview(
    python_buffer_flags, store, batch, exporter_error
):
    connector, _ = store

    class FullBuffer:
        def __buffer__(self, flags):
            if flags != python_buffer_flags.FULL_RO:
                raise exporter_error("exporter requires FULL_RO")
            return memoryview(b"value")

    def write(value):
        if batch:
            return connector.put_many([ns.PutItem(b"key", value)])[0]
        return connector.put(b"key", value)

    source = FullBuffer()
    with pytest.raises(BufferError) as failure:
        write(source)
    error = failure.value
    if batch:
        assert "batch item 0" in str(error)
        error = error.__cause__
    if exporter_error is ValueError:
        assert isinstance(error, BufferError)
        error = error.__cause__
    assert type(error) is exporter_error
    assert str(error) == "exporter requires FULL_RO"

    with memoryview(source) as view:
        assert write(view).status == ns.Status.COMPLETED

    target = bytearray(5)
    result = connector.get(b"key", target)
    assert result.status == ns.Status.COMPLETED
    assert target == b"value"


def test_buffer_write_validation_before_submission(store):
    connector, peer = store
    put = connector.put
    put_many = connector.put_many
    source = ns.BufferRef.from_buffer(b"view")
    empty = ns.BufferRef.from_buffer(b"")
    with pytest.raises(TypeError, match="^copy must be callable or None$"):
        put(b"invalid-copy", source, copy="AUTO")
    with pytest.raises(BufferError, match="contiguous"):
        put(b"strided", memoryview(b"abcd")[::2])
    unsubmitted = bytearray(b"view")
    with pytest.raises(TypeError):
        put_many([ns.PutItem(b"unsubmitted", unsubmitted), object()])
    unsubmitted.extend(b"!")
    assert put(b"empty", empty).status == ns.Status.INVALID_VALUE_SIZE
    statuses = put_many(
        [
            ns.PutItem(b"empty-batch", empty),
            ns.PutItem(b"valid", source),
        ]
    )
    assert [item.status for item in statuses] == [
        ns.Status.INVALID_VALUE_SIZE,
        ns.Status.COMPLETED,
    ]
    peer.done(1)
    with pytest.raises(ns.StoreError) as missing:
        connector.size_query(b"unsubmitted")
    assert missing.value.status == ns.Status.MISSING_KEY


@pytest.mark.parametrize("store", ["after-copy"], indirect=True)
@pytest.mark.parametrize("method", ["put", "put_many"])
def test_buffer_write_export_survives_interrupt(store, cpu_copy, method):
    connector, peer = store
    write = getattr(connector, method)
    sources = [bytearray(b"first")]
    if method.endswith("_many"):
        sources.append(bytearray(b"second"))
    entered = threading.Event()
    delivered = threading.Event()
    copy_released = threading.Event()
    returned = threading.Event()
    errors = []
    calls = 0

    def copy(dst, src, size):
        nonlocal calls
        calls += 1
        if calls == len(sources):
            entered.set()
            assert copy_released.wait(5)
        return cpu_copy(dst, src, size)

    def interrupt(signum, frame):
        delivered.set()
        raise KeyboardInterrupt

    def assert_sources_pinned():
        for source in sources:
            with pytest.raises(BufferError):
                source.extend(b"x")

    def release():
        try:
            assert entered.wait(5)
            os.kill(os.getpid(), signal.SIGUSR1)
            assert delivered.wait(5)
            assert_sources_pinned()
            copy_released.set()

            remaining = {f"COPY {i} Success" for i in range(1, len(sources) + 1)}
            while remaining:
                event = peer.event()
                if event.startswith("COPY "):
                    remaining.remove(event)

            # The peer has observed every copy report and holds their terminals.
            # Publish all but the final terminal to exercise whole-batch retention.
            for i in range(1, len(sources)):
                peer.command(f"finish {i}")
                assert peer.event() == f"DONE {i}"
            assert not returned.wait(0.15), "write returned before native completion"
            assert_sources_pinned()
            peer.command("finish")
        except BaseException as error:
            errors.append(error)
            copy_released.set()
            peer.command("break")

    options = {"copy": copy}
    # Hold the records past completion: their direct buffer exports must
    # release when the native operation ends, even while records stay alive.
    items = [ns.PutItem(str(i).encode(), source) for i, source in enumerate(sources)]
    previous = signal.signal(signal.SIGUSR1, interrupt)
    helper = threading.Thread(target=release)
    helper.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            try:
                if method.endswith("_many"):
                    write(items, **options)
                else:
                    write(b"0", sources[0], **options)
            finally:
                returned.set()
    finally:
        helper.join(timeout=8)
        signal.signal(signal.SIGUSR1, previous)
    assert not helper.is_alive() and not errors, errors
    for i, source in enumerate(sources):
        assert connector.size_query(str(i).encode()) == len(source)
        source.extend(b"x")


@pytest.mark.parametrize("batch_item", [False, True])
@pytest.mark.parametrize("view_role", ["source", "destination"])
def test_callback_views_cannot_be_used_as_write_sources(
    store, cpu_copy, batch_item, view_role
):
    connector, _ = store
    rejected = []

    def copy(dst, src, size):
        view = src if view_role == "source" else dst
        try:
            if batch_item:
                ns.PutItem(b"scoped", view)
            else:
                # The same attachment refuses reentry, so a missing binding check
                # cannot make the native worker access this address in the test.
                connector.put(b"scoped", view)
        except ValueError:
            rejected.append(True)
        else:
            rejected.append(False)
        return cpu_copy(dst, src, size)

    source = ns.BufferRef.from_buffer(b"value")
    result = connector.put(b"outer", source, copy=copy)
    assert result.status == ns.Status.COMPLETED
    assert rejected == [True]
