# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Copy callback admission rejects detectable async code without running it."""

import sys
import threading
from functools import partial

import nixl_store as ns
import pytest

CPU = ns.MemoryType.CPU_DRAM


@pytest.fixture
def connected(peer_factory):
    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")
    yield store, peer
    store.close()


def callback_shape(kind, function):
    class Copy:
        pass

    if kind == "function":
        return function
    if kind == "partial":
        return partial(function)
    if kind == "bound-method":
        return function.__get__(object(), object)
    if kind == "static-call":
        Copy.__call__ = staticmethod(function)
        return Copy()
    if kind == "class-call":
        Copy.__call__ = classmethod(function)
        return Copy()
    if kind == "callable":
        Copy.__call__ = function
        return Copy()
    if kind == "partial-callable":
        Copy.__call__ = function
        return partial(Copy())
    raise AssertionError(kind)


@pytest.mark.parametrize(
    "kind",
    [
        "function",
        "bound-method",
        "partial",
        "callable",
        "partial-callable",
        "static-call",
        "class-call",
    ],
)
@pytest.mark.parametrize("registered", [True, False], ids=["registered", "explicit"])
def test_detectable_async_callback_is_rejected_before_execution(
    connected, cpu_copy, kind, registered
):
    store, peer = connected
    store.put(b"key", b"data")
    peer.done(1)
    called = []

    async def copy(*args):
        called.append("async")
        return cpu_copy(*args[-3:])

    def previous(dst, src, size):
        called.append("previous")
        return cpu_copy(dst, src, size)

    callback = callback_shape(kind, copy)
    store.register_copy_fn(CPU, CPU, previous)
    destination = bytearray(b"????")
    buffer = ns.BufferRef.from_buffer(destination)
    with pytest.raises(TypeError, match="synchronous"):
        if registered:
            store.register_copy_fn(CPU, CPU, callback)
        else:
            store.get(b"key", buffer, copy=callback)
    assert called == []
    assert destination == b"????"
    assert store.get(b"key", buffer).status == ns.Status.COMPLETED
    assert destination == b"data"
    assert called == ["previous"]
    peer.done(2)


@pytest.mark.parametrize(
    "kind",
    [
        "function",
        "bound-method",
        "partial",
        "callable",
        "partial-callable",
        "static-call",
        "class-call",
    ],
)
@pytest.mark.parametrize("registered", [True, False], ids=["registered", "explicit"])
def test_synchronous_callback_shapes_remain_supported(
    connected, cpu_copy, kind, registered
):
    store, _ = connected
    store.put(b"key", b"data")
    called = []

    def copy(*args):
        called.append(True)
        return cpu_copy(*args[-3:])

    callback = callback_shape(kind, copy)
    destination = bytearray(b"????")
    buffer = ns.BufferRef.from_buffer(destination)
    if registered:
        store.register_copy_fn(CPU, CPU, callback)
        result = store.get(b"key", buffer)
    else:
        result = store.get(b"key", buffer, copy=callback)
    assert result.status == ns.Status.COMPLETED
    assert destination == b"data"
    assert called == [True]


@pytest.mark.parametrize("registered", [True, False], ids=["registered", "explicit"])
def test_callback_validation_does_not_probe_instance_attributes(
    connected, cpu_copy, registered
):
    store, _ = connected
    store.put(b"key", b"data")
    hooks = []

    class Copy:
        def __getattribute__(self, name):
            hooks.append(name)
            raise AssertionError(name)

        def __call__(self, dst, src, size):
            return cpu_copy(dst, src, size)

    callback = Copy()
    destination = bytearray(4)
    buffer = ns.BufferRef.from_buffer(destination)
    if registered:
        store.register_copy_fn(CPU, CPU, callback)
        result = store.get(b"key", buffer)
    else:
        result = store.get(b"key", buffer, copy=callback)
    assert result.status == ns.Status.COMPLETED
    assert destination == b"data"
    assert hooks == []


@pytest.mark.parametrize("registered", [True, False], ids=["registered", "explicit"])
def test_callback_validation_does_not_probe_metaclass_hooks(
    connected, cpu_copy, registered
):
    store, _ = connected
    store.put(b"key", b"data")
    hooks = []

    class Meta(type):
        def __getattribute__(cls, name):
            hooks.append(name)
            raise AssertionError(name)

        def __eq__(cls, other):
            raise AssertionError("metaclass equality")

        def __hash__(cls):
            raise AssertionError("metaclass hashing")

    class Copy(metaclass=Meta):
        def __call__(self, dst, src, size):
            return cpu_copy(dst, src, size)

    callback = Copy()
    destination = bytearray(4)
    buffer = ns.BufferRef.from_buffer(destination)
    if registered:
        store.register_copy_fn(CPU, CPU, callback)
        result = store.get(b"key", buffer)
    else:
        result = store.get(b"key", buffer, copy=callback)
    assert result.status == ns.Status.COMPLETED
    assert destination == b"data"
    assert hooks == []


@pytest.mark.parametrize("registered", [True, False], ids=["registered", "explicit"])
@pytest.mark.parametrize(
    "wrapped", [False, True], ids=["descriptor", "classmethod-descriptor"]
)
def test_callback_validation_does_not_bind_custom_call_descriptor(
    connected, cpu_copy, registered, wrapped
):
    store, _ = connected
    store.put(b"key", b"data")
    bindings = []

    class Descriptor:
        def __get__(self, instance, owner):
            bindings.append(True)
            return cpu_copy

        async def __call__(self, *args):
            raise AssertionError("descriptor invocation")

    class Copy:
        __call__ = Descriptor()

    if wrapped:
        Copy.__call__ = classmethod(Descriptor())
    callback = Copy()
    destination = bytearray(4)
    buffer = ns.BufferRef.from_buffer(destination)
    if registered:
        store.register_copy_fn(CPU, CPU, callback)
        assert bindings == []
        result = store.get(b"key", buffer)
    else:
        result = store.get(b"key", buffer, copy=callback)
    if wrapped and sys.version_info >= (3, 13):
        # classmethod stopped delegating to the wrapped descriptor's __get__.
        assert result.status == ns.Status.COPY_FAILED
        assert destination == bytearray(4)
        assert bindings == []
    else:
        assert result.status == ns.Status.COMPLETED
        assert destination == b"data"
        assert bindings == [True]


@pytest.mark.parametrize("registered", [True, False], ids=["registered", "explicit"])
@pytest.mark.parametrize("namespace", ["class-key", "function-key", "function-dict"])
def test_callback_validation_does_not_compare_custom_namespace_keys(
    connected, cpu_copy, registered, namespace
):
    store, _ = connected
    store.put(b"key", b"data")
    hooks = []
    armed = False
    caller = threading.get_ident()

    class Name(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            if armed:
                hooks.append(threading.get_ident())
            return str.__eq__(self, other)

    def copy(*args):
        return cpu_copy(*args[-3:])

    class Namespace(dict):
        def __iter__(self):
            raise AssertionError("namespace iteration")

    if namespace == "class-key":
        callback = type("Copy", (), {Name("__call__"): copy})()
    else:
        callback = copy
        if namespace == "function-key":
            copy.__dict__[Name("_is_coroutine_marker")] = object()
        else:
            copy.__dict__ = Namespace()
    armed = True
    destination = bytearray(4)
    buffer = ns.BufferRef.from_buffer(destination)
    if registered:
        store.register_copy_fn(CPU, CPU, callback)
        assert hooks == []
        result = store.get(b"key", buffer)
    else:
        result = store.get(b"key", buffer, copy=callback)
    assert result.status == ns.Status.COMPLETED
    assert destination == b"data"
    assert caller not in hooks
