# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import concurrent.futures
import gc
import inspect
import os
import signal

import nixl_store as ns
import pytest
from nixl_store import _native


def test_independent_async_waiters_and_cancellation(peer_factory, cancel_observer):
    assert ns.Future is _native.Future
    assert inspect.isfunction(ns.Future.__await__), "expected Python await adapter"
    peer = peer_factory("hold")
    store = ns.Connector.connect(peer.socket, b"tenant")
    future = store.clear(b"seed")
    assert type(future) is ns.Future
    assert peer.event().startswith("REQUEST 1 ")

    async def observe():
        return await future

    async def run():
        retained = asyncio.create_task(observe())
        assert await cancel_observer(future)
        assert not future.done()
        peer.command("all")
        assert await retained == ns.Status.COMPLETED
        assert await future == ns.Status.COMPLETED
        assert not await cancel_observer(future)

    asyncio.run(run())
    assert peer.event() == "DONE 1"
    assert asyncio.run(observe()) == ns.Status.COMPLETED
    store.close()


@pytest.mark.parametrize("raises", [False, True])
def test_async_adapter_hook_fork_rejects_including_error(
    peer_factory, monkeypatch, raises
):
    assert hasattr(ns.Future, "__await__"), "asyncio adaptation is missing"
    import nixl_store._asyncio as adaptation

    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")
    future = store.clear(b"seed")
    original = adaptation.observe
    parent = os.getpid()
    children = []

    class ObserverError(ValueError):
        def __del__(self):
            if os.getpid() != parent:
                os._exit(5)

    class Awaitable:
        def __await__(self):
            if os.getpid() != parent:
                os._exit(4)
            return original(future).__await__()

        def __del__(self):
            if os.getpid() != parent:
                os._exit(6)

    def hook(value):
        child = os.fork()
        if child == 0:
            signal.alarm(3)
        else:
            children.append(child)
        if raises:
            raise ObserverError("observer construction")
        return Awaitable()

    monkeypatch.setattr(adaptation, "observe", hook)
    try:
        iterator = future.__await__()
    except RuntimeError as error:
        if os.getpid() != parent:
            error.__traceback__ = None
            error.__context__ = None
            gc.collect()
            os._exit(0)
        raise
    except ValueError:
        if os.getpid() != parent:
            os._exit(2)
    else:
        if os.getpid() != parent:
            os._exit(3)
        iterator.close()
    assert len(children) == 1
    assert os.waitstatus_to_exitcode(os.waitpid(children[0], 0)[1]) == 0
    assert future.wait() == ns.Status.COMPLETED
    store.close()


def test_concurrent_callers_use_native_credits_and_remain_usable_after_close(
    peer_factory,
):
    peer = peer_factory(capacity=2)
    store = ns.Connector.connect(peer.socket, b"tenant")
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as workers:
        writes = list(
            workers.map(lambda n: store.put(str(n).encode(), bytes([n]) * 8), range(24))
        )
    assert all(value.status == ns.Status.COMPLETED for value in writes)
    for n in range(24):
        target = bytearray(8)
        assert store.get(str(n).encode(), target).status == ns.Status.COMPLETED
        assert target == bytes([n]) * 8
    store.close()
    store.close()
    assert store.put(b"after", b"closed").status == ns.Status.CLOSED


def test_async_adapter_destructor_fork_abandons_observer_state(
    peer_factory, monkeypatch
):
    import nixl_store._asyncio as adaptation

    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")
    future = store.clear(b"seed")
    parent = os.getpid()
    children = []

    class Iterator:
        def __iter__(self):
            return self

        def __next__(self):
            raise StopIteration

        def __del__(self):
            if os.getpid() != parent:
                os._exit(4)

    class Awaitable:
        def __await__(self):
            return Iterator()

        def __del__(self):
            child = os.fork()
            if child == 0:
                signal.alarm(3)
            else:
                children.append(child)

    monkeypatch.setattr(adaptation, "observe", lambda value: Awaitable())
    try:
        future.__await__()
    except RuntimeError:
        if os.getpid() != parent:
            os._exit(0)
        raise
    else:
        if os.getpid() != parent:
            os._exit(2)
    assert len(children) == 1
    assert os.waitstatus_to_exitcode(os.waitpid(children[0], 0)[1]) == 0
    assert future.wait() == ns.Status.COMPLETED
    store.close()
