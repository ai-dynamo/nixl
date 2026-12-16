# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import concurrent.futures
import inspect

import nixl_store as ns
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
