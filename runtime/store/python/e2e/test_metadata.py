# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real Store metadata and native Future/asyncio visibility checks."""

import asyncio
from contextlib import ExitStack

import nixl_store as ns
import pytest


def test_real_store_clear_future_and_visibility(real_store):
    # Wrong length conversion or premature clear success violates the second reader.
    writer = ns.Connector.connect(real_store, b"python-metadata")
    reader = ns.Connector.connect(real_store, b"python-metadata")
    try:
        with pytest.raises(ns.StoreError) as error:
            reader.size_query(b"missing")
        assert error.value.status == ns.Status.MISSING_KEY
        assert writer.put(b"key", b"\0\xffvalue").status == ns.Status.COMPLETED
        assert reader.size_query(b"key") == 7
        cleared = writer.clear(b"key")
        assert cleared.wait(0) in (ns.Status.NOT_READY, ns.Status.COMPLETED)
        assert cleared.wait(5) == ns.Status.COMPLETED
        assert cleared.done()
        with pytest.raises(ns.StoreError) as error:
            reader.size_query(b"key")
        assert error.value.status == ns.Status.MISSING_KEY
        target = bytearray(b"????????")
        result = reader.get(b"key", target)
        assert result.status == ns.Status.MISSING_KEY
        assert result.destination_state == ns.DestinationState.UNTOUCHED
        assert target == b"????????"
        assert writer.clear(b"key").wait(5) == ns.Status.MISSING_KEY
    finally:
        reader.close()
        writer.close()


def test_real_store_isolates_binary_namespaces(real_store):
    key = b"same-key"

    def assert_value(store, value):
        assert store.size_query(key) == len(value)
        target = bytearray(len(value))
        result = store.get(key, target)
        assert result.status == ns.Status.COMPLETED
        assert target == value

    with ExitStack() as connectors:
        left = ns.Connector.connect(real_store, b"tenant\0a")
        connectors.callback(left.close)
        right = ns.Connector.connect(real_store, b"tenant\0b")
        connectors.callback(right.close)

        assert left.put(key, b"alpha").status == ns.Status.COMPLETED
        assert right.put(key, b"beta").status == ns.Status.COMPLETED
        assert_value(left, b"alpha")
        assert_value(right, b"beta")

        assert left.clear(key).wait(5) == ns.Status.COMPLETED
        with pytest.raises(ns.StoreError) as error:
            left.size_query(key)
        assert error.value.status == ns.Status.MISSING_KEY
        target = bytearray(b"????????")
        assert left.get(key, target).status == ns.Status.MISSING_KEY
        assert target == b"????????"
        assert_value(right, b"beta")


def test_real_store_async_observers_and_cancellation(real_store, cancel_observer):
    # Cancelling observation must not cancel native clear or other observers.
    store = ns.Connector.connect(real_store, b"python-asyncio")
    try:
        assert store.put(b"key", b"value").status == ns.Status.COMPLETED
        future = store.clear(b"key")

        async def observe():
            return await future

        async def check():
            await cancel_observer(future)
            assert await asyncio.gather(observe(), observe()) == [
                ns.Status.COMPLETED,
                ns.Status.COMPLETED,
            ]

        asyncio.run(check())
        assert asyncio.run(observe()) == ns.Status.COMPLETED
        assert future.wait(0) == ns.Status.COMPLETED
        with pytest.raises(ns.StoreError) as error:
            store.size_query(b"key")
        assert error.value.status == ns.Status.MISSING_KEY
    finally:
        store.close()
