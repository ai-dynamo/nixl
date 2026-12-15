# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os
import signal

import nixl_store as ns
import pytest


def test_ordered_metadata_results_and_native_duplicate_policy(peer_factory):
    assert hasattr(ns.Connector, "size_query_many"), "native batch binding is missing"
    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")
    values = store.size_query_many([b"seed", b"missing"])
    assert [(v.status, v.size) for v in values] == [
        (ns.Status.COMPLETED, 4),
        (ns.Status.MISSING_KEY, None),
    ]
    values = store.size_query_many([b"duplicate", b"seed", b"duplicate"])
    assert [(v.status, v.size) for v in values] == [
        (ns.Status.DUPLICATE_KEY, None),
        (ns.Status.COMPLETED, 4),
        (ns.Status.DUPLICATE_KEY, None),
    ]
    assert store.clear_many([b"seed", b"missing"]).wait() == [
        ns.Status.COMPLETED,
        ns.Status.MISSING_KEY,
    ]
    assert store.size_query_many([]) == []
    assert store.clear_many([]).wait() == []
    store.close()


def test_native_whole_call_bound_does_not_partially_admit(peer_factory):
    assert hasattr(ns.Connector, "size_query_many"), "native batch binding is missing"
    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")
    keys = [str(n).encode() for n in range(4097)]
    with pytest.raises(ns.StoreError) as error:
        store.size_query_many(keys)
    assert error.value.status == ns.Status.INVALID_INPUT
    with pytest.raises(ns.StoreError) as error:
        store.clear_many(keys).wait()
    assert error.value.status == ns.Status.INVALID_INPUT
    assert store.size_query(b"seed") == 4
    assert peer.event().startswith("REQUEST 1 ")
    assert peer.event() == "DONE 1"
    store.close()


@pytest.mark.parametrize("hook", ["len", "getitem", "drop"])
@pytest.mark.parametrize("raises", [False, True])
def test_sequence_hooks_preserve_pid_before_native_batch(peer_factory, hook, raises):
    assert hasattr(ns.Connector, "size_query_many"), "native batch binding is missing"
    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")
    parent = os.getpid()
    children = []

    def fork_here():
        child = os.fork()
        if child == 0:
            signal.alarm(3)
        else:
            children.append(child)

    class Key(bytes):
        def __del__(self):
            fork_here()

    class Keys:
        def __len__(self):
            if hook == "len":
                fork_here()
                if raises:
                    raise ValueError("length hook")
            return 1

        def __getitem__(self, index):
            if hook == "getitem":
                fork_here()
                if raises:
                    raise ValueError("item hook")
            return Key(b"seed") if hook == "drop" else b"seed"

    try:
        values = store.size_query_many(Keys())
    except RuntimeError:
        if os.getpid() != parent:
            os._exit(0)
        raise
    except ValueError:
        if os.getpid() != parent:
            os._exit(2)
    else:
        if os.getpid() != parent:
            os._exit(3)
        assert values[0].status == ns.Status.COMPLETED
    assert len(children) == 1
    assert os.waitstatus_to_exitcode(os.waitpid(children[0], 0)[1]) == 0
    store.close()


def test_unrepresentable_sequence_length_is_a_python_allocation_error(peer_factory):
    import sys

    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")

    class Huge:
        def __len__(self):
            return sys.maxsize

        def __getitem__(self, index):
            raise AssertionError("unrepresentable storage must not be indexed")

    with pytest.raises(MemoryError):
        store.size_query_many(Huge())
    store.close()


def test_clear_many_timeout_and_cancelled_awaiter_leave_other_observers_live(
    peer_factory,
):
    import asyncio

    peer = peer_factory("hold")
    store = ns.Connector.connect(peer.socket, b"tenant")
    try:
        future = store.clear_many([b"seed", b"missing"])
        assert peer.event().startswith("REQUEST 1 ")
        assert peer.event().startswith("REQUEST 2 ")
        assert future.wait(0) == ns.Status.NOT_READY

        async def run():
            async def observe():
                return await future

            cancelled = asyncio.create_task(observe())
            survivor = asyncio.create_task(observe())
            await asyncio.sleep(0)
            cancelled.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled
            peer.command("all")
            expected = [ns.Status.COMPLETED, ns.Status.MISSING_KEY]
            assert await asyncio.wait_for(survivor, 5) == expected
            assert await future == expected

        asyncio.run(run())
    finally:
        store.close()


@pytest.mark.parametrize("method", ["size_query_many", "clear_many"])
def test_malformed_metadata_sequence_is_not_partially_submitted(peer_factory, method):
    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")
    try:
        with pytest.raises(TypeError):
            getattr(store, method)([b"seed", "not bytes"])
        assert store.size_query(b"seed") == 4
        assert peer.event().startswith("REQUEST 1 ")
        assert peer.event() == "DONE 1"
    finally:
        store.close()
