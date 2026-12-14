# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os
import signal

import nixl_store as ns
import pytest


def test_size_clear_visibility_and_native_failures(peer_factory):
    assert hasattr(ns.Connector, "clear"), "native metadata binding is missing"
    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")
    assert store.size_query(b"seed") == 4
    assert peer.event().startswith("REQUEST 1 ")
    assert peer.event() == "DONE 1"
    cleared = store.clear(b"seed")
    assert cleared.wait() == ns.Status.COMPLETED
    assert cleared.done()
    assert cleared.wait(0) == ns.Status.COMPLETED
    assert peer.event().startswith("REQUEST 2 ")
    assert peer.event() == "DONE 2"
    with pytest.raises(ns.StoreError) as error:
        store.size_query(b"seed")
    assert error.value.status == ns.Status.MISSING_KEY
    assert peer.event().startswith("REQUEST 3 ")
    assert peer.event() == "DONE 3"
    assert store.clear(b"seed").wait() == ns.Status.MISSING_KEY
    assert peer.event().startswith("REQUEST 4 ")
    assert peer.event() == "DONE 4"
    store.close()


def test_clear_starts_eagerly_and_timeout_only_observes(peer_factory):
    assert hasattr(ns.Connector, "clear"), "native metadata binding is missing"
    peer = peer_factory("hold")
    store = ns.Connector.connect(peer.socket, b"tenant")
    future = store.clear(b"seed")
    assert peer.event().startswith("REQUEST 1 ")
    assert not future.done()
    assert future.wait(0) == ns.Status.NOT_READY
    assert future.wait(0.001) == ns.Status.NOT_READY
    for timeout in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            future.wait(timeout)
    assert not future.done()
    peer.command("all")
    assert peer.event() == "DONE 1"
    assert future.wait() == ns.Status.COMPLETED
    store.close()


def test_dropping_clear_observer_does_not_cancel_native_operation(peer_factory):
    assert hasattr(ns.Connector, "clear"), "native metadata binding is missing"
    peer = peer_factory("hold")
    store = ns.Connector.connect(peer.socket, b"tenant")
    future = store.clear(b"seed")
    assert peer.event().startswith("REQUEST 1 ")
    del future
    peer.command("all")
    assert peer.event() == "DONE 1"
    store.close()


@pytest.mark.parametrize("method", ["__await__", "done", "wait"])
def test_inherited_clear_observer_rejects_without_waiting(peer_factory, method):
    assert hasattr(ns.Connector, "clear"), "native metadata binding is missing"
    peer = peer_factory("hold")
    store = ns.Connector.connect(peer.socket, b"tenant")
    future = store.clear(b"seed")
    assert peer.event().startswith("REQUEST 1 ")
    child = os.fork()
    if child == 0:
        signal.alarm(3)
        try:
            getattr(future, method)()
        except RuntimeError:
            os._exit(0)
        os._exit(2)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    peer.command("all")
    assert peer.event() == "DONE 1"
    assert future.wait() == ns.Status.COMPLETED
    store.close()


@pytest.mark.parametrize("raises", [False, True])
def test_timeout_hook_fork_rejects_even_when_conversion_raises(peer_factory, raises):
    peer = peer_factory("hold")
    store = ns.Connector.connect(peer.socket, b"tenant")
    future = store.clear(b"seed")
    assert peer.event().startswith("REQUEST 1 ")
    parent = os.getpid()
    children = []

    class Timeout:
        def __float__(self):
            child = os.fork()
            if child == 0:
                signal.alarm(3)
            else:
                children.append(child)
            if raises:
                raise ValueError("timeout conversion")
            return 0.0

    try:
        future.wait(Timeout())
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
    assert len(children) == 1
    assert os.waitstatus_to_exitcode(os.waitpid(children[0], 0)[1]) == 0
    peer.command("all")
    assert peer.event() == "DONE 1"
    assert future.wait() == ns.Status.COMPLETED
    store.close()
