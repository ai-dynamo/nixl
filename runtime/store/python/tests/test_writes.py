# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import importlib.util

import pytest


@pytest.mark.parametrize("use_constructor", [False, True])
def test_original_binary_bytes_put_reject_and_upsert(peer_factory, use_constructor):
    # Removing the native byte submission or confusing PUT with UPSERT breaks this.
    assert importlib.util.find_spec("nixl_store") is not None, "missing binding"
    import nixl_store as ns

    peer = peer_factory()
    factory = ns.Connector if use_constructor else ns.Connector.connect
    store = factory(socket=peer.socket, namespace=b"tenant")
    assert store.put(b"key\x00\xff", b"one\x00\xff").status == ns.Status.COMPLETED
    peer.done(1)
    assert store.put(b"key\x00\xff", b"two").status == ns.Status.PUT_REJECT
    assert peer.event().startswith("REQUEST 2 ")
    assert peer.event() == "DONE 2"
    assert store.upsert(b"key\x00\xff", b"two").status == ns.Status.COMPLETED
    peer.done(3)
    store.close()
    assert peer.event() == "DETACH"
    assert peer.child.wait(timeout=8) == 0


@pytest.mark.parametrize("use_constructor", [False, True])
def test_no_service_never_falls_back_to_storage(tmp_path, use_constructor):
    assert importlib.util.find_spec("nixl_store") is not None, "missing binding"
    import nixl_store as ns

    factory = ns.Connector if use_constructor else ns.Connector.connect
    with pytest.raises(OSError):
        factory(str(tmp_path / "absent.sock"), b"tenant")


def test_inherited_connector_rejects_before_result_translation(peer_factory):
    import os
    import signal

    import nixl_store as ns

    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")
    child = os.fork()
    if child == 0:
        signal.alarm(3)
        try:
            store.put(b"child", b"value")
        except RuntimeError:
            os._exit(0)
        os._exit(2)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    assert store.put(b"parent", b"value").status == ns.Status.COMPLETED
    peer.done(1)
    store.close()
    assert peer.event() == "DETACH"


@pytest.mark.parametrize("use_constructor", [False, True])
@pytest.mark.parametrize(
    "namespace,error",
    [(b"x" * 5000, ValueError), ("tenant", TypeError)],
    ids=["oversized", "wrong-type"],
)
def test_connection_namespace_validation(tmp_path, use_constructor, namespace, error):
    import nixl_store as ns

    factory = ns.Connector if use_constructor else ns.Connector.connect
    with pytest.raises(error):
        factory(str(tmp_path / "absent.sock"), namespace)
