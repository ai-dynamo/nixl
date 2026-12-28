# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import socket
from concurrent.futures import ThreadPoolExecutor

import pytest


def test_cross_host_control_preserves_binary_readback():
    from ._cross_host_wire import Channel

    payload = bytes(range(256)) * 17 + bytes(32)
    a, b = socket.socketpair()
    with a, b, a.makefile("rb") as from_a, b.makefile("rb") as from_b:
        a.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1024)
        a.settimeout(2)
        b.settimeout(2)
        sender = Channel(a, from_a, "test-run")
        receiver = Channel(b, from_b, "test-run")
        with ThreadPoolExecutor(max_workers=1) as executor:
            sent = executor.submit(
                sender.send,
                "get",
                data=payload.hex(),
                bytes_copied=4384,
            )
            reply = receiver.receive("get")
            sent.result()

    assert bytes.fromhex(reply["data"]) == payload
    assert reply["bytes_copied"] == 4384


def test_cross_host_control_rejects_a_truncated_frame():
    from ._cross_host_wire import Channel

    a, b = socket.socketpair()
    with a, b, b.makefile("rb") as from_a:
        a.sendall(b'{"run":"test-run","step":"get"}')
        a.shutdown(socket.SHUT_WR)
        with pytest.raises(RuntimeError, match="Incomplete"):
            Channel(b, from_a, "test-run").receive("get")


def test_cross_host_control_timeout_disconnects_the_other_host():
    from ._cross_host_wire import Channel

    a, b = socket.socketpair()
    with a, b, b.makefile("rb") as from_a:
        a.settimeout(1)
        b.settimeout(0.05)
        receiver = Channel(b, from_a, "test-run")
        with pytest.raises(TimeoutError):
            receiver.receive("start")
        assert a.recv(1) == b""
        with pytest.raises(RuntimeError, match="closed"):
            receiver.receive("stop")
