# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit Rust peer: the extension always uses the public production Connector."""

import os
import queue
import subprocess
import sys
import tempfile
import threading

import pytest


class Peer:
    def __init__(self, directory, scenario="values", capacity=64):
        # Linux limits Unix socket addresses to 108 bytes, including the terminator.
        self.socket_dir = tempfile.TemporaryDirectory(prefix="nixl-peer-", dir="/tmp")
        self.socket = os.path.join(self.socket_dir.name, "peer.sock")
        self.stderr = (directory / "peer.stderr").open("w+")
        self.child = subprocess.Popen(
            [os.environ["NSCONNECTOR_TEST_PEER"], self.socket, scenario, str(capacity)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            text=True,
        )
        self.events = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            assert self.event() == "READY"
        except BaseException:
            self.stop()
            raise

    def _read(self):
        for line in self.child.stdout:
            self.events.put(line.rstrip())

    def event(self):
        try:
            return self.events.get(timeout=8)
        except queue.Empty:
            self.stderr.flush()
            pytest.fail(f"peer deadline: {self.stderr.seek(0) or self.stderr.read()}")

    def command(self, value):
        self.child.stdin.write(value + "\n")
        self.child.stdin.flush()

    def done(self, operation):
        assert self.event().startswith(f"REQUEST {operation} ")
        assert self.event().startswith(f"GRANT {operation} ")
        assert self.event() == f"COPY {operation} Success"
        assert self.event() == f"DONE {operation}"

    def stop(self):
        if self.child.poll() is None:
            self.child.kill()
        self.child.wait(timeout=8)
        self.reader.join(timeout=8)
        self.child.stdin.close()
        self.child.stdout.close()
        self.stderr.close()
        self.socket_dir.cleanup()


@pytest.fixture
def python_buffer_flags():
    if sys.version_info < (3, 12):
        pytest.skip("Python-defined buffer hooks require Python 3.12 or newer")
    from inspect import BufferFlags

    return BufferFlags


@pytest.fixture
def peer_type():
    return Peer


@pytest.fixture
def peer_factory(tmp_path):
    peers = []

    def start(scenario="values", capacity=64):
        peer = Peer(tmp_path, scenario, capacity)
        peers.append(peer)
        return peer

    yield start
    for peer in peers:
        peer.stop()
