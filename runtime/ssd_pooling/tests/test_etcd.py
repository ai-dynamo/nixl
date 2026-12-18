# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Discover a mesh of independent Python/native peer Agents through one real ETCD."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from unittest.mock import patch

from peer_fixture import PeerProcessTestCase

from nixl.ssd_pooling import EtcdEndpoint


def unused_port() -> int:
    # Infrastructure setup only; peer communication uses the public Agent API.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


class EtcdServerTestCase(PeerProcessTestCase):
    def setUp(self) -> None:
        binary = os.environ.get("NIXL_SSD_POOLING_ETCD_BINARY") or shutil.which("etcd")
        if binary is None:
            raise self.failureException(
                "Install etcd-server or set NIXL_SSD_POOLING_ETCD_BINARY to run discovery tests"
            )
        directory = tempfile.TemporaryDirectory(prefix="nixl_ssd_pooling-etcd-")
        self.addCleanup(directory.cleanup)
        namespace = patch.dict(
            os.environ, {"NIXL_ETCD_NAMESPACE": f"/nixl/test-{uuid.uuid4()}"}
        )
        namespace.start()
        self.addCleanup(namespace.stop)
        client_port, peer_port = unused_port(), unused_port()
        while client_port == peer_port:
            peer_port = unused_port()
        host = f"http://127.0.0.1:{client_port}"
        peer_host = f"http://127.0.0.1:{peer_port}"
        self.provider: EtcdEndpoint = {"type": "etcd", "hosts": [host]}
        self.etcd_log = Path(directory.name, "etcd.log").open("w+")
        self.addCleanup(self.etcd_log.close)
        self.etcd_command = [
            binary,
            "--name",
            "test",
            "--data-dir",
            str(Path(directory.name, "data")),
            "--listen-client-urls",
            host,
            "--advertise-client-urls",
            host,
            "--listen-peer-urls",
            peer_host,
            "--initial-advertise-peer-urls",
            peer_host,
            "--initial-cluster",
            f"test={peer_host}",
        ]
        self.server: subprocess.Popen[bytes] | None = None
        self.addCleanup(self.stop_etcd)
        self.start_etcd()

    def start_etcd(self) -> None:
        self.assertTrue(self.server is None or self.server.poll() is not None)
        server = subprocess.Popen(
            self.etcd_command,
            stdout=self.etcd_log,
            stderr=subprocess.STDOUT,
        )
        self.server = server
        host = self.provider["hosts"][0]
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and server.poll() is None:
            try:
                with urllib.request.urlopen(host + "/health", timeout=0.2) as response:
                    if response.status == 200:
                        return
            except (urllib.error.URLError, TimeoutError):
                time.sleep(0.05)
        self.etcd_log.seek(0)
        self.fail(f"ETCD failed to start: {self.etcd_log.read()}")

    def stop_etcd(self) -> None:
        server = self.server
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)

    def wait_mesh(self, clients: dict[str, subprocess.Popen[str]]) -> None:
        deadline = time.monotonic() + 15
        snapshots = {}
        while time.monotonic() < deadline:
            snapshots = {
                name: self.remote_peers(process) for name, process in clients.items()
            }
            if all(
                set(peers) == set(clients) - {name}
                and all(peer["state"] == "connected" for peer in peers.values())
                for name, peers in snapshots.items()
            ):
                return
            time.sleep(0.02)
        self.fail(f"ETCD clients did not form a connected mesh: {snapshots}")


class EtcdDiscoveryTest(EtcdServerTestCase):
    def test_discovery_mesh_and_process_replacement(self) -> None:
        clients = {}
        for backend, name in (("python", "a"), ("native", "b"), ("python", "c")):
            process, _ = self.remote(backend, name, metadata_service=self.provider)
            clients[name] = process
        self.wait_mesh(clients)

        # A late joiner must discover the snapshot; existing clients discover it
        # through their watch. No client receives manually configured peer hints.
        late, _ = self.remote("native", "d", metadata_service=self.provider)
        clients["d"] = late
        self.wait_mesh(clients)

        old = clients["b"]
        replacement, endpoint = self.remote(
            "native", "b", metadata_service=self.provider
        )
        clients["b"] = replacement
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if all(
                (peer := self.remote_peers(process).get("b")) is not None
                and peer["endpoint"] == endpoint
                for name, process in clients.items()
                if name != "b"
            ):
                break
            time.sleep(0.02)
        else:
            self.fail("replacement endpoint was not discovered")
        self.wait_mesh(clients)

        # Closing the superseded incarnation must not take its replacement offline.
        self.stop_remote(old)
        self.wait_mesh(clients)
        self.stop_remote(clients.pop("d"))
        self.wait_mesh(clients)

    def test_etcd_restart_preserves_connections_and_discovery(self) -> None:
        clients = {}
        for backend, name in (("python", "a"), ("native", "b")):
            process, _ = self.remote(backend, name, metadata_service=self.provider)
            clients[name] = process
        self.wait_mesh(clients)
        connected = {
            name: self.remote_peers(process) for name, process in clients.items()
        }

        server = self.server
        assert server is not None
        server.kill()
        server.wait(timeout=5)

        # Both backends must also tolerate starting with ETCD unavailable and
        # retry publication/discovery while their public Agent API remains usable.
        for backend, name in (("python", "c"), ("native", "d")):
            process, _ = self.remote(backend, name, metadata_service=self.provider)
            clients[name] = process
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            for name, process in clients.items():
                self.assertIsNone(
                    process.poll(), f"Agent {name} exited during the ETCD outage"
                )
                self.assertEqual(self.remote_peers(process), connected.get(name, {}))
            time.sleep(0.05)

        # Reuse the original endpoints and persisted data; clients stay running.
        self.start_etcd()
        self.wait_mesh(clients)

        # A subsequent membership change must reach the original clients too.
        self.stop_remote(clients.pop("d"))
        self.wait_mesh(clients)
