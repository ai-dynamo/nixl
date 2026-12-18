# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared process fixtures using only the public Agent API."""

from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path
from typing import Any, cast

from endpoint_json import endpoint_from_json, endpoint_to_json, peers_from_json

from nixl.ssd_pooling import (
    Agent,
    AgentConfig,
    Endpoint,
    EtcdEndpoint,
    PeerInfo,
    PeerState,
    TcpStoreEndpoint,
)


class PeerProcessTestCase(unittest.TestCase):
    def agent(self, name: str) -> Agent:
        result = Agent({"name": name})
        self.addCleanup(result.close)
        result.register_memory([])  # Reachable and exporting its metadata.
        return result

    def remote(
        self,
        backend: str,
        name: str,
        peers: dict[str, Endpoint] | None = None,
        metadata_service: EtcdEndpoint | TcpStoreEndpoint | None = None,
    ) -> tuple[subprocess.Popen[str], Endpoint]:
        config: AgentConfig = {"name": name}
        if metadata_service is not None:
            config["peer_discovery_method"] = metadata_service
            config["key_lookup_method"] = metadata_service
        if backend == "python":
            command = [sys.executable, str(Path(__file__).with_name("peer_process.py"))]
        elif backend == "native":
            command = [
                os.environ.get(
                    "NIXL_SSD_POOLING_PEER_PROCESS",
                    str(
                        Path(__file__).resolve().parents[1]
                        / "target/release/examples/peer_process"
                    ),
                )
            ]
        else:
            raise ValueError("unknown peer process backend")
        return self.spawn_remote(
            command
            + [
                json.dumps(config),
                json.dumps(
                    {
                        owner: endpoint_to_json(endpoint)
                        for owner, endpoint in (peers or {}).items()
                    }
                ),
            ]
        )

    def spawn_remote(
        self, command: list[str]
    ) -> tuple[subprocess.Popen[str], Endpoint]:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.addCleanup(self.stop_remote, process)
        message = self.read_remote(process)
        self.assertEqual(message["pid"], process.pid)
        self.assertNotEqual(message["pid"], os.getpid())
        return process, endpoint_from_json(cast(dict[str, Any], message["endpoint"]))

    @staticmethod
    def read_remote(process: subprocess.Popen[str]) -> dict[str, object]:
        assert process.stdout is not None
        ready, _, _ = select.select([process.stdout], [], [], 10)
        if not ready:
            raise TimeoutError("remote process did not respond")
        # NIXL may print its own lines to the standard output of the process.
        while True:
            line = process.stdout.readline()
            if not line:
                raise RuntimeError("remote process exited before responding")
            if line.startswith("{"):
                return cast(dict[str, object], json.loads(line))

    @staticmethod
    def stop_remote(process: subprocess.Popen[str]) -> None:
        try:
            if process.poll() is None:
                assert process.stdin is not None
                try:
                    process.stdin.write("close\n")
                    process.stdin.flush()
                except BrokenPipeError:
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                    raise RuntimeError("remote Agent did not shut down") from None
            if process.returncode not in (0, -signal.SIGKILL):
                assert process.stderr is not None
                raise RuntimeError(process.stderr.read())
        finally:
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    stream.close()

    def remote_peers(self, process: subprocess.Popen[str]) -> dict[str, PeerInfo]:
        assert process.stdin is not None
        process.stdin.write("get_peers\n")
        process.stdin.flush()
        return peers_from_json(self.read_remote(process))

    def wait_state(self, agent: Agent, owner: str, state: PeerState) -> None:
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline:
            if agent.get_peers()[owner]["state"] == state:
                return
            time.sleep(0.005)
        self.fail(f"peer did not become {state}: {agent.get_peers()}")

    def wait_remote_state(
        self, process: subprocess.Popen[str], owner: str, state: PeerState
    ) -> None:
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline:
            if self.remote_peers(process)[owner]["state"] == state:
                return
            time.sleep(0.005)
        self.fail(f"remote peer did not become {state}")
