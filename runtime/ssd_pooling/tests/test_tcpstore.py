# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TCPStore configuration and Rust peer/Python interoperability without torch in clients."""

from __future__ import annotations

import os
import socket
import sys
import time
from typing import Any, cast
from uuid import uuid4

from peer_fixture import PeerProcessTestCase
from test_key_change import wait_for
from test_remote_keys import completed

from nixl.ssd_pooling import Agent, TcpStoreEndpoint


def provider() -> TcpStoreEndpoint:
    return {
        "type": "tcpstore",
        "host": "127.0.0.1",
        "port": int(os.environ["NIXL_SSD_POOLING_TCPSTORE_PORT"]),
        "namespace": str(uuid4()),
    }


def admitted(agent: Agent) -> bool:
    try:
        handle = agent.batch_exists([])
    except RuntimeError:
        return False
    agent.release(handle)
    return True


class TcpStoreTest(PeerProcessTestCase):
    def setUp(self) -> None:
        if "NIXL_SSD_POOLING_TCPSTORE_PORT" not in os.environ:
            # A plain discovery run has no server; tools/run_py_tests.sh (python_build_runner.py) must have one.
            if not os.environ.get("NIXL_SSD_POOLING_ISOLATED_TESTS"):
                self.skipTest("needs a TCPStore server: run via with_tcpstore.py")
            self.fail("run through tests/with_tcpstore.py")
        self.provider = provider()

    def test_native_python_discovery_and_namespace_isolation(self) -> None:
        remote, _ = self.remote("native", "native", metadata_service=self.provider)
        agent = Agent(
            {
                "name": "python",
                "peer_discovery_method": self.provider,
                "key_lookup_method": self.provider,
            }
        )
        other = provider()
        isolated = Agent(
            {
                "name": "isolated",
                "peer_discovery_method": other,
                "key_lookup_method": other,
            }
        )
        self.addCleanup(agent.close)
        self.addCleanup(isolated.close)
        self.assertTrue(wait_for(lambda: admitted(agent)))
        with self.assertRaisesRegex(RuntimeError, "register_memory"):
            agent.batch_exists([{"key": b"missing"}])
        agent.register_memory([])
        isolated.register_memory([])
        self.assertTrue(wait_for(lambda: "native" in agent.get_peers()))
        self.wait_state(agent, "native", "connected")
        self.assertTrue(wait_for(lambda: "python" in self.remote_peers(remote)))
        self.assertTrue(wait_for(lambda: admitted(isolated)))
        self.assertEqual(isolated.get_peers(), {})
        self.assertTrue(wait_for(lambda: admitted(agent)))
        result = completed(agent, agent.batch_exists([{"key": b"missing"}]))
        self.assertEqual(result["status"], "NOT_FOUND")
        self.assertNotIn("torch", sys.modules)
        remote.kill()
        remote.wait(timeout=5)
        self.assertTrue(wait_for(lambda: "native" not in agent.get_peers()))

    def test_configuration(self) -> None:
        invalid: list[dict[str, Any]] = [
            {"host": "localhost"},
            {"port": 0},
            {"port": 65536},
            {"namespace": ""},
            {"namespace": "x" * 1025},
            {"password": "ignored"},
        ]
        for override in invalid:
            bad = cast(Any, dict(self.provider, **override))
            with self.subTest(override=override), self.assertRaises(ValueError):
                Agent(
                    {
                        "name": "invalid",
                        "peer_discovery_method": bad,
                        "key_lookup_method": bad,
                    }
                )

    def test_unresponsive_server_close_is_bounded(self) -> None:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            self.provider["port"] = listener.getsockname()[1]
            agent = Agent(
                {
                    "name": "unresponsive",
                    "peer_discovery_method": self.provider,
                    "key_lookup_method": self.provider,
                }
            )
            self.addCleanup(agent.close)
            start = time.monotonic()
            agent.close()
            self.assertLess(time.monotonic() - start, 5)
