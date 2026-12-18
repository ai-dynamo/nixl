# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Restart on the same disk with each metadata backend: one test body, run per backend."""

from __future__ import annotations

import ctypes
import os
import sys
import tempfile
import unittest
from typing import Any
from uuid import uuid4

from isolated import isolated_only
from test_etcd import EtcdServerTestCase
from test_key_change import Recorder, wait_for
from test_remote_keys import completed
from test_store_load import BLOCK

from nixl.ssd_pooling import Agent, ObjectDescriptor, TcpStoreEndpoint


def admitted(agent: Agent) -> bool:
    try:
        handle = agent.batch_exists([])
    except RuntimeError:
        return False
    agent.release(handle)
    return True


class RestartCases(unittest.TestCase):
    """Cases every metadata backend must pass; a subclass supplies `provider` in setUp."""

    provider: Any
    disk: str

    def setUp(self) -> None:
        if type(self) is RestartCases:
            self.skipTest("backend-independent cases: run a backend subclass")
        super().setUp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.disk = os.path.join(directory.name, "disk.bin")

    def test_remote_load_after_owner_restart(self) -> None:
        """Locations stay valid across restarts on the same disk, with and without replay."""
        source = ctypes.create_string_buffer(b"payload\0binary")
        target = ctypes.create_string_buffer(len(source))
        address = ctypes.addressof(source)
        destination = ctypes.addressof(target)
        reader = Agent(
            {
                "name": "reader",
                "peer_discovery_method": self.provider,
                "key_lookup_method": self.provider,
                "staging_slot_bytes": 2 * BLOCK,
            }
        )
        self.addCleanup(reader.close)
        reader.register_memory([(destination, len(target), 0)])
        for create, replay in ((True, False), (False, False), (False, True)):
            recorder = Recorder()
            owner = Agent(
                {
                    "name": "owner",
                    "peer_discovery_method": self.provider,
                    "key_lookup_method": self.provider,
                    "key_change_callback": recorder,
                    "replay_existing_keys": replay,
                    "staging_slot_bytes": 2 * BLOCK,
                    "disks": [
                        {
                            "path": self.disk,
                            "create": create,
                            "capacity_bytes": 1 << 20,
                            "unit_bytes": BLOCK,
                        }
                    ],
                }
            )
            self.addCleanup(owner.close)
            owner.register_memory([(address, len(source), 0)])
            self.assertTrue(wait_for(lambda: admitted(owner)))
            self.assertTrue(wait_for(lambda: admitted(reader)))
            if create:
                result = completed(
                    owner,
                    owner.batch_store(
                        [
                            {
                                "namespace": "kv",
                                "key": b"key\0bytes",
                                "buffer": (address, len(source), 0),
                            }
                        ]
                    ),
                )
                self.assertEqual(result["status"], "SUCCESS")
            self.assertTrue(
                wait_for(
                    lambda: len(recorder.events()) == (1 if create or replay else 0)
                )
            )
            self.assertTrue(
                wait_for(
                    lambda: (peer := reader.get_peers().get("owner")) is not None
                    and peer["state"] == "connected"
                )
            )
            objects: list[ObjectDescriptor] = [
                {
                    "namespace": "kv",
                    "key": b"key\0bytes",
                    "buffer": (destination, len(target), 0),
                }
            ]
            # The key is found in the metadata provider alone.
            self.assertTrue(
                wait_for(
                    lambda: completed(reader, reader.batch_exists(objects))["status"]
                    == "SUCCESS"
                )
            )
            ctypes.memset(destination, 0, len(target))
            result = completed(reader, reader.batch_load(objects))
            self.assertEqual(result["status"], "SUCCESS")
            self.assertEqual(target.raw, source.raw)
            owner.close()
            self.assertTrue(wait_for(lambda: "owner" not in reader.get_peers()))
        self.assertNotIn("torch", sys.modules)


@isolated_only
class TcpStoreRestartTest(RestartCases):
    def setUp(self) -> None:
        if "NIXL_SSD_POOLING_TCPSTORE_PORT" not in os.environ:
            self.fail("run through tests/with_tcpstore.py")
        endpoint: TcpStoreEndpoint = {
            "type": "tcpstore",
            "host": "127.0.0.1",
            "port": int(os.environ["NIXL_SSD_POOLING_TCPSTORE_PORT"]),
            "namespace": str(uuid4()),
        }
        self.provider = endpoint
        super().setUp()


@isolated_only
class EtcdRestartTest(RestartCases, EtcdServerTestCase):
    """setUp: RestartCases, then EtcdServerTestCase (which provides `provider`)."""
