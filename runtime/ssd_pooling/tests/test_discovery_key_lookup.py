# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""peer_discovery_method and key_lookup_method are independent (docs/discovery_key_lookup.md)."""

from __future__ import annotations

import base64
import ctypes
import json
import os
import tempfile
import time
import unittest
import urllib.request
from typing import cast

from isolated import isolated_only
from test_etcd import EtcdServerTestCase

from nixl.ssd_pooling import (
    Agent,
    AgentConfig,
    BatchResult,
    EtcdEndpoint,
    LocationHints,
    ObjectDescriptor,
    ObjectIdentity,
    TransferHandle,
)

BLOCK = 4096
VALUE = b"discovery-without-key-lookup" * 20


def finish(agent: Agent, handle: TransferHandle) -> BatchResult:
    deadline = time.monotonic() + 10
    while agent.poll(handle) == "IN_PROG":
        if time.monotonic() > deadline:
            raise TimeoutError("batch did not finish")
        time.sleep(0.001)
    result = agent.get_results(handle)
    agent.release(handle)
    return result


class ConfigurationTest(unittest.TestCase):
    """Inconsistent combinations are rejected when the Agent is created."""

    etcd: EtcdEndpoint = {"type": "etcd", "hosts": ["http://127.0.0.1:1"]}

    def rejected(self, error: type[Exception], pattern: str, **fields: object) -> None:
        config = cast(AgentConfig, {"name": "cfg"} | fields)
        with self.assertRaisesRegex(error, pattern):
            Agent(config)

    def test_inconsistent_configurations(self) -> None:
        other: EtcdEndpoint = {"type": "etcd", "hosts": ["http://127.0.0.1:2"]}
        tcpstore = {
            "type": "tcpstore",
            "host": "127.0.0.1",
            "port": 1,
            "namespace": "n",
        }
        self.rejected(
            ValueError,
            "key_lookup_method etcd needs peer_discovery_method etcd",
            key_lookup_method=self.etcd,
        )
        self.rejected(
            ValueError,
            "same hosts",
            peer_discovery_method=self.etcd,
            key_lookup_method=other,
        )
        self.rejected(
            ValueError,
            "discovery without key lookup is supported for etcd only",
            peer_discovery_method=tcpstore,
        )
        self.rejected(
            ValueError,
            "needs peer_discovery_method tcpstore",
            peer_discovery_method=self.etcd,
            key_lookup_method=tcpstore,
        )
        self.rejected(
            ValueError,
            "replay_existing_keys needs",
            peer_discovery_method=self.etcd,
            replay_existing_keys=True,
        )

    def test_field_types(self) -> None:
        self.rejected(
            TypeError,
            "peer_discovery_method must be an ETCD/TCPStore dictionary",
            peer_discovery_method=lambda ids: {},
        )
        self.rejected(
            ValueError,
            "key_lookup_method.type must be etcd or tcpstore",
            key_lookup_method={"type": "hash"},
        )
        self.rejected(
            TypeError,
            "key_lookup_method must be an ETCD/TCPStore dictionary, callable or None",
            key_lookup_method=5,
        )


@isolated_only
class DiscoveryWithoutKeyLookupTest(EtcdServerTestCase):
    """An owner with a disk and a requester without one, meeting through etcd."""

    def setUp(self) -> None:
        super().setUp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.disk = os.path.join(directory.name, "owner.bin")
        self.source = ctypes.create_string_buffer(VALUE, BLOCK)
        self.target = ctypes.create_string_buffer(BLOCK)

    def agents(self, owner: AgentConfig, requester: AgentConfig) -> tuple[Agent, Agent]:
        owner["disks"] = [
            {
                "path": self.disk,
                "create": True,
                "capacity_bytes": 1 << 20,
                "unit_bytes": BLOCK,
            }
        ]
        owner["staging_slot_bytes"] = 2 * BLOCK
        requester["staging_slot_bytes"] = 2 * BLOCK
        a = Agent(owner)
        self.addCleanup(a.close)
        b = Agent(requester)
        self.addCleanup(b.close)
        a.register_memory([])
        b.register_memory(
            [
                (ctypes.addressof(self.source), BLOCK, 0),
                (ctypes.addressof(self.target), BLOCK, 0),
            ]
        )
        deadline = time.monotonic() + 15
        while (peer := b.get_peers().get("owner")) is None or peer[
            "state"
        ] != "connected":
            if time.monotonic() > deadline:
                self.fail(f"owner was not discovered: {b.get_peers()}")
            time.sleep(0.01)
        return a, b

    def keys(self, prefix: str) -> list[str]:
        root = os.environ["NIXL_ETCD_NAMESPACE"] + "/ssd_pooling/" + prefix
        end = root[:-1] + chr(ord(root[-1]) + 1)
        body = json.dumps(
            {
                "key": base64.b64encode(root.encode()).decode(),
                "range_end": base64.b64encode(end.encode()).decode(),
                "keys_only": True,
            }
        ).encode()
        request = urllib.request.Request(
            self.provider["hosts"][0] + "/v3/kv/range",
            body,
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=3) as response:
            kvs = json.load(response).get("kvs", [])
        return [base64.b64decode(kv["key"]).decode() for kv in kvs]

    def store(self, requester: Agent, hints: list[str]) -> None:
        ctypes.memmove(self.source, VALUE, len(VALUE))
        stored = finish(
            requester,
            requester.batch_store(
                [
                    {
                        "key": b"k",
                        "buffer": (ctypes.addressof(self.source), len(VALUE), 0),
                        "location_hints": hints,
                    }
                ]
            ),
        )
        self.assertEqual(stored["status"], "SUCCESS", stored)

    def load(self, requester: Agent, hints: list[str]) -> BatchResult:
        obj: ObjectDescriptor = {
            "key": b"k",
            "buffer": (ctypes.addressof(self.target), len(VALUE), 0),
        }
        if hints:
            obj["location_hints"] = hints
        return finish(requester, requester.batch_load([obj]))

    def test_discovery_alone_needs_hints_to_read_remote_keys(self) -> None:
        owner, requester = self.agents(
            {"name": "owner", "peer_discovery_method": self.provider},
            {"name": "requester", "peer_discovery_method": self.provider},
        )
        # Membership came from etcd alone (no add_peer); no key lookup is configured.
        self.store(requester, ["owner"])
        self.assertEqual(self.keys("keyloc/"), [], "no key location is published")
        self.assertEqual(self.keys("diskid-lookup/"), [])
        self.assertEqual(self.keys("diskuuid/"), [])
        self.assertEqual(len(self.keys("client-status/")), 2)

        hinted = self.load(requester, ["owner"])
        self.assertEqual(hinted["status"], "SUCCESS", hinted)
        self.assertEqual(self.target.raw[: len(VALUE)], VALUE)
        # Without a hint nothing asks the peers: not found, and no error.
        unhinted = self.load(requester, [])
        self.assertEqual(unhinted["status"], "NOT_FOUND", unhinted)
        exists: list[ObjectDescriptor] = [{"key": b"k"}]
        absent = finish(requester, requester.batch_exists(exists))
        self.assertEqual(absent["status"], "NOT_FOUND", absent)
        present = finish(
            requester,
            requester.batch_exists([{"key": b"k", "location_hints": ["owner"]}]),
        )
        self.assertEqual(present["status"], "SUCCESS", present)
        # The owner still finds its own object without hints.
        self.assertEqual(finish(owner, owner.batch_exists(exists))["status"], "SUCCESS")

    def test_both_etcd_publishes_and_finds_keys(self) -> None:
        # One service for both: members are discovered and keys are published and found.
        _, requester = self.agents(
            {
                "name": "owner",
                "peer_discovery_method": self.provider,
                "key_lookup_method": self.provider,
            },
            {
                "name": "requester",
                "peer_discovery_method": self.provider,
                "key_lookup_method": self.provider,
            },
        )
        self.store(requester, ["owner"])
        self.assertEqual(len(self.keys("keyloc/")), 1)
        found = self.load(requester, [])
        self.assertEqual(found["status"], "SUCCESS", found)
        self.assertEqual(self.target.raw[: len(VALUE)], VALUE)

    def test_callback_lookup_on_top_of_etcd_discovery(self) -> None:
        # A caller-supplied lookup (the seat of a future hash-based method) with etcd membership.
        def lookup(identities: list[ObjectIdentity]) -> LocationHints:
            return {identity: ["owner"] for identity in identities}

        _, requester = self.agents(
            {"name": "owner", "peer_discovery_method": self.provider},
            {
                "name": "requester",
                "peer_discovery_method": self.provider,
                "key_lookup_method": lookup,
            },
        )
        self.store(requester, ["owner"])
        self.assertEqual(self.keys("keyloc/"), [])
        found = self.load(requester, [])
        self.assertEqual(found["status"], "SUCCESS", found)
        self.assertEqual(self.target.raw[: len(VALUE)], VALUE)


if __name__ == "__main__":
    unittest.main()
