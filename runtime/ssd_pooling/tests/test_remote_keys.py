# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Integration cases for authoritative lookups and P2P-verified location hints."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from unittest.mock import patch

import test_etcd
from peer_fixture import PeerProcessTestCase

from nixl.ssd_pooling import (
    Agent,
    BatchResult,
    Endpoint,
    LocationHints,
    ObjectDescriptor,
    ObjectIdentity,
    TransferHandle,
)


def completed(agent: Agent, handle: TransferHandle) -> BatchResult:
    deadline = time.monotonic() + 6
    while agent.poll(handle) == "IN_PROG":
        if time.monotonic() >= deadline:
            raise TimeoutError("exists did not complete")
        time.sleep(0.001)
    result = agent.get_results(handle)
    agent.release(handle)
    return result


class RemoteKeysTest(PeerProcessTestCase):
    def test_etcd_keyspace(self) -> None:
        fixture = test_etcd.EtcdServerTestCase()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        remote, _ = self.remote("python", "owner", metadata_service=fixture.provider)
        agent = Agent(
            {
                "name": "requester",
                "peer_discovery_method": fixture.provider,
                "key_lookup_method": fixture.provider,
            }
        )
        self.addCleanup(agent.close)
        agent.register_memory([])  # Reachable, no caller memory.
        deadline = time.monotonic() + 10
        while (peer := agent.get_peers().get("owner")) is None or peer[
            "state"
        ] != "connected":
            if time.monotonic() > deadline:
                self.fail("owner was not discovered")
            time.sleep(0.01)

        def put(suffix: str, value: str) -> None:
            key = os.environ["NIXL_ETCD_NAMESPACE"] + "/ssd_pooling/" + suffix
            data = json.dumps(
                {
                    "key": base64.b64encode(key.encode()).decode(),
                    "value": base64.b64encode(value.encode()).decode(),
                }
            ).encode()
            request = urllib.request.Request(
                fixture.provider["hosts"][0] + "/v3/kv/put",
                data,
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=3):
                pass

        # Read the live owner's incarnation; seed only the catalog until LocalG3
        # publication exists. ETCD is authoritative, so no owner check follows.
        key = os.environ["NIXL_ETCD_NAMESPACE"] + "/ssd_pooling/client-status/owner"
        request = urllib.request.Request(
            fixture.provider["hosts"][0] + "/v3/kv/range",
            json.dumps({"key": base64.b64encode(key.encode()).decode()}).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=3) as response:
            record = json.loads(
                base64.b64decode(json.load(response)["kvs"][0]["value"])
            )
        disk = {
            "owner": "owner",
            "instance_id": record["instance_id"],
            "status": "online",
            "disk_uuid": "fixture-disk",
            "generation": "1",
            "numa_node": 0,
        }
        put("diskid-lookup/1", json.dumps(disk))
        put("keyloc/kv/hinted", "1")
        put("keyloc/other/hinted", "1")
        objects: list[ObjectDescriptor] = [
            {"namespace": "kv", "key": b"hinted"},
            {"namespace": "other", "key": b"hinted", "location_hints": ["elsewhere"]},
            {"namespace": "missing", "key": b"hinted"},
        ]
        result = completed(agent, agent.batch_exists(objects))
        self.assertEqual(result["status"], "NOT_FOUND")
        self.assertEqual(
            list(result["objects"]),
            [
                (("kv", b"hinted"), {"status": "SUCCESS", "owner": "owner"}),
                (("other", b"hinted"), {"status": "NOT_FOUND", "owner": None}),
                (("missing", b"hinted"), {"status": "NOT_FOUND", "owner": None}),
            ],
        )
        # A hint is found when ETCD lists it, without asking the owner.
        hinted: list[ObjectDescriptor] = [
            {
                "namespace": "other",
                "key": b"hinted",
                "location_hints": ["elsewhere", "owner"],
            }
        ]
        self.assertEqual(
            completed(agent, agent.batch_exists(hinted))["objects"][0][1],
            {"status": "SUCCESS", "owner": "owner"},
        )
        # A retired generation is no live owner: the key is a miss (ETCD answered), not an
        # error. Only an unavailable service is an error (the question cannot be answered).
        disk["instance_id"] = "retired"
        put("diskid-lookup/1", json.dumps(disk))
        retired = completed(agent, agent.batch_exists(objects))
        self.assertEqual(retired["status"], "NOT_FOUND")
        self.assertEqual(
            list(retired["objects"])[0],
            (("kv", b"hinted"), {"status": "NOT_FOUND", "owner": None}),
        )
        fixture.stop_etcd()
        self.assertEqual(
            completed(agent, agent.batch_exists(objects))["status"], "ERROR"
        )
        self.assertIsNone(remote.poll())

    def test_python_callback_two_clients(self) -> None:
        # A GIL regression must fail by timeout rather than hang the test runner.
        if not os.environ.get("NIXL_SSD_POOLING_GIL_TEST_CHILD"):
            child = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "test_remote_keys.RemoteKeysTest.test_python_callback_two_clients",
                ],
                cwd=Path(__file__).parent,
                env={**os.environ, "NIXL_SSD_POOLING_GIL_TEST_CHILD": "1"},
                capture_output=True,
                text=True,
                timeout=25,
            )
            self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
            return

        entered, proceed = threading.Event(), threading.Event()
        self.addCleanup(proceed.set)
        calls: list[list[ObjectIdentity]] = []
        mode = "normal"

        def lookup(identities: list[ObjectIdentity]) -> LocationHints:
            calls.append(identities)
            if mode == "blocked":
                entered.set()
                if not proceed.wait(5):
                    raise TimeoutError("test callback was not released")
            if mode == "failure":
                raise RuntimeError("lookup failed")
            if mode == "malformed":
                return {("unsolicited", b"key"): ["owner"]}
            return {
                identity: ["owner"]
                for identity in identities
                if identity[1] != b"unknown"
            }

        agent = Agent(
            {
                "name": "requester",
                "key_lookup_method": lookup,
                "max_inflight": 16,
            }
        )
        self.addCleanup(agent.close)
        agent.register_memory([])  # Exports the metadata the owner needs.
        info = agent.info()
        with patch.dict(os.environ, {"NIXL_SSD_POOLING_TEST_CALLBACK": "1"}):
            remote, endpoint = self.remote(
                "python",
                "owner",
                peers={"requester": {"transfer": info["transfer"]}},
            )
        agent.add_peer("owner", endpoint)
        self.wait_state(agent, "owner", "connected")
        self.wait_remote_state(remote, "requester", "connected")
        objects: list[ObjectDescriptor] = [
            {"namespace": "kv", "key": b"hinted"},
            {"namespace": "other", "key": b"unknown"},
            {"key": b"explicit", "location_hints": ["owner"]},
            {"key": b"misdirected", "location_hints": ["elsewhere"]},
        ]
        result = completed(agent, agent.batch_exists(objects))
        self.assertEqual(result["status"], "NOT_FOUND")
        # The callback is authoritative for hinted and unhinted identities alike.
        self.assertEqual(
            calls[-1],
            [
                ("kv", b"hinted"),
                ("other", b"unknown"),
                ("", b"explicit"),
                ("", b"misdirected"),
            ],
        )
        self.assertEqual(
            [item for _, item in result["objects"]],
            [
                {"status": "SUCCESS", "owner": "owner"},
                {"status": "NOT_FOUND", "owner": None},
                {"status": "SUCCESS", "owner": "owner"},
                {"status": "NOT_FOUND", "owner": None},
            ],
        )
        # Hinting only this client is a local-only check and never invokes the lookup.
        before = len(calls)
        local_only: list[ObjectDescriptor] = [
            {"key": b"local-only", "location_hints": ["requester"]}
        ]
        result = completed(agent, agent.batch_exists(local_only))
        self.assertEqual(
            list(result["objects"]),
            [(("", b"local-only"), {"status": "NOT_FOUND", "owner": None})],
        )
        self.assertEqual(len(calls), before)
        # Mixed hints consult the lookup, but only remote hints can match it.
        mixed: list[ObjectDescriptor] = [
            {"key": b"local-only", "location_hints": ["requester"]},
            {"key": b"mixed", "location_hints": ["requester", "owner"]},
        ]
        result = completed(agent, agent.batch_exists(mixed))
        self.assertEqual(calls[-1], [("", b"mixed")])
        self.assertEqual(
            [item for _, item in result["objects"]],
            [
                {"status": "NOT_FOUND", "owner": None},
                {"status": "SUCCESS", "owner": "owner"},
            ],
        )

        mode = "blocked"
        handle = agent.batch_exists([{"key": b"slow"}])
        self.assertTrue(entered.wait(3))
        self.assertEqual(agent.poll(handle), "IN_PROG")
        self.assertEqual(agent.stats()["in_progress_batches"], 1)
        with self.assertRaises(RuntimeError):
            agent.get_results(handle)
        agent.cancel(handle)
        proceed.set()
        self.assertEqual(completed(agent, handle)["status"], "ERROR")
        assert remote.stdin is not None
        remote.stdin.write('exists [{"key":"reverse"}]\n')
        remote.stdin.flush()
        self.assertEqual(self.read_remote(remote)["status"], "SUCCESS")

        for mode in ("failure", "malformed"):
            self.assertEqual(
                completed(agent, agent.batch_exists([{"key": b"bad"}]))["status"],
                "ERROR",
            )
        mode = "normal"
        handles = [agent.batch_exists([{"key": str(i).encode()}]) for i in range(8)]
        self.assertTrue(
            all(completed(agent, h)["status"] == "SUCCESS" for h in handles)
        )

        # These native waits must release the GIL so the Python timer can resume lookup.
        mode = "blocked"
        entered.clear()
        proceed.clear()
        pending = agent.batch_exists([{"key": b"directory"}])
        self.assertTrue(entered.wait(3))
        resumer = threading.Timer(0.02, proceed.set)
        resumer.start()
        try:
            self.assertIn("owner", agent.get_peers())
        finally:
            resumer.join(6)
        self.assertEqual(completed(agent, pending)["status"], "SUCCESS")

        empty = agent.batch_exists([])
        entered.clear()
        proceed.clear()
        pending = agent.batch_exists([{"key": b"closing"}])
        self.assertTrue(entered.wait(3))
        resumer = threading.Timer(0.02, proceed.set)
        resumer.start()
        try:
            agent.close()
        finally:
            resumer.join(6)
        self.assertIn(completed(agent, pending)["status"], ("SUCCESS", "ERROR"))
        self.assertEqual(completed(agent, empty), {"status": "SUCCESS", "objects": []})

        # The replacement client is dropped without close while lookup is pending.
        entered.clear()
        proceed.clear()
        replacement = Agent({"name": "requester", "key_lookup_method": lookup})
        replacement.register_memory([])
        replacement.batch_exists([{"key": b"destruction"}])
        self.assertTrue(entered.wait(3))
        resumer = threading.Timer(0.02, proceed.set)
        resumer.start()
        try:
            del replacement
        finally:
            resumer.join(6)

    def test_peer_hints_without_provider(self) -> None:
        agent = self.agent("requester")
        requester: Endpoint = {"transfer": agent.info()["transfer"]}
        remote, endpoint = self.remote(
            "python", "owner", peers={"requester": requester}
        )
        agent.add_peer("owner", endpoint)
        second, second_endpoint = self.remote(
            "native", "second", peers={"requester": requester}
        )
        self.addCleanup(self.stop_remote, second)
        agent.add_peer("second", second_endpoint)
        self.wait_state(agent, "owner", "connected")
        self.wait_state(agent, "second", "connected")
        objects: list[ObjectDescriptor] = [
            {"key": b"unhinted"},
            {"key": b"self", "location_hints": ["requester"]},
            {"key": b"peer", "location_hints": ["owner"]},
            {"key": b"both", "location_hints": ["second", "owner"]},
        ]
        # The owner answers over P2P; its dummy LocalG3 is empty.
        result = completed(agent, agent.batch_exists(objects))
        self.assertEqual(result["status"], "NOT_FOUND")
        self.assertTrue(
            all(
                item == {"status": "NOT_FOUND", "owner": None}
                for _, item in result["objects"]
            )
        )
        # Unknown or unreachable hinted peers cannot confirm absence.
        for hints in (["ghost"], ["ghost", "owner"]):
            with self.subTest(hints=hints):
                result = completed(
                    agent, agent.batch_exists([{"key": b"k", "location_hints": hints}])
                )
                self.assertEqual(result["status"], "ERROR")
        self.stop_remote(remote)
        # Nothing is probed while idle: the request to the dead peer finds out.
        result = completed(agent, agent.batch_exists(objects))
        self.assertEqual(
            [item["status"] for _, item in result["objects"]],
            ["NOT_FOUND", "NOT_FOUND", "ERROR", "ERROR"],
        )
        self.wait_state(agent, "owner", "failed")
