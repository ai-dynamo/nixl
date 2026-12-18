# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Delete across processes: owners with disks and ETCD, a diskless requester in the test process."""

from __future__ import annotations

import json
import os
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import test_etcd
import test_tcpstore
from peer_fixture import PeerProcessTestCase

from nixl.ssd_pooling import Agent, BatchResult, ObjectDescriptor, TransferHandle


class Owner:
    """An owner process: commands in, answers out."""

    def __init__(self, test: "DeleteHelpers", name: str) -> None:
        self.name = name
        self.test = test
        directory = tempfile.TemporaryDirectory()
        test.addCleanup(directory.cleanup)
        config = {
            "name": name,
            "peer_discovery_method": test.provider,
            "key_lookup_method": test.provider,
            "disks": [
                {
                    "path": os.path.join(directory.name, "disk.bin"),
                    "create": True,
                    "capacity_bytes": 1 << 20,
                    "unit_bytes": 4096,
                }
            ],
        }
        self.process, _ = test.spawn_remote(
            [
                sys.executable,
                str(Path(__file__).with_name("delete_worker.py")),
                json.dumps(config),
            ]
        )

    def ask(self, **command: Any) -> dict[str, Any]:
        process = self.process
        assert process.stdin is not None
        process.stdin.write(json.dumps(command) + "\n")
        process.stdin.flush()
        return self.test.read_remote(process)

    def store(self, key: str) -> None:
        # The value is a function of the key: keys are stable identifiers of their content.
        answer = self.ask(cmd="store", key=key, value="value-of-" + key)
        self.test.assertEqual(answer["status"], "SUCCESS", answer)

    def exists(self, *keys: str, hints: list[str] | None = None) -> dict[str, Any]:
        return self.ask(cmd="exists", keys=list(keys), hints=hints or [])

    def delete(self, *keys: str, hints: list[str] | None = None) -> dict[str, Any]:
        return self.ask(cmd="delete", keys=list(keys), hints=hints or [])

    def wait_peer(self, peer: str) -> None:
        self.ask(cmd="wait_peer", peer=peer)

    def events(self) -> list[list[Any]]:
        events: list[list[Any]] = self.ask(cmd="events")["events"]
        return events


def completed(agent: Agent, handle: TransferHandle) -> BatchResult:
    deadline = time.monotonic() + 30
    while agent.poll(handle) == "IN_PROG":
        if time.monotonic() >= deadline:
            raise TimeoutError("batch did not complete")
        time.sleep(0.001)
    result = agent.get_results(handle)
    agent.release(handle)
    return result


class DeleteHelpers(PeerProcessTestCase):
    """Helpers for delete tests against any metadata provider."""

    provider: Any  # EtcdEndpoint or TcpStoreEndpoint (typed differently by the bases)

    def requester(self) -> Agent:
        agent = Agent(
            {
                "name": "requester",
                "peer_discovery_method": self.provider,
                "key_lookup_method": self.provider,
            }
        )
        self.addCleanup(agent.close)
        agent.register_memory([])
        return agent

    def wait_connected(self, agent: Agent, *owners: str) -> None:
        for owner in owners:
            deadline = time.monotonic() + 10
            while (peer := agent.get_peers().get(owner)) is None or peer[
                "state"
            ] != "connected":
                self.assertLess(time.monotonic(), deadline, f"{owner} not connected")
                time.sleep(0.01)

    def statuses(self, result: BatchResult) -> list[str]:
        return [item["status"] for _, item in result["objects"]]

    def delete(
        self, agent: Agent, *keys: str, hints: list[str] | None = None
    ) -> BatchResult:
        objects: list[ObjectDescriptor] = [
            {"key": k.encode(), "location_hints": hints or []} for k in keys
        ]
        return completed(agent, agent.batch_delete(objects))

    def present(self, agent: Agent, key: str) -> str:
        return completed(agent, agent.batch_exists([{"key": key.encode()}]))["status"]

    def wait_absent(self, agent: Agent, key: str) -> None:
        # The metadata drops the owner before the owner acknowledges.
        self.assertEqual(self.present(agent, key), "NOT_FOUND")


class DeleteTest(DeleteHelpers, test_etcd.EtcdServerTestCase):
    """ETCD."""

    def test_delete_from_a_requester_reaches_the_owner(self) -> None:
        a = Owner(self, "owner-a")
        agent = self.requester()
        a.store("k1")
        a.store("keep")
        self.wait_connected(agent, "owner-a")
        self.assertEqual(self.present(agent, "k1"), "SUCCESS")
        result = self.delete(agent, "k1", "never-stored")
        self.assertEqual(self.statuses(result), ["SUCCESS", "NOT_FOUND"])
        self.assertEqual(result["status"], "NOT_FOUND")  # Folded like exists.
        self.assertTrue(all(item["owner"] is None for _, item in result["objects"]))
        # The owner stopped serving the key and the metadata dropped it before the answer.
        self.wait_absent(agent, "k1")
        self.assertEqual(a.exists("k1")["statuses"], ["NOT_FOUND"])
        self.assertEqual(self.present(agent, "keep"), "SUCCESS")
        # A repeated delete finds nothing.
        self.assertEqual(self.statuses(self.delete(agent, "k1")), ["NOT_FOUND"])
        # The owner reported both changes, in order, to its callback.
        events = [e[:2] for e in a.events()]
        self.assertEqual(
            events, [["STORED", "k1"], ["STORED", "keep"], ["REMOVED", "k1"]]
        )
        self.assertEqual([e[2] for e in a.events()], [1, 2, 3])
        # The key can be stored again (with its one value).
        a.store("k1")
        self.assertEqual(self.present(agent, "k1"), "SUCCESS")

    def test_every_owner_in_the_metadata_deletes_its_copy(self) -> None:
        a, b = Owner(self, "owner-a"), Owner(self, "owner-b")
        agent = self.requester()
        a.store("shared")
        b.store("shared")
        a.store("only-a")
        self.wait_connected(agent, "owner-a", "owner-b")
        self.assertEqual(
            self.statuses(self.delete(agent, "shared", "only-a")),
            ["SUCCESS", "SUCCESS"],
        )
        self.wait_absent(agent, "shared")
        self.wait_absent(agent, "only-a")
        for owner in (a, b):
            self.assertEqual(owner.exists("shared")["statuses"], ["NOT_FOUND"])
        self.assertIn(["REMOVED", "shared"], [e[:2] for e in a.events()])
        self.assertIn(["REMOVED", "shared"], [e[:2] for e in b.events()])
        self.assertNotIn(["REMOVED", "only-a"], [e[:2] for e in b.events()])

    def test_an_owner_deletes_through_the_metadata_from_its_own_agent(self) -> None:
        a, b = Owner(self, "owner-a"), Owner(self, "owner-b")
        a.store("shared")
        b.store("shared")
        agent = self.requester()
        self.wait_connected(agent, "owner-a", "owner-b")
        a.wait_peer("owner-b")
        # A's agent deletes its own copy directly and B's over the peer channel.
        self.assertEqual(a.delete("shared")["statuses"], ["SUCCESS"])
        self.assertEqual(
            b.exists("shared", hints=["owner-b"])["statuses"], ["NOT_FOUND"]
        )
        self.wait_absent(agent, "shared")

    def test_hints_name_the_owners_and_skip_the_metadata(self) -> None:
        a, b = Owner(self, "owner-a"), Owner(self, "owner-b")
        agent = self.requester()
        a.store("shared")
        b.store("shared")
        self.wait_connected(agent, "owner-a", "owner-b")
        self.assertEqual(
            self.statuses(self.delete(agent, "shared", hints=["owner-a"])), ["SUCCESS"]
        )
        # B still holds the key and still serves it.
        self.assertEqual(self.present(agent, "shared"), "SUCCESS")
        self.assertEqual(b.exists("shared", hints=["owner-b"])["statuses"], ["SUCCESS"])
        self.assertEqual(
            a.exists("shared", hints=["owner-a"])["statuses"], ["NOT_FOUND"]
        )
        # A hinted owner that does not hold the key answers NOT_FOUND.
        self.assertEqual(
            self.statuses(self.delete(agent, "shared", hints=["owner-a"])),
            ["NOT_FOUND"],
        )
        # An unknown hinted owner cannot be asked: ERROR.
        self.assertEqual(
            self.statuses(self.delete(agent, "shared", hints=["ghost"])), ["ERROR"]
        )
        self.assertEqual(
            self.statuses(self.delete(agent, "shared", hints=["owner-a", "owner-b"])),
            ["SUCCESS"],
        )
        self.wait_absent(agent, "shared")

    def test_an_unreachable_owner_makes_the_delete_an_error(self) -> None:
        a, b = Owner(self, "owner-a"), Owner(self, "owner-b")
        agent = self.requester()
        a.store("shared")
        b.store("shared")
        self.wait_connected(agent, "owner-a", "owner-b")
        b.process.send_signal(signal.SIGKILL)
        b.process.wait(timeout=10)
        result = self.delete(agent, "shared", hints=["owner-a", "owner-b"])
        self.assertEqual(self.statuses(result), ["ERROR"])
        self.assertEqual(result["status"], "ERROR")
        # A's copy is gone all the same; repeating the delete tells the same about B.
        self.assertEqual(
            a.exists("shared", hints=["owner-a"])["statuses"], ["NOT_FOUND"]
        )

    def test_metadata_failure_is_an_error_and_empty_batches_succeed(self) -> None:
        a = Owner(self, "owner-a")
        agent = self.requester()
        a.store("k")
        self.wait_connected(agent, "owner-a")
        self.assertEqual(completed(agent, agent.batch_delete([]))["status"], "SUCCESS")
        self.stop_etcd()
        # Without hints the owners cannot be determined.
        self.assertEqual(self.statuses(self.delete(agent, "k")), ["ERROR"])
        # With a hint no lookup is needed, but the owner cannot update the metadata: the key
        # stops being served and the delete is an ERROR, since the metadata may still name it.
        self.assertEqual(
            self.statuses(self.delete(agent, "k", hints=["owner-a"])), ["ERROR"]
        )
        self.assertEqual(a.exists("k", hints=["owner-a"])["statuses"], ["NOT_FOUND"])

    def test_invalid_batches_are_rejected_like_other_batches(self) -> None:
        agent = self.requester()
        with self.assertRaises(ValueError):
            agent.batch_delete([{"key": b"a"}, {"key": b"a"}])
        with self.assertRaises(ValueError):
            agent.batch_delete([{"key": b""}])
        with self.assertRaises(ValueError):
            agent.batch_delete([{"key": b"a", "namespace": "bad ns!"}])
        agent.close()
        with self.assertRaises(RuntimeError):
            agent.batch_delete([{"key": b"a"}])


class TcpStoreDeleteTest(DeleteHelpers):
    """The same delete against a TCPStore: REMOVED empties the record, STORED refills it.

    Needs a TCPStore server: run through tests/with_tcpstore.py.
    """

    def setUp(self) -> None:
        if "NIXL_SSD_POOLING_TCPSTORE_PORT" not in os.environ:
            if not os.environ.get("NIXL_SSD_POOLING_ISOLATED_TESTS"):
                self.skipTest("needs a TCPStore server: run via with_tcpstore.py")
            self.fail("run through tests/with_tcpstore.py")
        self.provider = test_tcpstore.provider()

    def test_delete_through_the_tcpstore_metadata(self) -> None:
        a, b = Owner(self, "owner-a"), Owner(self, "owner-b")
        agent = self.requester()
        a.store("shared")
        b.store("shared")
        a.store("only-a")
        self.wait_connected(agent, "owner-a", "owner-b")
        self.assertEqual(self.present(agent, "shared"), "SUCCESS")
        # No hints: the owners come from the TCPStore records; each removes its own disk.
        result = self.delete(agent, "shared", "only-a")
        self.assertEqual(self.statuses(result), ["SUCCESS", "SUCCESS"])
        self.wait_absent(agent, "shared")
        self.wait_absent(agent, "only-a")
        for owner in (a, b):
            self.assertEqual(
                owner.exists("shared", hints=[owner.name])["statuses"], ["NOT_FOUND"]
            )
        self.assertIn(["REMOVED", "shared"], [e[:2] for e in a.events()])
        self.assertIn(["REMOVED", "shared"], [e[:2] for e in b.events()])
        # The emptied record is found empty (not an owner); a repeated delete finds nothing.
        self.assertEqual(self.statuses(self.delete(agent, "shared")), ["NOT_FOUND"])
        # One owner stores the key again: the record is refilled with that owner only.
        a.store("shared")
        self.assertEqual(self.present(agent, "shared"), "SUCCESS")
        self.assertEqual(self.statuses(self.delete(agent, "shared")), ["SUCCESS"])
        self.wait_absent(agent, "shared")
