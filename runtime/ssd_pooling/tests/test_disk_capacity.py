# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent.disk_capacity: local and remote disks, unreachable peers, no metadata provider."""

import ctypes
import os
import tempfile
import unittest
from time import monotonic, sleep

from isolated import isolated_only

from nixl.ssd_pooling import (
    Agent,
    DiskCapacity,
    ObjectDescriptor,
    PeerDisks,
    TransferHandle,
    TransferStatus,
)

BLOCK = 4096
CAPACITY = 1 << 20


def wait_terminal(agent: Agent, handle: TransferHandle) -> TransferStatus:
    deadline = monotonic() + 10
    status = agent.poll(handle)
    while status == "IN_PROG" and monotonic() < deadline:
        sleep(0.001)
        status = agent.poll(handle)
    return status


def reachable(entry: object) -> PeerDisks:
    assert isinstance(entry, dict) and entry["reachable"] is True, entry
    return entry  # type: ignore[return-value]


def check_disk(case: unittest.TestCase, disk: DiskCapacity) -> None:
    case.assertEqual(disk["status"], "ok")
    case.assertEqual(disk["unit_bytes"], BLOCK)
    case.assertGreater(disk["capacity_bytes"], 0)
    case.assertLessEqual(disk["capacity_bytes"], CAPACITY)
    for field in ("capacity_bytes", "used_bytes", "reserved_bytes", "free_bytes"):
        case.assertEqual(disk[field] % BLOCK, 0, field)
    case.assertEqual(
        disk["used_bytes"] + disk["reserved_bytes"] + disk["free_bytes"],
        disk["capacity_bytes"],
    )
    case.assertEqual(disk["pending_reclaim_bytes"], 0)
    case.assertEqual(len(disk["disk_uuid"]), 36)


class DiskCapacityTest(unittest.TestCase):
    def test_agent_without_disks_or_peers_reports_itself(self) -> None:
        agent = Agent({"name": "py-capacity-alone"})
        self.addCleanup(agent.close)
        agent.register_memory([])
        result = agent.disk_capacity()
        self.assertEqual(list(result), ["py-capacity-alone"])
        own = reachable(result["py-capacity-alone"])
        self.assertEqual(own["agent"], "py-capacity-alone")
        self.assertEqual(own["incarnation"], agent.info()["incarnation"])
        self.assertEqual(own["disks"], [])
        self.assertEqual(own["age_ms"], 0)
        self.assertEqual(agent.disk_capacity([]), {})
        self.assertEqual(
            agent.disk_capacity(["nobody"], timeout_ms=10),
            {"nobody": {"reachable": False, "reason": "unknown peer"}},
        )
        with self.assertRaises(OverflowError):
            agent.disk_capacity(timeout_ms=-1)
        agent.close()
        with self.assertRaises(RuntimeError):
            agent.disk_capacity()


@isolated_only
class RemoteDiskCapacityTest(unittest.TestCase):
    """The owner has a disk, the requester has none; no metadata provider."""

    def test_remote_numbers_follow_stores(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        source = ctypes.create_string_buffer(4 * BLOCK)
        source_address = ctypes.addressof(source)
        owner = Agent(
            {
                "name": "py-cap-owner",
                "staging_slot_bytes": 2 * BLOCK,
                "disks": [
                    {
                        "path": os.path.join(directory.name, "owner.bin"),
                        "create": True,
                        "capacity_bytes": CAPACITY,
                        "unit_bytes": BLOCK,
                    }
                ],
            }
        )
        requester = Agent({"name": "py-cap-requester", "staging_slot_bytes": 2 * BLOCK})
        owner.register_memory([])
        requester.register_memory([(source_address, len(source), 0)])
        for agent, name, other in (
            (requester, "py-cap-owner", owner),
            (owner, "py-cap-requester", requester),
        ):
            agent.add_peer(name, {"transfer": other.info()["transfer"]})
        deadline = monotonic() + 10
        while requester.get_peers()["py-cap-owner"]["state"] != "connected":
            self.assertLess(monotonic(), deadline)
            sleep(0.005)

        before = reachable(requester.disk_capacity()["py-cap-owner"])
        self.assertEqual(before["incarnation"], owner.info()["incarnation"])
        self.assertGreater(before["received_at_ms"], 0)
        self.assertEqual(len(before["disks"]), 1)
        disk = before["disks"][0]
        check_disk(self, disk)
        self.assertEqual(disk["used_bytes"], 0)
        self.assertEqual(disk["live_records"], 0)

        stores: list[ObjectDescriptor] = [
            {
                "key": key,
                "buffer": (source_address, length, 0),
                "location_hints": ["py-cap-owner"],
            }
            for key, length in ((b"one", 100), (b"two", BLOCK), (b"three", BLOCK + 1))
        ]
        handle = requester.batch_store(stores)
        self.assertEqual(wait_terminal(requester, handle), "SUCCESS")
        requester.release(handle)

        after = reachable(requester.disk_capacity(["py-cap-owner"])["py-cap-owner"])
        disk = after["disks"][0]
        check_disk(self, disk)
        self.assertEqual(disk["used_bytes"], 4 * BLOCK)  # 1 + 1 + 2 extents
        self.assertEqual(disk["live_records"], 3)
        self.assertEqual(disk["disk_uuid"], before["disks"][0]["disk_uuid"])
        # The owner answers for itself the same way, without a request.
        own = reachable(owner.disk_capacity()["py-cap-owner"])
        self.assertEqual(own["disks"], after["disks"])

        # A peer that is not asked for is not in the result; a closed one is unreachable.
        owner.close()
        gone = requester.disk_capacity(["py-cap-owner"], timeout_ms=1500)
        entry = gone["py-cap-owner"]
        self.assertFalse(entry["reachable"])
        self.assertTrue(entry["reason"])  # type: ignore[typeddict-item]
        requester.close()


if __name__ == "__main__":
    unittest.main()
