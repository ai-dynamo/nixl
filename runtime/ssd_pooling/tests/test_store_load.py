# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Store values from caller memory to a disk and load them back (NIXL builds)."""

import ctypes
import os
import tempfile
import unittest
from time import monotonic, sleep
from typing import Literal

from isolated import isolated_only

from nixl.ssd_pooling import (
    Agent,
    AgentConfig,
    Endpoint,
    ObjectDescriptor,
    TransferHandle,
    TransferStatus,
)

BLOCK = 4096
SENTINEL = 0xA5
# Unaligned values of different sizes, stored from one buffer and loaded into another.
VALUES = [(b"alpha", 3, 100), (b"beta", 200, 4096), (b"gamma", 2 * BLOCK + 5, 6000)]


def wait_terminal(agent: Agent, handle: TransferHandle) -> TransferStatus:
    deadline = monotonic() + 10
    status = agent.poll(handle)
    while status == "IN_PROG" and monotonic() < deadline:
        sleep(0.001)
        status = agent.poll(handle)
    return status


@isolated_only
class StoreLoadTest(unittest.TestCase):
    # With "uring" the Agent fails to start where io_uring_setup is not permitted (for
    # example by a container seccomp profile); that is a test failure, not a skip.
    io_backend: Literal["aio", "uring"] = "aio"
    disk_poll_interval_us = 20
    execute_threads = 0

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.disk = os.path.join(directory.name, "disk.bin")

    def agent(self, create: bool) -> Agent:
        config: AgentConfig = {
            "name": "py-store",
            "staging_slot_bytes": 2 * BLOCK,
            "io_backend": self.io_backend,
            "disk_poll_interval_us": self.disk_poll_interval_us,
            "execute_threads": self.execute_threads,
            "disks": [
                {
                    "path": self.disk,
                    "create": create,
                    "capacity_bytes": 1 << 20,
                    "unit_bytes": BLOCK,
                }
            ],
        }
        return Agent(config)

    def run_batch(self, agent: Agent, handle: TransferHandle) -> None:
        self.assertEqual(wait_terminal(agent, handle), "SUCCESS")
        result = agent.get_results(handle)
        for _, entry in result["objects"]:
            self.assertEqual(entry, {"status": "SUCCESS", "owner": "py-store"})
        agent.release(handle)

    def test_stored_values_load_back(self) -> None:
        # Memory outlives the Agents, which keep it registered until close().
        source = ctypes.create_string_buffer(4 * BLOCK)
        target = ctypes.create_string_buffer(bytes([SENTINEL]) * (4 * BLOCK))
        source_address = ctypes.addressof(source)
        target_address = ctypes.addressof(target)
        payloads = {key: os.urandom(length) for key, _, length in VALUES}
        for key, offset, length in VALUES:
            ctypes.memmove(source_address + offset, payloads[key], length)

        agent = self.agent(create=True)
        agent.register_memory(
            [(source_address, len(source), 0), (target_address, len(target), 0)]
        )
        stores: list[ObjectDescriptor] = [
            {"key": key, "buffer": (source_address + offset, length, 0)}
            for key, offset, length in VALUES
        ]
        self.run_batch(agent, agent.batch_store(stores))
        loads: list[ObjectDescriptor] = [
            {"key": key, "buffer": (target_address + offset, length, 0)}
            for key, offset, length in VALUES
        ]
        self.run_batch(agent, agent.batch_load(loads))
        for key, offset, length in VALUES:
            with self.subTest(key=key):
                self.assertEqual(target.raw[offset : offset + length], payloads[key])
                # Buffered I/O writes exactly the value.
                self.assertEqual(target.raw[offset + length], SENTINEL)
        agent.close()

        # The values persist: a new Agent on the same disk loads them again.
        ctypes.memset(target_address, SENTINEL, len(target))
        agent = self.agent(create=False)
        agent.register_memory([(target_address, len(target), 0)])
        key, _, length = VALUES[2]
        self.run_batch(
            agent,
            agent.batch_load([{"key": key, "buffer": (target_address, length, 0)}]),
        )
        self.assertEqual(target.raw[:length], payloads[key])
        agent.close()


@isolated_only
class RemoteStoreTest(unittest.TestCase):
    """Two Agents: the requester has no disk and stores on the owner's by location hint."""

    def test_store_with_hint_lands_on_the_owner(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        source = ctypes.create_string_buffer(4 * BLOCK)
        target = ctypes.create_string_buffer(bytes([SENTINEL]) * (4 * BLOCK))
        source_address = ctypes.addressof(source)
        target_address = ctypes.addressof(target)
        payloads = {key: os.urandom(length) for key, _, length in VALUES}
        for key, offset, length in VALUES:
            ctypes.memmove(source_address + offset, payloads[key], length)
        owner = Agent(
            {
                "name": "py-owner",
                "staging_slot_bytes": 2 * BLOCK,
                "store_timeout_ms": 60000,
                "disks": [
                    {
                        "path": os.path.join(directory.name, "owner.bin"),
                        "create": True,
                        "capacity_bytes": 1 << 20,
                        "unit_bytes": BLOCK,
                    }
                ],
            }
        )
        requester = Agent({"name": "py-requester", "staging_slot_bytes": 2 * BLOCK})
        owner.register_memory([])
        requester.register_memory(
            [(source_address, len(source), 0), (target_address, len(target), 0)]
        )
        for agent, peer_name, peer in (
            (requester, "py-owner", owner.info()),
            (owner, "py-requester", requester.info()),
        ):
            endpoint: Endpoint = {"transfer": peer["transfer"]}
            agent.add_peer(peer_name, endpoint)
        deadline = monotonic() + 10
        while requester.get_peers()["py-owner"]["state"] != "connected":
            self.assertLess(monotonic(), deadline)
            sleep(0.005)

        stores: list[ObjectDescriptor] = [
            {
                "key": key,
                "buffer": (source_address + offset, length, 0),
                "location_hints": ["py-owner", "py-requester"],
            }
            for key, offset, length in VALUES
        ]
        handle = requester.batch_store(stores)
        self.assertEqual(wait_terminal(requester, handle), "SUCCESS")
        for _, entry in requester.get_results(handle)["objects"]:
            self.assertEqual(entry, {"status": "SUCCESS", "owner": "py-owner"})
        requester.release(handle)

        loads: list[ObjectDescriptor] = [
            {
                "key": key,
                "buffer": (target_address + offset, length, 0),
                "location_hints": ["py-owner"],
            }
            for key, offset, length in VALUES
        ]
        handle = requester.batch_load(loads)
        self.assertEqual(wait_terminal(requester, handle), "SUCCESS")
        requester.release(handle)
        for key, offset, length in VALUES:
            with self.subTest(key=key):
                self.assertEqual(target.raw[offset : offset + length], payloads[key])
        requester.close()
        owner.close()


class ExecutionThreadsStoreLoadTest(StoreLoadTest):
    """Store/load, registration lifetime and reopen through four private payload queues."""

    execute_threads = 4


class UringStoreLoadTest(StoreLoadTest):
    """The same tests with disk I/O through io_uring."""

    io_backend = "uring"


class SpinStoreLoadTest(StoreLoadTest):
    """The same tests re-polling disk I/O on every event loop turn."""

    disk_poll_interval_us = 0


if __name__ == "__main__":
    unittest.main()
