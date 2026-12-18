# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Key-change callbacks and startup key replay of Python Agents with disks (NIXL builds)."""

import ctypes
import os
import tempfile
import threading
import unittest
from collections.abc import Callable
from time import monotonic, sleep

from isolated import isolated_only

from nixl.ssd_pooling import (
    Agent,
    AgentConfig,
    BatchResult,
    KeyChangeCallback,
    KeyChangeEvent,
    ObjectDescriptor,
)

BLOCK = 4096


def wait_for(condition: Callable[[], bool], seconds: float = 10.0) -> bool:
    deadline = monotonic() + seconds
    while not condition() and monotonic() < deadline:
        sleep(0.002)
    return bool(condition())


class Recorder:
    """A thread-safe key-change callback."""

    def __init__(self) -> None:
        self.batches: list[list[KeyChangeEvent]] = []
        self.lock = threading.Lock()

    def __call__(self, batch: list[KeyChangeEvent]) -> None:
        with self.lock:
            self.batches.append(batch)

    def events(self) -> list[KeyChangeEvent]:
        with self.lock:
            return [event for batch in self.batches for event in batch]


@isolated_only
class KeyChangeTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.disk = os.path.join(directory.name, "disk.bin")
        self.source = ctypes.create_string_buffer(4 * BLOCK)
        self.address = ctypes.addressof(self.source)

    def agent(
        self,
        create: bool,
        key_change_callback: KeyChangeCallback | None = None,
        replay_existing_keys: bool = False,
        capacity_bytes: int = 1 << 20,
    ) -> Agent:
        config: AgentConfig = {
            "name": "py-events",
            "staging_slot_bytes": 2 * BLOCK,
            "numa_node": 0,
            "disks": [
                {
                    "path": self.disk,
                    "create": create,
                    "capacity_bytes": capacity_bytes,
                    "unit_bytes": BLOCK,
                }
            ],
        }
        if key_change_callback is not None:
            config["key_change_callback"] = key_change_callback
        if replay_existing_keys:
            config["replay_existing_keys"] = True
        return Agent(config)

    def store(self, agent: Agent, *keys: bytes) -> None:
        objects: list[ObjectDescriptor] = [
            {"key": key, "buffer": (self.address + index * BLOCK, 100, 0)}
            for index, key in enumerate(keys)
        ]
        handle = agent.batch_store(objects)
        self.assertTrue(wait_for(lambda: agent.poll(handle) != "IN_PROG"))
        self.assertEqual(agent.poll(handle), "SUCCESS")
        agent.release(handle)

    def admitted(self, agent: Agent, key: bytes) -> bool:
        """Whether an exists batch is accepted (no replay running) and completes."""
        try:
            handle = agent.batch_exists([{"key": key}])
        except RuntimeError:
            return False
        self.assertTrue(wait_for(lambda: agent.poll(handle) != "IN_PROG"))
        agent.release(handle)
        return True

    def test_stores_are_reported_once_in_order(self) -> None:
        recorder = Recorder()
        agent = self.agent(True, key_change_callback=recorder)
        agent.register_memory([(self.address, len(self.source), 0)])
        self.store(agent, b"one", b"two")
        self.store(agent, b"one")  # Unchanged existing value: no event.
        self.store(agent, b"three")
        self.assertTrue(wait_for(lambda: len(recorder.events()) >= 3))
        events = recorder.events()
        self.assertEqual([event["key"] for event in events], [b"one", b"two", b"three"])
        self.assertEqual([event["sequence"] for event in events], [1, 2, 3])
        for event in events:
            self.assertEqual(event["kind"], "STORED")
            self.assertEqual(event["namespace"], "")
            self.assertEqual(event["owner"], "py-events")
            self.assertEqual(event["numa_node"], 0)
        self.assertTrue(all(batch for batch in recorder.batches))
        agent.close()

    def delete(self, agent: Agent, *keys: bytes) -> BatchResult:
        handle = agent.batch_delete([{"key": key} for key in keys])
        self.assertTrue(wait_for(lambda: agent.poll(handle) != "IN_PROG"))
        result = agent.get_results(handle)
        agent.release(handle)
        return result

    def test_delete_is_reported_removed_in_order(self) -> None:
        recorder = Recorder()
        agent = self.agent(True, key_change_callback=recorder)
        agent.register_memory([(self.address, len(self.source), 0)])
        self.store(agent, b"one", b"two")
        result = self.delete(agent, b"one", b"missing")
        self.assertEqual(
            [item["status"] for _, item in result["objects"]], ["SUCCESS", "NOT_FOUND"]
        )
        # The key is gone for this Agent at once; a repeated delete finds nothing.
        handle = agent.batch_exists([{"key": b"one"}, {"key": b"two"}])
        self.assertTrue(wait_for(lambda: agent.poll(handle) != "IN_PROG"))
        found = [item["status"] for _, item in agent.get_results(handle)["objects"]]
        agent.release(handle)
        self.assertEqual(found, ["NOT_FOUND", "SUCCESS"])
        self.assertEqual(self.delete(agent, b"one")["status"], "NOT_FOUND")
        # A deleted key is stored again with its one value and reported again.
        self.store(agent, b"one")
        self.assertTrue(wait_for(lambda: len(recorder.events()) >= 4))
        events = recorder.events()
        self.assertEqual(
            [(event["kind"], event["key"]) for event in events],
            [
                ("STORED", b"one"),
                ("STORED", b"two"),
                ("REMOVED", b"one"),
                ("STORED", b"one"),
            ],
        )
        self.assertEqual([event["sequence"] for event in events], [1, 2, 3, 4])
        agent.close()

    def test_failing_callback_is_counted_and_later_batches_arrive(self) -> None:
        calls: list[int] = []

        def callback(batch: list[KeyChangeEvent]) -> None:
            calls.append(len(batch))
            if len(calls) == 1:
                raise RuntimeError("callback failure")

        agent = self.agent(True, key_change_callback=callback)
        agent.register_memory([(self.address, len(self.source), 0)])
        self.store(agent, b"first")
        self.assertTrue(wait_for(lambda: len(calls) == 1))
        self.store(agent, b"second")  # The store itself is unaffected.
        self.assertTrue(wait_for(lambda: len(calls) == 2))
        self.assertEqual(agent.stats()["key_change_callback_errors"], 1)
        agent.close()

    def test_blocked_callback_does_not_block_stores(self) -> None:
        entered = threading.Event()
        release = threading.Event()
        returned = threading.Event()  # Set when the first callback call finished.
        self.addCleanup(release.set)  # Never leave the worker blocked.
        batches: list[list[bytes]] = []

        def callback(batch: list[KeyChangeEvent]) -> None:
            batches.append([event["key"] for event in batch])
            entered.set()
            # Event.wait releases the GIL, so the test thread keeps running.
            release.wait(30)
            returned.set()

        agent = self.agent(True, key_change_callback=callback)
        agent.register_memory([(self.address, len(self.source), 0)])
        self.store(agent, b"first")
        self.assertTrue(entered.wait(10))  # The worker is now stuck in the callback.

        # Both stores run while the worker is inside the callback and complete anyway.
        self.assertFalse(returned.is_set())
        self.store(agent, b"second")
        self.store(agent, b"third")
        self.assertFalse(returned.is_set())  # Still inside the callback afterwards.
        self.assertEqual(batches, [[b"first"]])

        release.set()
        self.assertTrue(wait_for(lambda: len([k for b in batches for k in b]) == 3))
        self.assertGreaterEqual(len(batches), 2)  # A second callback invocation.
        self.assertEqual(batches[0], [b"first"])
        self.assertEqual([k for b in batches[1:] for k in b], [b"second", b"third"])
        self.assertEqual(agent.stats()["key_change_callback_errors"], 0)
        agent.close()

    def test_replay_reports_many_keys(self) -> None:
        count = 1025  # More than a few callback batches and store batches of 128 keys.
        capacity = 8 << 20  # One 4096-byte unit per key.
        keys = [b"key-%04d" % index for index in range(count)]
        first = self.agent(True, capacity_bytes=capacity)
        first.register_memory([(self.address, len(self.source), 0)])
        for begin in range(0, count, 128):
            # Store sources may overlap, so all keys can share one buffer.
            objects: list[ObjectDescriptor] = [
                {"key": key, "buffer": (self.address, 100, 0)}
                for key in keys[begin : begin + 128]
            ]
            handle = first.batch_store(objects)
            self.assertTrue(wait_for(lambda: first.poll(handle) != "IN_PROG"))
            self.assertEqual(first.poll(handle), "SUCCESS")
            first.release(handle)
        first.close()

        recorder = Recorder()
        agent = self.agent(
            False,
            key_change_callback=recorder,
            replay_existing_keys=True,
            capacity_bytes=capacity,
        )
        self.assertTrue(wait_for(lambda: len(recorder.events()) >= count, 30))
        sleep(0.1)  # Surplus or duplicate events would arrive about now.
        events = recorder.events()
        self.assertEqual(len(events), count)
        self.assertEqual(sorted(event["key"] for event in events), keys)
        self.assertEqual(
            [event["sequence"] for event in events], list(range(1, count + 1))
        )
        self.assertTrue(all(event["kind"] == "STORED" for event in events))
        self.assertTrue(all(event["owner"] == "py-events" for event in events))
        self.assertGreater(len(recorder.batches), 1)  # Delivered in several batches.
        self.assertTrue(all(batch for batch in recorder.batches))
        self.assertTrue(wait_for(lambda: self.admitted(agent, b"key-0000")))
        agent.close()

    def test_replay_reports_recovered_keys_and_reopens_operations(self) -> None:
        first = self.agent(True)
        first.register_memory([(self.address, len(self.source), 0)])
        self.store(first, b"alpha", b"beta")
        first.close()

        release = threading.Event()
        recorder = Recorder()

        def callback(batch: list[KeyChangeEvent]) -> None:
            release.wait(10)
            recorder(batch)

        agent = self.agent(
            False, key_change_callback=callback, replay_existing_keys=True
        )
        # Replay is held up by the callback: operations are refused meanwhile.
        with self.assertRaises(RuntimeError):
            agent.batch_exists([{"key": b"alpha"}])
        release.set()
        self.assertTrue(wait_for(lambda: len(recorder.events()) == 2))
        events = recorder.events()
        self.assertEqual(sorted(event["key"] for event in events), [b"alpha", b"beta"])
        self.assertEqual([event["sequence"] for event in events], [1, 2])
        self.assertTrue(all(event["kind"] == "STORED" for event in events))

        self.assertTrue(wait_for(lambda: self.admitted(agent, b"alpha")))
        agent.close()

    def test_no_replay_by_default(self) -> None:
        first = self.agent(True)
        first.register_memory([(self.address, len(self.source), 0)])
        self.store(first, b"alpha")
        first.close()
        recorder = Recorder()
        agent = self.agent(False, key_change_callback=recorder)
        agent.register_memory([(self.address, len(self.source), 0)])
        self.store(agent, b"gamma")
        self.assertTrue(wait_for(lambda: len(recorder.events()) >= 1))
        self.assertEqual([event["key"] for event in recorder.events()], [b"gamma"])
        agent.close()

    def test_configuration_errors(self) -> None:
        with self.assertRaises(ValueError):
            Agent({"name": "x", "replay_existing_keys": True})
        with self.assertRaises(ValueError):
            Agent(
                {
                    "name": "x",
                    "replay_existing_keys": True,
                    "key_lookup_method": lambda identities: {},
                }
            )
        with self.assertRaises(TypeError):
            Agent({"name": "x", "key_change_callback": "not callable"})  # type: ignore[typeddict-item]
        with self.assertRaises(TypeError):
            Agent({"name": "x", "replay_existing_keys": 1})  # type: ignore[typeddict-item]

    def test_diskless_replay_opens_immediately(self) -> None:
        recorder = Recorder()
        agent = Agent(
            {
                "name": "diskless",
                "key_change_callback": recorder,
                "replay_existing_keys": True,
            }
        )

        self.assertTrue(wait_for(lambda: self.admitted(agent, b"x")))
        self.assertEqual(recorder.events(), [])
        agent.close()


if __name__ == "__main__":
    unittest.main()
