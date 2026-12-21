# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Actual G3 allocation outcomes through the public Python API."""

import ctypes
import os
import tempfile
import time
import unittest

from isolated import isolated_only

from nixl.ssd_pooling import Agent, BatchResult, TransferHandle


@isolated_only
class FragmentationTest(unittest.TestCase):
    def test_fragmented_and_full_disk(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            agent = Agent(
                {
                    "name": "fragmentation",
                    "io_backend": "aio",
                    "direct_io": True,
                    "staging_slot_bytes": 8192,
                    "disks": [
                        {
                            "path": os.path.join(directory, "disk"),
                            "create": True,
                            "capacity_bytes": 128 * 1024,
                            "unit_bytes": 4096,
                        }
                    ],
                    "eviction_policy": {"type": "NONE"},
                }
            )
            self.addCleanup(agent.close)
            memory = ctypes.create_string_buffer(8192 + 4095)
            address = (ctypes.addressof(memory) + 4095) & ~4095
            agent.register_memory([(address, 8192, 0)])

            def completed(handle: TransferHandle) -> BatchResult:
                deadline = time.monotonic() + 10
                while agent.poll(handle) == "IN_PROG":
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.001)
                result = agent.get_results(handle)
                self.assertEqual(agent.poll(handle), result["status"])
                agent.release(handle)
                return result

            def store(key: bytes, size: int) -> str:
                return completed(
                    agent.batch_store([{"key": key, "buffer": (address, size, 0)}])
                )["objects"][0][1]["status"]

            capacity = agent.disk_capacity()["fragmentation"]
            assert capacity["reachable"]
            free = capacity["disks"][0]["free_bytes"]
            count = free // 4096
            self.assertGreaterEqual(count, 8)
            for i in range(count):
                self.assertEqual(store(str(i).encode(), 4096), "SUCCESS")
            self.assertEqual(store(b"full", 4096), "CAPACITY_FULL")
            # Four isolated holes leave enough space after each small sibling commits.
            for i in (0, 2, 4, 6):
                result = completed(agent.batch_delete([{"key": str(i).encode()}]))
                self.assertEqual(result["status"], "SUCCESS")
            capacity = agent.disk_capacity()["fragmentation"]
            assert capacity["reachable"]
            self.assertGreaterEqual(capacity["disks"][0]["free_bytes"], 16384)
            mixed = completed(
                agent.batch_store(
                    [
                        {"key": b"fragmented", "buffer": (address, 8192, 0)},
                        {"key": b"small", "buffer": (address, 4096, 0)},
                    ]
                )
            )
            self.assertEqual(mixed["status"], "ERROR")
            self.assertEqual(
                [entry["status"] for _, entry in mixed["objects"]],
                ["FRAGMENTATION_FULL", "SUCCESS"],
            )
            self.assertEqual(
                [entry["owner"] for _, entry in mixed["objects"]],
                [None, "fragmentation"],
            )
            reverse = completed(
                agent.batch_store(
                    [
                        {"key": b"small-reverse", "buffer": (address, 4096, 0)},
                        {"key": b"fragmented-reverse", "buffer": (address, 8192, 0)},
                    ]
                )
            )
            self.assertEqual(reverse["status"], "ERROR")
            self.assertEqual(
                [entry["status"] for _, entry in reverse["objects"]],
                ["SUCCESS", "FRAGMENTATION_FULL"],
            )
            self.assertEqual(
                [entry["owner"] for _, entry in reverse["objects"]],
                ["fragmentation", None],
            )
            # One of the two remaining holes is consumed by the small sibling;
            # the large request must use the final live capacity, not its old diagnosis.
            mixed = completed(
                agent.batch_store(
                    [
                        {"key": b"stale", "buffer": (address, 8192, 0)},
                        {"key": b"small-again", "buffer": (address, 4096, 0)},
                    ]
                )
            )
            self.assertEqual(
                [entry["status"] for _, entry in mixed["objects"]],
                ["CAPACITY_FULL", "SUCCESS"],
            )

    def test_rolled_back_sibling_allows_large_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            agent = Agent(
                {
                    "name": "rollback",
                    "io_backend": "aio",
                    "direct_io": True,
                    "staging_slot_bytes": 16384,
                    "disks": [
                        {
                            "path": os.path.join(directory, "disk"),
                            "create": True,
                            "capacity_bytes": 128 * 1024,
                            "unit_bytes": 4096,
                        }
                    ],
                    "eviction_policy": {"type": "NONE"},
                }
            )
            self.addCleanup(agent.close)
            memory = ctypes.create_string_buffer(16384 + 4095)
            address = (ctypes.addressof(memory) + 4095) & ~4095
            agent.register_memory([(address, 16384, 0)])

            def completed(handle: TransferHandle) -> BatchResult:
                deadline = time.monotonic() + 10
                while agent.poll(handle) == "IN_PROG":
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.001)
                result = agent.get_results(handle)
                self.assertEqual(agent.poll(handle), result["status"])
                agent.release(handle)
                return result

            capacity = agent.disk_capacity()["rollback"]
            assert capacity["reachable"]
            count = capacity["disks"][0]["free_bytes"] // 4096
            self.assertGreaterEqual(count, 8)
            for i in range(count):
                result = completed(
                    agent.batch_store(
                        [{"key": str(i).encode(), "buffer": (address, 4096, 0)}]
                    )
                )
                self.assertEqual(result["status"], "SUCCESS")
            for i in (0, 1, 2, 3, 5, 6, 7):
                result = completed(agent.batch_delete([{"key": str(i).encode()}]))
                self.assertEqual(result["status"], "SUCCESS")
            result = completed(
                agent.batch_store(
                    [
                        {"key": b"small", "buffer": (address, 4096, 0)},
                        {"key": b"large", "buffer": (address, 16384, 0)},
                    ]
                )
            )
            self.assertEqual(
                [item["status"] for _, item in result["objects"]],
                ["SUCCESS", "SUCCESS"],
            )

    def test_write_io_error_is_not_capacity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "disk")
            agent = Agent(
                {
                    "name": "io-failure",
                    "io_backend": "aio",
                    "direct_io": True,
                    "staging_slot_bytes": 8192,
                    "disks": [
                        {
                            "path": path,
                            "create": True,
                            "capacity_bytes": 128 * 1024,
                            "unit_bytes": 4096,
                        }
                    ],
                    "eviction_policy": {"type": "NONE"},
                }
            )
            memory = ctypes.create_string_buffer(8192)
            address = (ctypes.addressof(memory) + 4095) & ~4095
            agent.register_memory([(address, 4096, 0)])
            # Replace the live disk descriptor with a read-only descriptor to force an
            # actual native write failure without adding a production injection hook.
            disk_fds = []
            for name in os.listdir("/proc/self/fd"):
                try:
                    if os.readlink(f"/proc/self/fd/{name}") == path:
                        disk_fds.append(int(name))
                except FileNotFoundError:
                    pass
            self.assertTrue(disk_fds)
            readonly = os.open(path, os.O_RDONLY)
            try:
                for fd in disk_fds:
                    os.dup2(readonly, fd)
            finally:
                os.close(readonly)
            handle = agent.batch_store([{"key": b"io", "buffer": (address, 4096, 0)}])
            deadline = time.monotonic() + 10
            while agent.poll(handle) == "IN_PROG":
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.001)
            result = agent.get_results(handle)
            self.assertEqual(result["objects"][0][1]["status"], "ERROR")
            agent.release(handle)
            try:
                agent.close()
            except RuntimeError:
                pass  # The deliberately read-only disk cannot checkpoint on close.

    def test_capacity_ignores_ineligible_disks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            agent = Agent(
                {
                    "name": "eligibility",
                    "io_backend": "aio",
                    "direct_io": True,
                    "staging_slot_bytes": 8192,
                    "disks": [
                        {
                            "path": os.path.join(directory, "eligible"),
                            "create": True,
                            "capacity_bytes": 128 * 1024,
                            "unit_bytes": 4096,
                        },
                        {
                            "path": os.path.join(directory, "ineligible"),
                            "create": True,
                            "capacity_bytes": 128 * 1024,
                            "unit_bytes": 4096,
                            "min_object_bytes": 16384,
                        },
                    ],
                    "eviction_policy": {"type": "NONE"},
                }
            )
            self.addCleanup(agent.close)
            memory = ctypes.create_string_buffer(8192 + 4095)
            address = (ctypes.addressof(memory) + 4095) & ~4095
            agent.register_memory([(address, 8192, 0)])
            capacity = agent.disk_capacity()["eligibility"]
            assert capacity["reachable"]
            disks = capacity["disks"]
            count = disks[0]["free_bytes"] // 8192
            self.assertGreater(count, 0)
            for i in range(count + 1):
                handle = agent.batch_store(
                    [{"key": str(i).encode(), "buffer": (address, 8192, 0)}]
                )
                deadline = time.monotonic() + 10
                while agent.poll(handle) == "IN_PROG":
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.001)
                status = agent.get_results(handle)["objects"][0][1]["status"]
                agent.release(handle)
                self.assertEqual(status, "SUCCESS" if i < count else "CAPACITY_FULL")
            self.assertGreaterEqual(disks[1]["free_bytes"], 8192)
