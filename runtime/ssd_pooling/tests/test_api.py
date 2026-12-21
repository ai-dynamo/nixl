# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the installed native API and its shared input contracts."""

import ctypes
import mmap
import unittest
from collections.abc import Iterator
from os import environ
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from typing import cast
from unittest.mock import Mock, patch
from uuid import UUID

from nixl.ssd_pooling import (
    Agent,
    AgentConfig,
    AgentInfo,
    BufferDescriptor,
    CloseMode,
    Endpoint,
    ObjectDescriptor,
    TransferHandle,
    TransferStatus,
    UcxConfig,
)

# Registered memory is registered with UCX: it has to be real.
POOL = mmap.mmap(-1, 1 << 20)
BASE = ctypes.addressof(ctypes.c_char.from_buffer(POOL))


def peer_endpoint(metadata: bytes) -> Endpoint:
    return {"transfer": {"backend": "UCX", "metadata": metadata}}


def wait_terminal(agent: Agent, handle: TransferHandle) -> TransferStatus:
    deadline = monotonic() + 10
    status = agent.poll(handle)
    while status == "IN_PROG" and monotonic() < deadline:
        sleep(0.001)
        status = agent.poll(handle)
    return status


class NativeApiTest(unittest.TestCase):
    def test_staging_device_numa_map_conversion(self) -> None:
        invalid: list[tuple[object, type[Exception]]] = [
            (None, TypeError),
            ([], TypeError),
            ("1:0", TypeError),
            ({True: 0}, TypeError),
            ({"1": 0}, TypeError),
            ({1.5: 0}, TypeError),
            ({-1: 0}, ValueError),
            ({2**100: 0}, ValueError),
            ({1: True}, TypeError),
            ({1: "0"}, TypeError),
            ({1: 1.5}, TypeError),
            ({1: None}, TypeError),
            ({1: 2**40}, ValueError),
            ({1: -(2**40)}, ValueError),
        ]
        for value, error in invalid:
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(error, "staging_device_numa_nodes"),
            ):
                Agent(
                    cast(
                        AgentConfig,
                        {
                            "name": "invalid-staging-map",
                            "staging_device_numa_nodes": value,
                        },
                    )
                )

    def test_staging_device_numa_map_native_validation(self) -> None:
        # Invalid policies fail before opening disks or binding memory, including in
        # builds without NIXL. No available NUMA topology is needed for these checks.
        disks = [
            {"path": "/tmp/nixl_ssd_pooling-unused-numa-1.bin"},
            {"path": "/tmp/nixl_ssd_pooling-unused-numa-2.bin"},
        ]
        invalid: list[dict[str, object]] = [
            {"staging_device_numa_nodes": {1: 0}, "disks": []},
            {"staging_device_numa_nodes": {1: 0}},
            {"staging_device_numa_nodes": {1: 0, 2: 0, 3: 0}},
            {"staging_device_numa_nodes": {1: 0, 3: 0}},
            {"staging_device_numa_nodes": {1: -1, 2: 0}},
            {
                "staging_device_numa_nodes": {1: 0, 2: 1},
                "staging_slot_bytes": 6 * 1024 * 1024,
            },
            {
                "staging_device_numa_nodes": {1: 0, 2: 0},
                "staging_slot_bytes": 4096,
            },
        ]
        for settings in invalid:
            with (
                self.subTest(settings=settings),
                self.assertRaisesRegex(ValueError, "staging"),
            ):
                Agent(
                    cast(
                        AgentConfig,
                        {"name": "invalid-staging-policy", "disks": disks, **settings},
                    )
                )
        # Empty is the explicit default and imposes no 2-MiB slab constraint.
        Agent(
            {
                "name": "empty-staging-map",
                "staging_device_numa_nodes": {},
                "staging_slot_bytes": 4096,
            }
        ).close()

    def test_disk_snapshot_config_validation(self) -> None:
        for field, bad_values in [
            ("disk_snapshot_interval_ms", [0, -1, 2**100]),
            ("disk_snapshot_memory_bytes", [0, (16 << 20) - 1, 2**100]),
        ]:
            for value in [*bad_values, True, 1.5, "600000", None]:
                error = ValueError if type(value) is int else TypeError
                with (
                    self.subTest(field=field, value=value),
                    self.assertRaisesRegex(error, field),
                ):
                    Agent(cast(AgentConfig, {"name": "invalid-snapshot", field: value}))

    def test_execute_thread_validation(self) -> None:
        invalid: list[tuple[object, type[Exception]]] = [
            (-1, ValueError),
            (65, ValueError),
            (2**100, ValueError),
            (True, TypeError),
            (1.5, TypeError),
            ("2", TypeError),
            (None, TypeError),
        ]
        for value, error in invalid:
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(error, "execute_threads"),
            ):
                Agent(
                    cast(
                        AgentConfig,
                        {"name": "invalid-execute", "execute_threads": value},
                    )
                )

    def test_ucx_config_conversion(self) -> None:
        invalid: list[tuple[object, type[Exception]]] = [
            (None, TypeError),
            ([], TypeError),
            ("auto", TypeError),
            ({"unknown": True}, ValueError),
            ({True: True}, TypeError),
            ({"groups": None}, TypeError),
            ({"groups": ()}, TypeError),
            ({"groups": [None]}, TypeError),
            ({"groups": [{}]}, ValueError),
            ({"groups": [{"numa_node": 0}]}, ValueError),
            ({"groups": [{"devices": []}]}, ValueError),
            ({"groups": [{True: 0, "devices": []}]}, TypeError),
            ({"groups": [{"numa_node": 0, "devices": [], "extra": 1}]}, ValueError),
            ({"groups": [{"numa_node": True, "devices": []}]}, TypeError),
            ({"groups": [{"numa_node": "0", "devices": []}]}, TypeError),
            ({"groups": [{"numa_node": 0.0, "devices": []}]}, TypeError),
            ({"groups": [{"numa_node": None, "devices": []}]}, TypeError),
            ({"groups": [{"numa_node": 2**40, "devices": []}]}, ValueError),
            ({"groups": [{"numa_node": 0, "devices": "mlx5_0"}]}, TypeError),
            ({"groups": [{"numa_node": 0, "devices": ("mlx5_0",)}]}, TypeError),
            ({"groups": [{"numa_node": 0, "devices": [True]}]}, TypeError),
        ]
        invalid_switch_values: tuple[object, ...] = (0, 1, "true", None, [])
        for field in ("grouped", "progress_threads", "pin_progress"):
            for switch_value in invalid_switch_values:
                invalid.append(({field: switch_value}, TypeError))
        for value, error in invalid:
            with self.subTest(value=value), self.assertRaisesRegex(error, "ucx"):
                Agent(cast(AgentConfig, {"name": "invalid-ucx", "ucx": value}))

    def test_ucx_native_config_validation(self) -> None:
        # Disabling grouping does not disable syntax/range validation. No matching
        # RDMA hardware is needed: invalid policies fail before any native allocation.
        groups = [
            {"numa_node": 0, "devices": [f"mlx5_{2 * i}", f"mlx5_{2 * i + 1}:1"]}
            for i in range(4)
        ]
        invalid = [
            groups + groups[:1],
            [{"numa_node": 0, "devices": [f"mlx5_{i}"]} for i in range(65)],
            [{"numa_node": 0, "devices": []}],
            [{"numa_node": -1, "devices": g["devices"]} for g in groups],
            [{"numa_node": 0, "devices": ["mlx5_0", "mlx5_0:1"]}] * 4,
            [{"numa_node": 0, "devices": ["mlx5_0"]}] * 4,
            [{"numa_node": 0, "devices": ["", "mlx5_1"]}] * 4,
            [{"numa_node": 0, "devices": ["mlx5_0:2", "mlx5_1"]}] * 4,
        ]
        for value in invalid:
            with self.subTest(groups=value), self.assertRaisesRegex(ValueError, "ucx"):
                Agent(
                    cast(
                        AgentConfig,
                        {
                            "name": "invalid-native-ucx",
                            "ucx": {"grouped": False, "groups": value},
                        },
                    )
                )

    def test_ucx_native_config_accepts_any_group_shape(self) -> None:
        valid = [
            [{"numa_node": 0, "devices": ["mlx5_0"]}],
            [
                {"numa_node": 0, "devices": ["mlx5_0", "mlx5_1", "mlx5_2"]},
                {"numa_node": 1, "devices": ["mlx5_3"]},
                {"numa_node": 1, "devices": ["mlx5_4:1", "mlx5_5"]},
            ],
            [{"numa_node": 0, "devices": [f"mlx5_{i}"]} for i in range(64)],
        ]
        for value in valid:
            with self.subTest(groups=len(value)):
                agent = Agent(
                    cast(
                        AgentConfig,
                        {
                            "name": "valid-native-ucx",
                            "ucx": {"grouped": False, "groups": value},
                            "staging_slots": 2,
                            "staging_slot_bytes": 4096,
                        },
                    )
                )
                agent.close()

    def test_ucx_config_is_copied_and_switches_can_be_disabled(self) -> None:
        groups = [
            {"numa_node": 0, "devices": [f"mlx5_{2 * i}", f"mlx5_{2 * i + 1}:1"]}
            for i in range(4)
        ]
        policy = {
            "grouped": False,
            "progress_threads": False,
            "pin_progress": False,
            "groups": groups,
        }
        agent = Agent(
            cast(
                AgentConfig,
                {
                    "name": "copied-ucx",
                    "ucx": policy,
                    "staging_slots": 2,
                    "staging_slot_bytes": 4096,
                },
            )
        )
        try:
            groups.clear()
            policy["grouped"] = True
            agent.register_memory([])
            self.assertIsInstance(agent.info()["transfer"]["metadata"], bytes)
        finally:
            agent.close()

    def test_ucx_default_and_empty_config(self) -> None:
        policies: tuple[UcxConfig, ...] = ({}, {"groups": []})
        for policy in policies:
            with self.subTest(ucx=policy):
                agent = Agent(
                    cast(
                        AgentConfig,
                        {
                            "name": "default-ucx",
                            "ucx": policy,
                            "staging_slots": 2,
                            "staging_slot_bytes": 4096,
                        },
                    )
                )
                try:
                    agent.register_memory([])
                    self.assertIsInstance(agent.info()["transfer"]["metadata"], bytes)
                finally:
                    agent.close()

    def test_pipeline_group_bytes_validation(self) -> None:
        invalid: list[tuple[object, type[Exception]]] = [
            (0, ValueError),
            (4095, ValueError),
            (4097, ValueError),
            (67108865, ValueError),
            (-1, ValueError),
            (2**100, ValueError),
            (True, TypeError),
            (1.5, TypeError),
            ("67108864", TypeError),
            (None, TypeError),
        ]
        for value, error in invalid:
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(error, "pipeline_group_bytes"),
            ):
                Agent(
                    cast(
                        AgentConfig,
                        {"name": "invalid-pipeline", "pipeline_group_bytes": value},
                    )
                )
        for value in (4096, 67108864):
            with self.subTest(value=value):
                agent = Agent(
                    {
                        "name": "valid-pipeline",
                        "pipeline_group_bytes": value,
                        "staging_slots": 2,
                        "staging_slot_bytes": 4096,
                        "ucx": {
                            "grouped": False,
                            "progress_threads": False,
                            "pin_progress": False,
                        },
                    }
                )
                agent.close()

    def test_cast_errors_are_runtime_errors(self) -> None:
        # Argument cast failures surface as RuntimeError("Unable to cast ..."); the
        # binding keeps this class and prefix.
        agent = Agent({"name": "test-agent"})
        for bad in (
            ("x", 4096, 0),
            (BASE, "x", 0),
            (BASE, 4096, "x"),
            (BASE, 4096, 1.5),
            (BASE, 4096),
        ):
            with self.subTest(descriptor=bad):
                with self.assertRaisesRegex(RuntimeError, "Unable to cast"):
                    agent.register_memory([cast(BufferDescriptor, bad)])
        self.assertEqual(agent.stats()["registered_regions"], 0)
        with self.assertRaisesRegex(RuntimeError, "Unable to cast"):
            Agent({"name": "test-agent", "max_inflight": 1 << 70})

    def test_compiled_api_without_disks(self) -> None:
        config: AgentConfig = {
            "name": "test-agent",
            "key_change_callback": lambda events: None,
        }
        agent = Agent(config)
        # Loads need the one registration call; invalid lists register nothing.
        with self.assertRaises(RuntimeError):
            agent.batch_load(self.objects())
        with self.assertRaises(ValueError):
            agent.register_memory([(BASE, 8192, 0), (BASE + 4096, 4096, 0)])
        with self.assertRaisesRegex(ValueError, "device_id must be zero"):
            agent.register_memory([cast(BufferDescriptor, (BASE, 4096, 1))])
        self.assertEqual(agent.stats()["registered_regions"], 0)
        # The Agent never dereferences registered memory without disks.
        with self.assertRaises(ValueError):
            agent.register_memory([(BASE, 4096, 0, -1)])
        # Each region may name its NUMA node.
        agent.register_memory([(BASE, 4096, 0, 0)])
        self.assertEqual(agent.stats()["registered_regions"], 1)
        # Transfer buffers derive locality from their region and must not name a node.
        with self.assertRaises(ValueError):
            agent.batch_load([{"key": b"key", "buffer": (BASE, 4096, 0, 0)}])
        with self.assertRaises(RuntimeError):
            agent.register_memory([])
        for submit in (agent.batch_store, agent.batch_load):
            handle = submit(self.objects())
            self.assertIsInstance(handle, int)
            self.assertIn(
                wait_terminal(agent, handle), ("SUCCESS", "NOT_FOUND", "ERROR")
            )
            result = agent.get_results(handle)
            self.assertIn(result["status"], ("SUCCESS", "NOT_FOUND", "ERROR"))
            self.assertIsInstance(result["objects"], list)
            agent.cancel(handle)
            agent.release(handle)
        # A diskless store accepts the batch and fails every object.
        handle = agent.batch_store(self.objects())
        self.assertEqual(wait_terminal(agent, handle), "ERROR")
        self.assertEqual(
            agent.get_results(handle)["objects"],
            [(("", b"key"), {"status": "ERROR", "owner": None})],
        )
        agent.release(handle)
        # Without disks, an unhinted load without a metadata provider is a local miss.
        handle = agent.batch_load(self.objects())
        self.assertEqual(wait_terminal(agent, handle), "NOT_FOUND")
        self.assertEqual(
            agent.get_results(handle)["objects"],
            [(("", b"key"), {"status": "NOT_FOUND", "owner": None})],
        )
        agent.release(handle)
        empty = agent.batch_exists([])
        self.assertEqual(agent.poll(empty), "SUCCESS")
        agent.release(empty)
        agent.add_peer("peer", peer_endpoint(b"one"))
        with self.assertRaises(ValueError):
            agent.add_peer("peer", peer_endpoint(b"one"))
        agent.update_peer("peer", peer_endpoint(b"two"))
        self.assertEqual(
            agent.get_peers()["peer"]["endpoint"]["transfer"]["metadata"], b"two"
        )
        agent.remove_peer("peer")
        self.assertEqual(agent.get_peers(), {})
        info: AgentInfo = agent.info()
        self.assertEqual(set(info), {"name", "incarnation", "transfer"})
        self.assertEqual(info["name"], "test-agent")
        self.assertNotEqual(UUID(info["incarnation"]).int, 0)
        self.assertEqual(info["transfer"]["backend"], "UCX")
        self.assertEqual(
            set(agent.stats()),
            {
                "retained_handles",
                "in_progress_batches",
                "registered_regions",
                "staging_free_slots",
                "staging_quarantined_slots",
                "direct_quarantined_handles",
                "key_change_callback_errors",
                "outstanding_work",
            },
        )
        agent.checkpoint()
        agent.close()
        agent.close("DISCARD")
        self.assertEqual(agent.info(), info)

    def test_checkpoint_recovers_without_clean_close(self) -> None:
        with TemporaryDirectory() as directory:
            disk = Path(directory) / "disk"
            image = Path(directory) / "checkpoint"
            payload = b"x" * 4096
            config: AgentConfig = {
                "name": "checkpoint",
                "direct_io": False,
                "staging_slot_bytes": 8192,
                "disk_snapshot_interval_ms": 3_600_000,
                "disks": [
                    {"path": str(disk), "create": True, "capacity_bytes": 1 << 20}
                ],
            }
            agent = Agent(config)
            try:
                agent.register_memory([(BASE, len(POOL), 0)])
                POOL[: len(payload)] = payload
                handle = agent.batch_store(self.objects())
                self.assertEqual(wait_terminal(agent, handle), "SUCCESS")
                agent.release(handle)
                agent.checkpoint()
                copyfile(disk, image)
            finally:
                agent.close("DISCARD")

            with self.assertRaises(RuntimeError):
                agent.checkpoint()

            config["disks"] = [
                {"path": str(image), "create": False, "capacity_bytes": 1 << 20}
            ]
            recovered = Agent(config)
            try:
                recovered.register_memory([(BASE, len(POOL), 0)])
                POOL[: len(payload)] = bytes(len(payload))
                handle = recovered.batch_load(self.objects())
                self.assertEqual(wait_terminal(recovered, handle), "SUCCESS")
                recovered.release(handle)
                self.assertEqual(POOL[: len(payload)], payload)
            finally:
                recovered.close("DISCARD")

    def test_clean_start_drops_recovered_keys(self) -> None:
        with TemporaryDirectory(dir=environ.get("SSD_POOLING_TEST_DIR")) as directory:
            disk = Path(directory) / "disk"
            unrelated = Path(directory) / "unrelated"
            unrelated.write_bytes(b"keep me")
            config: AgentConfig = {
                "name": "clean-start",
                "direct_io": False,
                "staging_slot_bytes": 8192,
                "disks": [
                    {"path": str(disk), "create": True, "capacity_bytes": 1 << 20}
                ],
            }

            def run(key: bytes, store: bool, **extra: bool) -> TransferStatus:
                agent = Agent(cast(AgentConfig, {**config, **extra}))
                try:
                    agent.register_memory([(BASE, len(POOL), 0)])
                    POOL[:4096] = b"x" * 4096
                    objects = [{"key": key, "buffer": (BASE, 4096, 0)}]
                    handle = (agent.batch_store if store else agent.batch_load)(
                        cast(Iterator[ObjectDescriptor], iter(objects))
                    )
                    status = wait_terminal(agent, handle)
                    agent.release(handle)
                    return status
                finally:
                    agent.close()

            self.assertEqual(run(b"old", True), "SUCCESS")
            self.assertEqual(run(b"old", False), "SUCCESS")  # default: recovered
            self.assertEqual(run(b"old", False, clean_start=True), "NOT_FOUND")
            self.assertEqual(run(b"fresh", True), "SUCCESS")
            # A restart without clean_start: the fresh key lives, the old one stays gone.
            self.assertEqual(run(b"fresh", False), "SUCCESS")
            self.assertEqual(run(b"old", False), "NOT_FOUND")
            self.assertEqual(unrelated.read_bytes(), b"keep me")
            with self.assertRaises(TypeError):
                Agent(cast(AgentConfig, {**config, "clean_start": 1}))

    def test_ephemeral_index_deletes_without_checkpoint(self) -> None:
        with TemporaryDirectory(dir=environ.get("SSD_POOLING_TEST_DIR")) as directory:
            disk = Path(directory) / "disk"
            image = Path(directory) / "crash"
            config: AgentConfig = {
                "name": "ephemeral",
                "direct_io": False,
                "staging_slot_bytes": 8192,
                "disks": [
                    {"path": str(disk), "create": True, "capacity_bytes": 1 << 20}
                ],
            }
            with self.assertRaisesRegex(ValueError, "requires clean_start"):
                Agent(cast(AgentConfig, {**config, "ephemeral_index": True}))
            with self.assertRaises(TypeError):
                Agent(
                    cast(
                        AgentConfig,
                        {**config, "clean_start": True, "ephemeral_index": 1},
                    )
                )

            def call(agent: Agent, op: str, key: bytes) -> TransferStatus:
                objects = [{"key": key, "buffer": (BASE, 4096, 0)}]
                handle = getattr(agent, op)(
                    cast(Iterator[ObjectDescriptor], iter(objects))
                )
                status = wait_terminal(agent, handle)
                agent.release(handle)
                return status

            agent = Agent(
                cast(
                    AgentConfig,
                    {**config, "clean_start": True, "ephemeral_index": True},
                )
            )
            try:
                agent.register_memory([(BASE, len(POOL), 0)])
                POOL[:4096] = b"x" * 4096
                self.assertEqual(call(agent, "batch_store", b"gone"), "SUCCESS")
                self.assertEqual(call(agent, "batch_delete", b"gone"), "SUCCESS")
                self.assertEqual(call(agent, "batch_load", b"gone"), "NOT_FOUND")
                self.assertEqual(call(agent, "batch_store", b"kept"), "SUCCESS")
                with self.assertRaisesRegex(RuntimeError, "ephemeral_index"):
                    agent.checkpoint()
                copyfile(disk, image)  # what a crash would leave
            finally:
                agent.close()

            def load(path: Path, key: bytes) -> TransferStatus:
                disks = [
                    {"path": str(path), "create": False, "capacity_bytes": 1 << 20}
                ]
                restarted = Agent(cast(AgentConfig, {**config, "disks": disks}))
                try:
                    restarted.register_memory([(BASE, len(POOL), 0)])
                    return call(restarted, "batch_load", key)
                finally:
                    restarted.close("DISCARD" if path == image else "CLEAN")

            # After a crash the disk opens empty; a CLEAN close persisted the keys.
            self.assertEqual(load(image, b"kept"), "NOT_FOUND")
            self.assertEqual(load(disk, b"kept"), "SUCCESS")
            self.assertEqual(load(disk, b"gone"), "NOT_FOUND")

    @staticmethod
    def objects() -> Iterator[ObjectDescriptor]:
        yield {"key": b"key", "buffer": (BASE, 4096, 0)}

    def test_names(self) -> None:
        for config in ({}, {"name": ""}, {"name": "a" * 513}):
            with (
                self.subTest(config=config),
                self.assertRaisesRegex(
                    ValueError, "name must be nonempty and at most 512 bytes"
                ),
            ):
                Agent(cast(AgentConfig, config))
        Agent({"name": "a" * 512}).close()
        with self.assertRaises(ValueError):
            Agent({"name": "valid"}).close(cast(CloseMode, "bad"))

    def test_staging_and_remote_load_settings(self) -> None:
        invalid: list[tuple[dict[str, object], type[Exception]]] = [
            ({"staging_slots": 0}, ValueError),
            ({"staging_slots": 4097}, ValueError),
            ({"staging_slots": -1}, ValueError),
            ({"staging_slot_bytes": 4097}, ValueError),
            ({"staging_slot_bytes": 0}, ValueError),
            ({"staging_slots": True}, TypeError),
            ({"staging_slot_bytes": "4096"}, TypeError),
            ({"direct_receive": 1}, TypeError),
            ({"load_timeout_ms": 0}, ValueError),
            ({"load_timeout_ms": -1}, ValueError),
            ({"load_timeout_ms": 2**31}, ValueError),
            ({"load_timeout_ms": 1.5}, TypeError),
            ({"load_timeout_ms": True}, TypeError),
            ({"store_timeout_ms": 0}, ValueError),
            ({"store_timeout_ms": -1}, ValueError),
            ({"store_timeout_ms": 2**31}, ValueError),
            ({"store_timeout_ms": 1.5}, TypeError),
            ({"store_timeout_ms": True}, TypeError),
            ({"placement_policy": {"type": "RANDOM"}}, ValueError),
            ({"placement_policy": {"type": "rr"}}, ValueError),
            ({"placement_policy": {}}, KeyError),
            ({"placement_policy": {"type": None}}, TypeError),
            ({"placement_policy": "RR"}, TypeError),
            ({"eviction_policy": {"type": "FIFO"}}, ValueError),
            ({"eviction_policy": {}}, KeyError),
            ({"eviction_policy": {"type": 1}}, TypeError),
            ({"eviction_policy": "LRU"}, TypeError),
            ({"eviction_policy": {"type": "LRU", "high_watermark": "0.9"}}, TypeError),
            ({"eviction_policy": {"type": "LRU", "low_watermark": True}}, TypeError),
            ({"eviction_policy": {"type": "LRU", "low_watermark": 0.0}}, ValueError),
            ({"eviction_policy": {"type": "LRU", "high_watermark": 1.1}}, ValueError),
            ({"eviction_policy": {"type": "LRU", "low_watermark": 0.95}}, ValueError),
            ({"eviction_policy": {"type": "LRU", "low_watermark": 1.5}}, ValueError),
            ({"numa_node": -1}, ValueError),
            ({"numa_node": 2**40}, ValueError),
            ({"numa_node": True}, TypeError),
            ({"numa_node": "0"}, TypeError),
        ]
        for settings, error in invalid:
            with self.subTest(settings=settings), self.assertRaises(error):
                Agent(cast(AgentConfig, {"name": "staging", **settings}))
        # A low watermark of 1 is valid whatever the high one is (no background reclaiming).
        Agent(
            {
                "name": "lru-on-demand",
                "eviction_policy": {"type": "LRU", "low_watermark": 1},
            }
        ).close()
        agent = Agent(
            {
                "name": "staging",
                "staging_slots": 2,
                "staging_slot_bytes": 8192,
                "direct_receive": False,
                "load_timeout_ms": None,
                "store_timeout_ms": None,
                "placement_policy": {"type": "AUTO"},
                "eviction_policy": {
                    "type": "LRU",
                    "high_watermark": 1,
                    "low_watermark": 0.5,
                },
                "numa_node": 1,
            }
        )
        agent.register_memory([(BASE, 4 * 4096, 0)])
        # staging_slot_bytes does not bound a load or store buffer (local I/O holds no slot):
        # a longer one is admitted and fails per object here (no disk), not with ValueError.
        for submit in (agent.batch_load, agent.batch_store):
            handle = submit([{"key": b"key", "buffer": (BASE, 8193, 0)}])
            self.assertIn(wait_terminal(agent, handle), ("NOT_FOUND", "ERROR"))
            agent.release(handle)
        agent.close()

    def test_disk_settings_are_validated(self) -> None:
        # Checked before the native Agent sees the disks, so in every build.
        disk: dict[str, object] = {"path": "/tmp/nixl_ssd_pooling-unused.bin"}
        invalid: list[tuple[dict[str, object], type[Exception]]] = [
            ({"disks": "disk"}, TypeError),
            ({"disks": 1}, TypeError),
            ({"disks": ["disk"]}, TypeError),
            ({"disks": [{}]}, ValueError),
            ({"disks": [{"path": 1}]}, TypeError),
            ({"disks": [{**disk, "reset": True}]}, ValueError),
            ({"disks": [{**disk, "metadata_bytes": 4096}]}, ValueError),
            ({"disks": [{**disk, "max_object_bytes": 1 << 20}]}, ValueError),
            ({"disks": [{**disk, "create": 1}]}, TypeError),
            ({"disks": [{**disk, "capacity_bytes": -1}]}, ValueError),
            ({"disks": [{**disk, "unit_bytes": "4096"}]}, TypeError),
            ({"disks": [{**disk, "key_bytes": 2**32}]}, ValueError),
            ({"disks": [{**disk, "numa_node": True}]}, TypeError),
            ({"disks": [disk], "direct_io": 1}, TypeError),
            ({"disks": [disk], "io_backend": 1}, TypeError),
            ({"disks": [disk], "io_backend": "libaio"}, ValueError),
            ({"disks": [disk], "disk_poll_interval_us": "20"}, TypeError),
            ({"disks": [disk], "disk_poll_interval_us": True}, TypeError),
            ({"disks": [disk], "disk_poll_interval_us": -1}, ValueError),
            ({"disks": [disk], "disk_poll_interval_us": 1000001}, ValueError),
            ({"net_poll_interval_us": "20"}, TypeError),
            ({"net_poll_interval_us": -1}, ValueError),
            ({"net_poll_interval_us": 1000001}, ValueError),
            ({"loop_spin_tail_us": "20"}, TypeError),
            ({"loop_spin_tail_us": True}, TypeError),
            ({"loop_spin_tail_us": -1}, ValueError),
            ({"loop_spin_tail_us": 1000001}, ValueError),
        ]
        for settings, error in invalid:
            with self.subTest(settings=settings), self.assertRaises(error):
                Agent(cast(AgentConfig, {"name": "disks", **settings}))

    def test_loop_spin_tail_accepts_its_range(self) -> None:
        for tail in (0, 300, 1000000):
            with self.subTest(tail=tail):
                agent = Agent({"name": "spin", "loop_spin_tail_us": tail})
                self.assertEqual(agent.stats()["outstanding_work"], 0)
                agent.close()

    def test_peer_endpoint_fields_are_required(self) -> None:
        agent = Agent({"name": "endpoints"})
        for operation in (agent.add_peer, agent.update_peer):
            for endpoint in (
                {},
                {"host": "localhost", "port": 1234},
                {"transfer": {"backend": "UCX"}},
            ):
                with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                    operation("peer", cast(Endpoint, endpoint))
        agent.close()

    def test_peer_endpoints_carry_transfer_metadata(self) -> None:
        agent = Agent({"name": "transfers"})
        endpoint: Endpoint = {
            "transfer": {"backend": "UCX", "metadata": b"\x00md"},
        }
        agent.add_peer("peer", endpoint)
        self.assertEqual(agent.get_peers()["peer"]["endpoint"], endpoint)
        invalid: list[tuple[object, type[Exception]]] = [
            ({"backend": "UCX"}, ValueError),
            ({"backend": "", "metadata": b""}, ValueError),
            ({"backend": "UCX", "metadata": "text"}, TypeError),
            ("UCX", TypeError),
        ]
        for transfer, error in invalid:
            with self.subTest(transfer=transfer), self.assertRaises(error):
                agent.update_peer(
                    "peer", cast(Endpoint, {**endpoint, "transfer": transfer})
                )
        agent.close()

    def test_batches_above_former_cap(self) -> None:
        agent = Agent({"name": "large-batches"})
        try:
            count = 257
            agent.register_memory([(BASE, count * 8, 0)])
            objects: list[ObjectDescriptor] = [
                {"key": str(i).encode(), "buffer": (BASE + i * 8, 8, 0)}
                for i in range(count)
            ]
            for submit in (agent.batch_store, agent.batch_load, agent.batch_exists):
                handle = submit(objects)
                wait_terminal(agent, handle)
                results = agent.get_results(handle)["objects"]
                self.assertEqual(len(results), count)
                self.assertEqual(
                    [identity[1] for identity, _ in results],
                    [obj["key"] for obj in objects],
                )
                agent.release(handle)
        finally:
            agent.close()

    def test_keys_namespaces_and_device_ids(self) -> None:
        agent = Agent({"name": "objects"})
        agent.register_memory([(BASE, 4096, 0)])
        buffer: BufferDescriptor = (BASE, 4096, 0)
        for submit in (agent.batch_store, agent.batch_load, agent.batch_exists):
            with self.assertRaisesRegex(TypeError, "key must be bytes"):
                submit([cast(ObjectDescriptor, {"key": "text", "buffer": buffer})])
            for key in (b"", b"x" * 257):
                with self.assertRaises(ValueError):
                    submit([{"key": key, "buffer": buffer}])
            for namespace in ("bad/name", "café"):
                with self.assertRaises(ValueError):
                    submit([{"key": b"key", "namespace": namespace, "buffer": buffer}])
            for device in (-1, 1):
                with self.assertRaisesRegex(ValueError, "device_id must be zero"):
                    submit(
                        [
                            cast(
                                ObjectDescriptor,
                                {"key": b"key", "buffer": (BASE, 1, device)},
                            )
                        ]
                    )
            # Keys travel through JSON, ETCD paths and local G3.
            with self.assertRaisesRegex(ValueError, "invalid key or namespace"):
                submit([{"key": b"\x00\xff", "buffer": buffer}])
            handle = submit(
                [
                    {
                        "key": b"\x00\x7f",
                        "namespace": "ABCxyz09,.:_-",
                        "buffer": buffer,
                    }
                ]
            )
            wait_terminal(agent, handle)
            agent.release(handle)
        for submit in (agent.batch_store, agent.batch_load):
            with self.assertRaisesRegex(KeyError, "buffer"):
                submit([{"key": b"key"}])
            # The buffer crosses the region end, then it is unregistered.
            invalid: list[BufferDescriptor] = [
                (BASE + 4096 - 32, 64, 0),
                (BASE + 4096, 1, 0),
            ]
            for bad in invalid:
                with self.assertRaises(ValueError):
                    submit([{"key": b"key", "buffer": bad}])
            # Without direct I/O, buffers need neither alignment nor padding.
            handle = submit([{"key": b"key", "buffer": (BASE + 4096 - 64, 64, 0)}])
            wait_terminal(agent, handle)
            agent.release(handle)
        agent.close()

    def test_regions_are_forwarded_unchanged(self) -> None:
        native = Mock()
        with patch("nixl.ssd_pooling.agent._native.Agent", return_value=native):
            agent = Agent({"name": "regions"})
            null: list[BufferDescriptor] = [(0, 0, 0)]
            agent.register_memory(iter(null))
        native.register_memory.assert_called_once_with([(0, 0, 0)])
        # The native Agent rejects a null or empty region.
        agent = Agent({"name": "native-regions"})
        with self.assertRaisesRegex(ValueError, "memory region"):
            agent.register_memory([(0, 0, 0)])
        agent.close()

    def test_result_snapshots_are_independent(self) -> None:
        agent = Agent({"name": "snapshot"})
        handle = agent.batch_exists([])
        result = agent.get_results(handle)
        result["objects"].append(
            (("", b"modified"), {"status": "SUCCESS", "owner": "test"})
        )
        self.assertEqual(agent.get_results(handle)["objects"], [])
        info = agent.info()
        original = info.copy()
        info["name"] = "modified"
        info["incarnation"] = "modified"
        info["transfer"] = {"backend": "modified", "metadata": b"modified"}
        self.assertEqual(agent.info(), original)
        agent.close()
        self.assertEqual(agent.info(), original)


if __name__ == "__main__":
    unittest.main()
