# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the public shared-region Agent on disposable v2 media."""

from __future__ import annotations

import ctypes
import fcntl
import os
import struct
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from threading import Event
from typing import Iterator

from test_checkpoint_peer_recovery import BLOCK, PAYLOAD, completed, config

from nixl.ssd_pooling import (
    Agent,
    AgentConfig,
    IndexRegionDescriptor,
    IndexRegionDevice,
    ObjectDescriptor,
    live_index_region_bytes,
)

NAMESPACE = "guard-region"

# Some Python builds are built without the symbolic seal constants.
F_ADD_SEALS = getattr(fcntl, "F_ADD_SEALS", 1033)
F_SEAL_SHRINK = getattr(fcntl, "F_SEAL_SHRINK", 0x0002)
F_SEAL_GROW = getattr(fcntl, "F_SEAL_GROW", 0x0004)


def empty_disk(path: Path, capacity: int = 1 << 20) -> AgentConfig:
    cfg = config(path, create=True)
    (disk,) = cfg["disks"]
    disk["capacity_bytes"] = capacity
    disk["unit_bytes"] = BLOCK
    with closing(Agent(cfg)):
        pass
    disk["create"] = False
    cfg["require_existing_v2"] = True
    return cfg


def device_descriptor(path: Path) -> IndexRegionDevice:
    with path.open("rb") as file:
        header = file.read(BLOCK)
        stat = os.fstat(file.fileno())
    if header[:8] != b"NIXLG3F2":
        raise AssertionError("expected an initialized v2 disk")
    capacity, unit, minimum = struct.unpack_from("<QQQ", header, 40)
    key_bytes = struct.unpack_from("<I", header, 72)[0]
    units, snapshot, offset = struct.unpack_from("<QQQ", header, 88)
    return {
        "identity": struct.pack("<8sB7xQQ", b"G3DVID01", 1, stat.st_dev, stat.st_ino),
        "incarnation": header[16:32],
        "capacity_bytes": capacity,
        "unit_bytes": unit,
        "min_object_bytes": minimum,
        "max_key_bytes": key_bytes,
        "data_units": units,
        "snapshot_region_bytes": snapshot,
        "data_offset": offset,
    }


def align_page(size: int) -> int:
    return (size + BLOCK - 1) // BLOCK * BLOCK


@contextmanager
def region_descriptor(
    path: Path, namespace: str = NAMESPACE, *, seal: bool = True
) -> Iterator[IndexRegionDescriptor]:
    device = device_descriptor(path)
    mappings = align_page(BLOCK + 256)
    protections = align_page(mappings + device["data_units"] * 640)
    length = align_page(protections + device["data_units"] * 64)
    if os.getenv("SSD_POOLING_TEST_LIVE_REGION") == "1":
        length = live_index_region_bytes([device["data_units"]])

    fd = os.memfd_create("index-region-smoke", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        os.ftruncate(fd, length)
        if seal:
            fcntl.fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW)
        yield {
            "fd": fd,
            "offset": 0,
            "length": length,
            "group": b"index-region-smoke",
            "namespace": namespace.encode(),
            "compatibility_digest": bytes([7]) * 32,
            "devices": [device],
        }
    finally:
        os.close(fd)


def descriptor_count(target: str) -> int:
    count = 0
    for path in Path("/proc/self/fd").iterdir():
        try:
            count += os.readlink(path) == target
        except FileNotFoundError:
            continue
    return count


class IndexRegionTest(unittest.TestCase):
    def test_failed_attach_preserves_media_and_descriptors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            disk = Path(directory) / "region.v2"
            cfg = empty_disk(disk)
            media = disk.read_bytes()
            for failure in ("unsealed", "length", "assignment", "populated"):
                with (
                    self.subTest(failure=failure),
                    region_descriptor(disk, seal=failure != "unsealed") as descriptor,
                ):
                    fd = descriptor["fd"]
                    if failure == "length":
                        descriptor["length"] = BLOCK
                    elif failure == "assignment":
                        descriptor["devices"][0]["incarnation"] = bytes([3]) * 16
                    elif failure == "populated":
                        os.pwrite(fd, b"G3REGN01", 0)
                    header = os.pread(fd, BLOCK, 0)
                    target = os.readlink(f"/proc/self/fd/{fd}")
                    rd_count = descriptor_count(target)
                    ssd_count = descriptor_count(str(disk))
                    with self.assertRaises((RuntimeError, ValueError)):
                        with closing(Agent(cfg, index_region=descriptor)):
                            self.fail("invalid region was accepted")
                    self.assertEqual(descriptor_count(target), rd_count)
                    self.assertEqual(descriptor_count(str(disk)), ssd_count)
                    self.assertEqual(os.pread(fd, BLOCK, 0), header)
                    self.assertEqual(disk.read_bytes(), media)

    def test_fresh_region_keeps_payload_and_releases_owner_on_close(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            disk = Path(directory) / "region.v2"
            cfg = empty_disk(disk)
            inspect = -1
            try:
                with region_descriptor(disk) as descriptor:
                    inspect = os.dup(descriptor["fd"])
                    agent = Agent(cfg, index_region=descriptor)
                target = os.readlink(f"/proc/self/fd/{inspect}")
                self.assertEqual(descriptor_count(target), 2)
                with closing(agent):
                    buffer = ctypes.create_string_buffer(2 * BLOCK)
                    address = ctypes.addressof(buffer)
                    agent.register_memory([(address, 2 * BLOCK, 0)])
                    buffer.raw = PAYLOAD + b"\xa5" * BLOCK
                    store: ObjectDescriptor = {
                        "namespace": NAMESPACE,
                        "key": b"mapped",
                        "buffer": (address, BLOCK, 0),
                    }
                    self.assertEqual(
                        completed(agent, agent.batch_store([store]))["status"],
                        "SUCCESS",
                    )
                    self.assertIs(agent.local_contains(NAMESPACE, b"mapped"), True)
                    self.assertIs(agent.local_contains(NAMESPACE, b"missing"), False)
                    exists = completed(
                        agent,
                        agent.batch_exists(
                            [
                                {"namespace": NAMESPACE, "key": b"mapped"},
                                {"namespace": NAMESPACE, "key": b"missing"},
                            ]
                        ),
                    )
                    statuses = {
                        key: result["status"] for (_, key), result in exists["objects"]
                    }
                    self.assertEqual(
                        statuses, {b"mapped": "SUCCESS", b"missing": "NOT_FOUND"}
                    )
                    with self.assertRaises((RuntimeError, ValueError)):
                        agent.close("DISCARD")
                    load: ObjectDescriptor = {
                        "namespace": NAMESPACE,
                        "key": b"mapped",
                        "buffer": (address + BLOCK, BLOCK, 0),
                    }
                    self.assertEqual(
                        completed(agent, agent.batch_load([load]))["status"], "SUCCESS"
                    )
                    self.assertEqual(buffer.raw[BLOCK:], PAYLOAD)
                self.assertEqual(descriptor_count(target), 1)
                self.assertEqual(os.pread(inspect, 8, 0), b"G3REGN01")
                word = int.from_bytes(os.pread(inspect, 8, 16), "little")
                self.assertGreater(word, 1)
                self.assertEqual(word & 1, 0)
                self.assertEqual(int.from_bytes(os.pread(inspect, 8, 640), "little"), 1)
            finally:
                if inspect >= 0:
                    os.close(inspect)

    def test_lru_and_concurrent_local_membership_match_disk_only(self) -> None:
        outcomes = []
        for mapped in (False, True):
            with (
                self.subTest(mapped=mapped),
                tempfile.TemporaryDirectory() as directory,
            ):
                disk = Path(directory) / "region.v2"
                cfg = empty_disk(disk, 16 * BLOCK)
                cfg["eviction_policy"] = {"type": "LRU", "low_watermark": 1.0}
                capacity = device_descriptor(disk)["data_units"]
                holder = region_descriptor(disk) if mapped else nullcontext(None)
                with (
                    holder as region,
                    closing(Agent(cfg, index_region=region)) as agent,
                ):
                    buffer = ctypes.create_string_buffer(BLOCK)
                    address = ctypes.addressof(buffer)
                    agent.register_memory([(address, BLOCK, 0)])
                    keys = [f"key-{index}".encode() for index in range(capacity + 1)]

                    def store(index: int) -> None:
                        buffer.raw = bytes([index]) * BLOCK
                        item: ObjectDescriptor = {
                            "namespace": NAMESPACE,
                            "key": keys[index],
                            "buffer": (address, BLOCK, 0),
                        }
                        result = completed(agent, agent.batch_store([item]))
                        self.assertEqual(result["status"], "SUCCESS")

                    for index in range(capacity):
                        store(index)
                    first = keys[0]
                    seen_present = Event()
                    seen_absent = Event()
                    stop = Event()

                    def observe() -> None:
                        while not stop.is_set():
                            present = agent.local_contains(NAMESPACE, first)
                            if present is True:
                                seen_present.set()
                            elif present is False:
                                seen_absent.set()
                            stop.wait(0.0002)

                    with ThreadPoolExecutor(max_workers=1) as readers:
                        observation = readers.submit(observe)
                        try:
                            self.assertTrue(seen_present.wait(3))
                            store(capacity)
                            self.assertTrue(seen_absent.wait(3))
                        finally:
                            stop.set()
                        observation.result(timeout=3)

                    presence = [agent.local_contains(NAMESPACE, key) for key in keys]
                    self.assertEqual(presence, [False] + [True] * capacity)
                    outcomes.append(presence)
                    buffer.raw = b"\xa5" * BLOCK
                    item: ObjectDescriptor = {
                        "namespace": NAMESPACE,
                        "key": keys[-1],
                        "buffer": (address, BLOCK, 0),
                    }
                    self.assertEqual(
                        completed(agent, agent.batch_load([item]))["status"], "SUCCESS"
                    )
                    self.assertEqual(buffer.raw, bytes([capacity]) * BLOCK)
        self.assertEqual(outcomes[0], outcomes[1])


if __name__ == "__main__":
    unittest.main()
