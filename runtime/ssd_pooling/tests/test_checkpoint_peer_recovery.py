# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recover a v2 checkpoint after SIGKILL and serve it from a disk-only Agent."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from endpoint_json import endpoint_from_json, endpoint_to_json, peers_to_json
from peer_fixture import PeerProcessTestCase

from nixl.ssd_pooling import (
    Agent,
    AgentConfig,
    BatchResult,
    BufferDescriptor,
    TransferHandle,
)

BLOCK = 4096
OWNER = "recovered-source"
READER = "checkpoint-reader"
KEYS = (b"checkpointed", b"after-checkpoint", b"never-stored")
PAYLOAD = bytes(range(256)) * (BLOCK // 256)
SENTINEL = b"\xa5" * BLOCK


def config(disk: Path, *, create: bool) -> AgentConfig:
    return {
        "name": OWNER,
        "direct_io": False,
        "staging_slot_bytes": 2 * BLOCK,
        "disk_snapshot_interval_ms": 3_600_000,
        "clean_start": False,
        "ephemeral_index": False,
        "replay_existing_keys": False,
        "placement_policy": {"type": "ALWAYS_LOCAL"},
        "disks": [{"path": str(disk), "create": create, "capacity_bytes": 1 << 20}],
    }


def completed(agent: Agent, handle: TransferHandle) -> BatchResult:
    deadline = time.monotonic() + 8
    while agent.poll(handle) == "IN_PROG":
        if time.monotonic() >= deadline:
            raise TimeoutError(f"batch {handle} did not finish")
        time.sleep(0.001)
    try:
        return agent.get_results(handle)
    finally:
        agent.release(handle)


def report(**event: object) -> None:
    print(json.dumps(event, sort_keys=True), flush=True)


def writer(disk: Path) -> None:
    buffer = ctypes.create_string_buffer(PAYLOAD, BLOCK)
    descriptor: BufferDescriptor = (ctypes.addressof(buffer), BLOCK, 0)
    agent = Agent(config(disk, create=True))
    try:
        agent.register_memory([descriptor])
        first = completed(
            agent, agent.batch_store([{"key": KEYS[0], "buffer": descriptor}])
        )
        if first["status"] != "SUCCESS":
            raise RuntimeError(first)
        agent.checkpoint()
        report(checkpointed=True)
        if sys.stdin.readline().strip() != "store":
            raise RuntimeError("expected post-checkpoint store command")
        buffer.raw = b"b" * BLOCK
        second = completed(
            agent, agent.batch_store([{"key": KEYS[1], "buffer": descriptor}])
        )
        if second["status"] != "SUCCESS":
            raise RuntimeError(second)
        live = completed(agent, agent.batch_exists([{"key": key} for key in KEYS]))
        report(
            live_statuses={
                key.decode(): item["status"] for (_, key), item in live["objects"]
            }
        )
        sys.stdin.readline()  # The parent kills the writer while it is here.
    finally:
        agent.close()


def source(disk: Path, reader_endpoint: str) -> None:
    started = time.monotonic_ns()
    agent = Agent(config(disk, create=False))
    open_ns = time.monotonic_ns() - started
    try:
        started = time.monotonic_ns()
        agent.register_memory([])
        register_ns = time.monotonic_ns() - started
        agent.add_peer(READER, endpoint_from_json(json.loads(reader_endpoint)))
        report(
            pid=os.getpid(),
            endpoint=endpoint_to_json({"transfer": agent.info()["transfer"]}),
        )
        for cmd in sys.stdin:
            if cmd.strip() == "get_peers":
                print(json.dumps(peers_to_json(agent.get_peers())), flush=True)
            elif cmd.strip() == "metrics":
                report(open_ns=open_ns, register_ns=register_ns)
            elif cmd.strip() == "close":
                break
    finally:
        agent.close()


def read_authorities(disk: Path) -> bytes:
    with disk.open("rb") as image:
        return image.read(3 * BLOCK)


class CheckpointPeerRecoveryTest(PeerProcessTestCase):
    def test_checkpoint_cutoff_without_replay(self) -> None:
        for attempt in range(2):
            with self.subTest(attempt=attempt), TemporaryDirectory() as directory:
                self.check_cutoff(Path(directory), attempt)

    def check_cutoff(self, directory: Path, attempt: int) -> None:
        disk = directory / "v2.bin"
        marker = directory / "unrelated"
        marker.write_bytes(SENTINEL)
        command = [sys.executable, str(Path(__file__).resolve())]
        process = subprocess.Popen(
            [*command, "writer", str(disk)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.addCleanup(self.stop_remote, process)
        self.assertEqual(self.read_remote(process), {"checkpointed": True})
        before = read_authorities(disk)
        self.assertEqual(before[:8], b"NIXLG3F2")
        self.assertIn(
            b"G3AUTH02", (before[BLOCK : BLOCK + 8], before[2 * BLOCK : 2 * BLOCK + 8])
        )
        disk_stat = disk.stat()

        assert process.stdin is not None
        process.stdin.write("store\n")
        process.stdin.flush()
        self.assertEqual(
            self.read_remote(process),
            {
                "live_statuses": {
                    KEYS[0].decode(): "SUCCESS",
                    KEYS[1].decode(): "SUCCESS",
                    KEYS[2].decode(): "NOT_FOUND",
                }
            },
        )
        process.kill()
        self.assertEqual(process.wait(timeout=8), -signal.SIGKILL)
        self.assertEqual(read_authorities(disk), before)

        buffer = ctypes.create_string_buffer(SENTINEL, BLOCK)
        descriptor: BufferDescriptor = (ctypes.addressof(buffer), BLOCK, 0)
        reader = Agent({"name": READER, "staging_slot_bytes": 2 * BLOCK})
        try:
            reader.register_memory([descriptor])
            reader_endpoint = json.dumps(
                endpoint_to_json({"transfer": reader.info()["transfer"]})
            )
            recovered, endpoint = self.spawn_remote(
                [*command, "source", str(disk), reader_endpoint]
            )
            try:
                reader.add_peer(OWNER, endpoint)
                self.wait_state(reader, OWNER, "connected")
                self.wait_remote_state(recovered, READER, "connected")
                self.assertEqual(read_authorities(disk), before)
                first_peer_read_ns = None
                for key, expected_status, expected_bytes in zip(
                    KEYS,
                    ("SUCCESS", "NOT_FOUND", "NOT_FOUND"),
                    (PAYLOAD, SENTINEL, SENTINEL),
                    strict=True,
                ):
                    buffer.raw = SENTINEL
                    started = time.monotonic_ns()
                    load = completed(
                        reader,
                        reader.batch_load(
                            [
                                {
                                    "key": key,
                                    "buffer": descriptor,
                                    "location_hints": [OWNER],
                                },
                            ]
                        ),
                    )
                    elapsed_ns = time.monotonic_ns() - started
                    self.assertEqual(load["status"], expected_status)
                    self.assertEqual(load["objects"][0][1]["status"], expected_status)
                    if expected_status == "SUCCESS":
                        self.assertEqual(load["objects"][0][1]["owner"], OWNER)
                        first_peer_read_ns = elapsed_ns
                    self.assertEqual(buffer.raw, expected_bytes)

                assert first_peer_read_ns is not None
                assert recovered.stdin is not None
                recovered.stdin.write("metrics\n")
                recovered.stdin.flush()
                report(
                    attempt=attempt,
                    authorities_sha256=hashlib.sha256(before).hexdigest(),
                    first_peer_read_ns=first_peer_read_ns,
                    **self.read_remote(recovered),
                )
            finally:
                self.stop_remote(recovered)
        finally:
            reader.close()

        reopened_stat = disk.stat()
        self.assertEqual(
            (reopened_stat.st_ino, reopened_stat.st_size),
            (disk_stat.st_ino, disk_stat.st_size),
        )
        self.assertEqual(read_authorities(disk), before)
        self.assertEqual(set(directory.iterdir()), {disk, marker})
        self.assertEqual(marker.read_bytes(), SENTINEL)


if __name__ == "__main__":
    mode, path, *args = sys.argv[1:]
    if mode == "writer":
        writer(Path(path))
    elif mode == "source":
        source(Path(path), *args)
    else:
        raise ValueError(mode)
