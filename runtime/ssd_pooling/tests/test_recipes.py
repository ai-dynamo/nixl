# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The recipes of examples/recipes run as separate processes against one etcd
(fern/docs/pages/user-guide/nixl-ssd-pooling/recipes/index.md)."""

from __future__ import annotations

import ast
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

from isolated import isolated_only
from test_etcd import EtcdServerTestCase

RECIPES = Path(__file__).resolve().parent.parent / "examples" / "recipes"


def results(output: list[str]) -> list[str]:
    """The result lines of a script (UCX may log its own lines, for example to stderr)."""
    return [
        line
        for line in output
        if line.startswith(
            ("SET ", "GET ", "DEL ", "REPLAYED ", "STORED ", "  STORED ")
        )
    ]


@isolated_only
class RecipesTest(EtcdServerTestCase):
    """Each test starts its processes by name; the scripts keep their disk in /tmp/ssd_pooling-<name>.bin."""

    def agent_name(self, prefix: str) -> str:
        name = f"{prefix}-{uuid.uuid4().hex[:8]}"
        self.addCleanup(Path(f"/tmp/ssd_pooling-{name}.bin").unlink, missing_ok=True)
        return name

    def etcd_args(self, script: str) -> list[str]:
        """The recipe "kvcr" has no etcd: its agents exchange their metadata through files."""
        return [] if script == "kvcr.py" else ["--etcd", self.provider["hosts"][0]]

    def spawn(self, script: str, *args: str) -> subprocess.Popen[str]:
        """Start a recipe; its stdin stays open until stop(): the script serves until EOF."""
        process = subprocess.Popen(
            [
                sys.executable,
                str(RECIPES / script),
                *self.etcd_args(script),
                *args,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            # A script prints `serving` and waits: its output must not sit in a pipe buffer.
            env=dict(os.environ, PYTHONUNBUFFERED="1"),
        )
        self.addCleanup(self.stop, process)
        return process

    def stop(self, process: subprocess.Popen[str]) -> None:
        if process.stdin is not None and not process.stdin.closed:
            process.stdin.close()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    def lines(self, process: subprocess.Popen[str]) -> list[str]:
        """Read the output of `process` until the script prints `serving` (it then waits)."""
        found: queue.Queue[str | None] = queue.Queue()

        def read() -> None:
            assert process.stdout is not None
            for line in process.stdout:
                found.put(line.rstrip())
            found.put(None)

        threading.Thread(target=read, daemon=True).start()
        output: list[str] = []
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            try:
                line = found.get(timeout=1)
            except queue.Empty:
                continue
            if line is None:
                raise self.failureException(
                    f"the script ended without 'serving'; output: {output}"
                )
            if line.startswith("serving"):
                return results(output)
            output.append(line)
        raise self.failureException(f"no 'serving' line; output: {output}")

    def run_to_end(self, script: str, *args: str) -> list[str]:
        """Run a recipe whose stdin is closed (so it does not serve) and return its lines."""
        done = subprocess.run(
            [
                sys.executable,
                str(RECIPES / script),
                *self.etcd_args(script),
                *args,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return results(done.stdout.splitlines())

    def test_blackbox_loads_without_hints_from_another_process(self) -> None:
        writer = self.agent_name("writer")
        process = self.spawn("blackbox.py", "--role", "store", "--name", writer)
        sets = self.lines(process)
        self.assertEqual(sets, [f"SET key-{n} -> {writer}" for n in range(4)])
        gets = self.run_to_end(
            "blackbox.py", "--role", "load", "--name", self.agent_name("reader")
        )
        self.assertEqual(gets, [f"GET key-{n} <- {writer}" for n in range(4)])

    def test_indexed_deletes_and_reads_with_the_owner_as_hint(self) -> None:
        node, client = self.agent_name("node"), self.agent_name("client")
        self.lines(self.spawn("indexed.py", "--name", node, "--count", "0"))
        output = self.run_to_end("indexed.py", "--name", client, "--peers", "1")

        stored = [line for line in output if line.startswith("SET ")]
        self.assertEqual(len(stored), 40)
        deleted: set[int] = set()
        for line in output:
            match = re.match(r"DEL (\[.*\]) on", line)
            if match:
                deleted.update(ast.literal_eval(match.group(1)))
        self.assertTrue(deleted, "the disks fill up, so the client must delete")

        loaded = {
            int(m.group(1)): m.group(2)
            for line in output
            if (m := re.fullmatch(r"GET key-(\d+) <- (\S+)", line))
        }
        self.assertEqual(set(loaded), set(range(40)) - deleted)
        # The emptiest agent is chosen each time: both agents hold keys.
        self.assertEqual(set(loaded.values()), {node, client})

    def test_kvcr_spills_replays_and_loads_from_the_owner_with_hints(self) -> None:
        shared = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, shared, ignore_errors=True)
        owner, reader = self.agent_name("owner"), self.agent_name("reader")
        keys = [f"{n:02x}" * 16 for n in range(4)]
        # The owner spills four blocks: the store result and the STORED callback of each.
        process = self.spawn(
            "kvcr.py", "--role", "store", "--name", owner, "--dir", shared
        )
        output = self.lines(process)
        self.assertEqual(output[0], "REPLAYED 0")
        self.assertEqual(output[1:5], [f"SET {key} -> {owner}" for key in keys])
        self.assertEqual(output[5], "STORED 4")
        # The reader (own disk, empty) names itself first and the owner second in the hints.
        gets = self.run_to_end(
            "kvcr.py", "--role", "load", "--name", reader, "--dir", shared
        )
        self.assertEqual(gets[1:], [f"GET {key} <- {owner}" for key in keys])
        self.stop(process)
        # A restarted owner (same disk) replays its keys to the callback before it serves.
        replay = self.run_to_end(
            "kvcr.py",
            "--role",
            "store",
            "--name",
            owner,
            "--count",
            "0",
            "--dir",
            shared,
        )
        self.assertEqual(replay[0], "REPLAYED 4")
        self.assertEqual(replay[1:5], [f"  STORED {key} on {owner}" for key in keys])
