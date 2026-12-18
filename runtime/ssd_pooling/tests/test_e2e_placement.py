# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End to end: three processes with disks and placement policy RR, ETCD discovery only.

Each client stores six keys without location hints, waits a moment, asks through exists where
the keys are, and checks that they spread over all three nodes. Every client stays up as an
owner until all of them have checked.

Usage: test_e2e_placement.py <e2e_client> [etcd binary]
"""

import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import List, Set

from test_e2e_etcd import expect_line, reader, start_etcd

NAMES = ["client-a", "client-b", "client-c"]
KEYS_PER_CLIENT = 6


def main() -> None:
    client = str(Path(sys.argv[1]).resolve())
    etcd = sys.argv[2] if len(sys.argv) > 2 else shutil.which("etcd")
    if etcd is None:
        sys.exit(
            "etcd is not installed; install it or pass its path as the second argument"
        )
    placement = os.environ.get("E2E_PLACEMENT", "RR")
    with tempfile.TemporaryDirectory() as directory:
        server, client_url = start_etcd(etcd, directory)
        env = dict(os.environ, NIXL_ETCD_NAMESPACE=f"/nixl/e2e-place-{os.getpid()}")
        clients: List["subprocess.Popen[str]"] = []
        try:
            outputs: List["queue.Queue[str]"] = []
            for name in NAMES:
                process = subprocess.Popen(
                    [
                        client,
                        "place",
                        "--name",
                        name,
                        "--etcd",
                        client_url,
                        "--disk",
                        f"{directory}/{name}.g3",
                        "--placement",
                        placement,
                        "--peers",
                        str(len(NAMES) - 1),
                        "--count",
                        str(KEYS_PER_CLIENT),
                        "--timeout",
                        "60",
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                    env=env,
                )
                assert process.stdout is not None
                lines: "queue.Queue[str]" = queue.Queue()
                threading.Thread(
                    target=reader, args=(process.stdout, lines), daemon=True
                ).start()
                clients.append(process)
                outputs.append(lines)
            checked: Set[str] = set()
            deadline = time.monotonic() + 120
            while len(checked) < len(NAMES):
                assert time.monotonic() < deadline, f"only {sorted(checked)} checked"
                for name, process, lines in zip(NAMES, clients, outputs):
                    # A client that failed its check exits; do not wait for the others.
                    assert process.poll() in (
                        None,
                        0,
                    ), f"{name} failed: {process.poll()}"
                    try:
                        line = expect_line(lines, f"CHECKED {name} ", 0.5)
                    except AssertionError:
                        continue
                    assert set(line.split()[2].split(",")) == set(NAMES), line
                    checked.add(name)
            for process in clients:
                assert process.stdin is not None
                process.stdin.close()
            for process in clients:
                assert process.wait(timeout=30) == 0
        finally:
            for process in clients:
                if process.poll() is None:
                    process.kill()
            server.terminate()
            server.wait()


if __name__ == "__main__":
    main()
