# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure /dev/shm with five NIXL agents alive, each with four UCX workers."""

import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

AGENTS = 5
WORKERS = 4
MIB = 1024 * 1024


def start_agent(ready: Path) -> None:
    from nixl_cu13 import nixl_agent, nixl_agent_config

    agent = nixl_agent(f"ucx-probe-{ready.stem}", nixl_agent_config(backends=[]))
    agent.create_backend("UCX", {"num_workers": str(WORKERS)})
    ready.touch()
    sys.stdin.read()  # Keep all backends alive until the parent measures /dev/shm.


def measure() -> int:
    usage = shutil.disk_usage("/dev/shm")
    print(
        f"/dev/shm: {usage.total / MIB:.2f} MiB total, "
        f"{usage.used / MIB:.2f} MiB used, {usage.free / MIB:.2f} MiB free",
        flush=True,
    )
    return usage.used


def probe() -> int:
    baseline = measure()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        processes = []
        try:
            for index in range(AGENTS):
                ready = root / f"{index}.ready"
                log = root / f"{index}.log"
                with log.open("w") as output:
                    process = subprocess.Popen(
                        [sys.executable, "-u", __file__, str(ready)],
                        stdin=subprocess.PIPE,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                    )
                processes.append((process, ready, log))

            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if all(
                    ready.exists() or process.poll() is not None
                    for process, ready, _ in processes
                ):
                    break
                time.sleep(0.05)

            live = sum(
                ready.exists() and process.poll() is None
                for process, ready, _ in processes
            )
            print(f"Live UCX agents after startup: {live}/{AGENTS}", flush=True)
            populated = measure()
            print(f"Additional /dev/shm used: {(populated - baseline) / MIB:.2f} MiB")
        finally:
            for process, _, _ in processes:
                if process.stdin is not None:
                    process.stdin.close()
            for process, _, _ in processes:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

        success = live == AGENTS
        for index, (process, _, path) in enumerate(processes):
            log = path.read_text(errors="replace")
            workers = log.count("created ucp worker")
            posix = log.count("using posix/memory")
            print(
                f"Agent {index}: exit={process.returncode}, "
                f"UCX workers={workers}, POSIX interfaces={posix}"
            )
            if process.returncode != 0 or workers != WORKERS or posix != WORKERS:
                success = False
                lines = log.splitlines()
                print("\n".join(line for line in lines if "ERROR" in line or "failed" in line))
                print("\n".join(lines[-12:]))
        return 0 if success else 1


if __name__ == "__main__":
    if len(sys.argv) == 2:
        start_agent(Path(sys.argv[1]))
    else:
        sys.exit(probe())
