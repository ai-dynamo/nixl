# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End to end: two processes, A stores a key, B loads it, both only use nixlSsdPoolingAgent + ETCD.

Usage: test_e2e_etcd.py <e2e_client> [etcd binary]
"""

import os
import queue
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import IO, Optional


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


def reader(stream: IO[str], lines: "queue.Queue[str]") -> None:
    for line in stream:
        lines.put(line.rstrip())


def expect_line(lines: "queue.Queue[str]", prefix: str, timeout: float) -> str:
    deadline = time.monotonic() + timeout
    seen = []
    while time.monotonic() < deadline:
        try:
            line = lines.get(timeout=0.2)
        except queue.Empty:
            continue
        seen.append(line)
        if line.startswith(prefix):
            return line
    raise AssertionError(f"no {prefix!r} line; output: {seen}")


def start_etcd(etcd: str, directory: str) -> "tuple[subprocess.Popen[bytes], str]":
    """Start a single-member ETCD in `directory`; returns the process and its client URL."""
    client_url = f"http://127.0.0.1:{free_port()}"
    peer_url = f"http://127.0.0.1:{free_port()}"
    server = subprocess.Popen(
        [
            etcd,
            "--name",
            "e2e",
            "--data-dir",
            f"{directory}/etcd",
            "--listen-client-urls",
            client_url,
            "--advertise-client-urls",
            client_url,
            "--listen-peer-urls",
            peer_url,
            "--initial-advertise-peer-urls",
            peer_url,
            "--initial-cluster",
            f"e2e={peer_url}",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return server, client_url


def main() -> None:
    client = str(Path(sys.argv[1]).resolve())
    etcd = sys.argv[2] if len(sys.argv) > 2 else shutil.which("etcd")
    if etcd is None:
        sys.exit(
            "etcd is not installed; install it or pass its path as the second argument"
        )
    with tempfile.TemporaryDirectory() as directory:
        server, client_url = start_etcd(etcd, directory)
        env = dict(os.environ, NIXL_ETCD_NAMESPACE=f"/nixl/e2e-{os.getpid()}")
        storer: Optional["subprocess.Popen[str]"] = None
        try:
            time.sleep(1)
            common = ["--etcd", client_url, "--key", "keyA"]
            storer = subprocess.Popen(
                [
                    client,
                    "store",
                    "--name",
                    "client-a",
                    "--disk",
                    f"{directory}/a.g3",
                    *common,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                env=env,
            )
            assert storer.stdout is not None
            lines: "queue.Queue[str]" = queue.Queue()
            threading.Thread(
                target=reader, args=(storer.stdout, lines), daemon=True
            ).start()
            expect_line(lines, "STORED keyA", 60)
            # Client A is still running. Client B is a separate process that only knows ETCD.
            loader = subprocess.run(
                [client, "load", "--name", "client-b", "--timeout", "30", *common],
                capture_output=True,
                text=True,
                timeout=90,
                env=env,
            )
            assert loader.returncode == 0, loader.stdout + loader.stderr
            assert "FOUND keyA at client-a" in loader.stdout, loader.stdout
            assert "LOADED keyA" in loader.stdout, loader.stdout
            assert storer.stdin is not None
            storer.stdin.close()
            assert storer.wait(timeout=30) == 0
        finally:
            if storer is not None and storer.poll() is None:
                storer.kill()
            server.terminate()
            server.wait()


if __name__ == "__main__":
    main()
