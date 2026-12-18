# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a test command against real TCPStore servers; PyTorch stays in a separate process."""

from __future__ import annotations

import importlib
import os
import select
import subprocess
import sys
from datetime import timedelta


def serve(backend: str) -> int:
    try:
        distributed = importlib.import_module("torch.distributed")
    except ImportError:
        print(
            "TCPStore test needs PyTorch in NIXL_SSD_POOLING_TCPSTORE_PYTHON",
            file=sys.stderr,
        )
        return 1
    store = distributed.TCPStore(
        "127.0.0.1",
        0,
        None,
        True,
        timedelta(seconds=10),
        wait_for_workers=False,
        use_libuv=backend == "libuv",
    )
    print(store.port, flush=True)
    sys.stdin.read()
    return 0


def start_server(backend: str) -> tuple[subprocess.Popen[str], int]:
    """Start a TCPStore server process on a free port (picked by the server itself).

    Returns the process and the port. Closing its stdin stops it (`stop_server`).
    """
    python = os.environ.get("NIXL_SSD_POOLING_TCPSTORE_PYTHON", sys.executable)
    server = subprocess.Popen(
        [python, __file__, "--serve", backend],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert server.stdout is not None
        ready, _, _ = select.select([server.stdout], [], [], 60)
        if not ready:
            raise TimeoutError("TCPStore server did not start in 60 seconds")
        line = server.stdout.readline()
        if not line:
            raise RuntimeError(f"TCPStore server exited with {server.wait(timeout=10)}")
        return server, int(line)
    except BaseException:
        stop_server(server)
        raise


def stop_server(server: subprocess.Popen[str]) -> None:
    if server.stdin is not None:
        server.stdin.close()
    try:
        server.wait(timeout=10)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()
    if server.stdout is not None:
        server.stdout.close()


def run(command: list[str], backend: str) -> int:
    try:
        server, port = start_server(backend)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1
    try:
        env = dict(os.environ, NIXL_SSD_POOLING_TCPSTORE_PORT=str(port))
        print(f"TCPStore {backend}: {command}", flush=True)
        return subprocess.run(command, env=env, timeout=90).returncode
    finally:
        stop_server(server)


def main() -> int:
    if sys.argv[1] == "--serve":
        return serve(sys.argv[2])
    for backend in ("libuv", "legacy"):
        result = run(sys.argv[1:], backend)
        if result:
            return result
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
