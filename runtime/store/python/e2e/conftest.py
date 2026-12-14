# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit real Manager/NSClient processes; no peer or storage substitution."""

import contextlib
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

from ._nixl_runtime import _has_nixl_library


def _wait(probe, child, log):
    deadline = time.monotonic() + 30
    while True:
        value = probe()
        if value:
            return value
        assert child.poll() is None, log.read_text(errors="replace")
        if time.monotonic() >= deadline:
            pytest.fail(f"startup deadline: {log.read_text(errors='replace')}")
        time.sleep(0.02)


def _stop(child, log, *, signal=True, expected=0):
    if signal and child.poll() is None:
        child.terminate()
    try:
        status = child.wait(timeout=30)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=5)
        pytest.fail(f"shutdown deadline: {log.read_text(errors='replace')}")
    if status != expected:
        pytest.fail(f"service exit {status}: {log.read_text(errors='replace')}")


@pytest.fixture
def real_store(tmp_path):
    binaries = os.environ.get("NIXL_STORE_E2E_BIN_DIR")
    assert binaries, "set NIXL_STORE_E2E_BIN_DIR for real-service tests"
    binaries = Path(binaries).resolve()
    logs = Path(os.environ.get("NIXL_STORE_E2E_LOG_DIR", tmp_path)) / tmp_path.name
    logs.mkdir(parents=True, exist_ok=True)
    manager_log, client_log = logs / "manager.log", logs / "nsclient.log"
    env = dict(os.environ, RUST_LOG="debug", NO_COLOR="1")
    with contextlib.ExitStack() as files:

        def spawn(binary, args, log):
            output = files.enter_context(log.open("w"))
            return subprocess.Popen(
                [str(binaries / binary), *args],
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                env=env,
            )

        manager = spawn("nixl-store-manager", ["--listen", "127.0.0.1:0"], manager_log)
        client = None
        registered = False
        try:

            def address():
                plain = re.sub(
                    r"\x1b\[[0-9;]*m", "", manager_log.read_text(errors="replace")
                )
                return re.search(r"listen_addr=(127\.0\.0\.1:[0-9]+)", plain)

            endpoint = _wait(address, manager, manager_log).group(1)
            # Keep the Unix socket short even if the checkout and test paths are long.
            directory = files.enter_context(tempfile.TemporaryDirectory(dir="/tmp"))
            socket = os.path.join(directory, "store.sock")
            client = spawn(
                "nixl-store-nsclient",
                ["--manager", endpoint, "--socket", socket, "--shutdown-grace", "5"],
                client_log,
            )
            _wait(lambda: Path(socket).exists(), client, client_log)
            registered = True
            mappings = Path(f"/proc/{client.pid}/maps").read_text()
            assert _has_nixl_library(mappings), "real NIXL must be loaded"
            assert "libucp" in mappings, "the real UCX backend must be loaded"
            yield socket
            assert manager.poll() is None, manager_log.read_text(errors="replace")
            assert client.poll() is None, client_log.read_text(errors="replace")
        finally:
            try:
                if client is not None:
                    _stop(client, client_log)
            finally:
                if registered:
                    # Current native policy: registered peer loss stops Manager.
                    # Assert this specific failure; do not claim clean deployment shutdown.
                    _stop(manager, manager_log, signal=False, expected=1)
                    message = manager_log.read_text(errors="replace")
                    assert "registered peer" in message and "disconnected" in message
                else:
                    _stop(manager, manager_log)
