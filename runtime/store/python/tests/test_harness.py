# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Failure paths must terminate tests and release their subprocesses."""

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("announce", [False, True])
def test_peer_startup_failure_stops_child_and_reader(
    tmp_path, monkeypatch, announce, peer_type
):
    executable = tmp_path / "unready-peer"
    executable.write_text(
        f"#!{sys.executable}\nimport time\n"
        + ('print("NOT_READY", flush=True)\n' if announce else "")
        + "time.sleep(60)\n"
    )
    executable.chmod(0o700)
    monkeypatch.setenv("NSCONNECTOR_TEST_PEER", str(executable))
    peer = peer_type.__new__(peer_type)
    try:
        with pytest.raises(AssertionError if announce else pytest.fail.Exception):
            peer.__init__(tmp_path)
        assert peer.child.poll() is not None
        assert not peer.reader.is_alive()
        assert all(
            stream.closed
            for stream in (peer.child.stdin, peer.child.stdout, peer.stderr)
        )
    finally:
        peer.stop()


@pytest.mark.parametrize("failure", ["assertion", "pytest"])
def test_signal_helper_failure_is_reported_without_hanging(tmp_path, failure):
    script = """
import pathlib, sys, threading
import pytest
sys.path.insert(0, str(pathlib.Path("python/tests").resolve()))
import conftest, test_buffers
original = threading.Event.wait
def fail(self, timeout=None):
    if timeout == 3:
        if sys.argv[2] == "assertion":
            raise AssertionError("injected helper failure")
        pytest.fail("injected helper failure")
    return original(self, timeout)
threading.Event.wait = fail
peer = conftest.Peer(pathlib.Path(sys.argv[1]), "pin-read")
try:
    with pytest.raises(AssertionError, match="injected helper failure"):
        test_buffers.test_signal_wait_retains_direct_export_until_native_readiness(
            lambda *args: peer, batch=False)
    print("helper failure reported", flush=True)
finally:
    peer.stop()
"""
    child = subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path), failure],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
        cwd=Path(__file__).resolve().parents[2],
    )
    try:
        try:
            output, _ = child.communicate(timeout=12)
        except subprocess.TimeoutExpired:
            pytest.fail("signal helper failure left the native read blocked")
        assert child.returncode == 0, output
        assert "helper failure reported" in output
    finally:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.communicate(timeout=5)


@pytest.mark.parametrize("runner", ["e2e", "msrv"])
def test_runner_exits_at_realpath_failure(tmp_path, runner):
    for command, status in [
        ("rustc", 0),
        ("cargo", 0),
        ("realpath", 73),
        ("mkdir", 74),
    ]:
        executable = tmp_path / command
        executable.write_text(f"#!/bin/sh\nexit {status}\n")
        executable.chmod(0o700)
    result = subprocess.run(
        [
            "bash",
            str(
                Path(__file__).resolve().parents[2] / f"scripts/test-python-{runner}.sh"
            ),
        ],
        env=dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}"),
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 73, result.stderr
