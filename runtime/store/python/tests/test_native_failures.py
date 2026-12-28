# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native failures run in disposable interpreters with bounded Rust peers."""

import subprocess
import sys
from pathlib import Path

import nixl_store as ns
import pytest

from .native_failure_cases import (
    check_batch_eof_preserves_item_outcomes,
    check_eof_copy_disposition,
    check_grant_refusal,
    check_missing_service,
)


def run_peer(directory, scenario, case):
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("native_failure_cases.py")),
            case.__name__,
            str(directory),
            scenario,
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "scenario",
    [
        "bad-region",
        "bad-epoch",
        "bad-range",
        "bad-direction",
        "bad-overflow",
        "oversized-get",
    ],
)
def test_native_grant_refusals_preserve_untouched_buffers(tmp_path, scenario):
    run_peer(
        tmp_path,
        scenario,
        check_grant_refusal,
    )


@pytest.mark.parametrize("scenario", ["after-copy", "unhinted-get"])
def test_native_eof_preserves_copy_disposition(tmp_path, scenario):
    run_peer(
        tmp_path,
        scenario,
        check_eof_copy_disposition,
    )


def test_native_batch_eof_preserves_item_outcomes(tmp_path):
    run_peer(tmp_path, "batch-order", check_batch_eof_preserves_item_outcomes)


def test_native_commit_rejection_preserves_old_value(peer_factory):
    peer = peer_factory("reject-upsert")
    store = ns.Connector.connect(peer.socket, b"tenant")
    assert store.upsert(b"seed", b"replacement").status == ns.Status.COMMIT_REJECTED
    peer.done(1)
    target = bytearray(4)
    assert store.get(b"seed", target).status == ns.Status.COMPLETED
    assert target == b"\x00\xff\x02\x03"
    peer.done(2)
    store.close()


def test_production_import_without_nixl_paths_never_selects_fallback(tmp_path):
    import os

    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"LD_LIBRARY_PATH", "NIXL_PLUGIN_DIR", "NIXL_LIBS", "PYTHONPATH"}
    }
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("native_failure_cases.py")),
            check_missing_service.__name__,
            str(tmp_path / "missing.sock"),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
