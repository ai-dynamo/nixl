# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real Store scenarios under the cross-host fixture."""

import hashlib
import os

import nixl_store as ns
import pytest

KEY = b"two-node\0\xff"
TAIL = b"?" * 13


def assert_read(remote, key, value):
    target = bytearray(b"?" * (len(value) + len(TAIL)))
    result = remote.get(key, target)
    assert result.status == ns.Status.COMPLETED
    assert result.destination_state == ns.DestinationState.COMPLETE
    assert result.bytes_copied == len(value)
    assert target[: len(value)] == value
    assert target[len(value) :] == TAIL
    return hashlib.sha256(target[: len(value)]).hexdigest()


def test_cross_host_put_get(cross_host_store):
    run = cross_host_store.layout.run
    payload = bytes(range(256)) * 17 + hashlib.sha256(run.encode()).digest()
    assert cross_host_store.local.put(KEY, payload).status == ns.Status.COMPLETED

    remote = cross_host_store.start_remote()
    digest = assert_read(remote, KEY, payload)
    cross_host_store.summary = {
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "ci_job_id": os.environ.get("CI_JOB_ID"),
        "writer": cross_host_store.layout.hosts[0],
        "reader": cross_host_store.layout.hosts[1],
        "bytes": len(payload),
        "sha256": digest,
    }


def test_cross_host_upsert_and_clear(cross_host_store):
    original = b"original\x00\xff"
    replacement = b"a longer replacement\x00\xfe"
    local = cross_host_store.local
    assert local.put(KEY, original).status == ns.Status.COMPLETED

    remote = cross_host_store.start_remote()
    assert_read(remote, KEY, original)
    assert local.upsert(KEY, replacement).status == ns.Status.COMPLETED
    assert remote.size_query(KEY) == len(replacement)
    assert_read(remote, KEY, replacement)

    assert local.clear(KEY).wait(5) == ns.Status.COMPLETED
    target = bytearray(b"?" * len(replacement))
    result = remote.get(KEY, target)
    assert result.status == ns.Status.MISSING_KEY
    assert result.destination_state == ns.DestinationState.UNTOUCHED
    assert target == b"?" * len(replacement)
    with pytest.raises(ns.StoreError) as error:
        remote.size_query(KEY)
    assert error.value.status == ns.Status.MISSING_KEY
