# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import time
import uuid

import numpy as np
import pytest

from nixl import _bindings, nixl_agent, nixl_agent_config


def _register(agent, buffer):
    return agent.register_memory([(buffer.ctypes.data, buffer.nbytes, 0, b"")], "DRAM")


def _wait_for(predicate):
    deadline = time.monotonic() + 10
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail("Timed out waiting for native NIXL progress")
        time.sleep(0.001)


@pytest.mark.parametrize("prepared", [False, True], ids=["direct", "prepared"])
def test_native_empty_notifications(prepared):
    cfg = nixl_agent_config(backends=["UCX"])
    sender, receiver = (nixl_agent(str(uuid.uuid4()), cfg) for _ in range(2))
    source = np.full(64, 0x31, dtype=np.uint8)
    target = np.empty_like(source)
    local = _register(sender, source).trim()
    remote = _register(receiver, target).trim()
    assert (
        sender.add_remote_agent(receiver.get_agent_metadata()) == receiver.name.encode()
    )
    assert (
        receiver.add_remote_agent(sender.get_agent_metadata()) == sender.name.encode()
    )

    for creation, post_args, expected in (
        (b"", {}, []),
        (b"", {"notif_msg": b""}, []),
        (b"created", {"notif_msg": b""}, [b"created"]),
    ):
        target.fill(0x6A)
        if prepared:
            local_list = sender.prep_xfer_dlist("", local)
            remote_list = sender.prep_xfer_dlist(receiver.name, remote)
            try:
                request = sender.make_prepped_xfer(
                    "WRITE",
                    local_list,
                    [0],
                    remote_list,
                    [0],
                    notif_msg=creation,
                )
            finally:
                local_list.release()
                remote_list.release()
        else:
            request = sender.initialize_xfer(
                "WRITE", local, remote, receiver.name, notif_msg=creation
            )
        messages = []

        def receive():
            messages.extend(receiver.get_new_notifs().get(sender.name, []))

        def completed():
            receive()
            status = sender.check_xfer_state(request)
            assert status in ("PROC", "DONE")
            return status == "DONE"

        def marked():
            receive()
            return b"marker" in messages

        try:
            assert sender.transfer(request, **post_args) in ("PROC", "DONE")
            _wait_for(completed)
            sender.send_notif(receiver.name, b"marker")
            _wait_for(marked)
            assert messages == [*expected, b"marker"]
            assert np.array_equal(source, target)
        finally:
            request.release()


@pytest.mark.parametrize("capture", [False, True], ids=["disabled", "enabled"])
def test_native_pending_telemetry(capture, monkeypatch):
    monkeypatch.delenv("NIXL_TELEMETRY_ENABLE", raising=False)
    cfg = nixl_agent_config(backends=[], capture_telemetry=capture)
    agent = nixl_agent(str(uuid.uuid4()), cfg)
    if "MOCK_CODEC" not in agent.plugin_list:
        pytest.skip("The gated native telemetry test requires MOCK_CODEC")

    gate = np.array([1], dtype=np.uint8)
    agent.create_backend(
        "MOCK_CODEC",
        {
            "alignment_bytes": "64",
            "granularity_bytes": "16",
            "decode_gate": str(gate.ctypes.data),
        },
    )
    encoded = np.zeros(64, dtype=np.uint8)
    encoded[:2] = [0xFF, 0x31]
    decoded = np.full_like(encoded, 0x6A)
    local = _register(agent, decoded).trim()
    remote = _register(agent, encoded).trim()
    request = agent.initialize_xfer(
        "READ", local, remote, agent.name, backends=["MOCK_CODEC"]
    )
    posted = False
    try:
        error = (
            _bindings.nixlNotPostedError if capture else _bindings.nixlNoTelemetryError
        )
        with pytest.raises(error):
            agent.get_xfer_telemetry(request)
        status = agent.transfer(request)
        posted = status == "PROC"
        assert posted
        assert agent.check_xfer_state(request) == "PROC"
        assert gate[0] == 2
        if capture:
            pending = agent.get_xfer_telemetry(request)
            assert isinstance(pending, _bindings.nixlXferTelemetry)
            assert (
                pending.startTime == pending.postDuration == pending.xferDuration == 0
            )
            assert pending.totalBytes == pending.descCount == 0
        else:
            with pytest.raises(_bindings.nixlNoTelemetryError):
                agent.get_xfer_telemetry(request)
    finally:
        gate[0] = 0
        if posted:
            assert agent.check_xfer_state(request) == "DONE"
        request.release()
    assert np.all(decoded == 0x31)
