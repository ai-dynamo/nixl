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

import gc
import time
import uuid
import weakref

import numpy as np
import pytest
import torch

import nixl
from nixl import _bindings, nixl_agent, nixl_agent_config, nixl_thread_sync_t

ops_api = pytest.importorskip("nixl._operations_api")

pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() == 0, reason="Operations pools require a CUDA device"
)


def _agent(*, capture_telemetry=True):
    return nixl_agent(
        str(uuid.uuid4()),
        nixl_agent_config(
            backends=["UCX"],
            capture_telemetry=capture_telemetry,
            sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_RW,
        ),
    )


def _attach(agent, backends=None, *, capture_telemetry=False):
    return ops_api.nixl_operations_agent(
        ops_api.nixl_operations_agent_config(
            agent=agent, backends=backends, capture_telemetry=capture_telemetry
        )
    )


def _connect(left, right):
    assert left.add_remote_agent(right.get_agent_metadata()) == right.name.encode()
    assert right.add_remote_agent(left.get_agent_metadata()) == left.name.encode()


def _host_buffer(length, value):
    allocation = np.empty(length + 63, dtype=np.uint8)
    start = -allocation.ctypes.data % 64
    buf = allocation[start : start + length]
    buf.fill(value)
    return buf


def _register(agent, buf):
    return agent.register_memory([(buf.ctypes.data, buf.nbytes, 0, b"")], "DRAM")


def _mock_codec(agent, gate=None, *, fail_decode=0):
    params = {"alignment_bytes": "64", "granularity_bytes": "16"}
    if gate is not None:
        params["decode_gate"] = str(gate.ctypes.data)
    if fail_decode:
        params["fail_decode"] = str(fail_decode)
    agent.create_backend("MOCK_CODEC", params)


def _wait_for(predicate):
    deadline = time.monotonic() + 10
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail("Timed out waiting for NIXL operations progress")
        time.sleep(0.001)


def _complete(initiator, request, peer=None, messages=None):
    def ready():
        if peer is not None:
            notifs = peer.get_new_notifs()
            if messages is not None:
                messages.extend(msg for values in notifs.values() for msg in values)
        status = initiator.check_xfer_state(request)
        assert status in ("PROC", "DONE")
        return status == "DONE"

    _wait_for(ready)


def test_plain_direct_and_prepared_transfer_with_core_only_peer():
    from nixl import nixl_operations_prepped_dlist_handle, nixl_operations_xfer_handle

    initiator, peer = _agent(), _agent()
    ops = _attach(initiator)
    source, destination = _host_buffer(128, 0x31), _host_buffer(128, 0x6A)
    source_reg = _register(initiator, source)
    dest_reg = _register(peer, destination)
    _connect(initiator, peer)

    request = ops.initialize_xfer(
        "WRITE", source_reg.trim(), dest_reg.trim(), peer.name
    )
    assert type(request) is nixl_operations_xfer_handle
    assert ops.transfer(request) in ("PROC", "DONE")
    _complete(ops, request)
    with pytest.raises(_bindings.nixlNotAllowedError):
        ops.transfer(request)
    ops.release_xfer_handle(request)
    assert np.array_equal(source, destination)

    source.fill(0x42)
    strided = np.array([[source.ctypes.data, 64, 0, 64, 2]], dtype=np.uint64)
    local = ops.prep_xfer_dlist("", strided, "DRAM")
    strided = np.array([[destination.ctypes.data, 64, 0, 64, 2]], dtype=np.uint64)
    remote = ops.prep_xfer_dlist(peer.name, strided, "DRAM")
    assert type(local) is type(remote) is nixl_operations_prepped_dlist_handle
    request = ops.make_prepped_xfer(
        "READ",
        local,
        np.array([1], dtype=np.int32),
        remote,
        [1],
        track_flags=nixl.NIXL_XFER_TRACK_SUCCESSES,
    )
    assert type(request) is nixl_operations_xfer_handle
    ops.release_dlist_handle(local)
    remote.release()
    assert ops.transfer(request) in ("PROC", "DONE")
    _complete(ops, request)
    marker = object()
    events = [marker]
    with pytest.raises(_bindings.nixlNotSupportedError):
        ops.check_xfer_state(request, events)
    assert events == [marker]
    request.release()
    assert np.all(source[:64] == 0x42)
    assert np.all(source[64:] == 0x31)


def test_operations_config_accepts_codec_names_only():
    agent = _agent()
    with pytest.raises(ValueError, match="does not advertise codec operations"):
        _attach(agent, ["UCX"])
    assert _attach(agent, []).get_new_notifs(backends=["UCX"]) == {}

    _mock_codec(agent)
    assert "supported_ops" not in agent.get_plugin_params("MOCK_CODEC")
    assert (
        agent.get_backend_params("MOCK_CODEC")["supported_ops"]
        == "compress_lossless,decompress_lossless"
    )
    assert _attach(agent, ["MOCK_CODEC"]).get_new_notifs() == {}


@pytest.mark.parametrize("codec", [False, True], ids=["plain", "codec"])
@pytest.mark.parametrize("preserve", [False, True], ids=["default", "preserved"])
def test_prepared_transfer_step_merge(monkeypatch, codec, preserve):
    monkeypatch.setenv("NIXL_PLUGIN_UCX_SGL_ENABLE", "0")
    initiator, peer = _agent(), _agent()
    if codec:
        _mock_codec(initiator)
        _mock_codec(peer)
    sender = _attach(initiator, capture_telemetry=codec)
    receiver = _attach(peer) if codec else None
    source, destination = _host_buffer(128, 0x31), _host_buffer(128, 0x6A)
    source[64:] = 0x42
    _register(initiator, source)
    _register(peer, destination)
    _connect(initiator, peer)

    def descriptors(base, buf):
        address = buf.ctypes.data
        return base.get_xfer_descs([(address, 64, 0), (address + 64, 64, 0)], "DRAM")

    local = sender.prep_xfer_dlist("", descriptors(initiator, source))
    remote = sender.prep_xfer_dlist(peer.name, descriptors(peer, destination))
    step = ops_api.opXfer(skip_desc_merge=True) if preserve else ops_api.opXfer()
    steps = [step]
    if codec:
        cfg = ops_api.backendSpecificCfg(initiator.backends["MOCK_CODEC"])
        steps = [
            ops_api.opElement(ops_api.opCompressLossless(), cfg),
            step,
            ops_api.opElement(ops_api.opDecompressLossless(), cfg),
        ]
    ids = [0, 1]
    request = sender.make_prepped_xfer("WRITE", local, ids, remote, ids, ops=steps)
    local.release()
    remote.release()
    assert sender.transfer(request) in ("PROC", "DONE")
    _complete(sender, request, receiver)
    telemetry = sender.get_xfer_telemetry(request)
    assert telemetry.descCount == (2 if codec or preserve else 1)
    # The mock encodes the 0x31 block into two bytes and preserves the second block's size.
    expected_bytes = 2 + source[64:].nbytes if codec else source.nbytes
    assert telemetry.totalBytes == expected_bytes
    assert np.array_equal(source, destination)
    request.release()


def test_write_stays_in_progress_while_peer_decode_is_held():
    initiator, peer = _agent(), _agent()
    gate = np.array([1], dtype=np.uint8)
    _mock_codec(initiator)
    _mock_codec(peer, gate)
    sender = _attach(initiator, ["MOCK_CODEC"], capture_telemetry=True)
    receiver = _attach(peer, ["MOCK_CODEC"])
    source, destination = _host_buffer(64, 0x31), _host_buffer(64, 0x6A)
    local_reg = _register(initiator, source)
    remote_reg = _register(peer, destination)
    _connect(initiator, peer)
    cfg = ops_api.backendSpecificCfg(initiator.backends["MOCK_CODEC"], {})
    operations = [
        ops_api.opElement(ops_api.opCompressLossless(), cfg),
        ops_api.opXfer(),
        ops_api.opElement(ops_api.opDecompressLossless(), cfg),
    ]
    request = sender.initialize_xfer(
        "WRITE",
        local_reg.trim(),
        remote_reg.trim(),
        peer.name,
        notif_msg=b"at creation",
        ops=operations,
    )
    assert sender.transfer(request, b"") == "PROC"
    messages = []

    def held():
        messages.extend(
            receiver.get_new_notifs(backends=["UCX"]).get(initiator.name, [])
        )
        assert sender.check_xfer_state(request) == "PROC"
        return gate[0] == 2

    try:
        _wait_for(held)
        assert not messages
        assert not np.array_equal(source, destination)
        assert sender.get_xfer_telemetry(request) is None
        with pytest.raises(_bindings.nixlRepostActiveError):
            sender.release_xfer_handle(request)
    finally:
        gate[0] = 0
        _complete(sender, request, receiver, messages)
    assert np.array_equal(source, destination)
    assert sender.get_xfer_telemetry(request).totalBytes == 2
    request.release()

    def notified():
        messages.extend(receiver.get_new_notifs().get(initiator.name, []))
        return bool(messages)

    _wait_for(notified)
    assert messages == [b""]
    assert receiver.get_new_notifs() == {}


@pytest.mark.parametrize("direction", ["WRITE", "READ"])
@pytest.mark.parametrize("failed", [False, True], ids=["success", "decode-failure"])
def test_symmetric_entry_events_are_reported_only_after_whole_request_success(
    direction, failed
):
    initiator = _agent(capture_telemetry=False)
    peer = _agent(capture_telemetry=False)
    gate = np.array([1], dtype=np.uint8)
    decoder = peer if direction == "WRITE" else initiator
    for agent in (initiator, peer):
        if agent is decoder:
            _mock_codec(agent, gate, fail_decode=2 if failed else 0)
        else:
            _mock_codec(agent)
    sender, receiver = _attach(initiator), _attach(peer)
    local, remote = _host_buffer(128, 0x6A), _host_buffer(128, 0x6A)
    source, destination = (local, remote) if direction == "WRITE" else (remote, local)
    source[:64] = 0x31
    source[64:] = 0x42
    _register(initiator, local)
    _register(peer, remote)
    _connect(initiator, peer)

    def descriptors(agent, buffer):
        address = buffer.ctypes.data
        return agent.get_xfer_descs([(address, 64, 0), (address + 64, 64, 0)], "DRAM")

    local_descs = descriptors(initiator, local)
    remote_descs = descriptors(peer, remote)
    codec = ops_api.backendSpecificCfg(initiator.backends["MOCK_CODEC"])
    steps = [
        ops_api.opElement(ops_api.opCompressLossless(), codec),
        ops_api.opXfer(),
        ops_api.opElement(ops_api.opDecompressLossless(), codec),
    ]
    success = nixl.NIXL_XFER_TRACK_SUCCESSES
    errors = nixl.NIXL_XFER_TRACK_ERRORS
    if direction == "WRITE":
        for flags in (errors, errors | success):
            with pytest.raises(_bindings.nixlNotSupportedError):
                sender.initialize_xfer(
                    direction,
                    local_descs,
                    remote_descs,
                    peer.name,
                    ops=steps,
                    track_flags=flags,
                )
        request = sender.initialize_xfer(
            direction,
            local_descs,
            remote_descs,
            peer.name,
            ops=steps,
            track_flags=success,
        )
        expected_sizes = [2, 64]
    else:
        local_list = sender.prep_xfer_dlist("", local_descs)
        remote_list = sender.prep_xfer_dlist(peer.name, remote_descs)
        selected = [1, 0]
        for flags in (errors, errors | success):
            with pytest.raises(_bindings.nixlNotSupportedError):
                sender.make_prepped_xfer(
                    direction,
                    local_list,
                    selected,
                    remote_list,
                    selected,
                    ops=steps,
                    track_flags=flags,
                )
        request = sender.make_prepped_xfer(
            direction,
            local_list,
            selected,
            remote_list,
            selected,
            ops=steps,
            track_flags=success,
        )
        local_list.release()
        remote_list.release()
        expected_sizes = [64, 2]

    marker = object()
    events = [marker]
    assert sender.transfer(request) == "PROC"

    def held():
        receiver.get_new_notifs()
        assert sender.check_xfer_state(request, events) == "PROC"
        assert events == [marker]
        return gate[0] == 2

    try:
        _wait_for(held)
    finally:
        gate[0] = 0

    def done():
        receiver.get_new_notifs()
        return sender.check_xfer_state(request, events) == "DONE"

    if failed:
        with pytest.raises(_bindings.nixlBackendError):
            _wait_for(done)
        with pytest.raises(_bindings.nixlBackendError):
            sender.check_xfer_state(request, events)
        assert events == [marker]
    else:
        _wait_for(done)
        assert np.array_equal(destination, source)
        assert events[0] is marker
        assert len(events) == 3
        for index, (event, size) in enumerate(zip(events[1:], expected_sizes)):
            assert isinstance(event, nixl.nixlXferEntryEvent)
            assert event.index == index
            assert event.status == _bindings.NIXL_SUCCESS
            assert event.compressed_size == size
        assert sender.check_xfer_state(request, events) == "DONE"
        assert len(events) == 3
    request.release()


def test_storage_terminal_error_delivers_indexed_event_before_raising():
    initiator, peer = _agent(), _agent()
    _mock_codec(initiator)
    sender = _attach(initiator)
    local, remote = _host_buffer(64, 0x31), _host_buffer(64, 0x6A)
    local_reg = _register(initiator, local)
    remote_reg = _register(peer, remote)
    _connect(initiator, peer)
    codec = ops_api.backendSpecificCfg(initiator.backends["MOCK_CODEC"])
    request = sender.initialize_xfer(
        "WRITE",
        local_reg.trim(),
        remote_reg.trim(),
        peer.name,
        ops=[ops_api.opElement(ops_api.opCompressLossless(), codec), ops_api.opXfer()],
        track_flags=nixl.NIXL_XFER_TRACK_ERRORS,
    )
    assert sender.transfer(request) == "PROC"
    marker = object()
    events = [marker]
    for _ in range(2):
        with pytest.raises(_bindings.nixlInvalidParamError):
            sender.check_xfer_state(request, events)
        assert len(events) == 2
        assert events[0] is marker
        assert events[1].index == 0
        assert events[1].status == _bindings.NIXL_ERR_INVALID_PARAM
        assert events[1].compressed_size is None
    request.release()


@pytest.mark.parametrize("failed", [False, True], ids=["success", "decode-failure"])
def test_storage_multi_pair_events_follow_the_terminal_result(failed):
    initiator = _agent(capture_telemetry=False)
    peer = _agent(capture_telemetry=False)
    gate = np.zeros(1, dtype=np.uint8)
    _mock_codec(initiator, gate, fail_decode=2 if failed else 0)
    sender = _attach(initiator, capture_telemetry=True)
    block, extent = 64, 16384
    plaintext = _host_buffer(2 * block, 0x31)
    plaintext[block:] = 0x42
    objects = _host_buffer(2 * extent, 0x6A)
    _register(initiator, plaintext)
    _register(peer, objects)
    _connect(initiator, peer)

    def pairs(agent, buffer, size):
        address = buffer.ctypes.data
        return agent.get_xfer_descs(
            [(address, size, 0), (address + size, size, 0)], "DRAM"
        )

    local = pairs(initiator, plaintext, block)
    stored = pairs(peer, objects, extent)
    codec = ops_api.backendSpecificCfg(initiator.backends["MOCK_CODEC"])
    encode = [ops_api.opElement(ops_api.opCompressLossless(), codec), ops_api.opXfer()]
    decode = [
        ops_api.opXfer(),
        ops_api.opElement(ops_api.opDecompressLossless(), codec),
    ]
    success = nixl.NIXL_XFER_TRACK_SUCCESSES
    errors = nixl.NIXL_XFER_TRACK_ERRORS
    marker = object()
    events = [marker]

    def done(request):
        status = sender.check_xfer_state(request, events)
        if status == "PROC":
            assert events == [marker]
        else:
            assert status == "DONE"
        return status == "DONE"

    request = sender.initialize_xfer(
        "WRITE", local, stored, peer.name, ops=encode, track_flags=success
    )
    assert sender.transfer(request) == "PROC"
    _wait_for(lambda: done(request))
    assert events[0] is marker
    assert [event.index for event in events[1:]] == [0, 1]
    assert all(event.status == _bindings.NIXL_SUCCESS for event in events[1:])
    sizes = [event.compressed_size for event in events[1:]]
    assert sizes[0] > 2
    assert sizes[1] - sizes[0] == block - 2
    assert sender.get_xfer_telemetry(request).totalBytes == sum(sizes)
    request.release()
    del events[1:]

    plaintext.fill(0x6A)
    gate[0] = 1
    local_list = sender.prep_xfer_dlist("", local)
    remote_list = sender.prep_xfer_dlist(peer.name, stored)
    selected = [1, 0]
    for flags in (errors, errors | success):
        with pytest.raises(_bindings.nixlNotSupportedError):
            sender.make_prepped_xfer(
                "READ",
                local_list,
                selected,
                remote_list,
                selected,
                ops=decode,
                track_flags=flags,
            )
    request = sender.make_prepped_xfer(
        "READ",
        local_list,
        selected,
        remote_list,
        selected,
        ops=decode,
        track_flags=success,
    )
    local_list.release()
    remote_list.release()
    assert sender.transfer(request) == "PROC"

    def held():
        assert sender.check_xfer_state(request, events) == "PROC"
        assert events == [marker]
        return gate[0] == 2

    try:
        _wait_for(held)
    finally:
        gate[0] = 0

    if failed:
        with pytest.raises(_bindings.nixlBackendError):
            _wait_for(lambda: done(request))
        with pytest.raises(_bindings.nixlBackendError):
            sender.check_xfer_state(request, events)
        assert events == [marker]
    else:
        _wait_for(lambda: done(request))
        assert np.all(plaintext[:block] == 0x31)
        assert np.all(plaintext[block:] == 0x42)
        assert events[0] is marker
        assert [event.index for event in events[1:]] == [0, 1]
        assert [event.compressed_size for event in events[1:]] == sizes[::-1]
        assert sender.check_xfer_state(request, events) == "DONE"
        assert len(events) == 3
    request.release()


def _storage_round_trip(capture_telemetry):
    initiator, peer = _agent(), _agent()
    _mock_codec(initiator)
    config = ops_api.nixl_operations_agent_config(agent=initiator)
    assert config.capture_telemetry is False
    if capture_telemetry:
        config.capture_telemetry = True
    ops = ops_api.nixl_operations_agent(config)
    # Changing the Python config after attachment does not change existing agents.
    config.capture_telemetry = not capture_telemetry
    plaintext, stored = _host_buffer(64, 0x31), _host_buffer(16384, 0x6A)
    local = _register(initiator, plaintext)
    remote = _register(peer, stored)
    _connect(initiator, peer)

    codec = ops_api.backendSpecificCfg(initiator.backends["MOCK_CODEC"], {})
    encode = ops_api.opElement(ops_api.opCompressLossless(), codec)
    decode = ops_api.opElement(ops_api.opDecompressLossless(), codec)
    for op, steps in (
        ("WRITE", [encode, ops_api.opXfer()]),
        ("READ", [ops_api.opXfer(), decode]),
    ):
        request = ops.initialize_xfer(
            op, local.trim(), remote.trim(), peer.name, ops=steps
        )
        if op == "READ":
            plaintext.fill(0x6A)
        expected_error = (
            _bindings.nixlNotPostedError
            if capture_telemetry
            else _bindings.nixlNoTelemetryError
        )
        with pytest.raises(expected_error):
            ops.get_xfer_telemetry(request)
        assert ops.transfer(request) == "PROC"
        if capture_telemetry:
            assert ops.get_xfer_telemetry(request) is None
        else:
            with pytest.raises(_bindings.nixlNoTelemetryError):
                ops.get_xfer_telemetry(request)
        _complete(ops, request)
        if capture_telemetry:
            telemetry = ops.get_xfer_telemetry(request)
            assert 2 < telemetry.totalBytes < stored.nbytes
        else:
            with pytest.raises(_bindings.nixlNoTelemetryError):
                ops.get_xfer_telemetry(request)
        request.release()
    assert np.all(plaintext == 0x31)


def test_one_sided_storage_round_trip():
    _storage_round_trip(capture_telemetry=True)


def test_one_sided_storage_telemetry_is_disabled_by_default():
    _storage_round_trip(capture_telemetry=False)


def test_operations_empty_creation_and_post_notifications():
    initiator, peer = _agent(), _agent()
    sender = _attach(initiator)
    source, destination = _host_buffer(64, 0x31), _host_buffer(64, 0x6A)
    local = _register(initiator, source).trim()
    remote = _register(peer, destination).trim()
    _connect(initiator, peer)
    local_list = sender.prep_xfer_dlist("", local)
    remote_list = sender.prep_xfer_dlist(peer.name, remote)
    try:
        for prepare, create, post, expected in (
            (False, {}, {}, []),
            (False, {"notif_msg": b""}, {}, [b""]),
            (True, {"notif_msg": b""}, {}, [b""]),
            (True, {"notif_msg": b"created"}, {}, [b"created"]),
            (False, {"notif_msg": b"replaced"}, {"notif_msg": b""}, [b""]),
            (True, {"notif_msg": b"replaced"}, {"notif_msg": b""}, [b""]),
        ):
            if prepare:
                request = sender.make_prepped_xfer(
                    "WRITE", local_list, [0], remote_list, [0], **create
                )
            else:
                request = sender.initialize_xfer(
                    "WRITE", local, remote, peer.name, **create
                )
            assert sender.transfer(request, **post) in ("PROC", "DONE")
            messages = []
            _complete(sender, request, peer, messages)
            request.release()

            def collect():
                messages.extend(peer.get_new_notifs().get(initiator.name, []))
                return len(messages) >= len(expected)

            _wait_for(collect)
            assert messages == expected
            assert peer.get_new_notifs() == {}
    finally:
        local_list.release()
        remote_list.release()
    assert np.array_equal(source, destination)


def test_transfer_and_prepared_handles_validate_kind_owner_and_release_state():
    initiator, peer = _agent(), _agent()
    ops = _attach(initiator)
    source, destination = _host_buffer(64, 0x31), _host_buffer(64, 0x6A)
    local = _register(initiator, source).trim()
    remote = _register(peer, destination).trim()
    _connect(initiator, peer)

    request = ops.initialize_xfer("WRITE", local, remote, peer.name)
    local_list = ops.prep_xfer_dlist("", local)
    remote_list = ops.prep_xfer_dlist(peer.name, remote)
    native_request = initiator.initialize_xfer("WRITE", local, remote, peer.name)
    native_local = initiator.prep_xfer_dlist("", local)
    native_remote = initiator.prep_xfer_dlist(peer.name, remote)
    try:
        for handle in (request, local_list, remote_list):
            assert not hasattr(handle, "_handle")
        for method in (
            "transfer",
            "check_xfer_state",
            "get_xfer_telemetry",
            "release_xfer_handle",
        ):
            for handle in (native_request, local_list):
                with pytest.raises(
                    TypeError, match="Expected a nixl_operations_xfer_handle"
                ):
                    getattr(ops, method)(handle)
        for method in (
            "transfer",
            "check_xfer_state",
            "get_xfer_telemetry",
            "estimate_xfer_cost",
            "query_xfer_backend",
            "get_xfer_trace_info",
        ):
            with pytest.raises(AttributeError, match="_handle"):
                getattr(initiator, method)(request)

        for handle in (native_local, request):
            with pytest.raises(
                TypeError, match="Expected a nixl_operations_prepped_dlist_handle"
            ):
                ops.release_dlist_handle(handle)
        for first, second in (
            (native_local, remote_list),
            (local_list, native_remote),
            (request, remote_list),
        ):
            with pytest.raises(
                TypeError, match="Expected a nixl_operations_prepped_dlist_handle"
            ):
                ops.make_prepped_xfer("WRITE", first, [0], second, [0])
        for first, second in ((local_list, native_remote), (native_local, remote_list)):
            with pytest.raises(AttributeError, match="_handle"):
                initiator.make_prepped_xfer("WRITE", first, [0], second, [0])

        made = ops.make_prepped_xfer("WRITE", local_list, [0], remote_list, [0])
        ops.release_xfer_handle(made)
        initiator.release_dlist_handle(local_list)
        with pytest.raises(ValueError, match="released"):
            ops.make_prepped_xfer("WRITE", local_list, [0], remote_list, [0])

        assert ops.transfer(request) in ("PROC", "DONE")
        _complete(ops, request)
        initiator.release_xfer_handle(request)
        for method in ("transfer", "check_xfer_state", "get_xfer_telemetry"):
            with pytest.raises(ValueError, match="released"):
                getattr(ops, method)(request)
        ops.release_xfer_handle(request)
        ops.release_dlist_handle(local_list)
    finally:
        request.release()
        local_list.release()
        remote_list.release()
        native_request.release()
        native_local.release()
        native_remote.release()


def test_operations_and_handles_keep_their_owners_alive():
    agent = _agent()
    peer = _agent()
    ops = _attach(agent)
    other = _attach(peer)
    source, destination = _host_buffer(64, 0x31), _host_buffer(64, 0x6A)
    local = _register(agent, source)
    remote = _register(peer, destination)
    _connect(agent, peer)
    base_ref, ops_ref = weakref.ref(agent), weakref.ref(ops)
    prepared = ops.prep_xfer_dlist("", local.trim())
    with pytest.raises(ValueError, match="different agent"):
        other.release_dlist_handle(prepared)

    del agent
    gc.collect()
    assert base_ref() is not None
    request = ops.initialize_xfer("WRITE", local.trim(), remote.trim(), peer.name)
    with pytest.raises(ValueError, match="different agent"):
        other.transfer(request)

    del ops
    gc.collect()
    owner = ops_ref()
    assert owner is not None
    assert owner.transfer(request) in ("PROC", "DONE")
    _complete(owner, request)
    assert np.array_equal(source, destination)
    request.release()
    prepared.release()
    del request, prepared, owner
    gc.collect()
    assert ops_ref() is None
    assert base_ref() is None


def test_native_operations_retains_a_temporary_config_and_core_agent():
    agent = _agent()
    ref = weakref.ref(agent.agent)
    native = ops_api._bindings.nixlOperationsAgent(
        ops_api._bindings.nixlOperationsAgentConfig(agent.agent)
    )
    del agent
    gc.collect()
    assert ref() is not None
    assert native.getNotifs({}) == {}
    del native
    gc.collect()
    assert ref() is None
