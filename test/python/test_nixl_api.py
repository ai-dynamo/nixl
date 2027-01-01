# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import asyncio
import contextlib
import gc
import os
import re
import select
import signal
import tempfile
import time
import uuid

import numpy as np
import pytest
import torch

import nixl._bindings as bindings
import nixl._utils as utils
from nixl._api import (
    nixl_agent,
    nixl_agent_config,
    nixl_completion_monitor,
    nixl_thread_sync_t,
    nixl_xfer_handle,
)

# NIXL pytest fixtures


@pytest.fixture()
def one_empty_agent():
    config = nixl_agent_config(backends=[])
    return nixl_agent(str(uuid.uuid4()), config)


@pytest.fixture
def one_agent(backend_name):
    return nixl_agent(
        str(uuid.uuid4()), nixl_conf=nixl_agent_config(backends=[backend_name])
    )


@pytest.fixture
def two_agents(backend_name):
    return (
        nixl_agent(
            str(uuid.uuid4()), nixl_conf=nixl_agent_config(backends=[backend_name])
        ),
        nixl_agent(
            str(uuid.uuid4()), nixl_conf=nixl_agent_config(backends=[backend_name])
        ),
    )


@pytest.fixture
def two_connected_agents(backend_name):
    agent1, agent2 = (
        nixl_agent(
            str(uuid.uuid4()), nixl_conf=nixl_agent_config(backends=[backend_name])
        ),
        nixl_agent(
            str(uuid.uuid4()), nixl_conf=nixl_agent_config(backends=[backend_name])
        ),
    )
    agent1.add_remote_agent(agent2.get_agent_metadata())
    agent2.add_remote_agent(agent1.get_agent_metadata())
    yield (agent1, agent2)
    agent1.remove_remote_agent(agent2.name)
    agent2.remove_remote_agent(agent1.name)


@pytest.fixture
def one_reg_list():
    return bindings.nixlRegDList(bindings.DRAM_SEG)


@pytest.fixture
def one_xfer_list():
    return bindings.nixlXferDList(bindings.DRAM_SEG)


@pytest.fixture
def two_xfer_lists():
    return (
        bindings.nixlXferDList(bindings.DRAM_SEG),
        bindings.nixlXferDList(bindings.DRAM_SEG),
    )


def test_empty_agent_name():
    # pybind11 std::invalid_argument translates to python ValueError
    with pytest.raises(ValueError):
        nixl_agent("")


# This test passses locally, but fails in CI because GDS is confused about CUDA installation.
# Skipping until we have a CI that is compatible with GDS.
@pytest.mark.skip
def test_instantiate_all():
    agent1 = nixl_agent("test", nixl_conf=None, instantiate_all=True)

    assert len(agent1.plugin_list) == len(agent1.backends)


@pytest.mark.parametrize("sync_mode", [None] + list(nixl_thread_sync_t))
@pytest.mark.parametrize("enable_listen", [True, False])
def test_sync_mode_agent(monkeypatch, sync_mode, enable_listen):
    captured = {}
    real_ctor = bindings.nixlAgent

    def spy_ctor(agent_name, agent_config):
        captured["syncMode"] = agent_config.syncMode
        return real_ctor(agent_name, agent_config)

    monkeypatch.setattr(bindings, "nixlAgent", spy_ctor)
    # listen_port=0 lets the OS pick an ephemeral port, so concurrent agents (parametrized
    # cases here, or parallel CI jobs sharing a node) don't collide on the fixed default port.
    config = nixl_agent_config(
        sync_mode=sync_mode, enable_listen_thread=enable_listen, listen_port=0
    )
    nixl_agent(str(uuid.uuid4()), nixl_conf=config)
    if sync_mode is not None:
        assert captured["syncMode"] == sync_mode.value
    elif enable_listen:
        assert captured["syncMode"] == nixl_thread_sync_t.NIXL_THREAD_SYNC_STRICT.value
    else:
        assert captured["syncMode"] == nixl_thread_sync_t.NIXL_THREAD_SYNC_NONE.value


def test_nixl_conf_bad_sync_mode():
    with pytest.raises(TypeError, match="sync_mode must be a nixl_thread_sync_t"):
        nixl_agent_config(sync_mode=1)


@pytest.mark.parametrize("delay_us", [None, 0, 50])
def test_prog_thread_delay_agent(monkeypatch, delay_us):
    captured = {}
    real_ctor = bindings.nixlAgent

    def spy_ctor(agent_name, agent_config):
        captured["pthrDelay"] = agent_config.pthrDelay
        return real_ctor(agent_name, agent_config)

    monkeypatch.setattr(bindings, "nixlAgent", spy_ctor)
    kwargs = {} if delay_us is None else {"prog_thread_delay_us": delay_us}
    nixl_agent(str(uuid.uuid4()), nixl_conf=nixl_agent_config(backends=[], **kwargs))
    assert captured["pthrDelay"] == (delay_us or 0)


@pytest.mark.parametrize("delay_us", [-1, 1.5])
def test_nixl_conf_bad_prog_thread_delay(delay_us):
    with pytest.raises(ValueError, match="prog_thread_delay_us must be"):
        nixl_agent_config(prog_thread_delay_us=delay_us)


def test_default_backend_configs_are_independent():
    """Keep each configuration's default backend list independent."""
    first_config = nixl_agent_config()
    original_backends = first_config.backends.copy()
    try:
        second_config = nixl_agent_config()
        first_config.backends.append("POSIX")
        assert second_config.backends == ["UCX"]
        assert nixl_agent_config().backends == ["UCX"]
    finally:
        first_config.backends[:] = original_backends


def test_default_agent_keeps_ucx_after_another_config_is_cleared():
    """Retain UCX for a default agent after clearing another configuration."""
    config = nixl_agent_config()
    original_backends = config.backends.copy()
    try:
        config.backends.clear()
        agent = nixl_agent(str(uuid.uuid4()))
        assert "UCX" in agent.backends
    finally:
        config.backends[:] = original_backends


@pytest.mark.parametrize("backends", [[], ["UCX"], ["POSIX", "UCX"]])
def test_explicit_backend_config_preserves_selection(backends):
    """Preserve an explicitly supplied backend selection, including an empty list."""
    assert nixl_agent_config(backends=backends).backends == backends


def test_make_invalid_op(one_empty_agent, two_xfer_lists):
    # Only READ/WRITE are supported
    with pytest.raises(KeyError):
        one_empty_agent.make_prepped_xfer("RD", 0, [], 0, [])

    list1, list2 = two_xfer_lists
    with pytest.raises(KeyError):
        one_empty_agent.initialize_xfer("WR", list1, list2, "nobody")


def test_invalid_plugin_name(one_agent):
    # "UVX" is a typo for "UCX"
    plugin_mems = one_agent.get_plugin_mem_types("UVX")
    plugin_params = one_agent.get_plugin_params("UVX")

    backend_mems = one_agent.get_backend_mem_types("UVX")
    backend_params = one_agent.get_backend_mem_types("UVX")
    backend_capabilities = one_agent.get_backend_capabilities("UVX")

    assert len(plugin_mems) == 0 and len(plugin_params) == 0
    assert len(backend_mems) == 0 and len(backend_params) == 0
    assert len(backend_capabilities) == 0


def test_backend_capabilities(one_agent, backend_name):
    expected = {
        "UCX": ["REMOTE", "LOCAL", "NOTIF", "TRACE_CONTEXT"],
        "LIBFABRIC": ["REMOTE", "LOCAL", "NOTIF"],
        "POSIX": ["LOCAL"],
    }
    capabilities = one_agent.get_backend_capabilities(backend_name)

    # Every backend supports operations within or across agents.
    assert capabilities
    assert set(expected.get(backend_name, [])) <= set(capabilities)


def test_invalid_backend_name_creation(one_agent):
    # "UVX" is a typo for "UCX"
    with pytest.raises(bindings.nixlNotFoundError):
        one_agent.create_backend("UVX")


def test_metadata_pass(two_agents):
    agent1, agent2 = two_agents

    addr = utils.malloc_passthru(1024)

    agent1_reg_descs = agent1.get_reg_descs([(addr, 1024, 0, "test")], "DRAM")

    assert agent1.register_memory(agent1_reg_descs) is not None

    passed_name = agent2.add_remote_agent(agent1.get_agent_metadata())
    assert passed_name == agent1.name.encode()
    utils.free_passthru(addr)


def test_remove_remote_agent_status(two_agents):
    agent1, agent2 = two_agents

    agent1.add_remote_agent(agent2.get_agent_metadata())
    assert agent1.remove_remote_agent(agent2.name) is True
    assert not agent1.check_remote_metadata(agent2.name)

    # Removing an agent that isn't loaded is not an error, so teardown can repeat it
    assert agent1.remove_remote_agent(agent2.name) is False
    assert agent1.remove_remote_agent(str(uuid.uuid4())) is False

    # Other failures raise
    with pytest.raises(bindings.nixlInvalidParamError):
        agent1.remove_remote_agent(agent1.name)


def test_notification_backend_suggests_advertised_name(one_agent, backend_name):
    with pytest.raises(KeyError, match="Did you mean"):
        one_agent.get_new_notifs(backends=[f" {backend_name.lower()} "])


def test_backend_handles_deduplicate_repeated_name(one_agent, backend_name):
    handle = one_agent.backends[backend_name]
    assert one_agent._backend_handles([backend_name, backend_name]) == [handle]


@pytest.mark.timeout(5, func_only=True)
def test_empty_notif_tag(two_connected_agents):
    agent1, agent2 = two_connected_agents

    agent1.send_notif(agent2.name, b"whatever")

    found = False
    while not found:
        # empty bytes will consume any message
        found = agent2.check_remote_xfer_done(agent1.name, b"")


@pytest.mark.timeout(5, func_only=True)
@pytest.mark.parametrize(
    "message, lookup_tag, tag_is_prefix",
    [
        (b"", b"", True),
        (b"", b"", False),
        (b"notification", b"not", True),
        (b"notification", b"fic", False),
    ],
)
def test_notification_is_consumed_once(
    two_connected_agents, message, lookup_tag, tag_is_prefix
):
    """Consume matching notifications once, including empty messages."""
    agent1, agent2 = two_connected_agents
    agent1.send_notif(agent2.name, message)

    while not agent2.check_remote_xfer_done(
        agent1.name, lookup_tag, tag_is_prefix=tag_is_prefix
    ):
        pass

    assert not agent2.check_remote_xfer_done(
        agent1.name, lookup_tag, tag_is_prefix=tag_is_prefix
    )


@pytest.mark.timeout(5, func_only=True)
def test_notification_from_loaded_remote_agent(two_agents):
    sender, receiver = two_agents
    receiver_id = sender.add_remote_agent(receiver.get_agent_metadata())
    sender_id = receiver.add_remote_agent(sender.get_agent_metadata())
    try:
        tag = b"done"
        sender.send_notif(receiver_id, tag)
        deadline = time.monotonic() + 4
        while tag not in receiver.update_notifs().get(sender.name, []):
            assert time.monotonic() < deadline, "notification did not arrive"
            time.sleep(0.001)
        assert not receiver.check_remote_xfer_done(b"\xff", tag)
        assert receiver.check_remote_xfer_done(sender_id, tag)
        assert not receiver.check_remote_xfer_done(sender.name, tag)
    finally:
        receiver.remove_remote_agent(sender_id)
        sender.remove_remote_agent(receiver_id)


def test_improper_get_xfer_descs(one_empty_agent, one_reg_list):
    # xfer list should be 3-tuple, not 4-tuple
    bad_list = [(1, 2, 3, 4)]
    ok_list = [(1, 2, 3)]

    ret = one_empty_agent.get_xfer_descs(bad_list)
    assert ret is None

    # With 3-tuple list, mem_type must be specified
    ret = one_empty_agent.get_xfer_descs(ok_list, mem_type=None)
    assert ret is None

    # Invalid memory types will give a key error
    with pytest.raises(KeyError):
        ret = one_empty_agent.get_xfer_descs(ok_list, mem_type="V-RAM")

    # Passing reg list will not work
    ret = one_empty_agent.get_xfer_descs(one_reg_list)
    assert ret is None


def test_improper_get_reg_descs(one_empty_agent, one_xfer_list):
    # reg list should be 4-tuple, not 3-tuple
    bad_list = [(1, 2, 3)]
    ok_list = [(1, 2, 3, 4)]

    ret = one_empty_agent.get_reg_descs(bad_list)
    assert ret is None

    # With 4-tuple list, mem_type must be specified
    ret = one_empty_agent.get_reg_descs(ok_list, mem_type=None)
    assert ret is None

    # Invalid memory types will give a key error
    with pytest.raises(KeyError):
        ret = one_empty_agent.get_reg_descs(ok_list, mem_type="V-RAM")

    # Passing reg list will not work
    ret = one_empty_agent.get_reg_descs(one_xfer_list)
    assert ret is None


_DESC_METHODS = {
    "get_reg_descs": bindings.nixlRegDList,
    "get_xfer_descs": bindings.nixlXferDList,
    "get_remote_descs": bindings.nixlRemoteDList,
}


@pytest.mark.parametrize("container", [[], ()])
@pytest.mark.parametrize("mem_type", ["DRAM", "FILE"])
@pytest.mark.parametrize("method", list(_DESC_METHODS))
def test_empty_descriptor_containers(one_empty_agent, container, mem_type, method):
    """An empty list/tuple with a memory type converts to an empty typed list."""
    descs = getattr(one_empty_agent, method)(container, mem_type)

    assert isinstance(descs, _DESC_METHODS[method])
    assert descs.getType() == one_empty_agent.nixl_mems[mem_type]
    assert descs.descCount() == 0
    assert descs.isEmpty()


@pytest.mark.parametrize("container", [[], ()])
@pytest.mark.parametrize("method", list(_DESC_METHODS))
def test_empty_descriptor_containers_without_mem_type(
    one_empty_agent, container, method
):
    """An empty list/tuple without a memory type follows the existing error convention."""
    descs = getattr(one_empty_agent, method)(container, mem_type=None)
    assert descs is None


@pytest.mark.parametrize("container", [[], ()])
@pytest.mark.parametrize("method", list(_DESC_METHODS))
def test_empty_descriptor_containers_invalid_mem_type(
    one_empty_agent, container, method
):
    """An empty list/tuple with an invalid memory type follows the existing KeyError."""
    with pytest.raises(KeyError):
        getattr(one_empty_agent, method)(container, "V-RAM")


@pytest.mark.parametrize("dtype", [np.uint64, np.int64])
@pytest.mark.parametrize("method", ["get_reg_descs", "get_xfer_descs"])
def test_empty_descriptor_numpy_arrays(one_empty_agent, dtype, method):
    """A zero-row Nx3 numpy array converts to an empty typed list."""
    descs = getattr(one_empty_agent, method)(np.empty((0, 3), dtype=dtype), "DRAM")

    assert isinstance(descs, _DESC_METHODS[method])
    assert descs.getType() == bindings.DRAM_SEG
    assert descs.descCount() == 0
    assert descs.isEmpty()


@pytest.mark.parametrize("method", ["get_reg_descs", "get_xfer_descs"])
def test_empty_descriptor_numpy_validation(one_empty_agent, method):
    """Emptiness does not bypass numpy array shape, dtype, and mem-type validation."""
    # Wrong second dimension
    descs = getattr(one_empty_agent, method)(np.empty((0, 2), dtype=np.uint64), "DRAM")
    assert descs is None

    # Unsupported dtype is rejected by the native constructor
    with pytest.raises(ValueError, match="uint64 or int64"):
        getattr(one_empty_agent, method)(np.empty((0, 3), dtype=np.float64), "DRAM")

    # Missing memory type
    descs = getattr(one_empty_agent, method)(
        np.empty((0, 3), dtype=np.uint64), mem_type=None
    )
    assert descs is None


@pytest.mark.parametrize("method", list(_DESC_METHODS))
def test_empty_descriptor_typed_list_passthrough(one_empty_agent, method):
    """An already-typed empty list is returned as the same object, mem_type or not."""
    typed = _DESC_METHODS[method](bindings.DRAM_SEG)
    assert getattr(one_empty_agent, method)(typed) is typed
    assert getattr(one_empty_agent, method)(typed, "DRAM") is typed


def test_empty_descriptor_callers(one_empty_agent):
    """Higher-level APIs accept empty inputs like their typed-empty equivalents."""
    if "POSIX" not in one_empty_agent.plugin_list:
        pytest.skip("POSIX plugin not available")
    one_empty_agent.create_backend("POSIX")
    agent = one_empty_agent

    # An empty query returns an empty result list
    assert agent.query_memory([], "POSIX", "FILE") == []
    assert agent.query_memory(bindings.nixlRegDList(bindings.FILE_SEG), "POSIX") == []

    # An empty list behaves like the typed empty list for the callers that reject
    # one; the concrete error type is an internal detail, so assert parity only.
    with pytest.raises(Exception) as typed:
        agent.register_memory(bindings.nixlRegDList(bindings.FILE_SEG))
    with pytest.raises(type(typed.value)):
        agent.register_memory([], "FILE")

    with pytest.raises(Exception) as typed:
        agent.prep_xfer_dlist(
            "NIXL_INIT_AGENT", bindings.nixlXferDList(bindings.FILE_SEG)
        )
    with pytest.raises(type(typed.value)):
        agent.prep_xfer_dlist("NIXL_INIT_AGENT", [], "FILE")


def _prep_mem_view_worker(rank, exch_dir, backend_name):
    # One process per GPU. The remote overload of prep_mem_view needs a real
    # device-capable lane (cuda_ipc) to the peer, which is an inter-process /
    # inter-GPU mechanism -- a same-process, same-GPU loopback has no such lane
    # (UCX v1.21.x tolerated it, newer UCX rejects it with "lane not found for
    # element 0"). So each rank runs in its own process, on its own GPU, and the
    # two connect for real -- mirroring examples/device/ep.
    import json
    import sys
    import time

    peer = 1 - rank
    torch.cuda.set_device(rank)
    # Allocate the VRAM buffer (and its CUDA context) BEFORE creating the agent,
    # so the UCX worker comes up GPU-capable.
    buf = torch.zeros(1024, dtype=torch.uint8, device=f"cuda:{rank}")
    torch.cuda.synchronize()
    addr, size, dev = buf.data_ptr(), buf.numel(), rank
    name = f"pmv_agent_{rank}"

    agent = nixl_agent(name, nixl_agent_config(backends=[backend_name]))
    # Register BEFORE publishing metadata: get_agent_metadata() snapshots the
    # local section at call time, so the buffer must already be registered for
    # the peer to find a matching backend (else NIXL_ERR_NOT_FOUND).
    agent.register_memory(agent.get_reg_descs([(addr, size, dev, "")], mem_type="VRAM"))

    def _publish(tag, data=None):
        path = os.path.join(exch_dir, f"{tag}_{rank}")
        mode, payload = ("wb", data) if isinstance(data, bytes) else ("w", data or "")
        with open(path, mode) as f:
            f.write(payload)

    def _await(tag):
        path = os.path.join(exch_dir, f"{tag}_{peer}")
        while not os.path.exists(path):
            time.sleep(0.05)
        return path

    # File-based rendezvous: exchange agent metadata + the peer's buffer coords.
    _publish("md", agent.get_agent_metadata())
    _publish("info", json.dumps({"name": name, "addr": addr, "size": size, "dev": dev}))
    _publish("published")
    _await("published")
    with open(os.path.join(exch_dir, f"md_{peer}"), "rb") as f:
        peer_md = f.read()
    with open(os.path.join(exch_dir, f"info_{peer}")) as f:
        peer_info = json.load(f)
    agent.add_remote_agent(peer_md)

    # Establish the endpoint BEFORE prep_mem_view: the remote device mem-list needs
    # a live cuda_ipc lane, which only exists once the peers are connected. A notif
    # round-trip forces the wire-up to complete.
    agent.make_connection(peer_info["name"])
    agent.send_notif(peer_info["name"], b"connect")
    deadline = time.time() + 20
    while peer_info["name"] not in agent.get_new_notifs():
        assert time.time() < deadline, f"rank {rank}: no notif from peer"
        time.sleep(0.05)
    _publish("connected")
    _await("connected")

    # Local overload: a nixlXferDList describing this rank's own buffer.
    local_mvh = agent.prep_mem_view(
        agent.get_xfer_descs([(addr, size, dev)], mem_type="VRAM")
    )
    assert isinstance(local_mvh, int)
    assert local_mvh != 0

    # Remote overload: a nixlRemoteDList describing the peer's buffer on the peer's GPU.
    remote_descs = agent.get_remote_descs(
        [(peer_info["addr"], peer_info["size"], peer_info["dev"], peer_info["name"])],
        mem_type="VRAM",
    )
    remote_mvh = agent.prep_mem_view(remote_descs)
    assert isinstance(remote_mvh, int)
    assert remote_mvh != 0

    agent.release_mem_view(local_mvh)
    agent.release_mem_view(remote_mvh)

    # Final barrier: the remote overload reaches into the PEER's endpoint, so
    # neither rank may tear down until BOTH have finished every NIXL op --
    # otherwise one rank's exit kills the endpoint the other still needs.
    _publish("done")
    _await("done")

    # Both ranks are done. Exit hard, skipping Python/C++/UCX/CUDA destructors:
    # tearing those down in a spawned worker can segfault on exit (fragile
    # ordering / cross-process UCX disconnect), which would flake the test even
    # though the checks above passed. A raised assertion above still propagates
    # normally (mp.spawn writes an error file before this point).
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


@pytest.mark.timeout(120)
@pytest.mark.skipif(
    not bindings.HAVE_UCX_GPU_DEVICE_API,
    reason="prep_mem_view requires NIXL built against a UCX with the GPU device API",
)
@pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="prep_mem_view's remote overload needs a real cuda_ipc device peer, "
    "i.e. two GPUs driven by two processes",
)
def test_prep_mem_view(backend_name, capfd):
    # Two processes, one GPU each: this is the setup the UCX GPU device API is
    # built for (real cuda_ipc peers). Each worker asserts internally; mp.spawn
    # re-raises any worker failure here, so the test fails if either rank fails.
    #
    # capfd.disabled(): pytest captures stdout/stderr at the file-descriptor
    # level, and the spawned children write there from C (UCX/CUDA) -- leaving
    # that capture in place segfaults the children on teardown. Disabling it
    # around the spawn restores the real fds (equivalent to running with -s).
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory(prefix="pmv_exch_") as exch_dir:
        with capfd.disabled():
            mp.spawn(
                _prep_mem_view_worker,
                args=(exch_dir, backend_name),
                nprocs=2,
                join=True,
            )


@pytest.mark.parametrize("shape", [(), (0,), (1,), (2, 4)])
@pytest.mark.parametrize("as_list", [False, True])
@pytest.mark.parametrize("method", ["get_reg_descs", "get_xfer_descs"])
def test_tensor_descriptors(one_empty_agent, shape, as_list, method):
    """Single tensors and tensor lists describe their entire contiguous buffer."""
    tensor = torch.ones(shape, dtype=torch.float32)
    tensors = [tensor]
    if as_list:
        tensors.append(torch.arange(7, dtype=torch.uint8)[2:])
    expected = [(t.data_ptr(), t.numel() * t.element_size(), 0) for t in tensors]

    descs = getattr(one_empty_agent, method)(tensors if as_list else tensor)
    assert descs.getType() == bindings.DRAM_SEG
    assert descs.descCount() == len(tensors)
    assert [descs[i][:3] for i in range(len(tensors))] == expected


@pytest.mark.timeout(10, func_only=True)
def test_scalar_tensor_transfer(two_agents):
    """The tensor API can register and transfer a scalar without reshaping it."""
    source, target = two_agents
    source_tensor = torch.tensor(123.5)
    target_tensor = torch.tensor(0.0)
    source_reg = None
    target_reg = None
    handle = None
    remote_added = False

    try:
        source_reg = source.register_memory(source_tensor)
        target_reg = target.register_memory(target_tensor)
        assert source_reg is not None
        assert target_reg is not None
        source.add_remote_agent(target.get_agent_metadata())
        remote_added = True

        handle = source.initialize_xfer(
            "WRITE",
            source.get_xfer_descs(source_tensor),
            source.get_xfer_descs(target_tensor),
            target.name,
        )
        state = source.transfer(handle)
        deadline = time.monotonic() + 5
        while state == "PROC" and time.monotonic() < deadline:
            time.sleep(0.001)
            state = source.check_xfer_state(handle)

        assert state == "DONE"
        assert target_tensor.item() == source_tensor.item()
    finally:
        if handle is not None:
            source.release_xfer_handle(handle)
        if remote_added:
            source.remove_remote_agent(target.name)
        if source_reg is not None:
            source.deregister_memory(source_reg)
        if target_reg is not None:
            target.deregister_memory(target_reg)


def test_noncontiguous_tensor(one_empty_agent):
    cont_tensor = torch.arange(8).reshape(2, 4)
    non_cont_tensor = torch.transpose(cont_tensor, 0, 1)
    assert non_cont_tensor.is_contiguous() is False

    reg_descs = one_empty_agent.get_reg_descs(non_cont_tensor)
    assert reg_descs is None

    xfer_descs = one_empty_agent.get_xfer_descs(non_cont_tensor)
    assert xfer_descs is None


# monkeypatch limits scope of env change to this test
# skipping because plugin manager is only created one time statically
# (changing env here does nothing)
@pytest.mark.skip
def test_incorrect_plugin_env(monkeypatch):
    monkeypatch.setenv("NIXL_PLUGIN_DIR", "some/incorrect/path")

    with pytest.raises(RuntimeError):
        nixl_agent("bad env agent")


def _run_xfer_telemetry_check(agent1, agent2, expect_telemetry: bool = True) -> None:
    mem_size = 128
    addr1 = utils.malloc_passthru(mem_size)
    addr2 = utils.malloc_passthru(mem_size)

    try:
        reg1 = agent1.get_reg_descs([(addr1, mem_size, 0, "")], mem_type="DRAM")
        reg2 = agent2.get_reg_descs([(addr2, mem_size, 0, "")], mem_type="DRAM")
        agent1.register_memory(reg1)
        agent2.register_memory(reg2)

        agent1.add_remote_agent(agent2.get_agent_metadata())
        src = agent1.get_xfer_descs(
            [(addr1, mem_size // 2, 0), (addr1 + mem_size // 2, mem_size // 2, 0)],
            mem_type="DRAM",
        )
        dst = agent1.get_xfer_descs(
            [(addr2, mem_size // 2, 0), (addr2 + mem_size // 2, mem_size // 2, 0)],
            mem_type="DRAM",
        )

        handle = agent1.initialize_xfer("WRITE", src, dst, agent2.name, b"telem_msg")
        st = agent1.transfer(handle)
        assert st in ("DONE", "PROC")

        while True:
            st = agent1.check_xfer_state(handle)
            assert st in ("DONE", "PROC")
            if st == "DONE":
                break

        while not agent2.check_remote_xfer_done(agent1.name, b"telem_msg"):
            pass

        if not expect_telemetry:
            with pytest.raises(bindings.nixlNoTelemetryError):
                agent1.get_xfer_telemetry(handle)
            agent1.release_xfer_handle(handle)
            return

        telem = agent1.get_xfer_telemetry(handle)
        assert telem.descCount == 2
        assert telem.totalBytes == mem_size
        assert telem.startTime > 0
        assert telem.postDuration > 0
        assert telem.xferDuration > 0
        assert telem.xferDuration >= telem.postDuration

        agent1.release_xfer_handle(handle)
    finally:
        utils.free_passthru(addr1)
        utils.free_passthru(addr2)


def test_get_xfer_telemetry_without_sink(backend_name):
    # Telemetry enabled with no sink still collects in-process via the NOP
    # fallback, so get_xfer_telemetry() works. Clear any inherited sink vars so
    # the sinkless path is exercised.
    prev_enable = os.environ.get("NIXL_TELEMETRY_ENABLE")
    os.environ["NIXL_TELEMETRY_ENABLE"] = "y"
    prev_dir = os.environ.pop("NIXL_TELEMETRY_DIR", None)
    prev_exporter = os.environ.pop("NIXL_TELEMETRY_EXPORTER", None)
    try:
        agent1 = nixl_agent(
            str(uuid.uuid4()), nixl_conf=nixl_agent_config(backends=[backend_name])
        )
        agent2 = nixl_agent(
            str(uuid.uuid4()), nixl_conf=nixl_agent_config(backends=[backend_name])
        )
        _run_xfer_telemetry_check(agent1, agent2, expect_telemetry=True)
    finally:
        os.environ.pop("NIXL_TELEMETRY_ENABLE", None)
        if prev_enable is not None:
            os.environ["NIXL_TELEMETRY_ENABLE"] = prev_enable
        if prev_dir is not None:
            os.environ["NIXL_TELEMETRY_DIR"] = prev_dir
        if prev_exporter is not None:
            os.environ["NIXL_TELEMETRY_EXPORTER"] = prev_exporter


def test_get_xfer_telemetry_with_buffer(backend_name):
    os.environ["NIXL_TELEMETRY_ENABLE"] = "y"
    with tempfile.TemporaryDirectory() as telemetry_dir:
        os.environ["NIXL_TELEMETRY_DIR"] = telemetry_dir
        try:
            agent1 = nixl_agent(
                str(uuid.uuid4()), nixl_conf=nixl_agent_config(backends=[backend_name])
            )
            agent2 = nixl_agent(
                str(uuid.uuid4()), nixl_conf=nixl_agent_config(backends=[backend_name])
            )
            _run_xfer_telemetry_check(agent1, agent2)
        finally:
            os.environ.pop("NIXL_TELEMETRY_ENABLE")
            os.environ.pop("NIXL_TELEMETRY_DIR")


def test_get_xfer_telemetry_cfg(backend_name):
    os.environ["NIXL_TELEMETRY_ENABLE"] = "no"
    os.environ["NIXL_TELEMETRY_DIR"] = "/tmp/dummy"  # to be ignored
    try:
        agent1 = nixl_agent(
            str(uuid.uuid4()),
            nixl_conf=nixl_agent_config(
                capture_telemetry=True, backends=[backend_name]
            ),
        )
        agent2 = nixl_agent(
            str(uuid.uuid4()), nixl_conf=nixl_agent_config(backends=[backend_name])
        )
        _run_xfer_telemetry_check(agent1, agent2, expect_telemetry=False)
    finally:
        os.environ.pop("NIXL_TELEMETRY_ENABLE")
        os.environ.pop("NIXL_TELEMETRY_DIR")


_TRACEPARENT = re.compile(
    r"00-(?P<trace_id>[0-9a-f]{32})-(?P<span_id>[0-9a-f]{16})-(?P<flags>[0-9a-f]{2})"
)


def _nixl_plugin_dir():
    if "NIXL_PLUGIN_DIR" in os.environ:
        return os.environ["NIXL_PLUGIN_DIR"]
    with open("/proc/self/maps") as maps:
        for line in maps:
            path = line.split(maxsplit=5)[-1].strip()
            if os.path.basename(path) == "libnixl.so":
                return os.path.join(os.path.dirname(path), "plugins")
    return ""


_NIXL_PLUGIN_DIR = _nixl_plugin_dir()

requires_nvtx_plugin = pytest.mark.skipif(
    not _NIXL_PLUGIN_DIR
    or not os.path.isfile(os.path.join(_NIXL_PLUGIN_DIR, "libtrace_backend_nvtx.so")),
    reason="libtrace_backend_nvtx.so is not in NIXL's plugin directory",
)


@contextlib.contextmanager
def _xfer_handle(backend_name, prepped=False, trace=None):
    agent, target = (
        nixl_agent(
            str(uuid.uuid4()), nixl_conf=nixl_agent_config(backends=[backend_name])
        )
        for _ in range(2)
    )
    src = torch.ones(64, dtype=torch.uint8)
    dst = torch.zeros(64, dtype=torch.uint8)
    agent.register_memory(src)
    target.register_memory(dst)
    agent.add_remote_agent(target.get_agent_metadata())
    if prepped:
        local = agent.prep_xfer_dlist("NIXL_INIT_AGENT", src)
        remote = agent.prep_xfer_dlist(target.name, dst)
        handle = agent.make_prepped_xfer(
            "WRITE",
            local,
            [0],
            remote,
            [0],
            trace=trace,
        )
    else:
        handle = agent.initialize_xfer(
            "WRITE",
            agent.get_xfer_descs(src),
            agent.get_xfer_descs(dst),
            target.name,
            trace=trace,
        )
    try:
        yield agent, handle
    finally:
        agent.release_xfer_handle(handle)
        agent.remove_remote_agent(target.name)


# A backend can refuse release indefinitely. Keep the request and its dependencies
# alive for the test process in that case.
_unreleased_prepped_xfers: list = []


def test_prepped_xfer_numpy_index_range(two_agents):
    agent, target = two_agents
    src = torch.ones(64, dtype=torch.uint8)
    dst = torch.zeros_like(src)

    def release_request(handle):
        try:
            try:
                handle.release()
            except bindings.nixlRepostActiveError:
                if agent.check_xfer_state(handle) == "PROC":
                    agent.cancel_xfer_handle(handle)
                    deadline = time.monotonic() + 5
                    while agent.check_xfer_state(handle) == "PROC":
                        if time.monotonic() >= deadline:
                            raise
                handle.release()
        except BaseException:
            _unreleased_prepped_xfers.append(
                (handle, two_agents, src, dst, cleanup.pop_all())
            )
            raise

    with contextlib.ExitStack() as cleanup:
        for owner, buffer in ((agent, src), (target, dst)):
            reg = owner.register_memory(buffer)
            cleanup.callback(owner.deregister_memory, reg)
        agent.add_remote_agent(target.get_agent_metadata())
        cleanup.callback(agent.remove_remote_agent, target.name)
        local = agent.prep_xfer_dlist("NIXL_INIT_AGENT", src)
        cleanup.callback(local.release)
        remote = agent.prep_xfer_dlist(target.name, dst)
        cleanup.callback(remote.release)

        # These would all select descriptor zero after an unchecked int32 cast.
        for bad in (
            np.array([2**32], dtype=np.int64),
            np.array([-(2**32)], dtype=np.int64),
            np.array([2**63], dtype=np.uint64),
            np.array([0, 0, 2**32], dtype=">i8")[::2],
            # Exercise an interior lane and the tail of an odd-length array.
            np.array([0] * 7 + [2**32, 0], dtype=np.int64),
            np.array([0] * 8 + [2**63], dtype=np.uint64),
        ):
            valid = [0] * len(bad)
            for left, right in [(bad, valid), (valid, bad)]:
                with pytest.raises(ValueError, match="index"):
                    unexpected = agent.make_prepped_xfer(
                        "WRITE", local, left, remote, right
                    )
                    cleanup.callback(release_request, unexpected)

        handle = agent.make_prepped_xfer(
            "WRITE",
            local,
            np.array([0], dtype=np.int64),
            remote,
            np.zeros(1, np.uint64),
        )
        cleanup.callback(release_request, handle)
        _post_to_done(agent, handle)
        assert torch.equal(dst, src)


def _post_to_done(agent, handle, monitor=None, trace=None):
    state = agent.transfer(handle, monitor=monitor, trace=trace)
    deadline = time.monotonic() + 5
    while state == "PROC" and time.monotonic() < deadline:
        state = agent.check_xfer_state(handle)
    assert state == "DONE"


def _trace_info(agent, handle):
    info = agent.get_xfer_trace_info(handle)
    assert info is not None
    return info.requestId, info.execution, info.traceparent


def test_xfer_trace_info_without_tracing(monkeypatch, backend_name):
    monkeypatch.setenv("NIXL_TRACE_BACKENDS", "")
    with _xfer_handle(backend_name) as (agent, handle):
        assert agent.get_xfer_trace_info(handle) is None
        _post_to_done(agent, handle)
        assert agent.get_xfer_trace_info(handle) is None


@requires_nvtx_plugin
def test_xfer_trace_info_counts_posts(monkeypatch, backend_name):
    monkeypatch.setenv("NIXL_TRACE_BACKENDS", "nvtx")
    monkeypatch.setenv("NIXL_TRACE_NVTX_WITHOUT_PROFILER", "1")
    monkeypatch.setenv("NIXL_TRACE_SAMPLE_RATIO", "1")
    with _xfer_handle(backend_name) as (agent, handle):
        request_id, execution, _ = _trace_info(agent, handle)
        assert request_id != 0 and execution == 0
        for expected in (1, 2):
            _post_to_done(agent, handle)
            assert _trace_info(agent, handle)[:2] == (request_id, expected)


@requires_nvtx_plugin
def test_xfer_trace_info_unsampled_request_has_none(monkeypatch, backend_name):
    monkeypatch.setenv("NIXL_TRACE_BACKENDS", "nvtx")
    monkeypatch.setenv("NIXL_TRACE_NVTX_WITHOUT_PROFILER", "1")
    monkeypatch.setenv("NIXL_TRACE_SAMPLE_RATIO", "0")
    with _xfer_handle(backend_name) as (agent, handle):
        assert agent.get_xfer_trace_info(handle) is None
        _post_to_done(agent, handle)
        assert agent.get_xfer_trace_info(handle) is None


@requires_nvtx_plugin
def test_xfer_trace_info_prepped_handle(monkeypatch, backend_name):
    monkeypatch.setenv("NIXL_TRACE_BACKENDS", "nvtx")
    monkeypatch.setenv("NIXL_TRACE_NVTX_WITHOUT_PROFILER", "1")
    with _xfer_handle(backend_name, prepped=True) as (agent, handle):
        request_id, execution, _ = _trace_info(agent, handle)
        assert request_id != 0 and execution == 0
        _post_to_done(agent, handle)
        assert _trace_info(agent, handle)[:2] == (request_id, 1)


@requires_nvtx_plugin
def test_xfer_trace_info_sampled_posts_differ(monkeypatch, backend_name):
    monkeypatch.setenv("NIXL_TRACE_BACKENDS", "nvtx")
    monkeypatch.setenv("NIXL_TRACE_NVTX_WITHOUT_PROFILER", "1")
    monkeypatch.setenv("NIXL_TRACE_SAMPLE_RATIO", "1")
    with _xfer_handle(backend_name) as (agent, handle):
        posts = []
        for _ in range(2):
            _post_to_done(agent, handle)
            posts.append(_TRACEPARENT.fullmatch(_trace_info(agent, handle)[2]))
        first, second = posts
        assert first and second and first["flags"] == second["flags"] == "03"
        assert first["trace_id"] == second["trace_id"]
        assert first["span_id"] != second["span_id"]


@requires_nvtx_plugin
def test_xfer_trace_info_after_release(monkeypatch, backend_name):
    monkeypatch.setenv("NIXL_TRACE_BACKENDS", "nvtx")
    monkeypatch.setenv("NIXL_TRACE_NVTX_WITHOUT_PROFILER", "1")
    with _xfer_handle(backend_name) as (agent, handle):
        assert agent.get_xfer_trace_info(handle) is not None
        agent.release_xfer_handle(handle)
        assert agent.get_xfer_trace_info(handle) is None


@requires_nvtx_plugin
def test_xfer_trace_info_is_a_read_only_snapshot(monkeypatch, backend_name):
    monkeypatch.setenv("NIXL_TRACE_BACKENDS", "nvtx")
    monkeypatch.setenv("NIXL_TRACE_NVTX_WITHOUT_PROFILER", "1")
    with _xfer_handle(backend_name) as (agent, handle):
        _post_to_done(agent, handle)
        info = agent.get_xfer_trace_info(handle)
        values = _trace_info(agent, handle)
        _post_to_done(agent, handle)
        agent.release_xfer_handle(handle)
    assert values[1] == 1
    assert (info.requestId, info.execution, info.traceparent) == values
    for field in ("requestId", "execution", "traceparent"):
        with pytest.raises(AttributeError):
            setattr(info, field, getattr(info, field))


_APPLICATION = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"


@requires_nvtx_plugin
@pytest.mark.parametrize("prepped", [False, True])
def test_xfer_joins_a_supplied_trace_context(monkeypatch, backend_name, prepped):
    monkeypatch.setenv("NIXL_TRACE_BACKENDS", "nvtx")
    monkeypatch.setenv("NIXL_TRACE_NVTX_WITHOUT_PROFILER", "1")
    monkeypatch.setenv("NIXL_TRACE_SAMPLE_RATIO", "0")
    carrier = {"traceparent": _APPLICATION, "tracestate": "congo=t61rcWkgMzE"}
    application = _TRACEPARENT.fullmatch(_APPLICATION)
    with _xfer_handle(backend_name, prepped, carrier) as (agent, handle):
        created = _TRACEPARENT.fullmatch(_trace_info(agent, handle)[2])
    assert created and created["trace_id"] == application["trace_id"]
    assert created["span_id"] != application["span_id"]
    assert created["flags"] == "01"


@requires_nvtx_plugin
def test_transfer_joins_a_supplied_trace_context(monkeypatch, backend_name):
    monkeypatch.setenv("NIXL_TRACE_BACKENDS", "nvtx")
    monkeypatch.setenv("NIXL_TRACE_NVTX_WITHOUT_PROFILER", "1")
    monkeypatch.setenv("NIXL_TRACE_SAMPLE_RATIO", "1")
    application = _TRACEPARENT.fullmatch(_APPLICATION)
    with _xfer_handle(backend_name) as (agent, handle):
        request = _TRACEPARENT.fullmatch(_trace_info(agent, handle)[2])
        _post_to_done(agent, handle, trace={"traceparent": _APPLICATION})
        joined = _TRACEPARENT.fullmatch(_trace_info(agent, handle)[2])
        _post_to_done(agent, handle)
        own = _TRACEPARENT.fullmatch(_trace_info(agent, handle)[2])
    assert joined and joined["trace_id"] == application["trace_id"]
    assert own and own["trace_id"] == request["trace_id"]
    assert own["trace_id"] != application["trace_id"]


@requires_nvtx_plugin
@pytest.mark.timeout(10, func_only=True)
@pytest.mark.parametrize("named_backend", [False, True])
def test_send_notif_takes_a_trace_context(monkeypatch, backend_name, named_backend):
    monkeypatch.setenv("NIXL_TRACE_BACKENDS", "nvtx")
    monkeypatch.setenv("NIXL_TRACE_NVTX_WITHOUT_PROFILER", "1")
    agent, target = (
        nixl_agent(
            str(uuid.uuid4()), nixl_conf=nixl_agent_config(backends=[backend_name])
        )
        for _ in range(2)
    )
    agent.add_remote_agent(target.get_agent_metadata())
    target.add_remote_agent(agent.get_agent_metadata())
    try:
        agent.send_notif(
            target.name,
            b"traced",
            backend=backend_name if named_backend else None,
            trace={"traceparent": _APPLICATION, "baggage": "tenant=a"},
        )
        while not target.check_remote_xfer_done(agent.name, b"traced"):
            pass
    finally:
        agent.remove_remote_agent(target.name)
        target.remove_remote_agent(agent.name)


@requires_nvtx_plugin
@pytest.mark.parametrize("prepped", [False, True])
def test_xfer_takes_a_trace_baggage(monkeypatch, backend_name, prepped):
    monkeypatch.setenv("NIXL_TRACE_BACKENDS", "nvtx")
    monkeypatch.setenv("NIXL_TRACE_NVTX_WITHOUT_PROFILER", "1")
    monkeypatch.setenv("NIXL_TRACE_SAMPLE_RATIO", "1")
    with _xfer_handle(backend_name, prepped, {"baggage": "tenant=a"}) as (
        agent,
        handle,
    ):
        _post_to_done(agent, handle)
        _post_to_done(agent, handle, trace={"baggage": "step=2"})


def test_xfer_trace_info_binding_rejects_a_null_handle(one_empty_agent):
    with pytest.raises(bindings.nixlInvalidParamError):
        one_empty_agent.agent.getXferTraceInfo(0)


def test_xfer_trace_info_released_handle_skips_the_binding(one_empty_agent):
    handle = nixl_xfer_handle(one_empty_agent, 0)
    handle._released = True
    assert one_empty_agent.get_xfer_trace_info(handle) is None


def test_leaked_xfer_handle_is_queued_on_the_agent(one_empty_agent, monkeypatch):
    """A release that fails in the finalizer defers to the nixl_agent's leak list.

    The handle comes from initialize_xfer, so it holds whatever the agent passes
    it. That used to be the pybind agent, which has no leak list, and the handle
    was dropped without a trace.
    """

    class FailingNative:
        def createXferReq(self, *args, **kwargs):
            return 0xDEAD

        def releaseXferReq(self, handle):
            raise RuntimeError("release refused")

    monkeypatch.setattr(one_empty_agent, "agent", FailingNative())
    try:
        handle = one_empty_agent.initialize_xfer("WRITE", None, None, "peer")
        del handle
        gc.collect()

        assert one_empty_agent._leaked_xfer_handles == [0xDEAD]
    finally:
        # 0xDEAD is not a real request, so the agent's destructor must not
        # hand it to the native release once the real agent is back.
        one_empty_agent._leaked_xfer_handles.clear()


def test_cancel_xfer_handle_returns_nothing(backend_name):
    with _xfer_handle(backend_name) as (agent, handle):
        state = agent.transfer(handle)
        if state == "PROC":
            # No plugin cancels yet, so the transfer still completes.
            assert agent.cancel_xfer_handle(handle) is None
        deadline = time.monotonic() + 5
        while state == "PROC" and time.monotonic() < deadline:
            state = agent.check_xfer_state(handle)
        assert state == "DONE"
        agent.release_xfer_handle(handle)
        with pytest.raises(bindings.nixlInvalidParamError):
            agent.cancel_xfer_handle(handle)


@pytest.mark.timeout(10)
@pytest.mark.parametrize("prepped", [False, True])
@pytest.mark.parametrize("wait", ["wait_any", "wait_all"])
def test_completion_monitor_wait(backend_name, prepped, wait):
    """A wait returns the posted handle once, also when it is posted again."""
    if backend_name != "UCX":
        pytest.skip("completion monitors are supported by UCX only")
    with _xfer_handle(backend_name, prepped) as (agent, handle):
        monitor = nixl_completion_monitor(agent)
        assert monitor.fd() >= 0
        assert getattr(monitor, wait)(timeout_ms=0) == []
        for _ in range(2):
            agent.transfer(handle, monitor=monitor)
            assert monitor.size() == 1
            completions = getattr(monitor, wait)(timeout_ms=5000)
            assert len(completions) == 1
            assert completions[0][0] is handle
            assert completions[0][1] == "DONE"
            assert monitor.size() == 0


@pytest.mark.timeout(10)
@pytest.mark.parametrize("action", ["release", "switch"])
def test_completion_monitor_detach_before_wait(backend_name, action):
    if backend_name != "UCX":
        pytest.skip("completion monitors are supported by UCX only")
    with _xfer_handle(backend_name) as (agent, handle):
        monitor = nixl_completion_monitor(agent)
        _post_to_done(agent, handle, monitor)
        assert monitor.size() == 1
        if action == "release":
            handle.release()
        else:
            other = nixl_completion_monitor(agent)
            agent.transfer(handle, monitor=other)
            assert other.wait_all(timeout_ms=5000) == [(handle, "DONE")]
        assert monitor.size() == 0
        assert not monitor._handles
        assert monitor.wait_any(timeout_ms=0) == []


@pytest.mark.timeout(10)
@pytest.mark.parametrize("detached", [False, True])
def test_completion_monitor_failed_repost(backend_name, monkeypatch, detached):
    if backend_name != "UCX":
        pytest.skip("completion monitors are supported by UCX only")
    with _xfer_handle(backend_name) as (agent, handle):
        monitor = nixl_completion_monitor(agent)
        agent.transfer(handle, monitor=monitor)

        def fail_post(*args):
            if detached:
                # Simulate a backend failure after C++ detached the old request.
                assert monitor._monitor.waitAll(5000)
            raise bindings.nixlBackendError("repost failed")

        monkeypatch.setattr(bindings.nixlAgent, "postXferReq", fail_post)
        with pytest.raises(bindings.nixlBackendError, match="repost failed"):
            agent.transfer(handle)
        if detached:
            assert not monitor._handles
        else:
            assert monitor.wait_all(timeout_ms=5000) == [(handle, "DONE")]


@pytest.mark.timeout(10)
def test_completion_monitor_interrupted_post(backend_name, monkeypatch):
    """A signal handler that raises right after the post does not lose the transfer."""
    if backend_name != "UCX":
        pytest.skip("completion monitors are supported by UCX only")
    with _xfer_handle(backend_name) as (agent, handle):
        monitor = nixl_completion_monitor(agent)
        post = bindings.nixlAgent.postXferReq

        def interrupted_post(*args):
            post(*args)
            raise KeyboardInterrupt

        monkeypatch.setattr(bindings.nixlAgent, "postXferReq", interrupted_post)
        with pytest.raises(KeyboardInterrupt):
            agent.transfer(handle, monitor=monitor)
        assert monitor.wait_all(timeout_ms=5000) == [(handle, "DONE")]


@pytest.mark.timeout(10, method="thread")
def test_completion_monitor_interrupted_wait_all(backend_name, monkeypatch):
    if backend_name != "UCX":
        pytest.skip("completion monitors are supported by UCX only")

    # TCP reads stay pending until we progress the target.
    monkeypatch.setenv("NIXL_UCX_TLS", "tcp,cuda_copy")
    agent = nixl_agent(str(uuid.uuid4()))
    target = nixl_agent(str(uuid.uuid4()), nixl_agent_config(enable_prog_thread=False))
    src, dst = torch.ones(1), torch.zeros(3, 1)
    target.register_memory(src)
    agent.register_memory(dst)
    agent.add_remote_agent(target.get_agent_metadata())
    monitor = nixl_completion_monitor(agent)
    remote = agent.get_xfer_descs(src)
    first, second, third = (
        agent.initialize_xfer("READ", agent.get_xfer_descs(buf), remote, target.name)
        for buf in dst
    )

    def finish(handle):
        while agent.check_xfer_state(handle) == "PROC":
            target.get_new_notifs()

    agent.transfer(first, monitor=monitor)
    finish(first)
    for handle in (second, third):
        assert agent.transfer(handle, monitor=monitor) == "PROC"
    assert monitor.size() == 3

    previous = signal.signal(signal.SIGALRM, signal.default_int_handler)
    timer = signal.setitimer(signal.ITIMER_REAL, 0.02)
    try:
        with pytest.raises(KeyboardInterrupt):
            monitor.wait_all(timeout_ms=1000)
        assert monitor.size() == 3
        assert select.select([monitor], [], [], 0)[0] == [monitor]

        ticks = []
        signal.signal(signal.SIGALRM, lambda *_: ticks.append(True))
        start = time.monotonic()
        signal.setitimer(signal.ITIMER_REAL, 0.02, 0.02)
        assert monitor.wait_all(timeout_ms=100) == [(first, "DONE")]
        assert ticks and time.monotonic() - start >= 0.1
        assert monitor.size() == 2
        assert monitor.wait_any(timeout_ms=0) == []
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        signal.setitimer(signal.ITIMER_REAL, *timer)
        finish(second)
        finish(third)
    assert set(monitor.wait_any(timeout_ms=0)) == {(second, "DONE"), (third, "DONE")}
    assert monitor.size() == 0
    for handle in (first, second, third):
        handle.release()
    agent.remove_remote_agent(target.name)


@pytest.mark.timeout(10)
def test_completion_monitor_asyncio(backend_name):
    """An event loop waits on the monitor fd and collects without blocking."""
    if backend_name != "UCX":
        pytest.skip("completion monitors are supported by UCX only")

    async def post_and_wait(agent, handle, monitor):
        readable = asyncio.Event()
        loop = asyncio.get_running_loop()
        loop.add_reader(monitor, readable.set)
        try:
            agent.transfer(handle, monitor=monitor)
            completions = []
            while not completions:
                await asyncio.wait_for(readable.wait(), timeout=5)
                readable.clear()
                completions = monitor.wait_any(timeout_ms=0)
            return completions
        finally:
            loop.remove_reader(monitor)

    with _xfer_handle(backend_name) as (agent, handle):
        monitor = nixl_completion_monitor(agent)
        assert asyncio.run(post_and_wait(agent, handle, monitor)) == [(handle, "DONE")]
        assert monitor.size() == 0
