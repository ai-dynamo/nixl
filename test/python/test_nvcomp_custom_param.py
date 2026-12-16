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

import struct
from contextlib import ExitStack

import pytest

import nixl._bindings as bindings
from nixl._api import nixl_agent, nixl_agent_config

# A hung transfer must stop the process before pytest tears down its buffers.
pytestmark = pytest.mark.timeout(60, method="thread")


@pytest.fixture
def nvcomp_buffers():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("NVCOMP requires a CUDA device")
    agent = nixl_agent("nvcomp-python", nixl_agent_config(backends=[]))
    if not agent.get_plugin_mem_types("NVCOMP"):
        pytest.skip("NVCOMP plugin is unavailable")
    agent.create_backend("NVCOMP")
    source = torch.tensor(
        [31, 60, 31, 61, 63, 60, 31, 60], dtype=torch.uint8, device="cuda"
    ).repeat(1 << 17)
    wire = torch.zeros_like(source)
    decoded = torch.empty_like(source)
    torch.cuda.synchronize()
    with ExitStack() as cleanup:
        for buffer in (source, wire, decoded):
            reg = agent.register_memory(buffer, backends=["NVCOMP"])
            cleanup.callback(agent.deregister_memory, reg, backends=["NVCOMP"])
        yield agent, source, wire, decoded


@pytest.fixture(params=[False, True], ids=["direct", "prepared"])
def nvcomp_request(nvcomp_buffers, request):
    agent, source, wire, decoded = nvcomp_buffers
    with ExitStack() as cleanup:

        def create(operation, plain, *track, **kwargs):
            local = agent.get_xfer_descs(plain)
            remote = agent.get_xfer_descs(wire)
            if not request.param:
                return agent.initialize_xfer(
                    operation,
                    local,
                    remote,
                    agent.name,
                    b"",
                    ["NVCOMP"],
                    *track,
                    **kwargs,
                )
            local_side = agent.prep_xfer_dlist("", local)
            cleanup.callback(local_side.release)
            remote_side = agent.prep_xfer_dlist(agent.name, remote)
            cleanup.callback(remote_side.release)
            return agent.make_prepped_xfer(
                operation,
                local_side,
                [0],
                remote_side,
                [0],
                b"",
                ["NVCOMP"],
                True,
                *track,
                **kwargs,
            )

        yield create


def complete(agent, request):
    try:
        status = agent.transfer(request)
        while status == "PROC":
            status = agent.check_xfer_state(request)
        assert status == "DONE"
    finally:
        request.release()


def first_frame(wire):
    # The first phase has a fixed header, two uint64 chunk tables, then payload.
    data = wire.cpu().numpy().tobytes()
    magic, _, action, payload, _, chunks = struct.unpack_from("<4sHHQQQ", data)
    assert magic == b"NXNV" and action == 0 and payload > 0 and chunks > 0
    offsets_and_sizes = struct.unpack_from(f"<{2 * chunks}Q", data, 32)
    payload_start = 32 + 16 * chunks
    return tuple(
        data[payload_start + offset : payload_start + offset + size]
        for offset, size in zip(
            offsets_and_sizes[:chunks], offsets_and_sizes[chunks:], strict=True
        )
    )


def test_nvcomp_custom_param_selects_dtype(nvcomp_buffers, nvcomp_request):
    import torch

    agent, source, wire, decoded = nvcomp_buffers
    frames = []
    for options in (
        {},
        {"custom_param": b"data_type=FLOAT16"},
        {"custom_param": b"data_type=UCHAR"},
    ):
        wire.zero_()
        decoded.zero_()
        # NIXL uses its own stream.
        torch.cuda.synchronize()
        complete(agent, nvcomp_request("WRITE", source, **options))
        frames.append(first_frame(wire))
        complete(agent, nvcomp_request("READ", decoded, **options))
        assert torch.equal(source, decoded)
    assert frames[0] == frames[1], "the default dtype must be FLOAT16"
    assert frames[0] != frames[2], "selecting UCHAR must change the encoded frame"


@pytest.mark.parametrize(
    "blob", [b"data_type=BOGUS", b"data_type=UCHAR\0\ncompression_algorithm=ANS"]
)
def test_nvcomp_custom_param_rejects_bad_bytes(nvcomp_buffers, nvcomp_request, blob):
    _, source, _, _ = nvcomp_buffers
    with pytest.raises(bindings.nixlInvalidParamError):
        nvcomp_request("WRITE", source, custom_param=blob)
