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

"""Unit tests for the ct-perftest --verify-buffers check (no etcd, no GPU)."""

import os
import sys
import types

import pytest  # type: ignore

p = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, p + "/../")

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("nixl._api")

# runtime.etcd_rt connects to etcd at import time; these checks do not need
# it, so give the perftest module a stand-in.
if "runtime.etcd_rt" not in sys.modules:
    _etcd_stub = types.ModuleType("runtime.etcd_rt")
    _etcd_stub.etcd_dist_utils = None  # type: ignore[attr-defined]
    sys.modules["runtime.etcd_rt"] = _etcd_stub

import test.custom_traffic_perftest as ctp  # noqa: E402
from test.traffic_pattern import TrafficPattern  # noqa: E402


class _FakeAgent:
    """Just enough of nixl_agent for NixlBuffer to register and release."""

    def get_reg_descs(self, buf):
        return object()

    def register_memory(self, descs, backends=None):
        return descs

    def deregister_memory(self, descs, backends=None):
        pass


@pytest.fixture(autouse=True)
def _fake_dist_rt(monkeypatch):
    monkeypatch.setattr(ctp, "dist_rt", types.SimpleNamespace(get_rank=lambda: 0))


def _perftest(my_rank):
    perftest = ctp.CTPerftest.__new__(ctp.CTPerftest)
    perftest.my_rank = my_rank
    return perftest


def _pattern(matrix):
    return TrafficPattern(mem_type="cpu", matrix=np.array(matrix))


def _sent(rank, size):
    """The chunk a sender ships: a slice of its send buffer after the fill."""
    buf = ctp.NixlBuffer(size, mem_type="cpu", nixl_agent=_FakeAgent())
    buf.fill_bytes(ctp.rank_fill_byte(rank))
    return buf.get_chunk(size, 0).clone()


@pytest.mark.parametrize(
    "rank, byte", [(0, 0), (1, 1), (255, 255), (256, 0), (300, 44)]
)
def test_rank_fill_byte(rank, byte):
    assert ctp.rank_fill_byte(rank) == byte


@pytest.mark.parametrize("dtype", [torch.int8, torch.float16, torch.int32])
def test_fill_bytes_sets_every_byte(dtype):
    buf = ctp.NixlBuffer(8192, mem_type="cpu", nixl_agent=_FakeAgent(), dtype=dtype)
    buf.fill_bytes(200)
    assert torch.all(buf.buf.view(torch.uint8) == 200)


def test_verify_accepts_data_from_every_sender():
    # Rank 0 receives from ranks 1, 2 and 200; rank 200's byte wraps past
    # the int8 range of the default buffer dtype.
    world = 201
    matrix = [[0] * world for _ in range(world)]
    matrix[1][0], matrix[2][0], matrix[200][0] = 5000, 4096, 12
    recv_bufs = [None] * world
    for src in (1, 2, 200):
        recv_bufs[src] = _sent(src, matrix[src][0])

    _perftest(0)._verify_tp(_pattern(matrix), recv_bufs)


def test_verify_rejects_data_from_the_wrong_sender():
    matrix = [[0, 0], [4096, 0]]
    # Rank 1's slot holds zeros, as it did when senders never filled their buffers.
    recv_bufs = [None, _sent(0, 4096)]
    with pytest.raises(AssertionError, match="not all 1"):
        _perftest(0)._verify_tp(_pattern(matrix), recv_bufs)


def test_verify_rejects_a_short_buffer():
    matrix = [[0, 0], [8192, 0]]
    with pytest.raises(AssertionError, match="holds 4096 bytes"):
        _perftest(0)._verify_tp(_pattern(matrix), [None, _sent(1, 4096)])


def test_verify_rejects_a_missing_buffer():
    matrix = [[0, 0], [4096, 0]]
    with pytest.raises(RuntimeError, match="verification failed"):
        _perftest(0)._verify_tp(_pattern(matrix), [None, None])
