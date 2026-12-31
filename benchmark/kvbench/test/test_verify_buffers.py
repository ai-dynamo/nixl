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
import test.sequential_custom_traffic_perftest as sequential  # noqa: E402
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


@pytest.mark.parametrize("rank", [0, 1, 255, 256])
def test_recv_unwritten_byte_differs_from_the_sender_byte(rank):
    assert ctp.recv_unwritten_byte(rank) != ctp.rank_fill_byte(rank)


def test_mark_recv_bufs_unwritten():
    # Rank 1 receives from ranks 0 and 2; each chunk starts with a byte that
    # is not its sender's, including rank 0 whose fill byte is 0.
    matrix = [[0, 4096, 0], [0, 0, 0], [0, 8192, 0]]
    perftest = _perftest(1)
    perftest.world_size = 3
    perftest.send_buf = ctp.NixlBuffer(0, mem_type="cpu", nixl_agent=_FakeAgent())
    perftest.recv_buf = ctp.NixlBuffer(
        ctp.NixlBuffer.aligned_total_size([4096, 0, 8192]),
        mem_type="cpu",
        nixl_agent=_FakeAgent(),
    )
    _, recv_bufs = perftest._get_bufs(_pattern(matrix))
    # _get_bufs itself leaves the chunks alone (non-verify runs skip the fill).
    for src in (0, 2):
        assert torch.all(recv_bufs[src].view(torch.uint8) == 0)
    perftest._mark_recv_bufs_unwritten(recv_bufs)
    for src in (0, 2):
        assert torch.all(
            recv_bufs[src].view(torch.uint8) == ctp.recv_unwritten_byte(src)
        )


def test_sequential_verifies_before_reusing_the_receive_buffer(monkeypatch):
    # Rank 2 receives into the same bytes, first from 0, then from 1.
    shared = torch.zeros(16, dtype=torch.uint8)
    patterns = [
        _pattern([[0, 0, 16], [0, 0, 0], [0, 0, 0]]),
        _pattern([[0, 0, 0], [0, 0, 16], [0, 0, 0]]),
    ]
    state = sequential.RunState(
        tp_handles=[[], []],
        storage_read_handles=[[], []],
        storage_write_handles=[[], []],
        tp_bufs=[([], [shared, None, None]), ([], [None, shared, None])],
        results={"metadata": {"iters": [{}]}},
    )
    seen = []

    def barrier(ranks=None):
        if ranks:
            seen.append((sorted(ranks), shared.tolist()))

    rt = types.SimpleNamespace(barrier=barrier, allgather_obj=lambda x: [x])
    monkeypatch.setattr(ctp, "dist_rt", rt)
    monkeypatch.setattr(sequential, "dist_rt", rt)
    bench = sequential.SequentialCTPerftest.__new__(sequential.SequentialCTPerftest)
    bench.my_rank = 2
    bench.n_iters = 1
    bench.traffic_patterns = patterns
    bench._clear_stale_notifications = lambda: 0
    verify = bench._verify_tp

    def check(tp, bufs, verbose):
        verify(tp, bufs, verbose)
        seen.append(("checked", tp.senders_ranks()))

    bench._verify_tp = check

    def receive(tp, senders, tag):
        shared.fill_(ctp.rank_fill_byte(senders[0]))
        return {senders[0]: 1.0}

    bench._wait_for_rdma_notifications = receive
    bench._run_workload_phase(state, verify_buffers=True, print_recv_buffers=False)
    assert seen == [
        ([0, 2], [ctp.recv_unwritten_byte(0)] * 16),
        ("checked", [0]),
        ([1, 2], [ctp.recv_unwritten_byte(1)] * 16),
        ("checked", [1]),
    ]


@pytest.mark.parametrize("verify", [True, False])
def test_ct_run_syncs_ranks_after_marking_and_before_transfers(monkeypatch, verify):
    events = []
    recv_bufs = [torch.zeros(16, dtype=torch.uint8), None]
    monkeypatch.setattr(
        ctp,
        "dist_rt",
        types.SimpleNamespace(
            get_rank=lambda: 1,
            barrier=lambda *a, **k: events.append("barrier"),
            allgather_obj=lambda x: [x],
        ),
    )
    perftest = _perftest(1)
    perftest.warmup_iters = 1
    perftest.iters = 1
    perftest.traffic_pattern = _pattern([[0, 16], [0, 0]])
    perftest._share_md = lambda: None
    perftest._prepare_tp = lambda tp: ([], [None, None], recv_bufs)
    perftest._mark_recv_bufs_unwritten = lambda bufs: events.append("mark")
    perftest._run_tp = lambda handles: events.append("xfer") or []
    perftest._wait = lambda handles: None
    perftest._verify_tp = lambda *a, **k: None
    perftest._destroy = lambda handles: None
    perftest.run(verify_buffers=verify)
    if verify:
        assert events[:3] == ["mark", "barrier", "xfer"]
    else:
        assert "mark" not in events and events[0] == "xfer"


def test_verify_rejects_a_chunk_rank_0_never_wrote():
    # Before receive chunks were marked, rank 0's untouched (zeroed) chunk
    # matched its fill byte 0 and passed.
    matrix = [[0, 4096], [0, 0]]
    perftest = _perftest(1)
    perftest.world_size = 2
    perftest.send_buf = ctp.NixlBuffer(0, mem_type="cpu", nixl_agent=_FakeAgent())
    perftest.recv_buf = ctp.NixlBuffer(4096, mem_type="cpu", nixl_agent=_FakeAgent())
    pattern = _pattern(matrix)
    _, recv_bufs = perftest._get_bufs(pattern)
    perftest._mark_recv_bufs_unwritten(recv_bufs)
    with pytest.raises(AssertionError, match="not all 0"):
        perftest._verify_tp(pattern, recv_bufs)


def _reuse_with_larger_read_region(tmp_path, refresh):
    from test.storage_backend import FilesystemBackend

    backend = FilesystemBackend.__new__(FilesystemBackend)
    backend.refresh_reused_read_region = refresh
    path = tmp_path / "rank_1.bin"
    # First run: 4 KiB read region, 4 KiB write region, then rank 1 stores
    # rank 7's data in its write region.
    backend._ensure_file(path, 8192, 4096, 1)
    with open(path, "r+b") as f:
        f.seek(4096)
        f.write(bytes([7]) * 4096)
    # Second run, same total size, larger read region: reads must not see
    # rank 7's bytes.
    backend._ensure_file(path, 8192, 8192, 1)
    return path.read_bytes()


def test_reused_storage_file_read_region_is_prefilled_again_for_verify(tmp_path):
    assert _reuse_with_larger_read_region(tmp_path, refresh=True) == bytes([1]) * 8192


def test_reused_storage_file_is_left_alone_without_verify(tmp_path):
    # Non-verify reruns skip the prefill, as on main.
    data = _reuse_with_larger_read_region(tmp_path, refresh=False)
    assert data == bytes([1]) * 4096 + bytes([7]) * 4096
