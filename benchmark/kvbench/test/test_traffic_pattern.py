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

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test.traffic_pattern import StorageOp, TrafficPattern  # noqa: E402

from main import load_matrix, load_tp_file  # noqa: E402


def test_legacy_matrix(tmp_path):
    path = tmp_path / "legacy.txt"
    path.write_text("0 1.5K 0\n2M 0 1b\n0 1.5K 0\n")
    expected = [[0, 1536, 0], [2 << 20, 0, 1], [0, 1536, 0]]
    np.testing.assert_array_equal(load_matrix(path), expected)
    np.testing.assert_array_equal(load_tp_file(path)["rdma"], expected)


def test_mixed_pattern(tmp_path):
    path = tmp_path / "mixed.tp"
    path.write_text(
        "# one sending rank\n[RDMA]\n0 0 0\n1k 0 2K\n0 0 0\n"
        "[read]\n1K 0\n2M\n[write]\n0\n1b 0\n"
    )
    data = load_tp_file(path)
    assert data["read"] == ["1K", "0", "2M"]
    assert data["write"] == ["0", "1b", "0"]
    np.testing.assert_array_equal(data["rdma"], [[0, 0, 0], [1024, 0, 2048], [0, 0, 0]])


@pytest.mark.parametrize(
    "source, error",
    [
        ("0 1\n0\n", "not rectangular"),
        ("0 1\n", "must be square"),
        ("[rdma]\n0\n[rdma]\n0\n", "duplicate section"),
        ("0\n[read]\n0 0\n", "implies 1 ranks"),
    ],
)
def test_invalid_pattern(tmp_path, source, error):
    path = tmp_path / "invalid.tp"
    path.write_text(source)
    with pytest.raises(ValueError, match=error):
        load_tp_file(path)


def test_rank_lists():
    matrix = np.array([[0, 2, -1, 0], [0, 0, 0, 0], [4, 1, 0, 0], [0, 0, 0, 0]])
    storage = {3: StorageOp("file", 1, 0, 1, 0, 0)}
    pattern = TrafficPattern("cpu", matrix=matrix, storage_ops=storage)
    assert pattern.senders_ranks() == [0, 2]
    assert pattern.receivers_ranks() == [0, 1]
    assert pattern.receivers_ranks([0]) == [1]
    assert pattern.receivers_ranks([2, 0, 0]) == [0, 1]
    assert pattern.receivers_ranks([]) == []
    assert pattern.all_participating_ranks() == [0, 1, 2, 3]
    pattern.receivers_ranks().clear()
    assert pattern.receivers_ranks() == [0, 1]


@pytest.mark.parametrize("matrix", [None, np.array([]), np.zeros((3, 3))])
def test_no_rdma(matrix):
    pattern = TrafficPattern("cpu", matrix=matrix)
    assert not pattern.has_rdma()
    assert pattern.receivers_ranks([]) == []
    assert pattern.receivers_ranks() == []
    assert pattern.senders_ranks() == []
