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

"""Unit tests for SequentialCTPerftest._percentile_stats (no etcd, no GPU)."""

import os
import sys
import types

import pytest  # type: ignore

p = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, p + "/../")

pytest.importorskip("torch")
pytest.importorskip("nixl._api")

# runtime.etcd_rt connects to etcd at import time; the stats helper does not
# need it, so give the perftest module a stand-in.
if "runtime.etcd_rt" not in sys.modules:
    _etcd_stub = types.ModuleType("runtime.etcd_rt")
    _etcd_stub.etcd_dist_utils = None  # type: ignore[attr-defined]
    sys.modules["runtime.etcd_rt"] = _etcd_stub

from test.sequential_custom_traffic_perftest import (  # noqa: E402
    SequentialCTPerftest,
)


def _stats(n):
    # Latencies n..1 (unsorted), so the result does not depend on input order.
    lats = [float(i) for i in range(n, 0, -1)]
    return SequentialCTPerftest._percentile_stats(lats)


@pytest.mark.parametrize(
    "n, p50, p90, p99",
    [
        (1, 1, 1, 1),
        (5, 3, 5, 5),
        (10, 5, 9, 10),
        (20, 10, 18, 20),
        (99, 50, 90, 99),
        (100, 50, 90, 99),
        (1000, 500, 900, 990),
    ],
)
def test_nearest_rank_percentiles(n, p50, p90, p99):
    stats = _stats(n)
    assert stats["p50"] == p50
    assert stats["p90"] == p90
    assert stats["p99"] == p99
    assert stats["min"] == 1
    assert stats["max"] == n
    assert stats["avg"] == pytest.approx((n + 1) / 2)


def test_p90_of_default_isolation_iters_is_not_the_max():
    # --isolation-iters defaults to 10; a single slow outlier must not
    # become the reported p90.
    lats = [1.0] * 9 + [50.0]
    stats = SequentialCTPerftest._percentile_stats(lats)
    assert stats["p90"] == 1.0
    assert stats["max"] == 50.0
