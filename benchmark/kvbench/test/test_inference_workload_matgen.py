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

from pathlib import Path

import pytest
import yaml

from . import inference_workload_matgen as matgen


def test_prefill_delay_adds_independent_requests(tmp_path, monkeypatch):
    requests = iter([matgen.UserRequest(2), matgen.UserRequest(3)])
    monkeypatch.setattr(matgen.UserRequest, "rand", lambda *args: next(requests))
    matgen.main(
        num_user_requests=2,
        task_config=matgen.TaskConfig(batch_size=2),
        num_prefill_gpus=1,
        num_decode_gpus=1,
        prefill_worker_config=matgen.WorkerConfig(tp=1),
        decode_worker_config=matgen.WorkerConfig(tp=1),
        model_config=matgen.ModelConfig(hidden_size=4, num_layers=1),
        results_dir=tmp_path,
        flops_per_gpu=32,
    )
    workload = yaml.safe_load((tmp_path / "metadata.yaml").read_text())
    (pattern,) = workload["traffic_patterns"]
    delay = pattern["sleep_before_launch_sec"]
    expected = pytest.approx(18.0 + 28.5)
    if delay != expected:
        pytest.fail(f"Expected prefill delay {expected} s, got {delay} s")


@pytest.mark.parametrize(
    "storage_only,all_nodes", [(False, False), (True, False), (True, True)]
)
def test_replay_preserves_kv_bytes(tmp_path, monkeypatch, storage_only, all_nodes):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from main import load_tp_file, parse_storage_config

    worker = matgen.WorkerConfig(tp=1)
    matgen.main(
        num_user_requests=2,
        task_config=matgen.TaskConfig(min_isl=8193, max_isl=8193),
        num_prefill_gpus=2,
        num_decode_gpus=0 if storage_only else 1,
        prefill_worker_config=worker,
        decode_worker_config=worker,
        model_config=matgen.PREDEFINED_MODELS["llama-8b"],
        results_dir=tmp_path,
        prefix_hit_rate=0.1,
        storage_only=storage_only,
        all_nodes_per_pattern=all_nodes,
    )

    size = 8193 * 128 * 1024
    workload = yaml.safe_load((tmp_path / "metadata.yaml").read_text())
    for idx, entry in enumerate(workload["traffic_patterns"]):
        pattern = load_tp_file(tmp_path / entry["tp_file"])
        if not storage_only:
            assert pattern["rdma"][idx, 2] == size
        ops = parse_storage_config(pattern, idx, tmp_path)
        assert set(ops) == ({0, 1} if all_nodes else {idx})
        for op in ops.values():
            assert op.read_size == size // 10
            assert op.write_size == size - size // 10


@pytest.mark.parametrize("storage_only", [True, False])
def test_uneven_shards_keep_the_last_bytes(tmp_path, monkeypatch, storage_only):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from main import load_tp_file, parse_storage_config

    matgen.main(
        num_user_requests=1,
        task_config=matgen.TaskConfig(min_isl=8194, max_isl=8194),
        num_prefill_gpus=3,
        num_decode_gpus=0 if storage_only else 9,
        prefill_worker_config=matgen.WorkerConfig(tp=1, cp=3),
        decode_worker_config=matgen.WorkerConfig(tp=9),
        model_config=matgen.PREDEFINED_MODELS["llama-8b"],
        results_dir=tmp_path,
        prefix_hit_rate=0.1,
        storage_only=storage_only,
    )

    pattern = load_tp_file(tmp_path / "tps/tp_0.tp")
    ops = parse_storage_config(pattern, 0, tmp_path)
    assert sum(op.file_size for op in ops.values()) == 8194 * 128 * 1024
    if not storage_only:
        for rank, op in ops.items():
            assert pattern["rdma"][rank].sum() == op.file_size
