# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import pytest

from . import inference_workload_matgen as matgen


def test_head_dim_defaults_to_hidden_size_over_heads():
    model = matgen.ModelConfig(
        hidden_size=8192, num_layers=80, num_heads=64, num_kv_heads=8
    )
    assert model.head_dim == 128
    assert model.bytes_per_token() == 2 * 128 * 8 * 80 * 2


def test_explicit_head_dim_sizes_the_kv_cache():
    # Qwen3-30B-A3B: hidden 2048, 32 query heads, 4 KV heads, head_dim 128.
    model = matgen.ModelConfig(
        hidden_size=2048, num_layers=48, num_heads=32, num_kv_heads=4, head_dim=128
    )
    assert model.head_dim == 128
    assert model.bytes_per_token() == 2 * 128 * 4 * 48 * 2


@pytest.mark.parametrize("head_dim", [0, -128])
def test_non_positive_head_dim_is_rejected(head_dim):
    with pytest.raises(ValueError, match="head_dim must be a positive integer"):
        matgen.ModelConfig(
            hidden_size=2048, num_layers=2, num_heads=8, head_dim=head_dim
        )


def test_derived_head_dim_of_zero_is_rejected():
    # More heads than hidden units would floor the derived head_dim to 0 and
    # silently zero the KV size and the attention term of the compute estimate.
    with pytest.raises(ValueError, match=r"hidden_size // num_heads \(16 // 32\)"):
        matgen.ModelConfig(hidden_size=16, num_layers=2, num_heads=32)


def test_explicit_head_dim_is_kept_when_the_derived_one_would_be_zero():
    model = matgen.ModelConfig(hidden_size=16, num_layers=2, num_heads=32, head_dim=128)
    assert model.resolved_head_dim == 128


def test_resolved_head_dim_matches_the_default():
    model = matgen.ModelConfig(hidden_size=4096, num_layers=2, num_heads=32)
    assert model.resolved_head_dim == model.head_dim == 128


def test_explicit_head_dim_without_gqa():
    model = matgen.ModelConfig(
        hidden_size=2048, num_layers=2, num_heads=8, head_dim=128, dtype_size=1
    )
    assert model.bytes_per_token() == 2 * 128 * 8 * 2 * 1


@pytest.mark.parametrize(
    "name, bytes_per_token",
    [
        ("llama-8b", 2 * 128 * 8 * 32 * 2),
        ("llama-70b", 2 * 128 * 8 * 80 * 2),
        ("llama-405b", 2 * 128 * 8 * 126 * 2),
        ("qwen3-30B", 2 * 128 * 4 * 48 * 2),
        ("deepseek-r1-distill-llama-70b", 2 * 128 * 8 * 80 * 2),
        ("deepseek-r1", (512 + 64) * 61 * 2),
    ],
)
def test_predefined_model_kv_bytes(name, bytes_per_token):
    assert matgen.PREDEFINED_MODELS[name].bytes_per_token() == bytes_per_token


def test_qwen3_30b_preset_matches_its_config():
    model = matgen.PREDEFINED_MODELS["qwen3-30B"]
    assert (model.hidden_size, model.head_dim) == (2048, 128)


def _compute_time(model, isl=1000, flops_per_gpu=1.0):
    batch = matgen.Batch(user_requests=[matgen.UserRequest(isl=isl)])
    return matgen.estimate_compute_time(
        batch, model, matgen.WorkerConfig(tp=1), flops_per_gpu=flops_per_gpu
    )


def test_compute_time_unchanged_when_head_dim_is_derived():
    model = matgen.PREDEFINED_MODELS["llama-8b"]
    S, H, L = 1000, 4096, 32
    assert _compute_time(model, isl=S) == 4 * S**2 * H * L + 16 * S * H**2 * L


def test_compute_time_uses_attention_width_for_explicit_head_dim():
    # Qwen3-30B-A3B attends over 32 * 128 = 4096 dims while hidden_size is 2048.
    model = matgen.PREDEFINED_MODELS["qwen3-30B"]
    S, H, L = 1000, 2048, 48
    attn_width = 32 * 128
    assert _compute_time(model, isl=S) == 4 * S**2 * attn_width * L + 16 * S * H**2 * L


def test_batched_compute_time_squares_each_sequence_over_attention_width():
    # Attention is per request: two requests cost isl_1² + isl_2², not (sum)².
    model = matgen.PREDEFINED_MODELS["qwen3-30B"]
    H, L, attn_width = 2048, 48, 32 * 128
    batch = matgen.Batch(
        user_requests=[matgen.UserRequest(isl=1000), matgen.UserRequest(isl=3000)]
    )
    got = matgen.estimate_compute_time(
        batch, model, matgen.WorkerConfig(tp=1), flops_per_gpu=1.0
    )
    attn = 4 * (1000**2 + 3000**2) * attn_width * L
    mlp = 16 * 4000 * H**2 * L
    assert got == attn + mlp


@pytest.mark.parametrize("prefill_tp, decode_tp", [(1, 1), (4, 8), (8, 8)])
def test_deepseek_r1_ranks_move_the_whole_latent(tmp_path, prefill_tp, decode_tp):
    # The MLA latent is replicated on every TP rank: each decode rank receives
    # all of it, and each prefill rank reads it once however many peers it has.
    isl = 1024
    latent = (512 + 64) * 61 * 2 * isl
    matgen.main(
        num_user_requests=1,
        task_config=matgen.TaskConfig(
            isl_mean=isl, isl_scale=0, min_isl=isl, max_isl=isl
        ),
        num_prefill_gpus=prefill_tp,
        num_decode_gpus=decode_tp,
        prefill_worker_config=matgen.WorkerConfig(tp=prefill_tp),
        decode_worker_config=matgen.WorkerConfig(tp=decode_tp),
        model_config=matgen.PREDEFINED_MODELS["deepseek-r1"],
        results_dir=tmp_path,
        prefix_hit_rate=1.0,
    )
    rdma, read = (tmp_path / "tps" / "tp_0.tp").read_text().split("[read]")
    rows = [line.split() for line in rdma.splitlines()[1:] if line]
    size = matgen.format_size(latent)
    for column in list(zip(*rows))[prefill_tp:]:
        assert [cell for cell in column if cell != "0"] == [size]
    assert read.split() == [size] * prefill_tp + ["0"] * decode_tp
