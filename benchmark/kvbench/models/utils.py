# SPDX-FileCopyrightText: Copyright (c) 2025-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import argparse
import math

from models.model_config import ModelConfig
from models.models import BaseModelArch


def get_precision_size(precision: str) -> int:
    if precision == "fp8":
        return 1
    elif precision == "int8":
        return 1
    elif precision == "fp16":
        return 2
    elif precision == "bfloat16":
        return 2
    else:
        raise ValueError(f"Unsupported precision: {precision}")


def kv_heads_per_rank(num_kv_heads: int, tp_size: int) -> int:
    """Number of KV heads each tensor parallel rank stores.

    Tensor parallelism shards the KV cache by head, so a rank never holds a
    fraction of a head. When tp_size is larger than the number of KV heads,
    the engines (vLLM, SGLang, TensorRT-LLM) replicate the heads and every
    rank still keeps one full head.
    """
    return max(1, math.ceil(num_kv_heads / max(tp_size, 1)))


def layers_per_pp_rank(num_layers: int, pp_size: int) -> int:
    """Number of layers the largest pipeline parallel stage holds.

    Pipeline parallelism splits the model by layer, so a stage never holds a
    fraction of a layer.
    """
    return math.ceil(num_layers / max(pp_size, 1))


def kv_size_across_tp_ranks(kv_size: int, num_kv_heads: int, tp_size: int) -> int:
    """KV bytes summed over all TP ranks for a head-sharded cache of kv_size bytes.

    Equals kv_size when tp_size divides the KV heads; when tp_size is larger,
    each rank keeps a replicated head, so the ranks hold more than kv_size.
    """
    tp_size = max(tp_size, 1)
    return kv_size // num_kv_heads * kv_heads_per_rank(num_kv_heads, tp_size) * tp_size


def get_batch_size(model: BaseModelArch, model_config: ModelConfig, io_size: int):
    """Number of IOs of io_size bytes needed to move the requests' KV cache.

    io_size is what one TP rank moves per IO, so the batch covers the physical
    bytes all TP ranks move, including replicated KV heads or MLA latents
    (get_kv_size_per_token_across_tp), not only the unique KV bytes. With
    replication this keeps the IO count the same as for an evenly sharded
    cache: tp_size ranks each issue their own IOs.
    """
    return math.ceil(
        (model.get_kv_size_per_token_across_tp(int(model_config.runtime.isl)) / io_size)
        * model_config.runtime.num_requests
    )


def override_yaml_args(model_config: ModelConfig, args: argparse.Namespace):
    if args.pp:
        model_config.model.pp_size = args.pp
    if args.tp:
        model_config.model.tp_size = args.tp
    if args.isl:
        model_config.runtime.isl = args.isl
    if args.osl:
        model_config.runtime.osl = args.osl
    if args.num_requests:
        model_config.runtime.num_requests = args.num_requests
    if args.page_size:
        model_config.system.page_size = args.page_size
    if args.access_pattern:
        model_config.system.access_pattern = args.access_pattern
