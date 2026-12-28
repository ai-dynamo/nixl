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

import os
import sys

p = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, p + "/../")


def nixl_bench_option_names():
    from commands.args import nixl_bench_args

    def placeholder(**kwargs):
        pass

    return [param.name for param in nixl_bench_args(placeholder).__click_params__]


def test_every_nixlbench_option_is_carried_by_the_wrapper():
    """An option the wrapper does not name is dropped on the way to nixlbench.

    main.py keeps only the arguments NIXLBench.defaults() names:

        filtered_args = {
            k: v for k, v in kwargs.items() if k in NIXLBench.defaults() and v is not None
        }

    so an option added to the CLI alone is accepted, listed in --help, and then
    discarded without a word. --obj_ca_bundle sat in that state.
    """
    from commands.nixlbench import NIXLBench

    defaults = NIXLBench.defaults()
    missing = sorted(name for name in nixl_bench_option_names() if name not in defaults)

    assert missing == []


def _llama_tp8_bench(scheme):
    from commands.nixlbench import NIXLBench
    from models.model_config import ModelConfig
    from models.models import BaseModelArch

    examples = p + "/../examples/"
    model_arch = BaseModelArch.from_yaml(examples + "model_llama_3_1_70b.yaml", None)
    model_config = ModelConfig.from_yaml(examples + "block-tp8-pp4.yaml")
    model_arch.set_model_config(model_config)
    return NIXLBench(model_arch, model_config, scheme=scheme)


def test_configure_scheme_uses_the_scheme_passed_on_the_cli():
    """main.py calls configure_scheme(direction=...) without a scheme, so the
    --scheme the user gave has to be the one that decides the device split."""
    bench = _llama_tp8_bench("tp")
    bench.configure_scheme(direction="isl")
    assert (bench.num_initiator_dev, bench.num_target_dev) == (1, 8)

    bench = _llama_tp8_bench("tp")
    bench.configure_scheme(direction="osl")
    assert (bench.num_initiator_dev, bench.num_target_dev) == (8, 1)


def test_configure_scheme_leaves_pairwise_device_counts_alone():
    bench = _llama_tp8_bench("pairwise")
    bench.configure_scheme(direction="isl")
    assert (bench.num_initiator_dev, bench.num_target_dev) == (1, 1)
