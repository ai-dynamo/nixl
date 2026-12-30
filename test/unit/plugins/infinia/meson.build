# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 DataDirect Networks, Inc.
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

# AMD ROCm/HIP support (rocm_dep, hipify_src) is defined once in the root
# meson.build and consumed here. On ROCm builds (-Drocm_path=<prefix>) the CUDA
# sources are translated to HIP with hipify-perl; on CUDA-only builds they are
# used verbatim.
if rocm_dep.found()
    infinia_nixl_test_src = hipify_src.process('infinia_nixl_test.cpp', extra_args: ['-o'])
else
    infinia_nixl_test_src = files('infinia_nixl_test.cpp')
endif

infinia_test_gpu_dep = []
infinia_test_compile_flags = infinia_compile_defs
if rocm_dep.found()
    infinia_test_gpu_dep = [rocm_dep]
    infinia_test_compile_flags += [ '-DHAVE_CUDA' ]
elif cuda_dep.found()
    infinia_test_gpu_dep = [cuda_dep]
    infinia_test_compile_flags += [ '-DHAVE_CUDA' ]
else
    infinia_test_compile_flags += [ '-UHAVE_CUDA' ]
endif

infinia_nixl_app = executable('infinia_nixl_test', infinia_nixl_test_src,
                          dependencies: [nixl_dep, nixl_infra, nixl_common_dep] + infinia_test_gpu_dep,
                          cpp_args : infinia_test_compile_flags,
                          include_directories: [nixl_inc_dirs, utils_inc_dirs],
                          install: true)
