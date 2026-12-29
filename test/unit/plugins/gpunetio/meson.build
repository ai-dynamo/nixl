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

gpunetio_test_compile_flags = []

if cuda_dep.found()
        gpunetio_test_compile_flags += '-DHAVE_CUDA'
        nvtx_dep = nvcc.find_library('nvToolsExt', dirs: '/usr/local/cuda/lib64', required: false)
        dl_dep = dependency('dl', required: true)

        nixl_gpunetio_stream_app = executable ('nixl_gpunetio_stream_test', 'nixl_gpunetio_stream_test.cu',
                                                dependencies: [nixl_dep, nixl_infra] + cuda_dep + dl_dep + nixl_test_utils_dep,
                                                include_directories: [nixl_inc_dirs, utils_inc_dirs, '../../../../src/utils/serdes'],
                                                cpp_args: gpunetio_test_compile_flags,
                                                cuda_args: gpunetio_test_compile_flags,
                                                link_with: [serdes_lib],
                                                install: true)

        if get_option('gpunetio_device_api').enabled()
                executable('nixl_gpunetio_device_put_test', 'nixl_gpunetio_device_put_test.cu',
                           dependencies: [nixl_dep, nixl_infra, cuda_dep, doca_gpunetio_dep],
                           include_directories: [nixl_inc_dirs, nixl_device_inc_dirs, utils_inc_dirs],
                           cuda_args: ['-DNIXL_ENABLE_GPUNETIO_DEVICE_API=1'],
                           install: false)
                executable('nixl_gpunetio_device_scalar_batch_test',
                           'nixl_gpunetio_device_scalar_batch_test.cu',
                           dependencies: [nixl_dep, nixl_infra, cuda_dep, doca_gpunetio_dep],
                           include_directories: [nixl_inc_dirs, nixl_device_inc_dirs, utils_inc_dirs],
                           cuda_args: ['-DNIXL_ENABLE_GPUNETIO_DEVICE_API=1'],
                           install: false)
        endif
        nixl_gpunetio_teardown_app = executable('nixl_gpunetio_teardown_test', 'nixl_gpunetio_teardown_test.cpp',
                                                dependencies: [nixl_dep, nixl_infra] + cuda_dep,
                                                include_directories: [nixl_inc_dirs, utils_inc_dirs],
                                                install: true)
endif
