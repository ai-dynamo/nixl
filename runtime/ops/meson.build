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


if not cuda_dep.found()
    error('build_nixl_operations requires CUDA')
endif

nixl_operations_inc = include_directories('src/api/cpp')
nixl_operations_utils_inc = include_directories('src/utils')
nixl_operations_lib = library('nixl_operations',
    'src/core/nixl_operations_agent.cpp',
    'src/core/symmetric_runtime.cpp',
    'src/core/storage_runtime.cpp',
    'src/utils/codec_options.cpp',
    include_directories: [nixl_operations_inc, nixl_operations_utils_inc, utils_inc_dirs],
    dependencies: [nixl_dep, nixl_infra, nixl_common_dep, serdes_interface, cuda_dep, thread_dep],
    install: true,
    install_rpath: join_paths(get_option('prefix'), get_option('libdir')),
)

nixl_operations_dep = declare_dependency(
    link_with: nixl_operations_lib,
    include_directories: nixl_operations_inc,
    dependencies: nixl_dep,
)

nixl_operations_test_sources = files(
    'test/gtest/operations_agent.cpp',
    'test/gtest/operations_peer_fixture.cpp',
    'test/gtest/operations_read.cpp',
    'test/gtest/operations_storage.cpp',
    'test/gtest/operations_write.cpp',
)
nixl_operations_test_codec_source = files('test/gtest/mocks/mock_codec.cpp')

nixl_operations_binding_sources = files('src/bindings/operations_bindings.cpp')
py.install_sources('src/api/python/_operations_api.py', subdir: cuda_wheel_dir)
