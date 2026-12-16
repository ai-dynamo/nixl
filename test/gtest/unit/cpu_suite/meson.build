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

# nixl_tcpstore_client_async and nixl_tcpstore_metadata_backend have constructors
# and methods whose signatures reference asio:: types, which src/core/libnixl.map
# marks local: to prevent libnixl.so from interposing on third-party asio copies.
# Compile a hidden-visibility static copy for direct unit testing so unit links
# cleanly and uses unit's own asio::io_context services without interposing on
# libnixl.so's internal nixlMDManager.
cpu_suite_tcpstore_internal_lib = static_library(
    'cpu_suite_tcpstore_internal',
    [
        '../../../../src/core/nixl_tcpstore_client_async.cpp',
        '../../../../src/core/nixl_tcpstore_metadata_backend.cpp',
    ],
    cpp_args: ['-fvisibility=hidden', '-fvisibility-inlines-hidden'],
    include_directories: [nixl_inc_dirs, utils_inc_dirs],
    dependencies: [nixl_common_dep],
)

cpu_suite_sources = [
    # Wave 1 CPU test files register here.
    'agent_lifecycle_sync_test.cpp',
    'descriptors_sections_test.cpp',
    'device_proxy_cpu_test.cpp',
    'file_serdes_config_test.cpp',
    'md_manager_mock_test.cpp',
    'notifications_mock_test.cpp',
    'obj_redis_config_test.cpp',
    'plugin_manager_abi_test.cpp',
    'posix_backend_gtest.cpp',
    'tcpstore_md_backend_test.cpp',
    'telemetry_logging_extra_test.cpp',
    'transfer_mock_test.cpp',
    'ucx_tcp_extra_test.cpp',
]

cpu_suite_inc_dirs = [
    nixl_inc_dirs,
    gtest_inc_dirs,
    utils_inc_dirs,
    include_directories('../../../../src/plugins/telemetry/common'),
]
cpu_suite_deps = [
    gmock_dep,
    nixl_common_dep,
    serdes_interface,
    file_utils_interface,
    device_proxy_interface,
]
cpu_suite_compile_args = []

if is_variable('obj_utils_interface')
    cpu_suite_deps += [obj_utils_interface]
    cpu_suite_compile_args += ['-DHAVE_NIXL_OBJ_UTILS']
endif

if is_variable('redis_backend_interface')
    cpu_suite_deps += [redis_backend_interface]
    cpu_suite_inc_dirs += [include_directories('../../../../src/plugins/redis')]
    cpu_suite_compile_args += ['-DHAVE_NIXL_REDIS_BACKEND']
    if is_variable('redis_compile_flags')
        cpu_suite_compile_args += redis_compile_flags
    endif
endif

cpu_suite_unit_test_dep = declare_dependency(
    sources: cpu_suite_sources,
    include_directories: cpu_suite_inc_dirs,
    compile_args: cpu_suite_compile_args,
    link_with: [cpu_suite_tcpstore_internal_lib],
    dependencies: cpu_suite_deps,
)
