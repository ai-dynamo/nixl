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

unit_test_deps = [
    nixl_dep,
    gtest_dep,
]

if is_variable('gpunetio_backend_interface')
    subdir('gpunetio')
endif

if is_variable('obj_backend_interface')
    subdir('obj')
    unit_test_deps += [obj_unit_test_dep]
endif

if is_variable('redis_backend_interface')
    subdir('redis')
    unit_test_deps += [redis_unit_test_dep]
endif

if is_variable('wqs_backend_interface')
    subdir('plugins/wqs')
endif

if is_variable('daos_backend_interface')
    subdir('daos')
    unit_test_deps += [daos_unit_test_dep]
endif

if enabled_plugins.get('NVCOMP')
    subdir('nvcomp')
endif

subdir('agent')
unit_test_deps += [agent_unit_test_dep]

subdir('descriptors')
unit_test_deps += [descriptors_unit_test_dep]

subdir('device_ops')
unit_test_deps += [device_ops_unit_test_dep]

subdir('cute')
unit_test_deps += [cute_unit_test_dep]

subdir('util')
unit_test_deps += [util_unit_test_dep]

if nixl_trace_enabled
    subdir('tracing')
    unit_test_deps += [tracing_unit_test_dep]
endif

subdir('telemetry')
unit_test_deps += [telemetry_unit_test_dep]

if is_variable('gds_backend_interface') or is_variable(
    'gds_mt_backend_interface',
)
    subdir('gds')
    unit_test_deps += [gds_unit_test_dep]
endif

cpp = meson.get_compiler('cpp')
azure_storage_blobs = cpp.find_library('azure-storage-blobs', required: false)
if enabled_plugins.get('AZURE_BLOB') and azure_storage_blobs.found()
    subdir('azure_blob')
    unit_test_deps += [azure_blob_unit_test_dep]
endif

unit_test_exe = executable('unit',
    sources : [
        'main.cpp',
        'allocation_counter.cpp',
        'ucx_memory_policy.cpp',
        '../common.cpp',
    ],
    cpp_args : cpp_flags,
    dependencies : unit_test_deps,
    include_directories: [
        nixl_inc_dirs,
        utils_inc_dirs,
    ],
    link_with: [nixl_build_lib],
    install : true
)

unit_depends = [mock_backend_plugin]
if nixl_trace_enabled
    unit_depends += [trace_recorder_plugin, trace_core_test_plugin]
endif
if nixl_trace_nvtx_enabled
    unit_depends += [trace_nvtx_plugin, trace_core_plugin]
endif

test('unit', unit_test_exe,
     depends: unit_depends)

# Pure-CPU subset of `unit`: runs every unit suite compiled into `unit_test_exe`
# (including mocked Redis engine/config tests and optional mocked storage
# plugins) except `redisPoolTest.*` (live redis-server) and GDS GPU/cuFile suites.
test('unit_cpu_fast', unit_test_exe,
     args: ['--gtest_filter=-redisPoolTest.*:Gds*.*:*/Gds*.*'],
     env: sanitizer_env,
     timeout: 180,
     suite: ['cpu-fast', 'unit'],
     depends: unit_depends)

if nixl_trace_enabled
    test('unit_tracing', unit_test_exe,
         args: ['--gtest_filter=Tracing.*:TracePhaseSink.*:TraceContext.*:NvtxEvents.*:NvtxSpan.*:*TracingAgentFixture.*:tracingEnabledAgentFixture.*'],
         env: sanitizer_env, suite: 'sanitizer',
         depends: unit_depends)
endif
