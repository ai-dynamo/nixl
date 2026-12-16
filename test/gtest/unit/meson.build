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

unit_gmock_dep = declare_dependency(
    sources: ['../mocks/gmock_engine.cpp'],
    include_directories: [nixl_inc_dirs, gtest_inc_dirs],
    dependencies: [gmock_dep, nixl_common_dep],
)

unit_test_deps = [
    nixl_dep,
    gtest_dep,
    unit_gmock_dep,
    serdes_interface,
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

subdir('cpu_suite')
unit_test_deps += [cpu_suite_unit_test_dep]

unit_test_exe = executable('unit',
    sources : [
        'main.cpp',
        'allocation_counter.cpp',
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
if is_variable('posix_backend_lib')
    unit_depends += [posix_backend_lib]
endif
if is_variable('ucx_backend_lib')
    unit_depends += [ucx_backend_lib]
endif
if nixl_trace_enabled
    unit_depends += [trace_recorder_plugin, trace_core_test_plugin]
endif

test('unit', unit_test_exe,
     args: [plugin_dirs_arg],
     is_parallel: false,
     depends: unit_depends)

# Pure-CPU domain-grouped unit suites (all compile into unit_test_exe, run via TAP for
# per-domain subtest counts and parallel execution under `meson test --suite cpu-fast`).
unit_cpu_fast_groups = [
    ['unit_agent_lifecycle', ':'.join([
        'agentLifecycleTest.*',
        'singleAgentSessionFixture.*',
        'dualAgentBridgeFixture.*',
        'backendCapabilityStr.*',
        'transformingBackendSelectionTest.*',
        'agentMakeXferReq.*',
        '*singleAgentWithMemParamFixture.*',
        'SyncModes/agentThreadSyncTest.*',
    ])],
    ['unit_transfers', 'transferMockTest.*'],
    ['unit_descriptors', ':'.join([
        'secDescListTest.*',
        'DescriptorsUnitTest.*',
        'StrideDescUnitTest.*',
        'DescListUnitTest.*',
        'MemorySectionUnitTest.*',
    ])],
    ['unit_metadata', ':'.join([
        'mdManagerUnitTest.*',
        'metadataBackendMockTest.*',
        'metadataWorkerCpuTest.*',
    ])],
    ['unit_tcpstore', ':'.join([
        'tcpStoreClientAsyncTest.*',
        'tcpStoreMetadataBackendTest.*',
    ])],
    ['unit_notifications', ':'.join([
        'notificationsMockTest.*',
        'SyncModes/notificationsThreadSyncTest.*',
    ])],
    ['unit_plugin_manager', 'pluginManagerAbiTest.*'],
    ['unit_telemetry_logging', ':'.join([
        'telemetryStagingQueueTest.*',
        'nopTelemetryExporterTest.*',
        'telemetryMetricFilterTest.*',
        'histogramBucketsExtraTest.*',
        'cyclicBufferExporterTest.*',
        'loggingConfigExtraTest.*',
    ])],
    ['unit_device_proxy_cute', ':'.join([
        'deviceMemHost.*',
        'mappedHostMemHost.*',
        'deviceOpsHost.*',
        'deviceOpsTest.*',
        'hostPublishedMem.*',
        'hostPublishedMemGpu.*',
        'CuteDeviceBinding.*',
        'ProxyConfigTest.*',
        'deviceProxyCpuTest.*',
    ])],
    ['unit_utils_serdes_config', ':'.join([
        'StrSplitStripped.*',
        'StrSplitStrippedSet.*',
        'GenerateRandomBytes.*',
        'UUIDv4.*',
        'nixlEnumStringsTest.*',
        'fileUtilsCpuTest.*',
        'serDesCpuTest.*',
        'configCpuTest.*',
        'ObjEngineUtilsTest.*',
        'ObjRdmaProtocolBoundaryTest.*',
    ])],
]
if is_variable('posix_backend_lib')
    unit_cpu_fast_groups += [['unit_posix', 'posixBackendTest.*']]
endif
if ucx_dep.found() and is_variable('ucx_backend_interface')
    unit_cpu_fast_groups += [
        ['unit_ucx_tcp', 'ucxTcpExtraTest.*:WorkerCounts/ucxMultiWorkerTest.*'],
    ]
endif

foreach grp : unit_cpu_fast_groups
    test(grp[0], unit_test_exe,
         args: [plugin_dirs_arg, '--tap', '--gtest_filter=' + grp[1]],
         protocol: 'tap',
         env: sanitizer_env,
         timeout: 180,
         suite: ['cpu-fast', 'unit'],
         depends: unit_depends)
endforeach

test('unit_redis', unit_test_exe,
     args: [plugin_dirs_arg, '--gtest_filter=redis*:redisPool*'],
     env: sanitizer_env,
     is_parallel: false,
     suite: ['cpu-service', 'redis'],
     depends: unit_depends)
if nixl_trace_enabled
    test('unit_tracing', unit_test_exe,
         args: [plugin_dirs_arg, '--tap', '--gtest_filter=Tracing.*:TracePhaseSink.*:TraceContext.*:NvtxEvents.*:NvtxSpan.*:*TracingAgentFixture.*:tracingEnabledAgentFixture.*'],
         protocol: 'tap',
         env: sanitizer_env,
         suite: ['cpu-fast', 'unit', 'sanitizer'],
         depends: unit_depends)
endif
