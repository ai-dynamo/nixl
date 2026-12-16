# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

gtest_dep = dependency('gtest', version : '>=1.11.0', required : false)

if not gtest_dep.found()
    message('GTest not found, skipping gtest build')
    subdir_done()
endif

gmock_dep = dependency('gmock', required : false)

if not gmock_dep.found()
    message('GMock not found, skipping gtest build')
    subdir_done()
endif

gtest_inc_dirs = include_directories('.')

# Sanitizer runtime configuration. Built once and shared by every instrumented
# test (tagged with the 'sanitizer' suite) so `meson test --suite sanitizer`
# runs them with halt-on-error semantics and the third-party suppression lists.
# Without -Dsanitizer or -Db_sanitize the environment stays empty, so tagging
# tests with the suite is harmless for normal builds.
sanitizer_opts = get_option('sanitizer').split(',') + get_option('b_sanitize').split(',')
sanitizer_env = environment()
sanitizer_supp_dir = meson.current_source_dir() / 'sanitizer'
if sanitizer_opts.contains('address')
    # The Mooncake Transfer Engine's libstdc++ calls bind to NIXL's
    # instrumented copies, and with stack-use-after-return detection
    # RandomSizes alone takes more than 5 minutes.
    sanitizer_env.set('ASAN_OPTIONS', 'halt_on_error=1:abort_on_error=1:detect_leaks=1:detect_stack_use_after_return=0')
    sanitizer_env.set('LSAN_OPTIONS', 'suppressions=' + sanitizer_supp_dir / 'lsan.supp')
endif
if sanitizer_opts.contains('undefined')
    sanitizer_env.set('UBSAN_OPTIONS', 'halt_on_error=1:print_stacktrace=1:suppressions=' + sanitizer_supp_dir / 'ubsan.supp')
endif
if sanitizer_opts.contains('thread')
    sanitizer_env.set('TSAN_OPTIONS', 'halt_on_error=1:suppressions=' + sanitizer_supp_dir / 'tsan.supp')
endif

subdir('mocks')
subdir('plugins')

plugin_dirs_arg = '--tests_plugin_dirs=' + mocks_dep.get_variable('path')

cpp_flags = []

gpu_dependencies = []
if rocm_dep.found()
    gpu_dependencies = [rocm_dep]
    cpp_flags += ['-DHAVE_GPU', '-DHAVE_ROCM', '-Wno-deprecated-declarations']
elif cuda_dep.found()
    gpu_dependencies = [cuda_dep]
    cpp_flags += ['-DHAVE_GPU', '-DHAVE_CUDA']
endif

subdir('unit')

if enabled_plugins.get('LIBFABRIC') and libfabric_dep.found()
    cpp_flags += '-DHAVE_LIBFABRIC'
endif

if is_variable('mooncake_backend_interface')
    cpp_flags += '-DHAVE_MOONCAKE'
endif

if get_option('test_all_plugins')
  cpp_flags+='-DTEST_ALL_PLUGINS'
endif

# for loading plugins from build directory
cpp_flags += '-DBUILD_DIR="' + meson.project_build_root() + '"'

gtest_sources = [
    'main.cpp',
    'mocks/gmock_engine.cpp',
    'plugin_manager.cpp',
    'error_handling.cpp',
    'test_transfer.cpp',
    'byte_buffer.cpp',
    'metadata_exchange.cpp',
    'md_manager.cpp',
    'metadata_worker.cpp',
    'common.cpp',
    'query_mem.cpp',
    'serdes_test.cpp',
    'telemetry_test.cpp',
    'telemetry_mp_store_test.cpp',
    'telemetry_histogram_test.cpp',
    'telemetry_stress_test.cpp',
    'telemetry_benchmark.cpp',
    'nixl_duration_test.cpp',
    'blocking_queue_test.cpp',
    'nixl_log_file_test.cpp',
    'configuration.cpp',
    # Hidden in libnixl_common, so the oversized-record test links its own copy.
    '../../src/utils/common/nixl_log_file_sink.cpp',
    ]

gtest_trace_deps = []
if nixl_trace_enabled
    gtest_sources += 'trace_recorder_test.cpp'
    gtest_trace_deps += [trace_core_dep]
endif

if cuda_dep.found() and ucx_dep.found() and is_variable('ucx_backend_interface')
    # The UCX device API tests also run the proxy mode, which needs only CUDA and the UCX backend.
    gtest_sources += [
        'device/gpu/device_gpu_agent.cpp',
        'device/gpu/device_gpu_test.cu',
    ]
    device_api_inc = nixl_device_api_inc_dirs
    device_api_dep = [ucx_dep]
    if ucx_gpu_device_api_available
        device_api_dep += [doca_gpunetio_dep]
    endif
else
    device_api_inc = []
    device_api_dep = []
endif

if ucx_dep.found() and is_variable('ucx_backend_interface')
    gtest_sources += 'hw_warning_test.cpp'
    gtest_sources += 'ucx_config_test.cpp'
    if nixl_trace_enabled
        gtest_sources += 'ucx_trace_context_test.cpp'
    endif
    gtest_sources += 'ucx_request_release_test.cpp'
    gtest_sources += 'ucx_notif_test.cpp'
    cpp_flags += '-DHAVE_UCX_BACKEND'
    ucx_hw_warning_dep = [ucx_backend_interface, ucx_dep]
else
    ucx_hw_warning_dep = []
endif

# prometheus_mp collector/exporter unit tests ride the main gtest binary, but
# only when prometheus-cpp (and thus those libraries) is available.
if is_variable('nixl_telemetry_mp_collector_dep')
    gtest_sources += 'telemetry_mp_collector_test.cpp'
    telemetry_mp_collector_dep = [nixl_telemetry_mp_collector_dep]
else
    telemetry_mp_collector_dep = []
endif

if is_variable('nixl_telemetry_mp_exporter_dep')
    gtest_sources += 'telemetry_mp_exporter_test.cpp'
    gtest_sources += 'telemetry_mp_e2e_test.cpp'
    gtest_sources += 'telemetry_mp_core_test.cpp'
    gtest_sources += 'telemetry_mp_scrape_test.cpp'
    gtest_sources += 'telemetry_mp_stress_test.cpp'
    telemetry_mp_exporter_dep = [nixl_telemetry_mp_exporter_dep]
else
    telemetry_mp_exporter_dep = []
endif

test_exe = executable('gtest',
    sources : gtest_sources,
    include_directories: [nixl_inc_dirs, utils_inc_dirs, device_api_inc, include_directories('../metrics'), include_directories('../../src/plugins/telemetry/common')],
    cpp_args : cpp_flags,
    dependencies : [nixl_dep, nixl_common_dep, serdes_interface, gpu_dependencies, device_api_dep, gtest_dep, gmock_dep, absl_strings_dep, absl_time_dep, ucx_hw_warning_dep, file_utils_interface, nixl_telemetry_mp_store_dep, telemetry_mp_collector_dep, telemetry_mp_exporter_dep, gtest_trace_deps],
    link_with: [nixl_build_lib],
    install : true
)

gtest_depends = [
    mock_backend_plugin,
    mock_stale_plugin,
    mock_stale_telemetry_plugin,
    mock_bind_failed_telemetry_plugin,
]
if nixl_trace_enabled
    gtest_depends += [
        trace_recorder_plugin,
        trace_core_test_plugin,
        mock_stale_trace_plugin,
        mock_stale_trace_core_plugin,
    ]
endif
if nixl_trace_enabled and ucx_dep.found() and is_variable('ucx_backend_interface')
    ucx_trace_receiver = executable('ucx_trace_receiver',
        sources : ['main.cpp', 'common.cpp', 'ucx_trace_receiver.cpp'],
        include_directories: [nixl_inc_dirs, utils_inc_dirs],
        cpp_args : cpp_flags,
        dependencies : [nixl_dep, nixl_common_dep, gpu_dependencies, gtest_dep, gmock_dep],
        link_with: [nixl_build_lib],
        install : true
    )
    gtest_depends += [ucx_trace_receiver]
endif

# MetadataExchangeTestFixture rapidly creates and tears down comm-thread agents,
# which trips the GCC 13.3 libsanitizer thread-registry crash (a flaky SIGSEGV in
# the ASan/TSan runtime on thread create/destroy -- a toolchain bug, not a NIXL
# issue). Exclude it from the sanitizer run until the CI toolchain is bumped; it
# still runs in the normal (non-sanitizer) CI.
gtest_args = [plugin_dirs_arg]
if get_option('sanitizer') != 'none'
    gtest_args += '--gtest_filter=-MetadataExchangeTestFixture.*'
endif
test('gtest', test_exe, args: gtest_args, env: sanitizer_env,
     is_parallel: false,
     suite: ['sanitizer', 'cpu-service'],
     depends: gtest_depends)

# Pure-CPU domain-grouped subset of gtest (excludes UCX, Mooncake, etcd, TCPStore, and GPU tests).
# Each group runs via TAP so `meson test --suite cpu-fast` reports per-domain subtest counts.
gtest_cpu_fast_groups = [
    ['core_plugins_and_transfer', ':'.join([
        'LoadedPluginTestFixture.*',
        'InvalidatedTransferMock.*',
        '*LoadSinglePluginTestFixture.*',
        '*LoadMultiplePluginsTestFixture.*',
    ])],
    ['core_serdes_and_infra', ':'.join([
        'ByteBuffer.*',
        'MetadataWorker.*',
        'QueryMemTest.*',
        'SerDesTest.*',
        'nixlDurationTest.*',
        'blockingQueueTest.*',
        'SerDesProbe.*',
    ])],
    ['core_logging_and_config', ':'.join([
        'nixlLogFileHelper.*',
        'nixlLogFileTest.*',
        'Config.*',
    ]) + '-Config.UcxVramMemtypeHint*'],
    ['core_telemetry', ':'.join([
        'telemetryTest.*',
        'telemetryMetricContract.*',
        'telemetryXferTest.*',
        'histogramBucketsTest.*',
        'telemetryStressTest.*',
        'MpStoreTest.*',
    ])],
]
if nixl_trace_enabled
    gtest_cpu_fast_groups += [
        ['core_tracing_wire', 'traceRecorder.*:UcxTraceContextWire.*'],
    ]
endif
if is_variable('nixl_telemetry_mp_collector_dep') or is_variable('nixl_telemetry_mp_exporter_dep')
    gtest_cpu_fast_groups += [
        ['core_telemetry_mp', ':'.join([
            'MpCollectorTest.*',
            'MpCollectorFileTest.*',
            'MpExporterTest.*',
            'MpE2ETest.*',
        ])],
    ]
endif

foreach grp : gtest_cpu_fast_groups
    test(grp[0], test_exe,
         args: [plugin_dirs_arg, '--tap', '--gtest_filter=' + grp[1]],
         protocol: 'tap',
         env: sanitizer_env,
         is_parallel: not (grp[0] == 'core_telemetry' or grp[0] == 'core_telemetry_mp'),
         suite: ['cpu-fast', 'core'],
         depends: gtest_depends)
endforeach

# Telemetry hot-path microbenchmark (NVBug 5876558). The cases are DISABLED_ so
# they never run in the normal 'gtest' suite; this dedicated entry opts them in.
# Run on demand: `ctest --test-dir build -R telemetry_benchmark -V`. Excluded
# from the sanitizer suite (timing under ASan/TSan is meaningless).
if get_option('sanitizer') == 'none'
    test('telemetry_benchmark',
         test_exe,
         args: [plugin_dirs_arg,
                '--gtest_also_run_disabled_tests',
                '--gtest_filter=telemetryBenchmark.*'],
         is_parallel: false,
         timeout: 300)
endif

# Best-effort NVTX capture: when nsys is available, profile the tracing tests
# and write a .nsys-rep that CI can publish as an artifact. Skips (exit 77) when
# profiling is denied, so it never fails CI on its own.
if nixl_trace_nvtx_enabled
    nsys_prog = find_program('nsys', required: false)
    if nsys_prog.found()
        nsys_wrapper = find_program(meson.current_source_dir() / 'run_nsys_tracing.sh')
        test('tracing_nsys',
             nsys_wrapper,
             args: [nsys_prog.full_path(), test_exe, meson.current_build_dir(), plugin_dirs_arg],
             is_parallel: false,
             timeout: 600)
    endif
endif

mt_test_exe = executable('mt_test',
    sources : ['main.cpp', 'common.cpp', 'mocks/gmock_engine.cpp', 'multi_threading.cpp'],
    include_directories: [nixl_inc_dirs, utils_inc_dirs],
    cpp_args : cpp_flags,
    dependencies : [nixl_dep, nixl_common_dep, nixl_infra, gpu_dependencies, gtest_dep, gmock_dep],
    link_with: [nixl_build_lib],
)

mt_test_suites = ['cpu-fast', 'core']
if sanitizer_opts.contains('thread')
    mt_test_suites += ['sanitizer']
endif
test('mt_test', mt_test_exe,
     args: [plugin_dirs_arg, '--tap'],
     protocol: 'tap',
     env: sanitizer_env,
     suite: mt_test_suites,
     depends: [mock_backend_plugin])
