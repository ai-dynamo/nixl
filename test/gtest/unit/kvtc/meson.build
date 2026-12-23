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

# Included only when the KVTC plugin is built (see ../meson.build).

kvtc_gtest_dep = dependency('gtest', version: '>=1.11.0', main: true)

# Pure chunk-to-segment walk: no GPU, no kvtc_opt.
kvtc_layout_test = executable('kvtc_layout_test',
    'kvtc_layout_test.cpp',
    include_directories: include_directories('../../../../src/plugins/kvtc'),
    dependencies: kvtc_gtest_dep,
)
test('kvtc_layout', kvtc_layout_test)

# The layer-major permute kernel against a host reference.
kvtc_permute_test = executable('kvtc_permute_test',
    ['kvtc_permute_test.cpp', '../../../../src/plugins/kvtc/kvtc_permute.cu'],
    include_directories: include_directories('../../../../src/plugins/kvtc'),
    dependencies: [cuda_dep, kvtc_gtest_dep],
    link_language: 'cuda',
)
test('kvtc_permute', kvtc_permute_test)

# The plugin through the public agent API, with the kvtc_opt C API as the oracle.
kvtc_engine_deps = [nixl_dep, nixl_infra, nixl_common_dep, kvtc_dep, cuda_dep, kvtc_gtest_dep]
kvtc_engine_inc = [utils_inc_dirs]
kvtc_engine_args = []
kvtc_engine_plugins = []
if get_option('build_nixl_operations') and is_variable('gds_mt_backend_lib')
    kvtc_engine_deps += [nixl_operations_dep, file_utils_interface]
    kvtc_engine_inc += nixl_operations_utils_inc
    kvtc_engine_args += '-DHAVE_KVTC_GDS_OPERATIONS_TEST'
    if 'GDS_MT' not in static_plugins
        kvtc_engine_plugins += custom_target('kvtc_test_plugin_GDS_MT',
            output: 'libplugin_GDS_MT.so',
            command: [find_program('ln'), '-sfn', gds_mt_backend_lib.full_path(), '@OUTPUT@'],
            depends: gds_mt_backend_lib,
        )
    endif
    if is_variable('gds_backend_lib') and 'GDS' not in static_plugins
        kvtc_engine_plugins += custom_target('kvtc_test_plugin_GDS',
            output: 'libplugin_GDS.so',
            command: [find_program('ln'), '-sfn', gds_backend_lib.full_path(), '@OUTPUT@'],
            depends: gds_backend_lib,
        )
    endif
endif
kvtc_engine_test = executable('kvtc_engine_test',
    ['kvtc_engine_test.cpp', '../../common.cpp'],
    include_directories: kvtc_engine_inc,
    cpp_args: kvtc_engine_args,
    dependencies: kvtc_engine_deps,
    build_rpath: kvtc_lib_dir,
)

# The core's debug-only plugin list is unavailable in other test builds.
# Stage the plugin in one directory for the agent to load.
kvtc_test_env = environment()
kvtc_test_env.set('NIXL_PLUGIN_DIR', meson.current_build_dir())
kvtc_test_plugin_link = custom_target('kvtc_test_plugin_KVTC',
    output: 'libplugin_KVTC.so',
    command: [find_program('ln'), '-sfn', kvtc_backend_lib.full_path(), '@OUTPUT@'],
    depends: kvtc_backend_lib,
    build_by_default: true,
)

test('kvtc_engine', kvtc_engine_test,
    depends: [kvtc_test_plugin_link] + kvtc_engine_plugins,
    env: kvtc_test_env,
    is_parallel: false,
    timeout: 300,
)
