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

fault_config_test = executable('fault_config_test',
    'fault_config_test.cpp',
    'rule_evaluator_test.cpp',
    'table_scope_test.cpp',
    dependencies: [nixl_fault_config_dep, dependency('gtest', version: '>=1.11.0', main: true)])

test('fault_config', fault_config_test,
     env: sanitizer_env, suite: ['resiliency', 'sanitizer'])

# Share one Google Mock runtime between the fixture libraries and the host.
loader_fixture_mocks = shared_library('loader_fixture_mocks',
    '../mocks/gmock_engine.cpp',
    include_directories: [nixl_inc_dirs, utils_inc_dirs],
    dependencies: [nixl_infra, nixl_common_dep, gmock_dep])

loader_fixture = shared_library('loader_fixture',
    'plugin_loader_fixture.cpp',
    include_directories: [nixl_inc_dirs, utils_inc_dirs],
    dependencies: [nixl_plugin_loader_dep, gmock_dep],
    link_with: loader_fixture_mocks)

loader_fixture_no_fini = shared_library('loader_fixture_no_fini',
    'plugin_loader_fixture.cpp',
    cpp_args: ['-DLOADER_FIXTURE_NO_FINI'],
    include_directories: [nixl_inc_dirs, utils_inc_dirs],
    dependencies: [nixl_plugin_loader_dep, gmock_dep],
    link_with: loader_fixture_mocks)

loader_test_sanitized = get_option('sanitizer') != 'none' or get_option('b_sanitize') != 'none'
plugin_loader_test = executable('plugin_loader_test',
    'plugin_loader_test.cpp',
    link_args: ['-Wl,--wrap=dlerror'],
    cpp_args: [
        '-DLOADER_FIXTURE_PATH="' + loader_fixture.full_path() + '"',
        '-DLOADER_NO_FINI_PATH="' + loader_fixture_no_fini.full_path() + '"',
        '-DLOADER_TEST_SANITIZED=' + (loader_test_sanitized ? '1' : '0'),
    ],
    dependencies: [nixl_plugin_loader_dep,
                   dependency('gtest', version: '>=1.11.0', main: true)])

test('plugin_loader', plugin_loader_test,
     depends: [loader_fixture, loader_fixture_no_fini],
     env: sanitizer_env, suite: ['resiliency', 'sanitizer'])
