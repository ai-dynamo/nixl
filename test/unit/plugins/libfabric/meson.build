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

libfabric_test_dep = [
    nixl_infra,
    nixl_common_dep,
    libfabric_dep,
    serdes_interface,
    libfabric_utils_dep,
    libfabric_backend_interface,
    dependency('dl', required: false),
]

libfabric_backend_test_dep = [nixl_dep, nixl_infra, thread_dep] + libfabric_test_dep + nixl_test_utils_dep
libfabric_test_include_directories = [nixl_inc_dirs, utils_inc_dirs]

libfabric_backend_test = executable('libfabric_backend_test',
        'libfabric_backend_test.cpp',
        dependencies: libfabric_backend_test_dep,
        include_directories: libfabric_test_include_directories,
        cpp_args: ['-DHAVE_LIBFABRIC'],
        install: true)

test('libfabric_backend_test', libfabric_backend_test, timeout: 180)

libfabric_same_agent_test = executable('libfabric_same_agent_test',
        'libfabric_same_agent_test.cpp',
        dependencies: libfabric_backend_test_dep,
        include_directories: libfabric_test_include_directories,
        cpp_args: ['-DHAVE_LIBFABRIC'],
        install: true)

test('libfabric_same_agent_test', libfabric_same_agent_test, timeout: 180)

if get_option('buildtype') != 'release'
    # Builds the plugin sources into the test, so the --wrap mocks also replace the libfabric
    # calls the plugin makes, and runs the engine on the mocked loopback fabric.
    foreach name : ['libfabric_cq_error_test', 'libfabric_notif_free_write_test']
        exe = executable(name,
                name + '.cpp',
                libfabric_backend_src,
                '../../../../src/plugins/libfabric/libfabric_connection.cpp',
                '../../../../src/plugins/libfabric/libfabric_handshake.cpp',
                dependencies: libfabric_plugin_deps + nixl_test_utils_dep,
                include_directories: libfabric_test_include_directories +
                    [include_directories('../../../../src/plugins/libfabric')],
                cpp_args: libfabric_compile_flags,
                link_args: [
                    '-Wl,--wrap=fi_getinfo',
                    '-Wl,--wrap=numa_max_node',
                    '-Wl,--wrap=numa_num_configured_nodes',
                    '-Wl,--wrap=fi_fabric' ],
                install: true)

        test(name, exe, timeout: 120)
    endforeach

    # Built the same way, with a short handshake timeout so the test does not wait a minute.
    libfabric_handshake_test = executable('libfabric_handshake_test',
            'libfabric_handshake_test.cpp',
            libfabric_backend_src,
            '../../../../src/plugins/libfabric/libfabric_connection.cpp',
            '../../../../src/plugins/libfabric/libfabric_handshake.cpp',
            dependencies: libfabric_plugin_deps + nixl_test_utils_dep,
            include_directories: libfabric_test_include_directories +
                [include_directories('../../../../src/plugins/libfabric')],
            cpp_args: libfabric_compile_flags + ['-DNIXL_LIBFABRIC_HANDSHAKE_TIMEOUT_S=2'],
            link_args: [
                '-Wl,--wrap=fi_getinfo',
                '-Wl,--wrap=numa_max_node',
                '-Wl,--wrap=numa_num_configured_nodes',
                '-Wl,--wrap=fi_fabric' ],
            install: true)

    test('libfabric_handshake_test', libfabric_handshake_test, timeout: 120)
endif
