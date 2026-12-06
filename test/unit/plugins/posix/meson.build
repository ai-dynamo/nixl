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

# Using globally defined has_posix_plugin from the root meson.build
if has_posix_plugin
    posix_test_compile_defs = []
    if has_linux_aio
        posix_test_compile_defs += ['-DHAVE_LINUXAIO']
    endif
    if has_io_uring
        posix_test_compile_defs += ['-DHAVE_LIBURING']
    endif
    if has_posix_aio
        posix_test_compile_defs += ['-DHAVE_POSIXAIO']
    endif

    nixl_posix_app = executable('nixl_posix_test', 'nixl_posix_test.cpp',
                                dependencies: [nixl_dep, nixl_infra,
                                               file_utils_interface, absl_log_dep],
                                include_directories: [nixl_inc_dirs, utils_inc_dirs,
                                                      include_directories('..')],
                                cpp_args: posix_test_compile_defs,
                                install: true)
    test('posix_plugin_test', nixl_posix_app)

    if has_linux_aio
        nixl_posix_aio_app = executable(
            'nixl_posix_aio_test', 'nixl_posix_aio_test.cpp',
            dependencies: [nixl_dep, nixl_infra, file_utils_interface, absl_log_dep,
                           posix_backend_interface, linux_aio_dep],
            include_directories: [nixl_inc_dirs, utils_inc_dirs,
                                  include_directories('..'),
                                  include_directories('../../../../src/plugins/posix')],
            link_args: ['-Wl,--export-dynamic'],
            install: true)
        test('posix_aio_backend_test', nixl_posix_aio_app)
    endif

    if has_io_uring
        nixl_posix_uring_app = executable(
            'nixl_posix_uring_test', 'nixl_posix_uring_test.cpp',
            dependencies: [nixl_dep, nixl_infra, file_utils_interface, absl_log_dep,
                           posix_backend_interface, io_uring_dep],
            include_directories: [nixl_inc_dirs, utils_inc_dirs,
                                  include_directories('..'),
                                  include_directories('../../../../src/plugins/posix')],
            link_args: ['-Wl,--export-dynamic'],
            install: true)
        test('posix_uring_backend_test', nixl_posix_uring_app)

        # These exit as skipped unless NIXL_POSIX_DMABUF_TEST_PATH names a target to overwrite.
        if cpp.has_header('linux/udmabuf.h')
            nixl_posix_uring_dmabuf_app = executable(
                'nixl_posix_uring_dmabuf_test', 'nixl_posix_uring_dmabuf_test.cpp',
                dependencies: [nixl_dep, nixl_infra, absl_log_dep, posix_backend_interface],
                include_directories: [nixl_inc_dirs, utils_inc_dirs,
                                      include_directories('../../../../src/plugins/posix')],
                link_args: ['-Wl,--export-dynamic'],
                install: true)
            test('posix_uring_dmabuf_test', nixl_posix_uring_dmabuf_app)
        endif

        if rocm_dep.found()
            nixl_posix_vram_dmabuf_app = executable(
                'nixl_posix_vram_dmabuf_test', 'nixl_posix_vram_dmabuf_test.cpp',
                dependencies: [nixl_dep, nixl_infra, absl_log_dep, rocm_dep],
                include_directories: [nixl_inc_dirs, utils_inc_dirs],
                install: true)
            test('posix_vram_dmabuf_test', nixl_posix_vram_dmabuf_app)
        endif
    endif
endif
