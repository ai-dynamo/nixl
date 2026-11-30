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

if not has_posix_plugin
    message('POSIX plugin will be disabled: no supported file APIs found')
    subdir_done()
endif

posix_plugin_deps = [nixl_infra, nixl_common_dep, file_utils_interface]

# Define base source files
posix_sources = [
    'posix_backend.cpp',
    'posix_backend.h',
    'posix_plugin.cpp',
    'io_queue.h',
    'io_queue.cpp',
    'dmabuf_export.h',
    'dmabuf_export.cpp'
]

posix_compile_flags = []
posix_link_args = []

if has_linux_aio
    posix_compile_flags += ['-DHAVE_LINUXAIO']
    posix_sources += ['linux_aio_io_queue.cpp']
    posix_plugin_deps += [ linux_aio_dep ]
    message('Linux AIO found, adding Linux AIO support')
else
    warning('Linux AIO not found')
endif

if has_io_uring
    posix_compile_flags += ['-DHAVE_LIBURING']
    posix_sources += ['io_uring_io_queue.cpp']
    posix_plugin_deps += [ io_uring_dep ]
    message('liburing found, adding io_uring support')
else
    warning('liburing not found')
endif

# I/O to VRAM_SEG needs io_uring and a way to export device memory as a dma-buf, which is
# the ROCm runtime.
if has_io_uring and rocm_dep.found()
    hsa_runtime_lib = cpp.find_library('hsa-runtime64', dirs: [rocm_lib_path], required: false)
    if hsa_runtime_lib.found() and cpp.has_header_symbol('hsa/hsa_ext_amd.h',
                                                         'hsa_amd_portable_export_dmabuf',
                                                         include_directories: rocm_inc)
        posix_compile_flags += ['-DHAVE_ROCM_DMABUF']
        posix_plugin_deps += [rocm_dep, hsa_runtime_lib]
        message('ROCm found, adding dma-buf I/O for VRAM_SEG to io_uring')
    else
        warning('ROCm runtime (hsa-runtime64) not found, no dma-buf I/O for VRAM_SEG')
    endif
endif

if has_posix_aio
    posix_compile_flags += ['-DHAVE_POSIXAIO']
    posix_sources += ['posix_aio_io_queue.cpp']
    posix_plugin_deps += [ rt_dep ]
    message('POSIX AIO found, adding POSIX AIO support')
else
    message('POSIX AIO not found')
endif

if 'POSIX' in static_plugins
    posix_backend_lib = static_library('POSIX',
        posix_sources,
        dependencies: posix_plugin_deps,
        link_args: posix_link_args,
        cpp_args: posix_compile_flags,
        include_directories: [nixl_inc_dirs, utils_inc_dirs],
        install: false,
        name_prefix: 'libplugin_')  # Custom prefix for plugin libraries
else
    posix_backend_lib = shared_library('POSIX',
        posix_sources,
        dependencies: posix_plugin_deps,
        link_args: posix_link_args,
        cpp_args: posix_compile_flags + ['-fPIC'],
        include_directories: [nixl_inc_dirs, utils_inc_dirs],
        install: true,
        name_prefix: 'libplugin_',  # Custom prefix for plugin libraries
        install_dir: plugin_install_dir,
        install_rpath: '$ORIGIN/..')
    if get_option('buildtype') == 'debug'
        run_command('sh', '-c',
            'echo "POSIX=' + posix_backend_lib.full_path() + '" >> ' + plugin_build_dir + '/pluginlist',
            check: true
        )
    endif
endif

posix_backend_interface = declare_dependency(link_with: posix_backend_lib)
