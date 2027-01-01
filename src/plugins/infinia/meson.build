# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 DataDirect Networks, Inc.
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

if get_option('disable_infinia_backend')
    if is_explicit_enable or 'INFINIA' in static_plugins
        error('INFINIA plugin requested but Infinia backend is disabled')
    endif
    subdir_done()
endif

infinia_path = get_option('infinia_path')
if infinia_path == ''
    if is_explicit_enable or 'INFINIA' in static_plugins
        error('INFINIA plugin requested but -Dinfinia_path is empty; point it to the Infinia SDK (libred_async.so) installation')
    endif
    warning('INFINIA plugin disabled: -Dinfinia_path is empty')
    subdir_done()
endif

infinia_lib_path = infinia_path + '/lib'
infinia_inc_path = infinia_path + '/include'
infinia_lib_file = 'red_async'
infinia_lib_found = cc.find_library(infinia_lib_file, dirs: [infinia_lib_path], required: false)

# A static plugin archives libred_async into libnixl.so, so the linker must
# resolve every libred_async relocation - including red_* symbols defined in
# libred_sdk.so (libred_async's DT_NEEDED) - at link time. A shared plugin
# instead defers that to run time. So the static plugin additionally links
# libred_sdk, and fails fast with a clear error when it is missing.
infinia_red_sdk_found = cc.find_library('red_sdk', dirs: [infinia_lib_path], required: false)
infinia_static_link_args = []
# Only reached when libred_async.so itself is present; without the SDK the
# red_async-not-found error below is the accurate diagnosis.
if 'INFINIA' in static_plugins and infinia_lib_found.found()
    if not infinia_red_sdk_found.found()
        error('INFINIA static plugin requested but libred_sdk.so was not found in ' +
            infinia_lib_path + '; libred_async.so needs it at link time ' +
            '(a shared plugin defers this to run time and does not need it)')
    endif
    infinia_static_link_args = [ '-lred_sdk' ]
endif

infinia_sdk_headers = ['red/red_async.hpp',
                       'red/red_client_types.h',
                       'red/red_status.h']
infinia_headers_src = ''
foreach header : infinia_sdk_headers
    infinia_headers_src += '#include <' + header + '>\n'
endforeach
infinia_headers_ok = cpp.compiles(infinia_headers_src + 'int main() { return 0; }',
    args: ['-I' + infinia_inc_path],
    name: 'Infinia SDK headers')
# Symbols every supported Infinia SDK (>= 2.5) provides, used by the common
# code path that is always compiled in.
infinia_sdk_symbols_ok = cpp.compiles('''
    #include <red/red_async.hpp>
    int main() {
        (void) red_async::RED_ASYNC_DEFAULT_MAX_RETRIES;
        (void) red_async::RED_ASYNC_DEFAULT_BATCH_SIZE;
        (void) red_async::RED_ASYNC_OP_CACHE_HEAD;
        (void) red_async::RED_ASYNC_OP_CACHE_GET;
        (void) red_async::RED_ASYNC_OP_CACHE_PUT;
        return 0;
    }
    ''', args: ['-I' + infinia_inc_path],
    name: 'Infinia SDK required symbols')

# The plugin stays backward compatible with Infinia SDK >= 2.5.0. Features that
# need SDK 2.6+ (the batch-execution-mode API) are compiled in only when
# HAVE_RED_ASYNC_2_6 is defined. red_version.h is optional: some 2.5 SDK
# installs ship without it, in which case the plugin builds the 2.5 code path.
# cpp.get_define needs the header to preprocess and raises when red_version.h
# is missing, so probe for the header first.
infinia_compile_defs = []
infinia_version_ok = true
if cpp.has_header('red_version.h', args: ['-I' + infinia_inc_path])
    infinia_sdk_major = cpp.get_define('RED_VERSION_MAJOR',
        prefix: '#include <red_version.h>',
        args: ['-I' + infinia_inc_path])
    infinia_sdk_minor = cpp.get_define('RED_VERSION_MINOR',
        prefix: '#include <red_version.h>',
        args: ['-I' + infinia_inc_path])
    infinia_packed_version = (
        infinia_sdk_major.replace('(', '').replace(')', '').strip().to_int() * 256 +
        infinia_sdk_minor.replace('(', '').replace(')', '').strip().to_int())
    if infinia_packed_version >= 0x206
        infinia_compile_defs += ['-DHAVE_RED_ASYNC_2_6']
        message('INFINIA: building with the Infinia SDK 2.6+ APIs (HAVE_RED_ASYNC_2_6)')
    elif infinia_packed_version >= 0x205
        message('INFINIA: building with the Infinia SDK 2.5 compatibility code path')
    else
        infinia_version_ok = false
        warning('INFINIA: installed Infinia SDK is older than 2.5.0; the plugin requires ' +
                'Infinia SDK 2.5.0 or later')
    endif
else
    message('INFINIA: building with the Infinia SDK 2.5 compatibility code path (no red_version.h)')
endif

# A static INFINIA plugin is archived into libnixl, so the linker must resolve
# every libred_async relocation at build time. Since Infinia SDK 2.6 those
# include the red_* symbols defined in libred_sdk.so (libred_async's DT_NEEDED);
# a static plugin therefore links libred_sdk explicitly and fails fast with a
# clear error when it is missing, as the static gate above enforces. A shared
# plugin instead defers libred_sdk resolution to run time and does not need it
# to build. The plugin build itself is gated on libred_async.so and the SDK
# headers alone (infinia_sdk_ok below).
infinia_sdk_ok = infinia_lib_found.found() and infinia_headers_ok and infinia_sdk_symbols_ok and infinia_version_ok
if not infinia_sdk_ok
    if not infinia_lib_found.found()
        infinia_sdk_problem = 'red_async library not found'
    elif not infinia_headers_ok or not infinia_sdk_symbols_ok
        infinia_sdk_problem = ('required SDK headers or symbols not found in ' + infinia_inc_path +
            ' (need ' + ', '.join(infinia_sdk_headers) + ')')
    else
        infinia_sdk_problem = ('installed Infinia SDK is older than 2.5.0 ' +
            '(the plugin requires Infinia SDK 2.5.0 or later)')
    endif
    if is_explicit_enable or 'INFINIA' in static_plugins
        error('INFINIA plugin requested but ' + infinia_sdk_problem)
    endif
    warning('INFINIA plugin requested but ' + infinia_sdk_problem)
    warning('INFINIA plugin disabled')
    subdir_done()
endif

infinia_dep = declare_dependency(
  link_args : ['-L' + infinia_lib_path,
               '-Wl,--push-state,--as-needed',
               '-Wl,-lstdc++',
               '-Wl,-rpath,' + infinia_lib_path,
               '-lred_async',
               ] + infinia_static_link_args + ['-Wl,--pop-state'],
  include_directories: infinia_inc_path,
  compile_args : infinia_compile_defs)

# AMD ROCm/HIP support (rocm_dep, hipify_src) is defined once in the root
# meson.build and consumed here. On ROCm builds (-Drocm_path=<prefix>) the CUDA
# sources are translated to HIP with hipify-perl; on CUDA-only builds they are
# used verbatim.
if rocm_dep.found()
    infinia_backend_src = hipify_src.process('infinia_backend.cpp', extra_args: ['-o'])
else
    infinia_backend_src = files('infinia_backend.cpp')
endif

# Add GPU support: HIP/ROCm when rocm_path is set, CUDA otherwise. The GPU code
# paths are guarded by HAVE_CUDA; on ROCm the hipified sources compile those
# paths against HIP via rocm_dep.
infinia_gpu_dep = []
infinia_compile_flags = []
if rocm_dep.found()
    infinia_gpu_dep = [rocm_dep]
    infinia_compile_flags = [ '-DHAVE_CUDA' ]

    # GPU-memory DMA-BUF registration (registerGpuMemoryDmabuf) exports VRAM via
    # cuMemGetHandleForAddressRange, which hipify-perl maps to
    # hipMemGetHandleForAddressRange (added in HIP 7.0 for ROCm 7.0, confirmed present on
    # ROCm 7.2.4). No separate "is DMA-BUF supported" attribute query is required --
    # infinia_backend.cpp relies on hipMemGetHandleForAddressRange's own return status
    # to detect lack of support, matching the CUDA code path (CUDA has no required
    # pre-check either). This probes the installed headers directly for the function and
    # its handle-type enum, rather than guessing from a ROCm version string. Headers
    # lacking the symbols fall back to traditional (non-DMA-BUF) GPU memory registration,
    # which infinia_backend.cpp already implements.
    infinia_hip_dmabuf_supported = (
        cpp.has_header_symbol('hip/hip_runtime_api.h',
                              'hipMemGetHandleForAddressRange',
                              args: ['-I' + rocm_path + '/include', '-D__HIP_PLATFORM_AMD__']) and
        cpp.has_header_symbol('hip/hip_runtime_api.h',
                              'hipMemRangeHandleTypeDmaBufFd',
                              args: ['-I' + rocm_path + '/include', '-D__HIP_PLATFORM_AMD__']))
    if infinia_hip_dmabuf_supported
        infinia_compile_flags += ['-DNIXL_HAVE_GPU_DMABUF_EXPORT']
        message('INFINIA: HIP DMA-BUF export supported, enabling GPU DMA-BUF registration')
    else
        message('INFINIA: HIP DMA-BUF export symbols not found in installed ROCm headers; ' +
                'GPU memory will use traditional (non-DMA-BUF) registration')
    endif
elif cuda_dep.found()
    infinia_gpu_dep = [cuda_dep]
    infinia_compile_flags = [ '-DHAVE_CUDA', '-DNIXL_HAVE_GPU_DMABUF_EXPORT' ]
else
    infinia_compile_flags = [ '-UHAVE_CUDA' ]
endif

infinia_compile_flags += infinia_compile_defs

# Get Abseil dependencies
absl_log_dep = dependency('absl_log', required: true)

if 'INFINIA' in static_plugins
  infinia_backend_lib = static_library('INFINIA',
    infinia_backend_src, 'infinia_backend.h',
    'infinia_client.cpp', 'infinia_client.h',
    'infinia_plugin.cpp',
    dependencies: [ nixl_infra, infinia_dep, absl_log_dep, nixl_common_dep ] + infinia_gpu_dep,
    include_directories: [nixl_inc_dirs,utils_inc_dirs, infinia_inc_path],
    install: false,
    cpp_args : infinia_compile_flags + ['-fcoroutines'],
    name_prefix: 'libplugin_')  # Custom prefix for plugin libraries
else
  infinia_backend_lib = shared_library('INFINIA',
    infinia_backend_src, 'infinia_backend.h',
    'infinia_client.cpp', 'infinia_client.h',
    'infinia_plugin.cpp',
    dependencies: [nixl_infra, infinia_dep, absl_log_dep, nixl_common_dep ] + infinia_gpu_dep,
    include_directories: [nixl_inc_dirs,utils_inc_dirs, infinia_inc_path],
    install: true,
    cpp_args : infinia_compile_flags + ['-fPIC', '-fcoroutines'],
    name_prefix: 'libplugin_',  # Custom prefix for plugin libraries
    install_dir: plugin_install_dir,
    install_rpath: '$ORIGIN/..')

  if get_option('buildtype') == 'debug'
    run_command('sh', '-c',
                'echo "INFINIA=' + infinia_backend_lib.full_path() + '" >> ' + plugin_build_dir + '/pluginlist',
                check: true
    )
    endif
endif

infinia_backend_interface = declare_dependency(
    link_with: infinia_backend_lib,
    dependencies: [infinia_dep])
