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

nvcomp_inc = include_directories('.')
nvcomp_path = get_option('nvcomp_path')
nvcomp_explicit_enable = is_explicit_enable or nvcomp_path != ''

if not cuda_dep.found()
    if nvcomp_explicit_enable
        error('NVCOMP plugin requested but CUDA dependency not found')
    endif
    subdir_done()
endif

nvcomp_lib_dir = ''
if nvcomp_path == ''
    nvcomp_dep = dependency('nvcomp', required: false)
    if not nvcomp_dep.found()
        nvcomp_dep = cpp.find_library('nvcomp', required: false)
    endif
else
    if not fs.is_absolute(nvcomp_path)
        nvcomp_path = meson.project_source_root() / nvcomp_path
    endif
    nvcomp_library = ''
    foreach dir : ['lib', 'lib64']
        foreach name : ['libnvcomp.so', 'libnvcomp.a']
            candidate = nvcomp_path / dir / name
            if fs.is_file(candidate)
                nvcomp_library = candidate
                nvcomp_lib_dir = nvcomp_path / dir
                break
            endif
        endforeach
        if nvcomp_library != ''
            break
        endif
    endforeach
    if nvcomp_library != '' and fs.is_file(nvcomp_path / 'include/nvcomp/ans.h')
        nvcomp_dep = declare_dependency(
            link_args: [nvcomp_library],
            compile_args: ['-I' + (nvcomp_path / 'include')],
        )
    else
        message('nvCOMP prefix must contain include/nvcomp/ans.h and libnvcomp in lib or lib64: ' + nvcomp_path)
        nvcomp_dep = disabler()
    endif
endif

# Require ANS compaction, stream-specific workspace sizing, FP8 support, and the
# stream device queries used by the in-place cooperative kernel.
nvcomp_supported = nvcomp_dep.found() and cpp.links('''
    #include <cuda.h>
    #include <cuda_runtime_api.h>
    #include <nvcomp/ans.h>

    int main() {
        size_t temp_bytes = 0;
        int device = 0;
        CUgreenCtx green_ctx = nullptr;
        nvcompBatchedANSCompressOpts_t opts{};
        opts.data_type = NVCOMP_TYPE_FLOAT8_E4M3;
        opts.enable_compaction = 1;
        return nvcompBatchedANSCompressGetTempSize(1, 65536, opts, &temp_bytes, 65536, nullptr) +
            cudaStreamGetDevice(nullptr, &device) + cuStreamGetGreenCtx(nullptr, &green_ctx);
    }
    ''', dependencies: [nvcomp_dep, cuda_dep], name: 'nvCOMP ANS compaction and CUDA stream APIs')
if not nvcomp_supported
    if nvcomp_explicit_enable
        error('NVCOMP plugin requested but nvCOMP ANS compaction or the required CUDA stream APIs are unavailable')
    endif
    message('NVCOMP disabled: nvCOMP ANS compaction or the required CUDA stream APIs are unavailable')
    subdir_done()
endif

nvcomp_codec_lib = static_library('nvcomp_codec',
    'nvcomp_codec.cpp',
    'nvcomp_kernels.cu',
    include_directories: nixl_inc_dirs,
    dependencies: [nvcomp_dep, cuda_dep, nixl_common_dep],
    pic: true,
)

nvcomp_codec_dep = declare_dependency(
    link_with: nvcomp_codec_lib,
    include_directories: nvcomp_inc,
    dependencies: [nvcomp_dep, cuda_dep, nixl_common_dep],
)

nvcomp_engine_lib = static_library('nvcomp_engine',
    'nvcomp_backend.cpp',
    include_directories: [nixl_inc_dirs, utils_inc_dirs],
    dependencies: [nixl_infra, nvcomp_codec_dep],
    pic: true,
)

nvcomp_backend_lib = shared_library('NVCOMP',
    'nvcomp_plugin.cpp',
    objects: [
        nvcomp_engine_lib.extract_objects('nvcomp_backend.cpp'),
        nvcomp_codec_lib.extract_objects('nvcomp_codec.cpp', 'nvcomp_kernels.cu'),
    ],
    include_directories: [nixl_inc_dirs, utils_inc_dirs],
    dependencies: [nixl_infra, nvcomp_dep, cuda_dep, nixl_common_dep],
    link_language: 'cuda',
    name_prefix: 'libplugin_',
    install: true,
    install_dir: plugin_install_dir,
    build_rpath: nvcomp_lib_dir,
    install_rpath: nvcomp_lib_dir == '' ? '$ORIGIN/..' : '$ORIGIN/..:' + nvcomp_lib_dir,
)
if get_option('buildtype') == 'debug'
    run_command('sh', '-c',
        'printf "%s\\n" "$1" >> "$2"', 'nixl-nvcomp-pluginlist',
        'NVCOMP=' + nvcomp_backend_lib.full_path(),
        plugin_build_dir / 'pluginlist',
        check: true,
    )
endif
