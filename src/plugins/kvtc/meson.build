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

if not cuda_dep.found()
    if is_explicit_enable
        error('KVTC plugin requested but CUDA dependency not found')
    endif
    subdir_done()
endif

# kvtc_opt_path may name a kvtc_opt source root or an installation prefix.
kvtc_opt_path = get_option('kvtc_opt_path')
kvtc_dep = disabler()
kvtc_lib_dir = ''
kvtc_cpu_dep = disabler()
kvtc_cpu_lib_dir = ''
if kvtc_opt_path != ''
    foreach dir : [kvtc_opt_path / 'target' / 'release', kvtc_opt_path / get_option('libdir'), kvtc_opt_path]
        if kvtc_lib_dir == '' and fs.is_file(dir / 'libkvtc_gpu.so')
            kvtc_lib_dir = dir
        endif
    endforeach
    if kvtc_lib_dir != '' and fs.is_file(kvtc_opt_path / 'include' / 'kvtc_opt.h')
        kvtc_dep = declare_dependency(
            compile_args: ['-I' + (kvtc_opt_path / 'include')],
            link_args: ['-L' + kvtc_lib_dir, '-lkvtc_gpu'],
        )
    endif

    kvtc_cpu_include_dir = ''
    foreach candidate : [
        [kvtc_opt_path / 'cpu' / 'build' / 'include' / 'kvtc',
         kvtc_opt_path / 'cpu' / 'build' / 'lib'],
        [kvtc_opt_path / get_option('includedir') / 'kvtc',
         kvtc_opt_path / get_option('libdir')],
        [kvtc_opt_path / 'include' / 'kvtc', kvtc_opt_path / 'lib'],
    ]
        if kvtc_cpu_lib_dir == '' \
           and fs.is_file(candidate[0] / 'codec.h') \
           and fs.is_file(candidate[1] / 'libkvtc_cpu.so')
            kvtc_cpu_include_dir = candidate[0]
            kvtc_cpu_lib_dir = candidate[1]
        endif
    endforeach
    if kvtc_cpu_lib_dir != ''
        kvtc_cpu_dep = declare_dependency(
            compile_args: ['-I' + kvtc_cpu_include_dir],
            link_args: ['-L' + kvtc_cpu_lib_dir, '-lkvtc_cpu'],
        )
    endif
endif
if not kvtc_cpu_dep.found()
    kvtc_cpu_dep = dependency('kvtc', required: false)
endif

if not kvtc_dep.found()
    if is_explicit_enable
        error('KVTC plugin requested but libkvtc_gpu.so and kvtc_opt.h were not found; set -Dkvtc_opt_path')
    endif
    message('KVTC disabled: set -Dkvtc_opt_path to a kvtc_opt root containing libkvtc_gpu.so')
    subdir_done()
endif

kvtc_sources = [
    'kvtc_plugin.cpp',
    'kvtc_backend.cpp',
    'kvtc_gpu_codec.cpp',
    'kvtc_permute.cu',
]
kvtc_dependencies = [nixl_infra, kvtc_dep, cuda_dep, nixl_common_dep]
kvtc_cpp_args = []
kvtc_rpath = '$ORIGIN/..:' + kvtc_lib_dir
kvtc_build_rpath = kvtc_lib_dir
if kvtc_cpu_dep.found()
    kvtc_sources += 'kvtc_cpu_codec.cpp'
    kvtc_dependencies += kvtc_cpu_dep
    kvtc_cpp_args += '-DHAVE_KVTC_CPU'
    if kvtc_cpu_lib_dir != ''
        kvtc_rpath += ':' + kvtc_cpu_lib_dir
        kvtc_build_rpath += ':' + kvtc_cpu_lib_dir
    endif
endif

kvtc_backend_lib = shared_library('KVTC',
    kvtc_sources,
    include_directories: [nixl_inc_dirs, utils_inc_dirs],
    dependencies: kvtc_dependencies,
    cpp_args: kvtc_cpp_args,
    link_language: 'cuda',
    name_prefix: 'libplugin_',
    install: true,
    install_dir: plugin_install_dir,
    build_rpath: kvtc_build_rpath,
    install_rpath: kvtc_rpath,
)
if get_option('buildtype') == 'debug'
    run_command('sh', '-c',
        'echo "KVTC=' + kvtc_backend_lib.full_path() + '" >> ' + plugin_build_dir + '/pluginlist',
        check: true,
    )
endif
