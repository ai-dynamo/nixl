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

nvcomp_frame_test = executable('nvcomp_frame_test',
    ['nvcomp_frame_test.cpp', '../main.cpp'],
    include_directories: include_directories('../../../../src/plugins/nvcomp'),
    dependencies: gtest_dep,
    install: true,
)
test('nvcomp_frame', nvcomp_frame_test)

if is_variable('nvcomp_codec_dep')
    nvcomp_cuda_fault_wrappers = [
        '-Xlinker=--wrap=cudaEventRecord',
        '-Xlinker=--wrap=cudaEventQuery',
        '-Xlinker=--wrap=cudaStreamQuery',
        '-Xlinker=--wrap=cudaEventSynchronize',
        '-Xlinker=--wrap=cudaStreamSynchronize',
        '-Xlinker=--wrap=cudaGetDevice',
    ]
    nvcomp_codec_objects = nvcomp_codec_lib.extract_objects('nvcomp_codec.cpp', 'nvcomp_kernels.cu')
    nvcomp_codec_test_deps = [nvcomp_dep, cuda_dep, nixl_common_dep, gtest_dep]

    nvcomp_encode_test = executable('nvcomp_encode_test',
        ['nvcomp_encode_test.cpp', 'nvcomp_cuda_faults.cpp', '../main.cpp'],
        objects: nvcomp_codec_objects,
        include_directories: [nixl_inc_dirs, nvcomp_inc],
        dependencies: nvcomp_codec_test_deps,
        link_language: 'cuda',
        build_rpath: nvcomp_lib_dir,
        link_args: nvcomp_cuda_fault_wrappers + [
            '-Xlinker=--wrap=cudaLaunchCooperativeKernel',
            '-Xlinker=--wrap=cudaFreeHost',
        ],
        install: true,
    )
    test('nvcomp_encode', nvcomp_encode_test, timeout: 120)

    nvcomp_decode_test = executable('nvcomp_decode_test',
        ['nvcomp_decode_test.cpp', 'nvcomp_cuda_faults.cpp', '../main.cpp'],
        objects: nvcomp_codec_objects,
        include_directories: [nixl_inc_dirs, nvcomp_inc],
        dependencies: nvcomp_codec_test_deps,
        link_language: 'cuda',
        build_rpath: nvcomp_lib_dir,
        link_args: nvcomp_cuda_fault_wrappers,
        install: true,
    )
    test('nvcomp_decode', nvcomp_decode_test, timeout: 120)

    nvcomp_agent_test = executable('nvcomp_agent_test',
        ['nvcomp_agent_test.cpp', 'nvcomp_finite_delay.cu'],
        include_directories: utils_inc_dirs,
        dependencies: [nixl_dep, nixl_infra, nvcomp_dep, cuda_dep, gtest_dep],
        link_language: 'cuda',
        build_rpath: nvcomp_lib_dir,
        install: true,
    )
    # The core's debug-only plugin list is unavailable in other test builds.
    # Stage the shared plugins in one directory for the public tests and their child.
    nvcomp_test_env = environment()
    nvcomp_test_env.set('NIXL_PLUGIN_DIR', meson.current_build_dir())
    nvcomp_test_plugins = {'NVCOMP': nvcomp_backend_lib}
    if is_variable('ucx_backend_lib') and 'UCX' not in static_plugins
        nvcomp_test_plugins += {'UCX': ucx_backend_lib}
        # Exercise VRAM loopback with regular PUTs. The UCX self lane lacks SGL PUT.
        nvcomp_test_env.set('UCX_TLS', 'self,tcp,cuda_copy')
        nvcomp_test_env.set('NIXL_PLUGIN_UCX_SGL_ENABLE', '0')
        # The staged symlink changes the UCX plugin's $ORIGIN.
        nvcomp_test_env.prepend('LD_LIBRARY_PATH', [
            fs.parent(device_utils_lib.full_path()),
            fs.parent(device_proxy_lib.full_path()),
        ])
    endif
    nvcomp_test_plugin_links = []
    nvcomp_test_link_program = find_program('ln')
    foreach name, plugin : nvcomp_test_plugins
        nvcomp_test_plugin_links += [custom_target('nvcomp_test_plugin_' + name,
            output: 'libplugin_' + name + '.so',
            command: [nvcomp_test_link_program, '-sfn', plugin.full_path(), '@OUTPUT@'],
            depends: plugin,
            build_by_default: true,
        )]
    endforeach

    test('nvcomp_agent', nvcomp_agent_test,
        depends: nvcomp_test_plugin_links,
        env: nvcomp_test_env,
        timeout: 180,
    )

    nvcomp_engine_test = executable('nvcomp_engine_test',
        ['nvcomp_engine_test.cpp', 'nvcomp_cuda_faults.cpp', '../main.cpp'],
        objects: [nvcomp_engine_lib.extract_objects('nvcomp_backend.cpp'), nvcomp_codec_objects],
        include_directories: [nixl_inc_dirs, utils_inc_dirs, nvcomp_inc],
        dependencies: [nixl_infra] + nvcomp_codec_test_deps,
        link_language: 'cuda',
        build_rpath: nvcomp_lib_dir,
        link_args: nvcomp_cuda_fault_wrappers,
        install: true,
    )
    nvcomp_leak_case = 'nvcompEngineTest.RepeatedConstructionReleasesDeviceMemory'
    test('nvcomp_engine', nvcomp_engine_test,
        args: ['--gtest_filter=-' + nvcomp_leak_case],
        is_parallel: false,
        timeout: 180,
    )
    test('nvcomp_engine_leak', nvcomp_engine_test,
        args: ['--gtest_filter=' + nvcomp_leak_case],
        is_parallel: false,
        timeout: 180,
    )
endif
