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
    )
    test('nvcomp_decode', nvcomp_decode_test, timeout: 120)
endif
