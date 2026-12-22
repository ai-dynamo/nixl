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

if cuda_dep.found() == false
    subdir_done()
endif

if is_variable('gds_backend_interface')
    nixl_gds_app = executable(
        'nixl_gds_test',
        'nixl_gds_test.cpp',
        dependencies: [nixl_dep, nixl_infra, cuda_dep, nixl_common_dep],
        include_directories: [
            nixl_inc_dirs,
            utils_inc_dirs,
            include_directories('..'),
        ],
        install: true,
    )
    test('gds_path_mode_smoke', nixl_gds_app)
    test(
        'gds_mt_mode_path_mode_smoke',
        nixl_gds_app,
        args: ['--gds-mode', 'mt', '--path-mode-only'],
    )

    nixl_gds_batch_mock_test = executable(
        'nixl_gds_batch_mock_test',
        'nixl_gds_batch_mock_test.cpp',
        '../../../../src/plugins/cuda_gds/gds_batch_engine.cpp',
        dependencies: gds_engine_dep,
        include_directories: [
            nixl_inc_dirs,
            utils_inc_dirs,
            include_directories('../../../../src/plugins/cuda_gds'),
        ],
        link_args: [
            '-Wl,--wrap=cuFileBatchIOSetUp',
            '-Wl,--wrap=cuFileBatchIOSubmit',
            '-Wl,--wrap=cuFileBatchIOGetStatus',
            '-Wl,--wrap=cuFileBatchIOCancel',
            '-Wl,--wrap=cuFileBatchIODestroy',
        ],
    )
    test('gds_batch_short_completion', nixl_gds_batch_mock_test)
endif

if is_variable('gds_mt_backend_interface')
    nixl_gds_mt_app = executable(
        'nixl_gds_mt_test',
        'nixl_gds_test.cpp',
        dependencies: [nixl_dep, nixl_infra, cuda_dep, nixl_common_dep],
        include_directories: [
            nixl_inc_dirs,
            utils_inc_dirs,
            include_directories('..'),
        ],
        cpp_args: ['-DDEFAULT_GDS_MT'],
        install: true,
    )
    test('gds_mt_path_mode_smoke', nixl_gds_mt_app)

    gds_mt_vector_test = executable(
        'gds_mt_vector_test',
        'gds_mt_vector_test.cpp',
        dependencies: [gds_engine_dep],
        include_directories: [
            nixl_inc_dirs,
            utils_inc_dirs,
            include_directories('../../../../src/plugins/cuda_gds'),
        ],
        install: false,
    )
    test('gds_mt_vector_grouping', gds_mt_vector_test)
endif
