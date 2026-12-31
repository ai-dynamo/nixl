# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 Amazon.com, Inc. and affiliates.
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

# GPU support: HIP/ROCm when rocm_path is set, CUDA otherwise. The test uses the
# gpu_utils.h abstraction (HAVE_CUDA / HAVE_ROCM), so no hipify translation is
# needed here -- the HIP headers are consumed directly via rocm_dep.
libfabric_unit_test_deps = [ libfabric_dep, nixl_common_deps, serdes_interface ]
libfabric_test_cpp_args = []

if rocm_dep.found()
    libfabric_unit_test_deps += [ rocm_dep ]
    libfabric_test_cpp_args += [ '-DHAVE_GPU', '-DHAVE_ROCM' ]
elif cuda_dep.found()
    libfabric_unit_test_deps += [ cuda_dep ]
    libfabric_test_cpp_args += [ '-DHAVE_GPU', '-DHAVE_CUDA' ]
endif

if get_option('buildtype') != 'release'

    # mock function calls for testing
    libfabric_test_link_args = [
        '-Wl,--wrap=fi_getinfo',
        '-Wl,--wrap=numa_max_node',
        '-Wl,--wrap=numa_num_configured_nodes',
        '-Wl,--wrap=numa_distance',
        '-Wl,--wrap=get_mempolicy',
        '-Wl,--wrap=fi_fabric' ]

    libfabric_topology_test_bin = executable('libfabric_topology_test',
               'libfabric_topology_test.cpp',
               dependencies: libfabric_unit_test_deps,
               include_directories: [nixl_inc_dirs, utils_inc_dirs],
               link_with: libfabric_utils_lib,
               cpp_args: libfabric_test_cpp_args,
               link_args: libfabric_test_link_args,
               install: true)

    # install topology test files
    install_subdir('topo', strip_directory : true, install_dir : get_option('bindir'))

    rail_active_refcount_test_link_args = [
        '-Wl,--wrap=fi_getinfo',
        '-Wl,--wrap=numa_max_node',
        '-Wl,--wrap=numa_num_configured_nodes',
        '-Wl,--wrap=fi_fabric' ]

    rail_active_refcount_test_bin = executable('rail_active_refcount_test',
               'rail_active_refcount_test.cpp',
               dependencies: libfabric_unit_test_deps,
               include_directories: [nixl_inc_dirs, utils_inc_dirs],
               link_with: libfabric_utils_lib,
               cpp_args: libfabric_test_cpp_args,
               link_args: rail_active_refcount_test_link_args,
               install: true)

    test('rail_active_refcount_test', rail_active_refcount_test_bin)

    src_addr_resolution_test_link_args = [
        '-Wl,--wrap=fi_getinfo',
        '-Wl,--wrap=numa_max_node',
        '-Wl,--wrap=numa_num_configured_nodes',
        '-Wl,--wrap=fi_fabric' ]

    src_addr_resolution_test_bin = executable('src_addr_resolution_test',
               'src_addr_resolution_test.cpp',
               dependencies: libfabric_unit_test_deps,
               include_directories: [nixl_inc_dirs, utils_inc_dirs],
               link_with: libfabric_utils_lib,
               cpp_args: libfabric_test_cpp_args,
               link_args: src_addr_resolution_test_link_args,
               install: true)

    test('src_addr_resolution_test', src_addr_resolution_test_bin)

    # Alignment arithmetic of the CUDA dmabuf export. The helper under test is
    # header-inline and free of CUDA types, so the test runs on any host.
    libfabric_dmabuf_test_bin = executable('libfabric_dmabuf_test',
               'libfabric_dmabuf_test.cpp',
               dependencies: libfabric_unit_test_deps,
               include_directories: [nixl_inc_dirs, utils_inc_dirs],
               link_with: libfabric_utils_lib,
               cpp_args: libfabric_test_cpp_args,
               install: true)

    test('libfabric_dmabuf_test', libfabric_dmabuf_test_bin)

    libfabric_gtest_dep = dependency('gtest', version : '>=1.11.0', required : false)
    if libfabric_gtest_dep.found()
        rail_striping_test_link_args = [
            '-Wl,--wrap=fi_getinfo',
            '-Wl,--wrap=numa_max_node',
            '-Wl,--wrap=numa_num_configured_nodes',
            '-Wl,--wrap=fi_fabric' ]

        rail_striping_test_bin = executable('rail_striping_test',
                   'rail_striping_test.cpp',
                   libfabric_backend_src,
                   '../../../../src/plugins/libfabric/libfabric_connection.cpp',
                   '../../../../src/plugins/libfabric/libfabric_handshake.cpp',
                   dependencies: libfabric_plugin_deps + [libfabric_gtest_dep],
                   include_directories: [nixl_inc_dirs, utils_inc_dirs,
                       include_directories('../../../../src/plugins/libfabric')],
                   cpp_args: libfabric_compile_flags,
                   link_args: rail_striping_test_link_args,
                   install: true)

        test('rail_striping_test', rail_striping_test_bin)
    endif

    xfer_id_test_bin = executable('xfer_id_test',
               'xfer_id_test.cpp',
               dependencies: libfabric_unit_test_deps + [thread_dep],
               include_directories: [nixl_inc_dirs, utils_inc_dirs],
               link_with: libfabric_utils_lib,
               cpp_args: libfabric_test_cpp_args,
               install: true)

    test('xfer_id_test', xfer_id_test_bin)

endif
