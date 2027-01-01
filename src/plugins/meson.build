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

if 'UCX' in static_plugins and not enabled_plugins.get('UCX')
    error('UCX cannot be listed in static_plugins when UCX is disabled')
endif

if enabled_plugins.get('UCX')
    if not ucx_dep.found() and (is_explicit_enable or 'UCX' in static_plugins)
        error('UCX plugin requested but UCX dependency not found')
    elif ucx_dep.found()
        subdir('ucx')
    endif
endif

if 'NVCOMP' in static_plugins
    error('NVCOMP does not support -Dstatic_plugins=NVCOMP')
endif
if enabled_plugins.get('NVCOMP')
    subdir('nvcomp')
endif

if enabled_plugins.get('POSIX')
    subdir('posix')
endif

if enabled_plugins.get('OBJ')
    subdir('obj')
endif

if enabled_plugins.get('REDIS')
    subdir('redis')
endif

if enabled_plugins.get('WQS')
    subdir('wqs')
endif

if 'DAOS' in static_plugins and not enabled_plugins.get('DAOS')
    error('DAOS listed in static_plugins must also be enabled')
endif

if enabled_plugins.get('DAOS')
    daos_dfs_dep = dependency('dfs', required: false)
    daos_client_dep = dependency('daos', required: false)
    if not daos_dfs_dep.found()
        daos_dfs_lib = cpp.find_library('dfs', required: false)
        if daos_dfs_lib.found() and cpp.has_header('daos_fs.h')
            daos_dfs_dep = daos_dfs_lib
        endif
    endif
    if not daos_client_dep.found()
        daos_client_dep = cpp.find_library('daos', required: false)
    endif
    daos_headers_found = false
    if daos_dfs_dep.found() and daos_client_dep.found()
        daos_headers_found = cpp.has_header(
            'daos_fs.h', dependencies: [daos_dfs_dep]) and cpp.has_header(
            'daos_obj_class.h', dependencies: [daos_client_dep])
    endif
    daos_deps_missing = not daos_dfs_dep.found() or not daos_client_dep.found() or not daos_headers_found
    if daos_deps_missing and (is_explicit_enable or 'DAOS' in static_plugins)
        error('DAOS plugin requested but libdfs, libdaos, or their development headers were not found')
    elif not daos_deps_missing
        subdir('daos')
    endif
endif

if enabled_plugins.get('AZURE_BLOB')
    subdir('azure_blob')
endif

if enabled_plugins.get('LIBFABRIC')
    if not libfabric_dep.found() and is_explicit_enable
        error('LIBFABRIC plugin requested but libfabric dependency not found')
    elif libfabric_dep.found()
        subdir('libfabric')
    endif
endif

# The "GDS" and "GDS_MT" backends are produced by a single plugin directory.
# GDS exposes both batch and MT modes, while GDS_MT remains as a compatibility
# entry point for MT mode.
disable_gds_backend = get_option('disable_gds_backend')
if enabled_plugins.get('GDS') or enabled_plugins.get('GDS_MT')
    if (disable_gds_backend or not cuda_dep.found() or not taskflow_proj.found()) and is_explicit_enable
        if disable_gds_backend
            error('GDS/GDS_MT plugin requested but GDS backend is disabled')
        elif not taskflow_proj.found()
            error('GDS/GDS_MT plugin requested but Taskflow dependency not found')
        else
            error('GDS/GDS_MT plugin requested but CUDA dependency not found')
        endif
    elif not disable_gds_backend and cuda_dep.found() and taskflow_proj.found()
        subdir('cuda_gds')
    endif
endif

# The AIS (AMD Infinity Storage) plugin mirrors the cuda_gds layout: one plugin
# directory with an abstract hipFile engine, exposed as a single "AIS" backend
# whose "mode" parameter selects the submission strategy.
disable_rocm_ais_backend = get_option('disable_rocm_ais_backend')
if enabled_plugins.get('AIS')
    if (disable_rocm_ais_backend or not rocm_dep.found()) and is_explicit_enable
        if disable_rocm_ais_backend
            error('AIS plugin requested but AIS backend is disabled (-Ddisable_rocm_ais_backend=true)')
        else
            error('AIS plugin requested but HIP dependency not found')
        endif
    elif not disable_rocm_ais_backend and rocm_dep.found()
        subdir('rocm_ais')
    endif
endif

cc = meson.get_compiler('cpp')
libtransfer_engine = cc.find_library('transfer_engine', required: false)
if enabled_plugins.get('MOONCAKE')
    if (get_option('disable_mooncake_backend') or not libtransfer_engine.found()) and is_explicit_enable
        if get_option('disable_mooncake_backend')
            error('MOONCAKE plugin requested but Mooncake backend is disabled')
        else
            error('MOONCAKE plugin requested but transfer_engine library not found')
        endif
    elif not get_option('disable_mooncake_backend') and libtransfer_engine.found()
        subdir('mooncake')
    endif
endif

if enabled_plugins.get('UCCL')
    libuccl_p2p = cc.find_library('uccl_p2p', required: false)
    if libuccl_p2p.found() and cc.links('''
        #include <uccl_engine.h>
        int main() { return uccl_engine_xfer_poll(nullptr, 0); }
    ''', dependencies: libuccl_p2p, name: 'UCCL transfer polling')
        subdir('uccl')
    elif is_explicit_enable or 'UCCL' in static_plugins
        error('UCCL requires uccl_engine.h and libuccl_p2p with uccl_engine_xfer_poll')
    elif libuccl_p2p.found()
        message('Skipping UCCL: uccl_engine_xfer_poll is unavailable')
    endif
endif

hf3fs_lib_path = '/usr/lib/'
hf3fs_lib_file = 'hf3fs_api_shared'
hf3fs_lib_found = cc.find_library(hf3fs_lib_file, dirs: [hf3fs_lib_path], required: false)
if enabled_plugins.get('HF3FS')
    if not hf3fs_lib_found.found() and is_explicit_enable
        error('HF3FS plugin requested but hf3fs_api_shared library not found')
    elif hf3fs_lib_found.found()
        subdir('hf3fs')
    endif
endif

if enabled_plugins.get('INFINIA')
    # Leave the Library and Header files check inside the subdir
    subdir('infinia')
endif

gusli_lib_file = 'gusli_clnt'
gusli_lib_found = cc.find_library(gusli_lib_file, required: false)
if enabled_plugins.get('GUSLI')
    if not gusli_lib_found.found() and is_explicit_enable
        error('GUSLI plugin requested but gusli_clnt library not found')
    elif gusli_lib_found.found()
        subdir('gusli')
    endif
endif

if enabled_plugins.get('GPUNETIO')
    if (not cuda_dep.found() or not doca_gpunetio_dep.found()) and is_explicit_enable
        if not cuda_dep.found()
            error('GPUNETIO plugin requested but CUDA dependency not found')
        else
            error('GPUNETIO plugin requested but doca-gpunetio >= 3.5 not found')
        endif
    elif cuda_dep.found() and doca_gpunetio_dep.found()
        subdir('gpunetio')
    endif
endif

if enabled_plugins.get('DOCA_MEMOS')
    # Always entered so doca_memos_backend_sources is defined for the unit
    # tests; the plugin meson.build short-circuits internally when the DOCA
    # dependencies are missing.
    subdir('doca_memos')
endif

if 'TCPXO' in static_plugins and not enabled_plugins.get('TCPXO')
    error('TCPXO listed in static_plugins must also be enabled')
endif

if enabled_plugins.get('TCPXO')
    if host_machine.cpu_family() != 'x86_64'
        if is_explicit_enable or ('TCPXO' in static_plugins)
            error('TCPXO plugin is only supported on x86_64')
        endif
        message('Skipping TCPXO plugin on non-x86_64 host (' + host_machine.cpu_family() + ')')
    else
        tcpxo_cuda_ok = cuda_dep.found() or not get_option('enable_gpudirect_tcpxo_hw')
        if not tcpxo_cuda_ok and (is_explicit_enable or ('TCPXO' in static_plugins))
            error('TCPXO plugin requested but CUDA dependency not found')
        elif tcpxo_cuda_ok
            subdir('gpudirect_tcpxo')
        endif
    endif
endif

subdir('telemetry')

if nixl_trace_enabled
    subdir('tracing')
endif
