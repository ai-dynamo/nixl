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

# Add dependency on the common utility library which brings in logging deps

nixl_lib_deps = [nixl_infra, serdes_interface, dl_dep, nixl_common_dep, thread_dep]

if etcd_dep.found()
    nixl_lib_deps += [ etcd_dep ]
endif

if 'LIBFABRIC' in static_plugins
    nixl_lib_deps += [ libfabric_backend_interface, cuda_dep ]
endif

if 'UCX' in static_plugins
    nixl_lib_deps += [ ucx_backend_interface, cuda_dep ]
endif

if 'POSIX' in static_plugins
    nixl_lib_deps += [ posix_backend_interface ]
endif

if is_variable('infinia_backend_interface') and 'INFINIA' in static_plugins
    nixl_lib_deps += [ infinia_backend_interface ]
endif

if 'OBJ' in static_plugins
    nixl_lib_deps += [ obj_backend_interface ]
endif

if 'REDIS' in static_plugins
    nixl_lib_deps += [ redis_backend_interface ]
endif

if is_variable('doca_memos_backend_interface') and 'DOCA_MEMOS' in static_plugins
    nixl_lib_deps += [ doca_memos_backend_interface ]
endif

if 'WQS' in static_plugins
    nixl_lib_deps += [ wqs_backend_interface ]
endif

if 'DAOS' in static_plugins
    nixl_lib_deps += [ daos_backend_interface ]
endif

disable_gds_backend = get_option('disable_gds_backend')
if not disable_gds_backend and 'GDS' in static_plugins
    nixl_lib_deps += [ gds_backend_interface, cuda_dep ]
endif

if 'GDS_MT' in static_plugins
    nixl_lib_deps += [ gds_mt_backend_interface, taskflow_proj, cuda_dep ]
endif

# AIS mirrors GDS. The interface only exists once rocm_ais/meson.build has
# resolved HIP, hipFile and Taskflow; without all three it returns early via
# subdir_done(), so guard on the variable rather than assuming it is defined.
disable_rocm_ais_backend = get_option('disable_rocm_ais_backend')
if not disable_rocm_ais_backend and 'AIS' in static_plugins
    if not is_variable('ais_backend_interface')
        error('AIS requested in static_plugins but the AIS plugin was not built; ' +
              'set -Drocm_path=<prefix> to a ROCm install providing hipFile.')
    endif
    nixl_lib_deps += [ ais_backend_interface, taskflow_proj, rocm_dep ]
endif

cc = meson.get_compiler('cpp')
libtransfer_engine = cc.find_library('transfer_engine', required: false)
disable_mooncake_backend = get_option('disable_mooncake_backend')
if libtransfer_engine.found() and not disable_mooncake_backend and 'MOONCAKE' in static_plugins
    nixl_lib_deps += [ mooncake_backend_interface ]
endif

if 'TCPXO' in static_plugins and is_variable('tcpxo_backend_interface')
    nixl_lib_deps += [ tcpxo_backend_interface ]
endif

nixl_lib_sources = [
    'nixl_agent.cpp',
    'notif_dispatcher.cpp',
    'nixl_enum_strings.cpp',
    'nixl_md_manager.cpp',
    'nixl_metadata_worker.cpp',
    'nixl_monitor.cpp',
    'nixl_p2p_metadata_backend.cpp',
    'nixl_etcd_metadata_backend.cpp',
    'nixl_tcpstore_metadata_backend.cpp',
    'nixl_tcpstore_client_async.cpp',
    'nixl_plugin_manager.cpp',
    'telemetry/telemetry.cpp',
    'telemetry/telemetry_staging_queue.cpp',
    'telemetry/buffer_exporter.cpp',
    'telemetry/buffer_plugin.cpp',
    'telemetry/nop_plugin.cpp',
]

# Tracing (nixl::trace), only with with_trace. The agent's glue is compiled into
# libnixl; the tracing core and each backend ship as separate .so plugins under
# src/plugins/tracing, loaded on demand by nixlPluginManager.
if nixl_trace_enabled
    nixl_lib_sources += [
        'tracing/core/backend_trace_sinks.cpp',
        'tracing/core/trace_plugin_loader.cpp',
        'tracing/core/tracing.cpp',
    ]
else
    nixl_lib_sources += ['tracing/core/compiled_out.cpp']
endif

nixl_install_rpath = join_paths(get_option('prefix'), get_option('libdir'))
if get_option('build_python_wheel')
    # Wheel support libraries sit beside libnixl. An absolute prefix can make
    # auditwheel pick up libraries from an older NIXL install on the build host.
    nixl_install_rpath = '$ORIGIN'
endif

nixl_lib = library('nixl',
                   nixl_lib_sources,
                   include_directories: [ nixl_inc_dirs, utils_inc_dirs, include_directories('tracing') ],
                   link_args: ['-lstdc++fs',
                               '-Wl,--version-script=' + meson.current_source_dir() / 'libnixl.map'],
                   link_depends: 'libnixl.map',
                   dependencies: nixl_lib_deps,
                   install: true,
                   install_rpath: nixl_install_rpath)

nixl_dep = declare_dependency(link_with: nixl_lib, include_directories: nixl_inc_dirs)
