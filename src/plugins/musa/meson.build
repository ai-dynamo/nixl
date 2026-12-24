# SPDX-FileCopyrightText: Copyright (c) 2025-2026 MTHREADS CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
if not cpp.has_header_symbol('ucs/memory/memory_type.h', 'UCS_MEMORY_TYPE_MUSA',
                             dependencies: ucx_dep)
    if is_explicit_enable
        error('MUSA_UCX requires UCX headers with UCS_MEMORY_TYPE_MUSA')
    endif
    message('Skipping MUSA_UCX: UCX headers lack UCS_MEMORY_TYPE_MUSA')
    subdir_done()
endif

musa_runtime_rpath = musa_libdir
if get_option('ucx_path') != ''
    musa_runtime_rpath += ':' + (get_option('ucx_path') / 'lib')
endif
musa_backend_lib = shared_library('MUSA_UCX',
    ['musa_plugin.cpp', 'musa_engine.cpp', 'musa_policy.cpp', 'musa_runtime.cpp'],
    dependencies: [ucx_impl_interface, musa_dep],
    include_directories: [nixl_inc_dirs, utils_inc_dirs],
    name_prefix: 'libplugin_',
    install: true,
    install_dir: plugin_install_dir,
    build_rpath: musa_runtime_rpath,
    install_rpath: '$ORIGIN/..:' + musa_runtime_rpath)

if get_option('buildtype') == 'debug'
    run_command('sh', '-c',
        'echo "MUSA_UCX=' + musa_backend_lib.full_path() + '" >> ' + plugin_build_dir + '/pluginlist',
        check: true)
endif
