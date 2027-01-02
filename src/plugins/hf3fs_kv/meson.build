# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

hf3fs_kv_sdk_path = get_option('hf3fs_kv_path')
hf3fs_kv_sdk_required = is_explicit_enable or 'HF3FS_KV' in static_plugins or hf3fs_kv_sdk_path != ''
hf3fs_kv_sdk_dirs = []
hf3fs_kv_sdk_args = []
if hf3fs_kv_sdk_path != ''
    hf3fs_kv_sdk_dirs = [hf3fs_kv_sdk_path / 'lib']
    hf3fs_kv_sdk_args = ['-I' + (hf3fs_kv_sdk_path / 'include')]
endif
hf3fs_kv_sdk = cpp.find_library('hf3fs_kvcache', dirs: hf3fs_kv_sdk_dirs, required: hf3fs_kv_sdk_required)
if not hf3fs_kv_sdk.found() or not cpp.check_header('KvCacheLib.h', args: hf3fs_kv_sdk_args, required: hf3fs_kv_sdk_required)
    subdir_done()
endif

hf3fs_kv_deps = [
    nixl_infra, nixl_common_dep, taskflow_proj, thread_dep,
    declare_dependency(dependencies: hf3fs_kv_sdk, compile_args: hf3fs_kv_sdk_args),
]
hf3fs_kv_sources = files('hf3fs_kv_backend.cpp', 'hf3fs_kv_plugin.cpp')
if 'HF3FS_KV' in static_plugins
    hf3fs_kv_lib = static_library('HF3FS_KV', hf3fs_kv_sources,
        dependencies: hf3fs_kv_deps,
        include_directories: [nixl_inc_dirs, utils_inc_dirs],
        name_prefix: 'libplugin_')
else
    hf3fs_kv_lib = shared_library('HF3FS_KV', hf3fs_kv_sources,
        dependencies: hf3fs_kv_deps,
        include_directories: [nixl_inc_dirs, utils_inc_dirs],
        name_prefix: 'libplugin_',
        install: true,
        install_dir: plugin_install_dir,
        install_rpath: '$ORIGIN/..')
    if get_option('buildtype') == 'debug'
        run_command('sh', '-c',
            'echo "HF3FS_KV=' + hf3fs_kv_lib.full_path() + '" >> ' + plugin_build_dir + '/pluginlist',
            check: true)
    endif
endif

hf3fs_kv_backend_interface = declare_dependency(
    link_with: hf3fs_kv_lib,
    dependencies: hf3fs_kv_deps,
)
