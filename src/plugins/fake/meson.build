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
        error('FAKE plugin requested but CUDA dependency not found')
    endif
    subdir_done()
endif

fake_backend_lib = shared_library('FAKE',
    ['fake_plugin.cpp', 'fake_backend.cpp'],
    include_directories: [nixl_inc_dirs, utils_inc_dirs],
    dependencies: [nixl_infra, cuda_dep, nixl_common_dep],
    name_prefix: 'libplugin_',
    install: true,
    install_dir: plugin_install_dir,
    install_rpath: '$ORIGIN/..',
)
if get_option('buildtype') == 'debug'
    run_command('sh', '-c',
        'printf "%s\\n" "$1" >> "$2"', 'nixl-fake-pluginlist',
        'FAKE=' + fake_backend_lib.full_path(),
        plugin_build_dir / 'pluginlist',
        check: true,
    )
endif
