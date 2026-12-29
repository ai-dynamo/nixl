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

tomlplusplus_dep = dependency('tomlplusplus', required: true, default_options: ['build_lib=false', 'compile_library=false'])

nixl_common_inc = include_directories('.')

nixl_common_deps = [
    thread_dep,
    absl_log_dep,
    absl_log_initialize_dep,
    absl_flat_hash_map_dep,
    absl_strings_dep,
    absl_status_dep,
    absl_statusor_dep,
    absl_synchronization_dep,
    tomlplusplus_dep,
    dependency('asio', version: '>=1.38.2', required: true, fallback: ['asio']),
    thread_dep,
]

# Get git commit hash
git_hash = run_command('git', 'rev-parse', '--short=8', 'HEAD', check: false, capture: true)
git_commit = git_hash.returncode() == 0 ? git_hash.stdout().strip() : 'unknown'

# Define a shared library for common utilities
nixl_common_lib = shared_library('nixl_common',
    'hw_info.cpp',
    'nixl_log.cpp',
    'nixl_log_file_sink.cpp',
    'uuid_v4.cpp',
    'configuration.cpp',
    'nixl_duration.cpp',
    dependencies: nixl_common_deps,
    include_directories: [nixl_common_inc, nixl_inc_dirs],
    cpp_args: [
        '-DNIXL_VERSION="' + meson.project_version() + '"',
        '-DNIXL_GIT_HASH="' + git_commit + '"'
    ],
    install: true,
    # Finds the bundled libnixl_absl.so when loaded on its own, e.g. via LD_PRELOAD.
    install_rpath: absl_use_subproject ? '$ORIGIN' : '',
)

# Make the library and includes available to other parts of the build
nixl_common_dep = declare_dependency(
    include_directories: nixl_common_inc,
    link_with: nixl_common_lib,
    dependencies: nixl_common_deps
)
