# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Compile the plugin against the fake usrbio API in the test, so no 3FS cluster is needed.
hf3fs_short_read_test = executable(
    'hf3fs_short_read_test',
    sources: [
        '../main.cpp',
        'hf3fs_short_read.cpp',
        '../../../../src/plugins/hf3fs/hf3fs_backend.cpp',
        '../../../../src/plugins/hf3fs/hf3fs_utils.cpp',
    ],
    include_directories: [
        nixl_inc_dirs,
        utils_inc_dirs,
        '../../../../src/plugins/hf3fs',
        include_directories('/usr/include/hf3fs'),
    ],
    dependencies: [nixl_infra, nixl_common_dep, file_utils_interface, gtest_dep],
)

test('hf3fs_short_read', hf3fs_short_read_test, env: sanitizer_env, suite: 'sanitizer')
