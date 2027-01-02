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

hf3fs_kv_test = executable('hf3fs_kv_test',
    sources: ['../main.cpp', 'hf3fs_kv.cpp'],
    include_directories: [nixl_inc_dirs, utils_inc_dirs, '../../../../src/plugins/hf3fs_kv'],
    dependencies: [hf3fs_kv_backend_interface, nixl_dep, gtest_dep],
)
test('hf3fs_kv', hf3fs_kv_test, env: sanitizer_env, suite: 'sanitizer')
