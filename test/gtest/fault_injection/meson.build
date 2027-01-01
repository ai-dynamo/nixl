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

fault_config_test = executable('fault_config_test',
    'fault_config_test.cpp',
    'rule_evaluator_test.cpp',
    'table_scope_test.cpp',
    dependencies: [nixl_fault_config_dep, dependency('gtest', version: '>=1.11.0', main: true)])

test('fault_config', fault_config_test,
     env: sanitizer_env, suite: ['resiliency', 'sanitizer'])
