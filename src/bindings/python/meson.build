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

# pybind11 2.12 makes lazy NumPy C API initialization safe when
# multiple Python threads construct NIXL descriptors concurrently.
pybind_dep = dependency('pybind11', version: '>=2.12.0')

nixl_dep = declare_dependency(link_with: nixl_lib, include_directories: nixl_inc_dirs)

py = import('python').find_installation('python3', pure: false)

py.extension_module('_bindings',
           'nixl_bindings.cpp',
           subdir: (cuda_wheel_dir),
           dependencies: [nixl_dep, serdes_interface, pybind_dep],
           include_directories: [nixl_inc_dirs, nixl_device_inc_dirs, utils_inc_dirs],
           install: true)

py.extension_module('_utils',
           'nixl_utils.cpp',
           subdir: (cuda_wheel_dir),
           dependencies: [pybind_dep],
           install: true)

subdir('nixl-meta')
