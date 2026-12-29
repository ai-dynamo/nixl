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

if nvshmem_available
  nvshmem_worker_sources = [
    'nvshmem_worker.cpp',
    'nvshmem_worker.h',
  ]

nvshmem_worker_lib = static_library('nvshmemWorker',
  nvshmem_worker_sources,
  include_directories: inc_dir,
  dependencies: [cuda_dep, nvshmem_lib, absl_log_dep, tomlplusplus_dep],
  install: true,
)
endif