/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef NIXL_TEST_GTEST_UNIT_NVCOMP_CUDA_FAULTS_H
#define NIXL_TEST_GTEST_UNIT_NVCOMP_CUDA_FAULTS_H

#include <cstddef>
#include <future>
#include <cuda_runtime.h>

namespace nixl::nvcomp::test {

struct cudaFaults {
    bool eventRecord = false;
    cudaError_t eventQuery = cudaSuccess;
    cudaError_t streamQuery = cudaSuccess;
    bool eventSync = false;
    std::promise<void> *eventSyncEntered = nullptr;
    bool streamSync = false;
    cudaError_t deviceSelection = cudaSuccess;
    size_t streamSyncCalls = 0;
};

extern thread_local cudaFaults cuda_faults;

} // namespace nixl::nvcomp::test

#endif
