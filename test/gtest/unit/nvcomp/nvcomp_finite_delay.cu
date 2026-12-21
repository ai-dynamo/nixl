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

#include <cuda_runtime.h>

namespace nixl::nvcomp::test {
namespace {

    __device__ unsigned long long
    timerNs() {
        unsigned long long ns;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
        return ns;
    }

    // A one-lane finite kernel with no dependency on host or GPU progress elsewhere.
    __global__ void
    busyFor(unsigned long long ns) {
        const auto start = timerNs();
        while (timerNs() - start < ns) {}
    }

} // namespace

cudaError_t
enqueueDelay(cudaStream_t stream, unsigned int ms) {
    busyFor<<<1, 1, 0, stream>>>(static_cast<unsigned long long>(ms) * 1000000ULL);
    return cudaGetLastError();
}

} // namespace nixl::nvcomp::test
