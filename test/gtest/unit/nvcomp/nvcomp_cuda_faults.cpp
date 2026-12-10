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

#include "nvcomp_cuda_faults.h"

#include <utility>
#include <cuda_runtime.h>

namespace nixl::nvcomp::test {
thread_local cudaFaults cuda_faults;
} // namespace nixl::nvcomp::test

using nixl::nvcomp::test::cuda_faults;

extern "C" cudaError_t
__real_cudaGetDevice(int *device);

extern "C" cudaError_t
__wrap_cudaGetDevice(int *device) {
    const auto status = cuda_faults.deviceSelection;
    return status == cudaSuccess ? __real_cudaGetDevice(device) : status;
}

extern "C" cudaError_t
__real_cudaEventRecord(cudaEvent_t event, cudaStream_t stream);
extern "C" cudaError_t
__real_cudaEventQuery(cudaEvent_t event);
extern "C" cudaError_t
__real_cudaStreamQuery(cudaStream_t stream);
extern "C" cudaError_t
__real_cudaEventSynchronize(cudaEvent_t event);
extern "C" cudaError_t
__real_cudaStreamSynchronize(cudaStream_t stream);

extern "C" cudaError_t
__wrap_cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    return std::exchange(cuda_faults.eventRecord, false) ? cudaErrorInvalidValue :
                                                           __real_cudaEventRecord(event, stream);
}

extern "C" cudaError_t
__wrap_cudaEventQuery(cudaEvent_t event) {
    const auto status = std::exchange(cuda_faults.eventQuery, cudaSuccess);
    return status == cudaSuccess ? __real_cudaEventQuery(event) : status;
}

extern "C" cudaError_t
__wrap_cudaStreamQuery(cudaStream_t stream) {
    const auto status = std::exchange(cuda_faults.streamQuery, cudaSuccess);
    return status == cudaSuccess ? __real_cudaStreamQuery(stream) : status;
}

extern "C" cudaError_t
__wrap_cudaEventSynchronize(cudaEvent_t event) {
    if (auto *entered = std::exchange(cuda_faults.eventSyncEntered, nullptr)) {
        entered->set_value();
    }
    return std::exchange(cuda_faults.eventSync, false) ? cudaErrorInvalidValue :
                                                         __real_cudaEventSynchronize(event);
}

extern "C" cudaError_t
__wrap_cudaStreamSynchronize(cudaStream_t stream) {
    ++cuda_faults.streamSyncCalls;
    return std::exchange(cuda_faults.streamSync, false) ? cudaErrorIllegalAddress :
                                                          __real_cudaStreamSynchronize(stream);
}
