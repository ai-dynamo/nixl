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
#ifndef NIXL_RUNTIME_OPS_SRC_UTILS_COPY_REQUEST_H
#define NIXL_RUNTIME_OPS_SRC_UTILS_COPY_REQUEST_H

#include "common/nixl_log.h"
#include "nixl_descriptors.h"

#include <cuda_runtime_api.h>
#include <cstring>

namespace nixlOperations {

class deviceScope {
public:
    explicit deviceScope(uint64_t device) {
        status = cudaGetDevice(&previous_);
        if (status == cudaSuccess && previous_ != static_cast<int>(device)) {
            status = cudaSetDevice(static_cast<int>(device));
            changed_ = status == cudaSuccess;
        }
    }

    ~deviceScope() {
        if (changed_) {
            cudaSetDevice(previous_);
        }
    }

    cudaError_t status = cudaSuccess;

private:
    int previous_ = 0;
    bool changed_ = false;
};

class copyRequest {
public:
    copyRequest() = default;
    copyRequest(const copyRequest &) = delete;
    copyRequest &
    operator=(const copyRequest &) = delete;

    ~copyRequest() {
        if (event_) {
            const deviceScope scope(device_);
            if (pending_ && cudaEventSynchronize(event_) != cudaSuccess) {
                fenceStream(scope.status);
            }
            cudaEventDestroy(event_);
        }
    }

    nixl_status_t
    start(nixl_mem_t mem,
          const nixlBasicDesc &source,
          const nixlBasicDesc &slot,
          cudaStream_t &stream) {
        auto *dst = reinterpret_cast<void *>(slot.addr);
        const auto *src = reinterpret_cast<const void *>(source.addr);
        if (mem == DRAM_SEG) {
            std::memcpy(dst, src, source.len);
            return NIXL_SUCCESS;
        }
        device_ = slot.devId;
        const deviceScope scope(device_);
        if (scope.status != cudaSuccess ||
            (!stream && cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) ||
            cudaEventCreateWithFlags(&event_, cudaEventDisableTiming) != cudaSuccess ||
            cudaMemcpyAsync(dst, src, source.len, cudaMemcpyDeviceToDevice, stream) !=
                cudaSuccess) {
            return NIXL_ERR_BACKEND;
        }
        stream_ = stream;
        pending_ = true;
        const auto recorded = cudaEventRecord(event_, stream_);
        if (recorded != cudaSuccess) {
            NIXL_ERROR << "Record operations copy completion: " << cudaGetErrorString(recorded);
            fenceStream(scope.status);
            return NIXL_ERR_BACKEND;
        }
        return NIXL_IN_PROG;
    }

    nixl_status_t
    poll() {
        const auto status = cudaEventQuery(event_);
        if (status == cudaErrorNotReady) {
            return NIXL_IN_PROG;
        }
        if (status != cudaSuccess) {
            NIXL_ERROR << "Query operations copy completion: " << cudaGetErrorString(status);
            const deviceScope scope(device_);
            fenceStream(scope.status);
            return NIXL_ERR_BACKEND;
        }
        pending_ = false;
        return NIXL_SUCCESS;
    }

private:
    void
    fenceStream(cudaError_t device_status) {
        const auto status =
            device_status == cudaSuccess ? cudaStreamSynchronize(stream_) : device_status;
        if (status != cudaSuccess) {
            NIXL_FATAL << "Cannot fence an operations copy on CUDA device " << device_ << ": "
                       << cudaGetErrorString(status);
        }
        pending_ = false;
    }

    uint64_t device_ = 0;
    cudaEvent_t event_ = nullptr;
    cudaStream_t stream_ = nullptr;
    bool pending_ = false;
};

} // namespace nixlOperations

#endif
