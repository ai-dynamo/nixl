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

#ifndef NIXL_TEST_GTEST_UNIT_NVCOMP_NVCOMP_STREAM_GATE_H
#define NIXL_TEST_GTEST_UNIT_NVCOMP_NVCOMP_STREAM_GATE_H

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <cuda_runtime.h>

namespace nixl::nvcomp::test {

// CUDA invokes the callback on another thread. Its timeout releases the stream
// even if a call under test accidentally waits for GPU progress.
class streamGate {
public:
    explicit streamGate(cudaStream_t stream) : stream_(stream) {}

    ~streamGate() {
        open();
        if (enqueued_) {
            cudaStreamSynchronize(stream_);
        }
    }

    streamGate(const streamGate &) = delete;
    streamGate &
    operator=(const streamGate &) = delete;

    cudaError_t
    enqueue() {
        const auto status = cudaLaunchHostFunc(stream_, wait, this);
        enqueued_ = status == cudaSuccess;
        return status;
    }

    bool
    closed() const {
        const std::lock_guard lock(mutex_);
        return !open_;
    }

    void
    open() {
        const std::lock_guard lock(mutex_);
        open_ = true;
        condition_.notify_all();
    }

private:
    static void CUDART_CB
    wait(void *data) {
        auto &gate = *static_cast<streamGate *>(data);
        std::unique_lock lock(gate.mutex_);
        gate.condition_.wait_for(lock, std::chrono::seconds(10), [&] { return gate.open_; });
        gate.open_ = true;
    }

    cudaStream_t stream_;
    mutable std::mutex mutex_;
    std::condition_variable condition_;
    bool open_ = false;
    bool enqueued_ = false;
};

} // namespace nixl::nvcomp::test

#endif
