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

#ifndef NIXL_SRC_PLUGINS_KVTC_KVTC_GPU_CODEC_H
#define NIXL_SRC_PLUGINS_KVTC_KVTC_GPU_CODEC_H

#include "kvtc_codec.h"

#include <memory>
#include <mutex>
#include <type_traits>

#include <cuda_runtime.h>
#include <kvtc_opt.h>

class kvtcGpuCodec final : public kvtcCodec {
public:
    explicit kvtcGpuCodec(const nixl_b_params_t &params);
    ~kvtcGpuCodec() override;

    static nixl_b_params_t
    pluginParams();

    nixl_mem_t
    memoryType() const noexcept override {
        return VRAM_SEG;
    }

    uint64_t
    deviceId() const noexcept override {
        return static_cast<uint64_t>(device_);
    }

    const nixl::kvtc::layoutGeometry &
    geometry() const noexcept override {
        return geometry_;
    }

    size_t
    bufferAlignment() const noexcept override {
        return sizeof(uint16_t);
    }

    bool
    validateMemory(const nixlBlobDesc &mem, nixl_mem_t type) const noexcept override;

    nixl_b_params_t
    runtimeParams() const override;

    std::unique_ptr<kvtcCodecRequest>
    prepare(bool compress, std::vector<kvtcChunk> chunks) const override;

private:
    class request;

    struct streamDeleter {
        void
        operator()(cudaStream_t stream) const noexcept;
    };

    struct configDeleter {
        void
        operator()(kvtc_config_t *config) const noexcept;
    };

    struct cublasDeleter {
        void
        operator()(kvtc_cublas_t *handle) const noexcept;
    };

    struct workspaceDeleter {
        void
        operator()(void *ptr) const noexcept;
    };

    using owned_stream_t = std::unique_ptr<std::remove_pointer_t<cudaStream_t>, streamDeleter>;
    using config_ptr = std::unique_ptr<kvtc_config_t, configDeleter>;

    // Compares the header in every slot that should have one with the expected header, before
    // a decode is launched. NIXL_ERR_MISMATCH on any difference. The slot's bytes must be
    // complete when the decode is posted: this read does not wait for work queued on stream_.
    nixl_status_t
    checkHeaders(const std::vector<kvtcChunk> &chunks) const;

    nixl_status_t
    launch(bool compress, const std::vector<kvtcChunk> &chunks, cudaEvent_t done) const;

    int
    enqueue(bool compress, const kvtcChunk &chunk) const;

    int device_ = 0;
    cudaStream_t stream_ = nullptr;
    nixl::kvtc::layoutGeometry geometry_;
    size_t compressedBytes_ = 0;
    owned_stream_t ownedStream_;
    owned_stream_t headerStream_; // reads decode headers without queueing behind stream_
    config_ptr keyConfig_;
    config_ptr valueConfig_;
    std::unique_ptr<void, workspaceDeleter> workspace_; // bounce buffer for kvtc
    std::unique_ptr<void, workspaceDeleter> scratch_; // encode input copy, one plane
    std::unique_ptr<kvtc_cublas_t, cublasDeleter> cublas_;
    mutable std::mutex launchMutex_;
};

#endif
