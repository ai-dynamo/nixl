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

    size_t
    decodedBlockBytes() const noexcept override {
        return decodedBytes_;
    }

    size_t
    compressedBlockBytes() const noexcept override {
        return compressedBytes_;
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
    prepare(bool compress, uint32_t offset, std::vector<kvtcBufferPair> blocks) const override;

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

    nixl_status_t
    launch(bool compress,
           uint32_t offset,
           const std::vector<kvtcBufferPair> &blocks,
           cudaEvent_t done) const;

    int device_ = 0;
    cudaStream_t stream_ = nullptr;
    size_t blockSize_ = 0;
    size_t decodedBytes_ = 0;
    size_t compressedBytes_ = 0;
    size_t keyCompressedBytes_ = 0;
    size_t decodedHalfBytes_ = 0;
    owned_stream_t ownedStream_;
    config_ptr keyConfig_;
    config_ptr valueConfig_;
    std::unique_ptr<void, workspaceDeleter> workspace_;
    std::unique_ptr<kvtc_cublas_t, cublasDeleter> cublas_;
    mutable std::mutex launchMutex_;
};

#endif
