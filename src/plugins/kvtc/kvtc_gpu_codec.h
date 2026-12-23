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

#include "codec_storage.h"
#include "kvtc_codec.h"
#include "kvtc_permute.h"

#include <array>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <type_traits>

#include <cuda_runtime.h>
#include <kvtc_opt.h>

class kvtcGpuCodec final : public kvtcCodec {
public:
    enum class decompressionMemory { VRAM, DRAM };

    explicit kvtcGpuCodec(const nixl_b_params_t &params, decompressionMemory memory);
    ~kvtcGpuCodec() override;

    static nixl_b_params_t
    pluginParams();

    nixl_mem_t
    memoryType() const noexcept override {
        return VRAM_SEG;
    }

    const nixl::kvtc::layoutGeometry &
    geometry() const noexcept override {
        return geometry_;
    }

    size_t
    bufferAlignment() const noexcept override {
        return sizeof(uint16_t);
    }

    nixl_b_params_t
    runtimeParams() const override;

    std::unique_ptr<nixl::detail::StorageWriteSession>
    openStorageWrite(size_t io_alignment, nixl::detail::StorageRegistrar registrar) const;

    std::unique_ptr<kvtcCodecRequest>
    prepare(bool compress, nixl_mem_t memory_type, std::vector<kvtcChunk> chunks) const override;

private:
    class request;

    bool
    validateMemoryType(const nixlBlobDesc &mem, nixl_mem_t type) const noexcept override;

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
           const std::vector<kvtcChunk> &chunks,
           bool host_bounce,
           cudaEvent_t done) const;

    int
    enqueue(bool compress, const kvtcChunk &chunk) const;

    bool
    batchEligible(const std::vector<kvtcChunk> &chunks) const noexcept;

    int
    enqueueBatch(const std::vector<kvtcChunk> &chunks, bool alias) const;

    // No value means that this run does not fit; nothing has been submitted yet.
    std::optional<int>
    enqueueDecodeRun(std::span<const kvtcChunk *const> chunks, bool alias) const;

    const kvtc_config_t *
    segmentConfig(const nixl::kvtc::segment &segment) const noexcept;

    int
    enqueueHostDecompress(const kvtcChunk &chunk) const;

    int
    decodeSegment(bool compress,
                  const nixl::kvtc::segment &segment,
                  const std::byte *packed_base,
                  std::byte *plain) const;

    cudaError_t
    copyLayers(bool gather,
               const kvtcChunk &chunk,
               const nixl::kvtc::segment &segment,
               std::byte *rows) const;

    size_t
    plainBytes(const kvtcChunk &chunk) const;

    int device_ = 0;
    int smCount_ = 0; // sizes the permute grid; queried once here, not per launch
    cudaStream_t stream_ = nullptr;
    nixl::kvtc::layoutGeometry geometry_;
    owned_stream_t ownedStream_;
    config_ptr keyConfig_;
    config_ptr valueConfig_;
    config_ptr keyNoSinkConfig_;
    config_ptr valueNoSinkConfig_;
    std::unique_ptr<void, workspaceDeleter> workspace_; // bounce buffer for kvtc
    std::unique_ptr<void, workspaceDeleter> layerRows_; // token-major rows of a layer-major segment
    size_t decodeBatchSize_ = 8;
    std::unique_ptr<void, workspaceDeleter> batchPacked_;
    mutable std::unique_ptr<void, workspaceDeleter> nonAliasBounce_;
    std::unique_ptr<void, workspaceDeleter> batchPlain_;
    std::unique_ptr<void, workspaceDeleter> batchOffsets_;
    size_t batchPackedStride_ = 0;
    size_t nonAliasBounceBytes_ = 0;
    size_t batchPlainBytes_ = 0;
    // Host decompression: H2D copy, decode and D2H copy of consecutive chunks overlap by
    // rotating between two staging slots.
    struct hostSlot {
        std::unique_ptr<void, workspaceDeleter> packed;
        std::unique_ptr<void, workspaceDeleter> plain;
        cudaEvent_t h2dDone = nullptr;
        cudaEvent_t computeDone = nullptr;
        cudaEvent_t d2hDone = nullptr;
    };

    size_t packedBounceBytes_ = 0;
    size_t plainStageBytes_ = 0;
    owned_stream_t h2dStream_;
    owned_stream_t d2hStream_;
    mutable std::array<hostSlot, 2> slots_;
    mutable size_t nextSlot_ = 0;
    std::unique_ptr<kvtc_cublas_t, cublasDeleter> cublas_;
    mutable std::mutex launchMutex_;

};

#endif
