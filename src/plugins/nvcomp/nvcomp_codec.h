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

#ifndef NIXL_SRC_PLUGINS_NVCOMP_NVCOMP_CODEC_H
#define NIXL_SRC_PLUGINS_NVCOMP_NVCOMP_CODEC_H

#include <array>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <vector>
#include <cuda_runtime_api.h>
#include <nvcomp/ans.h>
#include "nixl_types.h"
#include "nvcomp_kernels.cuh"

namespace nixl::nvcomp {

struct dataTypeInfo {
    nvcompType_t type;
    std::string_view name;
    size_t elementBytes;
};

inline constexpr std::array data_types{
    dataTypeInfo{NVCOMP_TYPE_CHAR, "CHAR", 1},
    dataTypeInfo{NVCOMP_TYPE_UCHAR, "UCHAR", 1},
    dataTypeInfo{NVCOMP_TYPE_FLOAT16, "FLOAT16", 2},
    dataTypeInfo{NVCOMP_TYPE_FLOAT8_E4M3, "FLOAT8_E4M3", 1},
    dataTypeInfo{NVCOMP_TYPE_FLOAT32, "FLOAT32", 4},
};

struct ansRequirements {
    size_t alignment;
    size_t granularity;
};

// Tracks the fence for one submitted stage, including a partial submission.
class completionFence {
public:
    void
    record(cudaEvent_t event, cudaStream_t stream, bool submitted);
    nixl_status_t
    poll(cudaStream_t stream, int device);
    void
    drain(cudaStream_t stream, int device, const char *operation) const;

private:
    cudaEvent_t event_ = nullptr;
    bool failed_ = false;
};

class codec;

class encodeRequest {
public:
    ~encodeRequest();

    encodeRequest(const encodeRequest &) = delete;
    encodeRequest &
    operator=(const encodeRequest &) = delete;

    nixl_status_t
    post();
    nixl_status_t
    poll();
    size_t
    encodedBytes() const;

    nixl_status_t
    status() const {
        return status_;
    }

private:
    friend class codec;

    enum class state_t {
        FIRST,
        TAIL_COMPRESS,
        TAIL_COPY,
    };

    encodeRequest(codec &codec,
                  const std::byte *src,
                  size_t plain_bytes,
                  std::byte *dst,
                  size_t capacity,
                  size_t layout_index);

    nixl_status_t
    enqueue(state_t next, size_t src_offset, size_t plain_bytes, size_t dst_offset);
    nixl_status_t
    finish(nixl_status_t status);

    codec &codec_;
    const std::byte *src_;
    size_t plainBytes_;
    std::byte *dst_;
    size_t capacity_;
    size_t layoutIndex_;
    uint64_t *payloadBytes_ = nullptr;
    cudaEvent_t ready_ = nullptr;
    state_t state_ = state_t::FIRST;
    completionFence completion_;
    nixl_status_t status_ = NIXL_ERR_NOT_ALLOWED;
    size_t firstBytes_ = 0;
    size_t tailOffset_ = 0;
    size_t encodedBytes_ = 0;
};

struct decodePair {
    const std::byte *source;
    std::byte *destination;
    size_t bytes;
};

class decodeRequest {
public:
    ~decodeRequest();

    decodeRequest(const decodeRequest &) = delete;
    decodeRequest &
    operator=(const decodeRequest &) = delete;

    nixl_status_t
    post();
    nixl_status_t
    poll();
    nixl_status_t
    pairStatus(size_t index) const;

private:
    friend class codec;

    enum class stage_t {
        HEADER,
        TABLES,
        OUTPUT,
    };

    struct pairState {
        decodePair buffers;
        cudaEvent_t event = nullptr;
        std::optional<size_t> word;
        size_t sourceOffset = 0;
        size_t destOffset = 0;
        phaseHeader header{};
        stage_t pending = stage_t::HEADER;
        completionFence completion;
        nixl_status_t result = NIXL_ERR_NOT_ALLOWED;
    };

    decodeRequest(codec &owner, std::span<const decodePair> pairs);

    void
    startPending();
    void
    readHeader(pairState &pair);
    void
    record(pairState &pair, stage_t next, bool queued);
    void
    advance(pairState &pair);
    void
    processHeader(pairState &pair);
    void
    finish(pairState &pair, nixl_status_t result);

    codec &codec_;
    std::vector<pairState> pairs_;
    size_t nextPair_ = 0;
    size_t completed_ = 0;
    bool deviceError_ = false;
    nixl_status_t status_ = NIXL_ERR_NOT_ALLOWED;
};

constexpr size_t verification_words = 4096;

// The codec and buffers outlive their requests. The borrowed stream outlives the codec.
class codec {
public:
    // A smaller admission limit exercises exhaustion without thousands of GPU transfers.
    explicit codec(cudaStream_t stream, size_t word_limit = verification_words);
    ~codec();

    codec(const codec &) = delete;
    codec &
    operator=(const codec &) = delete;

    static std::array<ansRequirements, data_types.size()>
    queryRequirements();

    int
    device() const;

    nixl_status_t
    prepare(const std::byte *src,
            size_t plain_bytes,
            std::byte *dst,
            size_t capacity,
            nvcompType_t type,
            std::unique_ptr<encodeRequest> &request);

    nixl_status_t
    prepareDecode(std::span<const decodePair> pairs,
                  nvcompType_t type,
                  std::unique_ptr<decodeRequest> &request);

private:
    friend class encodeRequest;
    friend class decodeRequest;

    struct decodeResult {
        phaseHeader header;
        unsigned int status;
    };

    struct ansLayout {
        nvcompBatchedANSCompressOpts_t options;
        ansRequirements requirements;
        size_t stride;
        coalesceLaunch launch;
    };

    uint64_t *
    acquireEncodeResult();
    void
    releaseEncodeResult(uint64_t *result);

    bool
    enqueueCompress(const std::byte *src,
                    size_t plain_bytes,
                    std::byte *dst,
                    const ansLayout &layout);

    bool
    enqueueDecompress(const std::byte *tables,
                      std::byte *dst,
                      const phaseHeader &header,
                      size_t word);
    std::optional<size_t>
    reserveWord();
    void
    releaseWord(size_t word);

    cudaStream_t stream_;
    int device_;
    std::array<ansLayout, data_types.size()> layouts_{};
    std::byte *scratch_ = nullptr;
    size_t scratchBytes_ = 0;
    size_t scanBytes_ = 0;
    nvcompAlignmentRequirements_t decodeAlignments_{};
    unsigned int *deviceResults_ = nullptr;
    decodeResult *hostResults_ = nullptr;
    static constexpr size_t bitsPerWord = 64;
    std::array<uint64_t, verification_words / bitsPerWord> freeWords_{};
    std::array<uint64_t *, 2> idleEncodeResults_{};
    std::mutex mutex_;
};

} // namespace nixl::nvcomp

#endif
