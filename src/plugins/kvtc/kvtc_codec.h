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

#ifndef NIXL_SRC_PLUGINS_KVTC_KVTC_CODEC_H
#define NIXL_SRC_PLUGINS_KVTC_KVTC_CODEC_H

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "backend/backend_engine.h"
#include "kvtc_layout.h"

namespace nixl::kvtc::param {

inline constexpr char configPath[] = "kvtc_config_path";
inline constexpr char rankId[] = "rank_id";
inline constexpr char blockSize[] = "block_size";
inline constexpr char cudaDevice[] = "cuda_device";
inline constexpr char cudaStream[] = "cuda_stream";
inline constexpr char decodedBytes[] = "decoded_block_bytes";
inline constexpr char compressedBytes[] = "compressed_block_bytes";
inline constexpr char decodeBatchSize[] = "decode_batch_size";
inline constexpr char alignment[] = "alignment_bytes";
inline constexpr char granularity[] = "granularity_bytes";
inline constexpr char kvLayout[] = "kv_layout";
inline constexpr char numLayers[] = "num_layers"; // reported from calibration, not configurable
inline constexpr char tokenMajor[] = "token_major";
inline constexpr char layerMajor[] = "layer_major";

inline std::string
required(const nixl_b_params_t &params, const char *key) {
    const auto value = params.find(key);
    if (value == params.end() || value->second.empty()) {
        throw std::invalid_argument(std::string("KVTC: required param '") + key + "' is missing");
    }
    return value->second;
}

// Whether the caller's plain KV memory is [plane][layer][token][features/layer].
// The layer count and feature geometry come from the calibration archive.
inline bool
layerMajorLayout(const nixl_b_params_t &params) {
    const auto found = params.find(kvLayout);
    if (found == params.end() || found->second.empty() || found->second == layerMajor) {
        return true;
    }
    if (found->second != tokenMajor) {
        throw std::invalid_argument("KVTC: kv_layout must be token_major or layer_major, got '" +
                                    found->second + "'");
    }
    return false;
}

} // namespace nixl::kvtc::param

// One descriptor pair: a plain chunk and its packed slot.
struct kvtcChunk {
    std::byte *plain;
    std::byte *packed;
    nixl::kvtc::chunkLayout layout;
    size_t storagePadding = 0; // Bytes after the frame that the file transport will write.
};

class kvtcCodecRequest : public nixlBackendReqH {
public:
    ~kvtcCodecRequest() override = default;

    nixl_status_t
    post() {
        if (status_ == NIXL_IN_PROG) {
            return NIXL_ERR_REPOST_ACTIVE;
        }
        status_ = start();
        // A post that fails before any work starts reports no entry events.
        posted_ = status_ >= NIXL_SUCCESS;
        reported_ = false;
        return status_;
    }

    virtual nixl_status_t
    poll() {
        return status_;
    }

    nixl_status_t
    status() const noexcept {
        return status_;
    }

    bool
    isCompression() const noexcept {
        return compress_;
    }

    // Entry events the caller asked for when it created the request (opt_args->trackFlags).
    void
    setTrackFlags(nixl_xfer_track_flags_t flags) noexcept {
        trackFlags_ = flags;
    }

    // Appends one terminal event per descriptor of the latest post, once it has finished.
    // Descriptors complete together, so all of them share the request's status. A successful
    // compression event carries the bytes written to that descriptor's packed slot.
    nixl_status_t
    appendEvents(nixl_xfer_entry_events_t &events) {
        if (trackFlags_ == 0) {
            return NIXL_ERR_NOT_SUPPORTED;
        }
        const auto status = poll();
        if (status == NIXL_IN_PROG || !posted_ || reported_) {
            return status;
        }
        reported_ = true;
        const bool success = status == NIXL_SUCCESS;
        if (!(trackFlags_ & (success ? NIXL_XFER_TRACK_SUCCESSES : NIXL_XFER_TRACK_ERRORS))) {
            return status;
        }
        for (size_t index = 0; index < chunks_.size(); ++index) {
            nixl_xfer_entry_event_t event{index, status};
            if (success && compress_) {
                event.data = xferEntryEventDataCompression{chunks_[index].layout.wireBytes};
            }
            events.push_back(event);
        }
        return status;
    }

protected:
    kvtcCodecRequest(bool compress, std::vector<kvtcChunk> chunks)
        : compress_(compress),
          chunks_(std::move(chunks)) {}

    const std::vector<kvtcChunk> &
    chunks() const noexcept {
        return chunks_;
    }

    std::vector<kvtcChunk> &
    chunks() noexcept {
        return chunks_;
    }

    virtual nixl_status_t
    start() = 0;

    void
    setStatus(nixl_status_t status) noexcept {
        status_ = status;
    }

private:
    bool compress_;
    std::vector<kvtcChunk> chunks_;
    nixl_status_t status_ = NIXL_ERR_NOT_ALLOWED;
    nixl_xfer_track_flags_t trackFlags_ = 0;
    bool posted_ = false;
    bool reported_ = false;
};

class kvtcCodec {
public:
    virtual ~kvtcCodec() = default;

    virtual nixl_mem_t
    memoryType() const noexcept = 0;

    virtual const nixl::kvtc::layoutGeometry &
    geometry() const noexcept = 0;

    virtual size_t
    bufferAlignment() const noexcept = 0;

    bool
    validateMemory(const nixlBlobDesc &mem, nixl_mem_t type) const noexcept {
        return mem.addr != 0 && mem.len != 0 &&
            mem.len <= std::numeric_limits<uintptr_t>::max() - mem.addr &&
            validateMemoryType(mem, type);
    }

    bool
    validateTransferMemory(const nixlBlobDesc &mem, nixl_mem_t type) const noexcept {
        return validateMemory(mem, type) && mem.addr % bufferAlignment() == 0;
    }

    virtual nixl_b_params_t
    runtimeParams() const {
        nixl_b_params_t params{
            {nixl::kvtc::param::decodedBytes, std::to_string(geometry().blockBytes())},
            {nixl::kvtc::param::compressedBytes, std::to_string(geometry().compressedBlockBytes())},
            {nixl::kvtc::param::alignment, std::to_string(bufferAlignment())},
            {nixl::kvtc::param::granularity, std::to_string(geometry().groupBytes())},
            {nixl::kvtc::param::kvLayout,
             geometry().layers ? nixl::kvtc::param::layerMajor : nixl::kvtc::param::tokenMajor}};
        if (geometry().layers) {
            params.emplace(nixl::kvtc::param::numLayers, std::to_string(geometry().layers));
        }
        return params;
    }

    virtual std::unique_ptr<kvtcCodecRequest>
    prepare(bool compress, nixl_mem_t memory_type, std::vector<kvtcChunk> chunks) const = 0;

protected:
    virtual bool
    validateMemoryType(const nixlBlobDesc &mem, nixl_mem_t type) const noexcept = 0;
};

#endif
