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
#include <memory>
#include <optional>
#include <vector>

#include "backend/backend_engine.h"
#include "kvtc_layout.h"

// One descriptor pair: a plain chunk and its packed slot. With base_addr the slot starts with
// the header and the segments' blobs follow it; without, the blobs start the slot.
struct kvtcChunk {
    std::byte *plain;
    std::byte *packed;
    nixl::kvtc::chunkLayout layout;
    std::optional<nixl::kvtc::chunkHeader> header;
};

class kvtcCodecRequest : public nixlBackendReqH {
public:
    ~kvtcCodecRequest() override = default;

    virtual nixl_status_t
    post() = 0;

    virtual nixl_status_t
    poll() = 0;

    virtual nixl_status_t
    status() const noexcept = 0;

    virtual bool
    isCompression() const noexcept = 0;

    // Bytes written to the packed slots: headers plus blobs.
    virtual size_t
    wireBytes() const noexcept = 0;
};

class kvtcCodec {
public:
    virtual ~kvtcCodec() = default;

    virtual nixl_mem_t
    memoryType() const noexcept = 0;

    virtual uint64_t
    deviceId() const noexcept = 0;

    virtual const nixl::kvtc::layoutGeometry &
    geometry() const noexcept = 0;

    virtual size_t
    bufferAlignment() const noexcept = 0;

    virtual bool
    validateMemory(const nixlBlobDesc &mem, nixl_mem_t type) const noexcept = 0;

    virtual nixl_b_params_t
    runtimeParams() const = 0;

    virtual std::unique_ptr<kvtcCodecRequest>
    prepare(bool compress, std::vector<kvtcChunk> chunks) const = 0;
};

#endif
