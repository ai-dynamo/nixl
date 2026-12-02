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
#ifndef NIXL_RUNTIME_OPS_SRC_CORE_STORAGE_RUNTIME_H
#define NIXL_RUNTIME_OPS_SRC_CORE_STORAGE_RUNTIME_H

#include "storage_header.h"
#include "transfer_helpers.h"

#include <memory>
#include <optional>
#include <vector>

namespace nixlOperations {

struct storageChunk {
    size_t plainBytes;
    size_t wireBytes;
    bool raw;
};

struct storageSlot {
    storageSlot(bool &busy, const nixlBasicDesc &buffer);
    ~storageSlot();

    storageSlot(const storageSlot &) = delete;
    storageSlot &
    operator=(const storageSlot &) = delete;

    bool &busy;
    nixlBasicDesc buffer;
};

struct storageIo {
    explicit storageIo(nixlAgent &agent) : child(agent) {}

    bool
    ready();

    childTransfer child;
    nixl_status_t status = NIXL_SUCCESS;
};

struct storageHeaderWork {
    explicit storageHeaderWork(nixlAgent &agent) : io(agent) {}

    std::unique_ptr<storageSlot> slot;
    storageIo io;
};

enum class storage_payload_stage { ENCODE, READY, TRANSFER, DECODE };

struct storagePayload {
    explicit storagePayload(nixlAgent &agent) : io(agent) {}

    std::unique_ptr<storageSlot> slot;
    storageIo io;
    std::optional<nixl_xfer_entry_events_t> encodeEvents;
    storage_payload_stage stage = storage_payload_stage::TRANSFER;
    storageChunk chunk{};
    size_t index = 0;
    size_t plainOffset = 0;
};

struct storageRequest {
    nixl_status_t
    appendEvents(nixl_status_t status, nixl_xfer_entry_events_t &out);

    nixl_xfer_op_t operation = NIXL_WRITE;
    std::string peer;
    nixl_xfer_dlist_t plaintext{DRAM_SEG};
    nixl_xfer_dlist_t stored{DRAM_SEG};
    codecOptions codec;
    nixl_opt_args_t transport;
    std::optional<nixl_xfer_telem_t> telemetry;
    size_t stride = 0;
    nixl_status_t error = NIXL_SUCCESS;
    nixl_xfer_track_flags_t trackFlags = 0;
    std::vector<size_t> pairWireBytes;
    size_t nextEvent = 0;

    int descriptor = 0;
    size_t admitted = 0;
    size_t plainOffset = 0;
    size_t payloadOffset = storage_header_bytes;
    std::vector<storageChunk> layout;
    std::unique_ptr<storageHeaderWork> header;
    std::vector<std::unique_ptr<storageHeaderWork>> pendingHeaders;
    std::array<std::unique_ptr<storagePayload>, 2> payloads;
};

class storageRuntime {
public:
    storageRuntime(nixlAgent &agent,
                   const codec_map_t &codecs,
                   const std::string &name,
                   const nixlBasicDesc &host_payload,
                   const nixlBasicDesc &gpu_payload,
                   const nixlBasicDesc &headers);

    nixl_status_t
    prepare(nixl_xfer_op_t operation,
            const nixl_xfer_dlist_t &local,
            const nixl_xfer_dlist_t &remote,
            const std::string &peer,
            const nixl::ops::opElement &codec,
            const nixl_operations_opt_args_t &args,
            storageRequest &request) const;

    nixl_status_t
    start(storageRequest &request, const std::optional<nixl_blob_t> &notif) const;

    nixl_status_t
    progress(storageRequest &request);

private:
    void
    open(storageRequest &request);

    void
    progressHeaders(storageRequest &request);

    void
    admitPayloads(storageRequest &request);

    void
    progressPayload(storageRequest &request, std::unique_ptr<storagePayload> &payload);

    void
    postWritePayloads(storageRequest &request);

    void
    completeDescriptor(storageRequest &request);

    void
    transferHeader(storageRequest &request, storageHeaderWork &header, bool notify);

    void
    transferPayload(storageRequest &request, storagePayload &payload);

    nixl_status_t
    prepareCodec(const storageRequest &request, storagePayload &payload) const;

    nixlAgent &agent_;
    const codec_map_t &codecs_;
    const std::string &name_;
    const std::array<nixlBasicDesc, 2> payloads_;
    const nixlBasicDesc headers_;
    std::array<std::array<bool, 4>, 2> payloadSlots_{};
    std::array<bool, storage_header_slots> headerSlots_{};
};

} // namespace nixlOperations

#endif
