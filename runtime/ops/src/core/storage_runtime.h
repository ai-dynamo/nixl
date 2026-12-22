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

#include "copy_request.h"
#include "storage_header.h"
#include "transfer_helpers.h"

#include <chrono>
#include <list>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace nixlOperations {

inline constexpr size_t storage_request_depth = 2;
inline constexpr size_t storage_file_read_depth = 64;
inline constexpr size_t storage_file_read_group_size = 8;
inline constexpr size_t storage_file_read_groups = 8;
inline constexpr size_t storage_decode_depth = 2;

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
    size_t bytes = 0;
};

struct storageReadBatch {
    storageReadBatch(nixlAgent &agent, int first) : work(agent), first(first) {}

    storageHeaderWork work;
    int first;
    int count = 0;
};

struct storageDescriptor {
    storageDescriptor(int index, size_t header_bytes) : index(index), payloadOffset(header_bytes) {}

    int index;
    size_t admitted = 0;
    size_t outstanding = 0;
    size_t plainOffset = 0;
    size_t payloadOffset;
    std::vector<storageChunk> layout;
    std::unique_ptr<storageHeaderWork> header;
};

enum class storage_payload_stage {
    ENCODE, READY, TRANSFER, GROUP, DECODE_READY, COPY, DECODE, DECODE_BATCH
};

class storagePermit {
public:
    explicit storagePermit(size_t &active) : active_(active) {
        ++active_;
    }

    ~storagePermit() {
        --active_;
    }

    storagePermit(const storagePermit &) = delete;
    storagePermit &
    operator=(const storagePermit &) = delete;

private:
    size_t &active_;
};

struct storagePayload {
    storagePayload(nixlAgent &agent, storageDescriptor &descriptor)
        : descriptor(descriptor),
          io(agent) {}

    storageDescriptor &descriptor;
    std::unique_ptr<storageSlot> slot;
    // The child handle closes before the codec-owned buffer is returned.
    std::shared_ptr<const nixlBasicDesc> packedWrite;
    std::optional<storagePermit> decode;
    copyRequest copy;
    storageIo io;
    std::optional<nixl_xfer_entry_events_t> encodeEvents;
    storage_payload_stage stage = storage_payload_stage::TRANSFER;
    storageChunk chunk{};
    size_t index = 0;
    size_t plainOffset = 0;
    size_t transferredBytes = 0;
};

struct storageReadGroup {
    explicit storageReadGroup(nixlAgent &agent) : io(agent) {}

    std::optional<storagePermit> permit;
    storageIo io;
    std::array<storagePayload *, storage_file_read_group_size> members{};
    size_t count = 0;
};

struct storageDecodeBatch {
    explicit storageDecodeBatch(nixlAgent &agent) : io(agent) {}

    std::optional<storagePermit> permit;
    storageIo io;
    // Entries in the request's fixed-size payload array remain occupied until close.
    std::vector<std::unique_ptr<storagePayload> *> members;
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
    bool wholeBlocks = false;
    std::optional<std::chrono::steady_clock::time_point> decodeReadySince;

    int opened = 0;
    // In index order. A descriptor outlives the payloads that refer to it.
    std::vector<std::unique_ptr<storageDescriptor>> descriptors;
    std::vector<std::unique_ptr<storageHeaderWork>> pendingHeaders;
    std::optional<storageReadBatch> readBatch;
    std::array<std::unique_ptr<storagePayload>, storage_file_read_depth> payloads;
    // Destroy a group child before releasing any of the staging slots it references.
    std::list<storageReadGroup> readGroups;
    std::list<storageDecodeBatch> decodeBatches;
    bool singleFileReads = false;

    [[nodiscard]] bool
    isFileRead() const noexcept {
        return operation == NIXL_READ && stored.getType() == FILE_SEG;
    }

    std::span<std::unique_ptr<storagePayload>>
    payloadEntries() noexcept {
        const auto count = isFileRead() || wholeBlocks ? storage_file_read_depth :
                                                        storage_request_depth;
        return std::span(payloads).first(count);
    }
};

class storageRuntime {
public:
    storageRuntime(nixlAgent &agent,
                   const codec_map_t &codecs,
                   const std::string &name,
                   const nixlBasicDesc &host_payload,
                   const nixlBasicDesc &gpu_payload,
                   const nixlBasicDesc &headers);

    ~storageRuntime();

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
    struct fileReadEntry {
        std::unique_ptr<storagePayload> payload;
        size_t nextOffset = 0;
    };

    void
    open(storageRequest &request);

    void
    openReadBatch(storageRequest &request);

    void
    progressHeaders(storageRequest &request);

    void
    admitPayloads(storageRequest &request);

    void
    admitFileReads(storageRequest &request);

    nixl_status_t
    planFileReads(const storageRequest &request,
                  std::span<const std::unique_ptr<storageDescriptor>> descriptors,
                  std::span<fileReadEntry> planned,
                  nixl_xfer_dlist_t &local,
                  nixl_xfer_dlist_t &remote);

    void
    progressReadGroups(storageRequest &request);

    void
    progressPayload(storageRequest &request, std::unique_ptr<storagePayload> &payload);

    void
    progressDecode(storageRequest &request, std::unique_ptr<storagePayload> &payload);

    void
    progressDecodeBatches(storageRequest &request);

    void
    postDecodeBatches(storageRequest &request);

    void
    postWritePayloads(storageRequest &request);

    [[nodiscard]] bool
    completeDescriptor(storageRequest &request, storageDescriptor &descriptor);

    void
    transferHeader(storageRequest &request,
                   const storageDescriptor &descriptor,
                   storageHeaderWork &header,
                   bool notify);

    void
    transferPayload(storageRequest &request, storagePayload &payload);

    nixl_status_t
    prepareCodec(const storageRequest &request, storagePayload &payload) const;

    nixl_status_t
    borrowPackedWrite(const storageRequest &request, storagePayload &payload);

    nixlAgent &agent_;
    const codec_map_t &codecs_;
    const std::string &name_;
    const std::array<nixlBasicDesc, 2> payloads_;
    const nixlBasicDesc headers_;
    std::array<std::array<bool, storage_payload_slots>, 2> payloadSlots_{};
    std::array<bool, storage_header_slots> headerSlots_{};
    std::unordered_map<const nixl::detail::StorageCodec *,
                       std::unique_ptr<nixl::detail::StorageWriteSession>> writeSessions_;
    size_t fileReads_ = 0;
    size_t decoding_ = 0;
    cudaStream_t copyStream_ = nullptr;
};

} // namespace nixlOperations

#endif
