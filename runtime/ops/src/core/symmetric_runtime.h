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
#ifndef NIXL_RUNTIME_OPS_SRC_CORE_SYMMETRIC_RUNTIME_H
#define NIXL_RUNTIME_OPS_SRC_CORE_SYMMETRIC_RUNTIME_H

#include "codec_options.h"
#include "symmetric_wire.h"

#include <cuda_runtime_api.h>

#include <array>
#include <deque>
#include <map>
#include <memory>
#include <set>
#include <unordered_map>

namespace nixlOperations {

struct sendChunk;
struct receiveTransfer;

struct symmetricRequest {
    struct pairResult {
        uint64_t endChunk;
        size_t wireBytes = 0;
    };

    symmetricRequest();
    ~symmetricRequest();

    nixl_status_t
    appendEvents(nixl_status_t status, nixl_xfer_entry_events_t &events);

    std::string peer;
    nixl_xfer_op_t operation = NIXL_WRITE;
    nixl_mem_t sourceMem = DRAM_SEG;
    nixl_mem_t destinationMem = DRAM_SEG;
    codecOptions encoder;
    codecOptions decoder;
    nixl_opt_args_t transport;
    std::vector<descriptorPair> pairs;
    std::vector<pairResult> pairResults;
    std::unique_ptr<receiveTransfer> readReceive;
    nixl_xfer_track_flags_t trackFlags = 0;
    size_t nextEvent = 0;
    std::array<std::unique_ptr<sendChunk>, symmetric_send_slots> active;
    std::optional<nixl_status_t> peerStatus;
    nixl_status_t error = NIXL_SUCCESS;
    std::optional<nixl_xfer_telem_t> telemetry;
    uint64_t id = 0;
    uint64_t count = 0;
    uint64_t next = 0;
    uint64_t postedPayloads = 0;
    size_t stride = 0;
    size_t pair = 0;
    size_t offset = 0;
    bool abortRequested = false;
    bool remoteQuiesced = false;
};

class symmetricRuntime {
public:
    symmetricRuntime(nixlAgent &agent,
                     const codec_map_t &codecs,
                     const std::string &name,
                     const nixlBasicDesc &host_payload,
                     const nixlBasicDesc &gpu_payload,
                     const nixlBasicDesc &storage_headers);
    ~symmetricRuntime();

    nixl_status_t
    prepare(nixl_xfer_op_t operation,
            const nixl_xfer_dlist_t &local,
            const nixl_xfer_dlist_t &remote,
            const std::string &peer,
            const nixl_operations_opt_args_t &args,
            symmetricRequest &request) const;

    nixl_status_t
    start(symmetricRequest &request, const std::optional<nixl_blob_t> &notif);

    nixl_status_t
    progress(symmetricRequest &request);

    void
    receive(const std::string &peer, std::string_view message);

    bool
    progressPeers();

private:
    using key_t = std::pair<std::string, uint64_t>;

    void
    receiveStart(const std::string &peer, writeStart start);

    void
    receivePosted(const std::string &peer, const postedChunk &posted);

    void
    receiveDone(const std::string &peer, const writeDone &done);

    void
    receiveDelete(const std::string &peer, const writeDelete &remove);

    void
    receiveQuery(const std::string &peer, readQuery query);

    void
    receiveReject(const std::string &peer, const readReject &reject);

    void
    receiveAbort(const std::string &peer, const readAbort &abort);

    void
    receiveAbortAck(const std::string &peer, const readAbortAck &ack);

    [[nodiscard]] symmetricRequest *
    findRead(const std::string &peer, uint64_t id);

    nixl_status_t
    startRead(symmetricRequest &request);

    nixl_status_t
    progressRead(symmetricRequest &request);

    nixl_status_t
    progressSend(symmetricRequest &request);

    bool
    progressReceive(receiveTransfer &request);

    nixl_status_t
    send(symmetricRequest &request, sendChunk &chunk);

    nixl_status_t
    postWritePayload(symmetricRequest &request, sendChunk &chunk);

    nixl_status_t
    advanceSend(symmetricRequest &request, sendChunk &chunk);

    nixl_status_t
    advanceReceive(receiveTransfer &request, const postedChunk &posted, size_t slot, bool &busy);

    nixl_status_t
    sendControl(const std::string &peer, const nixl_blob_t &message) const;

    void
    completeReceive(const std::string &peer, uint64_t id, receiveTransfer &request);

    nixlAgent &agent_;
    const codec_map_t &codecs_;
    const std::string &name_;
    const std::array<nixlBasicDesc, 3> regions_;
    std::array<std::array<bool, symmetric_payload_slots>, 2> slots_{};
    cudaStream_t copyStream_ = nullptr;
    uint64_t lastId_ = 0;
    std::unordered_map<uint64_t, symmetricRequest *> sending_;
    std::map<key_t, std::unique_ptr<receiveTransfer>> receiving_;
    std::map<key_t, std::deque<postedChunk>> earlyPosted_;
    std::unordered_map<uint64_t, symmetricRequest *> reading_;
    std::map<key_t, std::unique_ptr<symmetricRequest>> serving_;
};

} // namespace nixlOperations

#endif
