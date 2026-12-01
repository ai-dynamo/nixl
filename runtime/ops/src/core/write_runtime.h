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
#ifndef NIXL_RUNTIME_OPS_SRC_CORE_WRITE_RUNTIME_H
#define NIXL_RUNTIME_OPS_SRC_CORE_WRITE_RUNTIME_H

#include "codec_options.h"
#include "write_wire.h"

#include <cuda_runtime_api.h>

#include <array>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <set>

namespace nixlOperations {

struct writePair {
    nixlBasicDesc source;
    nixlBasicDesc destination;
};

struct sendChunk;
struct receiveWrite;

struct writeRequest {
    writeRequest();
    ~writeRequest();

    nixl_status_t
    appendEvents(nixl_status_t status, nixl_xfer_entry_events_t &events);

    std::string peer;
    nixl_mem_t sourceMem = DRAM_SEG;
    nixl_mem_t destinationMem = DRAM_SEG;
    codecOptions encoder;
    codecOptions decoder;
    nixl_opt_args_t transport;
    std::vector<writePair> pairs;
    std::vector<size_t> pairWireBytes;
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
};

class writeRuntime {
public:
    writeRuntime(nixlAgent &agent,
                 const codec_map_t &codecs,
                 const std::string &name,
                 const nixlBasicDesc &host_payload,
                 const nixlBasicDesc &gpu_payload,
                 const nixlBasicDesc &storage_headers);
    ~writeRuntime();

    nixl_status_t
    prepare(const nixl_xfer_dlist_t &local,
            const nixl_xfer_dlist_t &remote,
            const std::string &peer,
            const nixl_operations_opt_args_t &args,
            writeRequest &request) const;

    nixl_status_t
    start(writeRequest &request, const std::optional<nixl_blob_t> &notif);

    nixl_status_t
    progress(writeRequest &request);

    void
    receive(const std::string &peer, std::string_view message);

    bool
    progressReceives();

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

    nixl_status_t
    send(writeRequest &request, sendChunk &chunk);

    nixl_status_t
    postSend(writeRequest &request, sendChunk &chunk);

    nixl_status_t
    advanceSend(writeRequest &request, sendChunk &chunk);

    nixl_status_t
    advanceReceive(receiveWrite &request, const postedChunk &posted, size_t slot, bool &busy);

    nixl_status_t
    sendControl(const std::string &peer, const nixl_blob_t &message) const;

    void
    completeReceive(const std::string &peer, uint64_t id, receiveWrite &request);

    nixlAgent &agent_;
    const codec_map_t &codecs_;
    const std::string &name_;
    const std::array<nixlBasicDesc, 3> regions_;
    std::array<std::array<bool, symmetric_payload_slots>, 2> slots_{};
    cudaStream_t copyStream_ = nullptr;
    uint64_t lastId_ = 0;
    std::unordered_map<uint64_t, writeRequest *> sending_;
    std::map<key_t, std::unique_ptr<receiveWrite>> receiving_;
    std::map<key_t, std::deque<postedChunk>> earlyPosted_;
};

} // namespace nixlOperations

#endif
