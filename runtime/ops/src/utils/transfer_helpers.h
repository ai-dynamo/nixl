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
#ifndef NIXL_RUNTIME_OPS_SRC_UTILS_TRANSFER_HELPERS_H
#define NIXL_RUNTIME_OPS_SRC_UTILS_TRANSFER_HELPERS_H

#include "codec_options.h"
#include "nixl.h"

#include <limits>
#include <numeric>
#include <thread>

namespace nixlOperations {

inline bool
validRange(const nixlBasicDesc &desc) {
    return desc.addr != 0 && desc.len != 0 &&
        desc.len <= std::numeric_limits<uintptr_t>::max() - desc.addr;
}

inline bool
meetsGeometry(const nixlBasicDesc &desc, const codecOptions &codec) {
    return validRange(desc) && desc.addr % codec.alignment == 0 &&
        desc.len % codec.granularity == 0;
}

inline size_t
chunkStride(const codecOptions &encode, const codecOptions &decode) {
    size_t unit = 1;
    for (size_t requirement :
         {encode.alignment, encode.granularity, decode.alignment, decode.granularity}) {
        const auto factor = requirement / std::gcd(unit, requirement);
        if (factor > payload_slot_bytes / unit) {
            return 0;
        }
        unit *= factor;
    }
    return payload_slot_bytes - payload_slot_bytes % unit;
}

inline size_t
memoryIndex(nixl_mem_t memory) {
    return memory == VRAM_SEG ? 1 : 0;
}

class childTransfer {
public:
    explicit childTransfer(nixlAgent &agent) : agent_(agent) {}

    childTransfer(const childTransfer &) = delete;
    childTransfer &
    operator=(const childTransfer &) = delete;

    ~childTransfer() {
        while (handle_ && close() != NIXL_SUCCESS) {
            std::this_thread::yield();
        }
    }

    nixl_status_t
    prepare(nixl_xfer_op_t op,
            nixl_mem_t local_mem,
            const nixlBasicDesc &local,
            nixl_mem_t remote_mem,
            const nixlBasicDesc &remote,
            const std::string &peer,
            const nixl_opt_args_t &opts) {
        nixl_xfer_dlist_t local_list(local_mem), remote_list(remote_mem);
        local_list.addDesc(local);
        remote_list.addDesc(remote);
        return prepare(op, local_list, remote_list, peer, opts);
    }

    nixl_status_t
    prepare(nixl_xfer_op_t op,
            const nixl_xfer_dlist_t &local,
            const nixl_xfer_dlist_t &remote,
            const std::string &peer,
            const nixl_opt_args_t &opts) {
        return agent_.createXferReq(op, local, remote, peer, handle_, &opts);
    }

    nixl_status_t
    post() {
        return agent_.postXferReq(handle_);
    }

    nixl_status_t
    poll() {
        return agent_.getXferStatus(handle_);
    }

    nixl_status_t
    pollEncode(nixl_xfer_entry_events_t &events) {
        const auto status = agent_.getXferStatus(handle_, events);
        return status == NIXL_IN_PROG_WITH_ERR ? NIXL_IN_PROG : status;
    }

    nixl_status_t
    close() {
        if (!handle_) {
            return NIXL_SUCCESS;
        }
        const auto status = agent_.releaseXferReq(handle_);
        if (status == NIXL_SUCCESS) {
            handle_ = nullptr;
        }
        return status;
    }

private:
    nixlAgent &agent_;
    nixlXferReqH *handle_ = nullptr;
};

} // namespace nixlOperations

#endif
