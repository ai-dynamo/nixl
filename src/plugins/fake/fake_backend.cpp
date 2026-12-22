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

#include "fake_backend.h"

#include <cstring>
#include <algorithm>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "nixl_log.h"

namespace {

constexpr char mode_key[] = "mode";
constexpr char mode_copy[] = "copy";
constexpr char mode_noop[] = "noop";
constexpr char ratio_key[] = "ratio";

struct deviceGuard {
    explicit deviceGuard(int device) {
        ok = cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(device) == cudaSuccess;
    }

    ~deviceGuard() {
        if (ok) {
            cudaSetDevice(previous);
        }
    }

    int previous = 0;
    bool ok = false;
};

struct copyPair {
    const void *source;
    void *destination;
    size_t bytes;
};

} // namespace

class nixlFakeEngine::request final : public nixlBackendReqH {
public:
    request(nixl_xfer_op_t op,
            nixl_mem_t mem,
            nixl_xfer_track_flags_t track_flags,
            std::vector<copyPair> pairs)
        : op_(op),
          host_(mem == DRAM_SEG),
          trackFlags_(track_flags),
          pairs_(std::move(pairs)) {}

    ~request() override {
        if (event_) {
            cudaEventDestroy(event_);
        }
    }

    nixl_status_t
    init(bool noop) {
        if (!noop && !host_ && cudaEventCreateWithFlags(&event_, cudaEventDisableTiming) != cudaSuccess) {
            return NIXL_ERR_BACKEND;
        }
        return NIXL_SUCCESS;
    }

    nixl_status_t
    post(bool noop, cudaStream_t stream) {
        if (status_ == NIXL_IN_PROG) {
            return NIXL_ERR_REPOST_ACTIVE;
        }
        reported_ = false;
        if (noop) {
            return status_ = NIXL_SUCCESS;
        }
        if (host_) {
            for (const auto &pair : pairs_) {
                std::memcpy(pair.destination, pair.source, pair.bytes);
            }
            return status_ = NIXL_SUCCESS;
        }
        for (const auto &pair : pairs_) {
            if (cudaMemcpyAsync(
                    pair.destination, pair.source, pair.bytes, cudaMemcpyDeviceToDevice, stream) !=
                cudaSuccess) {
                return status_ = NIXL_ERR_BACKEND;
            }
        }
        if (cudaEventRecord(event_, stream) != cudaSuccess) {
            return status_ = NIXL_ERR_BACKEND;
        }
        return status_ = NIXL_IN_PROG;
    }

    nixl_status_t
    poll() {
        if (status_ == NIXL_IN_PROG) {
            const auto result = cudaEventQuery(event_);
            if (result == cudaSuccess) {
                status_ = NIXL_SUCCESS;
            } else if (result != cudaErrorNotReady) {
                status_ = NIXL_ERR_BACKEND;
            }
        }
        return status_;
    }

    nixl_status_t
    pollEvents(nixl_xfer_entry_events_t &events) {
        if (trackFlags_ == 0) {
            return NIXL_ERR_NOT_SUPPORTED;
        }
        const auto status = poll();
        if (status == NIXL_IN_PROG || status == NIXL_ERR_NOT_POSTED || reported_) {
            return status;
        }
        reported_ = true;
        const auto flag = status == NIXL_SUCCESS ? NIXL_XFER_TRACK_SUCCESSES : NIXL_XFER_TRACK_ERRORS;
        if (trackFlags_ & flag) {
            for (size_t index = 0; index < pairs_.size(); ++index) {
                nixl_xfer_entry_event_t event{index, status};
                if (status == NIXL_SUCCESS && op_ == NIXL_WRITE) {
                    event.data = xferEntryEventDataCompression{pairs_[index].bytes};
                }
                events.push_back(event);
            }
        }
        return status;
    }

    nixl_status_t
    status() const {
        return status_;
    }

private:
    const nixl_xfer_op_t op_;
    const bool host_;
    const nixl_xfer_track_flags_t trackFlags_;
    const std::vector<copyPair> pairs_;
    cudaEvent_t event_ = nullptr;
    nixl_status_t status_ = NIXL_ERR_NOT_POSTED;
    bool reported_ = false;
};

nixlFakeEngine::nixlFakeEngine(const nixlBackendInitParams *init_params)
    : nixlBackendEngine(init_params,
                        nixl_backend_capability_t::LOCAL | nixl_backend_capability_t::TRANSFORM) {
    std::string mode = mode_copy;
    (void)getInitParam(mode_key, mode);
    if (mode != mode_copy && mode != mode_noop) {
        throw std::invalid_argument("FAKE mode must be 'copy' or 'noop'");
    }
    noop_ = mode == mode_noop;
    std::string ratio = "1";
    (void)getInitParam(ratio_key, ratio);
    ratio_ = std::stoul(ratio);
    if (ratio_ == 0) {
        throw std::invalid_argument("FAKE ratio must be positive");
    }

    for (const auto &[key, value] : getPluginParams()) {
        (void)setInitParam(key, value);
    }
    if (cudaGetDevice(&device_) != cudaSuccess) {
        throw std::runtime_error("FAKE: no current CUDA device");
    }
    if (!noop_ && cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
        throw std::runtime_error("FAKE: stream creation failed");
    }
}

nixlFakeEngine::~nixlFakeEngine() {
    const std::lock_guard lock(requestsMutex_);
    for (auto *req : requests_) {
        delete req;
    }
    if (stream_) {
        cudaStreamSynchronize(stream_);
        cudaStreamDestroy(stream_);
    }
}

nixl_b_params_t
nixlFakeEngine::getPluginParams() {
    return {{mode_key, mode_copy},
            {ratio_key, "1"},
            {"supported_ops",
             "compress_lossless,decompress_lossless,compress_lossy,decompress_lossy"},
            {"alignment_bytes", "16"},
            {"granularity_bytes", "1"}};
}

nixl_mem_list_t
nixlFakeEngine::getSupportedMems() const {
    return {DRAM_SEG, VRAM_SEG};
}

nixl_status_t
nixlFakeEngine::registerMem(const nixlBlobDesc &mem, const nixl_mem_t &type, nixlBackendMD *&out) {
    out = nullptr;
    if ((type != VRAM_SEG && type != DRAM_SEG) || mem.addr == 0 || mem.len == 0 ||
        mem.len > std::numeric_limits<uintptr_t>::max() - mem.addr ||
        (type == VRAM_SEG && mem.devId != static_cast<uint64_t>(device_))) {
        return NIXL_ERR_INVALID_PARAM;
    }
    out = new (std::nothrow) nixlBackendMD(true);
    return out ? NIXL_SUCCESS : NIXL_ERR_BACKEND;
}

nixl_status_t
nixlFakeEngine::deregisterMem(nixlBackendMD *meta) {
    delete meta;
    return NIXL_SUCCESS;
}

nixl_status_t
nixlFakeEngine::connect(const std::string &remote_agent) {
    return remote_agent == localAgent ? NIXL_SUCCESS : NIXL_ERR_NOT_SUPPORTED;
}

nixl_status_t
nixlFakeEngine::disconnect(const std::string &remote_agent) {
    return connect(remote_agent);
}

nixl_status_t
nixlFakeEngine::loadLocalMD(nixlBackendMD *input, nixlBackendMD *&output) {
    output = input;
    return NIXL_SUCCESS;
}

nixl_status_t
nixlFakeEngine::unloadMD(nixlBackendMD *) {
    return NIXL_SUCCESS;
}

nixl_status_t
nixlFakeEngine::prepXfer(const nixl_xfer_op_t &operation,
                         const nixl_meta_dlist_t &local,
                         const nixl_meta_dlist_t &remote,
                         const std::string &remote_agent,
                         nixlBackendReqH *&handle,
                         const nixl_opt_b_args_t *opt_args) const {
    handle = nullptr;
    if (remote_agent != localAgent || (operation != NIXL_READ && operation != NIXL_WRITE)) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    if (local.getType() != remote.getType() ||
        (local.getType() != VRAM_SEG && local.getType() != DRAM_SEG) || local.descCount() == 0 ||
        local.descCount() != remote.descCount()) {
        return NIXL_ERR_INVALID_PARAM;
    }

    std::vector<copyPair> pairs;
    pairs.reserve(local.descCount());
    for (int i = 0; i < local.descCount(); ++i) {
        if (local[i].len != remote[i].len) {
            return NIXL_ERR_INVALID_PARAM;
        }
        const auto plain = reinterpret_cast<void *>(local[i].addr);
        const auto wire = reinterpret_cast<void *>(remote[i].addr);
        // ratio > 1 emulates compression for timing only: just len/ratio bytes move.
        const size_t bytes =
            ratio_ == 1 ? local[i].len : std::max<size_t>(16, local[i].len / ratio_ / 16 * 16);
        pairs.push_back(operation == NIXL_WRITE ? copyPair{plain, wire, bytes} :
                                                  copyPair{wire, plain, bytes});
    }

    auto prepared = std::make_unique<request>(
        operation, local.getType(), opt_args ? opt_args->trackFlags : 0, std::move(pairs));
    {
        const deviceGuard guard(device_);
        if (!guard.ok) {
            return NIXL_ERR_BACKEND;
        }
        if (const auto status = prepared->init(noop_); status != NIXL_SUCCESS) {
            return status;
        }
    }
    const std::lock_guard lock(requestsMutex_);
    handle = prepared.get();
    requests_.insert(prepared.release());
    return NIXL_SUCCESS;
}

nixl_status_t
nixlFakeEngine::postXfer(const nixl_xfer_op_t &,
                         const nixl_meta_dlist_t &,
                         const nixl_meta_dlist_t &,
                         const std::string &,
                         nixlBackendReqH *&handle,
                         const nixl_opt_b_args_t *opt_args) const {
    if (!handle || (opt_args && !opt_args->customParam.empty())) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const deviceGuard guard(device_);
    return guard.ok ? static_cast<request *>(handle)->post(noop_, stream_) : NIXL_ERR_BACKEND;
}

nixl_status_t
nixlFakeEngine::checkXfer(nixlBackendReqH *handle) const {
    if (!handle) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const deviceGuard guard(device_);
    return guard.ok ? static_cast<request *>(handle)->poll() : NIXL_ERR_BACKEND;
}

nixl_status_t
nixlFakeEngine::checkXferEvents(nixlBackendReqH *handle, nixl_xfer_entry_events_t &events) const {
    if (!handle) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const deviceGuard guard(device_);
    return guard.ok ? static_cast<request *>(handle)->pollEvents(events) : NIXL_ERR_BACKEND;
}

nixl_status_t
nixlFakeEngine::releaseReqH(nixlBackendReqH *handle) const {
    const std::lock_guard lock(requestsMutex_);
    const auto it = requests_.find(static_cast<request *>(handle));
    if (it == requests_.end()) {
        return NIXL_ERR_INVALID_PARAM;
    }
    if ((*it)->status() == NIXL_IN_PROG) {
        return NIXL_ERR_NOT_ALLOWED;
    }
    const deviceGuard guard(device_);
    delete *it;
    requests_.erase(it);
    return NIXL_SUCCESS;
}
