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

#include "nvcomp_backend.h"

#include <algorithm>
#include <charconv>
#include <limits>
#include <new>
#include <optional>
#include <string>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>
#include <cuda_runtime.h>

#include "nixl_log.h"

namespace {
using nixl::nvcomp::data_types;
using nixl::nvcomp::dataTypeInfo;
using nixl::nvcomp::decodePair;
using nixl::nvcomp::decodeRequest;
using nixl::nvcomp::encodeRequest;

constexpr char stream_key[] = "cuda_stream";
constexpr char dtype_key[] = "data_type";
constexpr char algorithm_key[] = "compression_algorithm";
constexpr char alignment_key[] = "alignment_bytes";
constexpr char granularity_key[] = "granularity_bytes";
constexpr char supported_types_key[] = "supported_data_types";
constexpr char supported_algorithms_key[] = "supported_compression_algorithms";
constexpr char ans_name[] = "ANS";

std::optional<nvcompType_t>
parseCodecParams(std::string_view blob) {
    nvcompType_t type = NVCOMP_TYPE_FLOAT16;
    bool has_type = false;
    bool has_algorithm = false;
    while (!blob.empty()) {
        const auto end = blob.find('\n');
        const auto record = blob.substr(0, end);
        const auto separator = record.find('=');
        if (separator == std::string_view::npos) {
            return std::nullopt;
        }
        const auto key = record.substr(0, separator);
        const auto value = record.substr(separator + 1);
        // Exact matching of keys and values also rejects whitespace, NULs and extra '='.
        if (key == dtype_key && !has_type) {
            const auto match = std::ranges::find(data_types, value, &dataTypeInfo::name);
            if (match == data_types.end()) {
                return std::nullopt;
            }
            type = match->type;
            has_type = true;
        } else if (key == algorithm_key && !has_algorithm && value == ans_name) {
            has_algorithm = true;
        } else {
            return std::nullopt;
        }
        blob.remove_prefix(end == std::string_view::npos ? blob.size() : end + 1);
    }
    return type;
}

} // namespace

struct nixlNvcompEngine::initConfig {
    explicit initConfig(const nixlBackendInitParams &init_params) : params(init_params) {
        const auto *supplied = params.customParams;
        if (supplied && (supplied->contains(dtype_key) || supplied->contains(algorithm_key))) {
            throw std::invalid_argument("NVCOMP codec parameters belong to transfer preparation");
        }

        std::string value;
        if (supplied) {
            const auto found = supplied->find(stream_key);
            if (found != supplied->end()) {
                value = found->second;
            }
        }
        if (value.empty()) {
            const auto status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
            if (status != cudaSuccess) {
                throw std::runtime_error(std::string("NVCOMP stream creation: ") +
                                         cudaGetErrorString(status));
            }
            ownedStream.reset(stream);
            value = std::to_string(reinterpret_cast<uintptr_t>(stream));
        } else {
            uintptr_t handle = 0;
            const auto [end, error] =
                std::from_chars(value.data(), value.data() + value.size(), handle);
            if (error != std::errc{} || end != value.data() + value.size()) {
                throw std::invalid_argument("NVCOMP cuda_stream requires a decimal stream handle");
            }
            stream = handle == 0 ? cudaStreamLegacy : reinterpret_cast<cudaStream_t>(handle);
            if (stream == cudaStreamPerThread) {
                throw std::invalid_argument("NVCOMP requires one stream shared across callers");
            }
            value = std::to_string(handle);
        }
        advertised = getPluginParams();
        advertised.at(stream_key) = std::move(value);
    }

    const nixlBackendInitParams *
    backendParams() {
        params.customParams = &advertised;
        return &params;
    }

    nixlBackendInitParams params;
    nixl_b_params_t advertised;
    owned_stream_t ownedStream;
    cudaStream_t stream = nullptr;
};

class nixlNvcompEngine::request final : public nixlBackendReqH {
public:
    request(nixl_xfer_track_flags_t track_flags, size_t pairs)
        : trackFlags_(track_flags),
          reported_(track_flags != 0 ? pairs : 0) {}

    nixl_status_t
    post(bool has_post_parameters) {
        if (status == NIXL_IN_PROG) {
            return NIXL_ERR_REPOST_ACTIVE;
        }
        if (has_post_parameters) {
            posted_ = false;
            status = NIXL_ERR_INVALID_PARAM;
            return status;
        }
        std::fill(reported_.begin(), reported_.end(), false);
        status = read ? read->post() : progressWrites(&encodeRequest::post);
        // READ can reject admission before establishing any pair outcomes.
        // Each WRITE pair produces an outcome even if its extent is declined inline.
        posted_ = !read || status >= NIXL_SUCCESS;
        if (!read && status < NIXL_SUCCESS && (trackFlags_ & NIXL_XFER_TRACK_ERRORS)) {
            // Keep the accepted execution pollable until its saved outcome can be collected.
            return NIXL_IN_PROG;
        }
        return status;
    }

    nixl_status_t
    poll() {
        if (status == NIXL_IN_PROG) {
            status = read ? read->poll() : progressWrites(&encodeRequest::poll);
        }
        return status;
    }

    nixl_status_t
    pollEvents(nixl_xfer_entry_events_t &events) {
        if (trackFlags_ == 0) {
            return NIXL_ERR_NOT_SUPPORTED;
        }
        if (!posted_) {
            return NIXL_ERR_NOT_POSTED;
        }

        const auto transfer_status = poll();
        bool has_error = false;
        for (size_t index = 0; index < reported_.size(); ++index) {
            const auto result = read ? read->pairStatus(index) : writes[index]->status();
            if (result == NIXL_IN_PROG) {
                continue;
            }
            has_error |= result < 0;
            if (reported_[index]) {
                continue;
            }

            const bool success = result == NIXL_SUCCESS;
            const auto flag = success ? NIXL_XFER_TRACK_SUCCESSES : NIXL_XFER_TRACK_ERRORS;
            if (trackFlags_ & flag) {
                nixl_xfer_entry_event_t event{index, result};
                if (success && !read) {
                    event.data = xferEntryEventDataCompression{writes[index]->encodedBytes()};
                }
                events.push_back(event);
            }
            reported_[index] = true;
        }

        return transfer_status == NIXL_IN_PROG && has_error ? NIXL_IN_PROG_WITH_ERR :
                                                              transfer_status;
    }

    nixl_status_t
    progressWrites(nixl_status_t (encodeRequest::*progress)()) const {
        bool pending = false;
        nixl_status_t first_error = NIXL_SUCCESS;
        for (const auto &write : writes) {
            const auto result = (write.get()->*progress)();
            pending |= result == NIXL_IN_PROG;
            if (first_error == NIXL_SUCCESS && result < 0) {
                first_error = result;
            }
        }
        return pending ? NIXL_IN_PROG : first_error;
    }

    std::unique_ptr<decodeRequest> read;
    std::vector<std::unique_ptr<encodeRequest>> writes;
    nixl_status_t status = NIXL_ERR_NOT_ALLOWED;

private:
    const nixl_xfer_track_flags_t trackFlags_;
    std::vector<bool> reported_;
    bool posted_ = false;
};

nixlNvcompEngine::nixlNvcompEngine(const nixlBackendInitParams *init_params)
    : nixlNvcompEngine(initConfig(*init_params)) {}

nixlNvcompEngine::nixlNvcompEngine(initConfig config)
    : nixlBackendEngine(config.backendParams(),
                        nixl_backend_capability_t::LOCAL | nixl_backend_capability_t::TRANSFORM),
      ownedStream_(std::move(config.ownedStream)),
      codec_(config.stream) {}

nixlNvcompEngine::~nixlNvcompEngine() = default;

void
nixlNvcompEngine::streamDeleter::operator()(cudaStream_t stream) const noexcept {
    const auto status = cudaStreamDestroy(stream);
    if (status != cudaSuccess) {
        NIXL_ERROR << "NVCOMP: destroy stream: " << cudaGetErrorString(status);
    }
}

nixl_b_params_t
nixlNvcompEngine::getPluginParams() {
    nixl_b_params_t params{{stream_key, ""},
                           {supported_algorithms_key, ans_name},
                           {"supported_ops", "compress_lossless,decompress_lossless"}};
    const auto requirements = nixl::nvcomp::codec::queryRequirements();
    size_t max_alignment = 0;
    size_t max_granularity = 0;
    for (const auto &requirement : requirements) {
        max_alignment = std::max(max_alignment, requirement.alignment);
        max_granularity = std::max(max_granularity, requirement.granularity);
    }
    params.emplace(alignment_key, std::to_string(max_alignment));
    params.emplace(granularity_key, std::to_string(max_granularity));

    std::string types;
    for (size_t i = 0; i < data_types.size(); ++i) {
        if (i != 0) {
            types += ',';
        }
        const std::string name(data_types[i].name);
        types += name;
        const auto &requirement = requirements[i];
        if (requirement.alignment != max_alignment) {
            params.emplace(std::string(alignment_key) + "." + name,
                           std::to_string(requirement.alignment));
        }
        if (requirement.granularity != max_granularity) {
            params.emplace(std::string(granularity_key) + "." + name,
                           std::to_string(requirement.granularity));
        }
    }
    params.emplace(supported_types_key, std::move(types));
    return params;
}

nixl_mem_list_t
nixlNvcompEngine::getSupportedMems() const {
    return {VRAM_SEG};
}

nixl_status_t
nixlNvcompEngine::registerMem(const nixlBlobDesc &mem,
                              const nixl_mem_t &type,
                              nixlBackendMD *&out) {
    out = nullptr;
    if (type != VRAM_SEG || mem.addr == 0 || mem.len == 0 ||
        mem.len > std::numeric_limits<uintptr_t>::max() - mem.addr ||
        mem.devId != static_cast<uint64_t>(codec_.device())) {
        return NIXL_ERR_INVALID_PARAM;
    }

    cudaPointerAttributes attrs{};
    const auto status = cudaPointerGetAttributes(&attrs, reinterpret_cast<const void *>(mem.addr));
    if (status != cudaSuccess || attrs.type != cudaMemoryTypeDevice ||
        attrs.device != codec_.device()) {
        return NIXL_ERR_INVALID_PARAM;
    }
    out = new (std::nothrow) nixlBackendMD(true);
    return out ? NIXL_SUCCESS : NIXL_ERR_BACKEND;
}

nixl_status_t
nixlNvcompEngine::deregisterMem(nixlBackendMD *meta) {
    delete meta;
    return NIXL_SUCCESS;
}

nixl_status_t
nixlNvcompEngine::connect(const std::string &remote_agent) {
    return remote_agent == localAgent ? NIXL_SUCCESS : NIXL_ERR_NOT_SUPPORTED;
}

nixl_status_t
nixlNvcompEngine::disconnect(const std::string &remote_agent) {
    return connect(remote_agent);
}

nixl_status_t
nixlNvcompEngine::loadLocalMD(nixlBackendMD *input, nixlBackendMD *&output) {
    output = input;
    return NIXL_SUCCESS;
}

nixl_status_t
nixlNvcompEngine::unloadMD(nixlBackendMD *) {
    // Loopback metadata is an alias of the registration token.
    return NIXL_SUCCESS;
}

nixl_status_t
nixlNvcompEngine::prepXfer(const nixl_xfer_op_t &operation,
                           const nixl_meta_dlist_t &local,
                           const nixl_meta_dlist_t &remote,
                           const std::string &remote_agent,
                           nixlBackendReqH *&handle,
                           const nixl_opt_b_args_t *opt_args) const {
    handle = nullptr;
    if (remote_agent != localAgent || (operation != NIXL_READ && operation != NIXL_WRITE)) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    if (local.getType() != VRAM_SEG || remote.getType() != VRAM_SEG || local.descCount() == 0 ||
        local.descCount() != remote.descCount()) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const auto type = parseCodecParams(opt_args ? std::string_view(opt_args->customParam) : "");
    if (!type) {
        return NIXL_ERR_INVALID_PARAM;
    }

    const auto device = static_cast<uint64_t>(codec_.device());
    for (int i = 0; i < local.descCount(); ++i) {
        if (local[i].len != remote[i].len || local[i].devId != device ||
            remote[i].devId != device) {
            return NIXL_ERR_INVALID_PARAM;
        }
    }
    try {
        auto prepared =
            std::make_unique<request>(opt_args ? opt_args->trackFlags : 0, local.descCount());
        if (operation == NIXL_WRITE) {
            prepared->writes.resize(local.descCount());
            for (int i = 0; i < local.descCount(); ++i) {
                const auto status =
                    codec_.prepare(reinterpret_cast<const std::byte *>(local[i].addr),
                                   local[i].len,
                                   reinterpret_cast<std::byte *>(remote[i].addr),
                                   remote[i].len,
                                   *type,
                                   prepared->writes[i]);
                if (status != NIXL_SUCCESS) {
                    return status;
                }
            }
        } else {
            std::vector<decodePair> pairs;
            pairs.reserve(local.descCount());
            for (int i = 0; i < local.descCount(); ++i) {
                pairs.push_back({reinterpret_cast<const std::byte *>(remote[i].addr),
                                 reinterpret_cast<std::byte *>(local[i].addr),
                                 local[i].len});
            }
            const auto status = codec_.prepareDecode(pairs, *type, prepared->read);
            if (status != NIXL_SUCCESS) {
                return status;
            }
        }

        // The prepared request contains only the effective buffers and its codec state.
        // The registration tokens can be removed while the caller retains the allocations.
        auto *raw = prepared.get();
        const std::lock_guard lock(requestsMutex_);
        requests_.emplace(raw, std::move(prepared));
        handle = raw;
        return NIXL_SUCCESS;
    }
    catch (const std::bad_alloc &) {
        return NIXL_ERR_BACKEND;
    }
}

nixl_status_t
nixlNvcompEngine::postXfer(const nixl_xfer_op_t &,
                           const nixl_meta_dlist_t &,
                           const nixl_meta_dlist_t &,
                           const std::string &,
                           nixlBackendReqH *&handle,
                           const nixl_opt_b_args_t *opt_args) const {
    if (!handle) {
        return NIXL_ERR_INVALID_PARAM;
    }
    return static_cast<request *>(handle)->post(opt_args && !opt_args->customParam.empty());
}

nixl_status_t
nixlNvcompEngine::checkXfer(nixlBackendReqH *handle) const {
    return handle ? static_cast<request *>(handle)->poll() : NIXL_ERR_INVALID_PARAM;
}

nixl_status_t
nixlNvcompEngine::checkXferEvents(nixlBackendReqH *handle, nixl_xfer_entry_events_t &events) const {
    return handle ? static_cast<request *>(handle)->pollEvents(events) : NIXL_ERR_INVALID_PARAM;
}

nixl_status_t
nixlNvcompEngine::releaseReqH(nixlBackendReqH *handle) const {
    const std::lock_guard lock(requestsMutex_);
    const auto it = requests_.find(handle);
    if (it == requests_.end()) {
        return NIXL_ERR_INVALID_PARAM;
    }
    if (it->second->status == NIXL_IN_PROG) {
        return NIXL_ERR_NOT_ALLOWED;
    }
    requests_.erase(it);
    return NIXL_SUCCESS;
}
