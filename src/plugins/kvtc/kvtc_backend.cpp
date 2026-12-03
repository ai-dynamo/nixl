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


#include "kvtc_backend.h"

#include <charconv>
#include <cstdint>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "kvtc_gpu_codec.h"
#include "nixl_log.h"

namespace {

constexpr char offset_key[] = "batch_seq_offset";
constexpr char base_key[] = "base_addr";
constexpr char supported_ops_key[] = "supported_ops";
constexpr char supported_ops[] = "compress_lossy,decompress_lossy";

struct transferParams {
    uint32_t seqOffset = 0;
    std::optional<uintptr_t> baseAddr;
};

template<typename T>
bool
parseDecimal(std::string_view raw, std::optional<T> &out) {
    T value = 0;
    const auto [end, error] = std::from_chars(raw.data(), raw.data() + raw.size(), value);
    if (out || error != std::errc{} || end != raw.data() + raw.size()) {
        return false;
    }
    out = value;
    return true;
}

// Transfer-time parameters, "key=value" lines, both optional: "batch_seq_offset=<n>" and
// "base_addr=<address>" (see kvtc_layout.h). Decompression must use the values that were used
// when the chunk was compressed, with base_addr taken on its own side.
std::optional<transferParams>
parseTransferParams(std::string_view blob) {
    std::optional<uint32_t> offset;
    std::optional<uintptr_t> base;
    while (!blob.empty()) {
        const auto line_end = blob.find('\n');
        const auto record = blob.substr(0, line_end);
        const auto separator = record.find('=');
        if (separator == std::string_view::npos) {
            return std::nullopt;
        }
        const auto key = record.substr(0, separator);
        const auto raw = record.substr(separator + 1);
        bool parsed = false;
        if (key == offset_key) {
            parsed = parseDecimal(raw, offset);
        } else if (key == base_key) {
            parsed = parseDecimal(raw, base);
        }
        if (!parsed) {
            return std::nullopt; // unknown key, duplicated key or malformed value
        }
        blob.remove_prefix(line_end == std::string_view::npos ? blob.size() : line_end + 1);
    }
    return transferParams{offset.value_or(0), base};
}

} // namespace

struct nixlKvtcEngine::initConfig {
    explicit initConfig(const nixlBackendInitParams &init_params) : params(init_params) {
        const auto supplied =
            init_params.customParams ? *init_params.customParams : nixl_b_params_t{};
        auto gpu = std::make_shared<kvtcGpuCodec>(supplied);
        compressor = gpu;
        decompressor = std::move(gpu);
        advertised = supplied;
        for (auto &[key, value] : compressor->runtimeParams()) {
            advertised.insert_or_assign(std::move(key), std::move(value));
        }
        advertised.insert_or_assign(supported_ops_key, supported_ops);
    }

    const nixlBackendInitParams *
    backendParams() {
        params.customParams = &advertised;
        return &params;
    }

    nixlBackendInitParams params;
    nixl_b_params_t advertised;
    std::shared_ptr<kvtcCodec> compressor;
    std::shared_ptr<kvtcCodec> decompressor;
};

nixlKvtcEngine::nixlKvtcEngine(const nixlBackendInitParams *init_params)
    : nixlKvtcEngine(initConfig(*init_params)) {}

nixlKvtcEngine::nixlKvtcEngine(initConfig config)
    : nixlBackendEngine(config.backendParams(), nixl_backend_capability_t::LOCAL),
      compressor_(std::move(config.compressor)),
      decompressor_(std::move(config.decompressor)) {}

nixlKvtcEngine::~nixlKvtcEngine() = default;

nixl_b_params_t
nixlKvtcEngine::getPluginParams() {
    auto params = kvtcGpuCodec::pluginParams();
    params.emplace(supported_ops_key, supported_ops);
    return params;
}

nixl_mem_list_t
nixlKvtcEngine::getSupportedMems() const {
    if (compressor_->memoryType() == decompressor_->memoryType()) {
        return {compressor_->memoryType()};
    }
    return {compressor_->memoryType(), decompressor_->memoryType()};
}

nixl_status_t
nixlKvtcEngine::registerMem(const nixlBlobDesc &mem, const nixl_mem_t &type, nixlBackendMD *&out) {
    out = nullptr;
    if (!compressor_->validateMemory(mem, type) && !decompressor_->validateMemory(mem, type)) {
        return NIXL_ERR_INVALID_PARAM;
    }
    out = new (std::nothrow) nixlBackendMD(true);
    return out ? NIXL_SUCCESS : NIXL_ERR_BACKEND;
}

nixl_status_t
nixlKvtcEngine::deregisterMem(nixlBackendMD *meta) {
    delete meta;
    return NIXL_SUCCESS;
}

nixl_status_t
nixlKvtcEngine::connect(const std::string &remote_agent) {
    return remote_agent == localAgent ? NIXL_SUCCESS : NIXL_ERR_NOT_SUPPORTED;
}

nixl_status_t
nixlKvtcEngine::disconnect(const std::string &remote_agent) {
    return connect(remote_agent);
}

nixl_status_t
nixlKvtcEngine::loadLocalMD(nixlBackendMD *input, nixlBackendMD *&output) {
    output = input;
    return NIXL_SUCCESS;
}

nixl_status_t
nixlKvtcEngine::unloadMD(nixlBackendMD *) {
    return NIXL_SUCCESS;
}

nixl_status_t
nixlKvtcEngine::prepXfer(const nixl_xfer_op_t &operation,
                         const nixl_meta_dlist_t &local,
                         const nixl_meta_dlist_t &remote,
                         const std::string &remote_agent,
                         nixlBackendReqH *&handle,
                         const nixl_opt_b_args_t *opt_args) const {
    handle = nullptr;
    if (remote_agent != localAgent || (operation != NIXL_READ && operation != NIXL_WRITE)) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    const auto &codec = operation == NIXL_WRITE ? compressor_ : decompressor_;
    if (local.getType() != codec->memoryType() || remote.getType() != codec->memoryType() ||
        local.descCount() == 0 || local.descCount() != remote.descCount()) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const auto params =
        parseTransferParams(opt_args ? std::string_view(opt_args->customParam) : "");
    if (!params) {
        return NIXL_ERR_INVALID_PARAM;
    }

    // WRITE: local plain chunk -> remote packed slot. READ: remote packed slot -> local plain.
    // Core requires equal local and remote lengths, so a slot is as wide as its plain chunk and
    // holds the chunk's wire bytes at its start. base_addr locates the local (plain) side.
    const auto device = codec->deviceId();
    const auto alignment = codec->bufferAlignment();
    const auto &geometry = codec->geometry();
    std::vector<kvtcChunk> chunks;
    chunks.reserve(local.descCount());
    for (int i = 0; i < local.descCount(); ++i) {
        if (local[i].len != remote[i].len || local[i].devId != device ||
            remote[i].devId != device || local[i].addr % alignment != 0 ||
            remote[i].addr % alignment != 0) {
            return NIXL_ERR_INVALID_PARAM;
        }
        auto layout = nixl::kvtc::planChunk(
            geometry, local[i].addr, local[i].len, params->baseAddr, params->seqOffset);
        if (!layout) {
            return NIXL_ERR_INVALID_PARAM;
        }
        std::optional<nixl::kvtc::chunkHeader> header;
        if (params->baseAddr) {
            // Accepted by planChunk above, so describeChunk accepts it too.
            header = nixl::kvtc::describeChunk(
                geometry, local[i].addr, local[i].len, *params->baseAddr, params->seqOffset);
        }
        chunks.push_back({reinterpret_cast<std::byte *>(local[i].addr),
                          reinterpret_cast<std::byte *>(remote[i].addr),
                          std::move(*layout),
                          header});
    }

    try {
        auto prepared = codec->prepare(operation == NIXL_WRITE, std::move(chunks));
        auto *raw = prepared.get();
        const std::lock_guard lock(requestsMutex_);
        requests_.emplace(raw, std::move(prepared));
        handle = raw;
        return NIXL_SUCCESS;
    }
    catch (const std::exception &error) {
        NIXL_ERROR << error.what();
        return NIXL_ERR_BACKEND;
    }
}

nixl_status_t
nixlKvtcEngine::postXfer(const nixl_xfer_op_t &,
                         const nixl_meta_dlist_t &,
                         const nixl_meta_dlist_t &,
                         const std::string &,
                         nixlBackendReqH *&handle,
                         const nixl_opt_b_args_t *opt_args) const {
    if (!handle || (opt_args && !opt_args->customParam.empty())) {
        return NIXL_ERR_INVALID_PARAM;
    }
    return static_cast<kvtcCodecRequest *>(handle)->post();
}

nixl_status_t
nixlKvtcEngine::checkXfer(nixlBackendReqH *handle) const {
    if (!handle) {
        return NIXL_ERR_INVALID_PARAM;
    }
    return static_cast<kvtcCodecRequest *>(handle)->poll();
}

nixl_status_t
nixlKvtcEngine::releaseReqH(nixlBackendReqH *handle) const {
    const std::lock_guard lock(requestsMutex_);
    const auto it = requests_.find(handle);
    if (it == requests_.end()) {
        return NIXL_ERR_INVALID_PARAM;
    }
    if (it->second->status() == NIXL_IN_PROG) {
        return NIXL_ERR_NOT_ALLOWED;
    }
    requests_.erase(it);
    return NIXL_SUCCESS;
}

nixl_status_t
nixlKvtcEngine::getXferTotalBytes(nixlBackendReqH *handle, size_t *out) const {
    if (!handle || !out) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const auto &req = *static_cast<const kvtcCodecRequest *>(handle);
    if (!req.isCompression()) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    if (req.status() != NIXL_SUCCESS) {
        return req.status();
    }
    *out = req.wireBytes();
    return NIXL_SUCCESS;
}
