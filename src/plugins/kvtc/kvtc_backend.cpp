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

#include <algorithm>
#include <cstdint>
#include <exception>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "common/config_traits.h"
#ifdef HAVE_KVTC_CPU
#include "kvtc_cpu_codec.h"
#endif
#include "kvtc_gpu_codec.h"
#include "nixl_log.h"

namespace {

constexpr char offset_key[] = "batch_seq_offset";
constexpr char base_key[] = "base_addr";
constexpr char base_len_key[] = "base_len";
constexpr char compressor_key[] = "compressor";
constexpr char supported_ops_key[] = "supported_ops";
constexpr char supported_ops[] = "compress_lossy,decompress_lossy";

struct transferParams {
    uint32_t seqOffset = 0;
    std::optional<uintptr_t> baseAddr;
    std::optional<size_t> baseLen;
};

// Transfer-time parameters, "key=value" lines. base_addr and base_len are an optional pair.
// Decompression must use the values that were used when the chunk was compressed, with the
// base range taken on its own side.
std::optional<transferParams>
parseTransferParams(std::string_view blob) {
    std::optional<uint32_t> offset;
    std::optional<uintptr_t> base;
    std::optional<size_t> base_len;
    while (!blob.empty()) {
        const auto line_end = blob.find('\n');
        const auto record = blob.substr(0, line_end);
        const auto separator = record.find('=');
        if (separator == std::string_view::npos) {
            return std::nullopt;
        }
        const auto key = record.substr(0, separator);
        const std::string raw(record.substr(separator + 1));
        try {
            if (key == offset_key && !offset) {
                offset = nixl::config::configTraits<uint32_t>::convert(raw);
            } else if (key == base_key && !base) {
                base = nixl::config::configTraits<uintptr_t>::convert(raw);
            } else if (key == base_len_key && !base_len) {
                base_len = nixl::config::configTraits<size_t>::convert(raw);
            } else {
                return std::nullopt; // unknown or duplicated key
            }
        }
        catch (const std::exception &) {
            return std::nullopt; // malformed value
        }
        blob.remove_prefix(line_end == std::string_view::npos ? blob.size() : line_end + 1);
    }
    if (base.has_value() != base_len.has_value()) {
        return std::nullopt;
    }
    return transferParams{offset.value_or(0), base, base_len};
}

} // namespace

struct nixlKvtcEngine::initConfig {
    explicit initConfig(const nixlBackendInitParams &init_params) : params(init_params) {
        const auto supplied =
            init_params.customParams ? *init_params.customParams : nixl_b_params_t{};
        const auto configured = supplied.find(compressor_key);
        const auto requested = configured == supplied.end() || configured->second.empty() ?
            std::string{"gpu"} :
            configured->second;
        const auto decompression_memory = requested == "cpu" ?
            kvtcGpuCodec::decompressionMemory::DRAM :
            kvtcGpuCodec::decompressionMemory::VRAM;
        auto gpu = std::make_shared<kvtcGpuCodec>(supplied, decompression_memory);
        if (requested == "gpu") {
            compressor = gpu;
        } else if (requested == "cpu") {
#ifdef HAVE_KVTC_CPU
            compressor = std::make_shared<kvtcCpuCodec>(supplied, gpu->geometry().layers);
#else
            throw std::invalid_argument("KVTC: CPU compressor was not built");
#endif
        } else {
            throw std::invalid_argument("KVTC: compressor must be either 'gpu' or 'cpu', got '" +
                                        requested + "'");
        }
        decompressor = std::move(gpu);
        if (compressor->geometry() != decompressor->geometry()) {
            throw std::runtime_error("KVTC: compressor and decompressor geometries disagree");
        }

        auto runtime = compressor->runtimeParams();
        for (auto &[key, value] : decompressor->runtimeParams()) {
            const auto found = runtime.find(key);
            if (found == runtime.end()) {
                runtime.emplace(std::move(key), std::move(value));
            } else if (key == nixl::kvtc::param::alignment) {
                const auto compressor_alignment =
                    nixl::config::configTraits<size_t>::convert(found->second);
                const auto decompressor_alignment =
                    nixl::config::configTraits<size_t>::convert(value);
                found->second =
                    std::to_string(std::max(compressor_alignment, decompressor_alignment));
            } else if (found->second != value) {
                throw std::runtime_error("KVTC: compressor and decompressor report different '" +
                                         key + "'");
            }
        }
        advertised = supplied;
        for (auto &[key, value] : runtime) {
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
    params.emplace(compressor_key, "gpu");
    params.emplace(supported_ops_key, supported_ops);
    return params;
}

nixl_mem_list_t
nixlKvtcEngine::getSupportedMems() const {
    return {compressor_->memoryType()};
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
    const bool compress = operation == NIXL_WRITE;
    const auto &codec = compress ? compressor_ : decompressor_;
    if (local.descCount() == 0 || local.descCount() != remote.descCount() ||
        local.getType() != compressor_->memoryType() ||
        remote.getType() != compressor_->memoryType()) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const auto params =
        parseTransferParams(opt_args ? std::string_view(opt_args->customParam) : "");
    if (!params) {
        return NIXL_ERR_INVALID_PARAM;
    }

    // WRITE: local plain chunk -> remote packed slot. READ: remote packed slot -> local plain.
    // Core requires equal local and remote lengths, so a slot is as wide as its plain chunk and
    // holds the chunk's wire bytes at its start. base_addr/base_len locate the local plain range.
    const auto &geometry = codec->geometry();
    const auto &packed_codec = compress ? codec : compressor_;
    std::vector<kvtcChunk> chunks;
    chunks.reserve(local.descCount());
    for (int i = 0; i < local.descCount(); ++i) {
        const nixlBlobDesc local_blob{local[i].addr, local[i].len, local[i].devId};
        const nixlBlobDesc remote_blob{remote[i].addr, remote[i].len, remote[i].devId};
        if (local[i].len != remote[i].len ||
            !codec->validateTransferMemory(local_blob, local.getType()) ||
            !packed_codec->validateTransferMemory(remote_blob, remote.getType())) {
            return NIXL_ERR_INVALID_PARAM;
        }
        auto layout = nixl::kvtc::planChunk(
            geometry,
            local[i].addr,
            local[i].len,
            params->baseAddr,
            params->seqOffset,
            params->baseLen);
        if (!layout) {
            return NIXL_ERR_INVALID_PARAM;
        }
        chunks.push_back({reinterpret_cast<std::byte *>(local[i].addr),
                          reinterpret_cast<std::byte *>(remote[i].addr),
                          std::move(*layout)});
    }

    try {
        auto prepared = codec->prepare(compress, local.getType(), std::move(chunks));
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
