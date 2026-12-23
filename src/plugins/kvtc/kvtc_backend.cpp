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
constexpr char wire_key[] = "in_place_wire_bytes";
constexpr char storage_alignment_key[] = "storage_alignment";
constexpr char compressor_key[] = "compressor";
constexpr char supported_ops_key[] = "supported_ops";
constexpr char supported_ops[] = "compress_lossy,decompress_lossy";

void
appendOptionKey(nixl_blob_t &params, std::string_view key) {
    if (!params.empty() && params.back() != '\n') {
        params += '\n';
    }
    params.append(key);
    params += '=';
}

struct transferParams {
    uint32_t seqOffset = 0;
    std::optional<uintptr_t> baseAddr;
    std::optional<size_t> baseLen;
    std::vector<size_t> wireBytes;
    size_t storageAlignment = 0;
};

// Transfer-time parameters, "key=value" lines. base_addr and base_len are an optional pair.
// Decompression must use the values that were used when the chunk was compressed, with the
// base range taken on its own side.
std::optional<transferParams>
parseTransferParams(std::string_view blob) {
    std::optional<uint32_t> offset;
    std::optional<uintptr_t> base;
    std::optional<size_t> base_len;
    std::optional<size_t> storage_alignment;
    std::vector<size_t> wire_bytes;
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
            } else if (key == storage_alignment_key && !storage_alignment) {
                storage_alignment = nixl::config::configTraits<size_t>::convert(raw);
                if (*storage_alignment == 0) {
                    return std::nullopt;
                }
            } else if (key == wire_key && wire_bytes.empty()) {
                std::string_view values(raw);
                for (;;) {
                    const auto comma = values.find(',');
                    const auto item = std::string(values.substr(0, comma));
                    const auto length = nixl::config::configTraits<size_t>::convert(item);
                    if (length == 0) {
                        return std::nullopt;
                    }
                    wire_bytes.push_back(length);
                    if (comma == std::string_view::npos) {
                        break;
                    }
                    values.remove_prefix(comma + 1);
                }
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
    return transferParams{
        offset.value_or(0), base, base_len, std::move(wire_bytes), storage_alignment.value_or(0)};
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
    : nixlBackendEngine(config.backendParams(),
                        nixl_backend_capability_t::LOCAL | nixl_backend_capability_t::TRANSFORM),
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

size_t
nixlKvtcEngine::storageBlockBytes(nixl_mem_t memory) const noexcept {
    return memory == VRAM_SEG && compressor_->memoryType() == memory ?
        compressor_->geometry().blockBytes() : 0;
}

std::unique_ptr<nixl::detail::StorageWriteSession>
nixlKvtcEngine::openStorageWrite(size_t io_alignment, nixl::detail::StorageRegistrar registrar) const {
    const auto *gpu = dynamic_cast<const kvtcGpuCodec *>(compressor_.get());
    return gpu ? gpu->openStorageWrite(io_alignment, std::move(registrar)) : nullptr;
}

void
nixlKvtcEngine::setStorageWriteParams(size_t io_alignment, nixl_blob_t &params) const {
    appendOptionKey(params, storage_alignment_key);
    params += std::to_string(io_alignment);
}

void
nixlKvtcEngine::setStorageReadParams(std::span<const size_t> wire_bytes, nixl_blob_t &params) const {
    if (wire_bytes.empty()) {
        return;
    }
    appendOptionKey(params, wire_key);
    for (const auto size : wire_bytes) {
        params += std::to_string(size);
        params += ',';
    }
    params.back() = '\n';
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
    const bool alias = !params->wireBytes.empty();
    if ((alias && (compress || local.getType() != VRAM_SEG ||
                   params->wireBytes.size() != static_cast<size_t>(local.descCount()))) ||
        (params->storageAlignment && (!compress || local.getType() != VRAM_SEG))) {
        return NIXL_ERR_INVALID_PARAM;
    }

    // WRITE: local plain chunk -> remote packed slot. READ: remote packed slot -> local plain.
    // Core requires equal local and remote lengths, so a slot is as wide as its plain chunk and
    // holds the chunk's wire bytes at its start. base_addr/base_len locate the local plain range.
    const bool storage_block = alias || params->storageAlignment != 0;
    const auto &geometry = codec->geometry();
    const auto &packed_codec = compress ? codec : compressor_;
    std::vector<kvtcChunk> chunks;
    chunks.reserve(local.descCount());
    for (int i = 0; i < local.descCount(); ++i) {
        const nixlBlobDesc local_blob{local[i].addr, local[i].len, local[i].devId};
        const nixlBlobDesc remote_blob{remote[i].addr, remote[i].len, remote[i].devId};
        if (local[i].len != remote[i].len || alias != (local[i].addr == remote[i].addr) ||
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
            params->baseLen,
            storage_block);
        if (!layout) {
            return NIXL_ERR_INVALID_PARAM;
        }
        if (alias && params->wireBytes[i] != layout->wireBytes) {
            return NIXL_ERR_INVALID_PARAM;
        }
        size_t padding = 0;
        if (params->storageAlignment) {
            const auto alignment = params->storageAlignment;
            padding = (alignment - layout->wireBytes % alignment) % alignment;
            if (layout->wireBytes > remote[i].len || padding > remote[i].len - layout->wireBytes) {
                return NIXL_ERR_INVALID_PARAM;
            }
        }
        chunks.push_back({reinterpret_cast<std::byte *>(local[i].addr),
                          reinterpret_cast<std::byte *>(remote[i].addr),
                          std::move(*layout),
                          padding});
    }
    if (alias) {
        std::vector<uintptr_t> addresses;
        addresses.reserve(chunks.size());
        for (const auto &chunk : chunks) {
            addresses.push_back(reinterpret_cast<uintptr_t>(chunk.plain));
        }
        std::ranges::sort(addresses);
        if (std::ranges::adjacent_find(addresses, [&](uintptr_t left, uintptr_t right) {
                return right - left < geometry.blockBytes();
            }) != addresses.end()) {
            return NIXL_ERR_INVALID_PARAM;
        }
    }

    try {
        auto prepared = codec->prepare(compress, local.getType(), std::move(chunks));
        prepared->setTrackFlags(opt_args ? opt_args->trackFlags : 0);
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
nixlKvtcEngine::checkXferEvents(nixlBackendReqH *handle, nixl_xfer_entry_events_t &events) const {
    if (!handle) {
        return NIXL_ERR_INVALID_PARAM;
    }
    return static_cast<kvtcCodecRequest *>(handle)->appendEvents(events);
}
