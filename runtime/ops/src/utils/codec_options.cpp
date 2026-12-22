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
#include "codec_options.h"

#include <algorithm>
#include <charconv>
#include <optional>

namespace nixlOperations {
namespace {

    constexpr char alignment_key[] = "alignment_bytes";
    constexpr char granularity_key[] = "granularity_bytes";
    constexpr char decode_batch_size_key[] = "decode_batch_size";
    constexpr char dtype_key[] = "data_type";
    constexpr char algorithm_key[] = "compression_algorithm";
    constexpr char default_dtype[] = "FLOAT16";

    std::optional<size_t>
    parseBytes(std::string_view value) {
        size_t bytes = 0;
        const auto [ptr, error] = std::from_chars(value.data(), value.data() + value.size(), bytes);
        if (error != std::errc{} || ptr != value.data() + value.size() || bytes == 0) {
            return std::nullopt;
        }
        return bytes;
    }

    bool
    containsValue(std::string_view values, std::string_view selected) {
        while (!values.empty()) {
            const auto next = values.find(',');
            if (values.substr(0, next) == selected) {
                return true;
            }
            if (next == std::string_view::npos) {
                break;
            }
            values.remove_prefix(next + 1);
        }
        return false;
    }

    size_t
    requirement(const nixl_b_params_t &params, const char *key, const std::string &dtype) {
        if (!dtype.empty()) {
            const auto override = params.find(std::string(key) + "." + dtype);
            if (override != params.end()) {
                return parseBytes(override->second).value();
            }
        }
        return parseBytes(params.at(key)).value();
    }

    void
    appendParameter(nixl_blob_t &blob, std::string_view key, std::string_view value) {
        blob += key;
        blob += '=';
        blob += value;
        blob += '\n';
    }

    nixl_status_t
    makeOptions(const nixl_backend_t &type,
                const codecBackend &backend,
                const nixl_b_params_t &options,
                codecOptions &out) {
        std::string dtype;
        nixl_blob_t blob;
        if (type == "NVCOMP") {
            if (options.size() != options.count(dtype_key) + options.count(algorithm_key)) {
                return NIXL_ERR_INVALID_PARAM;
            }
            dtype = default_dtype;
            for (const char *key : {dtype_key, algorithm_key}) {
                const auto value = options.find(key);
                if (value == options.end()) {
                    continue;
                }
                if (value->second.empty() ||
                    std::ranges::any_of(value->second, [](unsigned char c) {
                        return c <= ' ' || c >= 127 || c == '=';
                    })) {
                    return NIXL_ERR_INVALID_PARAM;
                }
                const auto supported = backend.params.find(
                    key == dtype_key ? "supported_data_types" : "supported_compression_algorithms");
                if (supported != backend.params.end() &&
                    !containsValue(supported->second, value->second)) {
                    return NIXL_ERR_INVALID_PARAM;
                }
                if (key == dtype_key) {
                    dtype = value->second;
                }
                appendParameter(blob, key, value->second);
            }
        } else {
            for (const auto &[key, value] : options) {
                if (key.empty() || key.find_first_of("=\n") != std::string::npos ||
                    value.find('\n') != std::string::npos) {
                    return NIXL_ERR_INVALID_PARAM;
                }
                if (key == dtype_key) {
                    dtype = value;
                }
                appendParameter(blob, key, value);
            }
        }
        out.type = type;
        out.args.backends = {backend.handle};
        out.args.customParam = std::move(blob);
        out.alignment = requirement(backend.params, alignment_key, dtype);
        out.granularity = requirement(backend.params, granularity_key, dtype);
        if (const auto it = backend.params.find(decode_batch_size_key);
            it != backend.params.end()) {
            out.decodeBatchSize = parseBytes(it->second).value();
        }
        out.storage = backend.storage;
        return NIXL_SUCCESS;
    }

} // namespace

bool
validCodecRequirements(const nixl_b_params_t &params, bool whole_block_storage) {
    if (!params.contains(alignment_key) || !params.contains(granularity_key)) {
        return false;
    }
    for (const auto &[key, value] : params) {
        const bool granularity = key == granularity_key || key.starts_with("granularity_bytes.");
        if (granularity || key == alignment_key || key.starts_with("alignment_bytes.")) {
            const auto bytes = parseBytes(value);
            if (!bytes || (granularity && *bytes > payload_slot_bytes && !whole_block_storage)) {
                return false;
            }
        } else if (key == decode_batch_size_key && !parseBytes(value)) {
            return false;
        }
    }
    return true;
}

size_t
payloadAlignment(const codec_map_t &codecs, nixl_mem_t mem) {
    size_t alignment = 1;
    for (const auto &[type, codec] : codecs) {
        if (std::ranges::find(codec.mems, mem) != codec.mems.end()) {
            for (const auto &[key, value] : codec.params) {
                if (key == alignment_key || key.starts_with("alignment_bytes.")) {
                    const auto bytes = parseBytes(value).value();
                    if (payload_slot_bytes % bytes == 0) {
                        alignment = std::max(alignment, bytes);
                    }
                }
            }
        }
    }
    return alignment;
}

nixl_status_t
resolveCodec(const codec_map_t &codecs, const nixl::ops::opElement &element, codecOptions &out) {
    if (std::holds_alternative<nixl::ops::op_xfer_t>(element.op)) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const auto *handle = element.backendCfg ? element.backendCfg->handle : nullptr;
    const bool lossy =
        std::holds_alternative<nixl::ops::compression::op_compress_lossy_t>(element.op) ||
        std::holds_alternative<nixl::ops::compression::op_decompress_lossy_t>(element.op);
    const auto it = handle ?
        std::ranges::find_if(
            codecs, [handle](const auto &entry) { return entry.second.handle == handle; }) :
        codecs.find(lossy ? "KVTC" : "NVCOMP");
    if (it == codecs.end()) {
        return handle ? NIXL_ERR_INVALID_PARAM : NIXL_ERR_NOT_FOUND;
    }
    const bool compressing =
        std::holds_alternative<nixl::ops::compression::op_compress_lossy_t>(element.op) ||
        std::holds_alternative<nixl::ops::compression::op_compress_lossless_t>(element.op);
    const std::string_view operation = compressing ?
        (lossy ? "compress_lossy" : "compress_lossless") :
        (lossy ? "decompress_lossy" : "decompress_lossless");
    const auto supported = it->second.params.find("supported_ops");
    if (supported == it->second.params.end() || !containsValue(supported->second, operation)) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    return makeOptions(it->first,
                       it->second,
                       element.backendCfg ? element.backendCfg->params : nixl_b_params_t{},
                       out);
}

nixl_status_t
resolvePeerCodec(const codec_map_t &codecs,
                 const nixl_backend_t &type,
                 std::string_view parameters,
                 nixl_mem_t mem,
                 codecOptions &out) {
    const auto it = codecs.find(type);
    if (it == codecs.end()) {
        return NIXL_ERR_NOT_FOUND;
    }
    if (std::ranges::find(it->second.mems, mem) == it->second.mems.end()) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    nixl_b_params_t options;
    while (!parameters.empty()) {
        const auto end = parameters.find('\n');
        const auto line = parameters.substr(0, end);
        const auto equals = line.find('=');
        if (equals == std::string_view::npos ||
            !options
                 .try_emplace(std::string(line.substr(0, equals)),
                              std::string(line.substr(equals + 1)))
                 .second) {
            return NIXL_ERR_INVALID_PARAM;
        }
        if (end == std::string_view::npos) {
            break;
        }
        parameters.remove_prefix(end + 1);
    }
    return makeOptions(type, it->second, options, out);
}

bool
supportsMemory(const codec_map_t &codecs, const codecOptions &codec, nixl_mem_t mem) {
    const auto &mems = codecs.at(codec.type).mems;
    return std::ranges::find(mems, mem) != mems.end();
}

size_t
encodedExtent(const nixl_xfer_entry_events_t &events, size_t capacity) {
    if (events.size() != 1 || events.front().index != 0 || events.front().status != NIXL_SUCCESS) {
        return 0;
    }
    const auto *compression = std::get_if<xferEntryEventDataCompression>(&events.front().data);
    return compression && compression->compressedSize <= capacity ? compression->compressedSize : 0;
}

} // namespace nixlOperations
