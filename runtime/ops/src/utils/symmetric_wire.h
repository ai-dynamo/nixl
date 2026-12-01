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
#ifndef NIXL_RUNTIME_OPS_SRC_UTILS_SYMMETRIC_WIRE_H
#define NIXL_RUNTIME_OPS_SRC_UTILS_SYMMETRIC_WIRE_H

#include "nixl.h"
#include "notif_registration.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <variant>

namespace nixlOperations {

struct writeStart {
    uint64_t id;
    uint64_t chunks;
    uint64_t slotBytes;
    nixl_mem_t mem;
    std::string codec;
    std::string parameters;
};

struct postedChunk {
    uint64_t id;
    uint64_t index;
    nixlBasicDesc destination;
    uint64_t wireBytes;
    bool raw;
    bool read = false;
};

struct writeDone {
    uint64_t id;
    nixl_status_t status;
};

struct writeDelete {
    uint64_t id;
};

struct descriptorPair {
    nixlBasicDesc source;
    nixlBasicDesc destination;
};

struct readQuery {
    uint64_t id;
    uint64_t chunks;
    uint64_t slotBytes;
    uint64_t stride;
    nixl_mem_t sourceMem;
    nixl_mem_t destinationMem;
    std::string codec;
    std::string parameters;
    std::vector<descriptorPair> pairs;
};

struct readReject {
    uint64_t id;
    nixl_status_t status;
};

struct readAbort {
    uint64_t id;
};

struct readAbortAck {
    uint64_t id;
};

using symmetric_message_t = std::variant<writeStart,
                                         postedChunk,
                                         writeDone,
                                         writeDelete,
                                         readQuery,
                                         readReject,
                                         readAbort,
                                         readAbortAck>;

inline void
appendNumber(nixl_blob_t &message, uint64_t value) {
    for (unsigned i = 0; i < 8; ++i) {
        message.push_back(static_cast<char>(value & 0xff));
        value >>= 8;
    }
}

inline bool
readNumber(std::string_view &message, uint64_t &value) {
    if (message.size() < 8) {
        return false;
    }
    value = 0;
    for (unsigned i = 0; i < 8; ++i) {
        value |= static_cast<uint64_t>(static_cast<unsigned char>(message[i])) << (8 * i);
    }
    message.remove_prefix(8);
    return true;
}

inline void
appendString(nixl_blob_t &message, std::string_view value) {
    appendNumber(message, value.size());
    message.append(value);
}

inline void
appendDesc(nixl_blob_t &message, const nixlBasicDesc &desc) {
    appendNumber(message, desc.addr);
    appendNumber(message, desc.len);
    appendNumber(message, desc.devId);
}

inline bool
readDesc(std::string_view &message, nixlBasicDesc &desc) {
    uint64_t addr = 0, len = 0, device = 0;
    if (!readNumber(message, addr) || !readNumber(message, len) || !readNumber(message, device) ||
        addr > std::numeric_limits<uintptr_t>::max() || len > std::numeric_limits<size_t>::max()) {
        return false;
    }
    desc = {addr, len, device};
    return true;
}

inline bool
readMemory(std::string_view &message, nixl_mem_t &mem) {
    uint64_t type = 0;
    if (!readNumber(message, type) || (type != DRAM_SEG && type != VRAM_SEG)) {
        return false;
    }
    mem = static_cast<nixl_mem_t>(type);
    return true;
}

inline bool
readString(std::string_view &message, std::string &value) {
    uint64_t size = 0;
    if (!readNumber(message, size) || size > message.size()) {
        return false;
    }
    value.assign(message.substr(0, size));
    message.remove_prefix(size);
    return true;
}

inline nixl_blob_t
messageHeader(char kind, uint64_t id) {
    nixl_blob_t message(operations_prefix);
    message.push_back(kind);
    appendNumber(message, id);
    return message;
}

inline nixl_blob_t
serialize(const writeStart &start) {
    auto msg = messageHeader('S', start.id);
    appendNumber(msg, start.chunks);
    appendNumber(msg, start.slotBytes);
    appendNumber(msg, start.mem);
    appendString(msg, start.codec);
    appendString(msg, start.parameters);
    return msg;
}

inline nixl_blob_t
serialize(const postedChunk &posted) {
    auto msg = messageHeader(posted.read ? 'p' : 'P', posted.id);
    appendNumber(msg, posted.index);
    appendDesc(msg, posted.destination);
    appendNumber(msg, posted.wireBytes);
    appendNumber(msg, posted.raw);
    return msg;
}

inline nixl_blob_t
serialize(const writeDone &done) {
    auto msg = messageHeader('W', done.id);
    appendNumber(msg, static_cast<uint64_t>(-static_cast<int64_t>(done.status)));
    return msg;
}

inline nixl_blob_t
serialize(const writeDelete &remove) {
    return messageHeader('D', remove.id);
}

inline nixl_blob_t
serialize(const readQuery &query) {
    auto msg = messageHeader('R', query.id);
    appendNumber(msg, query.chunks);
    appendNumber(msg, query.slotBytes);
    appendNumber(msg, query.stride);
    appendNumber(msg, query.sourceMem);
    appendNumber(msg, query.destinationMem);
    appendString(msg, query.codec);
    appendString(msg, query.parameters);
    appendNumber(msg, query.pairs.size());
    for (const auto &pair : query.pairs) {
        appendDesc(msg, pair.source);
        appendDesc(msg, pair.destination);
    }
    return msg;
}

inline nixl_blob_t
serialize(const readReject &reject) {
    auto msg = messageHeader('N', reject.id);
    appendNumber(msg, static_cast<uint64_t>(-static_cast<int64_t>(reject.status)));
    return msg;
}

inline nixl_blob_t
serialize(const readAbort &abort) {
    return messageHeader('A', abort.id);
}

inline nixl_blob_t
serialize(const readAbortAck &ack) {
    return messageHeader('K', ack.id);
}

inline std::optional<readQuery>
parseReadQuery(std::string_view msg, uint64_t id) {
    readQuery query{id, 0, 0, 0, DRAM_SEG, DRAM_SEG, {}, {}, {}};
    uint64_t pairs = 0;
    constexpr size_t pair_bytes = 6 * sizeof(uint64_t);
    if (!readNumber(msg, query.chunks) || !readNumber(msg, query.slotBytes) ||
        !readNumber(msg, query.stride) || !readMemory(msg, query.sourceMem) ||
        !readMemory(msg, query.destinationMem) || !readString(msg, query.codec) ||
        !readString(msg, query.parameters) || !readNumber(msg, pairs) ||
        pairs > msg.size() / pair_bytes || pairs > std::numeric_limits<int>::max()) {
        return std::nullopt;
    }
    query.pairs.reserve(pairs);
    for (size_t i = 0; i < pairs; ++i) {
        auto &pair = query.pairs.emplace_back();
        if (!readDesc(msg, pair.source) || !readDesc(msg, pair.destination)) {
            return std::nullopt;
        }
    }
    return msg.empty() ? std::optional(std::move(query)) : std::nullopt;
}

inline std::optional<symmetric_message_t>
parseSymmetricMessage(std::string_view msg) {
    if (!msg.starts_with(operations_prefix) || msg.size() <= operations_prefix.size()) {
        return std::nullopt;
    }
    msg.remove_prefix(operations_prefix.size());
    const char kind = msg.front();
    msg.remove_prefix(1);
    uint64_t id = 0;
    if (!readNumber(msg, id) || id == 0) {
        return std::nullopt;
    }

    if (kind == 'S') {
        writeStart start{id, 0, 0, DRAM_SEG, {}, {}};
        if (readNumber(msg, start.chunks) && readNumber(msg, start.slotBytes) &&
            readMemory(msg, start.mem) && readString(msg, start.codec) &&
            readString(msg, start.parameters) && msg.empty()) {
            return start;
        }
    } else if (kind == 'P' || kind == 'p') {
        postedChunk posted{id, 0, {}, 0, false, kind == 'p'};
        uint64_t raw = 0;
        if (readNumber(msg, posted.index) && readDesc(msg, posted.destination) &&
            readNumber(msg, posted.wireBytes) && readNumber(msg, raw) && raw <= 1 && msg.empty()) {
            posted.raw = raw != 0;
            return posted;
        }
    } else if (kind == 'W' || kind == 'N') {
        uint64_t status = 0;
        if (readNumber(msg, status) && status <= -static_cast<int>(NIXL_ERR_NO_TELEMETRY) &&
            msg.empty()) {
            const auto decoded = static_cast<nixl_status_t>(-static_cast<int>(status));
            if (kind == 'W') {
                return writeDone{id, decoded};
            }
            if (decoded != NIXL_SUCCESS) {
                return readReject{id, decoded};
            }
        }
    } else if (kind == 'R') {
        if (auto query = parseReadQuery(msg, id)) {
            return std::move(*query);
        }
    } else if (msg.empty()) {
        switch (kind) {
        case 'D':
            return writeDelete{id};
        case 'A':
            return readAbort{id};
        case 'K':
            return readAbortAck{id};
        default:
            break;
        }
    }
    return std::nullopt;
}

} // namespace nixlOperations

#endif
