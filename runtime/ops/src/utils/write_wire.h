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
#ifndef NIXL_RUNTIME_OPS_SRC_UTILS_WRITE_WIRE_H
#define NIXL_RUNTIME_OPS_SRC_UTILS_WRITE_WIRE_H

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
};

struct writeDone {
    uint64_t id;
    nixl_status_t status;
};

struct writeDelete {
    uint64_t id;
};

using write_message_t = std::variant<writeStart, postedChunk, writeDone, writeDelete>;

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
    appendNumber(msg, start.codec.size());
    msg += start.codec;
    appendNumber(msg, start.parameters.size());
    msg += start.parameters;
    return msg;
}

inline nixl_blob_t
serialize(const postedChunk &posted) {
    auto msg = messageHeader('P', posted.id);
    appendNumber(msg, posted.index);
    appendNumber(msg, posted.destination.addr);
    appendNumber(msg, posted.destination.len);
    appendNumber(msg, posted.destination.devId);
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

inline std::optional<write_message_t>
parseWriteMessage(std::string_view msg) {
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
        uint64_t mem = 0;
        if (readNumber(msg, start.chunks) && readNumber(msg, start.slotBytes) &&
            readNumber(msg, mem) && (mem == DRAM_SEG || mem == VRAM_SEG) &&
            readString(msg, start.codec) && readString(msg, start.parameters) && msg.empty()) {
            start.mem = static_cast<nixl_mem_t>(mem);
            return start;
        }
    } else if (kind == 'P') {
        uint64_t index = 0, addr = 0, len = 0, device = 0, bytes = 0, raw = 0;
        if (readNumber(msg, index) && readNumber(msg, addr) && readNumber(msg, len) &&
            readNumber(msg, device) && readNumber(msg, bytes) && readNumber(msg, raw) &&
            addr <= std::numeric_limits<uintptr_t>::max() &&
            len <= std::numeric_limits<size_t>::max() && raw <= 1 && msg.empty()) {
            return postedChunk{id, index, {addr, len, device}, bytes, raw != 0};
        }
    } else if (kind == 'W') {
        uint64_t status = 0;
        if (readNumber(msg, status) && status <= -static_cast<int>(NIXL_ERR_NO_TELEMETRY) &&
            msg.empty()) {
            return writeDone{id, static_cast<nixl_status_t>(-static_cast<int>(status))};
        }
    } else if (kind == 'D' && msg.empty()) {
        return writeDelete{id};
    }
    return std::nullopt;
}

} // namespace nixlOperations

#endif
