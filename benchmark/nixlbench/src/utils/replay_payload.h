/*
 * SPDX-FileCopyrightText: Copyright (c) 2027 Filipe Oliveira. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace nixlbench {
using Payload = std::vector<uint8_t>;

inline Payload
readPayload(const std::string &path, size_t block_size, size_t count, size_t capacity) {
    if (!block_size || !count || count > capacity / block_size ||
        count > static_cast<size_t>(std::numeric_limits<std::streamsize>::max()) / block_size) {
        throw std::invalid_argument("payload geometry exceeds local buffer or stream limits");
    }
    const auto length = static_cast<std::streamsize>(count * block_size);
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input || input.tellg() != length || !input.seekg(0)) {
        throw std::runtime_error("expected a readable payload with exactly one full batch");
    }
    Payload data(length);
    if (!input.read(reinterpret_cast<char *>(data.data()), length) ||
        input.peek() != std::char_traits<char>::eof() || input.bad()) {
        throw std::runtime_error("payload read failed or size changed");
    }
    return data;
}

inline uint64_t
payloadFingerprint(std::span<const uint8_t> bytes) {
    // Diagnostic FNV-1a only. Replay correctness requires comparing the complete buffers.
    uint64_t hash = 14695981039346656037ULL;
    for (auto byte : bytes) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}

inline Payload
initialPayload(const Payload &data, bool initiator, bool write) {
    Payload result(data);
    if (initiator != write) {
        for (auto &byte : result) {
            byte ^= 0xff;
        }
    }
    return result;
}

inline void
verifyPayload(const Payload &expected, std::span<const uint8_t> actual) {
    if (actual.size() != expected.size()) {
        throw std::runtime_error("payload length mismatch");
    }
    const auto mismatch = std::mismatch(expected.begin(), expected.end(), actual.begin());
    if (mismatch.first != expected.end()) {
        throw std::runtime_error("payload mismatch at byte " +
                                 std::to_string(mismatch.first - expected.begin()));
    }
}
} // namespace nixlbench
