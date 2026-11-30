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

#ifndef NIXL_TEST_GTEST_UNIT_NVCOMP_FRAME_READER_H
#define NIXL_TEST_GTEST_UNIT_NVCOMP_FRAME_READER_H

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace nixl::nvcomp::test {

struct phaseView {
    size_t end;
    size_t plainBytes;
    unsigned int action;
};

inline uint64_t
readLe(std::span<const uint8_t> bytes) {
    uint64_t result = 0;
    for (size_t i = 0; i < bytes.size(); ++i) {
        result |= uint64_t{bytes[i]} << (8 * i);
    }
    return result;
}

// Deliberately uses wire offsets, rather than the encoder's structs or size helpers.
inline std::optional<phaseView>
readPhase(std::span<const uint8_t> wire, size_t start, size_t remaining_plain_bytes) {
    if (start % 16 != 0 || start > wire.size() || wire.size() - start < 32) {
        return std::nullopt;
    }
    const auto phase = wire.subspan(start);
    if (phase[0] != 'N' || phase[1] != 'X' || phase[2] != 'N' || phase[3] != 'V' ||
        readLe(phase.subspan(4, 2)) != 1) {
        return std::nullopt;
    }
    const auto action = readLe(phase.subspan(6, 2));
    const auto payload = readLe(phase.subspan(8, 8));
    const auto plain = readLe(phase.subspan(16, 8));
    const auto chunks = readLe(phase.subspan(24, 8));
    if (plain == 0 || plain > remaining_plain_bytes || chunks > (phase.size() - 32) / 16 ||
        payload > phase.size() - 32 - chunks * 16) {
        return std::nullopt;
    }
    if (action == 0) {
        constexpr size_t max_compressed_bytes = 96 * 1024;
        if (chunks != (plain + 65535) / 65536) {
            return std::nullopt;
        }
        size_t payload_end = 0;
        for (size_t i = 0; i < chunks; ++i) {
            const auto offset = readLe(phase.subspan(32 + 8 * i, 8));
            const auto size = readLe(phase.subspan(32 + 8 * (chunks + i), 8));
            if (offset != (payload_end + 15) / 16 * 16 || size == 0 || offset > payload ||
                size > max_compressed_bytes || size > payload - offset) {
                return std::nullopt;
            }
            payload_end = offset + size;
        }
        if (payload_end != payload) {
            return std::nullopt;
        }
    } else if (action != 1 || chunks != 0 || plain != payload) {
        return std::nullopt;
    }
    return phaseView{start + 32 + chunks * 16 + payload, plain, static_cast<unsigned int>(action)};
}

} // namespace nixl::nvcomp::test

#endif
