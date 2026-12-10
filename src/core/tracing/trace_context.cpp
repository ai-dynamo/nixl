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
#include <algorithm>
#include <cmath>

#include "common/uuid_v4.h"
#include "trace_context.h"

namespace {
constexpr std::uint8_t supported_trace_flags = 0x03;
constexpr std::size_t wire_flags_offset = 1;
constexpr std::size_t wire_trace_id_offset = 2;
constexpr std::size_t wire_span_id_offset = 18;
constexpr std::size_t trace_id_randomness_bytes = 7;
constexpr double two_pow_56 = 0x1p56;

template<std::size_t Size>
[[nodiscard]] bool
isAllZero(const std::array<std::uint8_t, Size> &bytes) noexcept {
    return std::all_of(bytes.begin(), bytes.end(), [](std::uint8_t byte) { return byte == 0; });
}

[[nodiscard]] std::uint64_t
traceIdRandomness(const nixl::trace::TraceContext &context) noexcept {
    std::uint64_t result = 0;
    for (auto index = context.traceId->size() - trace_id_randomness_bytes;
         index < context.traceId->size();
         ++index) {
        result = (result << 8) | (*context.traceId)[index];
    }
    return result;
}

void
systemRandomBytes(std::span<std::uint8_t> output) {
    nixl::generateRandomBytes(output.data(), output.size());
}

void
generateInto(nixl::trace::TraceContext &context, double sample_ratio) {
    do {
        systemRandomBytes(*context.traceId);
    } while (isAllZero(*context.traceId));

    do {
        systemRandomBytes(*context.spanId);
    } while (isAllZero(*context.spanId));

    context.flags = 0x02;
    if (nixl::trace::sampledByRatio(context, sample_ratio)) {
        context.flags |= nixl::trace::sampledTraceFlag;
    }
}

void
appendByte(std::string &result, std::uint8_t value) {
    constexpr std::array<char, 16> hex{
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'};
    result.push_back(hex[value >> 4]);
    result.push_back(hex[value & 0x0f]);
}
} // namespace

std::string
nixl::trace::formatTraceparent(const nixl::trace::TraceContext &context) {
    if (!context.valid()) {
        return {};
    }

    std::string result;
    result.reserve(55);
    result.append("00-");
    for (const auto byte : *context.traceId) {
        appendByte(result, byte);
    }
    result.push_back('-');
    for (const auto byte : *context.spanId) {
        appendByte(result, byte);
    }
    result.push_back('-');
    appendByte(result, context.flags & supported_trace_flags);
    return result;
}

std::optional<std::size_t>
nixl::trace::encodeTraceContext(const nixl::trace::TraceContext &context,
                                std::span<std::uint8_t> buffer) {
    if (!context.valid() || buffer.size() < nixl::trace::traceContextWireSize) {
        return std::nullopt;
    }

    buffer[0] = nixl::trace::traceContextWireVersion;
    buffer[wire_flags_offset] = context.flags & supported_trace_flags;
    std::copy(context.traceId->begin(),
              context.traceId->end(),
              buffer.begin() + static_cast<std::ptrdiff_t>(wire_trace_id_offset));
    std::copy(context.spanId->begin(),
              context.spanId->end(),
              buffer.begin() + static_cast<std::ptrdiff_t>(wire_span_id_offset));
    return nixl::trace::traceContextWireSize;
}

nixl::trace::WireDecodeResult
nixl::trace::decodeTraceContext(std::span<const std::uint8_t> buffer,
                                nixl::trace::TraceContext &context) {
    if (buffer.empty()) {
        return nixl::trace::WireDecodeResult::Malformed;
    }
    if (buffer[0] != nixl::trace::traceContextWireVersion) {
        return nixl::trace::WireDecodeResult::UnknownVersion;
    }
    if (buffer.size() != nixl::trace::traceContextWireSize) {
        return nixl::trace::WireDecodeResult::Malformed;
    }

    context.flags = buffer[wire_flags_offset] & supported_trace_flags;
    std::copy_n(buffer.begin() + static_cast<std::ptrdiff_t>(wire_trace_id_offset),
                context.traceId->size(),
                context.traceId->begin());
    std::copy_n(buffer.begin() + static_cast<std::ptrdiff_t>(wire_span_id_offset),
                context.spanId->size(),
                context.spanId->begin());
    if (!context.valid()) {
        return nixl::trace::WireDecodeResult::Malformed;
    }

    context.parentSpanId = nixl::trace::SpanId{};
    return nixl::trace::WireDecodeResult::Ok;
}

bool
nixl::trace::sampledByRatio(const nixl::trace::TraceContext &context, double ratio) noexcept {
    if (!context.valid() || !(ratio > 0.0)) {
        return false;
    }

    if (ratio >= 1.0) {
        return true;
    }

    const double kept = std::round(ratio * two_pow_56);
    // Subtract in integers: (1 - ratio) * two_pow_56 rounds to two_pow_56 for
    // every ratio below 2^-53, which would turn small probabilities into never.
    const auto threshold =
        static_cast<std::uint64_t>(two_pow_56) - static_cast<std::uint64_t>(kept);
    return traceIdRandomness(context) >= threshold;
}

nixl::trace::TraceContext
nixl::trace::generateTraceContext(double sample_ratio) {
    nixl::trace::TraceContext context;
    generateInto(context, sample_ratio);
    return context;
}
