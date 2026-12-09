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
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "common.h"
#include "tracing/core/random_generator.h"
#include "tracing/core/trace.h"
#include "tracing/core/trace_config.h"
#include "tracing/core/trace_context.h"

constexpr char kCanonicalTraceparent[] = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";

namespace {

constexpr std::array<std::uint8_t, nixl::trace::traceContextWireSize> kCanonicalWireRecord{
    0x01, 0x01, 0x4b, 0xf9, 0x2f, 0x35, 0x77, 0xb3, 0x4d, 0xa6, 0xa3, 0xce, 0x92,
    0x9d, 0x0e, 0x0e, 0x47, 0x36, 0x00, 0xf0, 0x67, 0xaa, 0x0b, 0xa9, 0x02, 0xb7};

[[nodiscard]] nixl::trace::TraceContext
canonicalContext() {
    const auto context = nixl::trace::parseTraceparent(kCanonicalTraceparent);
    return context.value();
}

// Fills the trailing bytes the sampling decision is derived from, keeping the
// trace id non-zero (hence valid) through a leading byte those bytes exclude.
[[nodiscard]] nixl::trace::TraceContext
contextWithTraceIdRandomness(std::uint8_t randomness_byte) {
    nixl::trace::TraceContext context;
    context.traceId->fill(randomness_byte);
    (*context.traceId)[0] = 0x01;
    context.spanId->fill(0x01);
    context.flags = 0x02;
    return context;
}

// Writes an exact 56-bit randomness value, for the boundary cases where the
// decision turns on a single value rather than on a whole byte pattern.
[[nodiscard]] nixl::trace::TraceContext
contextWithRandomnessValue(std::uint64_t randomness) {
    auto context = contextWithTraceIdRandomness(0x00);
    for (std::size_t index = 0; index < 7; ++index) {
        (*context.traceId)[context.traceId->size() - 1 - index] =
            static_cast<std::uint8_t>(randomness >> (8 * index));
    }
    return context;
}

[[nodiscard]] nixl::trace::TraceContext
drawContext(double sample_ratio) {
    const nixl::trace::CompositeTracer tracer{
        std::vector<std::unique_ptr<nixl::trace::TraceBackend>>{}, sample_ratio};
    return nixl::trace::generateRequestIdentity(&tracer).context;
}

std::size_t refill_count = 0;
bool fail_next_refill = false;

void
countingRefill(std::span<std::uint8_t> bytes) {
    ++refill_count;
    if (std::exchange(fail_next_refill, false)) {
        std::ranges::fill(bytes, std::uint8_t{0xff});
        throw std::runtime_error("refill failed");
    }
    std::iota(bytes.begin(), bytes.end(), std::uint8_t{0});
}

[[nodiscard]] nixl::trace::RandomGenerator
countingGenerator() {
    refill_count = 0;
    fail_next_refill = false;
    return nixl::trace::RandomGenerator{countingRefill};
}

} // namespace

TEST(TraceContext, ParsesAndFormatsCanonicalTraceparent) {
    const auto context = nixl::trace::parseTraceparent(kCanonicalTraceparent);

    ASSERT_TRUE(context.has_value());
    EXPECT_TRUE(context->valid());
    EXPECT_EQ(nixl::trace::formatTraceparent(*context), kCanonicalTraceparent);
}

TEST(TraceContext, RejectsUppercaseHex) {
    std::string value = kCanonicalTraceparent;
    value[4] = 'B';
    EXPECT_FALSE(nixl::trace::parseTraceparent(value).has_value());

    value = kCanonicalTraceparent;
    value[38] = 'F';
    EXPECT_FALSE(nixl::trace::parseTraceparent(value).has_value());

    value = kCanonicalTraceparent;
    value[53] = 'A';
    EXPECT_FALSE(nixl::trace::parseTraceparent(value).has_value());
}

TEST(TraceContext, RejectsInvalidLengths) {
    const std::string canonical = kCanonicalTraceparent;

    EXPECT_FALSE(nixl::trace::parseTraceparent(canonical.substr(1)).has_value());
    EXPECT_FALSE(nixl::trace::parseTraceparent(canonical + "0").has_value());
}

TEST(TraceContext, RejectsInvalidSeparators) {
    std::string value = kCanonicalTraceparent;
    value[2] = ':';
    EXPECT_FALSE(nixl::trace::parseTraceparent(value).has_value());

    value = kCanonicalTraceparent;
    value[35] = ':';
    EXPECT_FALSE(nixl::trace::parseTraceparent(value).has_value());

    value = kCanonicalTraceparent;
    value[52] = ':';
    EXPECT_FALSE(nixl::trace::parseTraceparent(value).has_value());
}

TEST(TraceContext, RejectsInvalidHex) {
    for (const std::size_t offset : {3u, 36u, 53u}) {
        std::string value = kCanonicalTraceparent;
        value[offset] = 'g';
        EXPECT_FALSE(nixl::trace::parseTraceparent(value).has_value());
    }
}

TEST(TraceContext, RejectsUnsupportedVersion) {
    std::string value = kCanonicalTraceparent;
    value[1] = '1';

    EXPECT_FALSE(nixl::trace::parseTraceparent(value).has_value());
}

TEST(TraceContext, RejectsZeroTraceId) {
    EXPECT_FALSE(
        nixl::trace::parseTraceparent("00-00000000000000000000000000000000-00f067aa0ba902b7-01")
            .has_value());
}

TEST(TraceContext, RejectsZeroSpanId) {
    EXPECT_FALSE(
        nixl::trace::parseTraceparent("00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01")
            .has_value());
}

TEST(TraceContext, PreservesFlagsAndNormalizesOutput) {
    const auto sampled =
        nixl::trace::parseTraceparent("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-ff");
    const auto unsampled =
        nixl::trace::parseTraceparent("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-fe");

    ASSERT_TRUE(sampled.has_value());
    ASSERT_TRUE(unsampled.has_value());
    EXPECT_EQ(sampled->flags, 0xff);
    EXPECT_TRUE(sampled->sampled());
    EXPECT_EQ(unsampled->flags, 0xfe);
    EXPECT_FALSE(unsampled->sampled());
    EXPECT_EQ(nixl::trace::formatTraceparent(*sampled),
              "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-03");
    EXPECT_EQ(nixl::trace::formatTraceparent(*unsampled),
              "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-02");

    auto with_reserved_flags = *sampled;
    with_reserved_flags.flags = 0xff;
    EXPECT_EQ(nixl::trace::formatTraceparent(with_reserved_flags),
              "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-03");
}

TEST(TraceContext, RoundTripsFixedContextWithoutFieldDrift) {
    nixl::trace::TraceContext expected;
    *expected.traceId = {0x4b,
                         0xf9,
                         0x2f,
                         0x35,
                         0x77,
                         0xb3,
                         0x4d,
                         0xa6,
                         0xa3,
                         0xce,
                         0x92,
                         0x9d,
                         0x0e,
                         0x0e,
                         0x47,
                         0x36};
    *expected.spanId = {0x00, 0xf0, 0x67, 0xaa, 0x0b, 0xa9, 0x02, 0xb7};
    expected.flags = 0x03;

    const auto parsed = nixl::trace::parseTraceparent(nixl::trace::formatTraceparent(expected));

    ASSERT_TRUE(parsed.has_value());
    EXPECT_EQ(parsed->traceId, expected.traceId);
    EXPECT_EQ(parsed->spanId, expected.spanId);
    EXPECT_EQ(parsed->flags, expected.flags);
}

TEST(TraceContext, InvalidContextHasNoTextRepresentation) {
    EXPECT_TRUE(nixl::trace::formatTraceparent({}).empty());
}

TEST(TraceContext, GeneratesDistinctValidContexts) {
    std::set<std::string> generated;
    constexpr std::size_t count = 64;

    for (std::size_t index = 0; index < count; ++index) {
        const auto context = drawContext(1.0);
        EXPECT_TRUE(context.valid());
        EXPECT_EQ(context.flags, 0x03);
        EXPECT_TRUE(context.sampled());
        generated.insert(nixl::trace::formatTraceparent(context));
    }

    EXPECT_EQ(generated.size(), count);
}

// Pins the byte layout: version first, then flags, then trace id and span id in
// big-endian order. A dropped version byte, a reversed id, or a shifted offset
// all change these bytes.
TEST(TraceContext, EncodesCanonicalContextToFixedBytes) {
    std::array<std::uint8_t, nixl::trace::traceContextWireSize> buffer{};

    ASSERT_EQ(nixl::trace::encodeTraceContext(canonicalContext(), buffer),
              nixl::trace::traceContextWireSize);
    EXPECT_EQ(buffer, kCanonicalWireRecord);
}

TEST(TraceContext, EncodeLeavesTrailingBytesUntouched) {
    constexpr std::uint8_t canary = 0xAA;
    std::array<std::uint8_t, nixl::trace::traceContextWireSize + 6> buffer{};
    buffer.fill(canary);

    const auto written = nixl::trace::encodeTraceContext(canonicalContext(), buffer);
    ASSERT_EQ(written, nixl::trace::traceContextWireSize);

    for (std::size_t index = *written; index < buffer.size(); ++index) {
        EXPECT_EQ(buffer[index], canary) << "index " << index;
    }
}

// Sentinel-filled rather than zeroed, so an implementation that clears the
// buffer before rejecting cannot pass.
TEST(TraceContext, RefusesToEncodeInvalidContextOrShortBuffer) {
    std::array<std::uint8_t, nixl::trace::traceContextWireSize> buffer{};
    buffer.fill(0x5a);
    const auto untouched = buffer;
    EXPECT_EQ(nixl::trace::encodeTraceContext(nixl::trace::TraceContext{}, buffer), std::nullopt);
    EXPECT_EQ(buffer, untouched);

    std::array<std::uint8_t, nixl::trace::traceContextWireSize - 1> short_buffer{};
    short_buffer.fill(0xa5);
    const auto short_untouched = short_buffer;
    EXPECT_EQ(nixl::trace::encodeTraceContext(canonicalContext(), short_buffer), std::nullopt);
    EXPECT_EQ(short_buffer, short_untouched);
}

TEST(TraceContext, RoundTripsThroughWireRecord) {
    nixl::trace::TraceContext minimal;
    (*minimal.traceId)[15] = 0x01;
    (*minimal.spanId)[7] = 0x01;
    minimal.flags = 0x03;

    nixl::trace::TraceContext maximal;
    maximal.traceId->fill(0xff);
    maximal.spanId->fill(0xff);
    maximal.flags = 0x01;

    for (const auto &expected : {canonicalContext(), drawContext(1.0), minimal, maximal}) {
        std::array<std::uint8_t, nixl::trace::traceContextWireSize> buffer{};
        ASSERT_TRUE(nixl::trace::encodeTraceContext(expected, buffer).has_value());

        nixl::trace::TraceContext decoded;
        ASSERT_EQ(nixl::trace::decodeTraceContext(buffer, decoded),
                  nixl::trace::WireDecodeResult::Ok);
        EXPECT_EQ(decoded.traceId, expected.traceId);
        EXPECT_EQ(decoded.spanId, expected.spanId);
        EXPECT_EQ(decoded.flags, expected.flags);
    }
}

TEST(TraceContext, WireAndTextFormsAgree) {
    auto expected = drawContext(1.0);
    expected.flags |= 0x01;

    std::array<std::uint8_t, nixl::trace::traceContextWireSize> buffer{};
    ASSERT_TRUE(nixl::trace::encodeTraceContext(expected, buffer).has_value());
    nixl::trace::TraceContext from_wire;
    ASSERT_EQ(nixl::trace::decodeTraceContext(buffer, from_wire),
              nixl::trace::WireDecodeResult::Ok);

    const auto from_text = nixl::trace::parseTraceparent(nixl::trace::formatTraceparent(expected));

    ASSERT_TRUE(from_text.has_value());
    EXPECT_EQ(from_wire.traceId, from_text->traceId);
    EXPECT_EQ(from_wire.spanId, from_text->spanId);
    EXPECT_EQ(from_wire.flags, from_text->flags);
}

// A later peer's record must be skippable without the caller losing the context
// it already had, which is what an append-only carrier relies on.
TEST(TraceContext, SkipsUnknownVersionWithoutTouchingContext) {
    auto buffer = kCanonicalWireRecord;
    buffer[0] = nixl::trace::traceContextWireVersion + 1;

    auto context = drawContext(1.0);
    const auto untouched = context;

    EXPECT_EQ(nixl::trace::decodeTraceContext(buffer, context),
              nixl::trace::WireDecodeResult::UnknownVersion);
    EXPECT_EQ(context.traceId, untouched.traceId);
    EXPECT_EQ(context.spanId, untouched.spanId);
    EXPECT_EQ(context.flags, untouched.flags);
}

TEST(TraceContext, RejectsTruncatedRecords) {
    for (std::size_t length = 0; length < nixl::trace::traceContextWireSize; ++length) {
        nixl::trace::TraceContext decoded;
        const std::span<const std::uint8_t> truncated{kCanonicalWireRecord.data(), length};

        EXPECT_EQ(nixl::trace::decodeTraceContext(truncated, decoded),
                  nixl::trace::WireDecodeResult::Malformed)
            << "length " << length;
    }
}

TEST(TraceContext, RejectsOversizedRecord) {
    std::vector<std::uint8_t> buffer(kCanonicalWireRecord.begin(), kCanonicalWireRecord.end());
    buffer.push_back(0x00);

    nixl::trace::TraceContext decoded;
    EXPECT_EQ(nixl::trace::decodeTraceContext(buffer, decoded),
              nixl::trace::WireDecodeResult::Malformed);
}

TEST(TraceContext, RejectsZeroIdsOnDecode) {
    auto zero_trace = kCanonicalWireRecord;
    std::fill(zero_trace.begin() + 2, zero_trace.begin() + 18, 0x00);

    auto zero_span = kCanonicalWireRecord;
    std::fill(zero_span.begin() + 18, zero_span.end(), 0x00);

    for (const auto &buffer : {zero_trace, zero_span}) {
        nixl::trace::TraceContext decoded;
        EXPECT_EQ(nixl::trace::decodeTraceContext(buffer, decoded),
                  nixl::trace::WireDecodeResult::Malformed);
    }
}

TEST(TraceContext, DecodeClearsAStaleParentSpanId) {
    nixl::trace::TraceContext decoded;
    decoded.parentSpanId->fill(0x7c);

    ASSERT_EQ(nixl::trace::decodeTraceContext(kCanonicalWireRecord, decoded),
              nixl::trace::WireDecodeResult::Ok);
    EXPECT_EQ(decoded.parentSpanId, nixl::trace::SpanId{});
}

TEST(TraceContext, DropsReservedFlagBitsAcrossWireRoundTrip) {
    auto context = canonicalContext();
    context.flags = 0xff;

    std::array<std::uint8_t, nixl::trace::traceContextWireSize> buffer{};
    ASSERT_TRUE(nixl::trace::encodeTraceContext(context, buffer).has_value());
    EXPECT_EQ(buffer[1], 0x03);

    nixl::trace::TraceContext decoded;
    ASSERT_EQ(nixl::trace::decodeTraceContext(buffer, decoded), nixl::trace::WireDecodeResult::Ok);
    EXPECT_EQ(decoded.flags, 0x03);
}

// A peer's record reaches the decoder without passing through the encoder, so
// its reserved bits are only dropped if decoding masks them itself.
TEST(TraceContext, NormalizesReservedFlagBitsFromRawRecord) {
    auto buffer = kCanonicalWireRecord;
    buffer[1] = 0xff;

    nixl::trace::TraceContext decoded;
    ASSERT_EQ(nixl::trace::decodeTraceContext(buffer, decoded), nixl::trace::WireDecodeResult::Ok);
    EXPECT_EQ(decoded.flags, 0x03);
    EXPECT_TRUE(decoded.sampled());
}

TEST(TraceContext, SampleRatioBoundsDecideEverythingOrNothing) {
    for (std::size_t index = 0; index < 32; ++index) {
        const auto context = drawContext(1.0);
        EXPECT_FALSE(nixl::trace::sampledByRatio(context, 0.0));
        EXPECT_TRUE(nixl::trace::sampledByRatio(context, 1.0));
        // Configuration rejects these, but the function takes any double, and
        // scaling one past 1 would wrap the unsigned threshold to "never".
        EXPECT_TRUE(nixl::trace::sampledByRatio(context, 2.0));
        EXPECT_FALSE(nixl::trace::sampledByRatio(context, -1.0));
    }
}

// The kept half is the top one, so the highest randomness survives the smallest
// ratio and a downstream sampler keeps a subset rather than a disjoint set.
TEST(TraceContext, FractionalRatioKeepsHighestRandomness) {
    EXPECT_FALSE(nixl::trace::sampledByRatio(contextWithTraceIdRandomness(0x00), 0.5));
    EXPECT_TRUE(nixl::trace::sampledByRatio(contextWithTraceIdRandomness(0xff), 0.5));

    const auto maximal = contextWithTraceIdRandomness(0xff);
    EXPECT_TRUE(nixl::trace::sampledByRatio(maximal, 0.5));
    EXPECT_TRUE(nixl::trace::sampledByRatio(maximal, 0.001));
}

// Ratios below 2^-53 are where computing the threshold as (1 - ratio) * 2^56 in
// floating point collapses to "never", so the smallest usable ones are pinned.
TEST(TraceContext, RatioBelowDoublePrecisionStillSamplesHighestRandomness) {
    EXPECT_TRUE(
        nixl::trace::sampledByRatio(contextWithTraceIdRandomness(0xff), std::ldexp(1.0, -54)));
}

// 2^-56 is the smallest probability 56 bits can express: exactly one randomness
// value out of the 2^56, which must be the largest one for the top-fraction
// rule to hold.
TEST(TraceContext, MinimumRatioSamplesOnlyMaximalRandomness) {
    constexpr std::uint64_t maximal = (std::uint64_t{1} << 56) - 1;
    const double minimum = std::ldexp(1.0, -56);

    EXPECT_TRUE(nixl::trace::sampledByRatio(contextWithRandomnessValue(maximal), minimum));
    EXPECT_FALSE(nixl::trace::sampledByRatio(contextWithRandomnessValue(maximal - 1), minimum));
}

// OpenTelemetry scales the ratio with round-to-nearest, not truncation, which
// only shows up where ratio * 2^56 lands between two integers.
TEST(TraceContext, RatioScalesToNearestNotTowardZero) {
    constexpr std::uint64_t second_highest = (std::uint64_t{1} << 56) - 2;

    EXPECT_TRUE(nixl::trace::sampledByRatio(contextWithRandomnessValue(second_highest),
                                            std::ldexp(1.6, -56)));
    EXPECT_FALSE(nixl::trace::sampledByRatio(contextWithRandomnessValue(second_highest),
                                             std::ldexp(1.4, -56)));
}

// What a low ratio keeps, a higher one keeps too: the property that lets a
// second stage thin an already-sampled stream instead of emptying it.
TEST(TraceContext, LowerRatioKeepsSubsetOfHigherRatio) {
    for (std::size_t index = 0; index < 256; ++index) {
        const auto context = drawContext(1.0);
        if (!nixl::trace::sampledByRatio(context, 0.25)) {
            continue;
        }
        EXPECT_TRUE(nixl::trace::sampledByRatio(context, 0.5));
        EXPECT_TRUE(nixl::trace::sampledByRatio(context, 1.0));
    }
}

// The random flag generated contexts set covers only the trailing 7 bytes, so
// a peer's non-random leading prefix must not move the decision.
TEST(TraceContext, SampleDecisionIgnoresLeadingTraceIdBytes) {
    const auto context = contextWithTraceIdRandomness(0xff);
    auto prefixed = context;
    std::fill(prefixed.traceId->begin(), prefixed.traceId->end() - 7, 0x00);

    ASSERT_TRUE(prefixed.valid());
    EXPECT_EQ(nixl::trace::sampledByRatio(prefixed, 0.5),
              nixl::trace::sampledByRatio(context, 0.5));
    EXPECT_TRUE(nixl::trace::sampledByRatio(prefixed, 0.5));
}

TEST(TraceContext, FractionalRatioProducesBothOutcomes) {
    bool sampled_seen = false;
    bool unsampled_seen = false;

    for (std::size_t index = 0; index < 512 && !(sampled_seen && unsampled_seen); ++index) {
        if (drawContext(0.5).sampled()) {
            sampled_seen = true;
        } else {
            unsampled_seen = true;
        }
    }

    EXPECT_TRUE(sampled_seen);
    EXPECT_TRUE(unsampled_seen);
}

TEST(TraceContext, SampleDecisionIsStableAndIgnoresSpanId) {
    const auto context = canonicalContext();
    const bool decision = nixl::trace::sampledByRatio(context, 0.5);

    EXPECT_EQ(nixl::trace::sampledByRatio(context, 0.5), decision);

    auto span_changed = context;
    (*span_changed.spanId)[0] ^= 0xff;
    EXPECT_EQ(nixl::trace::sampledByRatio(span_changed, 0.5), decision);
}

TEST(TraceContext, InvalidContextIsNeverSampled) {
    EXPECT_FALSE(nixl::trace::sampledByRatio(nixl::trace::TraceContext{}, 1.0));
}

TEST(TraceContext, GeneratedContextCarriesSampledFlag) {
    const auto sampled = drawContext(1.0);
    EXPECT_EQ(sampled.flags, 0x03);
    EXPECT_TRUE(sampled.sampled());

    EXPECT_FALSE(drawContext(0.0).valid());
}

TEST(TraceContext, SampleRatioIsOnWhenUnset) {
    gtest::ScopedEnv env;
    env.unsetVar(std::string(nixl::trace::traceSampleRatioVar));
    env.unsetVar(std::string(nixl::trace::otelTracesSampleRatioVar));
    EXPECT_EQ(nixl::trace::resolveTraceSampleRatio(), 1.0);

    env.addVar(std::string(nixl::trace::otelTracesSampleRatioVar), "");
    EXPECT_EQ(nixl::trace::resolveTraceSampleRatio(), 1.0);
}

TEST(TraceContext, SampleRatioParsesOwnVariable) {
    gtest::ScopedEnv env;
    env.unsetVar(std::string(nixl::trace::otelTracesSampleRatioVar));

    env.addVar(std::string(nixl::trace::traceSampleRatioVar), "0.25");
    EXPECT_EQ(nixl::trace::resolveTraceSampleRatio(), 0.25);
    env.popVar();

    env.addVar(std::string(nixl::trace::traceSampleRatioVar), "1");
    EXPECT_EQ(nixl::trace::resolveTraceSampleRatio(), 1.0);
    env.popVar();

    env.addVar(std::string(nixl::trace::traceSampleRatioVar), "0");
    EXPECT_EQ(nixl::trace::resolveTraceSampleRatio(), 0.0);
    env.popVar();

    env.addVar(std::string(nixl::trace::traceSampleRatioVar), "2e-17");
    EXPECT_EQ(nixl::trace::resolveTraceSampleRatio(), 2e-17);
}

TEST(TraceContext, SampleRatioRejectsOwnInvalidVariable) {
    gtest::ScopedEnv env;
    env.unsetVar(std::string(nixl::trace::otelTracesSampleRatioVar));

    // 1e-17 is below 2^-56 (~1.39e-17) yet nonzero: representable as a double,
    // but not as a 56-bit probability, so it would sample nothing.
    for (const char *value : {"abc", "1.5", "-0.1", "nan", "0.5x", "1e-17"}) {
        env.addVar(std::string(nixl::trace::traceSampleRatioVar), value);
        EXPECT_THROW(static_cast<void>(nixl::trace::resolveTraceSampleRatio()),
                     std::invalid_argument)
            << "value " << value;
        env.popVar();
    }
}

// An OpenTelemetry deployment (Dynamo) already sets this process-wide with the
// same meaning, so NIXL inherits it instead of requiring a second knob.
TEST(TraceContext, SampleRatioFallsBackToOtelVariable) {
    gtest::ScopedEnv env;
    env.unsetVar(std::string(nixl::trace::traceSampleRatioVar));

    env.addVar(std::string(nixl::trace::otelTracesSampleRatioVar), "0.5");
    EXPECT_EQ(nixl::trace::resolveTraceSampleRatio(), 0.5);
}

TEST(TraceContext, OwnVariableOverridesOtelVariable) {
    gtest::ScopedEnv env;
    env.addVar(std::string(nixl::trace::otelTracesSampleRatioVar), "1");

    env.addVar(std::string(nixl::trace::traceSampleRatioVar), "0.25");
    EXPECT_EQ(nixl::trace::resolveTraceSampleRatio(), 0.25);
    env.popVar();

    env.addVar(std::string(nixl::trace::traceSampleRatioVar), "");
    EXPECT_EQ(nixl::trace::resolveTraceSampleRatio(), 0.0);
}

TEST(TraceContext, InvalidOtelVariableIsIgnoredNotFatal) {
    gtest::ScopedEnv env;
    env.unsetVar(std::string(nixl::trace::traceSampleRatioVar));

    env.addVar(std::string(nixl::trace::otelTracesSampleRatioVar), "not-a-ratio");
    EXPECT_EQ(nixl::trace::resolveTraceSampleRatio(), 1.0);
}

TEST(TraceContext, RandomGeneratorSeedsOnce) {
    auto generator = countingGenerator();
    std::array<std::uint8_t, 32> bytes{};

    for (int draw = 0; draw < 100000; ++draw) {
        generator.fill(bytes);
    }
    EXPECT_EQ(refill_count, 1u);
}

TEST(TraceContext, RandomGeneratorDrawsTheSameBytesFromTheSameSeed) {
    std::array<std::uint8_t, 24> first{};
    std::array<std::uint8_t, 24> second{};
    auto generator = countingGenerator();
    generator.fill(first);
    countingGenerator().fill(second);
    EXPECT_EQ(first, second);

    std::array<std::uint8_t, 24> seed_bytes{};
    std::iota(seed_bytes.begin(), seed_bytes.end(), std::uint8_t{0});
    EXPECT_NE(first, seed_bytes);

    std::array<std::uint8_t, 24> next{};
    generator.fill(next);
    EXPECT_NE(next, first);
}

TEST(TraceContext, RandomGeneratorFillsAPartialWordFromTheNextWord) {
    std::array<std::uint8_t, 16> whole{};
    countingGenerator().fill(whole);
    std::array<std::uint8_t, 13> partial{};
    countingGenerator().fill(partial);

    EXPECT_TRUE(std::equal(partial.begin(), partial.end(), whole.begin()));
}

TEST(TraceContext, RandomGeneratorClearSeedsAgain) {
    auto generator = countingGenerator();
    std::array<std::uint8_t, 8> first{};
    std::array<std::uint8_t, 8> second{};

    generator.fill(first);
    generator.clear();
    generator.fill(second);

    EXPECT_EQ(refill_count, 2u);
    EXPECT_EQ(second, first);
}

TEST(TraceContext, RandomGeneratorRetriesAfterAFailedSeed) {
    std::array<std::uint8_t, 8> expected{};
    countingGenerator().fill(expected);

    auto generator = countingGenerator();
    std::array<std::uint8_t, 8> bytes{};
    fail_next_refill = true;
    EXPECT_THROW(generator.fill(bytes), std::runtime_error);

    generator.fill(bytes);
    EXPECT_EQ(refill_count, 2u);
    EXPECT_EQ(bytes, expected);
}

TEST(TraceContext, ForkedChildDrawsItsOwnIds) {
    std::array<int, 2> pipe_fds{};
    ASSERT_EQ(::pipe(pipe_fds.data()), 0);

    pid_t child = -1;
    nixl::trace::TraceContext parent_context;
    std::thread([&] {
        static_cast<void>(drawContext(1.0));
        child = ::fork();
        if (child == 0) {
            const auto context = drawContext(1.0);
            const auto written =
                ::write(pipe_fds[1], context.traceId->data(), context.traceId->size());
            ::_exit(written == static_cast<ssize_t>(context.traceId->size()) ? 0 : 1);
        }
        parent_context = drawContext(1.0);
    }).join();
    ::close(pipe_fds[1]);

    std::array<std::uint8_t, 16> child_trace_id{};
    const auto received = ::read(pipe_fds[0], child_trace_id.data(), child_trace_id.size());
    ::close(pipe_fds[0]);
    ASSERT_GT(child, 0);

    int status = 0;
    ASSERT_EQ(::waitpid(child, &status, 0), child);
    EXPECT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);
    EXPECT_EQ(received, static_cast<ssize_t>(child_trace_id.size()));
    EXPECT_NE(child_trace_id, *parent_context.traceId);
}

TEST(TraceContext, DefaultSourceIdsAreDistinct) {
    const nixl::trace::CompositeTracer tracer{
        std::vector<std::unique_ptr<nixl::trace::TraceBackend>>{}, 1.0};
    constexpr std::size_t count = 10000;
    std::set<std::uint64_t> ids;

    for (std::size_t index = 0; index < count; ++index) {
        ids.insert(*nixl::trace::generateRequestIdentity(&tracer).requestId);
    }

    EXPECT_EQ(ids.size(), count);
    EXPECT_FALSE(ids.contains(0));
}

TEST(TraceContext, TraceparentTextMatchesTheFormattedTraceparent) {
    constexpr std::string_view traceparent =
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
    const auto context = nixl::trace::parseTraceparent(traceparent);
    ASSERT_TRUE(context.has_value());
    EXPECT_EQ(nixl::trace::TraceparentText(*context).view(), traceparent);
    EXPECT_EQ(nixl::trace::formatTraceparent(*context), traceparent);
    EXPECT_TRUE(nixl::trace::TraceparentText(nixl::trace::TraceContext{}).view().empty());
    EXPECT_TRUE(nixl::trace::formatTraceparent(nixl::trace::TraceContext{}).empty());
}
