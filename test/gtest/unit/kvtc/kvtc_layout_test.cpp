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

// Pure tests of the chunk-to-segment walk. No GPU or kvtc_opt is required.

#include "kvtc_layout.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <ostream>
#include <vector>

#include <gtest/gtest.h>

namespace nixl::kvtc {

// Readable failure messages for segment comparisons.
void
PrintTo(const segment &s, std::ostream *os) {
    *os << "{" << (s.key ? "K" : "V") << " plain=" << s.plainOffset << " rows=" << s.rows
        << " seq=" << s.seqOffset << " sinks=" << s.sinks << " packed=" << s.packedOffset << "+"
        << s.packedBytes << "}";
}

namespace test {
    namespace {

        constexpr size_t mib = size_t{1} << 20;

        // A base address far from zero so arithmetic on it is exercised realistically.
        constexpr uintptr_t base = 0x7f1200000000ULL;

        // Most tests predate bounded base ranges and exercise other planner properties. Give
        // those calls the largest whole-block range representable from their test anchor.
        std::optional<chunkLayout>
        planChunk(const layoutGeometry &geometry,
                  uintptr_t addr,
                  size_t len,
                  std::optional<uintptr_t> base_addr,
                  uint32_t batch_seq_offset) {
            std::optional<size_t> base_len;
            if (base_addr) {
                const auto available = std::numeric_limits<uintptr_t>::max() - *base_addr;
                base_len = available - available % geometry.blockBytes();
            }
            return nixl::kvtc::planChunk(
                geometry, addr, len, base_addr, batch_seq_offset, base_len);
        }

        size_t
        blob(const planeSize &size, size_t rows) {
            return size.fixedBytes + rows * size.rowBytes;
        }

        segment
        seg(bool key,
            size_t plain_offset,
            size_t rows,
            uint32_t seq,
            size_t packed_offset,
            size_t packed_bytes,
            bool sinks = false) {
            return segment{key, plain_offset, rows, seq, packed_offset, packed_bytes, sinks};
        }

        // N = 24 (row = 48 bytes), S = 0, T = 8: plane = 384 bytes, block = 768 bytes, g = 1.
        // Key and value sizes differ so choosing the wrong plane changes packedBytes.
        layoutGeometry
        plainGeometry() {
            layoutGeometry g;
            g.features = 24;
            g.sinkTokens = 0;
            g.blockRows = 8;
            g.planes = 2;
            g.key = {4, 18};
            g.value = {10, 20};
            g.keyNoSink = g.key;
            g.valueNoSink = g.value;
            return g;
        }

        // N = 24, S = 3, T = 8: g = 4 (3 does not divide 8), group = 192 bytes.
        // Sizes follow kvtc's affine formula S*N + (rows - S)*Q + 4 with Q_key = 18, Q_value = 20.
        layoutGeometry
        sinkGeometry() {
            layoutGeometry g;
            g.features = 24;
            g.sinkTokens = 3;
            g.blockRows = 8;
            g.planes = 2;
            g.key = {3 * (24 - 18) + 4, 18};
            g.value = {3 * (24 - 20) + 4, 20};
            g.keyNoSink = {4, 18};
            g.valueNoSink = {4, 20};
            return g;
        }

        // Value plane only (null key calibration): N = 24, S = 2, T = 8, g = 2, block = 384 bytes.
        layoutGeometry
        onePlaneGeometry() {
            layoutGeometry g;
            g.features = 24;
            g.sinkTokens = 2;
            g.blockRows = 8;
            g.planes = 1;
            g.key = {999, 999}; // must never be used
            g.value = {2 * (24 - 20) + 4, 20};
            g.valueNoSink = {4, 20};
            return g;
        }

        layoutGeometry
        withSinks(size_t sinks, size_t rows) {
            auto g = plainGeometry();
            g.sinkTokens = sinks;
            g.blockRows = rows;
            return g;
        }

        // Checks the structural invariants every accepted chunk must satisfy, independent of the
        // expected segment list: segments are contiguous in the plain chunk and in the slot, each
        // stays inside one plane, uses the right calibration size, and wireBytes is their sum.
        void
        expectWellFormed(const layoutGeometry &g, const chunkLayout &layout, size_t len) {
            size_t plain = 0;
            size_t packed = 0;
            for (const auto &s : layout.segments) {
                SCOPED_TRACE(testing::PrintToString(s));
                EXPECT_EQ(s.plainOffset, plain);
                EXPECT_EQ(s.packedOffset, packed);
                EXPECT_GT(s.rows, 0U);
                EXPECT_LE(s.rows, g.blockRows);
                EXPECT_GE(s.rows, g.sinkTokens);
                if (g.planes == 1) {
                    EXPECT_FALSE(s.key);
                }
                const auto &size = s.key ?
                    (s.sinks ? g.key : g.keyNoSink) :
                    (s.sinks ? g.value : g.valueNoSink);
                EXPECT_EQ(s.packedBytes, blob(size, s.rows));
                plain += s.rows * 2 * g.features;
                packed += s.packedBytes;
            }
            EXPECT_EQ(plain, len);
            EXPECT_EQ(layout.wireBytes, packed);
        }

        // ---------------------------------------------------------------- geometry accessors

        TEST(kvtcLayoutGeometry, AccessorArithmetic) {
            const auto g = plainGeometry();
            EXPECT_EQ(g.rowBytes(), 48U);
            EXPECT_EQ(g.planeBytes(), 384U);
            EXPECT_EQ(g.blockBytes(), 768U);
            EXPECT_EQ(g.groupRows(), 1U);
            EXPECT_EQ(g.groupBytes(), 48U);

            const auto s = sinkGeometry();
            EXPECT_EQ(s.rowBytes(), 48U);
            EXPECT_EQ(s.planeBytes(), 384U);
            EXPECT_EQ(s.blockBytes(), 768U);
            EXPECT_EQ(s.groupRows(), 4U);
            EXPECT_EQ(s.groupBytes(), 192U);

            const auto one = onePlaneGeometry();
            EXPECT_EQ(one.rowBytes(), 48U);
            EXPECT_EQ(one.planeBytes(), 384U);
            EXPECT_EQ(one.blockBytes(), 384U);
            EXPECT_EQ(one.groupRows(), 2U);
            EXPECT_EQ(one.groupBytes(), 96U);

            layoutGeometry big;
            big.features = 16384;
            big.blockRows = 256;
            big.sinkTokens = 4;
            EXPECT_EQ(big.rowBytes(), 32768U);
            EXPECT_EQ(big.planeBytes(), 8 * mib);
            EXPECT_EQ(big.blockBytes(), 16 * mib);
            EXPECT_EQ(big.groupBytes(), 131072U);
        }

        TEST(kvtcLayoutGeometry, GroupRowsIsSmallestDivisorAtLeastSinks) {
            struct row {
                size_t sinks;
                size_t blockRows;
                size_t group;
            };

            const std::vector<row> rows{
                {0, 256, 1}, // S = 0: any row boundary
                {1, 256, 1},
                {4, 256, 4}, // S divides T
                {3, 256, 4}, // S does not divide T
                {5, 256, 8},
                {0, 7, 1}, // T prime
                {2, 7, 7}, // T prime, S > 1: only T itself
                {7, 7, 7}, // S == T
                {256, 256, 256}, // S == T
                {3, 12, 3},
                {5, 12, 6},
                {7, 12, 12},
                {0, 1, 1},
                {1, 1, 1},
            };
            for (const auto &r : rows) {
                SCOPED_TRACE(testing::Message() << "S=" << r.sinks << " T=" << r.blockRows);
                const auto g = withSinks(r.sinks, r.blockRows);
                EXPECT_EQ(g.groupRows(), r.group);
                EXPECT_EQ(g.groupBytes(), r.group * 48);
            }
        }

        // ---------------------------------------------------------------- whole blocks

        TEST(kvtcLayoutPlan, OneBlockWithoutBaseIsKeyThenValueAtItsOwnAddress) {
            const auto g = plainGeometry();
            // Without base_addr the chunk is its own anchor, wherever it lies.
            for (const uintptr_t addr : {base, base + 2, base + 768 * 5 + 96}) {
                SCOPED_TRACE(addr);
                const auto layout = planChunk(g, addr, 768, std::nullopt, 5);
                ASSERT_TRUE(layout.has_value());
                const std::vector<segment> expected{seg(true, 0, 8, 5, 0, 148),
                                                    seg(false, 384, 8, 5, 148, 170)};
                EXPECT_EQ(layout->segments, expected);
                EXPECT_EQ(layout->wireBytes, 318U);
            }
        }

        TEST(kvtcLayoutPlan, OneBlockWithBaseAtTheAnchor) {
            const auto g = plainGeometry();
            const auto layout = planChunk(g, base, 768, base, 5);
            ASSERT_TRUE(layout.has_value());
            const std::vector<segment> expected{seg(true, 0, 8, 5, 0, 148),
                                                seg(false, 384, 8, 5, 148, 170)};
            EXPECT_EQ(layout->segments, expected);
            EXPECT_EQ(layout->wireBytes, 318U);
        }

        TEST(kvtcLayoutPlan, OneBlockWithBaseAtALaterBlockUsesTheBlockIndex) {
            const auto g = plainGeometry();
            const auto layout = planChunk(g, base + 3 * 768, 768, base, 5);
            ASSERT_TRUE(layout.has_value());
            const std::vector<segment> expected{seg(true, 0, 8, 29, 0, 148),
                                                seg(false, 384, 8, 29, 148, 170)};
            EXPECT_EQ(layout->segments, expected);
            EXPECT_EQ(layout->wireBytes, 318U);
        }

        TEST(kvtcLayoutPlan, SeveralBlocksInOneChunk) {
            const auto g = plainGeometry();
            const auto layout = planChunk(g, base, 3 * 768, base, 100);
            ASSERT_TRUE(layout.has_value());
            const std::vector<segment> expected{
                seg(true, 0, 8, 100, 0, 148),
                seg(false, 384, 8, 100, 148, 170),
                seg(true, 768, 8, 108, 318, 148),
                seg(false, 1152, 8, 108, 466, 170),
                seg(true, 1536, 8, 116, 636, 148),
                seg(false, 1920, 8, 116, 784, 170),
            };
            EXPECT_EQ(layout->segments, expected);
            EXPECT_EQ(layout->wireBytes, 954U);
            expectWellFormed(g, *layout, 3 * 768);
        }

        // ---------------------------------------------------------------- partial blocks

        TEST(kvtcLayoutPlan, ChunkInsideTheKeyPlane) {
            const auto g = plainGeometry();
            const auto layout = planChunk(g, base + 2 * 48, 3 * 48, base, 10);
            ASSERT_TRUE(layout.has_value());
            const std::vector<segment> expected{seg(true, 0, 3, 12, 0, 4 + 3 * 18)};
            EXPECT_EQ(layout->segments, expected);
            EXPECT_EQ(layout->wireBytes, 58U);
        }

        TEST(kvtcLayoutPlan, ChunkInsideTheValuePlane) {
            const auto g = plainGeometry();
            const auto layout = planChunk(g, base + 384 + 5 * 48, 2 * 48, base, 10);
            ASSERT_TRUE(layout.has_value());
            const std::vector<segment> expected{seg(false, 0, 2, 15, 0, 10 + 2 * 20)};
            EXPECT_EQ(layout->segments, expected);
            EXPECT_EQ(layout->wireBytes, 50U);
        }

        TEST(kvtcLayoutPlan, ChunkCrossingTheKeyValueBoundary) {
            const auto g = plainGeometry();
            // K rows 6-7 then V rows 0-1 of block 0. V restarts at the block's position.
            const auto layout = planChunk(g, base + 6 * 48, 4 * 48, base, 10);
            ASSERT_TRUE(layout.has_value());
            const std::vector<segment> expected{seg(true, 0, 2, 16, 0, 40),
                                                seg(false, 96, 2, 10, 40, 50)};
            EXPECT_EQ(layout->segments, expected);
            EXPECT_EQ(layout->wireBytes, 90U);
        }

        TEST(kvtcLayoutPlan, ChunkCrossingABlockBoundary) {
            const auto g = plainGeometry();
            // V rows 5-7 of block 0, then K rows 0-2 of block 1.
            const auto layout = planChunk(g, base + 384 + 5 * 48, 6 * 48, base, 10);
            ASSERT_TRUE(layout.has_value());
            const std::vector<segment> expected{seg(false, 0, 3, 15, 0, 70),
                                                seg(true, 144, 3, 18, 70, 58)};
            EXPECT_EQ(layout->segments, expected);
            EXPECT_EQ(layout->wireBytes, 128U);
        }

        TEST(kvtcLayoutPlan, TailChunkOfOneRowGroup) {
            const auto g = sinkGeometry();
            // Block 1, V rows 4-7: exactly one row group of 4 rows.
            const auto layout = planChunk(g, base + 768 + 384 + 4 * 48, 192, base, 7);
            ASSERT_TRUE(layout.has_value());
            const std::vector<segment> expected{seg(false, 0, 4, 19, 0, 4 + 4 * 20)};
            EXPECT_EQ(layout->segments, expected);
            EXPECT_EQ(layout->wireBytes, 84U);
        }

        TEST(kvtcLayoutPlan, ChunkStartingMidBlockAtALaterBlock) {
            const auto g = plainGeometry();
            // Block 5, K rows 3-4: position = seq0 + 5 * T + 3.
            const auto layout = planChunk(g, base + 5 * 768 + 3 * 48, 2 * 48, base, 1000);
            ASSERT_TRUE(layout.has_value());
            const std::vector<segment> expected{seg(true, 0, 2, 1043, 0, 40)};
            EXPECT_EQ(layout->segments, expected);

            // Block 5, V rows 4-7 then block 6 K rows 0-7 and V rows 0-3, with sinks.
            const auto s = sinkGeometry();
            const auto layout2 = planChunk(s, base + 5 * 768 + 384 + 4 * 48, 4 * 192, base, 1000);
            ASSERT_TRUE(layout2.has_value());
            const std::vector<segment> expected2{
                seg(false, 0, 4, 1044, 0, 84),
                seg(true, 192, 8, 1048, 84, 4 + 8 * 18),
                seg(false, 576, 4, 1048, 84 + 148, 84),
            };
            EXPECT_EQ(layout2->segments, expected2);
            EXPECT_EQ(layout2->wireBytes, 84U + 148U + 84U);
        }

        TEST(kvtcLayoutPlan, SinkGeometryCrossingKeyValueAndBlock) {
            const auto g = sinkGeometry();
            // K rows 4-7, V rows 0-7, K rows 0-3 of block 1.
            const auto layout = planChunk(g, base + 4 * 48, 4 * 192, base, 0);
            ASSERT_TRUE(layout.has_value());
            const std::vector<segment> expected{
                seg(true, 0, 4, 4, 0, 4 + 4 * 18),
                seg(false, 192, 8, 0, 76, 16 + 8 * 20, true),
                seg(true, 576, 4, 8, 76 + 176, 4 + 4 * 18),
            };
            EXPECT_EQ(layout->segments, expected);
            EXPECT_EQ(layout->wireBytes, 76U + 176U + 76U);
            expectWellFormed(g, *layout, 4 * 192);
        }

        TEST(kvtcLayoutPlan, OnlyAbsoluteSequenceZeroUsesSinks) {
            const auto g = sinkGeometry();
            const auto layout = planChunk(g, base, 2 * g.blockBytes(), base, 0);
            ASSERT_TRUE(layout.has_value());
            ASSERT_EQ(layout->segments.size(), 4U);
            EXPECT_TRUE(layout->segments[0].sinks);
            EXPECT_TRUE(layout->segments[1].sinks);
            EXPECT_FALSE(layout->segments[2].sinks);
            EXPECT_FALSE(layout->segments[3].sinks);

            const auto later = planChunk(g, base, g.blockBytes(), base, 1);
            ASSERT_TRUE(later.has_value());
            EXPECT_TRUE(std::none_of(later->segments.begin(),
                                     later->segments.end(),
                                     [](const segment &s) { return s.sinks; }));
        }

        // ---------------------------------------------------------------- one plane

        TEST(kvtcLayoutPlan, OnePlaneGeometryUsesTheValueCalibrationEverywhere) {
            const auto g = onePlaneGeometry();
            // One whole block without base_addr: a single value segment.
            auto layout = planChunk(g, base, 384, std::nullopt, 3);
            ASSERT_TRUE(layout.has_value());
            std::vector<segment> expected{seg(false, 0, 8, 3, 0, 4 + 8 * 20)};
            EXPECT_EQ(layout->segments, expected);
            EXPECT_EQ(layout->wireBytes, 164U);

            // A whole block without base_addr must be one plane long, not two.
            EXPECT_FALSE(planChunk(g, base, 768, std::nullopt, 3).has_value());

            // Block 1 rows 6-7 then block 2 rows 0-1: two value segments at block positions.
            layout = planChunk(g, base + 384 + 6 * 48, 4 * 48, base, 3);
            ASSERT_TRUE(layout.has_value());
            expected = {seg(false, 0, 2, 17, 0, 44), seg(false, 96, 2, 19, 44, 44)};
            EXPECT_EQ(layout->segments, expected);
            EXPECT_EQ(layout->wireBytes, 88U);

            // Several blocks: only the block at absolute position 0 carries sinks.
            layout = planChunk(g, base, 3 * 384, base, 0);
            ASSERT_TRUE(layout.has_value());
            expected = {seg(false, 0, 8, 0, 0, 172, true),
                        seg(false, 384, 8, 8, 172, 164),
                        seg(false, 768, 8, 16, 336, 164)};
            EXPECT_EQ(layout->segments, expected);
            expectWellFormed(g, *layout, 3 * 384);
        }

        // ---------------------------------------------------------------- properties

        TEST(kvtcLayoutPlan, WireBytesIsTheSumOfBlobsAndNeverExceedsTheChunk) {
            for (const auto &g : {plainGeometry(), sinkGeometry(), onePlaneGeometry()}) {
                SCOPED_TRACE(testing::Message() << "S=" << g.sinkTokens << " planes=" << g.planes);
                const size_t group = g.sinkTokens <= 1 ? 1 : (g.sinkTokens <= 2 ? 2 : 4);
                const size_t group_bytes = group * 48;
                const size_t block_bytes = g.planes * 384;
                for (size_t start = 0; start < 2 * block_bytes; start += group_bytes) {
                    for (size_t len = group_bytes; len <= 3 * block_bytes; len += group_bytes) {
                        SCOPED_TRACE(testing::Message() << "start=" << start << " len=" << len);
                        const auto layout = planChunk(g, base + start, len, base, 11);
                        ASSERT_TRUE(layout.has_value());
                        expectWellFormed(g, *layout, len);
                        EXPECT_LE(layout->wireBytes, len);
                    }
                }
            }
        }

        // Absolute row index of a plain byte offset from the anchor, and what it implies.
        struct rowInfo {
            size_t block;
            size_t plane;
            size_t row;
        };

        rowInfo
        locate(const layoutGeometry &g, size_t offset) {
            const size_t plane_bytes = g.blockRows * 2 * g.features;
            const size_t block_bytes = g.planes * plane_bytes;
            return {offset / block_bytes,
                    (offset % block_bytes) / plane_bytes,
                    (offset % plane_bytes) / (2 * g.features)};
        }

        void
        expectTiling(const layoutGeometry &g, size_t blocks, size_t stride, uint32_t seq0) {
            const size_t row_bytes = 2 * g.features;
            const size_t total = blocks * g.planes * g.blockRows * row_bytes;
            size_t next_row = 0; // absolute row index from the anchor
            for (size_t chunk = 0; chunk < total; chunk += stride) {
                const size_t len = std::min(stride, total - chunk);
                SCOPED_TRACE(testing::Message() << "chunk at " << chunk << " len " << len);
                const auto layout = planChunk(g, base + chunk, len, base, seq0);
                ASSERT_TRUE(layout.has_value());
                expectWellFormed(g, *layout, len);
                for (const auto &s : layout->segments) {
                    SCOPED_TRACE(testing::PrintToString(s));
                    const size_t offset = chunk + s.plainOffset;
                    ASSERT_EQ(offset, next_row * row_bytes); // in order, no gap, no overlap
                    const auto where = locate(g, offset);
                    EXPECT_EQ(s.key, g.planes == 2 && where.plane == 0);
                    EXPECT_EQ(s.seqOffset, seq0 + where.block * g.blockRows + where.row);
                    // A segment never crosses a plane.
                    EXPECT_LE(where.row + s.rows, g.blockRows);
                    next_row += s.rows;
                }
            }
            EXPECT_EQ(next_row * row_bytes, total);
        }

        TEST(kvtcLayoutPlan, ConsecutiveChunksTileTheBufferExactly) {
            for (const auto &g : {plainGeometry(), sinkGeometry(), onePlaneGeometry()}) {
                const size_t group_bytes =
                    (g.sinkTokens == 0 ? 1 : (g.sinkTokens == 2 ? 2 : 4)) * 48;
                for (const size_t groups : {1, 2, 3, 5, 7, 16, 100}) {
                    SCOPED_TRACE(testing::Message()
                                 << "S=" << g.sinkTokens << " planes=" << g.planes << " stride "
                                 << groups << " groups");
                    expectTiling(g, 5, groups * group_bytes, 40);
                }
            }
        }

        // ---------------------------------------------------------------- design section 5.4

        // 32 MiB rounded down to a multiple of the granularity, as the runtime cuts descriptors.
        size_t
        runtimeStride(size_t group_bytes) {
            return (32 * mib) / group_bytes * group_bytes;
        }

        TEST(kvtcLayoutDesignExamples, BlockSmallerThanASlot) {
            // N = 16,384, T = 256, S = 4. Q values are illustrative and differ for K and V.
            layoutGeometry g;
            g.features = 16384;
            g.sinkTokens = 4;
            g.blockRows = 256;
            g.planes = 2;
            g.key = {4 * (16384 - 2731) + 4, 2731};
            g.value = {4 * (16384 - 4096) + 4, 4096};
            g.keyNoSink = {4, 2731};
            g.valueNoSink = {4, 4096};
            ASSERT_EQ(g.rowBytes(), 32768U);
            ASSERT_EQ(g.planeBytes(), 8 * mib);
            ASSERT_EQ(g.blockBytes(), 16 * mib);
            ASSERT_EQ(g.groupRows(), 4U);
            ASSERT_EQ(g.groupBytes(), 131072U);
            const size_t stride = runtimeStride(g.groupBytes());
            ASSERT_EQ(stride, 32 * mib);

            // Ten blocks, base_addr set: five chunks of two blocks, four segments each.
            const uint32_t seq0 = 512;
            const size_t key_blob = blob(g.keyNoSink, 256);
            const size_t value_blob = blob(g.valueNoSink, 256);
            for (size_t c = 0; c < 5; ++c) {
                SCOPED_TRACE(c);
                const auto layout = planChunk(g, base + c * stride, stride, base, seq0);
                ASSERT_TRUE(layout.has_value());
                const auto p0 = static_cast<uint32_t>(seq0 + 2 * c * 256);
                const auto p1 = static_cast<uint32_t>(seq0 + (2 * c + 1) * 256);
                const std::vector<segment> expected{
                    seg(true, 0, 256, p0, 0, key_blob),
                    seg(false, 8 * mib, 256, p0, key_blob, value_blob),
                    seg(true, 16 * mib, 256, p1, key_blob + value_blob, key_blob),
                    seg(false, 24 * mib, 256, p1, 2 * key_blob + value_blob, value_blob),
                };
                EXPECT_EQ(layout->segments, expected);
                EXPECT_EQ(layout->wireBytes, 2 * (key_blob + value_blob));
            }
            // Without base_addr the same 32 MiB chunk is rejected.
            EXPECT_FALSE(planChunk(g, base, stride, std::nullopt, seq0).has_value());
        }

        TEST(kvtcLayoutDesignExamples, BlockLargerThanASlot) {
            // N = 81,920, T = 256, S = 4, Q_key ~ N/3, Q_value chosen differently.
            layoutGeometry g;
            g.features = 81920;
            g.sinkTokens = 4;
            g.blockRows = 256;
            g.planes = 2;
            g.key = {4 * (81920 - 27307) + 4, 27307};
            g.value = {4 * (81920 - 20480) + 4, 20480};
            g.keyNoSink = {4, 27307};
            g.valueNoSink = {4, 20480};
            ASSERT_EQ(g.rowBytes(), 163840U);
            ASSERT_EQ(g.planeBytes(), 40 * mib);
            ASSERT_EQ(g.blockBytes(), 80 * mib);
            ASSERT_EQ(g.groupBytes(), 655360U);
            const size_t stride = runtimeStride(g.groupBytes());
            ASSERT_EQ(stride, 33423360U); // 204 rows

            const uint32_t seq0 = 0;
            // Chunk 0: K rows 0-203.
            auto layout = planChunk(g, base, stride, base, seq0);
            ASSERT_TRUE(layout.has_value());
            const size_t k204 = 218456 + 204 * 27307; // 5,789,084: the ~5.8 MB of the design
            ASSERT_EQ(blob(g.key, 204), k204);
            std::vector<segment> expected{seg(true, 0, 204, 0, 0, k204, true)};
            EXPECT_EQ(layout->segments, expected);
            EXPECT_EQ(layout->wireBytes, k204);

            // Chunk 1: K rows 204-255 (52 rows), then V rows 0-151 (152 rows).
            layout = planChunk(g, base + stride, stride, base, seq0);
            ASSERT_TRUE(layout.has_value());
            const size_t k52 = blob(g.keyNoSink, 52);
            const size_t v152 = blob(g.value, 152);
            expected = {seg(true, 0, 52, 204, 0, k52),
                        seg(false, 52 * 163840, 152, 0, k52, v152, true)};
            EXPECT_EQ(layout->segments, expected);
            EXPECT_EQ(layout->wireBytes, k52 + v152);

            // Chunk 2: V rows 152-255 (104 rows), 17,039,360 bytes.
            const size_t tail = 80 * mib - 2 * stride;
            ASSERT_EQ(tail, 17039360U);
            layout = planChunk(g, base + 2 * stride, tail, base, seq0);
            ASSERT_TRUE(layout.has_value());
            expected = {seg(false, 0, 104, 152, 0, blob(g.valueNoSink, 104))};
            EXPECT_EQ(layout->segments, expected);

            // The block now has four segments instead of two.
            expectTiling(g, 1, stride, seq0);
        }

        // ---------------------------------------------------------------- rejections

        // Each rejection test starts with an accepted control of the same shape, so that a planner
        // that rejects everything (such as the TDD stub) cannot pass it.

        TEST(kvtcLayoutReject, EmptyChunk) {
            const auto g = plainGeometry();
            EXPECT_TRUE(planChunk(g, base, 48, base, 0).has_value());
            EXPECT_TRUE(planChunk(g, base, 768, std::nullopt, 0).has_value());
            EXPECT_FALSE(planChunk(g, base, 0, base, 0).has_value());
            EXPECT_FALSE(planChunk(g, base, 0, std::nullopt, 0).has_value());
        }

        TEST(kvtcLayoutReject, LengthNotAWholeNumberOfRowGroups) {
            auto g = plainGeometry();
            EXPECT_TRUE(planChunk(g, base, 96, base, 0).has_value());
            EXPECT_FALSE(planChunk(g, base, 47, base, 0).has_value());
            EXPECT_FALSE(planChunk(g, base, 768 + 2, base, 0).has_value());
            g = sinkGeometry(); // one row is not a row group when g = 4
            EXPECT_TRUE(planChunk(g, base, 192, base, 0).has_value());
            EXPECT_FALSE(planChunk(g, base, 48, base, 0).has_value());
            EXPECT_FALSE(planChunk(g, base, 5 * 48, base, 0).has_value());
            EXPECT_FALSE(planChunk(g, base, 768 + 48, std::nullopt, 0).has_value());
        }

        TEST(kvtcLayoutReject, WithoutBaseTheChunkMustBeExactlyOneBlock) {
            const auto g = plainGeometry();
            EXPECT_TRUE(planChunk(g, base, 768, std::nullopt, 0).has_value());
            EXPECT_TRUE(planChunk(g, base, 2 * 768, base, 0).has_value());
            EXPECT_FALSE(planChunk(g, base, 2 * 768, std::nullopt, 0).has_value()); // two blocks
            EXPECT_FALSE(planChunk(g, base, 384, std::nullopt, 0).has_value()); // half a block
            EXPECT_FALSE(planChunk(g, base, 48, std::nullopt, 0).has_value()); // one row group
            const auto s = sinkGeometry();
            EXPECT_FALSE(planChunk(s, base, 192, std::nullopt, 0).has_value());
        }

        TEST(kvtcLayoutReject, ChunkBeforeTheBase) {
            const auto g = plainGeometry();
            EXPECT_TRUE(planChunk(g, base - 768, 768, base - 768, 0).has_value());
            EXPECT_FALSE(planChunk(g, base - 768, 768, base, 0).has_value());
            EXPECT_FALSE(planChunk(g, base - 48, 96, base, 0).has_value());
        }

        TEST(kvtcLayoutReject, ChunkOutsideTheBaseRange) {
            const auto g = plainGeometry();
            EXPECT_TRUE(planChunk(g, base + 768, 768, base, 0, 2 * 768).has_value());
            EXPECT_FALSE(planChunk(g, base + 2 * 768, 48, base, 0, 2 * 768).has_value());
            EXPECT_FALSE(planChunk(g, base + 768, 2 * 768, base, 0, 2 * 768).has_value());
            EXPECT_FALSE(planChunk(g, base, 48, base, 0, 2 * 768 - 1).has_value());
            EXPECT_FALSE(planChunk(g, base, 768, std::nullopt, 0, 768).has_value());
            EXPECT_FALSE(planChunk(
                             g, std::numeric_limits<uintptr_t>::max() - 767, 768,
                             std::numeric_limits<uintptr_t>::max() - 767, 0, 768)
                             .has_value());
        }

        TEST(kvtcLayoutReject, ChunkMisalignedToTheBase) {
            const auto g = plainGeometry();
            EXPECT_TRUE(planChunk(g, base + 48, 48, base, 0).has_value());
            EXPECT_TRUE(planChunk(g, base + 24, 48, base + 24, 0).has_value()); // any base works
            EXPECT_FALSE(planChunk(g, base + 24, 48, base, 0).has_value()); // half a row
            EXPECT_FALSE(planChunk(g, base + 2, 768, base, 0).has_value());
            const auto s = sinkGeometry();
            EXPECT_TRUE(planChunk(s, base + 192, 192, base, 0).has_value());
            EXPECT_FALSE(planChunk(s, base + 48, 192, base, 0).has_value()); // one row, g = 4
            EXPECT_FALSE(planChunk(s, base + 768 + 96, 192, base, 0).has_value());
        }

        TEST(kvtcLayoutReject, PositionOverflowingThirtyTwoBits) {
            constexpr auto max = std::numeric_limits<uint32_t>::max();
            const auto g = plainGeometry();

            // Block 1 starts at seq0 + 8, past UINT32_MAX.
            EXPECT_FALSE(planChunk(g, base + 768, 768, base, max - 7).has_value());
            // Only the second segment overflows: block 0 V rows 4-7 are fine, block 1 K is not.
            EXPECT_FALSE(planChunk(g, base + 384 + 4 * 48, 8 * 48, base, max - 7).has_value());
            // Far from the anchor: block 2^29 starts at position 2^32.
            EXPECT_FALSE(planChunk(g, base + (uintptr_t{1} << 29) * 768, 48, base, 0).has_value());

            // Every row's position must fit, not only the first: block 0 K rows 0-7 at
            // seq0 = UINT32_MAX - 3 put rows 4-7 past UINT32_MAX although row 0 fits.
            EXPECT_TRUE(
                planChunk(g, base, 4 * 48, base, max - 3).has_value()); // rows 0-3 end at max
            EXPECT_FALSE(planChunk(g, base, 8 * 48, base, max - 3).has_value());
            EXPECT_FALSE(planChunk(g, base, 5 * 48, base, max - 3).has_value()); // one row too many
            // Without base_addr the same rule applies to the whole block.
            EXPECT_FALSE(planChunk(g, base, 768, std::nullopt, max - 3).has_value());
            EXPECT_TRUE(planChunk(g, base, 768, std::nullopt, max - 7).has_value());

            // Controls: large but representable positions are accepted.
            auto layout = planChunk(g, base + 768, 768, base, max - 1000);
            ASSERT_TRUE(layout.has_value());
            ASSERT_EQ(layout->segments.size(), 2U);
            EXPECT_EQ(layout->segments[0].seqOffset, max - 992);
            // The last row before 2^32: block 2^29 - 1, K row 7, position 2^32 - 1.
            layout = planChunk(g, base + ((uintptr_t{1} << 29) - 1) * 768 + 7 * 48, 48, base, 0);
            ASSERT_TRUE(layout.has_value());
            ASSERT_EQ(layout->segments.size(), 1U);
            EXPECT_EQ(layout->segments[0].seqOffset, max);
            EXPECT_TRUE(layout->segments[0].key);
        }

        TEST(kvtcLayout, ChunksFit) {
            // g = 1, row 48 bytes: key 4 + 18 = 22, value 10 + 20 = 30.
            EXPECT_TRUE(plainGeometry().chunksFit());

            // One byte too many in either plane.
            auto tight = plainGeometry();
            tight.value.fixedBytes = 29; // 29 + 20 = 49
            EXPECT_FALSE(tight.chunksFit());
            tight.value.fixedBytes = 28; // exactly 48
            EXPECT_TRUE(tight.chunksFit());
            tight = plainGeometry();
            tight.key.fixedBytes = 31; // 31 + 18 = 49
            EXPECT_FALSE(tight.chunksFit());
            tight.key.fixedBytes = 30; // exactly 48
            EXPECT_TRUE(tight.chunksFit());

            // g = 4 (192 bytes): key 22 + 72 = 94, value 16 + 80 = 96.
            EXPECT_TRUE(sinkGeometry().chunksFit());
            // g = 2 (96 bytes): value 12 + 40 = 52; the oversized key is not in use.
            EXPECT_TRUE(onePlaneGeometry().chunksFit());

            // A compressed row larger than a plain one does not fit.
            auto expanding = plainGeometry();
            expanding.value = {0, 49};
            EXPECT_FALSE(expanding.chunksFit());

            // With one plane an oversized key is ignored.
            auto mla = plainGeometry();
            mla.planes = 1;
            mla.key = {1000, 1000};
            EXPECT_TRUE(mla.chunksFit());
            mla.planes = 2;
            EXPECT_FALSE(mla.chunksFit());
        }

        // ---------------------------------------------------------------- layer-major buffers

        // The chunk's offset from its anchor is kept, so a layer-major copy can find the block.
        TEST(kvtcLayout, ChunkRecordsItsOffsetFromTheAnchor) {
            const auto g = plainGeometry();
            const auto at = planChunk(g, base + 5 * g.rowBytes(), 3 * g.rowBytes(), base, 0);
            ASSERT_TRUE(at.has_value());
            EXPECT_EQ(at->anchorOffset, 5 * g.rowBytes());
            const auto whole = planChunk(g, base, g.blockBytes(), std::nullopt, 0);
            ASSERT_TRUE(whole.has_value());
            EXPECT_EQ(whole->anchorOffset, 0U);
        }

        // A layer-major buffer holds per block [plane][layer][token][features / layers]: all
        // tokens of one layer, then the next. Row r of the token-major view is token r of every
        // layer.
        class kvtcLayerMajor : public testing::TestWithParam<size_t> {
        protected:
            static constexpr size_t blocks = 3;
            static constexpr size_t layers = 3; // N = 24: 8 features per layer

            layoutGeometry
            geometry() const {
                auto g = GetParam() == 2 ? plainGeometry() : onePlaneGeometry();
                g.layers = layers;
                return g;
            }

            // Token-major model: element (row, feature) of the whole buffer holds its own index.
            std::vector<uint16_t>
            tokenMajor() const {
                const auto g = geometry();
                std::vector<uint16_t> out(blocks * g.planes * g.blockRows * g.features);
                for (size_t i = 0; i < out.size(); ++i) {
                    out[i] = static_cast<uint16_t>(i);
                }
                return out;
            }

            // The same elements placed as [block][plane][layer][token][h], written independently
            // of the code under test.
            std::vector<uint16_t>
            layerMajor(const std::vector<uint16_t> &token_major) const {
                const auto g = geometry();
                const size_t h_count = g.features / layers;
                std::vector<uint16_t> out(token_major.size());
                size_t i = 0;
                for (size_t b = 0; b < blocks; ++b) {
                    for (size_t p = 0; p < g.planes; ++p) {
                        for (size_t l = 0; l < layers; ++l) {
                            for (size_t t = 0; t < g.blockRows; ++t) {
                                for (size_t h = 0; h < h_count; ++h) {
                                    const size_t row = (b * g.planes + p) * g.blockRows + t;
                                    out[i++] = token_major[row * g.features + l * h_count + h];
                                }
                            }
                        }
                    }
                }
                return out;
            }

            // Every run of rows that stays inside one plane of one block, as {first row, rows}.
            std::vector<std::pair<size_t, size_t>>
            runs() const {
                const auto g = geometry();
                std::vector<std::pair<size_t, size_t>> out;
                for (size_t plane = 0; plane < blocks * g.planes; ++plane) {
                    for (size_t first = 0; first < g.blockRows; ++first) {
                        for (size_t rows = 1; first + rows <= g.blockRows; ++rows) {
                            out.emplace_back(plane * g.blockRows + first, rows);
                        }
                    }
                }
                return out;
            }
        };

        TEST_P(kvtcLayerMajor, LayerBytesIsOneLayerOfARow) {
            EXPECT_EQ(geometry().layerBytes(), geometry().rowBytes() / layers);
        }

        // Layer l of the row at token-major offset `logical` lies at block, plane, layer, token.
        TEST_P(kvtcLayerMajor, OffsetOfEveryLayerOfEveryRow) {
            const auto g = geometry();
            const size_t layer_bytes = g.rowBytes() / layers;
            for (size_t row = 0; row < blocks * g.planes * g.blockRows; ++row) {
                const size_t block = row / (g.planes * g.blockRows);
                const size_t plane = row / g.blockRows % g.planes;
                const size_t token = row % g.blockRows;
                for (size_t l = 0; l < layers; ++l) {
                    SCOPED_TRACE(testing::Message() << "row " << row << " layer " << l);
                    EXPECT_EQ(layerMajorOffset(g, row * g.rowBytes(), l),
                              block * g.blockBytes() + plane * g.planeBytes() +
                                  (l * g.blockRows + token) * layer_bytes);
                }
            }
        }

        // Gathering any run of rows from the layer-major buffer gives the token-major rows.
        TEST_P(kvtcLayerMajor, GatherGivesTheTokenMajorRows) {
            const auto g = geometry();
            const auto rows_model = tokenMajor();
            const auto buffer = layerMajor(rows_model);
            for (const auto &[first, rows] : runs()) {
                SCOPED_TRACE(testing::Message() << "rows " << first << "+" << rows);
                std::vector<uint16_t> out(rows * g.features, 0xffff);
                gatherRows(g,
                           reinterpret_cast<const std::byte *>(buffer.data()),
                           first * g.rowBytes(),
                           rows,
                           reinterpret_cast<std::byte *>(out.data()));
                EXPECT_TRUE(std::equal(out.begin(),
                                       out.end(),
                                       rows_model.begin() + first * g.features));
            }
        }

        // Scattering a run writes exactly that run's elements of the layer-major buffer.
        TEST_P(kvtcLayerMajor, ScatterWritesOnlyItsRows) {
            const auto g = geometry();
            const auto rows_model = tokenMajor();
            const auto full = layerMajor(rows_model);
            constexpr uint16_t untouched = 0xffff;
            for (const auto &[first, rows] : runs()) {
                SCOPED_TRACE(testing::Message() << "rows " << first << "+" << rows);
                std::vector<uint16_t> buffer(full.size(), untouched);
                scatterRows(g,
                            reinterpret_cast<const std::byte *>(rows_model.data() +
                                                                first * g.features),
                            first * g.rowBytes(),
                            rows,
                            reinterpret_cast<std::byte *>(buffer.data()));
                // Element i of `full` belongs to the run when its token-major index does.
                for (size_t i = 0; i < full.size(); ++i) {
                    const size_t row = full[i] / g.features;
                    const bool inside = row >= first && row < first + rows;
                    ASSERT_EQ(buffer[i], inside ? full[i] : untouched) << "element " << i;
                }
            }
        }

        // Scattering every plane of every block rebuilds the layer-major buffer.
        TEST_P(kvtcLayerMajor, ScatterOfEveryPlaneRebuildsTheBuffer) {
            const auto g = geometry();
            const auto rows_model = tokenMajor();
            std::vector<uint16_t> buffer(rows_model.size(), 0xffff);
            for (size_t plane = 0; plane < blocks * g.planes; ++plane) {
                scatterRows(g,
                            reinterpret_cast<const std::byte *>(rows_model.data() +
                                                                plane * g.blockRows * g.features),
                            plane * g.planeBytes(),
                            g.blockRows,
                            reinterpret_cast<std::byte *>(buffer.data()));
            }
            EXPECT_EQ(buffer, layerMajor(rows_model));
        }

        INSTANTIATE_TEST_SUITE_P(kvtc,
                                 kvtcLayerMajor,
                                 testing::Values(size_t{2}, size_t{1}),
                                 [](const auto &info) {
                                     return info.param == 2 ? "TwoPlanes" : "ValueOnly";
                                 });

    } // namespace
} // namespace test
} // namespace nixl::kvtc
