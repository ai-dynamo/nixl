/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// permuteLayerRows against a host reference: gather and scatter, 16-byte and 2-byte paths.
// The DISABLED_ timing test reports bandwidth; run it with --gtest_also_run_disabled_tests.

#include "kvtc_permute.h"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <ostream>
#include <random>
#include <string>
#include <vector>

namespace {

#define ASSERT_CUDA(x) ASSERT_EQ((x), cudaSuccess) << #x

// Multiprocessor count of the current device, or 0 when no CUDA device is usable.
int
smCount() {
    int device = 0;
    int sms = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
        return 0;
    }
    return sms;
}

#define SKIP_WITHOUT_CUDA()                                \
    do {                                                   \
        if (smCount() == 0) {                              \
            GTEST_SKIP() << "no CUDA device available";    \
        }                                                  \
    } while (0)

struct shape {
    std::string name;
    size_t layers, h, blockRows, first, rows;
};

std::ostream &
operator<<(std::ostream &os, const shape &s) {
    return os << s.name;
}

// Physical block [layer][blockRows][h]; segment rows [first, first + rows).
size_t
physicalIndex(const shape &s, size_t row, size_t layer, size_t f) {
    return (layer * s.blockRows + s.first + row) * s.h + f;
}

size_t
tokenIndex(const shape &s, size_t row, size_t layer, size_t f) {
    return (row * s.layers + layer) * s.h + f;
}

// Device buffers with an element offset, so a base can be made unaligned for 16-byte vectors.
struct deviceBuffer {
    explicit deviceBuffer(size_t elements) {
        EXPECT_EQ(cudaMalloc(reinterpret_cast<void **>(&base), (elements + 8) * sizeof(uint16_t)), cudaSuccess);
    }

    ~deviceBuffer() {
        cudaFree(base);
    }

    uint16_t *base = nullptr;
};

class kvtcPermuteTest : public testing::TestWithParam<std::tuple<shape, size_t>> {
protected:
    void
    SetUp() override {
        SKIP_WITHOUT_CUDA();
    }
};

TEST_P(kvtcPermuteTest, GatherAndScatterMatchTheHostReference) {
    const auto &[s, offset] = GetParam();
    const size_t block = s.layers * s.blockRows * s.h;
    const size_t segment = s.rows * s.layers * s.h;
    std::vector<uint16_t> phys(block);
    std::mt19937 rng(7);
    for (auto &x : phys) {
        x = static_cast<uint16_t>(rng());
    }
    std::vector<uint16_t> want(segment);
    for (size_t r = 0; r < s.rows; ++r) {
        for (size_t l = 0; l < s.layers; ++l) {
            for (size_t f = 0; f < s.h; ++f) {
                want[tokenIndex(s, r, l, f)] = phys[physicalIndex(s, r, l, f)];
            }
        }
    }

    deviceBuffer d_phys(block), d_tm(segment);
    uint16_t *p = d_phys.base + offset;
    uint16_t *t = d_tm.base + offset;
    ASSERT_CUDA(cudaMemcpy(p, phys.data(), block * 2, cudaMemcpyHostToDevice));
    ASSERT_CUDA(cudaMemset(t, 0xa5, segment * 2));

    ASSERT_CUDA(nixl::kvtc::permuteLayerRows(
        true, p + s.first * s.h, t, s.rows, s.blockRows, s.layers, s.h, smCount(), nullptr));
    std::vector<uint16_t> got(segment);
    ASSERT_CUDA(cudaMemcpy(got.data(), t, segment * 2, cudaMemcpyDeviceToHost));
    EXPECT_EQ(got, want) << "gather";

    // Scatter into a sentinel block: the segment comes back and nothing else is written.
    ASSERT_CUDA(cudaMemset(p, 0x5a, block * 2));
    ASSERT_CUDA(nixl::kvtc::permuteLayerRows(
        false, p + s.first * s.h, t, s.rows, s.blockRows, s.layers, s.h, smCount(), nullptr));
    std::vector<uint16_t> back(block);
    ASSERT_CUDA(cudaMemcpy(back.data(), p, block * 2, cudaMemcpyDeviceToHost));
    std::vector<uint16_t> expected(block, 0x5a5a);
    for (size_t r = 0; r < s.rows; ++r) {
        for (size_t l = 0; l < s.layers; ++l) {
            for (size_t f = 0; f < s.h; ++f) {
                expected[physicalIndex(s, r, l, f)] = phys[physicalIndex(s, r, l, f)];
            }
        }
    }
    EXPECT_EQ(back, expected) << "scatter";
}

INSTANTIATE_TEST_SUITE_P(
    kvtc,
    kvtcPermuteTest,
    testing::Combine(
        testing::Values(shape{"WholeSmallBlock", 4, 8, 16, 0, 16},
                        shape{"MidBlockSegment", 4, 8, 16, 6, 3},
                        shape{"Qwen3_8B_Block", 36, 1024, 256, 0, 256},
                        shape{"Qwen3_8B_Tail", 36, 1024, 256, 200, 56},
                        shape{"EightyLayersOneHead", 80, 128, 64, 1, 7},
                        shape{"WidthNotAMultipleOf8", 5, 12, 10, 3, 4},
                        shape{"WidthOne", 3, 1, 9, 2, 5}),
        // 0: aligned bases (16-byte path when the width allows); 1: unaligned (2-byte path).
        testing::Values(size_t{0}, size_t{1})),
    [](const auto &info) {
        return std::get<0>(info.param).name + (std::get<1>(info.param) ? "_Unaligned" : "");
    });

TEST(kvtcPermute, EmptySegmentIsANoOp) {
    EXPECT_EQ(nixl::kvtc::permuteLayerRows(true, nullptr, nullptr, 0, 16, 4, 8, 1, nullptr),
              cudaSuccess);
}

TEST(kvtcPermute, RejectsRowsBeyondTheBlock) {
    EXPECT_EQ(nixl::kvtc::permuteLayerRows(true, nullptr, nullptr, 17, 16, 4, 8, 1, nullptr),
              cudaErrorInvalidValue);
}

TEST(kvtcPermute, RejectsANonPositiveSmCount) {
    EXPECT_EQ(nixl::kvtc::permuteLayerRows(true, nullptr, nullptr, 4, 16, 4, 8, 0, nullptr),
              cudaErrorInvalidValue);
}

// Bandwidth of one Qwen3-8B plane (36 layers x 1024 BF16, 256 tokens) against a plain device
// copy of the same bytes. Buffers rotate past the L2 size so every launch reads HBM.
TEST(kvtcPermute, DISABLED_ReportsBandwidth) {
    SKIP_WITHOUT_CUDA();
    const shape s{"Qwen3_8B_Block", 36, 1024, 256, 0, 256};
    const size_t bytes = s.layers * s.blockRows * s.h * 2;
    int device = 0;
    int l2 = 0;
    ASSERT_CUDA(cudaGetDevice(&device));
    ASSERT_CUDA(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device));
    const size_t sets = std::max<size_t>(2, (4 * size_t(l2) + 2 * bytes - 1) / (2 * bytes));
    std::vector<void *> phys(sets), tm(sets);
    for (size_t k = 0; k < sets; ++k) {
        ASSERT_CUDA(cudaMalloc(&phys[k], bytes));
        ASSERT_CUDA(cudaMalloc(&tm[k], bytes));
    }
    cudaEvent_t start, stop;
    ASSERT_CUDA(cudaEventCreate(&start));
    ASSERT_CUDA(cudaEventCreate(&stop));
    constexpr int iterations = 200;
    const auto timeOf = [&](auto launch) {
        for (int i = 0; i < 5; ++i) {
            launch(i);
        }
        EXPECT_EQ(cudaEventRecord(start), cudaSuccess);
        for (int i = 0; i < iterations; ++i) {
            launch(i);
        }
        EXPECT_EQ(cudaEventRecord(stop), cudaSuccess);
        EXPECT_EQ(cudaEventSynchronize(stop), cudaSuccess);
        float ms = 0;
        EXPECT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
        return ms * 1000.0 / iterations;
    };
    for (bool gather : {true, false}) {
        const double us = timeOf([&](int i) {
            EXPECT_EQ(nixl::kvtc::permuteLayerRows(gather, phys[i % sets], tm[i % sets],
                                                   s.rows, s.blockRows, s.layers, s.h,
                                                   smCount(), nullptr),
                      cudaSuccess);
        });
        std::printf("%s: %.2f us, %.0f GB/s\n", gather ? "gather " : "scatter", us,
                    2.0 * bytes / us / 1e3);
    }
    const double copy = timeOf([&](int i) {
        EXPECT_EQ(cudaMemcpyAsync(tm[i % sets], phys[i % sets], bytes, cudaMemcpyDeviceToDevice),
                  cudaSuccess);
    });
    std::printf("memcpy : %.2f us, %.0f GB/s\n", copy, 2.0 * bytes / copy / 1e3);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    for (size_t k = 0; k < sets; ++k) {
        cudaFree(phys[k]);
        cudaFree(tm[k]);
    }
}

} // namespace
