/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gpunetio_backend_aux.h"
#include "backend/backend_plugin.h"

#include <gtest/gtest.h>

using nixl::gpunetio::parseStridedWritePlan;
using nixl::gpunetio::stridedSpanCovered;

TEST(GpunetioStridedWritePlan, IgnoresOtherCustomParameters) {
    for (const auto text : {"",
                            "native_channel=1",
                            "gpunetio_strided_write_v2=1,2,3,4",
                            "gpunetio_strided_write_v1",
                            " gpunetio_strided_write_v1=1,2,3,4"}) {
        SCOPED_TRACE(text);
        EXPECT_FALSE(parseStridedWritePlan(text).has_value());
    }
}

TEST(GpunetioStridedWritePlan, ParsesDecimalGeometry) {
    const auto plan = parseStridedWritePlan("gpunetio_strided_write_v1=17,32,64,128");
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->rows, 17u);
    EXPECT_EQ(plan->itemSize, 32u);
    EXPECT_EQ(plan->localStride, 64u);
    EXPECT_EQ(plan->remoteStride, 128u);
}

TEST(GpunetioStridedWritePlan, AcceptsLeadingZerosAndUint32Maximum) {
    const auto plan = parseStridedWritePlan("gpunetio_strided_write_v1=0001,0008,4294967295,08");
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->rows, 1u);
    EXPECT_EQ(plan->itemSize, 8u);
    EXPECT_EQ(plan->localStride, std::numeric_limits<uint32_t>::max());
    EXPECT_EQ(plan->remoteStride, 8u);
}

TEST(GpunetioStridedWritePlan, RejectsInvalidFieldInEveryPosition) {
    for (const auto invalid : {"",
                               "0",
                               "000",
                               "-1",
                               "+1",
                               "0x10",
                               " 1",
                               "1 ",
                               "1\t",
                               "1\n",
                               "1x",
                               "4294967296",
                               "18446744073709551616"}) {
        for (size_t field = 0; field < 4; ++field) {
            std::string text = "gpunetio_strided_write_v1=";
            for (size_t i = 0; i < 4; ++i) {
                if (i != 0) {
                    text += ',';
                }
                text += i == field ? invalid : "1";
            }
            SCOPED_TRACE(text);
            EXPECT_THROW(parseStridedWritePlan(text), std::invalid_argument);
        }
    }
}

TEST(GpunetioStridedWritePlan, RequiresExactlyFourFields) {
    for (const auto fields : {"", "1", "1,2", "1,2,3", "1,2,3,4,", "1,2,3,4,5"}) {
        const std::string text = std::string("gpunetio_strided_write_v1=") + fields;
        SCOPED_TRACE(text);
        EXPECT_THROW(parseStridedWritePlan(text), std::invalid_argument);
    }
}

TEST(GpunetioStridedSpan, CoversExactStridedSpanIncludingGaps) {
    // Three four-byte rows occupy [104, 124), including the gaps between rows.
    EXPECT_TRUE(stridedSpanCovered(104, 3, 4, 8, 100, 24));
    EXPECT_FALSE(stridedSpanCovered(104, 3, 4, 8, 100, 23));
    EXPECT_TRUE(stridedSpanCovered(100, 3, 4, 4, 100, 12));
    EXPECT_TRUE(stridedSpanCovered(104, 1, 4, 1024, 100, 8));
}

TEST(GpunetioStridedSpan, RejectsEmptyOrOverlappingGeometry) {
    EXPECT_FALSE(stridedSpanCovered(100, 0, 4, 8, 100, 32));
    EXPECT_FALSE(stridedSpanCovered(100, 1, 0, 0, 100, 32));
    EXPECT_FALSE(stridedSpanCovered(100, 2, 4, 3, 100, 32));
    EXPECT_FALSE(stridedSpanCovered(100, 1, 4, 0, 100, 32));
}

TEST(GpunetioStridedSpan, RejectsAddressesOutsideRegistration) {
    EXPECT_FALSE(stridedSpanCovered(99, 1, 4, 4, 100, 8));
    EXPECT_FALSE(stridedSpanCovered(108, 1, 4, 4, 100, 8));
    EXPECT_FALSE(stridedSpanCovered(109, 1, 4, 4, 100, 8));
    EXPECT_FALSE(stridedSpanCovered(100, 1, 4, 4, 100, 0));
}

TEST(GpunetioStridedSpan, ChecksSpanAndAddressOverflow) {
    const auto maxSize = std::numeric_limits<size_t>::max();
    const auto maxAddress = std::numeric_limits<uintptr_t>::max();
    EXPECT_TRUE(stridedSpanCovered(0, 2, 1, maxSize - 1, 0, maxSize));
    EXPECT_FALSE(stridedSpanCovered(0, 2, 1, maxSize, 0, maxSize));
    EXPECT_FALSE(stridedSpanCovered(0, maxSize, 1, 2, 0, maxSize));
    EXPECT_TRUE(stridedSpanCovered(maxAddress - 4, 1, 4, 4, maxAddress - 4, 4));
    EXPECT_FALSE(stridedSpanCovered(maxAddress - 3, 1, 4, 4, maxAddress - 3, 4));
}

TEST(GpunetioStridedWritePlan, CompactSgePolicyChecksExplicitAndClampsAuto) {
    using nixl::gpunetio::compactSendSges;
    for (uint32_t device_max = 0; device_max <= 32; ++device_max) {
        SCOPED_TRACE(device_max);
        EXPECT_EQ(compactSendSges(0, device_max), device_max < 2 ? 0u : std::min(14u, device_max));
        for (uint32_t rows = 1; rows <= 14; ++rows) {
            SCOPED_TRACE(rows);
            const uint32_t expected = device_max < 2 || rows > device_max ? 0 : std::max(2u, rows);
            EXPECT_EQ(compactSendSges(rows, device_max), expected);
        }
        EXPECT_EQ(compactSendSges(15, device_max), 0u);
    }
}

TEST(GpunetioStridedWritePlan, EveryCompactWidthPreservesSqAndCqBasicBlockBudget) {
    using nixl::gpunetio::sendWqeBbs;
    using nixl::gpunetio::sendWrCapacity;
    EXPECT_EQ(sendWrCapacity(2048, 2), 2048u);
    EXPECT_EQ(sendWrCapacity(2048, 14), 512u);
    EXPECT_EQ(sendWrCapacity(2048, 10), 682u);
    EXPECT_EQ(sendWrCapacity(2048, 0), 0u);
    for (uint32_t rows = 1; rows <= 14; ++rows) {
        SCOPED_TRACE(rows);
        const uint32_t bbs = sendWqeBbs(rows);
        const uint32_t wrs = sendWrCapacity(RDMA_SEND_QUEUE_SIZE, rows);
        // Independently model the SDK's byte alignment and whole-ring rounding.
        const uint32_t stride_bytes = ((32 + rows * 16 + 63) / 64) * 64;
        uint32_t ring_bytes = 1;
        while (ring_bytes < stride_bytes * wrs) {
            ring_bytes *= 2;
        }
        EXPECT_EQ(ring_bytes, RDMA_SEND_QUEUE_SIZE * 64);
        EXPECT_EQ(ring_bytes / stride_bytes, wrs);
        EXPECT_LE((DOCA_XFER_REQ_SIZE - 1) * bbs + 2, RDMA_SEND_QUEUE_SIZE);
    }
}

#ifdef STATIC_PLUGIN_GPUNETIO
nixlBackendPlugin *
createStaticDocaPlugin();
#else
extern "C" nixlBackendPlugin *
nixl_plugin_init();
#endif

TEST(GpunetioStridedWritePlan, PluginDefaultAndDirectEmptySelectTheSameRows) {
#ifdef STATIC_PLUGIN_GPUNETIO
    const auto *plugin = createStaticDocaPlugin();
#else
    const auto *plugin = nixl_plugin_init();
#endif
    ASSERT_NE(plugin, nullptr);
    const auto defaults = plugin->get_backend_options();
    const auto entry = defaults.find("strided_rows_per_wqe");
    ASSERT_NE(entry, defaults.end());
    EXPECT_TRUE(entry->second.empty());
    const auto plugin_option = nixl::gpunetio::parseCompactRows(entry->second);
    const auto direct_option = nixl::gpunetio::parseCompactRows("");
    EXPECT_TRUE(plugin_option.useDefault);
    EXPECT_TRUE(direct_option.useDefault);
    for (const bool sparse : {false, true}) {
        for (const uint32_t cap : {13u, 14u}) {
            SCOPED_TRACE(sparse);
            SCOPED_TRACE(cap);
            const uint32_t expected = sparse && cap >= 14 ? 14 : 2;
            EXPECT_EQ(nixl::gpunetio::resolveCompactSendSges(plugin_option, sparse, cap), expected);
            EXPECT_EQ(nixl::gpunetio::resolveCompactSendSges(direct_option, sparse, cap), expected);
        }
    }
}

TEST(GpunetioStridedWritePlan, ExplicitRowsAndAutoRetainTheirCapacityPolicy) {
    using nixl::gpunetio::parseCompactRows;
    using nixl::gpunetio::resolveCompactSendSges;
    for (const bool sparse : {false, true}) {
        for (const uint32_t cap : {13u, 14u}) {
            SCOPED_TRACE(sparse);
            SCOPED_TRACE(cap);
            const auto two = parseCompactRows("2");
            const auto automatic = parseCompactRows("auto");
            const auto fourteen = parseCompactRows("14");
            EXPECT_FALSE(two.useDefault);
            EXPECT_FALSE(automatic.useDefault);
            EXPECT_FALSE(fourteen.useDefault);
            EXPECT_EQ(resolveCompactSendSges(two, sparse, cap), 2u);
            EXPECT_EQ(resolveCompactSendSges(automatic, sparse, cap), sparse ? cap : 2u);
            EXPECT_EQ(resolveCompactSendSges(fourteen, sparse, cap),
                      sparse ? (cap < 14 ? 0u : 14u) : 2u);
        }
    }
    for (const auto value : {"0", "15", "-1", "+2", " 2", "2x", "4294967296"}) {
        SCOPED_TRACE(value);
        EXPECT_THROW(parseCompactRows(value), std::invalid_argument);
    }
    EXPECT_EQ(parseCompactRows("02").rows, 2u);
    EXPECT_EQ(resolveCompactSendSges(parseCompactRows(""), true, 1), 0u);
}

TEST(GpunetioStridedWritePlan, DefaultRetryRequiresFirstPeerInvalidValueAndCompleteRollback) {
    using nixl::gpunetio::canRetryDefaultCompactQp;
    for (const bool use_default : {false, true}) {
        for (const bool first_peer : {false, true}) {
            for (const bool rollback_complete : {false, true}) {
                for (const auto status : {DOCA_SUCCESS,
                                          DOCA_ERROR_INVALID_VALUE,
                                          DOCA_ERROR_NO_MEMORY,
                                          DOCA_ERROR_DRIVER}) {
                    for (const uint32_t sges : {2u, 13u, 14u}) {
                        const bool expected = use_default && first_peer && rollback_complete &&
                            status == DOCA_ERROR_INVALID_VALUE && sges == 14;
                        EXPECT_EQ(canRetryDefaultCompactQp(
                                      use_default, first_peer, sges, status, rollback_complete),
                                  expected);
                    }
                }
            }
        }
    }
    for (const auto explicit_option : {"2", "auto", "14"}) {
        const auto option = nixl::gpunetio::parseCompactRows(explicit_option);
        EXPECT_FALSE(
            canRetryDefaultCompactQp(option.useDefault, true, 14, DOCA_ERROR_INVALID_VALUE, true));
    }
}
