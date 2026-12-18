// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../../src/plugins/ucx/memory_policy.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>

TEST(UcxMemoryPolicy, ValidRangeRequiresAddressLengthAndNoOverflow) {
    EXPECT_TRUE(nixl::ucx::validMemoryRange(0x1000, 64));
    EXPECT_FALSE(nixl::ucx::validMemoryRange(0, 64));
    EXPECT_FALSE(nixl::ucx::validMemoryRange(0x1000, 0));
    EXPECT_FALSE(nixl::ucx::validMemoryRange(std::numeric_limits<uintptr_t>::max() - 1, 2));
}

TEST(UcxMemoryPolicy, DescriptorCheckAcceptsDramAndVramOnly) {
    EXPECT_EQ(nixl::ucx::validateMemoryDescriptor(nixlBlobDesc(0x1000, 64, 0), VRAM_SEG),
              NIXL_SUCCESS);
    EXPECT_EQ(nixl::ucx::validateMemoryDescriptor(nixlBlobDesc(0x1000, 64, 0), DRAM_SEG),
              NIXL_SUCCESS);
    EXPECT_EQ(nixl::ucx::validateMemoryDescriptor(nixlBlobDesc(0x1000, 64, 0), FILE_SEG),
              NIXL_ERR_NOT_SUPPORTED);
    EXPECT_EQ(nixl::ucx::validateMemoryDescriptor(nixlBlobDesc(0, 64, 0), DRAM_SEG),
              NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(nixl::ucx::validateMemoryDescriptor(nixlBlobDesc(0x1000, 0, 0), VRAM_SEG),
              NIXL_ERR_INVALID_PARAM);
}

TEST(UcxMemoryPolicy, RegisteredTypeMatchesHostOrRequiredDevice) {
    constexpr unsigned host = 0;
    constexpr unsigned device = 3;
    EXPECT_TRUE(nixl::ucx::registeredMemoryTypeMatches(DRAM_SEG, host, host, device));
    EXPECT_TRUE(nixl::ucx::registeredMemoryTypeMatches(VRAM_SEG, device, host, device));
    EXPECT_FALSE(nixl::ucx::registeredMemoryTypeMatches(VRAM_SEG, host, host, device));
    EXPECT_FALSE(nixl::ucx::registeredMemoryTypeMatches(DRAM_SEG, device, host, device));
    EXPECT_FALSE(nixl::ucx::registeredMemoryTypeMatches(FILE_SEG, host, host, device));
}
