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
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "backend/backend_aux.h"

namespace descriptors {

namespace {

    using baseList = nixlDescList<nixlMetaDesc>;

    template<class L>
    concept canRemDesc = requires(L &l) { l.remDesc(0); };

    template<class L>
    concept canResize = requires(L &l) { l.resize(0); };

    template<class L>
    concept canTrim = requires(const L &l) { l.trim(); };

    template<class L>
    concept canCompare = requires(const L &l) { l == l; };

    static_assert(canRemDesc<baseList> && !canRemDesc<nixl_meta_dlist_t>);
    static_assert(canResize<baseList> && !canResize<nixl_meta_dlist_t>);
    static_assert(canTrim<baseList> && !canTrim<nixl_meta_dlist_t>);
    static_assert(canCompare<baseList> && !canCompare<nixl_meta_dlist_t>);

    // A list without stride geometry cannot become a transfer list
    static_assert(!std::is_constructible_v<nixl_meta_dlist_t, const baseList &>);
    static_assert(!std::is_assignable_v<nixl_meta_dlist_t &, const baseList &>);

    // A transfer list cannot be converted or sliced to its base
    static_assert(!std::is_convertible_v<nixl_meta_dlist_t &, baseList &>);
    static_assert(!std::is_convertible_v<const nixl_meta_dlist_t &, const baseList &>);
    static_assert(!std::is_convertible_v<nixl_meta_dlist_t *, baseList *>);
    static_assert(!std::is_constructible_v<baseList, const nixl_meta_dlist_t &>);
    static_assert(!std::is_assignable_v<baseList &, const nixl_meta_dlist_t &>);

    struct throwOnCopy {
        operator nixlMetaDesc() const {
            throw std::runtime_error("copy");
        }
    };

    nixlMetaDesc
    makeDesc(uintptr_t addr, size_t len = 512) {
        return nixlMetaDesc(addr, len, 0, nullptr);
    }

    // Descriptors 0..4 with 1 and 3 strided.
    nixl_meta_dlist_t
    makeList() {
        nixl_meta_dlist_t list(VRAM_SEG);
        list.addDesc(makeDesc(0x1000));
        list.emplaceStrided(1024, 4, makeDesc(0x2000));
        list.addDesc(makeDesc(0x3000));
        list.emplaceStrided(2048, 8, makeDesc(0x4000));
        list.emplace(makeDesc(0x5000));
        return list;
    }

    std::vector<nixlDescStride>
    strides(const nixl_meta_dlist_t &list) {
        return {list.strides().begin(), list.strides().end()};
    }

} // namespace

TEST(stridedDescList, NonStridedListHasNoStrides) {
    nixl_meta_dlist_t list(VRAM_SEG);
    list.addDesc(makeDesc(0x1000));
    list.emplace(makeDesc(0x2000));
    EXPECT_TRUE(list.strides().empty());
}

TEST(stridedDescList, EmplaceStridedRecordsIndexInOrder) {
    const nixl_meta_dlist_t list = makeList();
    ASSERT_EQ(list.descCount(), 5);
    const std::vector<nixlDescStride> expected = {{1, 1024, 4}, {3, 2048, 8}};
    EXPECT_EQ(strides(list), expected);
    EXPECT_EQ(list[1].addr, 0x2000u);
    EXPECT_EQ(list[1].len, 512u);
    EXPECT_EQ(list.getIndex(nixlBasicDesc(0x4000, 512, 0)), 3);
}

TEST(stridedDescList, EmplaceStridedThrowLeavesListIntact) {
    nixl_meta_dlist_t list = makeList();
    EXPECT_THROW(list.emplaceStrided(4096, 2, throwOnCopy{}), std::runtime_error);
    EXPECT_EQ(list.descCount(), 5);
    const std::vector<nixlDescStride> expected = {{1, 1024, 4}, {3, 2048, 8}};
    EXPECT_EQ(strides(list), expected);
}

TEST(stridedDescList, ClearDropsStrides) {
    nixl_meta_dlist_t list = makeList();
    list.clear();
    EXPECT_EQ(list.descCount(), 0);
    EXPECT_TRUE(list.strides().empty());
}

TEST(stridedDescList, CopyAndMoveCarryStrides) {
    const nixl_meta_dlist_t list = makeList();
    nixl_meta_dlist_t copy = list;
    EXPECT_EQ(strides(copy), strides(list));
    const nixl_meta_dlist_t moved = std::move(copy);
    EXPECT_EQ(strides(moved), strides(list));
}

TEST(stridedDescList, AppendAfterStrided) {
    nixl_meta_dlist_t list = makeList();
    list.addDesc(makeDesc(0x6000));
    list.emplaceStrided(4096, 2, makeDesc(0x7000));
    ASSERT_EQ(list.descCount(), 7);
    EXPECT_EQ(list.strides().back(), (nixlDescStride{6, 4096, 2}));
}

TEST(stridedDescList, ElementWritesKeepGeometry) {
    nixl_meta_dlist_t list = makeList();
    list[1].addr = 0x9000;
    for (nixlMetaDesc &desc : list) {
        desc.devId = 7;
    }
    const std::vector<nixlDescStride> expected = {{1, 1024, 4}, {3, 2048, 8}};
    EXPECT_EQ(strides(list), expected);
}

TEST(stridedDescList, ToStringIncludesStrides) {
    const nixl_meta_dlist_t list = makeList();
    const std::string compact = list.to_string(true);
    EXPECT_NE(compact.find("count=5"), std::string::npos) << compact;
    EXPECT_NE(compact.find("strides=2"), std::string::npos) << compact;

    const std::string full = list.to_string();
    EXPECT_NE(full.find("strides=2 {idx=1, stride=1024, count=4} {idx=3, stride=2048, count=8}"),
              std::string::npos)
        << full;

    EXPECT_NE(nixl_meta_dlist_t(VRAM_SEG).to_string(true).find("strides=0"), std::string::npos);
}

TEST(stridedDescList, FullRangeGeometry) {
    nixl_meta_dlist_t list(VRAM_SEG);
    const size_t max = std::numeric_limits<size_t>::max();
    list.emplaceStrided(max, max, makeDesc(0x1000));
    const std::vector<nixlDescStride> expected = {{0, max, max}};
    EXPECT_EQ(strides(list), expected);
}

} // namespace descriptors
