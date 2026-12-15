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
#include <limits>
#include <random>
#include <vector>

#include "mem_section.h"

namespace descriptors {

class secDescListTest : public ::testing::Test {
protected:
    static constexpr uint64_t defaultDevId = 1;
    static constexpr size_t defaultLen = 64;

    static nixlSectionDesc
    makeDesc(uintptr_t addr, uint64_t dev_id = defaultDevId, size_t len = defaultLen) {
        return nixlSectionDesc(addr, len, dev_id);
    }

    nixlSecDescList
    makeList() {
        return nixlSecDescList(DRAM_SEG);
    }

    nixlSecDescList
    makeList(std::initializer_list<uintptr_t> addrs) {
        auto list = makeList();
        std::vector<nixlSectionDesc> batch;
        batch.reserve(addrs.size());
        for (auto a : addrs) {
            batch.push_back(makeDesc(a));
        }
        list.addDescs(std::move(batch));
        assertSorted(list);
        return list;
    }

    static void
    assertSorted(const nixlSecDescList &list) {
        ASSERT_TRUE(std::is_sorted(list.begin(), list.end()));
    }

    static void
    expectAddrs(const nixlSecDescList &list, const std::vector<uintptr_t> &expected) {
        ASSERT_EQ(list.descCount(), static_cast<int>(expected.size()));
        ASSERT_TRUE(std::is_sorted(list.begin(), list.end()));

        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_EQ(list[i].addr, expected[i]) << "mismatch at index " << i;
            EXPECT_EQ(list[i].devId, defaultDevId) << "devId mismatch at index " << i;
            EXPECT_EQ(list[i].len, defaultLen) << "len mismatch at index " << i;
        }
    }

    static void
    expectAddrsDevIds(const nixlSecDescList &list,
                      const std::vector<std::pair<uint64_t, uintptr_t>> &expected) {
        ASSERT_EQ(list.descCount(), static_cast<int>(expected.size()));
        ASSERT_TRUE(std::is_sorted(list.begin(), list.end()));

        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_EQ(list[i].addr, expected[i].first) << "addr mismatch at index " << i;
            EXPECT_EQ(list[i].devId, expected[i].second) << "devId mismatch at index " << i;
            EXPECT_EQ(list[i].len, defaultLen) << "len mismatch at index " << i;
        }
    }
};

class testMemSection : public nixlMemSection {
public:
    void
    addDescs(nixlSecDescList descs) {
        nixlSecDescList &target = emplace(descs.getType(), nullptr);
        target.addDescs(std::move(descs));
    }
};

TEST_F(secDescListTest, EmptyBatchOnEmptyList) {
    auto list = makeList();
    list.addDescs({});
    ASSERT_TRUE(list.isEmpty());
}

TEST_F(secDescListTest, EmptyBatchOnNonEmptyList) {
    auto list = makeList({100, 200});
    list.addDescs({});
    expectAddrs(list, {100, 200});
}

TEST_F(secDescListTest, SingleElementBatch) {
    auto list = makeList({20, 40});

    list.addDescs({makeDesc(10)});
    expectAddrs(list, {10, 20, 40});

    list.addDescs({makeDesc(30)});
    expectAddrs(list, {10, 20, 30, 40});

    list.addDescs({makeDesc(50)});
    expectAddrs(list, {10, 20, 30, 40, 50});
}

TEST_F(secDescListTest, AllAfterAppend) {
    auto list = makeList({10, 20});
    list.addDescs({makeDesc(30), makeDesc(40)});
    expectAddrs(list, {10, 20, 30, 40});
}

TEST_F(secDescListTest, AllBeforePrepend) {
    auto list = makeList({30, 40});
    list.addDescs({makeDesc(10), makeDesc(20)});
    expectAddrs(list, {10, 20, 30, 40});
}

TEST_F(secDescListTest, InterleavedMerge) {
    auto list = makeList({10, 30, 50});
    list.addDescs({makeDesc(20), makeDesc(40)});
    expectAddrs(list, {10, 20, 30, 40, 50});
}

TEST_F(secDescListTest, UnsortedInput) {
    auto list = makeList({40, 10, 30, 20});
    expectAddrs(list, {10, 20, 30, 40});
}

TEST_F(secDescListTest, SortedInput) {
    auto list = makeList();
    list.addDescs({makeDesc(10), makeDesc(20), makeDesc(30)}, nixlSecDescList::order::SORTED);
    expectAddrs(list, {10, 20, 30});
}

TEST_F(secDescListTest, SortedHintWithUnsortedInputDies) {
    auto list = makeList();
    EXPECT_DEBUG_DEATH(
        list.addDescs({makeDesc(30), makeDesc(10), makeDesc(20)}, nixlSecDescList::order::SORTED),
        "");
}

TEST_F(secDescListTest, OtherListOverload) {
    auto list = makeList({20, 40});
    auto other = makeList({10, 30, 50});

    list.addDescs(std::move(other));
    expectAddrs(list, {10, 20, 30, 40, 50});
}

TEST_F(secDescListTest, DuplicateDescriptors) {
    auto list = makeList({10, 20});
    list.addDescs({makeDesc(10), makeDesc(20)});
    expectAddrs(list, {10, 10, 20, 20});
}

TEST_F(secDescListTest, MultipleDevIds) {
    auto list = makeList();

    // empty batch
    list.addDescs({});
    expectAddrsDevIds(list, {});

    // single element
    list.addDesc(makeDesc(50, 1));
    expectAddrsDevIds(list, {{50, 1}});

    // all after existing
    list.addDescs({makeDesc(100, 1), makeDesc(10, 2)});
    expectAddrsDevIds(list, {{50, 1}, {100, 1}, {10, 2}});

    // all before existing
    list.addDescs({makeDesc(10, 1), makeDesc(50, 0)});
    expectAddrsDevIds(list, {{50, 0}, {10, 1}, {50, 1}, {100, 1}, {10, 2}});

    // interleaved
    list.addDescs({makeDesc(10, 0), makeDesc(75, 1), makeDesc(200, 1), makeDesc(20, 2)});
    expectAddrsDevIds(
        list, {{10, 0}, {50, 0}, {10, 1}, {50, 1}, {75, 1}, {100, 1}, {200, 1}, {10, 2}, {20, 2}});
}

TEST_F(secDescListTest, AddRandomBatches) {
    constexpr size_t total_elements = 4096;

    auto list = makeList();

    std::mt19937 rng(42);
    std::uniform_int_distribution<uintptr_t> addr_dist(1, 1000000);
    std::uniform_int_distribution<uint64_t> dev_dist(0, 8);
    std::uniform_int_distribution<size_t> len_dist(1, 64);
    std::uniform_int_distribution<size_t> batch_dist(1, 256);

    size_t num_added = 0;
    while (num_added < total_elements) {
        size_t batch_size = std::min(batch_dist(rng), total_elements - num_added);

        std::vector<nixlSectionDesc> batch;
        batch.reserve(batch_size);
        for (size_t j = 0; j < batch_size; ++j) {
            batch.push_back(makeDesc(addr_dist(rng), dev_dist(rng), len_dist(rng)));
        }

        list.addDescs(std::move(batch));

        num_added += batch_size;
        ASSERT_EQ(static_cast<size_t>(list.descCount()), num_added);
        assertSorted(list);
    }
}

TEST_F(secDescListTest, RemoteSlotNormalizesUnboundedDescriptors) {
    using slot = nixlSecDescList::slot;
    for (const auto mem : {FILE_SEG, BLK_SEG, OBJ_SEG}) {
        nixlSecDescList list(mem);
        nixlSectionDesc desc(4096, 0, 1);
        const auto [index, state] = list.findSlot(desc);
        ASSERT_EQ(state, slot::FREE);
        list.addDescAt(index, std::move(desc));
        EXPECT_EQ(list[index].len, SIZE_MAX);
        EXPECT_EQ(list.findSlot(nixlBasicDesc(4096, 0, 1)).second, slot::EXACT);
        EXPECT_EQ(list.findSlot(nixlBasicDesc(8192, 64, 1)).second, slot::OVERLAP);
    }
}

TEST_F(secDescListTest, ZeroLenFileSegQuery) {
    nixlSecDescList list(FILE_SEG);
    // Simulate addDescList behavior: zero-length FILE_SEG is stored as SIZE_MAX
    nixlSectionDesc desc(0, SIZE_MAX, 0);
    list.addDesc(desc);

    // Query with len=0 should match the stored SIZE_MAX entry
    nixlBasicDesc query(0, 0, 0);
    EXPECT_EQ(list.getIndex(query), 0);
}

TEST_F(secDescListTest, ZeroLenBlkSegQuery) {
    nixlSecDescList list(BLK_SEG);
    nixlSectionDesc desc(100, SIZE_MAX, 1);
    list.addDesc(desc);

    nixlBasicDesc query(100, 0, 1);
    EXPECT_EQ(list.getIndex(query), 0);
}

TEST_F(secDescListTest, ZeroLenObjSegQuery) {
    nixlSecDescList list(OBJ_SEG);
    nixlSectionDesc desc(200, SIZE_MAX, 2);
    list.addDesc(desc);

    nixlBasicDesc query(200, 0, 2);
    EXPECT_EQ(list.getIndex(query), 0);
}

TEST_F(secDescListTest, UnboundedFileSegCoversFiniteRangeFromNonzeroOffset) {
    nixlSecDescList list(FILE_SEG);
    list.addDesc(nixlSectionDesc(4096, 0, 0));

    EXPECT_EQ(list.getCoveringIndex(nixlBasicDesc(4096, 64, 0)), 0);
    EXPECT_EQ(list.getCoveringIndex(nixlBasicDesc(8192, 64, 0)), 0);
}

TEST_F(secDescListTest, UnboundedFileSegDoesNotCoverEarlierRange) {
    nixlSecDescList list(FILE_SEG);
    list.addDesc(nixlSectionDesc(4096, 0, 0));

    EXPECT_EQ(list.getCoveringIndex(nixlBasicDesc(0, 64, 0)), -1);
}

TEST_F(secDescListTest, FiniteFileSegDoesNotCoverOverflowingRange) {
    nixlSecDescList list(FILE_SEG);
    list.addDesc(nixlSectionDesc(4096, 4096, 0));

    EXPECT_EQ(list.getCoveringIndex(nixlBasicDesc(4160, SIZE_MAX, 0)), -1);
}

TEST_F(secDescListTest, UnboundedFileSegDoesNotCoverOverflowingRange) {
    nixlSecDescList list(FILE_SEG);
    list.addDesc(nixlSectionDesc(4096, 0, 0));

    EXPECT_EQ(list.getCoveringIndex(nixlBasicDesc(4160, SIZE_MAX, 0)), -1);
}

TEST_F(secDescListTest, OverflowingFiniteFileSegDoesNotCoverRange) {
    constexpr uintptr_t max_addr = std::numeric_limits<uintptr_t>::max();
    nixlSecDescList list(FILE_SEG);
    list.addDesc(nixlSectionDesc(max_addr - 64, 128, 0));

    EXPECT_EQ(list.getCoveringIndex(nixlBasicDesc(max_addr - 32, 16, 0)), -1);
}

TEST_F(secDescListTest, PopulateWalksOrderedSectionsAndDevices) {
    nixlBackendMD metadata1(false);
    nixlBackendMD metadata2(false);
    nixlBackendMD metadata3(false);

    nixlSecDescList registrations(DRAM_SEG);
    registrations.addDesc(nixlSectionDesc(100, 64, 1, &metadata1));
    for (uintptr_t addr : {200, 300, 400}) {
        registrations.addDesc(nixlSectionDesc(addr, 64, 1, &metadata1));
    }
    registrations.addDesc(nixlSectionDesc(500, 64, 1, &metadata2));
    registrations.addDesc(nixlSectionDesc(100, 64, 2, &metadata3));

    testMemSection section;
    section.addDescs(std::move(registrations));

    auto check = [&](auto &response) {
        nixl_xfer_dlist_t query(DRAM_SEG);
        query.addDesc(nixlBasicDesc(112, 16, 1));
        query.addDesc(nixlBasicDesc(508, 16, 1));
        query.addDesc(nixlBasicDesc(112, 16, 2));

        ASSERT_EQ(section.populate(query, nullptr, response), NIXL_SUCCESS);
        ASSERT_EQ(response.descCount(), 3);
        EXPECT_EQ(response[0].metadataP, &metadata1);
        EXPECT_EQ(response[1].metadataP, &metadata2);
        EXPECT_EQ(response[2].metadataP, &metadata3);

        query.clear();
        query.addDesc(nixlBasicDesc(112, 16, 1));
        query.addDesc(nixlBasicDesc(480, 16, 1));
        if (section.populate(query, nullptr, response) != NIXL_ERR_UNKNOWN || !response.isEmpty()) {
            ADD_FAILURE() << "An unregistered gap must fail and clear the response";
        }
    };
    nixl_meta_dlist_t descriptors(DRAM_SEG);
    nixl_meta_stride_dlist_t strides(DRAM_SEG);
    check(descriptors);
    check(strides);
}

TEST_F(secDescListTest, PopulateFallsBackForDisorderedQueries) {
    nixlBackendMD metadata1(false);
    nixlBackendMD metadata2(false);

    nixlSecDescList registrations(DRAM_SEG);
    registrations.addDesc(nixlSectionDesc(100, 64, 1, &metadata1));
    registrations.addDesc(nixlSectionDesc(200, 64, 1, &metadata2));

    testMemSection section;
    section.addDescs(std::move(registrations));

    nixl_xfer_dlist_t query(DRAM_SEG);
    query.addDesc(nixlBasicDesc(208, 16, 1));
    query.addDesc(nixlBasicDesc(112, 16, 1));

    nixl_meta_dlist_t response(DRAM_SEG);
    ASSERT_EQ(section.populate(query, nullptr, response), NIXL_SUCCESS);
    ASSERT_EQ(response.descCount(), 2);
    EXPECT_EQ(response[0].metadataP, &metadata2);
    EXPECT_EQ(response[1].metadataP, &metadata1);
}

TEST_F(secDescListTest, ZeroLenQueryNotFound) {
    nixlSecDescList list(FILE_SEG);
    nixlSectionDesc desc(0, SIZE_MAX, 0);
    list.addDesc(desc);

    // Different addr should not match
    nixlBasicDesc query(1, 0, 0);
    EXPECT_EQ(list.getIndex(query), NIXL_ERR_NOT_FOUND);
}

TEST_F(secDescListTest, ZeroLenDramSegQueryNotRewritten) {
    nixlSecDescList list(DRAM_SEG);
    // For DRAM_SEG, len=0 must remain len=0 — a stored SIZE_MAX entry must NOT match.
    nixlSectionDesc stored(0, SIZE_MAX, 0);
    list.addDesc(stored);

    nixlBasicDesc query(0, 0, 0);
    EXPECT_EQ(list.getIndex(query), NIXL_ERR_NOT_FOUND);
}

TEST_F(secDescListTest, AddDescNormalizesZeroLenFileSeg) {
    nixlSecDescList list(FILE_SEG);
    nixlSectionDesc desc(0, 0, 0);
    list.addDesc(desc);

    EXPECT_EQ(list[0].len, SIZE_MAX);
}

TEST_F(secDescListTest, AddDescNormalizesZeroLenBlkSeg) {
    nixlSecDescList list(BLK_SEG);
    nixlSectionDesc desc(100, 0, 1);
    list.addDesc(desc);

    EXPECT_EQ(list[0].len, SIZE_MAX);
}

TEST_F(secDescListTest, AddDescNormalizesZeroLenObjSeg) {
    nixlSecDescList list(OBJ_SEG);
    nixlSectionDesc desc(200, 0, 2);
    list.addDesc(desc);

    EXPECT_EQ(list[0].len, SIZE_MAX);
}

TEST_F(secDescListTest, AddDescsBatchNormalizesZeroLen) {
    nixlSecDescList list(FILE_SEG);
    std::vector<nixlSectionDesc> batch;
    batch.emplace_back(0, 0, 0);
    batch.emplace_back(64, 0, 1);
    list.addDescs(std::move(batch));

    EXPECT_EQ(list[0].len, SIZE_MAX);
    EXPECT_EQ(list[1].len, SIZE_MAX);
}

TEST_F(secDescListTest, AddDescsSingleElementNormalizesZeroLen) {
    nixlSecDescList list(OBJ_SEG);
    std::vector<nixlSectionDesc> batch;
    batch.emplace_back(128, 0, 0);
    list.addDescs(std::move(batch));

    EXPECT_EQ(list[0].len, SIZE_MAX);
}

TEST_F(secDescListTest, AddDescsFromOtherListNormalizesZeroLen) {
    nixlSecDescList src(BLK_SEG);
    src.addDesc(nixlSectionDesc(256, 0, 0));

    nixlSecDescList dst(BLK_SEG);
    dst.addDescs(std::move(src));

    EXPECT_EQ(dst[0].len, SIZE_MAX);
}

TEST_F(secDescListTest, AddDescDoesNotNormalizeDramSeg) {
    nixlSecDescList list(DRAM_SEG);
    nixlSectionDesc desc(0, 0, 0);
    list.addDesc(desc);

    EXPECT_EQ(list[0].len, 0);
}

TEST_F(secDescListTest, AddDescsDoesNotNormalizeDramSeg) {
    nixlSecDescList list(DRAM_SEG);
    std::vector<nixlSectionDesc> batch;
    batch.emplace_back(0, 0, 0);
    batch.emplace_back(64, 0, 1);
    list.addDescs(std::move(batch));

    EXPECT_EQ(list[0].len, 0);
    EXPECT_EQ(list[1].len, 0);
}

TEST_F(secDescListTest, OverlapsHandlesUnboundedAndOverflowingRanges) {
    constexpr uintptr_t max_addr = std::numeric_limits<uintptr_t>::max();

    EXPECT_FALSE(nixlBasicDesc(100, 50, 0).overlaps(nixlBasicDesc(150, 50, 0)));
    EXPECT_TRUE(nixlBasicDesc(100, 51, 0).overlaps(nixlBasicDesc(150, 50, 0)));
    EXPECT_FALSE(nixlBasicDesc(100, 50, 0).overlaps(nixlBasicDesc(100, 50, 1)));
    EXPECT_FALSE(nixlBasicDesc(100, 0, 0).overlaps(nixlBasicDesc(100, 50, 0)));
    EXPECT_TRUE(nixlBasicDesc(150, 0, 0).overlaps(nixlBasicDesc(100, 100, 0)));

    EXPECT_TRUE(nixlBasicDesc(4096, SIZE_MAX, 0).overlaps(nixlBasicDesc(8192, 64, 0)));
    EXPECT_TRUE(nixlBasicDesc(8192, 64, 0).overlaps(nixlBasicDesc(4096, SIZE_MAX, 0)));
    EXPECT_FALSE(nixlBasicDesc(4096, SIZE_MAX, 0).overlaps(nixlBasicDesc(0, 4096, 0)));

    EXPECT_TRUE(nixlBasicDesc(max_addr - 64, 128, 0).overlaps(nixlBasicDesc(max_addr - 16, 8, 0)));
    EXPECT_FALSE(nixlBasicDesc(max_addr - 64, 128, 0).overlaps(nixlBasicDesc(0, 16, 0)));
}

TEST_F(secDescListTest, OverlapsAnyDetectsNeighborOverlaps) {
    nixlSecDescList list(DRAM_SEG);
    EXPECT_FALSE(list.overlapsAny(nixlBasicDesc(100, 64, 0)));

    list.addDesc(nixlSectionDesc(200, 64, 0));
    list.addDesc(nixlSectionDesc(100, 64, 0));

    EXPECT_TRUE(list.overlapsAny(nixlBasicDesc(100, 64, 0)));
    EXPECT_TRUE(list.overlapsAny(nixlBasicDesc(100, 32, 0)));
    EXPECT_TRUE(list.overlapsAny(nixlBasicDesc(100, 128, 0)));
    EXPECT_TRUE(list.overlapsAny(nixlBasicDesc(150, 60, 0)));
    EXPECT_TRUE(list.overlapsAny(nixlBasicDesc(232, 64, 0)));

    EXPECT_FALSE(list.overlapsAny(nixlBasicDesc(0, 100, 0)));
    EXPECT_FALSE(list.overlapsAny(nixlBasicDesc(164, 36, 0)));
    EXPECT_FALSE(list.overlapsAny(nixlBasicDesc(264, 64, 0)));
    EXPECT_FALSE(list.overlapsAny(nixlBasicDesc(100, 64, 1)));

    nixlSecDescList file_list(FILE_SEG);
    file_list.addDesc(nixlSectionDesc(4096, 0, 1));
    EXPECT_TRUE(file_list.overlapsAny(nixlBasicDesc(4096, 0, 1)));
    EXPECT_TRUE(file_list.overlapsAny(nixlBasicDesc(8192, 64, 1)));
    EXPECT_FALSE(file_list.overlapsAny(nixlBasicDesc(0, 4096, 1)));
}

TEST_F(secDescListTest, FindOverlappingRangeAndDescRefs) {
    nixlSecDescList list(DRAM_SEG);
    EXPECT_EQ(list.findOverlappingRange(nixlBasicDesc(100, 64, 0)), std::make_pair(0UL, 0UL));

    for (uintptr_t addr : {100UL, 200UL, 300UL}) {
        nixlSectionDesc desc(addr, 64, 0);
        desc.initRemoteRef();
        const auto [first, last] = list.findOverlappingRange(desc);
        ASSERT_EQ(first, last);
        list.addDescAt(first, std::move(desc));
    }

    EXPECT_EQ(list.findOverlappingRange(nixlBasicDesc(0, 100, 0)), std::make_pair(0UL, 0UL));
    EXPECT_EQ(list.findOverlappingRange(nixlBasicDesc(164, 36, 0)), std::make_pair(1UL, 1UL));
    EXPECT_EQ(list.findOverlappingRange(nixlBasicDesc(364, 64, 0)), std::make_pair(3UL, 3UL));
    EXPECT_EQ(list.findOverlappingRange(nixlBasicDesc(200, 64, 0)), std::make_pair(1UL, 2UL));
    EXPECT_EQ(list.findOverlappingRange(nixlBasicDesc(200, 32, 0)), std::make_pair(1UL, 2UL));
    EXPECT_EQ(list.findOverlappingRange(nixlBasicDesc(100, 128, 0)), std::make_pair(0UL, 2UL));
    EXPECT_EQ(list.findOverlappingRange(nixlBasicDesc(150, 200, 0)), std::make_pair(0UL, 3UL));

    for (const auto mem : {BLK_SEG, OBJ_SEG, FILE_SEG}) {
        nixlSecDescList unbounded(mem);
        unbounded.addDescAt(0, nixlSectionDesc(4096, 0, 1));
        EXPECT_EQ(unbounded.findOverlappingRange(nixlBasicDesc(4096, 0, 1)),
                  std::make_pair(0UL, 1UL));
        EXPECT_EQ(unbounded.findOverlappingRange(nixlBasicDesc(8192, 64, 1)),
                  std::make_pair(0UL, 1UL));
        EXPECT_EQ(unbounded.findOverlappingRange(nixlBasicDesc(0, 4096, 1)),
                  std::make_pair(0UL, 0UL));
    }

    // Verify populate and addElement hold descriptor refs while handles are live and clear on error
    testMemSection section;
    section.addDescs(std::move(list));

    nixl_xfer_dlist_t query(DRAM_SEG);
    query.addDesc(nixlBasicDesc(100, 16, 0));
    query.addDesc(nixlBasicDesc(116, 16, 0));
    query.addDesc(nixlBasicDesc(200, 16, 0));

    nixl_meta_dlist_t meta_resp(DRAM_SEG);
    nixlDescRefVec refs;
    ASSERT_EQ(section.populate(query, nullptr, meta_resp, &refs), NIXL_SUCCESS);
    ASSERT_EQ(refs.size(), 2UL);
    EXPECT_FALSE(refs[0].isIdle());
    EXPECT_FALSE(refs[1].isIdle());

    nixl_xfer_dlist_t bad_query(DRAM_SEG);
    bad_query.addDesc(nixlBasicDesc(100, 16, 0));
    bad_query.addDesc(nixlBasicDesc(900, 16, 0));
    EXPECT_EQ(section.populate(bad_query, nullptr, meta_resp, &refs), NIXL_ERR_UNKNOWN);
    EXPECT_TRUE(refs.empty());

    nixl_meta_stride_dlist_t stride_resp(DRAM_SEG);
    std::vector<nixlDescRefPtr> stride_refs;
    ASSERT_EQ(section.populate(query, nullptr, stride_resp, &stride_refs), NIXL_SUCCESS);
    ASSERT_EQ(stride_refs.size(), static_cast<size_t>(stride_resp.descCount()));
    for (const auto &r : stride_refs) {
        EXPECT_FALSE(r.isIdle());
    }
}

} // namespace descriptors
