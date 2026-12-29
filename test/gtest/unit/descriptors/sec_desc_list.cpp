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
#include <limits>
#include <random>
#include <vector>

#include "backend/backend_xfer_descs.h"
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

TEST_F(secDescListTest, ForEachJoinsStridedSequences) {
    constexpr size_t block = 64;
    constexpr int int_max = std::numeric_limits<int>::max();
    constexpr int int_min = std::numeric_limits<int>::min();
    constexpr auto no_side = nixl_strided_side_t::NONE;
    constexpr auto local_side = nixl_strided_side_t::LOCAL;
    constexpr auto remote_side = nixl_strided_side_t::REMOTE;

    struct run {
        size_t stride;
        size_t count;
    };

    // {local index, remote index, block count, stride in bytes or 0}
    using entry = std::array<size_t, 4>;

    struct testCase {
        const char *name;
        nixl_strided_side_t side;
        std::vector<int> local, remote;
        std::vector<entry> expected;
        std::vector<run> localRuns = {{block, 16}};
        std::vector<run> remoteRuns = {{block, 16}};
        bool skipMerge = false;
        nixl_status_t status = NIXL_SUCCESS;
    };

    const auto singles = [](const std::vector<int> &local_idx, const std::vector<int> &remote_idx) {
        std::vector<entry> out;
        for (size_t i = 0; i < local_idx.size(); ++i) {
            out.push_back(
                {static_cast<size_t>(local_idx[i]), static_cast<size_t>(remote_idx[i]), 1, 0});
        }
        return out;
    };

    const std::vector<int> strided{1, 3, 5, 7};
    const std::vector<int> dense{8, 9, 10, 11};
    const std::vector<testCase> cases = {
        {"local side", local_side, strided, dense, {{1, 8, 4, 2 * block}}},
        {"remote side", remote_side, dense, strided, {{8, 1, 4, 2 * block}}},
        {"strided on the other side", local_side, dense, strided, singles(dense, strided)},
        {"no side", no_side, strided, dense, singles(strided, dense)},
        {"skipped merging",
         local_side,
         strided,
         dense,
         singles(strided, dense),
         {{block, 16}},
         {{block, 16}},
         true},
        {"dense pairs stay dense", local_side, {0, 1, 2, 3}, dense, {{0, 8, 4, 0}}},
        {"dense, then strided",
         local_side,
         {0, 1, 2, 3, 5, 7, 9},
         {0, 1, 2, 3, 4, 5, 6},
         {{0, 0, 4, 0}, {5, 4, 3, 2 * block}}},
        {"step changes",
         local_side,
         {0, 3, 6, 7, 9, 11, 15},
         {0, 1, 2, 3, 4, 5, 6},
         {{0, 0, 3, 3 * block}, {7, 3, 3, 2 * block}, {15, 6, 1, 0}}},
        {"repeated and backward steps",
         local_side,
         {6, 6, 8, 10, 3},
         {0, 1, 2, 3, 4},
         {{6, 0, 1, 0}, {6, 1, 3, 2 * block}, {3, 4, 1, 0}}},
        {"other index stops growing by one",
         local_side,
         strided,
         {0, 1, 2, 9},
         {{1, 0, 3, 2 * block}, {7, 9, 1, 0}}},
        {"other side in a sparse run",
         local_side,
         strided,
         {0, 1, 2, 3},
         singles(strided, {0, 1, 2, 3}),
         {{block, 16}},
         {{2 * block, 16}}},
        {"unit step in a sparse run",
         local_side,
         {0, 1, 2, 3},
         {0, 1, 2, 3},
         {{0, 0, 4, 3 * block}},
         {{3 * block, 8}}},
        {"overlapping blocks",
         local_side,
         {0, 2, 4, 6},
         {0, 1, 2, 3},
         singles({0, 2, 4, 6}, {0, 1, 2, 3}),
         {{block / 2, 8}}},
        {"strided side crosses runs",
         local_side,
         {1, 3, 5, 7, 9, 11},
         {0, 1, 2, 3, 4, 5},
         {{1, 0, 4, 2 * block}, {9, 4, 2, 2 * block}},
         {{block, 8}, {block, 8}}},
        {"other side crosses runs",
         local_side,
         {0, 2, 4, 6},
         {6, 7, 8, 9},
         {{0, 6, 2, 2 * block}, {4, 8, 2, 2 * block}},
         {{block, 16}},
         {{block, 8}, {block, 8}}},
        {"other side ends after the first pair",
         local_side,
         {0, 2, 4},
         {7, 8, 9},
         {{0, 7, 1, 0}, {2, 8, 2, 2 * block}},
         {{block, 16}},
         {{block, 8}, {block, 8}}},
        {"blocks 2^40 bytes apart",
         local_side,
         {0, 3},
         {0, 1},
         {{0, 0, 2, size_t{3} << 40}},
         {{size_t{1} << 40, 4}},
         {{block, 4}}},
        {"negative index",
         local_side,
         {0, 2, -2},
         {0, 1, 2},
         {{0, 0, 2, 2 * block}},
         {{block, 16}},
         {{block, 16}},
         false,
         NIXL_ERR_INVALID_PARAM},
        // Runs longer than INT_MAX + 1 blocks, where INT_MIN as unsigned would continue INT_MAX
        {"INT_MIN after INT_MAX",
         local_side,
         {int_max - 2, int_max - 1, int_max, int_min},
         {0, 1, 2, 3},
         {{int_max - 2, 0, 3, 2 * block}},
         {{2 * block, size_t{int_max} + 9}},
         {{block, 8}},
         false,
         NIXL_ERR_INVALID_PARAM},
        {"INT_MIN after INT_MAX on the other side",
         local_side,
         strided,
         {int_max - 2, int_max - 1, int_max, int_min},
         {{1, int_max - 2, 3, 2 * block}},
         {{block, 16}},
         {{block, size_t{int_max} + 9}},
         false,
         NIXL_ERR_INVALID_PARAM},
    };

    const auto make_runs = [block](const std::vector<run> &runs) {
        nixl_meta_stride_dlist_t list(DRAM_SEG);
        uintptr_t addr = 0x100000;
        size_t start_idx = 0;
        for (const run &r : runs) {
            list.emplace(addr, block, 0, nullptr, r.stride, r.count).start_idx = start_idx;
            start_idx += r.count;
            addr += r.stride * r.count + 0x100000;
        }
        return list;
    };

    for (const testCase &c : cases) {
        SCOPED_TRACE(c.name);
        const auto local_runs = make_runs(c.localRuns);
        const auto remote_runs = make_runs(c.remoteRuns);
        const nixlXferDescs descs(
            nixlIndexDescs(local_runs, remote_runs, c.local, c.remote, c.skipMerge));
        std::vector<entry> entries;
        const auto result = descs.forEach(
            [&](size_t idx,
                const nixlMetaStrideDesc &local_run,
                size_t local_idx,
                const nixlMetaStrideDesc &remote_run,
                size_t remote_idx,
                size_t count,
                size_t stride = 0) {
                EXPECT_EQ(idx, entries.size());
                EXPECT_LT(local_idx - local_run.start_idx, local_run.count);
                EXPECT_LT(remote_idx - remote_run.start_idx, remote_run.count);
                entries.push_back({local_idx, remote_idx, count, stride});
            },
            c.side);
        EXPECT_EQ(result.status, c.status);
        EXPECT_EQ(entries, c.expected);
        if (c.status == NIXL_SUCCESS) {
            EXPECT_EQ(result.descCount, entries.size());
            EXPECT_EQ(result.totalBytes, c.local.size() * block);
        }
    }
}

} // namespace descriptors
