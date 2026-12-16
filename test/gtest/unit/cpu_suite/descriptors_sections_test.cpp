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

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "mem_section.h"
#include "nixl_descriptors.h"
#include "serdes/serdes.h"

namespace gtest::cpu_suite {
namespace {

    class testBackendMD : public nixlBackendMD {
    public:
        testBackendMD(bool is_private, uintptr_t addr, size_t len, uint64_t dev_id, std::string tag)
            : nixlBackendMD(is_private),
              addr(addr),
              len(len),
              devId(dev_id),
              tag(std::move(tag)) {}

        uintptr_t addr;
        size_t len;
        uint64_t devId;
        std::string tag;
    };

    class fakeBackendEngine : public nixlBackendEngine {
    public:
        fakeBackendEngine(const std::string &type,
                          nixl_backend_capability_t capabilities =
                              nixl_backend_capability_t::REMOTE | nixl_backend_capability_t::LOCAL,
                          const std::string &agent_name = "test_agent")
            : nixlBackendEngine(makeInitParams(type, agent_name).get(), capabilities) {}

        ~fakeBackendEngine() override {
            for (nixlBackendMD *md : liveRegMDs_) {
                delete md;
            }
            for (nixlBackendMD *md : liveLoadedMDs_) {
                if (liveRegMDs_.count(md) == 0) {
                    delete md;
                }
            }
        }

        nixl_mem_list_t
        getSupportedMems() const override {
            return {DRAM_SEG, VRAM_SEG, BLK_SEG, OBJ_SEG, FILE_SEG};
        }

        nixl_status_t
        registerMem(const nixlBlobDesc &mem,
                    const nixl_mem_t &nixl_mem,
                    nixlBackendMD *&out) override {
            (void)nixl_mem;
            ++registerCalls_;
            if (failRegisterAtCall_ > 0 && registerCalls_ == failRegisterAtCall_) {
                return NIXL_ERR_BACKEND;
            }
            std::string pub = mem.metaInfo.empty() ?
                (getType() + ":meta:" + std::to_string(mem.addr)) :
                mem.metaInfo;
            auto *md = new testBackendMD(true, mem.addr, mem.len, mem.devId, std::move(pub));
            liveRegMDs_.insert(md);
            out = md;
            return NIXL_SUCCESS;
        }

        nixl_status_t
        deregisterMem(nixlBackendMD *meta) override {
            ++deregisterCalls_;
            auto it = liveRegMDs_.find(meta);
            if (it == liveRegMDs_.end()) {
                return NIXL_ERR_NOT_FOUND;
            }
            liveRegMDs_.erase(it);
            if (liveLoadedMDs_.count(meta) == 0) {
                delete meta;
            }
            return NIXL_SUCCESS;
        }

        nixl_status_t
        connect(const std::string &remote_agent) override {
            (void)remote_agent;
            return NIXL_SUCCESS;
        }

        nixl_status_t
        disconnect(const std::string &remote_agent) override {
            (void)remote_agent;
            return NIXL_SUCCESS;
        }

        nixl_status_t
        unloadMD(nixlBackendMD *input) override {
            ++unloadCalls_;
            auto it = liveLoadedMDs_.find(input);
            if (it == liveLoadedMDs_.end()) {
                return NIXL_ERR_NOT_FOUND;
            }
            liveLoadedMDs_.erase(it);
            if (liveRegMDs_.count(input) == 0) {
                delete input;
            }
            return NIXL_SUCCESS;
        }

        nixl_status_t
        getPublicData(const nixlBackendMD *meta, std::string &str) const override {
            ++getPublicDataCalls_;
            if (failGetPublicDataAtCall_ > 0 && getPublicDataCalls_ == failGetPublicDataAtCall_) {
                return NIXL_ERR_BACKEND;
            }
            const auto *typed = dynamic_cast<const testBackendMD *>(meta);
            if (!typed) {
                return NIXL_ERR_INVALID_PARAM;
            }
            str = typed->tag;
            return NIXL_SUCCESS;
        }

        nixl_status_t
        loadLocalMD(nixlBackendMD *input, nixlBackendMD *&output) override {
            ++loadLocalCalls_;
            if (failLoadLocalAtCall_ > 0 && loadLocalCalls_ == failLoadLocalAtCall_) {
                return NIXL_ERR_BACKEND;
            }
            if (reuseLocalMDForSelf_) {
                output = input;
                return NIXL_SUCCESS;
            }
            const auto *typed = dynamic_cast<const testBackendMD *>(input);
            if (!typed) {
                return NIXL_ERR_INVALID_PARAM;
            }
            auto *md = new testBackendMD(
                false, typed->addr, typed->len, typed->devId, typed->tag + ":local");
            liveLoadedMDs_.insert(md);
            output = md;
            return NIXL_SUCCESS;
        }

        nixl_status_t
        loadRemoteMD(const nixlBlobDesc &input,
                     const nixl_mem_t &nixl_mem,
                     const std::string &remote_agent,
                     nixlBackendMD *&output) override {
            (void)nixl_mem;
            ++loadRemoteCalls_;
            if (failLoadRemoteAtCall_ > 0 && loadRemoteCalls_ == failLoadRemoteAtCall_) {
                return NIXL_ERR_BACKEND;
            }
            auto *md = new testBackendMD(
                false, input.addr, input.len, input.devId, remote_agent + ":" + input.metaInfo);
            liveLoadedMDs_.insert(md);
            output = md;
            return NIXL_SUCCESS;
        }

        nixl_status_t
        prepXfer(const nixl_xfer_op_t &operation,
                 const nixl_meta_dlist_t &local,
                 const nixl_meta_dlist_t &remote,
                 const std::string &remote_agent,
                 nixlBackendReqH *&handle,
                 const nixl_opt_b_args_t *opt_args) const override {
            (void)operation;
            (void)local;
            (void)remote;
            (void)remote_agent;
            (void)handle;
            (void)opt_args;
            return NIXL_ERR_NOT_SUPPORTED;
        }

        nixl_status_t
        postXfer(const nixl_xfer_op_t &operation,
                 const nixl_meta_dlist_t &local,
                 const nixl_meta_dlist_t &remote,
                 const std::string &remote_agent,
                 nixlBackendReqH *&handle,
                 const nixl_opt_b_args_t *opt_args) const override {
            (void)operation;
            (void)local;
            (void)remote;
            (void)remote_agent;
            (void)handle;
            (void)opt_args;
            return NIXL_ERR_NOT_SUPPORTED;
        }

        nixl_status_t
        checkXfer(nixlBackendReqH *handle) const override {
            (void)handle;
            return NIXL_ERR_NOT_SUPPORTED;
        }

        nixl_status_t
        releaseReqH(nixlBackendReqH *handle) const override {
            (void)handle;
            return NIXL_ERR_NOT_SUPPORTED;
        }

        void
        setFailRegisterAtCall(size_t call_num) noexcept {
            failRegisterAtCall_ = call_num;
        }

        void
        setFailLoadLocalAtCall(size_t call_num) noexcept {
            failLoadLocalAtCall_ = call_num;
        }

        void
        setFailGetPublicDataAtCall(size_t call_num) noexcept {
            failGetPublicDataAtCall_ = call_num;
        }

        void
        setFailLoadRemoteAtCall(size_t call_num) noexcept {
            failLoadRemoteAtCall_ = call_num;
        }

        void
        setReuseLocalMDForSelf(bool reuse) noexcept {
            reuseLocalMDForSelf_ = reuse;
        }

        size_t
        liveRegCount() const noexcept {
            return liveRegMDs_.size();
        }

        size_t
        liveLoadedCount() const noexcept {
            return liveLoadedMDs_.size();
        }

        size_t
        registerCalls() const noexcept {
            return registerCalls_;
        }

        size_t
        deregisterCalls() const noexcept {
            return deregisterCalls_;
        }

        size_t
        loadRemoteCalls() const noexcept {
            return loadRemoteCalls_;
        }

        size_t
        unloadCalls() const noexcept {
            return unloadCalls_;
        }

    private:
        static std::unique_ptr<nixlBackendInitParams>
        makeInitParams(const std::string &type, const std::string &agent_name) {
            auto params = std::make_unique<nixlBackendInitParams>();
            params->type = type;
            params->localAgent = agent_name;
            params->syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE;
            return params;
        }

        std::unordered_set<nixlBackendMD *> liveRegMDs_;
        std::unordered_set<nixlBackendMD *> liveLoadedMDs_;
        size_t registerCalls_ = 0;
        size_t deregisterCalls_ = 0;
        size_t loadLocalCalls_ = 0;
        mutable size_t getPublicDataCalls_ = 0;
        size_t loadRemoteCalls_ = 0;
        size_t unloadCalls_ = 0;
        size_t failRegisterAtCall_ = 0;
        size_t failLoadLocalAtCall_ = 0;
        size_t failGetPublicDataAtCall_ = 0;
        size_t failLoadRemoteAtCall_ = 0;
        bool reuseLocalMDForSelf_ = false;
    };

    // Releases raw engine pointers before backend_map_t destroys them so test-owned
    // fakeBackendEngine instances are never passed to nixlEngineDeleter.
    class scopedBackendMap {
    public:
        void
        insert(nixlBackendEngine *engine) {
            map_.emplace(engine->getType(), backend_ptr_t(engine));
        }

        backend_map_t &
        get() noexcept {
            return map_;
        }

        ~scopedBackendMap() {
            for (auto &[name, ptr] : map_) {
                (void)ptr.release();
            }
        }

    private:
        backend_map_t map_;
    };

    class exposedMemSection : public nixlMemSection {
    public:
        void
        addSectionDescs(nixlSecDescList descs, nixlBackendEngine *backend) {
            emplace(descs.getType(), backend).addDescs(std::move(descs));
        }
    };

} // namespace

// =============================================================================
// 1. nixlBasicDesc, nixlBlobDesc, and nixlRemoteDesc unit tests
// =============================================================================

TEST(DescriptorsUnitTest, BasicDescConstructionEqualityAndOrdering) {
    const nixlBasicDesc d1(0x1000, 256, 1);
    const nixlBasicDesc d2(d1);
    nixlBasicDesc d3(0, 0, 0);
    d3 = d1;

    EXPECT_EQ(d1.addr, uintptr_t{0x1000});
    EXPECT_EQ(d1.len, size_t{256});
    EXPECT_EQ(d1.devId, uint64_t{1});
    EXPECT_EQ(d1, d2);
    EXPECT_EQ(d1, d3);
    EXPECT_FALSE(d1 != d2);

    // Inequality along each individual field.
    EXPECT_NE(d1, nixlBasicDesc(0x1001, 256, 1));
    EXPECT_NE(d1, nixlBasicDesc(0x1000, 257, 1));
    EXPECT_NE(d1, nixlBasicDesc(0x1000, 256, 2));

    // Ordering criteria: devId, then addr, then len.
    EXPECT_TRUE(nixlBasicDesc(0x9999, 999, 0) < nixlBasicDesc(0x0001, 1, 1));
    EXPECT_TRUE(nixlBasicDesc(0x1000, 512, 1) < nixlBasicDesc(0x1001, 1, 1));
    EXPECT_TRUE(nixlBasicDesc(0x1000, 128, 1) < nixlBasicDesc(0x1000, 256, 1));
    EXPECT_FALSE(d1 < d1);
    EXPECT_FALSE(nixlBasicDesc(0x2000, 64, 2) < nixlBasicDesc(0x1000, 64, 1));
}

TEST(DescriptorsUnitTest, BasicDescCoversEdgeCasesAndOverflow) {
    constexpr uintptr_t max_addr = std::numeric_limits<uintptr_t>::max();
    const nixlBasicDesc reg(1000, 200, 3);

    // Exact match, subrange, and boundaries.
    EXPECT_TRUE(reg.covers(nixlBasicDesc(1000, 200, 3)));
    EXPECT_TRUE(reg.covers(nixlBasicDesc(1050, 100, 3)));
    EXPECT_TRUE(reg.covers(nixlBasicDesc(1000, 0, 3)));
    EXPECT_TRUE(reg.covers(nixlBasicDesc(1200, 0, 3)));

    // Different device, before start, past end.
    EXPECT_FALSE(reg.covers(nixlBasicDesc(1000, 200, 4)));
    EXPECT_FALSE(reg.covers(nixlBasicDesc(999, 10, 3)));
    EXPECT_FALSE(reg.covers(nixlBasicDesc(1100, 101, 3)));
    EXPECT_FALSE(reg.covers(nixlBasicDesc(1201, 0, 3)));

    // Zero-length covering range.
    const nixlBasicDesc zero_reg(500, 0, 1);
    EXPECT_TRUE(zero_reg.covers(nixlBasicDesc(500, 0, 1)));
    EXPECT_FALSE(zero_reg.covers(nixlBasicDesc(500, 1, 1)));
    EXPECT_FALSE(zero_reg.covers(nixlBasicDesc(501, 0, 1)));

    // Top-of-address-space finite range without wraparound.
    const nixlBasicDesc top_reg(max_addr - 63, 63, 0);
    EXPECT_TRUE(top_reg.covers(nixlBasicDesc(max_addr - 32, 32, 0)));
    EXPECT_FALSE(top_reg.covers(nixlBasicDesc(max_addr - 32, 33, 0)));

    // Wraparound in covering range or query must return false.
    const nixlBasicDesc wrap_reg(max_addr - 32, 64, 0);
    EXPECT_FALSE(wrap_reg.covers(nixlBasicDesc(max_addr - 16, 8, 0)));
    EXPECT_FALSE(reg.covers(nixlBasicDesc(1050, max_addr, 3)));

    // Unbounded SIZE_MAX sentinel at addr=0 covers up to max_addr.
    const nixlBasicDesc unbounded_zero(0, SIZE_MAX, 2);
    EXPECT_TRUE(unbounded_zero.covers(nixlBasicDesc(0, SIZE_MAX, 2)));
    EXPECT_TRUE(unbounded_zero.covers(nixlBasicDesc(4096, max_addr - 4096, 2)));
    EXPECT_FALSE(unbounded_zero.covers(nixlBasicDesc(4096, SIZE_MAX, 2)));
}

TEST(DescriptorsUnitTest, BasicDescOverlapsSymmetryAndZeroLength) {
    const nixlBasicDesc a(100, 50, 0);
    const nixlBasicDesc b(149, 50, 0);
    const nixlBasicDesc adj(150, 50, 0);
    const nixlBasicDesc inside(110, 10, 0);

    // Self-overlap, reverse-argument symmetry, and containment symmetry.
    EXPECT_TRUE(a.overlaps(a));
    EXPECT_TRUE(b.overlaps(a));
    EXPECT_FALSE(adj.overlaps(a));
    EXPECT_TRUE(a.overlaps(inside));
    EXPECT_TRUE(inside.overlaps(a));

    // Both-zero-length and reversed zero-length edge cases.
    EXPECT_FALSE(nixlBasicDesc(100, 0, 0).overlaps(nixlBasicDesc(100, 0, 0)));
    EXPECT_FALSE(nixlBasicDesc(100, 50, 0).overlaps(nixlBasicDesc(100, 0, 0)));
    EXPECT_TRUE(nixlBasicDesc(100, 50, 0).overlaps(nixlBasicDesc(125, 0, 0)));
}

TEST(DescriptorsUnitTest, BasicDescSerializeRoundTripAndMalformedBlob) {
    const nixlBasicDesc original(0xdeadbeefULL, 4096, 7);
    const nixl_blob_t serialized = original.serialize();
    ASSERT_EQ(serialized.size(), sizeof(nixlBasicDesc));

    const nixlBasicDesc restored(serialized);
    EXPECT_EQ(restored, original);

    // Malformed blobs (empty, truncated, oversized) reset fields to zero.
    for (const nixl_blob_t &bad :
         {nixl_blob_t{}, serialized.substr(0, sizeof(nixlBasicDesc) - 1), serialized + "extra"}) {
        const nixlBasicDesc invalid(bad);
        EXPECT_EQ(invalid.addr, uintptr_t{0});
        EXPECT_EQ(invalid.len, size_t{0});
        EXPECT_EQ(invalid.devId, uint64_t{0});
    }
}

TEST(DescriptorsUnitTest, BlobDescConstructCompareAndSerializeRoundTrip) {
    const std::string binary_meta("key\0val\x01\xff", 9);
    const nixlBlobDesc d1(0x2000, 128, 2, binary_meta);
    const nixlBlobDesc d2(nixlBasicDesc(0x2000, 128, 2), binary_meta);
    const nixlBlobDesc d_empty(0x2000, 128, 2);

    EXPECT_EQ(d1, d2);
    EXPECT_FALSE(d1 == d_empty);
    EXPECT_TRUE(d_empty.metaInfo.empty());

    // Round-trip with binary metadata including embedded NUL bytes.
    const nixl_blob_t blob1 = d1.serialize();
    EXPECT_EQ(blob1.size(), sizeof(nixlBasicDesc) + binary_meta.size());
    const nixlBlobDesc restored1(blob1);
    EXPECT_EQ(restored1, d1);
    EXPECT_EQ(restored1.metaInfo.size(), binary_meta.size());

    // Round-trip with empty metadata.
    const nixl_blob_t blob_empty = d_empty.serialize();
    EXPECT_EQ(blob_empty.size(), sizeof(nixlBasicDesc));
    const nixlBlobDesc restored_empty(blob_empty);
    EXPECT_EQ(restored_empty, d_empty);

    // Truncated blob resets all fields.
    const nixlBlobDesc bad(blob_empty.substr(0, sizeof(nixlBasicDesc) - 1));
    EXPECT_EQ(bad.addr, uintptr_t{0});
    EXPECT_EQ(bad.len, size_t{0});
    EXPECT_EQ(bad.devId, uint64_t{0});
    EXPECT_TRUE(bad.metaInfo.empty());
}

TEST(DescriptorsUnitTest, RemoteDescConstructCompareAndSerializeRoundTrip) {
    const nixlRemoteDesc r1(0x3000, 512, 4, "peer_alpha");
    const nixlRemoteDesc r2(nixlBasicDesc(0x3000, 512, 4), "peer_alpha");
    const nixlRemoteDesc r_diff(0x3000, 512, 4, "peer_beta");
    const nixlRemoteDesc r_empty(0x3000, 512, 4);

    EXPECT_EQ(r1, r2);
    EXPECT_FALSE(r1 == r_diff);
    EXPECT_FALSE(r1 == r_empty);
    EXPECT_TRUE(r_empty.remoteAgent.empty());

    const nixl_blob_t blob1 = r1.serialize();
    EXPECT_EQ(blob1.size(), sizeof(nixlBasicDesc) + std::string("peer_alpha").size());
    EXPECT_EQ(nixlRemoteDesc(blob1), r1);

    const nixl_blob_t blob_empty = r_empty.serialize();
    EXPECT_EQ(blob_empty.size(), sizeof(nixlBasicDesc));
    EXPECT_EQ(nixlRemoteDesc(blob_empty), r_empty);

    const nixlRemoteDesc bad(blob_empty.substr(0, 4));
    EXPECT_EQ(bad.addr, uintptr_t{0});
    EXPECT_EQ(bad.len, size_t{0});
    EXPECT_EQ(bad.devId, uint64_t{0});
    EXPECT_TRUE(bad.remoteAgent.empty());
}

// =============================================================================
// 2. nixlStrideDesc, nixl_stride_dlist_t, and strided populate tests
// =============================================================================

TEST(StrideDescUnitTest, ConstructionPatternsAndEquality) {
    const nixlStrideDesc contiguous(0x1000, 64, 0, 64, 8);
    const nixlStrideDesc gapped(0x2000, 64, 1, 128, 4);
    const nixlStrideDesc overlapping(0x3000, 64, 2, 32, 4);
    const nixlStrideDesc zero_count(0x4000, 64, 3, 64, 0);

    EXPECT_EQ(contiguous.stride, contiguous.len);
    EXPECT_GT(gapped.stride, gapped.len);
    EXPECT_LT(overlapping.stride, overlapping.len);
    EXPECT_EQ(zero_count.count, size_t{0});

    // Equality and inequality across every field.
    EXPECT_EQ(contiguous, nixlStrideDesc(0x1000, 64, 0, 64, 8));
    EXPECT_NE(contiguous, nixlStrideDesc(0x1001, 64, 0, 64, 8));
    EXPECT_NE(contiguous, nixlStrideDesc(0x1000, 32, 0, 64, 8));
    EXPECT_NE(contiguous, nixlStrideDesc(0x1000, 64, 1, 64, 8));
    EXPECT_NE(contiguous, nixlStrideDesc(0x1000, 64, 0, 128, 8));
    EXPECT_NE(contiguous, nixlStrideDesc(0x1000, 64, 0, 64, 9));
}

TEST(StrideDescUnitTest, StrideDescListCrudTrimAndSerializeRoundTrip) {
    nixl_stride_dlist_t list(DRAM_SEG);
    EXPECT_TRUE(list.isEmpty());
    EXPECT_EQ(list.getType(), DRAM_SEG);

    list.addDesc(nixlStrideDesc(0x1000, 64, 0, 64, 4));
    list.emplace(0x2000, 32, 1, 128, 3);
    list.addDesc(nixlStrideDesc(0x3000, 64, 2, 32, 2));
    list.addDesc(nixlStrideDesc(0x4000, 16, 3, 16, 0));
    ASSERT_EQ(list.descCount(), 4);

    // getIndex matches on base nixlBasicDesc fields.
    EXPECT_EQ(list.getIndex(nixlBasicDesc(0x2000, 32, 1)), 1);
    EXPECT_EQ(list.getIndex(nixlBasicDesc(0x9999, 32, 1)), NIXL_ERR_NOT_FOUND);

    // trim strips stride and count while keeping addr/len/devId/type.
    const nixl_xfer_dlist_t trimmed = list.trim();
    ASSERT_EQ(trimmed.getType(), DRAM_SEG);
    ASSERT_EQ(trimmed.descCount(), 4);
    EXPECT_EQ(trimmed[0], nixlBasicDesc(0x1000, 64, 0));
    EXPECT_EQ(trimmed[1], nixlBasicDesc(0x2000, 32, 1));
    EXPECT_EQ(trimmed[2], nixlBasicDesc(0x3000, 64, 2));
    EXPECT_EQ(trimmed[3], nixlBasicDesc(0x4000, 16, 3));

    // Serialize and deserialize round-trip preserves all fields.
    nixlSerDes ser;
    ASSERT_EQ(list.serialize(&ser), NIXL_SUCCESS);
    nixlSerDes deser;
    ASSERT_EQ(deser.importStr(ser.exportStr()), NIXL_SUCCESS);
    const nixl_stride_dlist_t restored(&deser);
    EXPECT_EQ(restored, list);

    // Cross-type deserialization into nixl_xfer_dlist_t must fail safely (empty list).
    nixlSerDes wrong_deser;
    ASSERT_EQ(wrong_deser.importStr(ser.exportStr()), NIXL_SUCCESS);
    const nixl_xfer_dlist_t wrong_type(&wrong_deser);
    EXPECT_TRUE(wrong_type.isEmpty());

    // Remove and resize operations.
    list.remDesc(1);
    ASSERT_EQ(list.descCount(), 3);
    EXPECT_EQ(list[1], nixlStrideDesc(0x3000, 64, 2, 32, 2));
    EXPECT_THROW(list.remDesc(-1), std::out_of_range);
    EXPECT_THROW(list.remDesc(3), std::out_of_range);

    list.resize(2);
    ASSERT_EQ(list.descCount(), 2);
    list.clear();
    EXPECT_TRUE(list.isEmpty());

    // Empty stride list serialization round-trip preserves memory type.
    nixl_stride_dlist_t empty_list(FILE_SEG);
    nixlSerDes empty_ser;
    ASSERT_EQ(empty_list.serialize(&empty_ser), NIXL_SUCCESS);
    nixlSerDes empty_deser;
    ASSERT_EQ(empty_deser.importStr(empty_ser.exportStr()), NIXL_SUCCESS);
    const nixl_stride_dlist_t restored_empty(&empty_deser);
    EXPECT_EQ(restored_empty.getType(), FILE_SEG);
    EXPECT_TRUE(restored_empty.isEmpty());
}

TEST(StrideDescUnitTest, MetaStrideDescListFlatSizeFindAndGetMetaDesc) {
    nixlBackendMD md1(false);
    nixlBackendMD md2(false);

    nixl_meta_stride_dlist_t empty_runs(DRAM_SEG);
    EXPECT_EQ(empty_runs.flatSize(), size_t{0});

    // Non-uniform runs: run0 has 2 blocks, run1 has 5 blocks, run2 has 1 block.
    nixl_meta_stride_dlist_t runs(DRAM_SEG);
    runs.reserve(3);
    runs.emplace(1000, 16, 0, &md1, 32, 2).start_idx = 0;
    runs.emplace(2000, 64, 1, &md2, 64, 5).start_idx = 2;
    runs.emplace(5000, 8, 2, &md1, 16, 1).start_idx = 7;

    EXPECT_EQ(runs.flatSize(), size_t{8});

    // Use ceiling division (matching nixl_agent's contract) so flat_idx / run_size stays in bounds
    // while exercising both the direct-probe fast path and binary-search fallback in both
    // directions.
    const size_t run_size = (runs.flatSize() + runs.descCount() - 1) / runs.descCount();
    EXPECT_EQ(runs.find(0, run_size).addr, uintptr_t{1000});
    EXPECT_EQ(runs.find(1, run_size).addr, uintptr_t{1000});
    EXPECT_EQ(runs.find(2, run_size).addr, uintptr_t{2000});
    EXPECT_EQ(runs.find(6, run_size).addr, uintptr_t{2000});
    EXPECT_EQ(runs.find(7, run_size).addr, uintptr_t{5000});

    nixlMetaDesc expanded;
    runs.find(4, run_size).getMetaDesc(expanded, 4, 2);
    EXPECT_EQ(expanded.addr, uintptr_t{2000 + 2 * 64});
    EXPECT_EQ(expanded.len, size_t{128});
    EXPECT_EQ(expanded.devId, uint64_t{1});
    EXPECT_EQ(expanded.metadataP, &md2);
}

TEST(StrideDescUnitTest, PopulateStrideDlistValidAndEdgeRejections) {
    nixlBackendMD md1(false);
    nixlBackendMD md2(false);

    nixlSecDescList regs(DRAM_SEG);
    regs.addDesc(nixlSectionDesc(1000, 1024, 0, &md1));
    regs.addDesc(nixlSectionDesc(4000, 512, 1, &md2));

    exposedMemSection section;
    section.addSectionDescs(std::move(regs), nullptr);

    // Valid contiguous + gapped runs across two devices.
    nixl_stride_dlist_t query(DRAM_SEG);
    query.addDesc(nixlStrideDesc(1000, 64, 0, 64, 4));
    query.addDesc(nixlStrideDesc(4000, 32, 1, 128, 3));

    nixl_meta_stride_dlist_t resp(DRAM_SEG);
    ASSERT_EQ(section.populate(query, nullptr, resp), NIXL_SUCCESS);
    ASSERT_EQ(resp.descCount(), 2);
    EXPECT_EQ(resp.flatSize(), size_t{7});
    EXPECT_EQ(resp[0].metadataP, &md1);
    EXPECT_EQ(resp[0].start_idx, size_t{0});
    EXPECT_EQ(resp[1].metadataP, &md2);
    EXPECT_EQ(resp[1].start_idx, size_t{4});

    // Empty query and mismatched memory type return NIXL_ERR_INVALID_PARAM.
    nixl_stride_dlist_t empty_q(DRAM_SEG);
    EXPECT_EQ(section.populate(empty_q, nullptr, resp), NIXL_ERR_INVALID_PARAM);
    nixl_meta_stride_dlist_t wrong_resp(FILE_SEG);
    EXPECT_EQ(section.populate(query, nullptr, wrong_resp), NIXL_ERR_INVALID_PARAM);

    // Unknown backend returns NIXL_ERR_NOT_FOUND.
    fakeBackendEngine other_backend("OTHER");
    EXPECT_EQ(section.populate(query, &other_backend, resp), NIXL_ERR_NOT_FOUND);

    // Invalid geometry cases: count==0, len==0, stride<len, addr+len overflow, span overflow.
    constexpr uintptr_t max_addr = std::numeric_limits<uintptr_t>::max();
    const std::vector<nixlStrideDesc> bad_runs = {
        nixlStrideDesc(1000, 64, 0, 64, 0),
        nixlStrideDesc(1000, 0, 0, 64, 2),
        nixlStrideDesc(1000, 64, 0, 32, 2),
        nixlStrideDesc(max_addr - 10, 32, 0, 32, 1),
        nixlStrideDesc(1000, 1, 0, size_t{1} << 63, 3),
    };
    for (const auto &bad : bad_runs) {
        nixl_stride_dlist_t bad_q(DRAM_SEG);
        bad_q.addDesc(bad);
        EXPECT_EQ(section.populate(bad_q, nullptr, resp), NIXL_ERR_INVALID_PARAM);
        EXPECT_TRUE(resp.isEmpty());
    }

    // Span exceeding registered region returns NIXL_ERR_UNKNOWN and clears resp.
    nixl_stride_dlist_t oob_q(DRAM_SEG);
    oob_q.addDesc(nixlStrideDesc(1000, 64, 0, 64, 4));
    oob_q.addDesc(nixlStrideDesc(1900, 64, 0, 128, 2)); // ends at 2092 > 2024
    EXPECT_EQ(section.populate(oob_q, nullptr, resp), NIXL_ERR_UNKNOWN);
    EXPECT_TRUE(resp.isEmpty());
}

TEST(StrideDescUnitTest, PopulateXferDlistCoalescesAndSplitsStrideRuns) {
    nixlBackendMD md1(false);
    nixlBackendMD md2(false);

    nixlSecDescList regs(DRAM_SEG);
    regs.addDesc(nixlSectionDesc(1000, 1000, 0, &md1));
    regs.addDesc(nixlSectionDesc(2000, 1000, 0, &md2));
    regs.addDesc(nixlSectionDesc(1000, 1000, 1, &md1));

    exposedMemSection section;
    section.addSectionDescs(std::move(regs), nullptr);

    nixl_xfer_dlist_t query(DRAM_SEG);
    // Run 0: 3 contiguous 64-byte blocks on md1, dev 0 -> stride=64, count=3.
    query.addDesc(nixlBasicDesc(1000, 64, 0));
    query.addDesc(nixlBasicDesc(1064, 64, 0));
    query.addDesc(nixlBasicDesc(1128, 64, 0));
    // Run 1: 2 gapped 64-byte blocks with stride=128 on md1, dev 0 (stride changed from 64).
    query.addDesc(nixlBasicDesc(1300, 64, 0));
    query.addDesc(nixlBasicDesc(1428, 64, 0));
    // Run 2: same addr pattern continues across section boundary onto md2 -> must NOT merge!
    query.addDesc(nixlBasicDesc(2000, 64, 0));
    // Run 3: different devId -> must NOT merge!
    query.addDesc(nixlBasicDesc(1000, 64, 1));

    nixl_meta_stride_dlist_t resp(DRAM_SEG);
    ASSERT_EQ(section.populate(query, nullptr, resp), NIXL_SUCCESS);
    ASSERT_EQ(resp.descCount(), 4);
    EXPECT_EQ(resp.flatSize(), size_t{7});

    EXPECT_EQ(resp[0].addr, uintptr_t{1000});
    EXPECT_EQ(resp[0].stride, size_t{64});
    EXPECT_EQ(resp[0].count, size_t{3});
    EXPECT_EQ(resp[0].start_idx, size_t{0});
    EXPECT_EQ(resp[0].metadataP, &md1);

    EXPECT_EQ(resp[1].addr, uintptr_t{1300});
    EXPECT_EQ(resp[1].stride, size_t{128});
    EXPECT_EQ(resp[1].count, size_t{2});
    EXPECT_EQ(resp[1].start_idx, size_t{3});
    EXPECT_EQ(resp[1].metadataP, &md1);

    EXPECT_EQ(resp[2].addr, uintptr_t{2000});
    EXPECT_EQ(resp[2].count, size_t{1});
    EXPECT_EQ(resp[2].start_idx, size_t{5});
    EXPECT_EQ(resp[2].metadataP, &md2);

    EXPECT_EQ(resp[3].addr, uintptr_t{1000});
    EXPECT_EQ(resp[3].devId, uint64_t{1});
    EXPECT_EQ(resp[3].count, size_t{1});
    EXPECT_EQ(resp[3].start_idx, size_t{6});
    EXPECT_EQ(resp[3].metadataP, &md1);
}

// =============================================================================
// 3. nixlDescList<T> & nixlSecDescList CRUD and serialization tests
// =============================================================================

TEST(DescListUnitTest, CrudResizeTrimIndexAndEquality) {
    nixl_reg_dlist_t reg_list(DRAM_SEG, 2);
    ASSERT_EQ(reg_list.descCount(), 2);
    reg_list[0] = nixlBlobDesc(0x100, 32, 0, "m0");
    reg_list[1] = nixlBlobDesc(0x200, 64, 1, "m1");
    reg_list.emplace(0x300, 128, 2, "m2");
    ASSERT_EQ(reg_list.descCount(), 3);

    // Copy and equality checks.
    nixl_reg_dlist_t copy_list(reg_list);
    EXPECT_EQ(copy_list, reg_list);
    copy_list[1].metaInfo = "changed";
    EXPECT_FALSE(copy_list == reg_list);

    nixl_reg_dlist_t diff_type(FILE_SEG);
    diff_type.addDesc(nixlBlobDesc(0x100, 32, 0, "m0"));
    EXPECT_FALSE(diff_type == reg_list);

    // getIndex and remDesc bounds.
    EXPECT_EQ(reg_list.getIndex(nixlBasicDesc(0x200, 64, 1)), 1);
    EXPECT_EQ(reg_list.getIndex(nixlBasicDesc(0x999, 64, 1)), NIXL_ERR_NOT_FOUND);
    EXPECT_THROW(reg_list.remDesc(-1), std::out_of_range);
    EXPECT_THROW(reg_list.remDesc(3), std::out_of_range);

    reg_list.remDesc(1);
    ASSERT_EQ(reg_list.descCount(), 2);
    EXPECT_EQ(reg_list[1], nixlBlobDesc(0x300, 128, 2, "m2"));

    // trim on reg_list and xfer_list.
    const nixl_xfer_dlist_t trimmed = reg_list.trim();
    ASSERT_EQ(trimmed.descCount(), 2);
    EXPECT_EQ(trimmed[0], nixlBasicDesc(0x100, 32, 0));
    EXPECT_EQ(trimmed[1], nixlBasicDesc(0x300, 128, 2));
    EXPECT_EQ(trimmed.trim(), trimmed);

    // Compact string formatting.
    const std::string compact = reg_list.to_string(true);
    EXPECT_NE(compact.find("count=2"), std::string::npos);

    reg_list.resize(1);
    ASSERT_EQ(reg_list.descCount(), 1);
    reg_list.clear();
    EXPECT_TRUE(reg_list.isEmpty());
    EXPECT_THROW(reg_list.remDesc(0), std::out_of_range);
}

TEST(DescListUnitTest, SerializeRoundTripAllMemorySegments) {
    for (const nixl_mem_t mem : {DRAM_SEG, VRAM_SEG, BLK_SEG, OBJ_SEG, FILE_SEG}) {
        nixl_xfer_dlist_t xfer(mem);
        xfer.addDesc(nixlBasicDesc(0x1000, 128, 0));
        xfer.addDesc(nixlBasicDesc(0x2000, 256, 3));

        nixlSerDes ser_xfer;
        ASSERT_EQ(xfer.serialize(&ser_xfer), NIXL_SUCCESS);
        nixlSerDes deser_xfer;
        ASSERT_EQ(deser_xfer.importStr(ser_xfer.exportStr()), NIXL_SUCCESS);
        EXPECT_EQ(nixl_xfer_dlist_t(&deser_xfer), xfer);

        nixl_reg_dlist_t reg(mem);
        reg.addDesc(nixlBlobDesc(0x1000, 128, 0, std::string("a\0b", 3)));
        reg.addDesc(nixlBlobDesc(0x2000, 256, 3, ""));

        nixlSerDes ser_reg;
        ASSERT_EQ(reg.serialize(&ser_reg), NIXL_SUCCESS);
        nixlSerDes deser_reg;
        ASSERT_EQ(deser_reg.importStr(ser_reg.exportStr()), NIXL_SUCCESS);
        EXPECT_EQ(nixl_reg_dlist_t(&deser_reg), reg);
    }

    // Internal/unsupported descriptor list types must reject serialization.
    nixlSerDes ser;
    EXPECT_EQ(nixl_meta_dlist_t(DRAM_SEG).serialize(&ser), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(nixl_meta_stride_dlist_t(DRAM_SEG).serialize(&ser), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(nixl_remote_dlist_t(DRAM_SEG).serialize(&ser), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(nixl_remote_meta_dlist_t(DRAM_SEG).serialize(&ser), NIXL_ERR_NOT_SUPPORTED);
}

TEST(DescListUnitTest, DeserializeRejectsCorruptedAndTruncatedBuffers) {
    nixl_xfer_dlist_t xfer(DRAM_SEG);
    xfer.addDesc(nixlBasicDesc(0x1000, 64, 0));
    xfer.addDesc(nixlBasicDesc(0x2000, 128, 1));

    nixlSerDes ser;
    ASSERT_EQ(xfer.serialize(&ser), NIXL_SUCCESS);
    const std::string wire = ser.exportStr();

    // Every prefix shorter than the full serialized buffer must yield an empty list.
    for (size_t cut = 11; cut < wire.size(); ++cut) {
        nixlSerDes deser;
        ASSERT_EQ(deser.importStr(wire.substr(0, cut)), NIXL_SUCCESS);
        const nixl_xfer_dlist_t parsed(&deser);
        EXPECT_TRUE(parsed.isEmpty()) << "unexpected non-empty list at truncation len=" << cut;
    }

    // Wrong list-type tag ("nixlBDList" deserialized as nixl_reg_dlist_t).
    {
        nixlSerDes deser;
        ASSERT_EQ(deser.importStr(wire), NIXL_SUCCESS);
        EXPECT_TRUE(nixl_reg_dlist_t(&deser).isEmpty());
    }

    // Corrupted payload length for nixl_xfer_dlist_t (n_desc=2, but payload has 1 desc).
    {
        nixlSerDes bad_ser;
        const nixl_mem_t mem = DRAM_SEG;
        const size_t n_desc = 2;
        ASSERT_EQ(bad_ser.addStr("nixlDList", "nixlBDList"), NIXL_SUCCESS);
        ASSERT_EQ(bad_ser.addBuf("t", &mem, sizeof(mem)), NIXL_SUCCESS);
        ASSERT_EQ(bad_ser.addBuf("n", &n_desc, sizeof(n_desc)), NIXL_SUCCESS);
        ASSERT_EQ(bad_ser.addStr("", nixlBasicDesc(0x1000, 64, 0).serialize()), NIXL_SUCCESS);

        nixlSerDes deser;
        ASSERT_EQ(deser.importStr(bad_ser.exportStr()), NIXL_SUCCESS);
        EXPECT_TRUE(nixl_xfer_dlist_t(&deser).isEmpty());
    }

    // Corrupted second element in nixl_reg_dlist_t must clear already-parsed first element.
    {
        nixlSerDes bad_ser;
        const nixl_mem_t mem = DRAM_SEG;
        const size_t n_desc = 2;
        ASSERT_EQ(bad_ser.addStr("nixlDList", "nixlSDList"), NIXL_SUCCESS);
        ASSERT_EQ(bad_ser.addBuf("t", &mem, sizeof(mem)), NIXL_SUCCESS);
        ASSERT_EQ(bad_ser.addBuf("n", &n_desc, sizeof(n_desc)), NIXL_SUCCESS);
        ASSERT_EQ(bad_ser.addStr("", nixlBlobDesc(0x1000, 64, 0, "ok").serialize()), NIXL_SUCCESS);
        ASSERT_EQ(bad_ser.addStr("", "short"), NIXL_SUCCESS);

        nixlSerDes deser;
        ASSERT_EQ(deser.importStr(bad_ser.exportStr()), NIXL_SUCCESS);
        EXPECT_TRUE(nixl_reg_dlist_t(&deser).isEmpty());
    }
}

TEST(DescListUnitTest, SecDescListRemDescsResizeFindSlotAndSerialize) {
    nixlSecDescList list(DRAM_SEG);
    nixlSectionDesc d1(100, 64, 0);
    d1.metaBlob = "blob1";
    nixlSectionDesc d2(300, 64, 0);
    d2.metaBlob = "blob2";
    nixlSectionDesc d3(500, 64, 0);
    d3.metaBlob = "blob3";
    list.addDescs({d3, d1, d2});
    ASSERT_EQ(list.size(), size_t{3});

    // findSlot returns FREE, EXACT, and OVERLAP with exact insertion indices.
    using slot = nixlSecDescList::slot;
    EXPECT_EQ(list.findSlot(nixlBasicDesc(20, 40, 0)), std::make_pair(size_t{0}, slot::FREE));
    EXPECT_EQ(list.findSlot(nixlBasicDesc(200, 40, 0)), std::make_pair(size_t{1}, slot::FREE));
    EXPECT_EQ(list.findSlot(nixlBasicDesc(700, 40, 0)), std::make_pair(size_t{3}, slot::FREE));
    EXPECT_EQ(list.findSlot(nixlBasicDesc(300, 64, 0)), std::make_pair(size_t{1}, slot::EXACT));
    EXPECT_EQ(list.findSlot(nixlBasicDesc(150, 32, 0)).second, slot::OVERLAP);
    EXPECT_EQ(list.findSlot(nixlBasicDesc(280, 32, 0)).second, slot::OVERLAP);

    // nixlSecDescList serializes as nixlSDList and deserializes as nixl_reg_dlist_t.
    nixlSerDes ser;
    ASSERT_EQ(list.serialize(&ser), NIXL_SUCCESS);
    nixlSerDes deser;
    ASSERT_EQ(deser.importStr(ser.exportStr()), NIXL_SUCCESS);
    const nixl_reg_dlist_t parsed(&deser);
    ASSERT_EQ(parsed.descCount(), 3);
    EXPECT_EQ(parsed[0], nixlBlobDesc(100, 64, 0, "blob1"));
    EXPECT_EQ(parsed[1], nixlBlobDesc(300, 64, 0, "blob2"));
    EXPECT_EQ(parsed[2], nixlBlobDesc(500, 64, 0, "blob3"));

    // Growth via resize is prohibited to preserve sort invariant; shrink is allowed.
    EXPECT_THROW(list.resize(4), std::logic_error);

    // remDescs supports unsorted indices and empty indices.
    list.remDescs({});
    EXPECT_EQ(list.size(), size_t{3});
    list.remDescs({2, 0}, nixlSecDescList::order::UNSORTED);
    ASSERT_EQ(list.size(), size_t{1});
    EXPECT_EQ(list[0].addr, uintptr_t{300});

    list.resize(0);
    EXPECT_TRUE(list.isEmpty());
}

TEST(DescListUnitTest, SecDescListAddSortedDescsMergePaths) {
    auto make_sec_desc = [](uintptr_t addr, const std::string &tag) {
        nixlSectionDesc d(addr, 32, 0);
        d.metaBlob = tag;
        return d;
    };

    nixlSecDescList list(DRAM_SEG);
    list.addDescs({make_sec_desc(200, "200"), make_sec_desc(400, "400"), make_sec_desc(600, "600")},
                  nixlSecDescList::order::SORTED);

    // Prepend sorted batch completely before existing elements.
    list.addDescs({make_sec_desc(50, "50"), make_sec_desc(100, "100")},
                  nixlSecDescList::order::SORTED);

    // Append sorted batch completely after existing elements.
    list.addDescs({make_sec_desc(700, "700"), make_sec_desc(800, "800")},
                  nixlSecDescList::order::SORTED);

    // Interleaved sorted batch spanning before front, middle gaps, and near tail to exercise the
    // in-place reverse-merge loop and trailing batch remainder copy in addSortedDescs.
    list.addDescs({make_sec_desc(10, "10"),
                   make_sec_desc(150, "150"),
                   make_sec_desc(300, "300"),
                   make_sec_desc(500, "500"),
                   make_sec_desc(650, "650")},
                  nixlSecDescList::order::SORTED);

    const std::vector<uintptr_t> expected = {
        10, 50, 100, 150, 200, 300, 400, 500, 600, 650, 700, 800};
    ASSERT_EQ(list.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(list[i].addr, expected[i]);
        EXPECT_EQ(list[i].metaBlob, std::to_string(expected[i]));
    }
}

TEST(DescListUnitTest, SecDescListFileSegZeroLenNormalization) {
    using slot = nixlSecDescList::slot;

    nixlSecDescList list(FILE_SEG);
    list.addDesc(nixlSectionDesc(4096, 0, 2));
    ASSERT_EQ(list.size(), size_t{1});
    EXPECT_EQ(list[0].len, SIZE_MAX);

    EXPECT_EQ(list.getIndex(nixlBasicDesc(4096, 0, 2)), 0);
    EXPECT_EQ(list.getIndex(nixlBasicDesc(4096, SIZE_MAX, 2)), 0);
    EXPECT_EQ(list.findSlot(nixlBasicDesc(4096, 0, 2)), std::make_pair(size_t{0}, slot::EXACT));
    EXPECT_EQ(list.findSlot(nixlBasicDesc(8192, 64, 2)), std::make_pair(size_t{1}, slot::OVERLAP));
    EXPECT_EQ(list.findSlot(nixlBasicDesc(0, 4096, 2)), std::make_pair(size_t{0}, slot::FREE));
    EXPECT_EQ(list.getCoveringIndex(nixlBasicDesc(8192, 128, 2)), 0);

    // Register and deregister a len==0 FILE_SEG descriptor through nixlLocalSection.
    fakeBackendEngine file_eng("FILE_BKND", nixl_backend_capability_t::REMOTE);
    nixlLocalSection local_sec;
    nixl_reg_dlist_t file_reg(FILE_SEG);
    file_reg.addDesc(nixlBlobDesc(4096, 0, 2, "file_meta"));
    nixlSecDescList dummy_self(FILE_SEG);
    ASSERT_EQ(local_sec.addDescList(file_reg, &file_eng, dummy_self), NIXL_SUCCESS);

    nixl_xfer_dlist_t q(FILE_SEG);
    q.addDesc(nixlBasicDesc(8192, 256, 2));
    nixl_meta_dlist_t resp(FILE_SEG);
    EXPECT_EQ(local_sec.populate(q, &file_eng, resp), NIXL_SUCCESS);

    ASSERT_EQ(local_sec.remDescList(file_reg, &file_eng), NIXL_SUCCESS);
    EXPECT_EQ(file_eng.liveRegCount(), size_t{0});
    EXPECT_TRUE(local_sec.queryBackends(FILE_SEG)->empty());
}

// =============================================================================
// 4. nixlLocalSection and nixlRemoteSection direct unit tests
// =============================================================================

TEST(MemorySectionUnitTest, LocalSectionAddRemovePopulateAndQueryBackends) {
    fakeBackendEngine backend_a("FAKE_A");
    fakeBackendEngine backend_b("FAKE_B");

    nixlLocalSection local_sec;

    // Null backend rejected.
    nixl_reg_dlist_t reg_a(DRAM_SEG);
    reg_a.addDesc(nixlBlobDesc(0x1000, 256, 0, "a0"));
    reg_a.addDesc(nixlBlobDesc(0x2000, 512, 0, "a1"));
    nixlSecDescList self_a(DRAM_SEG);
    EXPECT_EQ(local_sec.addDescList(reg_a, nullptr, self_a), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(local_sec.remDescList(reg_a, nullptr), NIXL_ERR_INVALID_PARAM);

    // Out-of-range memory types return nullptr from queryBackends.
    const auto invalid_mem = static_cast<nixl_mem_t>(FILE_SEG + 1);
    EXPECT_EQ(local_sec.queryBackends(invalid_mem), nullptr);
    const nixlLocalSection &const_sec = local_sec;
    EXPECT_EQ(const_sec.queryBackends(invalid_mem), nullptr);

    // Register on two backends covering overlapping address ranges.
    ASSERT_EQ(local_sec.addDescList(reg_a, &backend_a, self_a), NIXL_SUCCESS);
    EXPECT_EQ(backend_a.liveRegCount(), size_t{2});
    EXPECT_EQ(self_a.size(), size_t{2});

    nixl_reg_dlist_t reg_b(DRAM_SEG);
    reg_b.addDesc(nixlBlobDesc(0x1000, 256, 0, "b0"));
    nixlSecDescList self_b(DRAM_SEG);
    ASSERT_EQ(local_sec.addDescList(reg_b, &backend_b, self_b), NIXL_SUCCESS);

    const backend_set_t *dram_backends = local_sec.queryBackends(DRAM_SEG);
    ASSERT_NE(dram_backends, nullptr);
    EXPECT_EQ(dram_backends->size(), size_t{2});
    EXPECT_EQ(dram_backends->count(&backend_a), size_t{1});
    EXPECT_EQ(dram_backends->count(&backend_b), size_t{1});

    // Populate selects each backend's own metadata for the same address range.
    nixl_xfer_dlist_t query(DRAM_SEG);
    query.addDesc(nixlBasicDesc(0x1010, 64, 0));

    nixl_meta_dlist_t resp_a(DRAM_SEG);
    nixl_meta_dlist_t resp_b(DRAM_SEG);
    ASSERT_EQ(local_sec.populate(query, &backend_a, resp_a), NIXL_SUCCESS);
    ASSERT_EQ(local_sec.populate(query, &backend_b, resp_b), NIXL_SUCCESS);
    ASSERT_EQ(resp_a.descCount(), 1);
    ASSERT_EQ(resp_b.descCount(), 1);
    EXPECT_NE(resp_a[0].metadataP, nullptr);
    EXPECT_NE(resp_b[0].metadataP, nullptr);
    EXPECT_NE(resp_a[0].metadataP, resp_b[0].metadataP);

    // Unregistered memory type returns NIXL_ERR_NOT_FOUND; out-of-bounds returns NIXL_ERR_UNKNOWN.
    nixl_xfer_dlist_t file_q(FILE_SEG);
    file_q.addDesc(nixlBasicDesc(0, 64, 0));
    nixl_meta_dlist_t file_resp(FILE_SEG);
    EXPECT_EQ(local_sec.populate(file_q, &backend_a, file_resp), NIXL_ERR_NOT_FOUND);

    nixl_xfer_dlist_t oob_q(DRAM_SEG);
    oob_q.addDesc(nixlBasicDesc(0x1000, 512, 0)); // exceeds 256-byte registration
    EXPECT_EQ(local_sec.populate(oob_q, &backend_a, resp_a), NIXL_ERR_UNKNOWN);

    // remDescList is atomic: if any entry is missing, nothing is deregistered.
    nixl_reg_dlist_t partial_missing(DRAM_SEG);
    partial_missing.addDesc(nixlBlobDesc(0x1000, 256, 0, "a0"));
    partial_missing.addDesc(nixlBlobDesc(0x9999, 64, 0, "missing"));
    EXPECT_EQ(local_sec.remDescList(partial_missing, &backend_a), NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(backend_a.liveRegCount(), size_t{2});

    // Removing backend_b's only descriptor erases backend_b from queryBackends.
    ASSERT_EQ(local_sec.remDescList(reg_b, &backend_b), NIXL_SUCCESS);
    EXPECT_EQ(backend_b.liveRegCount(), size_t{0});
    EXPECT_EQ(local_sec.queryBackends(DRAM_SEG)->size(), size_t{1});
    EXPECT_EQ(local_sec.queryBackends(DRAM_SEG)->count(&backend_a), size_t{1});
    EXPECT_EQ(local_sec.populate(query, &backend_b, resp_b), NIXL_ERR_NOT_FOUND);

    // Release self_a/self_b loaded MDs before backends destruct.
    for (const auto &elm : self_a) {
        backend_a.unloadMD(elm.metadataP);
    }
    for (const auto &elm : self_b) {
        backend_b.unloadMD(elm.metadataP);
    }
}

TEST(MemorySectionUnitTest, LocalSectionRollbackOnRegistrationFailures) {
    nixl_reg_dlist_t descs(DRAM_SEG);
    descs.addDesc(nixlBlobDesc(0x1000, 64, 0, "d0"));
    descs.addDesc(nixlBlobDesc(0x2000, 64, 0, "d1"));

    // Case 1: registerMem fails on 2nd descriptor.
    {
        fakeBackendEngine eng("FAIL_REG");
        eng.setFailRegisterAtCall(2);
        nixlLocalSection sec;
        nixlSecDescList self(DRAM_SEG);
        EXPECT_EQ(sec.addDescList(descs, &eng, self), NIXL_ERR_BACKEND);
        EXPECT_EQ(eng.liveRegCount(), size_t{0});
        EXPECT_EQ(eng.liveLoadedCount(), size_t{0});
        EXPECT_TRUE(sec.queryBackends(DRAM_SEG)->empty());
        EXPECT_TRUE(self.isEmpty());
    }

    // Case 2: loadLocalMD fails on 2nd descriptor.
    {
        fakeBackendEngine eng("FAIL_LOCAL_MD");
        eng.setFailLoadLocalAtCall(2);
        nixlLocalSection sec;
        nixlSecDescList self(DRAM_SEG);
        EXPECT_EQ(sec.addDescList(descs, &eng, self), NIXL_ERR_BACKEND);
        EXPECT_EQ(eng.liveRegCount(), size_t{0});
        EXPECT_EQ(eng.liveLoadedCount(), size_t{0});
        EXPECT_TRUE(sec.queryBackends(DRAM_SEG)->empty());
    }

    // Case 3: getPublicData fails on 2nd descriptor with distinct local MD.
    {
        fakeBackendEngine eng("FAIL_PUB");
        eng.setFailGetPublicDataAtCall(2);
        nixlLocalSection sec;
        nixlSecDescList self(DRAM_SEG);
        EXPECT_EQ(sec.addDescList(descs, &eng, self), NIXL_ERR_BACKEND);
        EXPECT_EQ(eng.liveRegCount(), size_t{0});
        EXPECT_EQ(eng.liveLoadedCount(), size_t{0});
    }

    // Case 4: getPublicData fails on 2nd descriptor when backend reuses local MD pointer.
    {
        fakeBackendEngine eng("FAIL_PUB_SHARED");
        eng.setReuseLocalMDForSelf(true);
        eng.setFailGetPublicDataAtCall(2);
        nixlLocalSection sec;
        nixlSecDescList self(DRAM_SEG);
        EXPECT_EQ(sec.addDescList(descs, &eng, self), NIXL_ERR_BACKEND);
        EXPECT_EQ(eng.liveRegCount(), size_t{0});
        EXPECT_EQ(eng.unloadCalls(), size_t{0});
    }
}

TEST(MemorySectionUnitTest, LocalSectionDestructorDeregistersRemainingDescriptors) {
    fakeBackendEngine eng("DTOR_BACKEND", nixl_backend_capability_t::REMOTE);
    {
        nixlLocalSection sec;
        nixl_reg_dlist_t descs(DRAM_SEG);
        descs.addDesc(nixlBlobDesc(0x1000, 64, 0, "x"));
        descs.addDesc(nixlBlobDesc(0x2000, 64, 0, "y"));
        nixlSecDescList self(DRAM_SEG);
        ASSERT_EQ(sec.addDescList(descs, &eng, self), NIXL_SUCCESS);
        EXPECT_EQ(eng.liveRegCount(), size_t{2});
    }
    EXPECT_EQ(eng.liveRegCount(), size_t{0});
    EXPECT_EQ(eng.deregisterCalls(), size_t{2});
}

TEST(MemorySectionUnitTest, LocalToRemoteSerializeRoundTripAndAddElement) {
    fakeBackendEngine local_a("BKND_A", nixl_backend_capability_t::REMOTE);
    fakeBackendEngine local_b("BKND_B", nixl_backend_capability_t::REMOTE);
    fakeBackendEngine local_only("BKND_LOCAL_ONLY", nixl_backend_capability_t::LOCAL);

    fakeBackendEngine remote_a("BKND_A", nixl_backend_capability_t::REMOTE);
    // Deliberately omit BKND_B from remote backend map to verify unknown backends are skipped.
    scopedBackendMap remote_map;
    remote_map.insert(&remote_a);

    nixlLocalSection local_sec;
    nixl_reg_dlist_t reg_a(DRAM_SEG);
    reg_a.addDesc(nixlBlobDesc(0x1000, 256, 0, "pub_a0"));
    reg_a.addDesc(nixlBlobDesc(0x3000, 128, 1, "pub_a1"));
    nixlSecDescList dummy_self(DRAM_SEG);
    ASSERT_EQ(local_sec.addDescList(reg_a, &local_a, dummy_self), NIXL_SUCCESS);

    nixl_reg_dlist_t reg_b(FILE_SEG);
    reg_b.addDesc(nixlBlobDesc(0, 4096, 5, "pub_b0"));
    nixlSecDescList dummy_self_file(FILE_SEG);
    ASSERT_EQ(local_sec.addDescList(reg_b, &local_b, dummy_self_file), NIXL_SUCCESS);

    nixl_reg_dlist_t reg_local(DRAM_SEG);
    reg_local.addDesc(nixlBlobDesc(0x8000, 64, 0, "local_only"));
    nixlSecDescList self_local(DRAM_SEG);
    ASSERT_EQ(local_sec.addDescList(reg_local, &local_only, self_local), NIXL_SUCCESS);

    nixlSerDes ser;
    ASSERT_EQ(local_sec.serialize(&ser), NIXL_SUCCESS);

    {
        nixlRemoteSection remote_sec("peer_1");
        nixlSerDes deser;
        ASSERT_EQ(deser.importStr(ser.exportStr()), NIXL_SUCCESS);
        ASSERT_EQ(remote_sec.loadRemoteData(&deser, remote_map.get()), NIXL_SUCCESS);

        // Only BKND_A (present in remote_map) is loaded; BKND_B was skipped; BKND_LOCAL_ONLY was
        // omitted during serialization.
        EXPECT_EQ(remote_a.liveLoadedCount(), size_t{2});
        EXPECT_EQ(remote_sec.queryBackends(DRAM_SEG)->size(), size_t{1});
        EXPECT_TRUE(remote_sec.queryBackends(FILE_SEG)->empty());

        nixl_xfer_dlist_t q(DRAM_SEG);
        q.addDesc(nixlBasicDesc(0x1020, 64, 0));
        q.addDesc(nixlBasicDesc(0x3010, 32, 1));
        nixl_meta_dlist_t resp(DRAM_SEG);
        ASSERT_EQ(remote_sec.populate(q, &remote_a, resp), NIXL_SUCCESS);
        ASSERT_EQ(resp.descCount(), 2);
        const auto *md0 = dynamic_cast<const testBackendMD *>(resp[0].metadataP);
        const auto *md1 = dynamic_cast<const testBackendMD *>(resp[1].metadataP);
        ASSERT_NE(md0, nullptr);
        ASSERT_NE(md1, nullptr);
        EXPECT_EQ(md0->tag, "peer_1:pub_a0");
        EXPECT_EQ(md1->tag, "peer_1:pub_a1");

        // addElement resolves remote descriptors and handles missing backend / uncovered range.
        nixl_remote_meta_dlist_t remote_resp(DRAM_SEG);
        ASSERT_EQ(
            remote_sec.addElement(nixlRemoteDesc(0x1040, 32, 0, "peer_1"), &remote_a, remote_resp),
            NIXL_SUCCESS);
        ASSERT_EQ(remote_resp.descCount(), 1);
        EXPECT_EQ(remote_resp[0].remoteAgent, "peer_1");
        EXPECT_EQ(remote_resp[0].metadataP, resp[0].metadataP);

        EXPECT_EQ(
            remote_sec.addElement(nixlRemoteDesc(0x1040, 32, 0, "peer_1"), &local_b, remote_resp),
            NIXL_ERR_NOT_FOUND);
        EXPECT_EQ(
            remote_sec.addElement(nixlRemoteDesc(0x9000, 32, 0, "peer_1"), &remote_a, remote_resp),
            NIXL_ERR_UNKNOWN);
    }

    // Remote section destructor unloads all loaded remote MDs.
    EXPECT_EQ(remote_a.liveLoadedCount(), size_t{0});
    EXPECT_EQ(remote_a.unloadCalls(), size_t{2});

    for (const auto &elm : self_local) {
        local_only.unloadMD(elm.metadataP);
    }
}

TEST(MemorySectionUnitTest, LocalSectionSerializePartial) {
    fakeBackendEngine local_a("PART_A", nixl_backend_capability_t::REMOTE);
    fakeBackendEngine local_b("PART_B", nixl_backend_capability_t::REMOTE);
    fakeBackendEngine remote_a("PART_A", nixl_backend_capability_t::REMOTE);
    fakeBackendEngine remote_b("PART_B", nixl_backend_capability_t::REMOTE);

    scopedBackendMap remote_map;
    remote_map.insert(&remote_a);
    remote_map.insert(&remote_b);

    nixlLocalSection local_sec;
    nixl_reg_dlist_t reg(DRAM_SEG);
    reg.addDesc(nixlBlobDesc(0x1000, 128, 0, "p0"));
    reg.addDesc(nixlBlobDesc(0x2000, 128, 0, "p1"));
    nixlSecDescList dummy(DRAM_SEG);
    ASSERT_EQ(local_sec.addDescList(reg, &local_a, dummy), NIXL_SUCCESS);
    ASSERT_EQ(local_sec.addDescList(reg, &local_b, dummy), NIXL_SUCCESS);

    // Empty mem_elms serializes zero sections.
    {
        nixlSerDes ser;
        nixl_reg_dlist_t empty(DRAM_SEG);
        ASSERT_EQ(local_sec.serializePartial(&ser, {&local_a}, empty), NIXL_SUCCESS);
        nixlSerDes deser;
        ASSERT_EQ(deser.importStr(ser.exportStr()), NIXL_SUCCESS);
        nixlRemoteSection remote_sec("peer_empty");
        ASSERT_EQ(remote_sec.loadRemoteData(&deser, remote_map.get()), NIXL_SUCCESS);
        EXPECT_TRUE(remote_sec.queryBackends(DRAM_SEG)->empty());
    }

    // Subset of descriptors + subset of backends.
    {
        nixlSerDes ser;
        nixl_reg_dlist_t subset(DRAM_SEG);
        subset.addDesc(nixlBlobDesc(0x2000, 128, 0, "p1"));
        ASSERT_EQ(local_sec.serializePartial(&ser, {&local_a}, subset), NIXL_SUCCESS);

        nixlSerDes deser;
        ASSERT_EQ(deser.importStr(ser.exportStr()), NIXL_SUCCESS);
        nixlRemoteSection remote_sec("peer_partial");
        ASSERT_EQ(remote_sec.loadRemoteData(&deser, remote_map.get()), NIXL_SUCCESS);
        EXPECT_EQ(remote_a.liveLoadedCount(), size_t{1});
        EXPECT_EQ(remote_b.liveLoadedCount(), size_t{0});

        nixl_xfer_dlist_t q_present(DRAM_SEG);
        q_present.addDesc(nixlBasicDesc(0x2000, 64, 0));
        nixl_xfer_dlist_t q_omitted(DRAM_SEG);
        q_omitted.addDesc(nixlBasicDesc(0x1000, 64, 0));
        nixl_meta_dlist_t resp(DRAM_SEG);
        EXPECT_EQ(remote_sec.populate(q_present, &remote_a, resp), NIXL_SUCCESS);
        EXPECT_EQ(remote_sec.populate(q_omitted, &remote_a, resp), NIXL_ERR_UNKNOWN);
    }

    // Requesting an unregistered descriptor returns NIXL_ERR_NOT_FOUND.
    {
        nixlSerDes ser;
        nixl_reg_dlist_t missing(DRAM_SEG);
        missing.addDesc(nixlBlobDesc(0x9000, 64, 0, "none"));
        EXPECT_EQ(local_sec.serializePartial(&ser, {&local_a}, missing), NIXL_ERR_NOT_FOUND);
    }
}

TEST(MemorySectionUnitTest, RemoteSectionDuplicateOverlapAndRollback) {
    fakeBackendEngine remote_a("ROLL_A", nixl_backend_capability_t::REMOTE);
    scopedBackendMap remote_map;
    remote_map.insert(&remote_a);

    auto serialize_single_section = [](const std::string &bknd, const nixl_reg_dlist_t &descs) {
        nixlSerDes ser;
        const size_t seg_count = 1;
        EXPECT_EQ(ser.addBuf("nixlSecElms", &seg_count, sizeof(seg_count)), NIXL_SUCCESS);
        EXPECT_EQ(ser.addStr("bknd", bknd), NIXL_SUCCESS);
        EXPECT_EQ(descs.serialize(&ser), NIXL_SUCCESS);
        return ser.exportStr();
    };

    nixlRemoteSection remote_sec("peer_roll");

    // Initial load: [100, 164) and [500, 564).
    nixl_reg_dlist_t initial(DRAM_SEG);
    initial.addDesc(nixlBlobDesc(100, 64, 0, "m100"));
    initial.addDesc(nixlBlobDesc(500, 64, 0, "m500"));
    {
        nixlSerDes deser;
        ASSERT_EQ(deser.importStr(serialize_single_section("ROLL_A", initial)), NIXL_SUCCESS);
        ASSERT_EQ(remote_sec.loadRemoteData(&deser, remote_map.get()), NIXL_SUCCESS);
    }
    ASSERT_EQ(remote_a.liveLoadedCount(), size_t{2});
    const size_t calls_after_initial = remote_a.loadRemoteCalls();

    // Exact duplicate with identical metadata is idempotently accepted with no extra loadRemoteMD.
    {
        nixlSerDes deser;
        ASSERT_EQ(deser.importStr(serialize_single_section("ROLL_A", initial)), NIXL_SUCCESS);
        EXPECT_EQ(remote_sec.loadRemoteData(&deser, remote_map.get()), NIXL_SUCCESS);
        EXPECT_EQ(remote_a.loadRemoteCalls(), calls_after_initial);
        EXPECT_EQ(remote_a.liveLoadedCount(), size_t{2});
    }

    // Batch with an interior insertion [300, 364), a tail insertion [700, 764), and then an
    // overlapping descriptor [532, 596) must fail with NIXL_ERR_NOT_ALLOWED and roll back both.
    nixl_reg_dlist_t overlap_batch(DRAM_SEG);
    overlap_batch.addDesc(nixlBlobDesc(300, 64, 0, "m300"));
    overlap_batch.addDesc(nixlBlobDesc(700, 64, 0, "m700"));
    overlap_batch.addDesc(nixlBlobDesc(532, 64, 0, "overlap"));
    {
        nixlSerDes deser;
        ASSERT_EQ(deser.importStr(serialize_single_section("ROLL_A", overlap_batch)), NIXL_SUCCESS);
        EXPECT_EQ(remote_sec.loadRemoteData(&deser, remote_map.get()), NIXL_ERR_NOT_ALLOWED);
    }
    EXPECT_EQ(remote_a.liveLoadedCount(), size_t{2});

    // Verify rolled-back entries [300, 364) and [700, 764) are absent while [100, 164) and
    // [500, 564) remain intact.
    nixl_meta_dlist_t resp(DRAM_SEG);
    nixl_xfer_dlist_t q_check(DRAM_SEG);
    q_check.addDesc(nixlBasicDesc(300, 64, 0));
    EXPECT_EQ(remote_sec.populate(q_check, &remote_a, resp), NIXL_ERR_UNKNOWN);
    q_check.clear();
    q_check.addDesc(nixlBasicDesc(700, 64, 0));
    EXPECT_EQ(remote_sec.populate(q_check, &remote_a, resp), NIXL_ERR_UNKNOWN);
    q_check.clear();
    q_check.addDesc(nixlBasicDesc(100, 64, 0));
    q_check.addDesc(nixlBasicDesc(500, 64, 0));
    EXPECT_EQ(remote_sec.populate(q_check, &remote_a, resp), NIXL_SUCCESS);

    // Exact duplicate with DIFFERENT metaBlob must fail with NIXL_ERR_NOT_ALLOWED and roll back.
    nixl_reg_dlist_t conflict_batch(DRAM_SEG);
    conflict_batch.addDesc(nixlBlobDesc(300, 64, 0, "m300"));
    conflict_batch.addDesc(nixlBlobDesc(100, 64, 0, "m100_conflict"));
    {
        nixlSerDes deser;
        ASSERT_EQ(deser.importStr(serialize_single_section("ROLL_A", conflict_batch)),
                  NIXL_SUCCESS);
        EXPECT_EQ(remote_sec.loadRemoteData(&deser, remote_map.get()), NIXL_ERR_NOT_ALLOWED);
    }
    EXPECT_EQ(remote_a.liveLoadedCount(), size_t{2});
}

TEST(MemorySectionUnitTest, RemoteSectionLoadFailureErrorsAndLocalDataLifecycle) {
    // Backend failure mid-batch on a newly created section rolls back and removes the section.
    {
        fakeBackendEngine remote_fail("FAIL_LOAD", nixl_backend_capability_t::REMOTE);
        remote_fail.setFailLoadRemoteAtCall(2);
        scopedBackendMap remote_map;
        remote_map.insert(&remote_fail);

        nixl_reg_dlist_t descs(DRAM_SEG);
        descs.addDesc(nixlBlobDesc(100, 64, 0, "a"));
        descs.addDesc(nixlBlobDesc(200, 64, 0, "b"));

        nixlSerDes ser;
        const size_t seg_count = 1;
        ASSERT_EQ(ser.addBuf("nixlSecElms", &seg_count, sizeof(seg_count)), NIXL_SUCCESS);
        ASSERT_EQ(ser.addStr("bknd", "FAIL_LOAD"), NIXL_SUCCESS);
        ASSERT_EQ(descs.serialize(&ser), NIXL_SUCCESS);

        nixlSerDes deser;
        ASSERT_EQ(deser.importStr(ser.exportStr()), NIXL_SUCCESS);
        nixlRemoteSection remote_sec("peer_fail");
        EXPECT_EQ(remote_sec.loadRemoteData(&deser, remote_map.get()), NIXL_ERR_BACKEND);
        EXPECT_EQ(remote_fail.liveLoadedCount(), size_t{0});
        EXPECT_TRUE(remote_sec.queryBackends(DRAM_SEG)->empty());
    }

    // Backend without supportsRemote() returns NIXL_ERR_UNKNOWN.
    {
        fakeBackendEngine no_remote("NO_REM", nixl_backend_capability_t::LOCAL);
        scopedBackendMap remote_map;
        remote_map.insert(&no_remote);

        nixl_reg_dlist_t descs(DRAM_SEG);
        descs.addDesc(nixlBlobDesc(100, 64, 0, "a"));

        nixlSerDes ser;
        const size_t seg_count = 1;
        ASSERT_EQ(ser.addBuf("nixlSecElms", &seg_count, sizeof(seg_count)), NIXL_SUCCESS);
        ASSERT_EQ(ser.addStr("bknd", "NO_REM"), NIXL_SUCCESS);
        ASSERT_EQ(descs.serialize(&ser), NIXL_SUCCESS);

        nixlSerDes deser;
        ASSERT_EQ(deser.importStr(ser.exportStr()), NIXL_SUCCESS);
        nixlRemoteSection remote_sec("peer_norem");
        EXPECT_EQ(remote_sec.loadRemoteData(&deser, remote_map.get()), NIXL_ERR_UNKNOWN);
        EXPECT_TRUE(remote_sec.queryBackends(DRAM_SEG)->empty());
    }

    // Malformed deserializer streams return errors cleanly.
    {
        scopedBackendMap empty_map;
        nixlRemoteSection remote_sec("peer_bad");

        nixlSerDes empty_deser;
        EXPECT_EQ(remote_sec.loadRemoteData(&empty_deser, empty_map.get()), NIXL_ERR_MISMATCH);

        nixlSerDes missing_bknd_ser;
        const size_t seg_count = 1;
        ASSERT_EQ(missing_bknd_ser.addBuf("nixlSecElms", &seg_count, sizeof(seg_count)),
                  NIXL_SUCCESS);
        nixlSerDes missing_bknd_deser;
        ASSERT_EQ(missing_bknd_deser.importStr(missing_bknd_ser.exportStr()), NIXL_SUCCESS);
        EXPECT_EQ(remote_sec.loadRemoteData(&missing_bknd_deser, empty_map.get()),
                  NIXL_ERR_INVALID_PARAM);

        nixlSerDes empty_list_ser;
        ASSERT_EQ(empty_list_ser.addBuf("nixlSecElms", &seg_count, sizeof(seg_count)),
                  NIXL_SUCCESS);
        ASSERT_EQ(empty_list_ser.addStr("bknd", "ANY"), NIXL_SUCCESS);
        ASSERT_EQ(nixl_reg_dlist_t(DRAM_SEG).serialize(&empty_list_ser), NIXL_SUCCESS);
        nixlSerDes empty_list_deser;
        ASSERT_EQ(empty_list_deser.importStr(empty_list_ser.exportStr()), NIXL_SUCCESS);
        EXPECT_EQ(remote_sec.loadRemoteData(&empty_list_deser, empty_map.get()),
                  NIXL_ERR_NOT_FOUND);
    }

    // loadLocalData, removeLocalData, and validity flag lifecycle.
    {
        fakeBackendEngine self_eng("SELF_BKND");
        nixlLocalSection local_sec;
        nixlRemoteSection self_remote("self_agent");

        EXPECT_TRUE(self_remote.isValid());
        EXPECT_EQ(self_remote.loadLocalData(nixlSecDescList(DRAM_SEG), &self_eng),
                  NIXL_ERR_UNKNOWN);

        nixl_reg_dlist_t reg(DRAM_SEG);
        reg.addDesc(nixlBlobDesc(0x1000, 128, 0, "s0"));
        reg.addDesc(nixlBlobDesc(0x2000, 128, 0, "s1"));
        nixlSecDescList self_descs(DRAM_SEG);
        ASSERT_EQ(local_sec.addDescList(reg, &self_eng, self_descs), NIXL_SUCCESS);
        ASSERT_EQ(self_remote.loadLocalData(std::move(self_descs), &self_eng), NIXL_SUCCESS);
        EXPECT_EQ(self_eng.liveLoadedCount(), size_t{2});

        nixl_xfer_dlist_t q(DRAM_SEG);
        q.addDesc(nixlBasicDesc(0x1000, 64, 0));
        nixl_meta_dlist_t resp(DRAM_SEG);
        EXPECT_EQ(self_remote.populate(q, &self_eng, resp), NIXL_SUCCESS);

        // Removing a mix of present and absent descriptors unloads only present ones.
        nixl_reg_dlist_t rem_one(DRAM_SEG);
        rem_one.addDesc(nixlBlobDesc(0x1000, 128, 0, "s0"));
        rem_one.addDesc(nixlBlobDesc(0x9999, 64, 0, "absent"));
        self_remote.removeLocalData(rem_one, self_eng);
        EXPECT_EQ(self_eng.liveLoadedCount(), size_t{1});
        EXPECT_EQ(self_remote.populate(q, &self_eng, resp), NIXL_ERR_UNKNOWN);

        // Removing the last descriptor erases the section and backend entry.
        nixl_reg_dlist_t rem_last(DRAM_SEG);
        rem_last.addDesc(nixlBlobDesc(0x2000, 128, 0, "s1"));
        self_remote.removeLocalData(rem_last, self_eng);
        EXPECT_EQ(self_eng.liveLoadedCount(), size_t{0});
        EXPECT_TRUE(self_remote.queryBackends(DRAM_SEG)->empty());

        // Safe no-op on already-empty section.
        self_remote.removeLocalData(rem_last, self_eng);

        self_remote.invalidate();
        EXPECT_FALSE(self_remote.isValid());
    }
}

} // namespace gtest::cpu_suite
