/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "hf3fs_kv_backend.h"
#include <KvCacheLib.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <memory>
#include <thread>

namespace {
namespace kv = hf3fs::kvcache::lib;

std::shared_ptr<kv::KvCacheLibClient>
inMemory(const std::string &) {
    return kv::KvCacheLibClient::createInMemory(1);
}

class hf3fsKvTest : public testing::Test {
protected:
    nixl_b_params_t params_{{"launcher_path", "test"},
                            {"table", "blocks"},
                            {"max_blob_bytes", "16"},
                            {"slot_bytes", "24"},
                            {"batch_size", "2"},
                            {"thread_count", "2"}};
    nixlBackendInitParams init_{};
    std::string arena_;
    std::unique_ptr<nixlHf3fsKvEngine> engine_;
    std::vector<nixlBackendMD *> metadata_;
    nixl_meta_dlist_t local_{DRAM_SEG};
    nixl_meta_dlist_t remote_{OBJ_SEG};

    void
    SetUp() override {
        init_.localAgent = "test";
        init_.type = "HF3FS_KV";
        init_.customParams = &params_;
        engine_ = std::make_unique<nixlHf3fsKvEngine>(&init_, inMemory);
    }

    void
    TearDown() override {
        for (auto *md : metadata_) {
            EXPECT_EQ(engine_->deregisterMem(md), NIXL_SUCCESS);
        }
    }

    void
    setMode(const std::string &mode, size_t slot_bytes = 16) {
        engine_.reset();
        params_["mem_config"] = mode;
        params_["slot_bytes"] = std::to_string(slot_bytes);
        engine_ = std::make_unique<nixlHf3fsKvEngine>(&init_, inMemory);
    }

    nixlMetaDesc
    registerDram(std::string &buffer) {
        const auto addr = reinterpret_cast<uintptr_t>(buffer.data());
        nixlBackendMD *md = nullptr;
        EXPECT_EQ(engine_->registerMem(nixlBlobDesc(addr, buffer.size(), 0, ""), DRAM_SEG, md),
                  NIXL_SUCCESS);
        metadata_.push_back(md);
        return nixlMetaDesc(addr, buffer.size(), 0, md);
    }

    void
    add(const std::string &key, const nixlMetaDesc &desc, size_t registered_length = 0) {
        const auto id = metadata_.size();
        nixlBackendMD *md = nullptr;
        ASSERT_EQ(engine_->registerMem(nixlBlobDesc(0, registered_length, id, key), OBJ_SEG, md),
                  NIXL_SUCCESS);
        metadata_.push_back(md);
        remote_.addDesc(nixlMetaDesc(0, desc.len, id, md));
        local_.addDesc(desc);
    }

    void
    add(const std::string &key, std::string &buffer, size_t registered_length = 0) {
        add(key, registerDram(buffer), registered_length);
    }

    nixl_status_t
    waitFor(nixlBackendReqH *handle) {
        nixl_status_t status;
        while ((status = engine_->checkXfer(handle)) == NIXL_IN_PROG) {
            std::this_thread::yield();
        }
        EXPECT_EQ(engine_->checkXfer(handle), status);
        return status;
    }

    nixl_status_t
    transfer(nixl_xfer_op_t op, int repeats = 1) {
        nixlBackendReqH *handle = nullptr;
        auto status = engine_->prepXfer(op, local_, remote_, "test", handle);
        if (status != NIXL_SUCCESS) {
            EXPECT_EQ(handle, nullptr);
            return status;
        }
        EXPECT_EQ(engine_->checkXfer(handle), NIXL_ERR_NOT_POSTED);
        for (int i = 0; i < repeats && status == NIXL_SUCCESS; ++i) {
            EXPECT_EQ(engine_->postXfer(op, local_, remote_, "test", handle), NIXL_IN_PROG);
            status = waitFor(handle);
        }
        EXPECT_EQ(engine_->releaseReqH(handle), NIXL_SUCCESS);
        return status;
    }
};

TEST_F(hf3fsKvTest, BatchedRoundTripAndReorderedSubset) {
    const std::string prefix("model/rank0/prefix\0", 19);
    std::array<std::string, 5> data{"first", "second", "third", "fourth", "fifth"};
    for (size_t i = 0; i < data.size(); ++i) {
        add(prefix + std::to_string(i), data[i], data[i].size());
    }
    ASSERT_EQ(transfer(NIXL_WRITE), NIXL_SUCCESS);

    nixl_reg_dlist_t query(OBJ_SEG);
    for (const auto &suffix : {"4", "missing", "1", "4"}) {
        query.addDesc(nixlBlobDesc(0, 0, 17, prefix + suffix));
    }
    std::vector<nixl_query_resp_t> results;
    ASSERT_EQ(engine_->queryMem(query, results), NIXL_SUCCESS);
    ASSERT_EQ(results.size(), 4u);
    EXPECT_TRUE(results[0]);
    EXPECT_FALSE(results[1]);
    EXPECT_TRUE(results[2]);
    EXPECT_TRUE(results[3]);

    local_.clear();
    remote_.clear();
    std::string a(5, '?'), b(6, '?');
    add(prefix + "4", a);
    add(prefix + "1", b);
    ASSERT_EQ(transfer(NIXL_READ, 3), NIXL_SUCCESS);
    EXPECT_EQ(a, data[4]);
    EXPECT_EQ(b, data[1]);
}

TEST_F(hf3fsKvTest, FailedBlocksLeaveDestinationsIntact) {
    std::string payload = "value";
    add("key", payload);
    ASSERT_EQ(transfer(NIXL_WRITE), NIXL_SUCCESS);
    local_.clear();
    remote_.clear();
    std::string short_buf(4, 's'), long_buf(6, 'l'), missing(5, 'm'), exact(5, '?');
    add("key", short_buf);
    add("key", long_buf);
    add("absent", missing);
    add("key", exact);
    EXPECT_EQ(transfer(NIXL_READ), NIXL_ERR_BACKEND);
    EXPECT_EQ(short_buf, "ssss");
    EXPECT_EQ(long_buf, "llllll");
    EXPECT_EQ(missing, "mmmmm");
    EXPECT_EQ(exact, payload);
}

TEST_F(hf3fsKvTest, DirectSlicesSupportReorderingAndRepost) {
    setMode("dram_zc");
    arena_ = std::string(16, 'a') + std::string(16, 'b') + std::string(16, 'c');
    const auto region = registerDram(arena_);
    for (const auto index : {2, 0, 1}) {
        add(std::to_string(index), nixlMetaDesc(region.addr + index * 16, 16, 0, region.metadataP));
    }
    ASSERT_EQ(transfer(NIXL_WRITE), NIXL_SUCCESS);
    std::fill(arena_.begin(), arena_.end(), '?');
    std::swap(local_[0], local_[1]);
    ASSERT_EQ(transfer(NIXL_READ, 3), NIXL_SUCCESS);
    EXPECT_EQ(arena_, std::string(16, 'c') + std::string(16, 'b') + std::string(16, 'a'));
}

TEST_F(hf3fsKvTest, DirectSupportsRegistrationsSmallerThanASlot) {
    setMode("dram_zc");
    arena_ = "short";
    add("key", arena_, arena_.size());
    ASSERT_EQ(transfer(NIXL_WRITE), NIXL_SUCCESS);
    std::fill(arena_.begin(), arena_.end(), '?');
    ASSERT_EQ(transfer(NIXL_READ), NIXL_SUCCESS);
    EXPECT_EQ(arena_, "short");

    // A short whole object is valid, but a partial transfer is not.
    local_[0].len = remote_[0].len = 4;
    EXPECT_EQ(transfer(NIXL_READ), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(transfer(NIXL_WRITE), NIXL_ERR_INVALID_PARAM);
}

TEST_F(hf3fsKvTest, DirectRequiresAFullBlockInsideTheRegistration) {
    setMode("dram_zc");
    arena_.assign(16, 'x');
    const auto region = registerDram(arena_);
    nixlBackendMD *md = nullptr;
    EXPECT_EQ(engine_->registerMem(nixlBlobDesc(region.addr, 0, 0, ""), DRAM_SEG, md),
              NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(engine_->registerMem(nixlBlobDesc(UINTPTR_MAX - 7, 16, 0, ""), DRAM_SEG, md),
              NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(md, nullptr);
    add("key", region, region.len);
    ASSERT_EQ(transfer(NIXL_WRITE), NIXL_SUCCESS);
    ++local_[0].addr;
    EXPECT_EQ(transfer(NIXL_READ), NIXL_ERR_INVALID_PARAM);
    local_[0].addr = region.addr - 1;
    EXPECT_EQ(transfer(NIXL_WRITE), NIXL_ERR_INVALID_PARAM);
}

TEST_F(hf3fsKvTest, AutoUsesDirectSlicesForMixedBlockSizes) {
    setMode("auto");
    arena_ = std::string(16, 'x') + "abc!";
    const auto region = registerDram(arena_);
    add("full", nixlMetaDesc(region.addr, 16, 0, region.metadataP));
    add("short", nixlMetaDesc(region.addr + 16, 3, 0, region.metadataP));
    ASSERT_EQ(transfer(NIXL_WRITE), NIXL_SUCCESS);
    std::fill(arena_.begin(), arena_.end() - 1, '-');
    ASSERT_EQ(transfer(NIXL_READ), NIXL_SUCCESS);
    EXPECT_EQ(arena_, std::string(16, 'x') + "abc!");

    // The in-memory SDK copies min(requested, stored) before reporting the stored
    // length. Both destinations see that copy, including the short slice.
    std::swap(remote_[0], remote_[1]);
    remote_[0].len = local_[0].len;
    remote_[1].len = local_[1].len;
    std::fill(arena_.begin(), arena_.end() - 1, '-');
    EXPECT_EQ(transfer(NIXL_READ), NIXL_ERR_BACKEND);
    EXPECT_EQ(arena_.substr(0, 16), "abc" + std::string(13, '-'));
    EXPECT_EQ(arena_.substr(16), "xxx!");
}

TEST_F(hf3fsKvTest, AutoStagesWhenParitySpaceIsRequired) {
    setMode("auto", 24);
    arena_.assign(24, 'x');
    auto region = registerDram(arena_);
    region.len = 8;
    add("short", region);
    ASSERT_EQ(transfer(NIXL_WRITE), NIXL_SUCCESS);
    local_[0].len = remote_[0].len = 16;
    std::fill(arena_.begin(), arena_.end(), '?');
    EXPECT_EQ(transfer(NIXL_READ), NIXL_ERR_BACKEND);
    EXPECT_EQ(arena_, std::string(24, '?'));
}

TEST_F(hf3fsKvTest, RejectsInvalidDescriptorsBeforeWriting) {
    nixlBackendMD *md = nullptr;
    EXPECT_EQ(engine_->registerMem(nixlBlobDesc(0, 0, 1, ""), OBJ_SEG, md), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(engine_->registerMem(nixlBlobDesc(1, 4, 1, "offset"), OBJ_SEG, md),
              NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(engine_->registerMem(nixlBlobDesc(0, 17, 1, "large"), OBJ_SEG, md),
              NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(engine_->registerMem(nixlBlobDesc(0, 4, 1, "file"), FILE_SEG, md),
              NIXL_ERR_NOT_SUPPORTED);
    EXPECT_EQ(transfer(NIXL_READ), NIXL_ERR_INVALID_PARAM);
    std::string valid = "data", too_large(17, 'x');
    add("valid", valid);
    add("large", too_large);
    EXPECT_EQ(transfer(NIXL_WRITE), NIXL_ERR_INVALID_PARAM);
    local_[1].len = remote_[1].len = 4;
    remote_[1].addr = 1;
    EXPECT_EQ(transfer(NIXL_WRITE), NIXL_ERR_INVALID_PARAM);
    local_.clear();
    remote_.clear();
    add("partial", valid, 8);
    EXPECT_EQ(transfer(NIXL_WRITE), NIXL_ERR_INVALID_PARAM);
    nixl_reg_dlist_t query(OBJ_SEG);
    std::vector<nixl_query_resp_t> results;
    query.addDesc(nixlBlobDesc(0, 0, 1, "valid"));
    ASSERT_EQ(engine_->queryMem(query, results), NIXL_SUCCESS);
    ASSERT_EQ(results.size(), 1u);
    EXPECT_FALSE(results[0]);
    query.addDesc(nixlBlobDesc(0, 0, 2, ""));
    EXPECT_EQ(engine_->queryMem(query, results), NIXL_ERR_INVALID_PARAM);
    EXPECT_TRUE(results.empty());
}

TEST_F(hf3fsKvTest, BackendFailuresAreNotMisses) {
    engine_.reset();
    auto stopped = [](const std::string &) {
        auto client = kv::KvCacheLibClient::createInMemory(1);
        client->shutdown();
        return client;
    };
    engine_ = std::make_unique<nixlHf3fsKvEngine>(&init_, stopped);
    nixl_reg_dlist_t query(OBJ_SEG);
    std::vector<nixl_query_resp_t> results;
    query.addDesc(nixlBlobDesc(0, 0, 0, "key"));
    EXPECT_EQ(engine_->queryMem(query, results), NIXL_ERR_BACKEND);
    EXPECT_TRUE(results.empty());
    std::string payload = "data";
    add("key", payload);
    EXPECT_EQ(transfer(NIXL_WRITE), NIXL_ERR_BACKEND);
    EXPECT_EQ(transfer(NIXL_READ), NIXL_ERR_BACKEND);
    EXPECT_EQ(payload, "data");
}

TEST_F(hf3fsKvTest, IndependentOutstandingRequests) {
    std::array<std::string, 16> buffers;
    // Release waits for outstanding writes before the buffers go out of scope.
    auto release = [this](nixlBackendReqH *req) {
        EXPECT_EQ(engine_->releaseReqH(req), NIXL_SUCCESS);
    };
    std::vector<std::unique_ptr<nixlBackendReqH, decltype(release)>> handles;
    handles.reserve(buffers.size());
    for (size_t i = 0; i < buffers.size(); ++i) {
        local_.clear();
        remote_.clear();
        buffers[i] = std::string(16, static_cast<char>(i));
        add("block-" + std::to_string(i), buffers[i]);
        nixlBackendReqH *req = nullptr;
        ASSERT_EQ(engine_->prepXfer(NIXL_WRITE, local_, remote_, "test", req), NIXL_SUCCESS);
        handles.emplace_back(req, release);
        ASSERT_EQ(engine_->postXfer(NIXL_WRITE, local_, remote_, "test", req), NIXL_IN_PROG);
    }
    for (const auto &req : handles) {
        EXPECT_EQ(waitFor(req.get()), NIXL_SUCCESS);
    }
    handles.clear();
    local_.clear();
    remote_.clear();
    for (size_t i = 0; i < buffers.size(); ++i) {
        buffers[i].assign(16, '?');
        add("block-" + std::to_string(i), buffers[i]);
    }
    ASSERT_EQ(transfer(NIXL_READ), NIXL_SUCCESS);
    for (size_t i = 0; i < buffers.size(); ++i) {
        EXPECT_EQ(buffers[i], std::string(16, static_cast<char>(i)));
    }
}

TEST_F(hf3fsKvTest, ExclusiveClientAndRecovery) {
    EXPECT_THROW(nixlHf3fsKvEngine(&init_, inMemory), std::runtime_error);
    engine_.reset();
    auto fail = [](const std::string &) -> std::shared_ptr<kv::KvCacheLibClient> {
        throw std::runtime_error("factory failed");
    };
    EXPECT_THROW(nixlHf3fsKvEngine(&init_, fail), std::runtime_error);
    EXPECT_NO_THROW(nixlHf3fsKvEngine(&init_, inMemory));
}

TEST_F(hf3fsKvTest, ValidatesConfiguration) {
    EXPECT_EQ(engine_->getCustomParams().at("mem_config"), "dram");
    EXPECT_EQ(engine_->getCustomParams().at("batch_size"), "2");
    engine_.reset();
    params_["mem_config"] = "dram_zc";
    EXPECT_THROW(nixlHf3fsKvEngine(&init_, inMemory), std::invalid_argument);
    params_["mem_config"] = "dram";
    for (const auto &[key, value] : nixl_b_params_t{{"launcher_path", ""},
                                                    {"table", ""},
                                                    {"mem_config", "unknown"},
                                                    {"slot_bytes", "15"},
                                                    {"max_blob_bytes", "0"},
                                                    {"thread_count", "-1"},
                                                    {"batch_size", "0"}}) {
        auto saved = params_[key];
        params_[key] = value;
        EXPECT_THROW(nixlHf3fsKvEngine(&init_, inMemory), std::exception) << key;
        params_[key] = saved;
    }
    params_["slot_bytes"] = std::to_string(SIZE_MAX);
    EXPECT_THROW(nixlHf3fsKvEngine(&init_, inMemory), std::invalid_argument);
}
} // namespace
