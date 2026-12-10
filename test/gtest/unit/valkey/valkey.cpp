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

// Server-free tests for the VALKEY backend.

#include <gtest/gtest.h>

#include "valkey_backend.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace gtest::valkey {

TEST(valkeyConfigTest, UsesDefaultsWithoutParameters) {
    const auto config = nixlValkeyConfig::fromBackendParams(nullptr);
    const nixlValkeyConfig defaults;
    EXPECT_EQ(config.host, defaults.host);
    EXPECT_EQ(config.port, 6379);
    EXPECT_EQ(config.tls, "off");
    EXPECT_FALSE(config.clusterMode);
    EXPECT_EQ(config.rdmaProvider, "efa-direct");
    EXPECT_TRUE(config.username.empty());
    EXPECT_TRUE(config.password.empty());
    EXPECT_TRUE(config.rdmaInterface.empty());
    EXPECT_TRUE(config.keyPrefix.empty());
    EXPECT_EQ(config.timeoutMs, 30000);
    EXPECT_EQ(config.transferTimeoutMs, 0);
    EXPECT_EQ(config.numWorkers, 8);
    EXPECT_FALSE(config.writeChecksum);
}

TEST(valkeyConfigTest, BackendParametersOverrideDefaults) {
    const nixl_b_params_t params = {{"host", "10.0.0.1"},
                                    {"port", "7000"},
                                    {"tls", "insecure"},
                                    {"cluster_mode", "true"},
                                    {"username", "user"},
                                    {"password", "secret"},
                                    {"rdma_provider", "tcp"},
                                    {"rdma_interface", "lo"},
                                    {"key_prefix", "kv:"},
                                    {"timeout_ms", "500"},
                                    {"transfer_timeout_ms", "2000"},
                                    {"num_workers", "16"},
                                    {"write_checksum", "true"}};
    const auto config = nixlValkeyConfig::fromBackendParams(&params);
    EXPECT_EQ(config.host, "10.0.0.1");
    EXPECT_EQ(config.port, 7000);
    EXPECT_EQ(config.tls, "insecure");
    EXPECT_TRUE(config.clusterMode);
    EXPECT_EQ(config.username, "user");
    EXPECT_EQ(config.password, "secret");
    EXPECT_EQ(config.rdmaProvider, "tcp");
    EXPECT_EQ(config.rdmaInterface, "lo");
    EXPECT_EQ(config.keyPrefix, "kv:");
    EXPECT_EQ(config.timeoutMs, 500);
    EXPECT_EQ(config.transferTimeoutMs, 2000);
    EXPECT_EQ(config.numWorkers, 16);
    EXPECT_TRUE(config.writeChecksum);
}

TEST(valkeyConfigTest, RejectsInvalidValues) {
    const std::vector<nixl_b_params_t> invalid = {
        {{"port", "0"}},
        {{"port", "65536"}},
        {{"port", "abc"}},
        {{"port", "6379x"}},
        {{"tls", "yes"}},
        {{"cluster_mode", "maybe"}},
        {{"rdma_provider", "verbs"}},
        {{"rdma_provider", "none"}},
        {{"username", "user"}},
        {{"timeout_ms", "0"}},
        {{"timeout_ms", "-1"}},
        {{"transfer_timeout_ms", "-1"}},
        {{"num_workers", "0"}},
        {{"write_checksum", "sometimes"}},
    };
    for (const auto &params : invalid) {
        EXPECT_THROW(nixlValkeyConfig::fromBackendParams(&params), std::runtime_error)
            << params.begin()->first << "=" << params.begin()->second;
    }
}

namespace {
    nixl::valkey::client_factory_t
    mockFactory();
}

class valkeyEngineTest : public testing::Test {
protected:
    void
    SetUp() override {
        customParams_ = {{"num_workers", "1"}, {"key_prefix", "test:"}};
        initParams_.localAgent = "valkey-test-agent";
        initParams_.type = "VALKEY";
        initParams_.customParams = &customParams_;
        initParams_.enableProgTh = false;
        initParams_.pthrDelay = 0;
        initParams_.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
        engine_ = std::make_unique<nixlValkeyEngine>(&initParams_, mockFactory());
        ASSERT_FALSE(engine_->getInitErr());
    }

    nixlBackendMD *
    registerMem(const nixlBlobDesc &desc, nixl_mem_t mem) {
        nixlBackendMD *md = nullptr;
        EXPECT_EQ(engine_->registerMem(desc, mem, md), NIXL_SUCCESS);
        EXPECT_NE(md, nullptr);
        return md;
    }

    nixl_status_t
    prepXfer(nixl_xfer_op_t op,
             const nixl_meta_dlist_t &local,
             const nixl_meta_dlist_t &remote,
             nixlBackendReqH *&handle) {
        return engine_->prepXfer(op, local, remote, initParams_.localAgent, handle, nullptr);
    }

    nixl_status_t
    postXfer(nixl_xfer_op_t op,
             const nixl_meta_dlist_t &local,
             const nixl_meta_dlist_t &remote,
             nixlBackendReqH *&handle) {
        return engine_->postXfer(op, local, remote, initParams_.localAgent, handle, nullptr);
    }

    nixlBackendInitParams initParams_;
    nixl_b_params_t customParams_;
    std::unique_ptr<nixlValkeyEngine> engine_;
};

TEST(valkeyRealEngineTest, FailsInitializationWithoutServer) {
    nixl_b_params_t params = {
        {"host", "127.0.0.1"}, {"port", "1"}, {"rdma_provider", "tcp"}, {"timeout_ms", "200"}};
    nixlBackendInitParams init;
    init.localAgent = "valkey-test-agent";
    init.type = "VALKEY";
    init.customParams = &params;
    init.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
    const nixlValkeyEngine engine(&init);
    EXPECT_TRUE(engine.getInitErr());
}

TEST_F(valkeyEngineTest, ReportsCapabilities) {
    EXPECT_FALSE(engine_->supportsCapability(nixl_backend_capability_t::REMOTE));
    EXPECT_TRUE(engine_->supportsCapability(nixl_backend_capability_t::LOCAL));
    EXPECT_FALSE(engine_->supportsCapability(nixl_backend_capability_t::NOTIF));
    EXPECT_EQ(engine_->getSupportedMems(), (nixl_mem_list_t{DRAM_SEG, OBJ_SEG}));
}

TEST_F(valkeyEngineTest, RegistersAndDeregistersMemory) {
    std::vector<char> buffer(4096);
    auto *dram = registerMem(
        nixlBlobDesc(reinterpret_cast<uintptr_t>(buffer.data()), buffer.size(), 0, ""), DRAM_SEG);
    auto *named = registerMem(nixlBlobDesc(0, buffer.size(), 1, "named"), OBJ_SEG);
    auto *by_dev_id = registerMem(nixlBlobDesc(0, buffer.size(), 2, ""), OBJ_SEG);

    EXPECT_EQ(engine_->deregisterMem(dram), NIXL_SUCCESS);
    EXPECT_EQ(engine_->deregisterMem(named), NIXL_SUCCESS);
    EXPECT_EQ(engine_->deregisterMem(by_dev_id), NIXL_SUCCESS);
    EXPECT_EQ(engine_->deregisterMem(nullptr), NIXL_SUCCESS);

    nixlBackendMD *unsupported = reinterpret_cast<nixlBackendMD *>(1);
    EXPECT_EQ(engine_->registerMem(nixlBlobDesc(), FILE_SEG, unsupported), NIXL_ERR_NOT_SUPPORTED);
    EXPECT_EQ(unsupported, nullptr);
}

TEST_F(valkeyEngineTest, RejectsDuplicateObjectDevIdUntilDeregistered) {
    auto *first = registerMem(nixlBlobDesc(0, 4096, 7, "alpha"), OBJ_SEG);
    ASSERT_NE(first, nullptr);

    const nixlBlobDesc second(0, 4096, 7, "beta");
    nixlBackendMD *duplicate = nullptr;
    EXPECT_EQ(engine_->registerMem(second, OBJ_SEG, duplicate), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(duplicate, nullptr);
    EXPECT_EQ(engine_->deregisterMem(duplicate), NIXL_SUCCESS);

    EXPECT_EQ(engine_->deregisterMem(first), NIXL_SUCCESS);
    auto *reused = registerMem(second, OBJ_SEG);
    ASSERT_NE(reused, nullptr);
    EXPECT_EQ(engine_->deregisterMem(reused), NIXL_SUCCESS);
}

TEST_F(valkeyEngineTest, PrepXferValidatesRequests) {
    std::vector<char> buffer(16);
    nixl_meta_dlist_t local(DRAM_SEG);
    local.addDesc(
        nixlMetaDesc(reinterpret_cast<uintptr_t>(buffer.data()), buffer.size(), 0, nullptr));
    nixl_meta_dlist_t remote(OBJ_SEG);
    remote.addDesc(nixlMetaDesc(0, buffer.size(), 1, nullptr));

    nixlBackendReqH *handle = nullptr;
    EXPECT_EQ(prepXfer(static_cast<nixl_xfer_op_t>(99), local, remote, handle),
              NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(handle, nullptr);

    EXPECT_EQ(prepXfer(NIXL_WRITE, nixl_meta_dlist_t(DRAM_SEG), nixl_meta_dlist_t(OBJ_SEG), handle),
              NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(handle, nullptr);

    nixl_meta_dlist_t wrong_local(OBJ_SEG);
    wrong_local.addDesc(nixlMetaDesc(0, buffer.size(), 0, nullptr));
    EXPECT_EQ(prepXfer(NIXL_WRITE, wrong_local, remote, handle), NIXL_ERR_INVALID_PARAM);

    nixl_meta_dlist_t wrong_remote(DRAM_SEG);
    wrong_remote.addDesc(nixlMetaDesc(0, buffer.size(), 1, nullptr));
    EXPECT_EQ(prepXfer(NIXL_WRITE, local, wrong_remote, handle), NIXL_ERR_INVALID_PARAM);

    nixl_meta_dlist_t two_remotes(OBJ_SEG);
    two_remotes.addDesc(nixlMetaDesc(0, buffer.size(), 1, nullptr));
    two_remotes.addDesc(nixlMetaDesc(0, buffer.size(), 2, nullptr));
    EXPECT_EQ(prepXfer(NIXL_WRITE, local, two_remotes, handle), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(handle, nullptr);

    // Another agent's name only warns: the objects are this agent's.
    EXPECT_EQ(engine_->prepXfer(NIXL_READ, local, remote, "other-agent", handle, nullptr),
              NIXL_SUCCESS);
    ASSERT_NE(handle, nullptr);
    EXPECT_EQ(engine_->releaseReqH(handle), NIXL_SUCCESS);
}

TEST_F(valkeyEngineTest, PostXferRequiresWholeRegisteredObjects) {
    std::vector<char> buffer(64);
    const auto base = reinterpret_cast<uintptr_t>(buffer.data());
    auto *region = registerMem(nixlBlobDesc(base, buffer.size(), 0, ""), DRAM_SEG);
    auto *object = registerMem(nixlBlobDesc(0, 32, 1, "object"), OBJ_SEG);

    nixl_meta_dlist_t local(DRAM_SEG);
    local.addDesc(nixlMetaDesc(base, 32, 0, region));
    nixl_meta_dlist_t whole(OBJ_SEG);
    whole.addDesc(nixlMetaDesc(0, 32, 1, object));

    nixlBackendReqH *handle = nullptr;
    ASSERT_EQ(prepXfer(NIXL_WRITE, local, whole, handle), NIXL_SUCCESS);

    // BLOB has no range commands: the offset must be zero and both lengths exact.
    nixl_meta_dlist_t offset(OBJ_SEG);
    offset.addDesc(nixlMetaDesc(16, 32, 1, object));
    EXPECT_EQ(postXfer(NIXL_WRITE, local, offset, handle), NIXL_ERR_NOT_SUPPORTED);

    for (size_t len : {16, 64}) {
        nixl_meta_dlist_t wrong_local(DRAM_SEG);
        wrong_local.addDesc(nixlMetaDesc(base, len, 0, region));
        EXPECT_EQ(postXfer(NIXL_READ, wrong_local, whole, handle), NIXL_ERR_NOT_SUPPORTED);

        nixl_meta_dlist_t wrong_remote(OBJ_SEG);
        wrong_remote.addDesc(nixlMetaDesc(0, len, 1, object));
        EXPECT_EQ(postXfer(NIXL_WRITE, local, wrong_remote, handle), NIXL_ERR_NOT_SUPPORTED);
    }

    for (auto addr : {base - 1, base + 33, std::numeric_limits<uintptr_t>::max() - 15}) {
        nixl_meta_dlist_t out_of_bounds(DRAM_SEG);
        out_of_bounds.addDesc(nixlMetaDesc(addr, 32, 0, region));
        EXPECT_EQ(postXfer(NIXL_WRITE, out_of_bounds, whole, handle), NIXL_ERR_INVALID_PARAM);
    }
    auto *small_region = registerMem(nixlBlobDesc(base, 16, 0, ""), DRAM_SEG);
    nixl_meta_dlist_t small_local(DRAM_SEG);
    small_local.addDesc(nixlMetaDesc(base, 32, 0, small_region));
    EXPECT_EQ(postXfer(NIXL_WRITE, small_local, whole, handle), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(engine_->deregisterMem(small_region), NIXL_SUCCESS);

    // Unregistered memory on either side.
    nixl_meta_dlist_t unregistered_obj(OBJ_SEG);
    unregistered_obj.addDesc(nixlMetaDesc(0, 32, 1, nullptr));
    EXPECT_EQ(postXfer(NIXL_WRITE, local, unregistered_obj, handle), NIXL_ERR_INVALID_PARAM);

    nixl_meta_dlist_t unregistered_local(DRAM_SEG);
    unregistered_local.addDesc(nixlMetaDesc(base, 32, 0, nullptr));
    EXPECT_EQ(postXfer(NIXL_WRITE, unregistered_local, whole, handle), NIXL_ERR_INVALID_PARAM);

    auto *empty_object = registerMem(nixlBlobDesc(0, 0, 2, "empty"), OBJ_SEG);
    nixl_meta_dlist_t empty_local(DRAM_SEG);
    empty_local.addDesc(nixlMetaDesc(base, 0, 0, region));
    nixl_meta_dlist_t empty_remote(OBJ_SEG);
    empty_remote.addDesc(nixlMetaDesc(0, 0, 2, empty_object));
    EXPECT_EQ(postXfer(NIXL_WRITE, empty_local, empty_remote, handle), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(engine_->deregisterMem(empty_object), NIXL_SUCCESS);

    nixlBackendReqH *no_handle = nullptr;
    EXPECT_EQ(postXfer(NIXL_WRITE, local, whole, no_handle), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(engine_->checkXfer(nullptr), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(engine_->releaseReqH(nullptr), NIXL_ERR_INVALID_PARAM);

    // Nothing was queued, so the request is idle.
    EXPECT_EQ(engine_->checkXfer(handle), NIXL_SUCCESS);
    EXPECT_EQ(engine_->releaseReqH(handle), NIXL_SUCCESS);
    EXPECT_EQ(engine_->deregisterMem(object), NIXL_SUCCESS);
    EXPECT_EQ(engine_->deregisterMem(region), NIXL_SUCCESS);
}

TEST_F(valkeyEngineTest, QueryMemPreservesHitsAfterErrors) {
    std::vector<nixl_query_resp_t> resp;
    EXPECT_EQ(engine_->queryMem(nixl_reg_dlist_t(DRAM_SEG), resp), NIXL_ERR_NOT_SUPPORTED);

    nixl_reg_dlist_t objects(OBJ_SEG);
    for (const char *key : {"first", "error", "second", "missing"}) {
        objects.addDesc(nixlBlobDesc(0, 0, 0, key));
    }
    EXPECT_EQ(engine_->queryMem(objects, resp), NIXL_ERR_BACKEND);
    EXPECT_EQ(resp,
              (std::vector<nixl_query_resp_t>{nixl_b_params_t{{"size", "4"}},
                                              std::nullopt,
                                              nixl_b_params_t{{"size", "8"}},
                                              std::nullopt}));
}

namespace {

    using nixl::valkey::memoryHold;
    using nixl::valkey::region;
    using namespace std::chrono_literals;

    template<typename T>
    T
    await(std::future<T> &result) {
        if (result.wait_for(5s) != std::future_status::ready) {
            ADD_FAILURE() << "Timed out waiting for backend operation";
            std::abort(); // A blocked async future cannot be destroyed safely.
        }
        return result.get();
    }

    class mockGate {
    public:
        void
        enter() {
            std::unique_lock<std::mutex> lock(mutex_);
            ++entered_;
            cv_.notify_all();
            if (!cv_.wait_for(lock, 5s, [&] { return open_; })) {
                ADD_FAILURE() << "Timed out waiting for test to open gate";
                std::abort();
            }
        }

        bool
        waitForEntry(size_t count = 1) {
            std::unique_lock<std::mutex> lock(mutex_);
            return cv_.wait_for(lock, 2s, [&] { return entered_ >= count; });
        }

        void
        open() {
            std::lock_guard<std::mutex> lock(mutex_);
            open_ = true;
            cv_.notify_all();
        }

    private:
        std::mutex mutex_;
        std::condition_variable cv_;
        size_t entered_ = 0;
        bool open_ = false;
    };

    enum class holdMode { NONE, PARKED, LEAKED };

    struct mockState {
        struct transferCall {
            bool write;
            std::string key;
            size_t offset;
            size_t len;
        };

        std::atomic<int> opens{0};
        std::atomic<int> closes{0};
        std::atomic<int> registrations{0};
        std::atomic<int> freedRegions{0};
        std::atomic<int> cancellations{0};
        std::atomic<int> releasePolls{0};
        std::atomic<int> freedHolds{0};
        std::atomic<int> rdmaBlobLenCalls{0};
        const char *readError = nullptr;
        int failOpen = 0;
        bool throwOpen = false;
        int throwRegistration = 0;
        bool throwTransfer = false;
        int closeNext = 0;
        bool blockTransfer = false;
        mockGate *transferGate = nullptr;
        mockGate *holdGate = nullptr;
        holdMode hold = holdMode::NONE;
        uintptr_t holdAddr = 0;
        std::mutex transferMutex;
        std::vector<transferCall> calls;
        std::vector<char> object;
    };

    class mockValkeyClient : public nixl::valkey::iValkeyClient {
    public:
        mockValkeyClient(mockState &state, bool rdma) : state_(state), rdma_(rdma) {}

        void
        close() override {
            closed_ = true;
            if (rdma_) {
                ++state_.closes;
            }
        }

        long long
        blobLen(const std::string &key) override {
            if (rdma_) {
                ++state_.rdmaBlobLenCalls;
            }
            if (key == "test:first") {
                return 4;
            }
            if (key == "test:second") {
                return 8;
            }
            if (key == "test:error") {
                return nixl::valkey::BLOB_ERROR;
            }
            return nixl::valkey::BLOB_MISSING;
        }

        std::vector<long long>
        blobLens(const std::vector<std::string> &keys) override {
            std::vector<long long> result;
            for (const auto &key : keys) {
                result.push_back(blobLen(key));
            }
            return result;
        }

        region *
        registerHost(uintptr_t addr, size_t) override {
            if (++state_.registrations == state_.throwRegistration) {
                throw std::runtime_error("registerHost failed");
            }
            return reinterpret_cast<region *>(new uintptr_t(addr));
        }

        nixl_status_t
        transfer(bool write,
                 const std::string &key,
                 region *reg,
                 size_t offset,
                 size_t len,
                 bool,
                 bool &closed) override {
            if (state_.transferGate) {
                state_.transferGate->enter();
            }
            std::unique_lock<std::mutex> stateLock(state_.transferMutex);
            state_.calls.push_back({write, key, offset, len});
            if (std::exchange(state_.throwTransfer, false)) {
                throw std::runtime_error("transfer failed");
            }
            if (state_.blockTransfer) {
                stateLock.unlock();
                std::unique_lock<std::mutex> lock(mutex_);
                closed = cv_.wait_for(lock, 2s, [&] { return cancelled_; });
                return NIXL_ERR_BACKEND;
            }
            if (state_.closeNext > 0) {
                --state_.closeNext;
                closed = true;
                return NIXL_ERR_BACKEND;
            }
            if (!write && state_.readError) {
                return nixl::valkey::rdmaReadErrorStatus(state_.readError);
            }
            auto *data = reinterpret_cast<char *>(*reinterpret_cast<uintptr_t *>(reg) + offset);
            if (write) {
                state_.object.assign(data, data + len);
            } else {
                if (state_.object.size() != len) {
                    return NIXL_ERR_MISMATCH;
                }
                std::memcpy(data, state_.object.data(), len);
            }
            return NIXL_SUCCESS;
        }

        void
        closeRegions() override {
            std::lock_guard<std::mutex> lock(mutex_);
            ++state_.cancellations;
            cancelled_ = true;
            cv_.notify_all();
        }

        memoryHold *
        freeRegion(region *reg) override {
            ++state_.freedRegions;
            auto *addr = reinterpret_cast<uintptr_t *>(reg);
            const bool held =
                state_.hold != holdMode::NONE && (state_.holdAddr == 0 || *addr == state_.holdAddr);
            delete addr;
            return held ? reinterpret_cast<memoryHold *>(new mockHold{state_.hold}) : nullptr;
        }

        bool
        holdReleased(const memoryHold *hold) override {
            auto &mock = *reinterpret_cast<const mockHold *>(hold);
            EXPECT_TRUE(closed_);
            if (mock.mode == holdMode::PARKED && state_.holdGate) {
                state_.holdGate->enter();
                return true;
            }
            return mock.mode == holdMode::PARKED && ++state_.releasePolls >= 4;
        }

        bool
        holdLeaked(const memoryHold *hold) override {
            return reinterpret_cast<const mockHold *>(hold)->mode == holdMode::LEAKED;
        }

        void
        freeHold(memoryHold *hold) override {
            ++state_.freedHolds;
            delete reinterpret_cast<mockHold *>(hold);
        }

    private:
        struct mockHold {
            holdMode mode;
        };

        mockState &state_;
        const bool rdma_;
        std::mutex mutex_;
        std::condition_variable cv_;
        bool cancelled_ = false;
        bool closed_ = false;
    };

    nixl::valkey::client_factory_t
    mockFactory() {
        return [state = std::make_shared<mockState>()](const nixlValkeyConfig &, bool rdma) {
            return std::make_unique<mockValkeyClient>(*state, rdma);
        };
    }

    class valkeyWorkerTest : public testing::Test {
    protected:
        void
        start(const char *workers = "1", const char *timeout = "0") {
            nixl_b_params_t params = {{"num_workers", workers},
                                      {"timeout_ms", "1"},
                                      {"transfer_timeout_ms", timeout},
                                      {"key_prefix", "test:"}};
            nixlBackendInitParams init;
            init.localAgent = "valkey-test-agent";
            init.type = "VALKEY";
            init.customParams = &params;
            init.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
            engine_ = std::make_unique<nixlValkeyEngine>(
                &init,
                [this](const nixlValkeyConfig &,
                       bool rdma) -> std::unique_ptr<nixl::valkey::iValkeyClient> {
                    if (rdma && ++state_.opens == state_.failOpen) {
                        if (state_.throwOpen) {
                            throw std::runtime_error("worker open failed");
                        }
                        return nullptr;
                    }
                    return std::make_unique<mockValkeyClient>(state_, rdma);
                });
        }

        void
        registerBuffers() {
            ASSERT_FALSE(engine_->getInitErr());
            const auto base = reinterpret_cast<uintptr_t>(buffer_.data());
            ASSERT_EQ(
                engine_->registerMem(nixlBlobDesc(base, buffer_.size(), 0, ""), DRAM_SEG, dram_),
                NIXL_SUCCESS);
            ASSERT_EQ(engine_->registerMem(nixlBlobDesc(0, 4, 1, "object"), OBJ_SEG, object_),
                      NIXL_SUCCESS);
        }

        void
        TearDown() override {
            gate_.open();
            if (dram_) {
                EXPECT_EQ(deregister(dram_), NIXL_SUCCESS);
            }
            if (object_) {
                EXPECT_EQ(deregister(object_), NIXL_SUCCESS);
            }
            auto stopped = std::async(std::launch::async, [&] { engine_.reset(); });
            await(stopped);
        }

        nixl_status_t
        deregister(nixlBackendMD *md) {
            auto done = std::async(std::launch::async, [&] { return engine_->deregisterMem(md); });
            return await(done);
        }

        nixlBackendReqH *
        post(nixl_xfer_op_t op, size_t offset) {
            const auto addr = reinterpret_cast<uintptr_t>(buffer_.data()) + offset;
            nixl_meta_dlist_t local(DRAM_SEG);
            local.addDesc(nixlMetaDesc(addr, 4, 0, dram_));
            nixl_meta_dlist_t remote(OBJ_SEG);
            remote.addDesc(nixlMetaDesc(0, 4, 1, object_));
            nixlBackendReqH *req = nullptr;
            auto status = engine_->prepXfer(op, local, remote, "valkey-test-agent", req);
            EXPECT_EQ(status, NIXL_SUCCESS);
            if (status != NIXL_SUCCESS) {
                return nullptr;
            }
            EXPECT_EQ(engine_->postXfer(op, local, remote, "valkey-test-agent", req), NIXL_IN_PROG);
            return req;
        }

        nixl_status_t
        wait(nixlBackendReqH *req) {
            nixl_status_t status;
            const auto end = std::chrono::steady_clock::now() + 3s;
            while ((status = engine_->checkXfer(req)) == NIXL_IN_PROG &&
                   std::chrono::steady_clock::now() < end) {
                std::this_thread::sleep_for(1ms);
            }
            if (status == NIXL_IN_PROG) {
                ADD_FAILURE() << "Transfer did not finish before its deadline";
                std::abort();
            }
            return status;
        }

        nixl_status_t
        transfer(nixl_xfer_op_t op, size_t offset) {
            auto *req = post(op, offset);
            if (!req) {
                return NIXL_ERR_BACKEND;
            }
            const auto status = wait(req);
            EXPECT_EQ(engine_->releaseReqH(req), NIXL_SUCCESS);
            return status;
        }

        mockGate gate_;
        mockState state_;
        std::string buffer_ = "--data----";
        std::unique_ptr<nixlValkeyEngine> engine_;
        nixlBackendMD *dram_ = nullptr;
        nixlBackendMD *object_ = nullptr;
    };

    TEST_F(valkeyWorkerTest, WritesAndReadsRegisteredWindows) {
        start();
        ASSERT_NO_FATAL_FAILURE(registerBuffers());

        EXPECT_EQ(transfer(NIXL_WRITE, 2), NIXL_SUCCESS);
        EXPECT_EQ(transfer(NIXL_READ, 6), NIXL_SUCCESS);
        EXPECT_EQ(buffer_, "--datadata");

        ASSERT_EQ(state_.calls.size(), 2u);
        EXPECT_TRUE(state_.calls[0].write);
        EXPECT_FALSE(state_.calls[1].write);
        EXPECT_EQ(state_.calls[0].offset, 2u);
        EXPECT_EQ(state_.calls[1].offset, 6u);
        for (const auto &call : state_.calls) {
            EXPECT_EQ(call.key, "test:object");
            EXPECT_EQ(call.len, 4u);
        }
    }

    TEST_F(valkeyWorkerTest, ClassifiesReadErrorsWithoutProbingSize) {
        start();
        ASSERT_NO_FATAL_FAILURE(registerBuffers());

        state_.readError = "ERR client memory address length 4 smaller than object length 8";
        EXPECT_EQ(transfer(NIXL_READ, 2), NIXL_ERR_MISMATCH);
        state_.readError = "ERR RDMA read failed";
        EXPECT_EQ(transfer(NIXL_READ, 2), NIXL_ERR_BACKEND);
        EXPECT_EQ(state_.rdmaBlobLenCalls.load(), 0);
    }

    TEST_F(valkeyWorkerTest, RejectsZeroLengthDramRegistration) {
        start();
        const auto base = reinterpret_cast<uintptr_t>(buffer_.data());
        EXPECT_EQ(engine_->registerMem(nixlBlobDesc(base, 0, 0, ""), DRAM_SEG, dram_),
                  NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(dram_, nullptr);
        EXPECT_EQ(state_.registrations.load(), 0);
    }

    TEST_F(valkeyWorkerTest, ReconnectsAndRegistersAgainAfterRegionCloses) {
        state_.closeNext = 1;
        start();
        ASSERT_NO_FATAL_FAILURE(registerBuffers());

        EXPECT_EQ(transfer(NIXL_WRITE, 2), NIXL_ERR_BACKEND);
        EXPECT_EQ(state_.closes.load(), 1);
        EXPECT_EQ(state_.opens.load(), 1);
        EXPECT_EQ(state_.registrations.load(), 1);

        EXPECT_EQ(transfer(NIXL_WRITE, 2), NIXL_SUCCESS);
        EXPECT_EQ(state_.opens.load(), 2);
        EXPECT_EQ(state_.registrations.load(), 2);
    }

    TEST_F(valkeyWorkerTest, BacksOffWorkerReconnectsAfterOpenFailure) {
        state_.closeNext = 2;
        state_.failOpen = 3;
        state_.transferGate = &gate_;
        start("2");
        ASSERT_NO_FATAL_FAILURE(registerBuffers());

        auto *first = post(NIXL_WRITE, 2);
        auto *second = post(NIXL_WRITE, 2);
        EXPECT_TRUE(gate_.waitForEntry(2));
        gate_.open();
        for (auto *req : {first, second}) {
            ASSERT_NE(req, nullptr);
            EXPECT_EQ(wait(req), NIXL_ERR_BACKEND);
            EXPECT_EQ(engine_->releaseReqH(req), NIXL_SUCCESS);
        }
        ASSERT_EQ(state_.closes.load(), 2);

        EXPECT_EQ(transfer(NIXL_WRITE, 2), NIXL_ERR_BACKEND);
        ASSERT_EQ(state_.opens.load(), 3);

        const auto queuedAt = std::chrono::steady_clock::now();
        std::vector<nixlBackendReqH *> queued;
        for (int i = 0; i < 4; ++i) {
            queued.push_back(post(NIXL_WRITE, 2));
        }
        for (auto *req : queued) {
            ASSERT_NE(req, nullptr);
            EXPECT_EQ(wait(req), NIXL_ERR_BACKEND);
            EXPECT_EQ(engine_->releaseReqH(req), NIXL_SUCCESS);
        }
        EXPECT_LT(std::chrono::steady_clock::now() - queuedAt, 500ms);
        EXPECT_EQ(state_.opens.load(), 3);

        std::this_thread::sleep_until(queuedAt + 1s);
        EXPECT_EQ(transfer(NIXL_WRITE, 2), NIXL_SUCCESS);
        EXPECT_EQ(state_.opens.load(), 4);
    }

    TEST_F(valkeyWorkerTest, TimeoutCancelsTransferAndNextTransferReconnects) {
        state_.blockTransfer = true;
        const auto timeout = 100ms;
        const auto timeoutMs = std::to_string(timeout.count());
        start("1", timeoutMs.c_str());
        ASSERT_NO_FATAL_FAILURE(registerBuffers());

        const auto started = std::chrono::steady_clock::now();
        EXPECT_EQ(transfer(NIXL_WRITE, 2), NIXL_ERR_BACKEND);
        EXPECT_GE(std::chrono::steady_clock::now() - started, timeout);
        EXPECT_EQ(state_.cancellations.load(), 1);
        EXPECT_EQ(state_.closes.load(), 1);

        state_.blockTransfer = false;
        EXPECT_EQ(transfer(NIXL_WRITE, 2), NIXL_SUCCESS);
        EXPECT_EQ(state_.opens.load(), 2);
        EXPECT_EQ(state_.registrations.load(), 2);

        EXPECT_EQ(deregister(std::exchange(dram_, nullptr)), NIXL_SUCCESS);
        EXPECT_EQ(deregister(std::exchange(object_, nullptr)), NIXL_SUCCESS);
    }

    TEST_F(valkeyWorkerTest, FailedWorkerOpenDoesNotPreventShutdown) {
        state_.failOpen = 2;
        start("3");
        EXPECT_TRUE(engine_->getInitErr());
        EXPECT_EQ(state_.opens.load(), 3);
        auto stopped = std::async(std::launch::async, [&] { engine_.reset(); });
        await(stopped);
        EXPECT_EQ(state_.closes.load(), 2);
    }

    TEST_F(valkeyWorkerTest, ThrowingWorkerOpenStillSignalsStartup) {
        state_.failOpen = 2;
        state_.throwOpen = true;
        auto started = std::async(std::launch::async, [&] { start("3"); });
        await(started);
        EXPECT_TRUE(engine_->getInitErr());
        EXPECT_EQ(state_.opens.load(), 3);
    }

    TEST_F(valkeyWorkerTest, FailedRegistrationFreesOtherWorkersRegions) {
        state_.throwRegistration = 2;
        start("2");
        ASSERT_FALSE(engine_->getInitErr());
        nixlBackendMD *md = nullptr;
        const auto addr = reinterpret_cast<uintptr_t>(buffer_.data());
        EXPECT_EQ(engine_->registerMem(nixlBlobDesc(addr, buffer_.size(), 0, ""), DRAM_SEG, md),
                  NIXL_ERR_BACKEND);
        EXPECT_EQ(md, nullptr);
        EXPECT_EQ(state_.registrations.load(), 2);
        EXPECT_EQ(state_.freedRegions.load(), 1);
        EXPECT_EQ(deregister(md), NIXL_SUCCESS);
    }

    TEST_F(valkeyWorkerTest, ThrowingTransferDropsClientAndWorkerRecovers) {
        state_.throwTransfer = true;
        start();
        ASSERT_NO_FATAL_FAILURE(registerBuffers());

        EXPECT_EQ(transfer(NIXL_WRITE, 2), NIXL_ERR_BACKEND);
        EXPECT_EQ(state_.closes.load(), 1);
        EXPECT_EQ(state_.freedRegions.load(), 1);
        EXPECT_EQ(transfer(NIXL_WRITE, 2), NIXL_SUCCESS);
    }

    TEST_F(valkeyWorkerTest, DeregistrationWaitsForParkedMemory) {
        state_.hold = holdMode::PARKED;
        start();
        ASSERT_NO_FATAL_FAILURE(registerBuffers());

        EXPECT_EQ(deregister(std::exchange(dram_, nullptr)), NIXL_SUCCESS);
        EXPECT_EQ(state_.releasePolls.load(), 4);
        EXPECT_EQ(state_.freedHolds.load(), 1);
        EXPECT_EQ(state_.closes.load(), 1);
    }

    TEST_F(valkeyWorkerTest, DeregistrationReportsLeakedMemory) {
        state_.hold = holdMode::LEAKED;
        start();
        ASSERT_NO_FATAL_FAILURE(registerBuffers());

        EXPECT_EQ(deregister(std::exchange(dram_, nullptr)), NIXL_ERR_BACKEND);
        EXPECT_EQ(state_.releasePolls.load(), 0);
        EXPECT_EQ(state_.freedHolds.load(), 1);
    }

    TEST_F(valkeyWorkerTest, WorkerWaitsForParkedMemoryBeforeCompletingRequest) {
        state_.hold = holdMode::PARKED;
        state_.holdGate = &gate_;
        state_.closeNext = 1;
        start();
        ASSERT_NO_FATAL_FAILURE(registerBuffers());

        auto *req = post(NIXL_WRITE, 2);
        ASSERT_NE(req, nullptr);
        EXPECT_TRUE(gate_.waitForEntry());
        std::promise<void> deregistering;
        auto entered = deregistering.get_future();
        auto deregistered = std::async(std::launch::async, [&, md = std::exchange(dram_, nullptr)] {
            deregistering.set_value();
            return engine_->deregisterMem(md);
        });
        await(entered);
        EXPECT_EQ(deregistered.wait_for(20ms), std::future_status::timeout);
        EXPECT_EQ(engine_->checkXfer(req), NIXL_IN_PROG);
        auto released = std::async(std::launch::async, [&] { return engine_->releaseReqH(req); });
        EXPECT_EQ(released.wait_for(500ms), std::future_status::ready);
        gate_.open();

        const auto released_status = await(released);
        ASSERT_EQ(await(deregistered), NIXL_SUCCESS);
        EXPECT_EQ(released_status, NIXL_ERR_NOT_ALLOWED);
        if (released_status != NIXL_SUCCESS) {
            EXPECT_EQ(wait(req), NIXL_ERR_BACKEND);
            EXPECT_EQ(engine_->releaseReqH(req), NIXL_SUCCESS);
        }
        EXPECT_EQ(state_.freedHolds.load(), 1);
    }

    TEST_F(valkeyWorkerTest, ParkedMemoryDoesNotBlockOtherRegions) {
        state_.hold = holdMode::PARKED;
        state_.holdGate = &gate_;
        state_.holdAddr = reinterpret_cast<uintptr_t>(buffer_.data());
        state_.closeNext = 1;
        start();
        ASSERT_NO_FATAL_FAILURE(registerBuffers());

        char otherBuffers[2]{};
        const auto base = reinterpret_cast<uintptr_t>(otherBuffers);
        nixlBackendMD *other = nullptr;
        auto registered = std::async(std::launch::async, [&] {
            return engine_->registerMem(nixlBlobDesc(base, 1, 0, ""), DRAM_SEG, other);
        });
        ASSERT_EQ(await(registered), NIXL_SUCCESS);
        auto *req = post(NIXL_WRITE, 2);
        ASSERT_NE(req, nullptr);
        EXPECT_TRUE(gate_.waitForEntry());

        nixlBackendMD *added = nullptr;
        auto addedRegion = std::async(std::launch::async, [&] {
            return engine_->registerMem(nixlBlobDesc(base + 1, 1, 0, ""), DRAM_SEG, added);
        });
        auto removedRegion =
            std::async(std::launch::async, [&] { return engine_->deregisterMem(other); });
        std::promise<void> deregistering;
        auto entered = deregistering.get_future();
        auto removedParked =
            std::async(std::launch::async, [&, md = std::exchange(dram_, nullptr)] {
                deregistering.set_value();
                return engine_->deregisterMem(md);
            });
        const auto deadline = std::chrono::steady_clock::now() + 1s;
        EXPECT_EQ(addedRegion.wait_until(deadline), std::future_status::ready);
        EXPECT_EQ(removedRegion.wait_until(deadline), std::future_status::ready);
        EXPECT_EQ(entered.wait_until(deadline), std::future_status::ready);
        EXPECT_EQ(removedParked.wait_for(20ms), std::future_status::timeout);
        EXPECT_EQ(engine_->checkXfer(req), NIXL_IN_PROG);
        gate_.open();

        EXPECT_EQ(await(addedRegion), NIXL_SUCCESS);
        EXPECT_EQ(await(removedRegion), NIXL_SUCCESS);
        EXPECT_EQ(await(removedParked), NIXL_SUCCESS);
        EXPECT_EQ(wait(req), NIXL_ERR_BACKEND);
        EXPECT_EQ(engine_->releaseReqH(req), NIXL_SUCCESS);
        EXPECT_EQ(deregister(added), NIXL_SUCCESS);
    }

    TEST_F(valkeyWorkerTest, WorkerRemembersLeakedMemoryUntilDeregistration) {
        state_.hold = holdMode::LEAKED;
        state_.closeNext = 1;
        start();
        ASSERT_NO_FATAL_FAILURE(registerBuffers());

        EXPECT_EQ(transfer(NIXL_WRITE, 2), NIXL_ERR_BACKEND);
        EXPECT_EQ(state_.freedHolds.load(), 1);
        EXPECT_EQ(transfer(NIXL_WRITE, 2), NIXL_ERR_BACKEND);
        EXPECT_EQ(state_.opens.load(), 1);
        EXPECT_EQ(deregister(std::exchange(dram_, nullptr)), NIXL_ERR_BACKEND);
    }

    TEST_F(valkeyWorkerTest, PriorRegionLeakAlsoPinsParkedMemory) {
        state_.hold = holdMode::LEAKED;
        state_.closeNext = 1;
        start();
        ASSERT_NO_FATAL_FAILURE(registerBuffers());
        nixlBackendMD *other = nullptr;
        const auto base = reinterpret_cast<uintptr_t>(buffer_.data());
        ASSERT_EQ(engine_->registerMem(nixlBlobDesc(base, 1, 0, ""), DRAM_SEG, other),
                  NIXL_SUCCESS);
        EXPECT_EQ(deregister(other), NIXL_ERR_BACKEND);

        state_.hold = holdMode::PARKED;
        EXPECT_EQ(transfer(NIXL_WRITE, 2), NIXL_ERR_BACKEND);
        EXPECT_EQ(state_.releasePolls.load(), 1);
        EXPECT_EQ(state_.freedHolds.load(), 2);
        EXPECT_EQ(deregister(std::exchange(dram_, nullptr)), NIXL_ERR_BACKEND);
    }

} // namespace

} // namespace gtest::valkey
