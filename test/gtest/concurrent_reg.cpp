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

#include "common.h"
#include "mocks/gmock_engine.h"
#include "nixl.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <memory>

namespace gtest {

// Holds a mocked backend call until the test releases it, and lets the test wait until
// the call has started.
class ParkedCall {
public:
    // Called from the mocked method.
    void
    park() {
        parked_ = true;
        entered_.set_value();
        released_future_.wait();
        parked_ = false;
    }

    [[nodiscard]] bool
    waitUntilParked() const {
        return entered_future_.wait_for(std::chrono::seconds(30)) == std::future_status::ready;
    }

    [[nodiscard]] bool
    isParked() const {
        return parked_;
    }

    void
    release() {
        released_.set_value();
    }

private:
    std::promise<void> entered_;
    std::future<void> entered_future_ = entered_.get_future();
    std::promise<void> released_;
    std::future<void> released_future_ = released_.get_future();
    std::atomic<bool> parked_ = false;
};

// An agent in NIXL_THREAD_SYNC_RW whose backend declares CONCURRENT_REG, so that
// registerMem() registers with the backend while the agent lock is released.
class ConcurrentRegTest : public testing::Test {
protected:
    static constexpr size_t numBlobs = 3;
    static constexpr const char *agentName = "agent";

    std::array<std::array<char, 64>, numBlobs> blobs_{};
    // What the backend returns for each blob; never dereferenced by the agent.
    std::array<nixlBackendMD, numBlobs> metadata_{nixlBackendMD(true),
                                                  nixlBackendMD(true),
                                                  nixlBackendMD(true)};
    nixl_reg_dlist_t reg_dlist_{DRAM_SEG};
    nixl_opt_args_t extra_params_;
    ParkedCall registration_;
    std::atomic<bool> backend_called_during_registration_ = false;
    testing::NiceMock<mocks::GMockBackendEngine> engine_;
    // Declared last: when it is destroyed the agent deregisters what a test left
    // registered, through backend actions that use the members above.
    std::unique_ptr<nixlAgent> agent_;

    [[nodiscard]] virtual nixl_backend_capability_t
    backendCapabilities() const {
        return nixl_backend_capability_t::CONCURRENT_REG | nixl_backend_capability_t::NOTIF;
    }

    [[nodiscard]] virtual nixl_thread_sync_t
    syncMode() const {
        return nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
    }

    void
    SetUp() override {
        using testing::_;

        ON_CALL(engine_, capabilities()).WillByDefault(testing::Return(backendCapabilities()));
        // A transfer is still in progress when it has been posted, so that the agent has
        // to ask the backend for its status.
        ON_CALL(engine_, postXfer(_, _, _, _, _, _)).WillByDefault(testing::Return(NIXL_IN_PROG));

        nixlAgentConfig cfg;
        cfg.syncMode = syncMode();
        agent_ = std::make_unique<nixlAgent>(agentName, cfg);

        nixl_b_params_t params;
        engine_.SetToParams(params);
        nixlBackendH *backend = nullptr;
        ASSERT_EQ(agent_->createBackend(GetMockBackendName(), params, backend), NIXL_SUCCESS);
        extra_params_.backends.push_back(backend);
        for (size_t i = 0; i < numBlobs; ++i) {
            reg_dlist_.addDesc(blobDesc(i));
        }
    }

    [[nodiscard]] nixlBlobDesc
    blobDesc(size_t blob_idx) const {
        const auto &blob = blobs_[blob_idx];
        return nixlBlobDesc(reinterpret_cast<uintptr_t>(blob.data()), blob.size(), 0);
    }

    [[nodiscard]] nixl_reg_dlist_t
    regList(size_t blob_idx) const {
        nixl_reg_dlist_t list(DRAM_SEG);
        list.addDesc(blobDesc(blob_idx));
        return list;
    }

    // The backend is asked to register the blobs in order, each one once. It registers
    // the first `count` of them and fails the next one, if any.
    void
    expectRegistered(size_t count) {
        using testing::_;

        const auto is_blob = [this](size_t blob_idx) {
            return testing::Field(&nixlBlobDesc::addr, blobDesc(blob_idx).addr);
        };
        testing::InSequence sequence;
        for (size_t i = 0; i < count; ++i) {
            EXPECT_CALL(engine_, registerMem(is_blob(i), DRAM_SEG, _))
                .WillOnce(testing::DoAll(testing::SetArgReferee<2>(&metadata_[i]),
                                         testing::Return(NIXL_SUCCESS)));
        }
        if (count < numBlobs) {
            EXPECT_CALL(engine_, registerMem(is_blob(count), DRAM_SEG, _))
                .WillOnce(testing::Return(NIXL_ERR_BACKEND));
        }
    }

    void
    expectDeregistered(size_t count) {
        for (size_t i = 0; i < count; ++i) {
            EXPECT_CALL(engine_, deregisterMem(&metadata_[i]));
        }
    }

    // Registers the whole list, which the backend is expected to fail.
    void
    registerAndFail() {
        const LogIgnoreGuard lig("registerMem: registration failed");
        EXPECT_EQ(agent_->registerMem(reg_dlist_, &extra_params_), NIXL_ERR_BACKEND);
    }

    // To be called when registerMem() has failed. The backend has seen every expected
    // call by then, rather than when the agent is destroyed, and the agent holds none of
    // the blobs.
    void
    expectUndone() {
        EXPECT_TRUE(testing::Mock::VerifyAndClearExpectations(&engine_));
        const LogIgnoreGuard lig("deregisterMem: deregistration failed");
        for (size_t i = 0; i < numBlobs; ++i) {
            EXPECT_EQ(agent_->deregisterMem(regList(i), &extra_params_), NIXL_ERR_NOT_FOUND);
        }
    }

    // Registers the first blob, then makes the backend hold registration_ inside
    // registerMem() of the second one and note any other registerMem() or deregisterMem()
    // that runs meanwhile.
    void
    parkSecondBlobRegistration() {
        using testing::_;

        EXPECT_EQ(agent_->registerMem(regList(0), &extra_params_), NIXL_SUCCESS);

        const uintptr_t parked_addr = blobDesc(1).addr;
        ON_CALL(engine_, registerMem(_, _, _))
            .WillByDefault([this, parked_addr](
                               const nixlBlobDesc &desc, const nixl_mem_t &, nixlBackendMD *&) {
                if (desc.addr == parked_addr) {
                    registration_.park();
                } else if (registration_.isParked()) {
                    backend_called_during_registration_ = true;
                }
                return NIXL_SUCCESS;
            });
        ON_CALL(engine_, deregisterMem(_)).WillByDefault([this](nixlBackendMD *) {
            if (registration_.isParked()) {
                backend_called_during_registration_ = true;
            }
            return NIXL_SUCCESS;
        });
    }

    // `call` is made on another thread while the registration of the second blob is held
    // inside the backend, and has to wait for it rather than reach the backend. The short
    // wait cannot fail a correct build, it only gives a broken one the time to get there.
    void
    expectWaitsForRegistration(const std::function<nixl_status_t()> &call) {
        parkSecondBlobRegistration();

        auto registered = std::async(
            std::launch::async, [this] { return agent_->registerMem(regList(1), &extra_params_); });
        EXPECT_TRUE(registration_.waitUntilParked());

        auto waiting = std::async(std::launch::async, call);
        EXPECT_EQ(waiting.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout);

        registration_.release();
        EXPECT_EQ(registered.get(), NIXL_SUCCESS);
        EXPECT_EQ(waiting.get(), NIXL_SUCCESS);
        EXPECT_FALSE(backend_called_during_registration_);
    }

    // A whole transfer on the first blob. The backend's checkXfer() is what completes it,
    // so both posting and polling reach the backend.
    void
    transfer() {
        nixl_xfer_dlist_t dlist(DRAM_SEG);
        dlist.addDesc(blobDesc(0));

        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_->createXferReq(NIXL_WRITE, dlist, dlist, agentName, req, &extra_params_),
                  NIXL_SUCCESS);
        EXPECT_EQ(agent_->postXferReq(req), NIXL_IN_PROG);
        EXPECT_EQ(agent_->getXferStatus(req), NIXL_SUCCESS);
        EXPECT_EQ(agent_->releaseXferReq(req), NIXL_SUCCESS);
    }

    // Whether a transfer finishes within wait_time while the registration of another
    // region is held inside the backend.
    [[nodiscard]] bool
    transferFinishesDuringRegistration(std::chrono::milliseconds wait_time) {
        parkSecondBlobRegistration();

        auto registered = std::async(
            std::launch::async, [this] { return agent_->registerMem(regList(1), &extra_params_); });
        EXPECT_TRUE(registration_.waitUntilParked());

        auto transferred = std::async(std::launch::async, [this] { transfer(); });
        const bool finished = transferred.wait_for(wait_time) == std::future_status::ready;

        registration_.release();
        EXPECT_EQ(registered.get(), NIXL_SUCCESS);
        transferred.get();
        return finished;
    }
};

struct lockedRegCase {
    const char *name;
    nixl_backend_capability_t capabilities;
    nixl_thread_sync_t syncMode;
};

// The agent holds its lock across the registration unless the backend declares
// CONCURRENT_REG and the agent is in NIXL_THREAD_SYNC_RW.
class LockedRegTest : public ConcurrentRegTest, public testing::WithParamInterface<lockedRegCase> {
protected:
    [[nodiscard]] nixl_backend_capability_t
    backendCapabilities() const override {
        return GetParam().capabilities;
    }

    [[nodiscard]] nixl_thread_sync_t
    syncMode() const override {
        return GetParam().syncMode;
    }
};

TEST_F(ConcurrentRegTest, TransferDoesNotWaitForRegistration) {
    // The bound only decides how long a failure takes: a transfer that waits for the
    // registration cannot finish before the registration is released.
    EXPECT_TRUE(transferFinishesDuringRegistration(std::chrono::seconds(30)));
}

// The transfer cannot start while the lock is held. The short wait cannot fail a correct
// build, it only gives a broken one the time to finish the transfer.
TEST_P(LockedRegTest, TransferWaitsForRegistration) {
    EXPECT_FALSE(transferFinishesDuringRegistration(std::chrono::milliseconds(200)));
}

INSTANTIATE_TEST_SUITE_P(
    Agent,
    LockedRegTest,
    testing::Values(lockedRegCase{"WithoutCapability",
                                  nixl_backend_capability_t::NOTIF,
                                  nixl_thread_sync_t::NIXL_THREAD_SYNC_RW},
                    lockedRegCase{"Strict",
                                  nixl_backend_capability_t::CONCURRENT_REG |
                                      nixl_backend_capability_t::NOTIF,
                                  nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT}),
    [](const testing::TestParamInfo<lockedRegCase> &info) { return info.param.name; });

// CONCURRENT_REG lets registerMem() overlap the other backend methods, but not
// deregisterMem() or another registerMem(): the agent keeps these calls apart even with its
// lock released.
TEST_F(ConcurrentRegTest, DeregistrationWaitsForRegistration) {
    expectWaitsForRegistration(
        [this] { return agent_->deregisterMem(regList(0), &extra_params_); });
}

TEST_F(ConcurrentRegTest, RegistrationWaitsForRegistration) {
    expectWaitsForRegistration([this] { return agent_->registerMem(regList(2), &extra_params_); });
}

// Each blob is registered once, in order, and keeps the handle the backend returned for it.
// The agent picks the backend itself here, from the ones that handle the memory type.
TEST_F(ConcurrentRegTest, RegistersEachDescriptorOnce) {
    expectRegistered(numBlobs);
    EXPECT_EQ(agent_->registerMem(reg_dlist_), NIXL_SUCCESS);

    for (size_t i = 0; i < numBlobs; ++i) {
        EXPECT_CALL(engine_, deregisterMem(&metadata_[i]));
        EXPECT_EQ(agent_->deregisterMem(regList(i), &extra_params_), NIXL_SUCCESS);
        EXPECT_TRUE(testing::Mock::VerifyAndClearExpectations(&engine_));
    }
}

TEST_F(ConcurrentRegTest, BackendRegistrationFailureIsUndone) {
    using testing::_;

    expectRegistered(1);
    expectDeregistered(1);
    // Nothing of the list reaches the sections, so the backend gets no metadata calls for it.
    EXPECT_CALL(engine_, loadLocalMD(_, _)).Times(0);
    EXPECT_CALL(engine_, getPublicData(_, _)).Times(0);

    registerAndFail();
    expectUndone();
}

// The backend registered every blob while the agent lock was released, and the second one
// then fails to load. Each registration is undone exactly once, whether it was already
// added, was the one that failed, or was never reached.
TEST_F(ConcurrentRegTest, FailureAfterBackendRegistrationIsUndone) {
    using testing::_;

    expectRegistered(numBlobs);
    expectDeregistered(numBlobs);
    {
        testing::InSequence sequence;
        EXPECT_CALL(engine_, loadLocalMD(&metadata_[0], _)).WillOnce(testing::Return(NIXL_SUCCESS));
        EXPECT_CALL(engine_, loadLocalMD(&metadata_[1], _))
            .WillOnce(testing::Return(NIXL_ERR_BACKEND));
    }

    registerAndFail();
    expectUndone();
}

} // namespace gtest
