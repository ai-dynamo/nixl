/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <algorithm>
#include <chrono>
#include <gtest/gtest.h>
#include <nixl_types.h>
#include <poll.h>
#include <thread>
#include "common.h"
#include "common/hw_info.h"
#include "nixl.h"
#include "nixl_monitor.h"
#ifdef HAVE_UCX_BACKEND
#include "ucx_backend_req.h"
#include "ucx_utils.h"
#endif

namespace gtest {

constexpr std::chrono::seconds wait_timeout{100};
constexpr char stale_connection_log[] = "agent 'initiator'.*NIXL_ERR_REMOTE_DISCONNECT|"
                                        "NIXL_ERR_REMOTE_DISCONNECT.*agent 'initiator'";

namespace nixl {
    constexpr const char* ucx_err_handling_mode_key  = "ucx_error_handling_mode";
    constexpr const char* ucx_err_handling_mode_peer = "peer";
    constexpr const char *ucx_err_handling_mode_failover = "failover";

    /**
     * @brief Create a UCX backend, optionally overriding the error-handling mode
     */
    static nixlBackendH *
    createUcxBackend(nixlAgent &agent,
                     const std::string &backend_name,
                     size_t num_workers,
                     size_t num_threads,
                     const std::string &err_handling_mode = "") {
        std::vector<nixl_backend_t> plugins;
        nixl_status_t status = agent.getAvailPlugins(plugins);
        EXPECT_EQ(status, NIXL_SUCCESS);
        auto it = std::find(plugins.begin(), plugins.end(), backend_name);
        EXPECT_NE(it, plugins.end()) << "UCX plugin not found";

        nixl_b_params_t params;
        nixl_mem_list_t mems;
        status = agent.getPluginParams(*it, mems, params);
        EXPECT_EQ(NIXL_SUCCESS, status);

        nixlBackendH* backend_handle = nullptr;
        EXPECT_EQ(ucx_err_handling_mode_peer, params[ucx_err_handling_mode_key]);
        if (!err_handling_mode.empty()) {
            params[ucx_err_handling_mode_key] = err_handling_mode;
        }
        params["num_workers"] = std::to_string(num_workers);
        params["num_threads"] = std::to_string(num_threads);
        // If threadpool is configured always force split
        params["split_batch_size"] = "0";
        status = agent.createBackend(*it, params, backend_handle);
        EXPECT_EQ(NIXL_SUCCESS, status);
        EXPECT_NE(nullptr, backend_handle);
        return backend_handle;
    }

    template <typename DListT, typename DescT> void
    fillRegList(DListT &dlist, DescT &desc, const std::vector<std::byte>& data)
    {
        desc.addr  = reinterpret_cast<uintptr_t>(data.data());
        desc.len   = data.size();
        desc.devId = 0;
        dlist.addDesc(desc);
    }
} // namespace nixl

class TestErrorHandling : public nixl_test_t {
    class Agent {
        struct MemDesc {
            MemDesc() : m_dlist(DRAM_SEG), m_desc() {}

            void init(nixlBackendH* backend) {
                m_params = { .backends = {backend} };
                // Each testXfer call reuses the fixture's Agent and may call
                // init() multiple times. Reset m_dlist so a second init() does
                // not register the same memory range twice.
                m_dlist.clear();
                nixl::fillRegList(m_dlist, m_desc, m_data);
            }

            void fillData() {
                std::fill(m_data.begin(), m_data.end(), std::byte(std::rand()));
            }

            static constexpr size_t m_data_size = 256;
            std::vector<std::byte>  m_data = std::vector<std::byte>(m_data_size);
            nixl_opt_args_t         m_params;
            nixl_reg_dlist_t        m_dlist;
            nixlBlobDesc            m_desc;
        };

    public:
        void
        init(const std::string &name,
             const std::string &backend_name,
             bool use_prog_thread,
             size_t num_workers,
             size_t num_threads,
             const std::string &err_handling_mode = "");

        void
        destroy();
        void fillRegList(nixl_xfer_dlist_t& dlist, nixlBasicDesc& desc) const;
        std::string getLocalMD() const;
        void loadRemoteMD(const std::string& remote_name);
        nixl_status_t
        reloadRemoteMD(const std::string &metadata);
        nixl_status_t createXferReq(const nixl_xfer_op_t& op,
                                    nixl_xfer_dlist_t& sReq_descs,
                                    nixl_xfer_dlist_t& rReq_descs,
                                    nixlXferReqH*& req_handle) const;
        nixl_status_t
        postXferReq(nixlXferReqH *req_handle) const;
        nixl_status_t
        releaseXferReq(nixlXferReqH *req_handle) const;

        nixlAgent *
        getAgent() const {
            return m_priv.get();
        }

        void
        useMonitor() {
            m_useMonitor = true;
        }

        nixl_status_t
        waitForCompletion(nixlXferReqH *req_handle, Agent &peer, nixl_notifs_t &peer_notifs);
        nixl_status_t
        waitForNotif(const std::string &expectedNotif, nixl_notifs_t &notifs);
        nixl_status_t
        notify(Agent &peer);
        void fillData();
        bool dataCmp(const Agent& other) const;

    private:
        std::string m_name;
        bool m_progThread = false;
        nixlBackendH*              m_backend = nullptr;
        std::unique_ptr<nixlAgent> m_priv    = nullptr;
        bool m_useMonitor = false;
        std::unique_ptr<nixlCompletionMonitor> m_monitor;
        std::string                m_MetaRemote;
        size_t m_notifCount = 0;
        MemDesc                    m_mem;
    };

protected:
    enum class TestType {
        BASIC_XFER,
        LOAD_REMOTE_THEN_FAIL,
        XFER_THEN_FAIL,
        XFER_FAIL_RESTORE,
        FAIL_AFTER_POST,
    };

    TestErrorHandling();
    void
    SetUp() override;
    template<TestType test_type, enum nixl_xfer_op_t op>
    void
    testXfer();
    void
    testNotifAfterFail();
    void
    testStalePreppedDlist();
    void
    testStaleXferHandle();
    void
    testMetadataReloadKeepsHandlesValid();
    void
    testPeerReconnect(size_t num_reconnects);
    void
    testPeerReconnectXfer();
    void
    testBothReconnect();
    void
    excludeEfaTransports();

    void
    useMonitor() {
        m_Initiator.useMonitor();
    }

private:
    template<TestType test_type>
    bool
    failBeforePost(size_t iter);
    template<TestType test_type>
    bool
    failAfterPost(size_t iter);
    template<TestType test_type>
    bool
    isFailure(size_t iter);
    template<TestType test_type> size_t numIter();
    void
    exchangeMetaData();
    void
    connectWithoutKeepalive();
    void
    reconnectInitiator();
    void
    reconnectTarget();
    template<TestType test_type>
    std::variant<nixlXferReqH *, nixl_status_t>
    postXfer(enum nixl_xfer_op_t op, size_t iter);

    ScopedEnv    m_env;
    Agent        m_Initiator;
    Agent        m_Target;
    std::string  m_backend_name;
    const bool progThread_;
    size_t numWorkers_;
    size_t numThreads_;
    std::string errHandlingMode_;
};

void
TestErrorHandling::Agent::init(const std::string &name,
                               const std::string &backend_name,
                               bool use_prog_thread,
                               size_t num_workers,
                               size_t num_threads,
                               const std::string &err_handling_mode) {
    nixlAgentConfig cfg;
    m_progThread = use_prog_thread;
    cfg.useProgThread = use_prog_thread;
    m_priv = std::make_unique<nixlAgent>(name, cfg);
    if (m_useMonitor) {
        m_monitor = std::make_unique<nixlCompletionMonitor>(*m_priv);
    }
    // At the moment, only UCX backend is tested for error handling support.
    m_backend =
        nixl::createUcxBackend(*m_priv, backend_name, num_workers, num_threads, err_handling_mode);
    m_mem.init(m_backend);
    m_mem.fillData();

    // Ignore EFA hardware mismatch warning
    const gtest::LogIgnoreGuard lig_efa_warn(
        "Amazon EFA\\(s\\) were detected, but the UCX backend was configured");

    EXPECT_EQ(NIXL_SUCCESS, m_priv->registerMem(m_mem.m_dlist, &m_mem.m_params));
}

void
TestErrorHandling::Agent::destroy() {
    m_priv->deregisterMem(m_mem.m_dlist, &m_mem.m_params);
    m_priv->invalidateRemoteMD(m_MetaRemote);
    m_monitor.reset();
    m_priv.reset();
    m_backend = nullptr;
}

void TestErrorHandling::Agent::fillRegList(nixl_xfer_dlist_t& dlist,
                                        nixlBasicDesc& desc) const {
    nixl::fillRegList(dlist, desc, m_mem.m_data);
}

std::string TestErrorHandling::Agent::getLocalMD() const {
    std::string meta;
    EXPECT_EQ(NIXL_SUCCESS, m_priv->getLocalMD(meta));
    return meta;
}

void TestErrorHandling::Agent::loadRemoteMD(const std::string& remote_name) {
    EXPECT_EQ(NIXL_SUCCESS, m_priv->loadRemoteMD(remote_name, m_MetaRemote))
        << "Agent " << m_name << " failed to load remote metadata";
}

nixl_status_t
TestErrorHandling::Agent::reloadRemoteMD(const std::string &metadata) {
    m_priv->invalidateRemoteMD(m_MetaRemote);
    return m_priv->loadRemoteMD(metadata, m_MetaRemote);
}

nixl_status_t
TestErrorHandling::Agent::createXferReq(const nixl_xfer_op_t& op,
                                     nixl_xfer_dlist_t& sReq_descs,
                                     nixl_xfer_dlist_t& rReq_descs,
                                     nixlXferReqH*& req_handle) const {
    nixl_opt_args_t extra_params = { .backends = {m_backend} };
    extra_params.notif = "notification";
    return m_priv->createXferReq(op, sReq_descs, rReq_descs, m_MetaRemote,
                                 req_handle, &extra_params);
}

nixl_status_t
TestErrorHandling::Agent::postXferReq(nixlXferReqH *req_handle) const {
    if (m_monitor) {
        nixl_opt_args_t params;
        params.monitor = m_monitor.get();
        return m_priv->postXferReq(req_handle, &params);
    }
    return m_priv->postXferReq(req_handle);
}

nixl_status_t
TestErrorHandling::Agent::releaseXferReq(nixlXferReqH *req_handle) const {
    return m_priv->releaseXferReq(req_handle);
}

nixl_status_t
TestErrorHandling::Agent::waitForCompletion(nixlXferReqH *req_handle,
                                            Agent &peer,
                                            nixl_notifs_t &peer_notifs) {
    if (m_monitor) {
        // A peer failure must signal the monitor, because the wait scans also on a timeout
        pollfd pfd = {m_monitor->fd(), POLLIN, 0};
        EXPECT_EQ(1, poll(&pfd, 1, std::chrono::milliseconds(wait_timeout).count()));
        std::vector<nixlXferCompletion> done;
        EXPECT_EQ(NIXL_SUCCESS, m_monitor->waitAll(done, wait_timeout));
        if (done.size() == 1) {
            EXPECT_EQ(NIXL_SUCCESS, m_priv->releaseXferReq(req_handle));
            return done.front().status;
        }
        // Poll below until the transfer finishes, so that the request can be released
        ADD_FAILURE() << "the monitor returned " << done.size() << " requests";
    }

    const auto deadline = std::chrono::steady_clock::now() + wait_timeout;
    nixl_status_t status;

    do {
        status = m_priv->getXferStatus(req_handle);
        EXPECT_NE(NIXL_ERR_NOT_POSTED, status);
        if (!peer.m_progThread && peer.m_priv != nullptr) {
            const nixl_status_t peer_status = peer.m_priv->getNotifs(peer_notifs);
            EXPECT_EQ(NIXL_SUCCESS, peer_status);
            if (peer_status != NIXL_SUCCESS) {
                break;
            }
        }
    } while ((status == NIXL_IN_PROG) && (std::chrono::steady_clock::now() < deadline));

    m_priv->releaseXferReq(req_handle);

    return status;
}

nixl_status_t
TestErrorHandling::Agent::waitForNotif(const std::string &expectedNotif, nixl_notifs_t &notifs) {
    const auto deadline = std::chrono::steady_clock::now() + wait_timeout;

    while (notifs[m_MetaRemote].empty()) {
        const nixl_status_t status = m_priv->getNotifs(notifs);
        if (status != NIXL_SUCCESS) {
            return status;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            return NIXL_IN_PROG;
        }
    }

    EXPECT_EQ(1u, notifs[m_MetaRemote].size());
    EXPECT_EQ(expectedNotif, notifs[m_MetaRemote].front());
    return NIXL_SUCCESS;
}

// Repeat a notification until it arrives or the connection fails
nixl_status_t
TestErrorHandling::Agent::notify(Agent &peer) {
    // Takes several packets: UCX can deliver a single packet from a stale endpoint as well
    const std::string msg = std::string(256 * 1024, 'n') + std::to_string(m_notifCount++);
    const auto deadline = std::chrono::steady_clock::now() + wait_timeout;

    while (std::chrono::steady_clock::now() < deadline) {
        const nixl_status_t status = m_priv->genNotif(m_MetaRemote, msg);
        if (status != NIXL_SUCCESS) {
            return status;
        }

        const auto resend_time = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
        while (std::chrono::steady_clock::now() < resend_time) {
            nixl_notifs_t notifs, peer_notifs;
            EXPECT_EQ(NIXL_SUCCESS, m_priv->getNotifs(notifs));
            EXPECT_EQ(NIXL_SUCCESS, peer.m_priv->getNotifs(peer_notifs));
            for (const auto &[agent, msgs] : peer_notifs) {
                if (std::find(msgs.begin(), msgs.end(), msg) != msgs.end()) {
                    return NIXL_SUCCESS;
                }
            }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
    return NIXL_IN_PROG;
}

void TestErrorHandling::Agent::fillData() {
    m_mem.fillData();
}

bool TestErrorHandling::Agent::dataCmp(const TestErrorHandling::Agent& other) const {
    return m_mem.m_data == other.m_mem.m_data;
}

TestErrorHandling::TestErrorHandling()
    : m_backend_name(GetParam().backendName),
      progThread_(GetParam().progressThreadEnabled),
      numWorkers_(GetParam().numWorkers),
      numThreads_(GetParam().numThreads),
      errHandlingMode_(GetParam().ucxErrHandlingMode) {
    m_env.unsetVar("NIXL_PLUGIN_UCX_SGL_ENABLE");
    m_env.unsetVar("NIXL_UCX_SGL_ENABLE");
    m_env.addVar("UCX_RC_TIMEOUT", "100us");
    m_env.addVar("UCX_RC_RETRY_COUNT", "4");
    m_env.addVar("UCX_UD_TIMEOUT", "3s");
    // Default 20s keepalive cannot fail every AM lane inside the 100s wait.
    m_env.addVar("UCX_KEEPALIVE_INTERVAL", "1s");
    m_env.addVar("NIXL_PLUGIN_DIR", std::string(BUILD_DIR) + "/src/plugins/ucx");
}

void
TestErrorHandling::SetUp() {
#ifdef HAVE_UCX_BACKEND
    if (errHandlingMode_ != nixl::ucx_err_handling_mode_failover) {
        return;
    }

    if (::nixl::hwInfo::instance().numEfaDevices > 0) {
        GTEST_SKIP() << "UCX failover error handling does not support Amazon EFA";
    }

    unsigned major, minor, release;
    ucp_get_version(&major, &minor, &release);
    if (UCP_VERSION(major, minor) < UCP_VERSION(1, 24)) {
        GTEST_SKIP() << "UCX failover error handling requires UCX 1.24 or newer";
    }

    // Failover cannot select protocols over shared memory and TCP alone.
    if (::nixl::hwInfo::instance().numVerbsIbPorts == 0) {
        GTEST_SKIP() << "UCX failover error handling requires an active RDMA port";
    }

    // Failover does not support SGL offload, so disable it before enabling failover.
    m_env.addVar("NIXL_PLUGIN_UCX_SGL_ENABLE", "n");
#endif
}

void
TestErrorHandling::excludeEfaTransports() {
    if (::nixl::hwInfo::instance().numEfaDevices > 0) {
        // TODO: Remove once upgraded to UCX v1.24 (plus any follow-up fixes):
        // - EFA SRD peer-failure reporting (https://github.com/openucx/ucx/pull/12224):
        //   uct_srd does not report peer failure when a CTL_REQ or AM completes
        //   with error (send_op->ep is NULL).
        // - Wireup reconnect fix (https://github.com/openucx/ucx/pull/12227):
        //   remote_ep_id mismatch on a wireup reply after reconnect.
        // - ud_verbs on EFA detects peer failure only after UCX_UD_TIMEOUT and
        //   lacks CQ notifications as aux wireup.
        m_env.addVar("UCX_TLS", "^srd,ud_v,ud_v:aux");
    }
}

template<TestErrorHandling::TestType test_type, enum nixl_xfer_op_t op>
void
TestErrorHandling::testXfer() {
    const std::string initiator_name = "initiator";
    const std::string target_name = "target";
    m_Initiator.init(
        initiator_name, m_backend_name, progThread_, numWorkers_, numThreads_, errHandlingMode_);
    m_Target.init(
        target_name, m_backend_name, progThread_, numWorkers_, numThreads_, errHandlingMode_);

    exchangeMetaData();

    for (size_t i = 0; i < numIter<test_type>(); ++i) {
        nixl_status_t status;
        nixl_notifs_t target_notifs;
        auto result = postXfer<test_type>(op, i);
        if (std::holds_alternative<nixl_status_t>(result)) {
            // Transfer completed immediately
            status = std::get<nixl_status_t>(result);
        } else {
            // Transfer was posted, wait for completion
            nixlXferReqH *req_handle = std::get<nixlXferReqH *>(result);
            status = m_Initiator.waitForCompletion(req_handle, m_Target, target_notifs);
        }

        if (isFailure<test_type>(i)) {
            if (failBeforePost<test_type>(i)) {
                EXPECT_EQ(status, NIXL_ERR_REMOTE_DISCONNECT);
            } else {
                EXPECT_TRUE((status == NIXL_ERR_REMOTE_DISCONNECT) || (status == NIXL_SUCCESS));
            }

            if (test_type == TestType::XFER_FAIL_RESTORE) {
                // postXferReq/getXferStatus no longer invalidate remote metadata
                // on disconnect: the consumer must do it explicitly before
                // re-registering the failed agent.
                EXPECT_EQ(m_Initiator.getAgent()->invalidateRemoteMD(target_name), NIXL_SUCCESS);
                m_Target.init(target_name,
                              m_backend_name,
                              progThread_,
                              numWorkers_,
                              numThreads_,
                              errHandlingMode_);
                exchangeMetaData();
            }
        } else {
            EXPECT_EQ(NIXL_SUCCESS, status);
            EXPECT_EQ(NIXL_SUCCESS, m_Target.waitForNotif("notification", target_notifs));
            EXPECT_TRUE(m_Target.dataCmp(m_Initiator));

            // Update the data for the next iteration
            m_Initiator.fillData();
            m_Target.fillData();
        }
    }

    switch (test_type) {
    case TestType::BASIC_XFER:
    case TestType::XFER_FAIL_RESTORE:
        m_Target.destroy();
        m_Initiator.destroy();
        return;
    case TestType::LOAD_REMOTE_THEN_FAIL:
    case TestType::XFER_THEN_FAIL:
    case TestType::FAIL_AFTER_POST:
        m_Initiator.destroy();
        return;
    }
}

template<TestErrorHandling::TestType test_type>
bool
TestErrorHandling::failBeforePost(size_t iter) {
    switch (test_type) {
    case TestType::BASIC_XFER:
        return false;
    case TestType::LOAD_REMOTE_THEN_FAIL:
        return iter == 0;
    case TestType::XFER_THEN_FAIL:
    case TestType::XFER_FAIL_RESTORE:
        return iter == 1;
    case TestType::FAIL_AFTER_POST:
        return false;
    }
}

template<TestErrorHandling::TestType test_type>
bool
TestErrorHandling::failAfterPost(size_t iter) {
    return (test_type == TestType::FAIL_AFTER_POST) && (iter == 1);
}

template<TestErrorHandling::TestType test_type>
bool
TestErrorHandling::isFailure(size_t iter) {
    return failBeforePost<test_type>(iter) || failAfterPost<test_type>(iter);
}

template<TestErrorHandling::TestType test_type>
size_t
TestErrorHandling::numIter() {
    switch (test_type) {
    case TestType::BASIC_XFER:
    case TestType::LOAD_REMOTE_THEN_FAIL:
        return 1;
    case TestType::XFER_THEN_FAIL:
    case TestType::FAIL_AFTER_POST:
        return 2;
    case TestType::XFER_FAIL_RESTORE:
        return 3;
    }
}

void TestErrorHandling::exchangeMetaData() {
    m_Initiator.loadRemoteMD(m_Target.getLocalMD());
    m_Target.loadRemoteMD(m_Initiator.getLocalMD());
}

template<TestErrorHandling::TestType test_type>
std::variant<nixlXferReqH *, nixl_status_t>
TestErrorHandling::postXfer(enum nixl_xfer_op_t op, size_t iter) {
    EXPECT_TRUE(op == NIXL_WRITE || op == NIXL_READ);

    nixlBasicDesc sReq_src;
    nixl_xfer_dlist_t sReq_descs(DRAM_SEG);
    m_Initiator.fillRegList(sReq_descs, sReq_src);

    nixlBasicDesc rReq_dst;
    nixl_xfer_dlist_t rReq_descs(DRAM_SEG);
    m_Target.fillRegList(rReq_descs, rReq_dst);

    nixlXferReqH* req_handle;
    nixl_status_t status = m_Initiator.createXferReq(op, sReq_descs, rReq_descs, req_handle);
    EXPECT_EQ(NIXL_SUCCESS, status)
        << "createXferReq failed with unexpected error: " << nixlEnumStrings::statusStr(status);

    if (failBeforePost<test_type>(iter)) {
        m_Target.destroy();
    }

    status = m_Initiator.postXferReq(req_handle);

    if (failAfterPost<test_type>(iter)) {
        m_Target.destroy();
    }

    if (isFailure<test_type>(iter) && (status == NIXL_ERR_REMOTE_DISCONNECT)) {
        // postXferReq does not take ownership of the request on failure (it only
        // invalidates the remote data), so release the handle here to avoid
        // leaking it and its backend request handle. The caller only gets the
        // status, so it cannot release it itself.
        m_Initiator.releaseXferReq(req_handle);
        return status;
    }

    EXPECT_LE(0, status) << "status: " << nixlEnumStrings::statusStr(status);
    return req_handle;
}

namespace {
    const std::string expected_log =
        "postXferReq: remote agent 'target' was disconnected after transfer request creation";

} // namespace

TEST_P(TestErrorHandling, BasicXfer) {
    testXfer<TestType::BASIC_XFER, NIXL_WRITE>();
    testXfer<TestType::BASIC_XFER, NIXL_READ>();
}

TEST_P(TestErrorHandling, LoadRemoteThenFail) {
    const LogIgnoreGuard lig(expected_log);
    excludeEfaTransports();
    testXfer<TestType::LOAD_REMOTE_THEN_FAIL, NIXL_WRITE>();
    testXfer<TestType::LOAD_REMOTE_THEN_FAIL, NIXL_READ>();
}

TEST_P(TestErrorHandling, XferThenFail) {
    const LogIgnoreGuard lig(expected_log);
    excludeEfaTransports();
    testXfer<TestType::XFER_THEN_FAIL, NIXL_WRITE>();
    testXfer<TestType::XFER_THEN_FAIL, NIXL_READ>();
}

TEST_P(TestErrorHandling, XferFailRestore) {
    const LogIgnoreGuard lig(expected_log);
    excludeEfaTransports();
    testXfer<TestType::XFER_FAIL_RESTORE, NIXL_WRITE>();
    testXfer<TestType::XFER_FAIL_RESTORE, NIXL_READ>();
}

TEST_P(TestErrorHandling, XferPostThenFail) {
    testXfer<TestType::FAIL_AFTER_POST, NIXL_WRITE>();
    testXfer<TestType::FAIL_AFTER_POST, NIXL_READ>();
}

TEST_P(TestErrorHandling, XferPostThenFailWithMonitor) {
    if (!GetParam().progressThreadEnabled) {
        GTEST_SKIP() << "Completion monitors need a progress thread";
    }
    useMonitor();
    testXfer<TestType::FAIL_AFTER_POST, NIXL_WRITE>();
    testXfer<TestType::FAIL_AFTER_POST, NIXL_READ>();
}

TEST_P(TestErrorHandling, StalePreppedDlistRejectedAfterReregistration) {
    testStalePreppedDlist();
}

TEST_P(TestErrorHandling, StaleXferHandleRejectedAfterReregistration) {
    excludeEfaTransports();
    testStaleXferHandle();
}

TEST_P(TestErrorHandling, MetadataReloadKeepsHandlesValid) {
    testMetadataReloadKeepsHandlesValid();
}

// Transfer handles and prepped dlists bind to a remote registration generation: they
// must be rejected after that generation is invalidated and the agent re-registers.
void
TestErrorHandling::testStalePreppedDlist() {
    const std::string initiator_name = "initiator";
    const std::string target_name = "target";
    m_Initiator.init(
        initiator_name, m_backend_name, progThread_, numWorkers_, numThreads_, errHandlingMode_);
    m_Target.init(
        target_name, m_backend_name, progThread_, numWorkers_, numThreads_, errHandlingMode_);
    exchangeMetaData();

    nixl_xfer_dlist_t l_descs(DRAM_SEG), r_descs(DRAM_SEG);
    nixlBasicDesc l_desc, r_desc;
    m_Initiator.fillRegList(l_descs, l_desc);
    m_Target.fillRegList(r_descs, r_desc);

    nixlAgent &initiator = *m_Initiator.getAgent();
    nixlDlistH *local_side = nullptr, *remote_side = nullptr;
    ASSERT_EQ(initiator.prepXferDlist(l_descs, local_side), NIXL_SUCCESS);
    ASSERT_EQ(initiator.prepXferDlist(target_name, r_descs, remote_side), NIXL_SUCCESS);

    const std::vector<int> indices = {0};
    const auto make_xfer = [&]() {
        nixlXferReqH *req = nullptr;
        const nixl_status_t ret =
            initiator.makeXferReq(NIXL_WRITE, *local_side, indices, *remote_side, indices, req);
        if (req) {
            EXPECT_EQ(initiator.releaseXferReq(req), NIXL_SUCCESS);
        }
        return ret;
    };
    ASSERT_EQ(make_xfer(), NIXL_SUCCESS);

    ASSERT_EQ(initiator.invalidateRemoteMD(target_name), NIXL_SUCCESS);
    m_Initiator.loadRemoteMD(m_Target.getLocalMD());

    {
        const LogIgnoreGuard lig("invalidated or re-registered after prepped xfer request");
        EXPECT_EQ(make_xfer(), NIXL_ERR_NOT_FOUND);
    }

    // Release the stale dlist before replacing it, then re-prep must recover
    EXPECT_EQ(initiator.releasedDlistH(remote_side), NIXL_SUCCESS);
    remote_side = nullptr;
    ASSERT_EQ(initiator.prepXferDlist(target_name, r_descs, remote_side), NIXL_SUCCESS);
    EXPECT_EQ(make_xfer(), NIXL_SUCCESS);
    EXPECT_EQ(initiator.releasedDlistH(local_side), NIXL_SUCCESS);
    EXPECT_EQ(initiator.releasedDlistH(remote_side), NIXL_SUCCESS);
    m_Target.destroy();
    m_Initiator.destroy();
}

void
TestErrorHandling::testStaleXferHandle() {
    const std::string initiator_name = "initiator";
    const std::string target_name = "target";
    m_Initiator.init(
        initiator_name, m_backend_name, progThread_, numWorkers_, numThreads_, errHandlingMode_);
    m_Target.init(
        target_name, m_backend_name, progThread_, numWorkers_, numThreads_, errHandlingMode_);
    exchangeMetaData();

    nixl_xfer_dlist_t l_descs(DRAM_SEG), r_descs(DRAM_SEG);
    nixlBasicDesc l_desc, r_desc;
    m_Initiator.fillRegList(l_descs, l_desc);
    m_Target.fillRegList(r_descs, r_desc);

    nixlAgent &initiator = *m_Initiator.getAgent();
    nixlXferReqH *req = nullptr;
    ASSERT_EQ(initiator.createXferReq(NIXL_WRITE, l_descs, r_descs, target_name, req),
              NIXL_SUCCESS);

    ASSERT_EQ(initiator.invalidateRemoteMD(target_name), NIXL_SUCCESS);
    m_Initiator.loadRemoteMD(m_Target.getLocalMD());

    {
        const LogIgnoreGuard lig("invalidated or re-registered after transfer request creation");
        std::chrono::microseconds duration, err_margin;
        nixl_cost_t method;
        EXPECT_EQ(initiator.estimateXferCost(req, duration, err_margin, method),
                  NIXL_ERR_NOT_FOUND);
        EXPECT_EQ(initiator.postXferReq(req), NIXL_ERR_NOT_FOUND);
    }
    // Releasing the rejected handle must keep working so callers can reclaim it
    EXPECT_EQ(initiator.releaseXferReq(req), NIXL_SUCCESS);

    // A fresh request against the new registration posts and completes
    ASSERT_EQ(initiator.createXferReq(NIXL_WRITE, l_descs, r_descs, target_name, req),
              NIXL_SUCCESS);
    const nixl_status_t status = initiator.postXferReq(req);
    ASSERT_TRUE(status == NIXL_SUCCESS || status == NIXL_IN_PROG);
    nixl_notifs_t target_notifs;
    EXPECT_EQ(m_Initiator.waitForCompletion(req, m_Target, target_notifs), NIXL_SUCCESS);
    m_Target.destroy();
    m_Initiator.destroy();
}

// Reloading byte-identical metadata is an intentional refresh: the registration
// stays alive and handles created against it remain valid.
void
TestErrorHandling::testMetadataReloadKeepsHandlesValid() {
    const std::string initiator_name = "initiator";
    const std::string target_name = "target";
    m_Initiator.init(
        initiator_name, m_backend_name, progThread_, numWorkers_, numThreads_, errHandlingMode_);
    m_Target.init(
        target_name, m_backend_name, progThread_, numWorkers_, numThreads_, errHandlingMode_);
    exchangeMetaData();

    nixl_xfer_dlist_t l_descs(DRAM_SEG), r_descs(DRAM_SEG);
    nixlBasicDesc l_desc, r_desc;
    m_Initiator.fillRegList(l_descs, l_desc);
    m_Target.fillRegList(r_descs, r_desc);

    nixlAgent &initiator = *m_Initiator.getAgent();
    nixlDlistH *local_side = nullptr, *remote_side = nullptr;
    ASSERT_EQ(initiator.prepXferDlist(l_descs, local_side), NIXL_SUCCESS);
    ASSERT_EQ(initiator.prepXferDlist(target_name, r_descs, remote_side), NIXL_SUCCESS);
    nixlXferReqH *req = nullptr;
    const std::vector<int> indices = {0};
    ASSERT_EQ(initiator.makeXferReq(NIXL_WRITE, *local_side, indices, *remote_side, indices, req),
              NIXL_SUCCESS);

    // Unchanged re-broadcast of the same metadata
    m_Initiator.loadRemoteMD(m_Target.getLocalMD());

    const nixl_status_t status = initiator.postXferReq(req);
    ASSERT_TRUE(status == NIXL_SUCCESS || status == NIXL_IN_PROG);
    nixl_notifs_t target_notifs;
    EXPECT_EQ(m_Initiator.waitForCompletion(req, m_Target, target_notifs), NIXL_SUCCESS);
    EXPECT_EQ(initiator.releasedDlistH(local_side), NIXL_SUCCESS);
    EXPECT_EQ(initiator.releasedDlistH(remote_side), NIXL_SUCCESS);
    m_Target.destroy();
    m_Initiator.destroy();
}

// Only the peer itself can report that it has reconnected, not the UCX keepalive
void
TestErrorHandling::connectWithoutKeepalive() {
    m_env.addVar("UCX_KEEPALIVE_INTERVAL", "inf");
    m_Initiator.init(
        "initiator", m_backend_name, progThread_, numWorkers_, numThreads_, errHandlingMode_);
    m_Target.init(
        "target", m_backend_name, progThread_, numWorkers_, numThreads_, errHandlingMode_);
    exchangeMetaData();
    ASSERT_EQ(NIXL_SUCCESS, m_Initiator.notify(m_Target));
    ASSERT_EQ(NIXL_SUCCESS, m_Target.notify(m_Initiator));
}

void
TestErrorHandling::reconnectInitiator() {
    ASSERT_EQ(NIXL_SUCCESS, m_Initiator.reloadRemoteMD(m_Target.getLocalMD()));
    ASSERT_EQ(NIXL_SUCCESS, m_Initiator.notify(m_Target));
}

// The target has to load the metadata again until it succeeds
void
TestErrorHandling::reconnectTarget() {
    nixl_status_t status = NIXL_ERR_REMOTE_DISCONNECT;
    for (size_t i = 0; (i < 10) && (status == NIXL_ERR_REMOTE_DISCONNECT); ++i) {
        status = m_Target.reloadRemoteMD(m_Initiator.getLocalMD());
        if (status == NIXL_SUCCESS) {
            status = m_Target.notify(m_Initiator);
        }
    }
    ASSERT_EQ(NIXL_SUCCESS, status);
    ASSERT_EQ(NIXL_SUCCESS, m_Initiator.notify(m_Target));
}

void
TestErrorHandling::testPeerReconnect(size_t num_reconnects) {
    const LogIgnoreGuard lig(stale_connection_log);
    ASSERT_NO_FATAL_FAILURE(connectWithoutKeepalive());

    for (size_t i = 0; i < num_reconnects; ++i) {
        ASSERT_NO_FATAL_FAILURE(reconnectInitiator());
    }
    EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, m_Target.notify(m_Initiator));
    ASSERT_NO_FATAL_FAILURE(reconnectTarget());

    // In this order, because UCX can hang if the target exits while it still connects
    m_Initiator.destroy();
    m_Target.destroy();
}

void
TestErrorHandling::testPeerReconnectXfer() {
    const LogIgnoreGuard lig(stale_connection_log);
    const LogIgnoreGuard lig_post("agent 'initiator' was disconnected after transfer request");
    ASSERT_NO_FATAL_FAILURE(connectWithoutKeepalive());

    nixl_xfer_dlist_t l_descs(DRAM_SEG), r_descs(DRAM_SEG);
    nixlBasicDesc l_desc, r_desc;
    m_Target.fillRegList(l_descs, l_desc);
    m_Initiator.fillRegList(r_descs, r_desc);
    const auto write = [&](nixlXferReqH *req) {
        const nixl_status_t status = m_Target.postXferReq(req);
        if (status < 0) {
            m_Target.releaseXferReq(req);
            return status;
        }
        nixl_notifs_t notifs;
        return m_Target.waitForCompletion(req, m_Initiator, notifs);
    };

    nixlXferReqH *req;
    ASSERT_EQ(NIXL_SUCCESS, m_Target.createXferReq(NIXL_WRITE, l_descs, r_descs, req));
    ASSERT_NO_FATAL_FAILURE(reconnectInitiator());
    if (numThreads_ == 0) {
        EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, write(req));
    } else {
        // The dedicated worker has an endpoint of its own, which the initiator has not closed
        EXPECT_EQ(NIXL_SUCCESS, write(req));
        EXPECT_TRUE(m_Initiator.dataCmp(m_Target));
    }

    ASSERT_NO_FATAL_FAILURE(reconnectTarget());
    m_Target.fillData();
    ASSERT_EQ(NIXL_SUCCESS, m_Target.createXferReq(NIXL_WRITE, l_descs, r_descs, req));
    EXPECT_EQ(NIXL_SUCCESS, write(req));
    EXPECT_TRUE(m_Initiator.dataCmp(m_Target));

    m_Target.destroy();
    m_Initiator.destroy();
}

// Both connections are new after both sides have reconnected: none of them may fail
void
TestErrorHandling::testBothReconnect() {
    ASSERT_NO_FATAL_FAILURE(connectWithoutKeepalive());
    const std::string initiator_md = m_Initiator.getLocalMD();
    const std::string target_md = m_Target.getLocalMD();

    for (size_t i = 0; i < 10; ++i) {
        std::thread target_thread(
            [&]() { EXPECT_EQ(NIXL_SUCCESS, m_Target.reloadRemoteMD(initiator_md)); });
        EXPECT_EQ(NIXL_SUCCESS, m_Initiator.reloadRemoteMD(target_md));
        target_thread.join();
        for (size_t j = 0; j < 3; ++j) {
            EXPECT_EQ(NIXL_SUCCESS, m_Initiator.notify(m_Target));
            EXPECT_EQ(NIXL_SUCCESS, m_Target.notify(m_Initiator));
        }
    }

    m_Target.destroy();
    m_Initiator.destroy();
}

TEST_P(TestErrorHandling, PeerReconnect) {
    excludeEfaTransports();
    testPeerReconnect(1);
}

TEST_P(TestErrorHandling, PeerReconnectRepeated) {
    excludeEfaTransports();
    testPeerReconnect(4);
}

// The target has to skip more endpoints than it does at once
TEST_P(TestErrorHandling, PeerReconnectManyTimes) {
    excludeEfaTransports();
    testPeerReconnect(100);
}

TEST_P(TestErrorHandling, PeerReconnectXfer) {
    excludeEfaTransports();
    testPeerReconnectXfer();
}

TEST_P(TestErrorHandling, BothReconnect) {
    excludeEfaTransports();
    testBothReconnect();
}

#ifdef HAVE_UCX_BACKEND
TEST_P(TestErrorHandling, ErrorCallbackMarksEndpointFailedWithoutClosingIt) {
    std::vector<std::string> devices;
    const size_t num_workers = GetParam().numWorkers;
    const bool use_progress_thread = GetParam().progressThreadEnabled;
    nixlUcxContext consumer_context(
        devices, use_progress_thread, num_workers, nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT, 1);
    nixlUcxContext producer_context(
        devices, use_progress_thread, num_workers, nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT, 1);
    nixlUcxWorker consumer(consumer_context, UCP_ERR_HANDLING_MODE_PEER);
    nixlUcxWorker producer(producer_context, UCP_ERR_HANDLING_MODE_PEER);
    std::string producer_address = producer.epAddr();
    auto endpoint = consumer.connect(producer_address.data());
    ASSERT_NE(endpoint, nullptr);

    const ucp_ep_h native_endpoint = endpoint->getEp();
    endpoint->err_cb(native_endpoint, UCS_ERR_CONNECTION_RESET);

    EXPECT_EQ(endpoint->checkTxState(), NIXL_ERR_REMOTE_DISCONNECT);
    EXPECT_EQ(endpoint->getEp(), native_endpoint);
}

// An error in the middle of a transfer would not stop the operations that are already posted
TEST_P(TestErrorHandling, StaleEndpointFinishesStartedTransfer) {
    excludeEfaTransports();
    nixlUcxContext context({}, false, 1, nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT, 1);
    nixlUcxWorker worker(context, UCP_ERR_HANDLING_MODE_PEER);
    nixlUcxWorker peer(context, UCP_ERR_HANDLING_MODE_PEER);
    std::string peer_address = peer.epAddr();
    const auto endpoint = worker.connect(peer_address.data());
    ASSERT_NE(endpoint, nullptr);

    std::string src(1024 * 1024, 's'), dst(src.size(), 'd');
    nixlUcxMem src_mem, dst_mem;
    ASSERT_EQ(0, context.memReg(src.data(), src.size(), src_mem, DRAM_SEG));
    ASSERT_EQ(0, context.memReg(dst.data(), dst.size(), dst_mem, DRAM_SEG));
    const std::string packed_rkey = context.packRkey(dst_mem);
    const ::nixl::ucx::rkey rkey(*endpoint, packed_rkey.data());

    std::vector<size_t> received;
    const auto receive =
        [](void *arg, const void *, size_t, void *, size_t length, const ucp_am_recv_param_t *) {
            static_cast<std::vector<size_t> *>(arg)->push_back(length);
            return UCS_OK;
        };
    peer.regAmCallback(::nixl::ucx::am_cb_op_t::NOTIF_STR, receive, &received);

    struct : nixlBackendReqCallback {
        void
        completed(nixl_status_t status) override {
            statuses.push_back(status);
        }

        std::vector<nixl_status_t> statuses;
    } callback;

    endpoint->markStale();
    EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, endpoint->checkTxState());

    // The send of a small notification completes at once, that of a large one in its callback
    for (const size_t notif_size : {16, 1024 * 1024}) {
        std::fill(dst.begin(), dst.end(), 'd');
        received.clear();
        callback.statuses.clear();
        nixlUcxBackendReqH transfer(&worker);
        transfer.setNotif(std::string(notif_size, 'n'));
        transfer.setCallback(&callback);
        transfer.init({}, *endpoint);

        nixlUcxReq req;
        const auto dst_addr = reinterpret_cast<uint64_t>(dst.data());
        nixl_status_t status =
            endpoint->write(src.data(), src_mem, dst_addr, rkey, src.size(), req);
        ASSERT_EQ(NIXL_SUCCESS, transfer.append(status, req));
        ASSERT_EQ(NIXL_SUCCESS, transfer.flush());

        const auto deadline = std::chrono::steady_clock::now() + wait_timeout;
        do {
            peer.progress();
            status = transfer.status();
        } while (((status == NIXL_IN_PROG) || received.empty()) &&
                 (std::chrono::steady_clock::now() < deadline));
        EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, status);
        EXPECT_EQ(std::vector{NIXL_ERR_REMOTE_DISCONNECT}, callback.statuses);
        EXPECT_EQ(std::vector{notif_size}, received);
        EXPECT_TRUE(src == dst);
        transfer.release();
    }

    context.memDereg(src_mem);
    context.memDereg(dst_mem);
}
#endif

NIXL_INSTANTIATE_TEST(ucx, TestErrorHandling, "UCX", true, 1, 0, "");
NIXL_INSTANTIATE_TEST(ucx_no_pt, TestErrorHandling, "UCX", false, 1, 0, "");
NIXL_INSTANTIATE_TEST(ucx_threadpool, TestErrorHandling, "UCX", true, 2, 1, "");
NIXL_INSTANTIATE_TEST(ucx_threadpool_no_pt, TestErrorHandling, "UCX", false, 2, 1, "");

#ifdef HAVE_UCX_ERR_HANDLING_FAILOVER
NIXL_INSTANTIATE_TEST_UCX_ERR_MODE(ucx_failover,
                                   TestErrorHandling,
                                   "UCX",
                                   true,
                                   1,
                                   0,
                                   nixl::ucx_err_handling_mode_failover);
NIXL_INSTANTIATE_TEST_UCX_ERR_MODE(ucx_failover_no_pt,
                                   TestErrorHandling,
                                   "UCX",
                                   false,
                                   1,
                                   0,
                                   nixl::ucx_err_handling_mode_failover);
NIXL_INSTANTIATE_TEST_UCX_ERR_MODE(ucx_failover_threadpool,
                                   TestErrorHandling,
                                   "UCX",
                                   true,
                                   2,
                                   1,
                                   nixl::ucx_err_handling_mode_failover);
NIXL_INSTANTIATE_TEST_UCX_ERR_MODE(ucx_failover_threadpool_no_pt,
                                   TestErrorHandling,
                                   "UCX",
                                   false,
                                   2,
                                   1,
                                   nixl::ucx_err_handling_mode_failover);
#endif

} // namespace gtest
