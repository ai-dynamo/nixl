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

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>
#include <random>
#include <sstream>

#include "common.h"
#include "nixl.h"
#include "plugin_manager.h"
#include "transfer_request.h"
#include "tracing/trace_context.h"
#include "mocks/gmock_engine.h"

namespace gtest {
namespace agent {
    static constexpr const char *local_agent_name = "LocalAgent";
    static constexpr const char *remote_agent_name = "RemoteAgent";
    static constexpr const char *nonexisting_plugin = "NonExistingPlugin";
    static constexpr const char *untraced_log = "cannot carry trace contexts";

    /* Generates a random number in [0,255] (byte range). */
    unsigned char
    GetRandomByte() {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<unsigned int> distr(0, 255);
        return static_cast<unsigned char>(distr(gen));
    }

    class blob {
    protected:
        static constexpr size_t bufLen = 256;
        static constexpr uint32_t devId = 0;

        std::unique_ptr<char[]> buf_;
        const nixlBlobDesc desc_;
        const char buf_pattern_;

    public:
        blob()
            : buf_(std::make_unique<char[]>(bufLen)),
              desc_(reinterpret_cast<uintptr_t>(buf_.get()), bufLen, devId),
              buf_pattern_(GetRandomByte()) {
            memset(buf_.get(), buf_pattern_, bufLen);
        }

        nixlBlobDesc
        getDesc() const {
            return desc_;
        }
    };

    struct selfXferSetup {
        nixlBackendH *backend = nullptr;
        blob localBlob;
        nixl_reg_dlist_t regDlist{DRAM_SEG};
        nixl_opt_args_t extraParams;
        nixl_xfer_dlist_t xferDlist{DRAM_SEG};
    };

    class agentHelper {
    protected:
        ScopedEnv trace_env_;
        testing::NiceMock<mocks::GMockBackendEngine> gmock_engine_;
        std::unique_ptr<nixlAgent> agent_;
        const std::string name_;

    public:
        agentHelper(const std::string &name,
                    const std::string &trace_backends = "",
                    const std::string &sample_ratio = "0")
            : name_(name) {
            trace_env_.addVar("NIXL_TRACE_BACKENDS", trace_backends);
            trace_env_.addVar("NIXL_TRACE_SAMPLE_RATIO", sample_ratio);
            nixlAgentConfig cfg;
            cfg.useProgThread = true;
            agent_ = std::make_unique<nixlAgent>(name, cfg);
        }

        ~agentHelper() {
            /* We must release nixlAgent first (i.e. explicitly in the destructor), as it calls
               cleanup functions in gmock_engine, which must stay alive during the process. */
            agent_.reset();
        }

        nixlAgent *
        getAgent() const {
            return agent_.get();
        }

        const mocks::GMockBackendEngine &
        getGMockEngine() const {
            return gmock_engine_;
        }

        mocks::GMockBackendEngine &
        getGMockEngine() {
            return gmock_engine_;
        }

        nixl_status_t
        createBackendWithGMock(nixl_b_params_t &params, nixlBackendH *&backend) {
            gmock_engine_.SetToParams(params);
            return agent_->createBackend(GetMockBackendName(), params, backend);
        }

        nixl_status_t
        getAndLoadRemoteMd(nixlAgent *remote_agent, std::string &remote_agent_name_out) {
            std::string remote_metadata;
            EXPECT_EQ(remote_agent->getLocalMD(remote_metadata), NIXL_SUCCESS);
            return agent_->loadRemoteMD(remote_metadata, remote_agent_name_out);
        }

        nixl_status_t
        initAndRegisterMemory(blob &blob,
                              nixl_reg_dlist_t &reg_dlist,
                              nixl_opt_args_t &extra_params,
                              nixlBackendH *backend) {
            reg_dlist.addDesc(blob.getDesc());
            extra_params.backends.push_back(backend);
            return agent_->registerMem(reg_dlist, &extra_params);
        }

        void
        setupSelfXfer(selfXferSetup &setup) {
            nixl_b_params_t params;
            EXPECT_EQ(createBackendWithGMock(params, setup.backend), NIXL_SUCCESS);
            EXPECT_EQ(initAndRegisterMemory(
                          setup.localBlob, setup.regDlist, setup.extraParams, setup.backend),
                      NIXL_SUCCESS);
            setup.xferDlist.addDesc(setup.localBlob.getDesc());
        }

        nixl_status_t
        createSelfXferReq(selfXferSetup &setup,
                          nixlXferReqH *&req,
                          nixl_xfer_op_t op = NIXL_WRITE) {
            return agent_->createXferReq(
                op, setup.xferDlist, setup.xferDlist, name_, req, &setup.extraParams);
        }
    };

    class tracingEnabledAgentFixture : public testing::Test {
    protected:
        static bool nvtxPluginAvailable_;
        std::unique_ptr<agentHelper> agent_helper_;

        static void
        SetUpTestSuite() {
            if (nvtxPluginAvailable_) {
                return;
            }
            const std::string dir = std::string(BUILD_DIR) + "/src/plugins/tracing/nvtx";
            nvtxPluginAvailable_ = std::filesystem::exists(dir);
            if (nvtxPluginAvailable_) {
                nixlPluginManager::getInstance().addPluginDirectory(dir);
            }
        }

        [[nodiscard]] virtual std::string
        sampleRatio() const {
            return "0";
        }

        void
        SetUp() override {
            if (!nvtxPluginAvailable_) {
                GTEST_SKIP() << "NVTX trace plugin (libtrace_backend_nvtx.so) was not built";
            }
            agent_helper_ = std::make_unique<agentHelper>(local_agent_name, "nvtx", sampleRatio());
        }
    };

    bool tracingEnabledAgentFixture::nvtxPluginAvailable_ = false;

    class sampledTracingAgentFixture : public tracingEnabledAgentFixture {
    protected:
        [[nodiscard]] std::string
        sampleRatio() const override {
            return "1";
        }
    };

    TEST_F(tracingEnabledAgentFixture, TracingOnHandsPluginARealTraceSink) {
        nixl_b_params_t params;
        nixlBackendH *backend = nullptr;
        EXPECT_EQ(agent_helper_->createBackendWithGMock(params, backend), NIXL_SUCCESS);
        const auto observed = agent_helper_->getGMockEngine().observedTraceSink();
        ASSERT_TRUE(observed.has_value());
        EXPECT_NE(*observed, nullptr);
    }

    TEST_F(tracingEnabledAgentFixture, TracingOnHandsPluginEachRequestsContext) {
        selfXferSetup setup;
        agent_helper_->setupSelfXfer(setup);
        nixlAgent *agent = agent_helper_->getAgent();
        const auto &engine = agent_helper_->getGMockEngine();

        nixlXferReqH *first = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup, first), NIXL_SUCCESS);
        EXPECT_TRUE(first->traceContext().valid());
        EXPECT_THAT(engine.observedTraceContext(), testing::Optional(first->traceContext()));

        nixlXferReqH *second = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup, second), NIXL_SUCCESS);
        ASSERT_NE(first->traceContext(), second->traceContext());
        EXPECT_THAT(engine.observedTraceContext(), testing::Optional(second->traceContext()));

        for (nixlXferReqH *req : {first, second, first}) {
            EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
            EXPECT_THAT(engine.observedTraceContext(), testing::Optional(req->traceContext()));
        }

        EXPECT_EQ(agent->releaseXferReq(first), NIXL_SUCCESS);
        EXPECT_EQ(agent->releaseXferReq(second), NIXL_SUCCESS);
    }

    TEST_F(tracingEnabledAgentFixture, TracingOnHandsPluginThePreppedRequestsContext) {
        selfXferSetup setup;
        agent_helper_->setupSelfXfer(setup);
        nixlAgent *agent = agent_helper_->getAgent();

        nixlDlistH *local_side = nullptr;
        nixlDlistH *remote_side = nullptr;
        ASSERT_EQ(agent->prepXferDlist(setup.xferDlist, local_side), NIXL_SUCCESS);
        ASSERT_EQ(agent->prepXferDlist(local_agent_name, setup.xferDlist, remote_side),
                  NIXL_SUCCESS);

        const std::vector<int> indices{0};
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(
            agent->makeXferReq(
                NIXL_WRITE, *local_side, indices, *remote_side, indices, req, &setup.extraParams),
            NIXL_SUCCESS);
        EXPECT_TRUE(req->traceContext().valid());
        EXPECT_THAT(agent_helper_->getGMockEngine().observedTraceContext(),
                    testing::Optional(req->traceContext()));

        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
        EXPECT_EQ(agent->releasedDlistH(local_side), NIXL_SUCCESS);
        EXPECT_EQ(agent->releasedDlistH(remote_side), NIXL_SUCCESS);
    }

    TEST_F(tracingEnabledAgentFixture, UnsampledRequestsAreNotReportedUntraced) {
        LogMessageCounter untraced(untraced_log);
        selfXferSetup setup;
        agent_helper_->setupSelfXfer(setup);
        nixlAgent *agent = agent_helper_->getAgent();

        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup, req), NIXL_SUCCESS);
        EXPECT_TRUE(req->traceContext().valid());
        EXPECT_FALSE(req->traceContext().sampled());
        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
        EXPECT_EQ(untraced.count(), 0u);
    }

    TEST_F(sampledTracingAgentFixture, UnsupportedBackendIsReportedOnce) {
        LogMessageCounter untraced(untraced_log);
        selfXferSetup setup;
        agent_helper_->setupSelfXfer(setup);
        nixlAgent *agent = agent_helper_->getAgent();
        const auto &engine = agent_helper_->getGMockEngine();

        for (int i = 0; i < 3; ++i) {
            nixlXferReqH *req = nullptr;
            ASSERT_EQ(agent_helper_->createSelfXferReq(setup, req), NIXL_SUCCESS);
            EXPECT_TRUE(req->traceContext().sampled());
            EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
            EXPECT_THAT(engine.observedTraceContext(), testing::Optional(req->traceContext()));
            EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
        }
        EXPECT_EQ(untraced.count(), 1u);
    }

    TEST_F(sampledTracingAgentFixture, UnsupportedBackendIsReportedOnceForPreppedRequests) {
        LogMessageCounter untraced(untraced_log);
        selfXferSetup setup;
        agent_helper_->setupSelfXfer(setup);
        nixlAgent *agent = agent_helper_->getAgent();

        nixlDlistH *local_side = nullptr;
        nixlDlistH *remote_side = nullptr;
        ASSERT_EQ(agent->prepXferDlist(setup.xferDlist, local_side), NIXL_SUCCESS);
        ASSERT_EQ(agent->prepXferDlist(local_agent_name, setup.xferDlist, remote_side),
                  NIXL_SUCCESS);

        const std::vector<int> indices{0};
        for (int i = 0; i < 2; ++i) {
            nixlXferReqH *req = nullptr;
            ASSERT_EQ(agent->makeXferReq(NIXL_WRITE,
                                         *local_side,
                                         indices,
                                         *remote_side,
                                         indices,
                                         req,
                                         &setup.extraParams),
                      NIXL_SUCCESS);
            EXPECT_TRUE(req->traceContext().sampled());
            EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
        }
        EXPECT_EQ(untraced.count(), 1u);

        EXPECT_EQ(agent->releasedDlistH(local_side), NIXL_SUCCESS);
        EXPECT_EQ(agent->releasedDlistH(remote_side), NIXL_SUCCESS);
    }

    TEST_F(sampledTracingAgentFixture, SupportingBackendSeesTheSampledContextUnchanged) {
        LogMessageCounter untraced(untraced_log);
        const auto &engine = agent_helper_->getGMockEngine();
        ON_CALL(engine, capabilities())
            .WillByDefault(testing::Return(nixl_backend_capability_t::TRACE_CONTEXT |
                                           nixl_backend_capability_t::NOTIF));
        selfXferSetup setup;
        agent_helper_->setupSelfXfer(setup);
        nixlAgent *agent = agent_helper_->getAgent();

        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup, req), NIXL_SUCCESS);
        ASSERT_TRUE(req->traceContext().sampled());
        EXPECT_THAT(engine.observedTraceContext(), testing::Optional(req->traceContext()));
        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        EXPECT_THAT(engine.observedTraceContext(), testing::Optional(req->traceContext()));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
        EXPECT_EQ(untraced.count(), 0u);
    }

    TEST_F(sampledTracingAgentFixture, LocalOnlyBackendIsNotReportedUntraced) {
        LogMessageCounter untraced(untraced_log);
        ON_CALL(agent_helper_->getGMockEngine(), supportsRemote())
            .WillByDefault(testing::Return(false));
        selfXferSetup setup;
        agent_helper_->setupSelfXfer(setup);
        nixlAgent *agent = agent_helper_->getAgent();

        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup, req), NIXL_SUCCESS);
        EXPECT_TRUE(req->traceContext().sampled());
        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
        EXPECT_EQ(untraced.count(), 0u);
    }

    class recorderTracingAgentFixture : public testing::Test {
    protected:
        const std::filesystem::path trace_file_ = std::filesystem::temp_directory_path() /
            ("nixl_agent_trace_" + std::to_string(::getpid()) + ".spans");
        ScopedEnv env_;
        selfXferSetup setup_;
        std::unique_ptr<agentHelper> agent_helper_;

        static void
        SetUpTestSuite() {
            static bool added = false;
            if (!added) {
                nixlPluginManager::getInstance().addPluginDirectory(std::string(BUILD_DIR) +
                                                                    "/test/gtest/mocks");
                added = true;
            }
        }

        [[nodiscard]] virtual std::string
        sampleRatio() const {
            return "0";
        }

        // The capabilities of a backend are fixed at its creation
        virtual void
        setupEngine(const mocks::GMockBackendEngine &engine) const {
            ON_CALL(engine, capabilities())
                .WillByDefault(testing::Return(nixl_backend_capability_t::TRACE_CONTEXT |
                                               nixl_backend_capability_t::NOTIF));
        }

        void
        SetUp() override {
#if !defined(NIXL_TRACE_ENABLED)
            GTEST_SKIP() << "the agent's trace call sites are compiled out";
#endif
            std::filesystem::remove(trace_file_);
            env_.addVar("NIXL_TEST_TRACE_FILE", trace_file_.string());
            agent_helper_ =
                std::make_unique<agentHelper>(local_agent_name, "recorder", sampleRatio());
            setupEngine(agent_helper_->getGMockEngine());
            agent_helper_->setupSelfXfer(setup_);
        }

        void
        TearDown() override {
            agent_helper_.reset();
            std::filesystem::remove(trace_file_);
        }

        [[nodiscard]] std::vector<std::vector<std::string>>
        records(std::string_view name) const {
            std::vector<std::vector<std::string>> records;
            std::ifstream file(trace_file_);
            for (std::string line; std::getline(file, line);) {
                std::istringstream fields(line);
                std::vector<std::string> record{std::istream_iterator<std::string>(fields),
                                                std::istream_iterator<std::string>()};
                if ((record.size() >= 2) && (record[1] == name)) {
                    records.push_back(std::move(record));
                }
            }
            return records;
        }

        [[nodiscard]] std::vector<std::vector<std::string>>
        completionMarks() const {
            return records("nixl::xfer.complete");
        }

        [[nodiscard]] static auto
        correlatedWith(const nixlXferReqH *req) {
            return testing::Contains("correlation=" + std::to_string(req->traceRequestId()));
        }

        [[nodiscard]] static auto
        identifies(const nixlXferReqH *req) {
            return testing::Contains("nixl.xfer_request_id=" +
                                     std::to_string(req->traceRequestId()));
        }

        [[nodiscard]] static auto
        withStatus(nixl_status_t status) {
            return testing::Contains("nixl.status=" + std::to_string(status));
        }

        [[nodiscard]] static auto
        postedAs(const nixlXferReqH *req, int execution) {
            return testing::AllOf(
                identifies(req),
                correlatedWith(req),
                testing::Contains("nixl.xfer_execution=" + std::to_string(execution)));
        }

        [[nodiscard]] nixl_xfer_trace_info_t
        traceInfo(const nixlXferReqH *req) const {
            nixl_xfer_trace_info_t info{};
            EXPECT_EQ(agent_helper_->getAgent()->getXferTraceInfo(req, info), NIXL_SUCCESS);
            return info;
        }

        [[nodiscard]] static auto
        carriesTraceInfo(const nixl_xfer_trace_info_t &info, std::string_view context_key) {
            return testing::AllOf(
                testing::Contains("correlation=" + std::to_string(info.requestId)),
                testing::Contains("nixl.xfer_execution=" + std::to_string(info.execution)),
                testing::Contains(std::string(context_key) + info.traceparent));
        }

        [[nodiscard]] std::vector<std::pair<std::uint64_t, std::uint64_t>>
        handedToPlugin() const {
            return agent_helper_->getGMockEngine().observedTraceRequests();
        }

        [[nodiscard]] static auto
        handed(const nixlXferReqH *req, std::uint64_t execution) {
            return testing::Pair(req->traceRequestId(), execution);
        }

        [[nodiscard]] static auto
        carries(const nixl::trace::TraceContext &context) {
            return testing::Contains("context=" + nixl::trace::formatTraceparent(context));
        }

        [[nodiscard]] static auto
        isSpanOf(const nixlXferReqH *req, const nixl::trace::TraceContext &context) {
            return testing::AllOf(
                correlatedWith(req),
                testing::Contains("span=" + nixl::trace::formatTraceparent(context)),
                testing::Not(testing::Contains(testing::StartsWith("context="))));
        }

        [[nodiscard]] static nixl::trace::TraceContext
        contextOf(const std::vector<std::string> &record, std::string_view key) {
            for (const auto &field : record) {
                if (field.starts_with(key)) {
                    return nixl::trace::parseTraceparent(field.substr(key.size()))
                        .value_or(nixl::trace::TraceContext{});
                }
            }
            return {};
        }
    };

    TEST_F(recorderTracingAgentFixture, PostCompletedAtOnceIsMarkedOnce) {
        nixlAgent *agent = agent_helper_->getAgent();
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);

        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        EXPECT_THAT(completionMarks(), testing::ElementsAre(correlatedWith(req)));
        EXPECT_EQ(agent->getXferStatus(req), NIXL_SUCCESS);
        EXPECT_EQ(completionMarks().size(), 1u);
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, PostCompletedLaterIsMarkedByTheStatusCheck) {
        nixlAgent *agent = agent_helper_->getAgent();
        EXPECT_CALL(agent_helper_->getGMockEngine(), postXfer)
            .WillOnce(testing::Return(NIXL_IN_PROG));
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);

        EXPECT_EQ(agent->postXferReq(req), NIXL_IN_PROG);
        EXPECT_TRUE(completionMarks().empty());
        EXPECT_EQ(agent->getXferStatus(req), NIXL_SUCCESS);
        EXPECT_THAT(completionMarks(), testing::ElementsAre(correlatedWith(req)));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, PostCompletedLaterIsMarkedByTheRepostCheck) {
        nixlAgent *agent = agent_helper_->getAgent();
        const auto &engine = agent_helper_->getGMockEngine();
        EXPECT_CALL(engine, postXfer)
            .WillOnce(testing::Return(NIXL_IN_PROG))
            .WillOnce(testing::Return(NIXL_SUCCESS));
        EXPECT_CALL(engine, checkXfer)
            .WillOnce(testing::Return(NIXL_IN_PROG))
            .WillOnce(testing::Return(NIXL_SUCCESS));
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);

        EXPECT_EQ(agent->postXferReq(req), NIXL_IN_PROG);
        EXPECT_EQ(agent->postXferReq(req), NIXL_ERR_REPOST_ACTIVE);
        EXPECT_TRUE(completionMarks().empty());
        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        EXPECT_THAT(completionMarks(),
                    testing::ElementsAre(correlatedWith(req), correlatedWith(req)));
        EXPECT_THAT(completionMarks(), testing::ElementsAre(postedAs(req, 1), postedAs(req, 2)));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, PostCompletedLaterIsMarkedByRelease) {
        nixlAgent *agent = agent_helper_->getAgent();
        const auto &engine = agent_helper_->getGMockEngine();
        EXPECT_CALL(engine, postXfer).Times(2).WillRepeatedly(testing::Return(NIXL_IN_PROG));
        EXPECT_CALL(engine, checkXfer)
            .WillOnce(testing::Return(NIXL_SUCCESS))
            .WillOnce(testing::Return(NIXL_IN_PROG))
            .WillOnce(testing::Return(NIXL_SUCCESS));
        nixlXferReqH *completed = nullptr;
        nixlXferReqH *pending = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, completed), NIXL_SUCCESS);
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, pending), NIXL_SUCCESS);
        const auto completed_mark = correlatedWith(completed);
        const auto completed_post = postedAs(completed, 1);

        EXPECT_EQ(agent->postXferReq(completed), NIXL_IN_PROG);
        EXPECT_EQ(agent->postXferReq(pending), NIXL_IN_PROG);
        EXPECT_EQ(agent->releaseXferReq(completed), NIXL_SUCCESS);
        ASSERT_EQ(agent->releaseXferReq(pending), NIXL_ERR_REPOST_ACTIVE);
        EXPECT_THAT(completionMarks(), testing::ElementsAre(completed_mark));
        EXPECT_THAT(completionMarks(), testing::ElementsAre(completed_post));
        EXPECT_EQ(agent->getXferStatus(pending), NIXL_SUCCESS);
        EXPECT_EQ(agent->releaseXferReq(pending), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, EveryPostCompletedAtOnceIsMarked) {
        nixlAgent *agent = agent_helper_->getAgent();
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);

        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        EXPECT_THAT(completionMarks(),
                    testing::ElementsAre(correlatedWith(req), correlatedWith(req)));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, FailedPostIsNotMarked) {
        nixlAgent *agent = agent_helper_->getAgent();
        EXPECT_CALL(agent_helper_->getGMockEngine(), postXfer)
            .WillOnce(testing::Return(NIXL_ERR_BACKEND));
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);

        EXPECT_EQ(agent->postXferReq(req), NIXL_ERR_BACKEND);
        EXPECT_EQ(agent->getXferStatus(req), NIXL_ERR_BACKEND);
        EXPECT_TRUE(completionMarks().empty());
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, RequestIdIsOnCreationPostAndCompletion) {
        nixlAgent *agent = agent_helper_->getAgent();
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);
        EXPECT_NE(req->traceRequestId(), 0u);

        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        EXPECT_THAT(records("nixl::createXferReq"), testing::ElementsAre(identifies(req)));
        EXPECT_THAT(records("nixl::postXferReq.write"), testing::ElementsAre(postedAs(req, 1)));
        EXPECT_THAT(completionMarks(), testing::ElementsAre(postedAs(req, 1)));
        EXPECT_THAT(handedToPlugin(), testing::ElementsAre(handed(req, 0), handed(req, 1)));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, RepostTakesTheNextExecution) {
        nixlAgent *agent = agent_helper_->getAgent();
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);

        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        EXPECT_EQ(req->traceExecution(), 2u);
        EXPECT_THAT(records("nixl::postXferReq.write"),
                    testing::ElementsAre(postedAs(req, 1), postedAs(req, 2)));
        EXPECT_THAT(completionMarks(), testing::ElementsAre(postedAs(req, 1), postedAs(req, 2)));
        EXPECT_THAT(handedToPlugin(),
                    testing::ElementsAre(handed(req, 0), handed(req, 1), handed(req, 2)));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, RejectedRepostTakesNoExecution) {
        nixlAgent *agent = agent_helper_->getAgent();
        const auto &engine = agent_helper_->getGMockEngine();
        EXPECT_CALL(engine, postXfer)
            .WillOnce(testing::Return(NIXL_IN_PROG))
            .WillOnce(testing::Return(NIXL_SUCCESS));
        EXPECT_CALL(engine, checkXfer)
            .WillOnce(testing::Return(NIXL_IN_PROG))
            .WillOnce(testing::Return(NIXL_SUCCESS));
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);

        EXPECT_EQ(agent->postXferReq(req), NIXL_IN_PROG);
        EXPECT_EQ(agent->postXferReq(req), NIXL_ERR_REPOST_ACTIVE);
        EXPECT_EQ(agent->getXferStatus(req), NIXL_SUCCESS);
        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        const auto rejected = testing::AllOf(
            identifies(req),
            testing::Not(testing::Contains(testing::StartsWith("nixl.xfer_execution="))));
        EXPECT_THAT(records("nixl::postXferReq.write"),
                    testing::ElementsAre(postedAs(req, 1), rejected, postedAs(req, 2)));
        EXPECT_THAT(completionMarks(), testing::ElementsAre(postedAs(req, 1), postedAs(req, 2)));
        EXPECT_THAT(handedToPlugin(),
                    testing::ElementsAre(handed(req, 0), handed(req, 1), handed(req, 2)));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, FailedPostTakesAnExecution) {
        nixlAgent *agent = agent_helper_->getAgent();
        EXPECT_CALL(agent_helper_->getGMockEngine(), postXfer)
            .WillOnce(testing::Return(NIXL_ERR_BACKEND))
            .WillOnce(testing::Return(NIXL_SUCCESS));
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);

        EXPECT_EQ(agent->postXferReq(req), NIXL_ERR_BACKEND);
        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        EXPECT_THAT(records("nixl::postXferReq.write"),
                    testing::ElementsAre(postedAs(req, 1), postedAs(req, 2)));
        EXPECT_THAT(completionMarks(), testing::ElementsAre(postedAs(req, 2)));
        EXPECT_THAT(handedToPlugin(),
                    testing::ElementsAre(handed(req, 0), handed(req, 1), handed(req, 2)));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, PostSpanCarriesItsStatus) {
        nixlAgent *agent = agent_helper_->getAgent();
        const auto &engine = agent_helper_->getGMockEngine();
        EXPECT_CALL(engine, postXfer)
            .WillOnce(testing::Return(NIXL_SUCCESS))
            .WillOnce(testing::Return(NIXL_IN_PROG))
            .WillOnce(testing::Return(NIXL_ERR_BACKEND));
        EXPECT_CALL(engine, checkXfer)
            .WillOnce(testing::Return(NIXL_IN_PROG))
            .WillOnce(testing::Return(NIXL_SUCCESS));
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);

        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        EXPECT_EQ(agent->postXferReq(req), NIXL_IN_PROG);
        EXPECT_EQ(agent->postXferReq(req), NIXL_ERR_REPOST_ACTIVE);
        EXPECT_EQ(agent->postXferReq(req), NIXL_ERR_BACKEND);
        EXPECT_THAT(records("nixl::postXferReq.write"),
                    testing::ElementsAre(withStatus(NIXL_SUCCESS),
                                         withStatus(NIXL_IN_PROG),
                                         withStatus(NIXL_ERR_REPOST_ACTIVE),
                                         withStatus(NIXL_ERR_BACKEND)));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, ImmediateFailureIsRecordedOnce) {
        nixlAgent *agent = agent_helper_->getAgent();
        EXPECT_CALL(agent_helper_->getGMockEngine(), postXfer)
            .WillOnce(testing::Return(NIXL_ERR_BACKEND));
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);
        const auto failure = testing::AllOf(postedAs(req, 1), withStatus(NIXL_ERR_BACKEND));

        EXPECT_EQ(agent->postXferReq(req), NIXL_ERR_BACKEND);
        EXPECT_THAT(records("nixl::xfer.error"), testing::ElementsAre(failure));
        EXPECT_EQ(agent->getXferStatus(req), NIXL_ERR_BACKEND);
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
        EXPECT_THAT(records("nixl::xfer.error"), testing::ElementsAre(failure));
    }

    TEST_F(recorderTracingAgentFixture, FailureSeenByTheStatusCheckIsRecordedOnce) {
        nixlAgent *agent = agent_helper_->getAgent();
        const auto &engine = agent_helper_->getGMockEngine();
        EXPECT_CALL(engine, postXfer).WillOnce(testing::Return(NIXL_IN_PROG));
        EXPECT_CALL(engine, checkXfer).WillOnce(testing::Return(NIXL_ERR_BACKEND));
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);

        EXPECT_EQ(agent->postXferReq(req), NIXL_IN_PROG);
        EXPECT_TRUE(records("nixl::xfer.error").empty());
        EXPECT_EQ(agent->getXferStatus(req), NIXL_ERR_BACKEND);
        EXPECT_EQ(agent->getXferStatus(req), NIXL_ERR_BACKEND);
        EXPECT_THAT(
            records("nixl::xfer.error"),
            testing::ElementsAre(testing::AllOf(postedAs(req, 1), withStatus(NIXL_ERR_BACKEND))));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, RemoteDisconnectIsRecorded) {
        nixlAgent *agent = agent_helper_->getAgent();
        const auto &engine = agent_helper_->getGMockEngine();
        EXPECT_CALL(engine, postXfer).WillOnce(testing::Return(NIXL_IN_PROG));
        EXPECT_CALL(engine, checkXfer).WillOnce(testing::Return(NIXL_ERR_REMOTE_DISCONNECT));
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);

        EXPECT_EQ(agent->postXferReq(req), NIXL_IN_PROG);
        EXPECT_EQ(agent->getXferStatus(req), NIXL_ERR_REMOTE_DISCONNECT);
        EXPECT_THAT(records("nixl::xfer.error"),
                    testing::ElementsAre(
                        testing::AllOf(postedAs(req, 1), withStatus(NIXL_ERR_REMOTE_DISCONNECT))));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, FailureSeenByARepostIsTheEarlierPosts) {
        nixlAgent *agent = agent_helper_->getAgent();
        const auto &engine = agent_helper_->getGMockEngine();
        EXPECT_CALL(engine, postXfer)
            .WillOnce(testing::Return(NIXL_IN_PROG))
            .WillOnce(testing::Return(NIXL_SUCCESS));
        EXPECT_CALL(engine, checkXfer).WillOnce(testing::Return(NIXL_ERR_BACKEND));
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);

        EXPECT_EQ(agent->postXferReq(req), NIXL_IN_PROG);
        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        EXPECT_THAT(
            records("nixl::xfer.error"),
            testing::ElementsAre(testing::AllOf(postedAs(req, 1), withStatus(NIXL_ERR_BACKEND))));
        EXPECT_THAT(records("nixl::postXferReq.write"),
                    testing::ElementsAre(postedAs(req, 1), postedAs(req, 2)));
        EXPECT_THAT(completionMarks(), testing::ElementsAre(postedAs(req, 2)));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, FailureSeenByReleaseIsRecorded) {
        nixlAgent *agent = agent_helper_->getAgent();
        const auto &engine = agent_helper_->getGMockEngine();
        EXPECT_CALL(engine, postXfer).WillOnce(testing::Return(NIXL_IN_PROG));
        EXPECT_CALL(engine, checkXfer).WillOnce(testing::Return(NIXL_ERR_BACKEND));
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);
        const auto failure = testing::AllOf(postedAs(req, 1), withStatus(NIXL_ERR_BACKEND));
        const auto release = testing::AllOf(postedAs(req, 1), withStatus(NIXL_SUCCESS));

        EXPECT_EQ(agent->postXferReq(req), NIXL_IN_PROG);
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
        EXPECT_THAT(records("nixl::xfer.error"), testing::ElementsAre(failure));
        EXPECT_THAT(records("nixl::releaseXferReq"), testing::ElementsAre(release));
    }

    TEST_F(recorderTracingAgentFixture, RefusedReleaseAndItsRetryAreTwoRecords) {
        nixlAgent *agent = agent_helper_->getAgent();
        const auto &engine = agent_helper_->getGMockEngine();
        EXPECT_CALL(engine, postXfer).WillOnce(testing::Return(NIXL_IN_PROG));
        EXPECT_CALL(engine, checkXfer)
            .WillOnce(testing::Return(NIXL_IN_PROG))
            .WillOnce(testing::Return(NIXL_SUCCESS));
        EXPECT_CALL(engine, releaseReqH).Times(0);
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);
        const auto refused = testing::AllOf(postedAs(req, 1), withStatus(NIXL_ERR_REPOST_ACTIVE));
        const auto released = testing::AllOf(postedAs(req, 1), withStatus(NIXL_SUCCESS));
        const auto completion = postedAs(req, 1);

        EXPECT_EQ(agent->postXferReq(req), NIXL_IN_PROG);
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_ERR_REPOST_ACTIVE);
        EXPECT_EQ(agent->getXferStatus(req), NIXL_SUCCESS);
        testing::Mock::VerifyAndClearExpectations(const_cast<mocks::GMockBackendEngine *>(&engine));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
        EXPECT_THAT(records("nixl::releaseXferReq"), testing::ElementsAre(refused, released));
        EXPECT_THAT(completionMarks(), testing::ElementsAre(completion));
        EXPECT_TRUE(records("nixl::xfer.error").empty());
    }

    TEST_F(recorderTracingAgentFixture, CompletionSeenByReleaseStaysSeparate) {
        nixlAgent *agent = agent_helper_->getAgent();
        const auto &engine = agent_helper_->getGMockEngine();
        EXPECT_CALL(engine, postXfer).WillOnce(testing::Return(NIXL_IN_PROG));
        EXPECT_CALL(engine, checkXfer).WillOnce(testing::Return(NIXL_SUCCESS));
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);
        const auto completion = postedAs(req, 1);
        const auto release = testing::AllOf(postedAs(req, 1), withStatus(NIXL_SUCCESS));

        EXPECT_EQ(agent->postXferReq(req), NIXL_IN_PROG);
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
        EXPECT_THAT(completionMarks(), testing::ElementsAre(completion));
        EXPECT_THAT(records("nixl::releaseXferReq"), testing::ElementsAre(release));
        EXPECT_TRUE(records("nixl::xfer.error").empty());
    }

    TEST_F(recorderTracingAgentFixture, RequestsHaveDistinctIds) {
        nixlAgent *agent = agent_helper_->getAgent();
        nixlXferReqH *first = nullptr;
        nixlXferReqH *second = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, first), NIXL_SUCCESS);
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, second), NIXL_SUCCESS);
        EXPECT_NE(first->traceRequestId(), 0u);
        EXPECT_NE(second->traceRequestId(), 0u);
        EXPECT_NE(first->traceRequestId(), second->traceRequestId());

        EXPECT_EQ(agent->postXferReq(second), NIXL_SUCCESS);
        EXPECT_EQ(agent->postXferReq(first), NIXL_SUCCESS);
        EXPECT_THAT(records("nixl::createXferReq"),
                    testing::ElementsAre(identifies(first), identifies(second)));
        EXPECT_THAT(records("nixl::postXferReq.write"),
                    testing::ElementsAre(postedAs(second, 1), postedAs(first, 1)));
        EXPECT_EQ(agent->releaseXferReq(first), NIXL_SUCCESS);
        EXPECT_EQ(agent->releaseXferReq(second), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, PreppedRequestHasAnId) {
        nixlAgent *agent = agent_helper_->getAgent();
        nixlDlistH *local_side = nullptr;
        nixlDlistH *remote_side = nullptr;
        ASSERT_EQ(agent->prepXferDlist(setup_.xferDlist, local_side), NIXL_SUCCESS);
        ASSERT_EQ(agent->prepXferDlist(local_agent_name, setup_.xferDlist, remote_side),
                  NIXL_SUCCESS);

        const std::vector<int> indices{0};
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(
            agent->makeXferReq(
                NIXL_WRITE, *local_side, indices, *remote_side, indices, req, &setup_.extraParams),
            NIXL_SUCCESS);
        EXPECT_NE(req->traceRequestId(), 0u);
        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        EXPECT_THAT(records("nixl::makeXferReq"), testing::ElementsAre(identifies(req)));
        EXPECT_THAT(records("nixl::postXferReq.write"), testing::ElementsAre(postedAs(req, 1)));
        EXPECT_THAT(handedToPlugin(), testing::ElementsAre(handed(req, 0), handed(req, 1)));

        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
        EXPECT_EQ(agent->releasedDlistH(local_side), NIXL_SUCCESS);
        EXPECT_EQ(agent->releasedDlistH(remote_side), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, UnsampledPostsKeepTheRequestsContext) {
        nixlAgent *agent = agent_helper_->getAgent();
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);
        ASSERT_FALSE(req->traceContext().sampled());
        const auto request_context = carries(req->traceContext());

        for (int i = 0; i < 2; ++i) {
            EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
            EXPECT_EQ(req->tracePostContext(), req->traceContext());
        }
        EXPECT_THAT(records("nixl::postXferReq.write"),
                    testing::ElementsAre(request_context, request_context));
        EXPECT_THAT(completionMarks(), testing::ElementsAre(request_context, request_context));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, TraceInfoBeforeAnyPostNamesTheRequest) {
        nixlAgent *agent = agent_helper_->getAgent();
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);

        const auto info = traceInfo(req);
        EXPECT_THAT(records("nixl::createXferReq"),
                    testing::ElementsAre(testing::Contains("nixl.xfer_request_id=" +
                                                           std::to_string(info.requestId))));
        EXPECT_EQ(info.execution, 0u);
        EXPECT_EQ(info.traceparent, nixl::trace::formatTraceparent(req->traceContext()));
        EXPECT_THAT(info.traceparent, testing::EndsWith("-02"));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, TraceInfoFollowsEachAcceptedPost) {
        nixlAgent *agent = agent_helper_->getAgent();
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);

        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        const auto first = traceInfo(req);
        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        const auto second = traceInfo(req);
        EXPECT_EQ(first.execution, 1u);
        EXPECT_EQ(second.execution, 2u);
        EXPECT_THAT(records("nixl::postXferReq.write"),
                    testing::ElementsAre(carriesTraceInfo(first, "context="),
                                         carriesTraceInfo(second, "context=")));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, TraceInfoIsUnchangedByARefusedRepost) {
        nixlAgent *agent = agent_helper_->getAgent();
        const auto &engine = agent_helper_->getGMockEngine();
        EXPECT_CALL(engine, postXfer).WillOnce(testing::Return(NIXL_IN_PROG));
        EXPECT_CALL(engine, checkXfer)
            .WillOnce(testing::Return(NIXL_IN_PROG))
            .WillOnce(testing::Return(NIXL_SUCCESS));
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);

        EXPECT_EQ(agent->postXferReq(req), NIXL_IN_PROG);
        const auto posted = traceInfo(req);
        EXPECT_EQ(agent->postXferReq(req), NIXL_ERR_REPOST_ACTIVE);
        EXPECT_THAT(traceInfo(req),
                    testing::FieldsAre(posted.requestId, posted.execution, posted.traceparent));
        EXPECT_THAT(records("nixl::postXferReq.write"),
                    testing::ElementsAre(carriesTraceInfo(posted, "context="), testing::_));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, TraceInfoCountsAPostTheBackendFails) {
        nixlAgent *agent = agent_helper_->getAgent();
        EXPECT_CALL(agent_helper_->getGMockEngine(), postXfer)
            .WillOnce(testing::Return(NIXL_ERR_BACKEND));
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);

        EXPECT_EQ(agent->postXferReq(req), NIXL_ERR_BACKEND);
        const auto info = traceInfo(req);
        EXPECT_EQ(info.execution, 1u);
        EXPECT_THAT(records("nixl::postXferReq.write"),
                    testing::ElementsAre(carriesTraceInfo(info, "context=")));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(recorderTracingAgentFixture, TraceInfoNamesAPreppedRequest) {
        nixlAgent *agent = agent_helper_->getAgent();
        nixlDlistH *local_side = nullptr;
        nixlDlistH *remote_side = nullptr;
        ASSERT_EQ(agent->prepXferDlist(setup_.xferDlist, local_side), NIXL_SUCCESS);
        ASSERT_EQ(agent->prepXferDlist(local_agent_name, setup_.xferDlist, remote_side),
                  NIXL_SUCCESS);

        const std::vector<int> indices{0};
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(
            agent->makeXferReq(
                NIXL_WRITE, *local_side, indices, *remote_side, indices, req, &setup_.extraParams),
            NIXL_SUCCESS);
        const auto prepped = traceInfo(req);
        EXPECT_THAT(records("nixl::makeXferReq"),
                    testing::ElementsAre(testing::Contains("nixl.xfer_request_id=" +
                                                           std::to_string(prepped.requestId))));
        EXPECT_EQ(prepped.execution, 0u);
        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        const auto posted = traceInfo(req);
        EXPECT_EQ(posted.requestId, prepped.requestId);
        EXPECT_EQ(posted.execution, 1u);
        EXPECT_THAT(records("nixl::postXferReq.write"),
                    testing::ElementsAre(carriesTraceInfo(posted, "context=")));

        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
        EXPECT_EQ(agent->releasedDlistH(local_side), NIXL_SUCCESS);
        EXPECT_EQ(agent->releasedDlistH(remote_side), NIXL_SUCCESS);
    }

    class sampledRecorderTracingAgentFixture : public recorderTracingAgentFixture {
    protected:
        [[nodiscard]] std::string
        sampleRatio() const override {
            return "1";
        }
    };

    // A local backend without notifications: a remote backend must support them
    class noNotifRecorderTracingAgentFixture : public sampledRecorderTracingAgentFixture {
    protected:
        void
        setupEngine(const mocks::GMockBackendEngine &engine) const override {
            ON_CALL(engine, capabilities())
                .WillByDefault(testing::Return(nixl_backend_capability_t::TRACE_CONTEXT));
            ON_CALL(engine, supportsRemote()).WillByDefault(testing::Return(false));
        }
    };

    TEST_F(sampledRecorderTracingAgentFixture, EachPostCarriesItsOwnContext) {
        nixlAgent *agent = agent_helper_->getAgent();
        const auto &engine = agent_helper_->getGMockEngine();
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);
        ASSERT_TRUE(req->traceContext().sampled());

        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        const auto first = req->tracePostContext();
        EXPECT_THAT(engine.observedTraceContext(), testing::Optional(first));
        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        const auto second = req->tracePostContext();
        EXPECT_THAT(engine.observedTraceContext(), testing::Optional(second));

        EXPECT_EQ(first, req->traceContext());
        EXPECT_EQ(second.traceId, first.traceId);
        EXPECT_EQ(second.flags, first.flags);
        EXPECT_NE(second.spanId, first.spanId);
        EXPECT_THAT(records("nixl::postXferReq.write"),
                    testing::ElementsAre(isSpanOf(req, first), isSpanOf(req, second)));
        EXPECT_THAT(completionMarks(), testing::ElementsAre(carries(first), carries(second)));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(sampledRecorderTracingAgentFixture, RejectedAndRepostedCallsGetTheirOwnSpanIds) {
        nixlAgent *agent = agent_helper_->getAgent();
        const auto &engine = agent_helper_->getGMockEngine();
        EXPECT_CALL(engine, postXfer)
            .WillOnce(testing::Return(NIXL_IN_PROG))
            .WillOnce(testing::Return(NIXL_SUCCESS));
        EXPECT_CALL(engine, checkXfer)
            .WillOnce(testing::Return(NIXL_IN_PROG))
            .WillOnce(testing::Return(NIXL_SUCCESS));
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);

        EXPECT_EQ(agent->postXferReq(req), NIXL_IN_PROG);
        const auto first = req->tracePostContext();
        const auto posted = traceInfo(req);
        EXPECT_EQ(agent->postXferReq(req), NIXL_ERR_REPOST_ACTIVE);
        EXPECT_EQ(req->tracePostContext(), first);
        EXPECT_THAT(traceInfo(req),
                    testing::FieldsAre(posted.requestId, posted.execution, posted.traceparent));
        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        const auto last = req->tracePostContext();
        EXPECT_THAT(engine.observedTraceContext(), testing::Optional(last));

        const auto calls = records("nixl::postXferReq.write");
        ASSERT_EQ(calls.size(), 3u);
        const auto rejected = contextOf(calls[1], "span=");
        EXPECT_THAT(calls[0], isSpanOf(req, first));
        EXPECT_THAT(calls[0], carriesTraceInfo(posted, "span="));
        EXPECT_THAT(calls[1], isSpanOf(req, rejected));
        EXPECT_THAT(calls[2], isSpanOf(req, last));
        EXPECT_EQ(rejected.traceId, first.traceId);
        EXPECT_NE(rejected.spanId, first.spanId);
        EXPECT_NE(last.spanId, rejected.spanId);
        EXPECT_NE(last.spanId, first.spanId);
        EXPECT_THAT(completionMarks(), testing::ElementsAre(carries(first), carries(last)));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(noNotifRecorderTracingAgentFixture, RejectedFirstCallUsesTheRequestsSpanId) {
        nixlAgent *agent = agent_helper_->getAgent();
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);

        nixl_opt_args_t with_notif;
        with_notif.notif = "notification";
        EXPECT_EQ(agent->postXferReq(req, &with_notif), NIXL_ERR_BACKEND);
        nixl_opt_args_t without_notif;
        EXPECT_EQ(agent->postXferReq(req, &without_notif), NIXL_SUCCESS);

        const auto &request = req->traceContext();
        const auto &post = req->tracePostContext();
        EXPECT_EQ(post.traceId, request.traceId);
        EXPECT_NE(post.spanId, request.spanId);
        EXPECT_THAT(records("nixl::postXferReq.write"),
                    testing::ElementsAre(isSpanOf(req, request), isSpanOf(req, post)));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(sampledRecorderTracingAgentFixture, FailureAndReleaseNameTheLatestPost) {
        nixlAgent *agent = agent_helper_->getAgent();
        const auto &engine = agent_helper_->getGMockEngine();
        EXPECT_CALL(engine, postXfer)
            .WillOnce(testing::Return(NIXL_SUCCESS))
            .WillOnce(testing::Return(NIXL_IN_PROG));
        EXPECT_CALL(engine, checkXfer).WillOnce(testing::Return(NIXL_ERR_BACKEND));
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);

        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        EXPECT_EQ(agent->postXferReq(req), NIXL_IN_PROG);
        EXPECT_EQ(agent->getXferStatus(req), NIXL_ERR_BACKEND);
        EXPECT_NE(req->tracePostContext().spanId, req->traceContext().spanId);
        const auto latest = testing::AllOf(postedAs(req, 2), carries(req->tracePostContext()));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
        EXPECT_THAT(records("nixl::xfer.error"), testing::ElementsAre(latest));
        EXPECT_THAT(records("nixl::releaseXferReq"), testing::ElementsAre(latest));
    }

    TEST_F(sampledRecorderTracingAgentFixture, ReadPostIsTheSpanItsContextIdentifies) {
        nixlAgent *agent = agent_helper_->getAgent();
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req, NIXL_READ), NIXL_SUCCESS);
        ASSERT_TRUE(req->traceContext().sampled());

        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        const auto &post = req->tracePostContext();
        EXPECT_THAT(records("nixl::postXferReq.read"), testing::ElementsAre(isSpanOf(req, post)));
        EXPECT_TRUE(records("nixl::postXferReq.write").empty());
        EXPECT_THAT(completionMarks(), testing::ElementsAre(carries(post)));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(sampledRecorderTracingAgentFixture, TraceInfoNamesTheLatestPostsSpan) {
        nixlAgent *agent = agent_helper_->getAgent();
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);
        const auto created = traceInfo(req);
        EXPECT_EQ(created.traceparent, nixl::trace::formatTraceparent(req->traceContext()));
        EXPECT_THAT(created.traceparent, testing::EndsWith("-03"));

        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        const auto first = traceInfo(req);
        EXPECT_EQ(agent->postXferReq(req), NIXL_SUCCESS);
        const auto second = traceInfo(req);
        EXPECT_NE(second.traceparent, first.traceparent);
        EXPECT_THAT(records("nixl::postXferReq.write"),
                    testing::ElementsAre(carriesTraceInfo(first, "span="),
                                         carriesTraceInfo(second, "span=")));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(noNotifRecorderTracingAgentFixture, TraceInfoAfterARefusedFirstCall) {
        nixlAgent *agent = agent_helper_->getAgent();
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup_, req), NIXL_SUCCESS);

        nixl_opt_args_t with_notif;
        with_notif.notif = "notification";
        EXPECT_EQ(agent->postXferReq(req, &with_notif), NIXL_ERR_BACKEND);
        const auto refused = traceInfo(req);
        EXPECT_EQ(refused.execution, 0u);
        EXPECT_EQ(refused.traceparent, nixl::trace::formatTraceparent(req->traceContext()));
        nixl_opt_args_t without_notif;
        EXPECT_EQ(agent->postXferReq(req, &without_notif), NIXL_SUCCESS);
        const auto posted = traceInfo(req);
        EXPECT_EQ(posted.execution, 1u);
        EXPECT_NE(posted.traceparent, refused.traceparent);
        EXPECT_THAT(records("nixl::postXferReq.write"),
                    testing::ElementsAre(testing::Contains("span=" + refused.traceparent),
                                         carriesTraceInfo(posted, "span=")));
        EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
    }

    class singleAgentSessionFixture : public testing::Test {
    protected:
        std::unique_ptr<agentHelper> agent_helper_;
        nixlAgent *agent_;

        void
        SetUp() override {
            agent_helper_ = std::make_unique<agentHelper>(local_agent_name);
            agent_ = agent_helper_->getAgent();
        }
    };

    TEST_F(singleAgentSessionFixture, BackendCapabilitiesCombineFlagsAndSupportQueries) {
        // The mock reports REMOTE and LOCAL through its supportsRemote() and supportsLocal()
        // overrides, and NOTIF and TRACE_CONTEXT through the flags passed to the base engine.
        ON_CALL(agent_helper_->getGMockEngine(), capabilities())
            .WillByDefault(testing::Return(nixl_backend_capability_t::NOTIF |
                                           nixl_backend_capability_t::TRACE_CONTEXT));
        nixl_b_params_t params;
        nixlBackendH *backend = nullptr;
        ASSERT_EQ(agent_helper_->createBackendWithGMock(params, backend), NIXL_SUCCESS);

        EXPECT_EQ(agent_->getBackendCapabilities(backend),
                  nixl_backend_capability_t::REMOTE | nixl_backend_capability_t::LOCAL |
                      nixl_backend_capability_t::NOTIF | nixl_backend_capability_t::TRACE_CONTEXT);
    }

    TEST_F(singleAgentSessionFixture, BackendCapabilitiesFollowSupportOverrides) {
        auto &engine = agent_helper_->getGMockEngine();
        // The overrides win over flags passed to the base engine: REMOTE is dropped, and
        // LOCAL is added although the flags lack it.
        ON_CALL(engine, capabilities())
            .WillByDefault(testing::Return(nixl_backend_capability_t::REMOTE |
                                           nixl_backend_capability_t::NOTIF));
        ON_CALL(engine, supportsRemote()).WillByDefault(testing::Return(false));
        nixl_b_params_t params;
        nixlBackendH *backend = nullptr;
        ASSERT_EQ(agent_helper_->createBackendWithGMock(params, backend), NIXL_SUCCESS);

        EXPECT_EQ(agent_->getBackendCapabilities(backend),
                  nixl_backend_capability_t::LOCAL | nixl_backend_capability_t::NOTIF);
    }

    TEST_F(singleAgentSessionFixture, BackendCapabilitiesNoneWithoutBackend) {
        EXPECT_EQ(agent_->getBackendCapabilities(nullptr), nixl_backend_capability_t::NONE);
    }

    TEST(backendCapabilityStr, NamesSingleFlags) {
        using nixlEnumStrings::backendCapabilityStr;
        EXPECT_EQ(backendCapabilityStr(nixl_backend_capability_t::NONE), "NONE");
        EXPECT_EQ(backendCapabilityStr(nixl_backend_capability_t::REMOTE), "REMOTE");
        EXPECT_EQ(backendCapabilityStr(nixl_backend_capability_t::LOCAL), "LOCAL");
        EXPECT_EQ(backendCapabilityStr(nixl_backend_capability_t::NOTIF), "NOTIF");
        EXPECT_EQ(backendCapabilityStr(nixl_backend_capability_t::TRACE_CONTEXT), "TRACE_CONTEXT");
        EXPECT_EQ(backendCapabilityStr(nixl_backend_capability_t::XFER_CANCEL), "XFER_CANCEL");
        EXPECT_EQ(backendCapabilityStr(nixl_backend_capability_t::REMOTE |
                                       nixl_backend_capability_t::LOCAL),
                  "UNKNOWN");
    }

    TEST_F(singleAgentSessionFixture, ActiveReleaseRequiresDrain) {
        selfXferSetup setup;
        nixl_b_params_t params;
        ASSERT_EQ(agent_helper_->createBackendWithGMock(params, setup.backend), NIXL_SUCCESS);
        ASSERT_EQ(agent_helper_->initAndRegisterMemory(
                      setup.localBlob, setup.regDlist, setup.extraParams, setup.backend),
                  NIXL_SUCCESS);
        setup.xferDlist.addDesc(setup.localBlob.getDesc());

        nixlBackendReqH backend_request;
        const auto &engine = agent_helper_->getGMockEngine();
        EXPECT_CALL(engine, prepXfer)
            .WillOnce([&](const auto &,
                          const auto &,
                          const auto &,
                          const auto &,
                          nixlBackendReqH *&request,
                          const auto *) {
                request = &backend_request;
                return NIXL_SUCCESS;
            });
        EXPECT_CALL(engine, postXfer).WillOnce(testing::Return(NIXL_IN_PROG));
        nixlXferReqH *request = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup, request), NIXL_SUCCESS);
        ASSERT_EQ(agent_->postXferReq(request), NIXL_IN_PROG);

        EXPECT_CALL(engine, checkXfer(&backend_request))
            .WillOnce(testing::Return(NIXL_IN_PROG))
            .WillOnce(testing::Return(NIXL_SUCCESS));
        EXPECT_CALL(engine, releaseReqH).Times(0);
        ASSERT_EQ(agent_->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
        ASSERT_EQ(agent_->getXferStatus(request), NIXL_SUCCESS);
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(
            const_cast<mocks::GMockBackendEngine *>(&engine)));
        EXPECT_CALL(engine, releaseReqH(&backend_request)).WillOnce(testing::Return(NIXL_SUCCESS));
        EXPECT_EQ(agent_->releaseXferReq(request), NIXL_SUCCESS);
    }

    class dualAgentBridgeFixture : public testing::Test {
    protected:
        std::unique_ptr<agentHelper> local_agent_helper_, remote_agent_helper_;
        nixlAgent *local_agent_, *remote_agent_;

        void
        SetUp() override {
            local_agent_helper_ = std::make_unique<agentHelper>(local_agent_name);
            remote_agent_helper_ = std::make_unique<agentHelper>(remote_agent_name);
            local_agent_ = local_agent_helper_->getAgent();
            remote_agent_ = remote_agent_helper_->getAgent();
        }

        struct DualAgentSetup {
            nixlBackendH *local_backend = nullptr;
            nixlBackendH *remote_backend = nullptr;
            blob local_blob;
            blob remote_blob;
            nixl_reg_dlist_t local_reg_dlist;
            nixl_reg_dlist_t remote_reg_dlist;
            nixl_opt_args_t local_extra_params;
            nixl_opt_args_t remote_extra_params;
            nixl_b_params_t local_params;
            nixl_b_params_t remote_params;
            std::string remote_agent_name;

            explicit DualAgentSetup(nixl_mem_t mem_type)
                : local_reg_dlist(mem_type),
                  remote_reg_dlist(mem_type) {}
        };

        void
        setupDualAgent(DualAgentSetup &s, bool register_local = true, bool register_remote = true) {
            EXPECT_EQ(local_agent_helper_->createBackendWithGMock(s.local_params, s.local_backend),
                      NIXL_SUCCESS);
            EXPECT_EQ(
                remote_agent_helper_->createBackendWithGMock(s.remote_params, s.remote_backend),
                NIXL_SUCCESS);
            if (register_local) {
                EXPECT_EQ(
                    local_agent_helper_->initAndRegisterMemory(
                        s.local_blob, s.local_reg_dlist, s.local_extra_params, s.local_backend),
                    NIXL_SUCCESS);
            }
            if (register_remote) {
                EXPECT_EQ(
                    remote_agent_helper_->initAndRegisterMemory(
                        s.remote_blob, s.remote_reg_dlist, s.remote_extra_params, s.remote_backend),
                    NIXL_SUCCESS);
            }
            EXPECT_EQ(local_agent_helper_->getAndLoadRemoteMd(remote_agent_, s.remote_agent_name),
                      NIXL_SUCCESS);
        }
    };

    class singleAgentWithMemParamFixture : public testing::TestWithParam<nixl_mem_t> {
    protected:
        std::unique_ptr<agentHelper> agent_helper_;
        nixlAgent *agent_;

        void
        SetUp() override {
            agent_helper_ = std::make_unique<agentHelper>(local_agent_name);
            agent_ = agent_helper_->getAgent();
        }
    };

    TEST_F(singleAgentSessionFixture, GetNonExistingPluginTest) {
        nixl_mem_list_t mem;
        nixl_b_params_t params;

        EXPECT_NE(agent_->getPluginParams(nonexisting_plugin, mem, params), NIXL_SUCCESS);
    }

    TEST_F(singleAgentSessionFixture, GetExistingPluginTest) {
        std::vector<nixl_backend_t> plugins;
        EXPECT_EQ(agent_->getAvailPlugins(plugins), NIXL_SUCCESS);
        if (plugins.empty()) {
            GTEST_SKIP();
        }

        nixl_mem_list_t mem;
        nixl_b_params_t params;
        EXPECT_EQ(agent_->getPluginParams(plugins.front(), mem, params), NIXL_SUCCESS);
    }

    TEST_F(singleAgentSessionFixture, CreateNonExistingPluginBackendTest) {
        nixlPluginManager &plugin_manager = nixlPluginManager::getInstance();
        EXPECT_EQ(plugin_manager.loadBackendPlugin(nonexisting_plugin), nullptr);

        nixl_b_params_t params;
        nixlBackendH *backend;
        EXPECT_NE(agent_->createBackend(nonexisting_plugin, params, backend), NIXL_SUCCESS);
    }

    TEST_F(singleAgentSessionFixture, CreateExistingPluginBackendTest) {
        nixl_mem_list_t mem;
        nixl_b_params_t params;
        EXPECT_EQ(agent_->getPluginParams(GetMockBackendName(), mem, params), NIXL_SUCCESS);

        nixlBackendH *backend;
        EXPECT_EQ(agent_helper_->createBackendWithGMock(params, backend), NIXL_SUCCESS);
    }

    // With no trace backend enabled the agent has no tracer, so a plugin is
    // handed a null sink and cannot record anything (NIX-1876).
    TEST_F(singleAgentSessionFixture, TracingOffLeavesTraceSinkNull) {
        nixl_b_params_t params;
        nixlBackendH *backend = nullptr;
        EXPECT_EQ(agent_helper_->createBackendWithGMock(params, backend), NIXL_SUCCESS);
        const auto observed = agent_helper_->getGMockEngine().observedTraceSink();
        ASSERT_TRUE(observed.has_value());
        EXPECT_EQ(*observed, nullptr);
    }

    TEST_F(singleAgentSessionFixture, TracingOffHandsPluginTheZeroedRequestContext) {
        selfXferSetup setup;
        agent_helper_->setupSelfXfer(setup);
        const auto &engine = agent_helper_->getGMockEngine();

        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup, req), NIXL_SUCCESS);
        EXPECT_EQ(req->traceContext(), nixl::trace::TraceContext{});
        EXPECT_THAT(engine.observedTraceContext(), testing::Optional(req->traceContext()));

        EXPECT_EQ(agent_->postXferReq(req), NIXL_SUCCESS);
        EXPECT_THAT(engine.observedTraceContext(), testing::Optional(req->traceContext()));

        EXPECT_EQ(agent_->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(singleAgentSessionFixture, TracingOffDrawsNoRequestId) {
        selfXferSetup setup;
        agent_helper_->setupSelfXfer(setup);

        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup, req), NIXL_SUCCESS);
        EXPECT_EQ(agent_->postXferReq(req), NIXL_SUCCESS);
        EXPECT_EQ(req->traceRequestId(), 0u);
        EXPECT_EQ(req->traceExecution(), 0u);
        EXPECT_THAT(agent_helper_->getGMockEngine().observedTraceRequests(),
                    testing::ElementsAre(testing::Pair(0u, 0u), testing::Pair(0u, 0u)));
        EXPECT_EQ(agent_->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(singleAgentSessionFixture, TraceInfoIsNotFoundWithoutTracing) {
        selfXferSetup setup;
        agent_helper_->setupSelfXfer(setup);

        nixlXferReqH *req = nullptr;
        ASSERT_EQ(agent_helper_->createSelfXferReq(setup, req), NIXL_SUCCESS);
        nixl_xfer_trace_info_t info{1, 2, "untouched"};
        EXPECT_EQ(agent_->getXferTraceInfo(req, info), NIXL_ERR_NOT_FOUND);
        EXPECT_EQ(agent_->postXferReq(req), NIXL_SUCCESS);
        EXPECT_EQ(agent_->getXferTraceInfo(req, info), NIXL_ERR_NOT_FOUND);
        EXPECT_THAT(info, testing::FieldsAre(1u, 2u, "untouched"));
        EXPECT_EQ(agent_->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(singleAgentSessionFixture, TraceInfoRejectsANullHandle) {
        nixl_xfer_trace_info_t info{};
        EXPECT_EQ(agent_->getXferTraceInfo(nullptr, info), NIXL_ERR_INVALID_PARAM);
    }

    TEST_F(singleAgentSessionFixture, GetNonExistingBackendParamsTest) {
        nixl_mem_list_t mem;
        nixl_b_params_t params;
        EXPECT_NE(agent_->getBackendParams(nullptr, mem, params), NIXL_SUCCESS);
    }

    TEST_F(singleAgentSessionFixture, GetExistingBackendParamsTest) {
        nixl_mem_list_t mem;
        nixl_b_params_t params;
        nixlBackendH *backend;
        EXPECT_EQ(agent_helper_->createBackendWithGMock(params, backend), NIXL_SUCCESS);
        EXPECT_EQ(agent_->getBackendParams(backend, mem, params), NIXL_SUCCESS);
    }

    TEST_F(singleAgentSessionFixture, GetLocalMetadataTest) {
        nixl_b_params_t params;
        nixlBackendH *backend;
        EXPECT_EQ(agent_helper_->createBackendWithGMock(params, backend), NIXL_SUCCESS);

        std::string metadata;
        EXPECT_EQ(agent_->getLocalMD(metadata), NIXL_SUCCESS);
        EXPECT_FALSE(metadata.empty());
    }

    TEST_P(singleAgentWithMemParamFixture, RegisterMemoryTest) {
        nixl_b_params_t params;
        nixlBackendH *backend;
        EXPECT_EQ(agent_helper_->createBackendWithGMock(params, backend), NIXL_SUCCESS);

        blob blob;
        nixl_opt_args_t extra_params;
        nixl_reg_dlist_t reg_dlist(GetParam());
        EXPECT_EQ(agent_helper_->initAndRegisterMemory(blob, reg_dlist, extra_params, backend),
                  NIXL_SUCCESS);
        EXPECT_EQ(agent_->deregisterMem(reg_dlist, &extra_params), NIXL_SUCCESS);
    }

    TEST_F(singleAgentSessionFixture, RegisterDeregisterMemRepeatedTest) {
        constexpr int kWarmupIters = 3;
        constexpr int kTimedIters = 64;
        constexpr size_t kPoolSize = 128;

        using clock = std::chrono::steady_clock;
        using time_span = std::chrono::nanoseconds;

        nixl_opt_args_t extra_params;
        nixl_b_params_t params;
        nixlBackendH *backend;

        EXPECT_EQ(agent_helper_->createBackendWithGMock(params, backend), NIXL_SUCCESS);
        extra_params.backends.push_back(backend);

        std::vector<std::unique_ptr<blob>> pool;
        pool.resize(kPoolSize);
        for (auto &p : pool) {
            p = std::make_unique<blob>();
        }

        // Each round: registerMem once per pool entry, then deregisterMem once per entry.
        auto run_batch = [&](int rounds = 1) {
            for (int r = 0; r < rounds; ++r) {
                for (auto &bp : pool) {
                    nixl_reg_dlist_t reg_dlist{DRAM_SEG};
                    reg_dlist.addDesc(bp->getDesc());
                    EXPECT_EQ(agent_->registerMem(reg_dlist, &extra_params), NIXL_SUCCESS);
                }
                for (auto &bp : pool) {
                    nixl_reg_dlist_t reg_dlist{DRAM_SEG};
                    reg_dlist.addDesc(bp->getDesc());
                    EXPECT_EQ(agent_->deregisterMem(reg_dlist, &extra_params), NIXL_SUCCESS);
                }
            }
        };

        // Warmup
        run_batch(kWarmupIters);

        // First measurement
        auto start = clock::now();
        run_batch();
        const int64_t timed1_ns =
            std::chrono::duration_cast<time_span>(clock::now() - start).count();

        // Many cycles
        run_batch(kTimedIters);

        // Second measurement
        start = clock::now();
        run_batch();
        const int64_t timed2_ns =
            std::chrono::duration_cast<time_span>(clock::now() - start).count();

        ASSERT_GT(timed1_ns, 0);
        ASSERT_GT(timed2_ns, 0);
        const double ratio = static_cast<double>(std::max(timed1_ns, timed2_ns)) /
            static_cast<double>(std::min(timed1_ns, timed2_ns));
        EXPECT_LE(ratio, 2.) << "timed batches differ by more than 100% "
                                "(ns1="
                             << timed1_ns << " ns2=" << timed2_ns << " ratio=" << ratio << ")";
    }

    TEST_F(singleAgentSessionFixture, PrepStrideDlistRejectsOverflowingSpan) {
        selfXferSetup setup;
        agent_helper_->setupSelfXfer(setup);
        const nixlBlobDesc desc = setup.localBlob.getDesc();

        nixl_stride_dlist_t valid(DRAM_SEG);
        valid.addDesc(nixlStrideDesc(desc.addr, 1, desc.devId, 2, desc.len / 2));
        nixlDlistH *dlist_hndl = nullptr;
        ASSERT_EQ(agent_->prepXferDlist(valid, dlist_hndl, &setup.extraParams), NIXL_SUCCESS);
        EXPECT_EQ(agent_->releasedDlistH(dlist_hndl), NIXL_SUCCESS);

        // (3 - 1) * 2^63 + 1 wraps to 1 in size_t.
        nixl_stride_dlist_t overflow(DRAM_SEG);
        overflow.addDesc(nixlStrideDesc(desc.addr, 1, desc.devId, size_t{1} << 63, 3));
        dlist_hndl = nullptr;
        EXPECT_EQ(agent_->prepXferDlist(overflow, dlist_hndl, &setup.extraParams),
                  NIXL_ERR_NOT_FOUND);
        EXPECT_EQ(dlist_hndl, nullptr);

        // addr + (2 - 1) * stride + 1 wraps to 0x1001 in uintptr_t.
        nixl_stride_dlist_t end_wrap(DRAM_SEG);
        end_wrap.addDesc(nixlStrideDesc(desc.addr, 1, desc.devId, 0 - desc.addr + 0x1000, 2));
        dlist_hndl = nullptr;
        EXPECT_EQ(agent_->prepXferDlist(end_wrap, dlist_hndl, &setup.extraParams),
                  NIXL_ERR_NOT_FOUND);
        EXPECT_EQ(dlist_hndl, nullptr);
    }

    INSTANTIATE_TEST_SUITE_P(DramRegisterMemoryInstantiation,
                             singleAgentWithMemParamFixture,
                             testing::Values(DRAM_SEG));
    INSTANTIATE_TEST_SUITE_P(VramRegisterMemoryInstantiation,
                             singleAgentWithMemParamFixture,
                             testing::Values(VRAM_SEG));
    INSTANTIATE_TEST_SUITE_P(BlkRegisterMemoryInstantiation,
                             singleAgentWithMemParamFixture,
                             testing::Values(BLK_SEG));
    INSTANTIATE_TEST_SUITE_P(ObjRegisterMemoryInstantiation,
                             singleAgentWithMemParamFixture,
                             testing::Values(OBJ_SEG));
    INSTANTIATE_TEST_SUITE_P(FileRegisterMemoryInstantiation,
                             singleAgentWithMemParamFixture,
                             testing::Values(FILE_SEG));

    TEST_F(dualAgentBridgeFixture, LoadRemoteMetadataTest) {
        nixl_b_params_t local_params, remote_params;
        nixlBackendH *local_backend, *remote_backend;
        EXPECT_EQ(local_agent_helper_->createBackendWithGMock(local_params, local_backend),
                  NIXL_SUCCESS);
        EXPECT_EQ(remote_agent_helper_->createBackendWithGMock(remote_params, remote_backend),
                  NIXL_SUCCESS);

        std::string remote_agent_name_out;
        EXPECT_EQ(local_agent_helper_->getAndLoadRemoteMd(remote_agent_, remote_agent_name_out),
                  NIXL_SUCCESS);
        EXPECT_EQ(remote_agent_name, remote_agent_name_out);
    }

    TEST_F(dualAgentBridgeFixture, InvalidateRemoteMetadataTest) {
        nixl_b_params_t local_params, remote_params;
        nixlBackendH *local_backend, *remote_backend;
        EXPECT_EQ(local_agent_helper_->createBackendWithGMock(local_params, local_backend),
                  NIXL_SUCCESS);
        EXPECT_EQ(remote_agent_helper_->createBackendWithGMock(remote_params, remote_backend),
                  NIXL_SUCCESS);

        std::string remote_agent_name_out;
        EXPECT_EQ(local_agent_helper_->getAndLoadRemoteMd(remote_agent_, remote_agent_name_out),
                  NIXL_SUCCESS);

        EXPECT_EQ(local_agent_->invalidateRemoteMD(remote_agent_name_out), NIXL_SUCCESS);
    }

    TEST_F(dualAgentBridgeFixture, XferReqTest) {
        const std::string msg = "notification";
        EXPECT_CALL(remote_agent_helper_->getGMockEngine(), getNotifs)
            .WillOnce([=](notif_list_t &notif_list) {
                notif_list.push_back(std::make_pair(local_agent_name, msg));
                return NIXL_SUCCESS;
            });

        nixl_b_params_t local_params, remote_params;
        nixlBackendH *local_backend, *remote_backend;
        EXPECT_EQ(local_agent_helper_->createBackendWithGMock(local_params, local_backend),
                  NIXL_SUCCESS);
        EXPECT_EQ(remote_agent_helper_->createBackendWithGMock(remote_params, remote_backend),
                  NIXL_SUCCESS);

        nixl_reg_dlist_t local_reg_dlist(DRAM_SEG), remote_reg_dlist(DRAM_SEG);
        nixl_opt_args_t local_extra_params, remote_extra_params;
        blob local_blob, remote_blob;
        EXPECT_EQ(local_agent_helper_->initAndRegisterMemory(
                      local_blob, local_reg_dlist, local_extra_params, local_backend),
                  NIXL_SUCCESS);
        EXPECT_EQ(remote_agent_helper_->initAndRegisterMemory(
                      remote_blob, remote_reg_dlist, remote_extra_params, remote_backend),
                  NIXL_SUCCESS);

        std::string remote_agent_name_out;
        EXPECT_EQ(local_agent_helper_->getAndLoadRemoteMd(remote_agent_, remote_agent_name_out),
                  NIXL_SUCCESS);

        nixl_xfer_dlist_t local_xfer_dlist(DRAM_SEG), remote_xfer_dlist(DRAM_SEG);
        local_xfer_dlist.addDesc(local_blob.getDesc());
        remote_xfer_dlist.addDesc(remote_blob.getDesc());

        nixlXferReqH *xfer_req;
        local_extra_params.notif = msg;
        EXPECT_EQ(local_agent_->createXferReq(NIXL_WRITE,
                                              local_xfer_dlist,
                                              remote_xfer_dlist,
                                              remote_agent_name_out,
                                              xfer_req,
                                              &local_extra_params),
                  NIXL_SUCCESS);
        EXPECT_EQ(xfer_req->traceRequestId(), 0u);
        EXPECT_EQ(local_agent_->postXferReq(xfer_req), NIXL_SUCCESS);
        EXPECT_EQ(local_agent_->getXferStatus(xfer_req), NIXL_SUCCESS);
        EXPECT_EQ(xfer_req->traceRequestId(), 0u);

        nixl_opt_args_t repost_params;
        EXPECT_EQ(local_agent_->postXferReq(xfer_req, &repost_params), NIXL_SUCCESS);
        EXPECT_EQ(local_agent_->getXferStatus(xfer_req), NIXL_SUCCESS);
        EXPECT_EQ(xfer_req->traceRequestId(), 0u);

        nixl_notifs_t notif_map;
        EXPECT_EQ(remote_agent_->getNotifs(notif_map), NIXL_SUCCESS);
        EXPECT_EQ(notif_map.size(), 1u);
        EXPECT_EQ(notif_map[local_agent_name].size(), 1u);
        EXPECT_EQ(notif_map[local_agent_name].front(), msg);

        EXPECT_EQ(local_agent_->releaseXferReq(xfer_req), NIXL_SUCCESS);
    }

    TEST_F(dualAgentBridgeFixture, RefusedReleaseKeepsRequestAliveInEveryState) {
        DualAgentSetup s(DRAM_SEG);
        setupDualAgent(s);

        nixl_xfer_dlist_t local_xfer_dlist(DRAM_SEG), remote_xfer_dlist(DRAM_SEG);
        local_xfer_dlist.addDesc(s.local_blob.getDesc());
        remote_xfer_dlist.addDesc(s.remote_blob.getDesc());

        nixlBackendReqH backend_request;
        auto &engine = local_agent_helper_->getGMockEngine();
        for (const auto post_status : {NIXL_ERR_BACKEND, NIXL_SUCCESS, NIXL_ERR_NOT_POSTED}) {
            for (const auto release_status :
                 {NIXL_ERR_BACKEND, NIXL_IN_PROG, NIXL_ERR_NOT_ALLOWED}) {
                SCOPED_TRACE(testing::Message()
                             << "post=" << post_status << ", release=" << release_status);
                EXPECT_CALL(engine, prepXfer)
                    .WillOnce([&](const auto &,
                                  const auto &,
                                  const auto &,
                                  const auto &,
                                  nixlBackendReqH *&request,
                                  const auto *) {
                        request = &backend_request;
                        return NIXL_SUCCESS;
                    });
                if (post_status == NIXL_ERR_NOT_POSTED) {
                    EXPECT_CALL(engine, postXfer).Times(0);
                } else {
                    EXPECT_CALL(engine, postXfer).WillOnce(testing::Return(post_status));
                }
                EXPECT_CALL(engine, checkXfer).Times(0);
                EXPECT_CALL(engine, releaseReqH(&backend_request))
                    .WillOnce(testing::Return(release_status))
                    .WillOnce(testing::Return(NIXL_SUCCESS));

                nixlXferReqH *xfer_req = nullptr;
                ASSERT_EQ(local_agent_->createXferReq(NIXL_WRITE,
                                                      local_xfer_dlist,
                                                      remote_xfer_dlist,
                                                      s.remote_agent_name,
                                                      xfer_req),
                          NIXL_SUCCESS);
                if (post_status != NIXL_ERR_NOT_POSTED) {
                    ASSERT_EQ(local_agent_->postXferReq(xfer_req), post_status);
                }
                // ASSERT avoids polling a freed handle if release incorrectly succeeds.
                ASSERT_EQ(local_agent_->releaseXferReq(xfer_req), NIXL_ERR_REPOST_ACTIVE);
                EXPECT_EQ(local_agent_->getXferStatus(xfer_req), post_status);
                EXPECT_EQ(local_agent_->releaseXferReq(xfer_req), NIXL_SUCCESS);
                ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(
                    const_cast<mocks::GMockBackendEngine *>(&engine)));
            }
        }
    }

    TEST_F(dualAgentBridgeFixture, PrepMemViewRemoteDRAM) {
        DualAgentSetup s(DRAM_SEG);
        setupDualAgent(s, /*register_local=*/false);

        nixl_remote_dlist_t remote_dlist(DRAM_SEG);
        remote_dlist.addDesc(nixlRemoteDesc(s.remote_blob.getDesc(), s.remote_agent_name));

        nixlMemViewH mvh = nullptr;
        EXPECT_EQ(local_agent_->prepMemView(remote_dlist, mvh), NIXL_SUCCESS);
        EXPECT_NE(mvh, nullptr);

        local_agent_->releaseMemView(mvh);
    }

    TEST_F(dualAgentBridgeFixture, PreparedTransfersPreserveBinaryBackendParameters) {
        DualAgentSetup s(DRAM_SEG);
        setupDualAgent(s);

        nixl_xfer_dlist_t local_descs(DRAM_SEG), remote_descs(DRAM_SEG);
        local_descs.addDesc(s.local_blob.getDesc());
        remote_descs.addDesc(s.remote_blob.getDesc());
        nixlDlistH *local_side = nullptr, *remote_side = nullptr;
        ASSERT_EQ(local_agent_->prepXferDlist(local_descs, local_side), NIXL_SUCCESS);
        ASSERT_EQ(local_agent_->prepXferDlist(s.remote_agent_name, remote_descs, remote_side),
                  NIXL_SUCCESS);

        s.local_extra_params.customParam = std::string("\x12\0\x34\0\x56\0\x78\0", 8);
        EXPECT_CALL(local_agent_helper_->getGMockEngine(),
                    prepXfer(testing::_,
                             testing::_,
                             testing::_,
                             testing::_,
                             testing::_,
                             testing::Pointee(testing::Field(&nixl_opt_b_args_t::customParam,
                                                             s.local_extra_params.customParam))))
            .Times(2);

        const std::vector<int> indices{0};
        nixlXferReqH *request = nullptr;
        ASSERT_EQ(local_agent_->makeXferReq(NIXL_WRITE,
                                            local_side,
                                            indices,
                                            remote_side,
                                            indices,
                                            request,
                                            &s.local_extra_params),
                  NIXL_SUCCESS);
        EXPECT_EQ(local_agent_->releaseXferReq(request), NIXL_SUCCESS);
        ASSERT_EQ(local_agent_->makeXferReq(NIXL_WRITE,
                                            *local_side,
                                            indices,
                                            *remote_side,
                                            indices,
                                            request,
                                            &s.local_extra_params),
                  NIXL_SUCCESS);
        nixl_opt_args_t post_params;
        for (const auto &custom_param : {std::string("\0\x87\0\x65\0\x43\0\x21", 8),
                                         std::string("\x12\0\x34\0", 4),
                                         std::string{}}) {
            post_params.customParam = custom_param;
            EXPECT_CALL(local_agent_helper_->getGMockEngine(),
                        postXfer(testing::_,
                                 testing::_,
                                 testing::_,
                                 testing::_,
                                 testing::_,
                                 testing::Pointee(testing::Field(&nixl_opt_b_args_t::customParam,
                                                                 custom_param))))
                .WillOnce(testing::Return(NIXL_SUCCESS));
            EXPECT_EQ(local_agent_->postXferReq(request, &post_params), NIXL_SUCCESS);
        }
        EXPECT_CALL(local_agent_helper_->getGMockEngine(),
                    postXfer(testing::_,
                             testing::_,
                             testing::_,
                             testing::_,
                             testing::_,
                             testing::Pointee(
                                 testing::Field(&nixl_opt_b_args_t::customParam, std::string{}))))
            .WillOnce(testing::Return(NIXL_SUCCESS));
        EXPECT_EQ(local_agent_->postXferReq(request), NIXL_SUCCESS);
        EXPECT_EQ(local_agent_->releaseXferReq(request), NIXL_SUCCESS);
        EXPECT_EQ(local_agent_->releasedDlistH(local_side), NIXL_SUCCESS);
        EXPECT_EQ(local_agent_->releasedDlistH(remote_side), NIXL_SUCCESS);
    }

    TEST_F(dualAgentBridgeFixture, XferReqSubFunctionsTest) {
        const std::string msg = "notification";
        EXPECT_CALL(remote_agent_helper_->getGMockEngine(), getNotifs)
            .WillOnce([=](notif_list_t &notif_list) {
                notif_list.push_back(std::make_pair(local_agent_name, msg));
                return NIXL_SUCCESS;
            });

        nixl_b_params_t local_params, remote_params;
        nixlBackendH *local_backend, *remote_backend;
        EXPECT_EQ(local_agent_helper_->createBackendWithGMock(local_params, local_backend),
                  NIXL_SUCCESS);
        EXPECT_EQ(remote_agent_helper_->createBackendWithGMock(remote_params, remote_backend),
                  NIXL_SUCCESS);

        nixl_reg_dlist_t local_reg_dlist(DRAM_SEG), remote_reg_dlist(DRAM_SEG);
        nixl_opt_args_t local_extra_params, remote_extra_params;
        blob local_blob, remote_blob;
        EXPECT_EQ(local_agent_helper_->initAndRegisterMemory(
                      local_blob, local_reg_dlist, local_extra_params, local_backend),
                  NIXL_SUCCESS);
        EXPECT_EQ(remote_agent_helper_->initAndRegisterMemory(
                      remote_blob, remote_reg_dlist, remote_extra_params, remote_backend),
                  NIXL_SUCCESS);

        std::string remote_agent_name_out;
        EXPECT_EQ(local_agent_helper_->getAndLoadRemoteMd(remote_agent_, remote_agent_name_out),
                  NIXL_SUCCESS);

        nixl_xfer_dlist_t local_xfer_dlist(DRAM_SEG), remote_xfer_dlist(DRAM_SEG);
        local_xfer_dlist.addDesc(local_blob.getDesc());
        remote_xfer_dlist.addDesc(remote_blob.getDesc());

        nixlDlistH *desc_hndl1, *desc_hndl2;
        EXPECT_EQ(local_agent_->prepXferDlist(local_xfer_dlist, desc_hndl1), NIXL_SUCCESS);
        EXPECT_EQ(local_agent_->prepXferDlist(remote_agent_name_out, remote_xfer_dlist, desc_hndl2),
                  NIXL_SUCCESS);

        std::vector<int> indices;
        for (int i = 0; i < local_xfer_dlist.descCount(); i++)
            indices.push_back(i);

        nixlXferReqH *xfer_req;
        local_extra_params.notif = msg;
        EXPECT_EQ(local_agent_->makeXferReq(NIXL_WRITE,
                                            *desc_hndl1,
                                            indices,
                                            *desc_hndl2,
                                            indices,
                                            xfer_req,
                                            &local_extra_params),
                  NIXL_SUCCESS);
        EXPECT_EQ(xfer_req->traceRequestId(), 0u);
        EXPECT_EQ(local_agent_->postXferReq(xfer_req), NIXL_SUCCESS);

        EXPECT_EQ(local_agent_->getXferStatus(xfer_req), NIXL_SUCCESS);
        EXPECT_EQ(xfer_req->traceRequestId(), 0u);

        nixl_notifs_t notif_map;
        EXPECT_EQ(remote_agent_->getNotifs(notif_map), NIXL_SUCCESS);
        EXPECT_EQ(notif_map.size(), 1u);
        EXPECT_EQ(notif_map[local_agent_name].size(), 1u);
        EXPECT_EQ(notif_map[local_agent_name].front(), msg);

        EXPECT_EQ(local_agent_->releaseXferReq(xfer_req), NIXL_SUCCESS);
        EXPECT_EQ(local_agent_->releasedDlistH(desc_hndl1), NIXL_SUCCESS);
        EXPECT_EQ(local_agent_->releasedDlistH(desc_hndl2), NIXL_SUCCESS);
    }

    TEST_F(dualAgentBridgeFixture, GenNotifTest) {
        const std::string msg = "notification";
        EXPECT_CALL(remote_agent_helper_->getGMockEngine(), getNotifs)
            .WillOnce([=](notif_list_t &notif_list) {
                notif_list.push_back(std::make_pair(local_agent_name, msg));
                return NIXL_SUCCESS;
            });

        nixl_b_params_t local_params, remote_params;
        nixlBackendH *local_backend, *remote_backend;
        EXPECT_EQ(local_agent_helper_->createBackendWithGMock(local_params, local_backend),
                  NIXL_SUCCESS);
        EXPECT_EQ(remote_agent_helper_->createBackendWithGMock(remote_params, remote_backend),
                  NIXL_SUCCESS);

        std::string remote_agent_name_out;
        EXPECT_EQ(local_agent_helper_->getAndLoadRemoteMd(remote_agent_, remote_agent_name_out),
                  NIXL_SUCCESS);
        EXPECT_EQ(local_agent_->genNotif(remote_agent_name_out, msg), NIXL_SUCCESS);

        nixl_notifs_t notif_map;
        EXPECT_EQ(remote_agent_->getNotifs(notif_map), NIXL_SUCCESS);
        EXPECT_EQ(notif_map.size(), 1u);
        EXPECT_EQ(notif_map[local_agent_name].size(), 1u);
        EXPECT_EQ(notif_map[local_agent_name].front(), msg);
    }

    TEST_F(dualAgentBridgeFixture, QueryXferBackendTest) {
        nixl_b_params_t local_params, remote_params;
        nixlBackendH *local_backend, *remote_backend;
        EXPECT_EQ(local_agent_helper_->createBackendWithGMock(local_params, local_backend),
                  NIXL_SUCCESS);
        EXPECT_EQ(remote_agent_helper_->createBackendWithGMock(remote_params, remote_backend),
                  NIXL_SUCCESS);

        nixl_reg_dlist_t local_reg_dlist(DRAM_SEG), remote_reg_dlist(DRAM_SEG);
        nixl_opt_args_t local_extra_params, remote_extra_params;
        blob local_blob, remote_blob;
        EXPECT_EQ(local_agent_helper_->initAndRegisterMemory(
                      local_blob, local_reg_dlist, local_extra_params, local_backend),
                  NIXL_SUCCESS);
        EXPECT_EQ(remote_agent_helper_->initAndRegisterMemory(
                      remote_blob, remote_reg_dlist, remote_extra_params, remote_backend),
                  NIXL_SUCCESS);

        std::string remote_agent_name_out;
        EXPECT_EQ(local_agent_helper_->getAndLoadRemoteMd(remote_agent_, remote_agent_name_out),
                  NIXL_SUCCESS);

        nixl_xfer_dlist_t local_xfer_dlist(DRAM_SEG), remote_xfer_dlist(DRAM_SEG);
        local_xfer_dlist.addDesc(local_blob.getDesc());
        remote_xfer_dlist.addDesc(remote_blob.getDesc());

        nixlXferReqH *xfer_req;
        EXPECT_EQ(local_agent_->createXferReq(NIXL_WRITE,
                                              local_xfer_dlist,
                                              remote_xfer_dlist,
                                              remote_agent_name_out,
                                              xfer_req,
                                              &local_extra_params),
                  NIXL_SUCCESS);

        nixlBackendH *backend_out;
        EXPECT_EQ(local_agent_->queryXferBackend(xfer_req, backend_out), NIXL_SUCCESS);
        EXPECT_EQ(backend_out, local_backend);

        EXPECT_EQ(local_agent_->releaseXferReq(xfer_req), NIXL_SUCCESS);
    }

    TEST_F(dualAgentBridgeFixture, MakeConnectionTest) {
        nixl_b_params_t local_params, remote_params;
        nixlBackendH *local_backend, *remote_backend;
        EXPECT_EQ(local_agent_helper_->createBackendWithGMock(local_params, local_backend),
                  NIXL_SUCCESS);
        EXPECT_EQ(remote_agent_helper_->createBackendWithGMock(remote_params, remote_backend),
                  NIXL_SUCCESS);

        std::string local_agent_name_out, remote_agent_name_out;
        EXPECT_EQ(local_agent_helper_->getAndLoadRemoteMd(remote_agent_, remote_agent_name_out),
                  NIXL_SUCCESS);
        EXPECT_EQ(remote_agent_helper_->getAndLoadRemoteMd(local_agent_, local_agent_name_out),
                  NIXL_SUCCESS);

        EXPECT_EQ(local_agent_->makeConnection(remote_agent_name_out), NIXL_SUCCESS);
        EXPECT_EQ(remote_agent_->makeConnection(local_agent_name_out), NIXL_SUCCESS);
    }

    TEST(agentMakeXferReq, MergeIndices) {
        constexpr size_t block = 64;
        constexpr size_t blocks = 20000;
        agentHelper helper(local_agent_name);
        nixlAgent *agent = helper.getAgent();
        nixlBackendH *backend = nullptr;
        nixl_b_params_t params;
        ASSERT_EQ(helper.createBackendWithGMock(params, backend), NIXL_SUCCESS);

        std::vector<char> memory(block * blocks);
        const auto base = reinterpret_cast<uintptr_t>(memory.data());
        nixl_reg_dlist_t reg_dlist(DRAM_SEG);
        reg_dlist.addDesc(nixlBlobDesc(base, memory.size(), 0));
        nixl_opt_args_t extra_params;
        extra_params.backends.push_back(backend);
        ASSERT_EQ(agent->registerMem(reg_dlist, &extra_params), NIXL_SUCCESS);

        nixl_stride_dlist_t strides(DRAM_SEG);
        strides.emplace(base, block, 0, block, blocks);
        nixlDlistH *local_side = nullptr;
        nixlDlistH *remote_side = nullptr;
        ASSERT_EQ(agent->prepXferDlist(strides, local_side, &extra_params), NIXL_SUCCESS);
        ASSERT_EQ(agent->prepXferDlist(local_agent_name, strides, remote_side, &extra_params),
                  NIXL_SUCCESS);

        struct piece {
            int local, remote, count;
        };

        struct testCase {
            std::vector<int> local, remote;
            std::vector<piece> pieces;
            bool skipMerge = false;
        };

        std::vector<int> all(blocks);
        std::iota(all.begin(), all.end(), 0);
        const std::vector<testCase> cases = {
            {{0, 1, 2, 3}, {4, 5, 6, 7}, {{0, 4, 4}}},
            {{0, 1, 5, 6, 7}, {0, 1, 2, 3, 4}, {{0, 0, 2}, {5, 2, 3}}},
            {{0, 1, 2}, {0, 1, 7}, {{0, 0, 2}, {2, 7, 1}}},
            {{0, 1, 2}, {0, 1, 2}, {{0, 0, 1}, {1, 1, 1}, {2, 2, 1}}, true},
            {all, all, {{0, 0, static_cast<int>(blocks)}}},
        };
        for (const auto &c : cases) {
            nixl_meta_dlist_t src(DRAM_SEG), dst(DRAM_SEG);
            EXPECT_CALL(helper.getGMockEngine(), prepXfer)
                .WillOnce(testing::DoAll(testing::SaveArg<1>(&src),
                                         testing::SaveArg<2>(&dst),
                                         testing::Return(NIXL_SUCCESS)));
            extra_params.skipDescMerge = c.skipMerge;
            nixlXferReqH *req = nullptr;
            ASSERT_EQ(
                agent->makeXferReq(
                    NIXL_WRITE, *local_side, c.local, *remote_side, c.remote, req, &extra_params),
                NIXL_SUCCESS);
            ASSERT_EQ(static_cast<size_t>(src.descCount()), c.pieces.size());
            ASSERT_EQ(dst.descCount(), src.descCount());
            for (size_t i = 0; i < c.pieces.size(); ++i) {
                EXPECT_EQ(src[i].addr, base + c.pieces[i].local * block);
                EXPECT_EQ(dst[i].addr, base + c.pieces[i].remote * block);
                EXPECT_EQ(src[i].len, c.pieces[i].count * block);
                EXPECT_EQ(dst[i].len, c.pieces[i].count * block);
            }
            EXPECT_EQ(agent->releaseXferReq(req), NIXL_SUCCESS);
        }

        extra_params.skipDescMerge = false;
        const std::vector<int> valid{0}, invalid{static_cast<int>(blocks)};
        nixlXferReqH *req = nullptr;
        EXPECT_EQ(agent->makeXferReq(
                      NIXL_WRITE, *local_side, invalid, *remote_side, valid, req, &extra_params),
                  NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(agent->makeXferReq(
                      NIXL_WRITE, *local_side, valid, *remote_side, invalid, req, &extra_params),
                  NIXL_ERR_INVALID_PARAM);

        EXPECT_EQ(agent->releasedDlistH(local_side), NIXL_SUCCESS);
        EXPECT_EQ(agent->releasedDlistH(remote_side), NIXL_SUCCESS);
        EXPECT_EQ(agent->deregisterMem(reg_dlist, &extra_params), NIXL_SUCCESS);
    }

    TEST_F(dualAgentBridgeFixture, CancelOfRequestWithoutBackendSupportDoesNothing) {
        DualAgentSetup s(DRAM_SEG);
        auto &engine = local_agent_helper_->getGMockEngine();
        nixlBackendReqH backend_request;
        setupDualAgent(s);
        ON_CALL(engine, prepXfer)
            .WillByDefault(testing::DoAll(testing::SetArgReferee<4>(&backend_request),
                                          testing::Return(NIXL_SUCCESS)));
        nixl_xfer_dlist_t local_dlist(DRAM_SEG), remote_dlist(DRAM_SEG);
        local_dlist.addDesc(s.local_blob.getDesc());
        remote_dlist.addDesc(s.remote_blob.getDesc());
        nixlXferReqH *req;
        ASSERT_EQ(local_agent_->createXferReq(
                      NIXL_WRITE, local_dlist, remote_dlist, s.remote_agent_name, req),
                  NIXL_SUCCESS);
        EXPECT_CALL(engine, postXfer).WillOnce(testing::Return(NIXL_IN_PROG));
        EXPECT_CALL(engine, cancelXfer).Times(0);

        {
            const LogIgnoreGuard lig("only an in-flight transfer request can be canceled");
            local_agent_->cancelXferReq(*req);
        }
        EXPECT_EQ(local_agent_->postXferReq(req), NIXL_IN_PROG);
        local_agent_->cancelXferReq(*req);
        EXPECT_EQ(local_agent_->getXferStatus(req), NIXL_SUCCESS);
        {
            const LogIgnoreGuard lig("only an in-flight transfer request can be canceled");
            local_agent_->cancelXferReq(*req);
        }
        EXPECT_EQ(local_agent_->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(dualAgentBridgeFixture, CancelIsForwardedToBackend) {
        DualAgentSetup s(DRAM_SEG);
        auto &engine = local_agent_helper_->getGMockEngine();
        nixlBackendReqH backend_request;
        ON_CALL(engine, capabilities())
            .WillByDefault(testing::Return(nixl_backend_capability_t::NOTIF |
                                           nixl_backend_capability_t::XFER_CANCEL));
        setupDualAgent(s);
        ON_CALL(engine, prepXfer)
            .WillByDefault(testing::DoAll(testing::SetArgReferee<4>(&backend_request),
                                          testing::Return(NIXL_SUCCESS)));
        nixl_xfer_dlist_t local_dlist(DRAM_SEG), remote_dlist(DRAM_SEG);
        local_dlist.addDesc(s.local_blob.getDesc());
        remote_dlist.addDesc(s.remote_blob.getDesc());
        nixlXferReqH *req;
        ASSERT_EQ(local_agent_->createXferReq(
                      NIXL_WRITE, local_dlist, remote_dlist, s.remote_agent_name, req),
                  NIXL_SUCCESS);
        EXPECT_CALL(engine, postXfer).WillRepeatedly(testing::Return(NIXL_IN_PROG));
        EXPECT_CALL(engine, cancelXfer(&backend_request)).Times(2);
        EXPECT_CALL(engine, checkXfer).WillOnce(testing::Return(NIXL_ERR_CANCELED));

        EXPECT_EQ(local_agent_->postXferReq(req), NIXL_IN_PROG);
        local_agent_->cancelXferReq(*req);
        local_agent_->cancelXferReq(*req);
        EXPECT_EQ(local_agent_->getXferStatus(req), NIXL_ERR_CANCELED);
        {
            const LogIgnoreGuard lig("only an in-flight transfer request can be canceled");
            local_agent_->cancelXferReq(*req);
        }
        EXPECT_EQ(local_agent_->releaseXferReq(req), NIXL_SUCCESS);
    }

    TEST_F(dualAgentBridgeFixture, ReplacesIdleRemoteDescriptorsWithSyncUnloadBeforeLoad) {
        nixl_b_params_t local_params, remote_params;
        nixlBackendH *local_backend = nullptr, *remote_backend = nullptr;
        ASSERT_EQ(local_agent_helper_->createBackendWithGMock(local_params, local_backend),
                  NIXL_SUCCESS);
        ASSERT_EQ(remote_agent_helper_->createBackendWithGMock(remote_params, remote_backend),
                  NIXL_SUCCESS);

        auto &local_engine = local_agent_helper_->getGMockEngine();
        auto &remote_engine = remote_agent_helper_->getGMockEngine();

        int rkey_epoch = 0;
        ON_CALL(remote_engine, getPublicData(testing::_, testing::_))
            .WillByDefault([&](const nixlBackendMD *, std::string &str) {
                str = "rkey_v" + std::to_string(++rkey_epoch);
                return NIXL_SUCCESS;
            });

        nixlBackendMD md_v1(false), md_v2(false), md_v3(false);
        EXPECT_CALL(local_engine, disconnect(testing::_)).Times(0);

        constexpr uintptr_t base = 0x100000;
        constexpr size_t chunk = 4096;
        nixl_opt_args_t local_opts, remote_opts;
        local_opts.backends.push_back(local_backend);
        remote_opts.backends.push_back(remote_backend);
        remote_opts.includeConnInfo = true;

        blob local_blob;
        nixl_reg_dlist_t local_reg(DRAM_SEG);
        local_reg.addDesc(local_blob.getDesc());
        ASSERT_EQ(local_agent_->registerMem(local_reg, &local_opts), NIXL_SUCCESS);

        // Step 1: Load initial [base, base + chunk) with md_v1.
        nixl_reg_dlist_t reg_v1(DRAM_SEG);
        reg_v1.addDesc(nixlBlobDesc(base, chunk, 0));
        ASSERT_EQ(remote_agent_->registerMem(reg_v1, &remote_opts), NIXL_SUCCESS);
        std::string md_blob, peer;
        ASSERT_EQ(remote_agent_->getLocalPartialMD(reg_v1, md_blob, &remote_opts), NIXL_SUCCESS);
        EXPECT_CALL(local_engine, loadRemoteMD(testing::_, DRAM_SEG, remote_agent_name, testing::_))
            .WillOnce(
                testing::DoAll(testing::SetArgReferee<3>(&md_v1), testing::Return(NIXL_SUCCESS)));
        ASSERT_EQ(local_agent_->loadRemoteMD(md_blob, peer), NIXL_SUCCESS);

        // Step 2: Same (addr, len) VA reuse with a new rkey: unloadMD(md_v1) MUST run
        // synchronously BEFORE loadRemoteMD(..., md_v2) (required for UCX cuda_ipc cache).
        ASSERT_EQ(remote_agent_->deregisterMem(reg_v1, &remote_opts), NIXL_SUCCESS);
        ASSERT_EQ(remote_agent_->registerMem(reg_v1, &remote_opts), NIXL_SUCCESS);
        ASSERT_EQ(remote_agent_->getLocalPartialMD(reg_v1, md_blob), NIXL_SUCCESS);
        {
            testing::InSequence seq;
            EXPECT_CALL(local_engine, unloadMD(&md_v1)).WillOnce(testing::Return(NIXL_SUCCESS));
            EXPECT_CALL(local_engine,
                        loadRemoteMD(testing::_, DRAM_SEG, remote_agent_name, testing::_))
                .WillOnce(testing::DoAll(testing::SetArgReferee<3>(&md_v2),
                                         testing::Return(NIXL_SUCCESS)));
        }
        ASSERT_EQ(local_agent_->loadRemoteMD(md_blob, peer), NIXL_SUCCESS);

        // Step 3: Larger registration [base, base + 2 * chunk) replaces [base, base + chunk)
        // cleanly without invalidating the peer.
        ASSERT_EQ(remote_agent_->deregisterMem(reg_v1, &remote_opts), NIXL_SUCCESS);
        nixl_reg_dlist_t reg_wide(DRAM_SEG);
        reg_wide.addDesc(nixlBlobDesc(base, 2 * chunk, 0));
        ASSERT_EQ(remote_agent_->registerMem(reg_wide, &remote_opts), NIXL_SUCCESS);
        ASSERT_EQ(remote_agent_->getLocalPartialMD(reg_wide, md_blob), NIXL_SUCCESS);
        {
            testing::InSequence seq;
            EXPECT_CALL(local_engine, unloadMD(&md_v2)).WillOnce(testing::Return(NIXL_SUCCESS));
            EXPECT_CALL(local_engine,
                        loadRemoteMD(testing::_, DRAM_SEG, remote_agent_name, testing::_))
                .WillOnce(testing::DoAll(testing::SetArgReferee<3>(&md_v3),
                                         testing::Return(NIXL_SUCCESS)));
        }
        ASSERT_EQ(local_agent_->loadRemoteMD(md_blob, peer), NIXL_SUCCESS);

        nixl_xfer_dlist_t check_wide(DRAM_SEG);
        check_wide.addDesc(nixlBasicDesc(base, 2 * chunk, 0));
        EXPECT_EQ(local_agent_->checkRemoteMD(remote_agent_name, check_wide), NIXL_SUCCESS);

        EXPECT_CALL(local_engine, unloadMD(&md_v3)).WillOnce(testing::Return(NIXL_SUCCESS));
        EXPECT_CALL(local_engine, disconnect(remote_agent_name))
            .WillOnce(testing::Return(NIXL_SUCCESS));
        EXPECT_EQ(local_agent_->invalidateRemoteMD(remote_agent_name), NIXL_SUCCESS);
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(&local_engine));
        EXPECT_EQ(remote_agent_->deregisterMem(reg_wide, &remote_opts), NIXL_SUCCESS);
        EXPECT_EQ(local_agent_->deregisterMem(local_reg, &local_opts), NIXL_SUCCESS);
    }

    TEST_F(dualAgentBridgeFixture, ActiveHandlesPinOnlyReferencedRemoteDescriptors) {
        nixl_b_params_t local_params, remote_params;
        nixlBackendH *local_backend = nullptr, *remote_backend = nullptr;
        ASSERT_EQ(local_agent_helper_->createBackendWithGMock(local_params, local_backend),
                  NIXL_SUCCESS);
        ASSERT_EQ(remote_agent_helper_->createBackendWithGMock(remote_params, remote_backend),
                  NIXL_SUCCESS);

        auto &remote_engine = remote_agent_helper_->getGMockEngine();

        int rkey_epoch = 0;
        ON_CALL(remote_engine, getPublicData(testing::_, testing::_))
            .WillByDefault([&](const nixlBackendMD *, std::string &str) {
                str = "rkey_pin_" + std::to_string(++rkey_epoch);
                return NIXL_SUCCESS;
            });

        constexpr size_t len = 256;
        constexpr uintptr_t addr_a = 0x200000;
        constexpr uintptr_t addr_b = 0x300000;

        nixl_opt_args_t local_opts, remote_opts;
        local_opts.backends.push_back(local_backend);
        remote_opts.backends.push_back(remote_backend);
        remote_opts.includeConnInfo = true;

        blob local_blob;
        nixl_reg_dlist_t local_reg(DRAM_SEG);
        local_reg.addDesc(local_blob.getDesc());
        ASSERT_EQ(local_agent_->registerMem(local_reg, &local_opts), NIXL_SUCCESS);

        nixl_reg_dlist_t reg_a(DRAM_SEG), reg_b(DRAM_SEG);
        reg_a.addDesc(nixlBlobDesc(addr_a, len, 0));
        reg_b.addDesc(nixlBlobDesc(addr_b, len, 0));
        ASSERT_EQ(remote_agent_->registerMem(reg_a, &remote_opts), NIXL_SUCCESS);
        ASSERT_EQ(remote_agent_->registerMem(reg_b, &remote_opts), NIXL_SUCCESS);

        std::string md_init, md_b_exact, peer;
        ASSERT_EQ(remote_agent_->getLocalMD(md_init), NIXL_SUCCESS);
        ASSERT_EQ(remote_agent_->getLocalPartialMD(reg_b, md_b_exact), NIXL_SUCCESS);
        ASSERT_EQ(local_agent_->loadRemoteMD(md_init, peer), NIXL_SUCCESS);

        auto makeReplacementBlob = [&](nixl_reg_dlist_t &reg) {
            EXPECT_EQ(remote_agent_->deregisterMem(reg, &remote_opts), NIXL_SUCCESS);
            EXPECT_EQ(remote_agent_->registerMem(reg, &remote_opts), NIXL_SUCCESS);
            std::string out;
            EXPECT_EQ(remote_agent_->getLocalPartialMD(reg, out), NIXL_SUCCESS);
            return out;
        };

        nixl_xfer_dlist_t local_xfer(DRAM_SEG), xfer_a(DRAM_SEG), xfer_b(DRAM_SEG),
            xfer_ab(DRAM_SEG);
        local_xfer.addDesc(local_blob.getDesc());
        xfer_a.addDesc(nixlBasicDesc(addr_a, len, 0));
        xfer_b.addDesc(nixlBasicDesc(addr_b, len, 0));
        xfer_ab.addDesc(nixlBasicDesc(addr_a, len, 0));
        xfer_ab.addDesc(nixlBasicDesc(addr_b, len, 0));

        // 1. Active nixlXferReqH on B blocks replacing B, allows exact replay of B,
        //    allows replacing sibling A, and keeps req_b repostable!
        nixlXferReqH *req_b = nullptr;
        ASSERT_EQ(
            local_agent_->createXferReq(NIXL_READ, local_xfer, xfer_b, peer, req_b, &local_opts),
            NIXL_SUCCESS);
        ASSERT_EQ(local_agent_->postXferReq(req_b), NIXL_SUCCESS);

        // Exact replay while req_b is live must succeed as a no-op.
        EXPECT_EQ(local_agent_->loadRemoteMD(md_b_exact, peer), NIXL_SUCCESS);

        std::string md_b_new = makeReplacementBlob(reg_b);
        {
            const LogIgnoreGuard lig1("remote descriptor overlaps active descriptor");
            const LogIgnoreGuard lig2("with status NIXL_ERR_NOT_ALLOWED");
            EXPECT_EQ(local_agent_->loadRemoteMD(md_b_new, peer), NIXL_ERR_NOT_ALLOWED);
        }

        // Replacing idle buffer A on the same peer succeeds while req_b stays valid & repostable!
        std::string md_a_new = makeReplacementBlob(reg_a);
        EXPECT_EQ(local_agent_->loadRemoteMD(md_a_new, peer), NIXL_SUCCESS);
        EXPECT_EQ(local_agent_->postXferReq(req_b), NIXL_SUCCESS);

        // Once req_b is released, md_b_new loads cleanly.
        EXPECT_EQ(local_agent_->releaseXferReq(req_b), NIXL_SUCCESS);
        EXPECT_EQ(local_agent_->loadRemoteMD(md_b_new, peer), NIXL_SUCCESS);

        // 2. nixlDlistH pins A and B; releasing dlist while makeXferReq(B) stays alive
        //    unpins A immediately while keeping B pinned until releaseXferReq!
        nixlDlistH *local_dlist = nullptr, *remote_dlist = nullptr;
        ASSERT_EQ(local_agent_->prepXferDlist(local_xfer, local_dlist, &local_opts), NIXL_SUCCESS);
        ASSERT_EQ(local_agent_->prepXferDlist(peer, xfer_ab, remote_dlist, &local_opts),
                  NIXL_SUCCESS);

        md_a_new = makeReplacementBlob(reg_a);
        md_b_new = makeReplacementBlob(reg_b);
        {
            const LogIgnoreGuard lig1("remote descriptor overlaps active descriptor");
            const LogIgnoreGuard lig2("with status NIXL_ERR_NOT_ALLOWED");
            EXPECT_EQ(local_agent_->loadRemoteMD(md_a_new, peer), NIXL_ERR_NOT_ALLOWED);
        }

        nixlXferReqH *prepped_req_b = nullptr;
        const std::vector<int> local_idx{0}, remote_idx_b{1};
        ASSERT_EQ(local_agent_->makeXferReq(NIXL_READ,
                                            *local_dlist,
                                            local_idx,
                                            *remote_dlist,
                                            remote_idx_b,
                                            prepped_req_b,
                                            &local_opts),
                  NIXL_SUCCESS);
        ASSERT_EQ(local_agent_->releasedDlistH(remote_dlist), NIXL_SUCCESS);
        ASSERT_EQ(local_agent_->releasedDlistH(local_dlist), NIXL_SUCCESS);

        // A was only in remote_dlist, so A is now idle and replaceable; B is still pinned!
        EXPECT_EQ(local_agent_->loadRemoteMD(md_a_new, peer), NIXL_SUCCESS);
        {
            const LogIgnoreGuard lig1("remote descriptor overlaps active descriptor");
            const LogIgnoreGuard lig2("with status NIXL_ERR_NOT_ALLOWED");
            EXPECT_EQ(local_agent_->loadRemoteMD(md_b_new, peer), NIXL_ERR_NOT_ALLOWED);
        }
        EXPECT_EQ(local_agent_->releaseXferReq(prepped_req_b), NIXL_SUCCESS);
        EXPECT_EQ(local_agent_->loadRemoteMD(md_b_new, peer), NIXL_SUCCESS);

        // 3. nixlMemViewH pins B until releaseMemView!
        nixl_remote_dlist_t mvh_dlist(DRAM_SEG);
        mvh_dlist.addDesc(nixlRemoteDesc(addr_b, len, 0, peer));
        nixlMemViewH mvh = nullptr;
        ASSERT_EQ(local_agent_->prepMemView(mvh_dlist, mvh, &local_opts), NIXL_SUCCESS);

        md_a_new = makeReplacementBlob(reg_a);
        md_b_new = makeReplacementBlob(reg_b);
        EXPECT_EQ(local_agent_->loadRemoteMD(md_a_new, peer), NIXL_SUCCESS);
        {
            const LogIgnoreGuard lig1("remote descriptor overlaps active descriptor");
            const LogIgnoreGuard lig2("with status NIXL_ERR_NOT_ALLOWED");
            EXPECT_EQ(local_agent_->loadRemoteMD(md_b_new, peer), NIXL_ERR_NOT_ALLOWED);
        }
        local_agent_->releaseMemView(mvh);
        EXPECT_EQ(local_agent_->loadRemoteMD(md_b_new, peer), NIXL_SUCCESS);

        EXPECT_EQ(remote_agent_->deregisterMem(reg_a, &remote_opts), NIXL_SUCCESS);
        EXPECT_EQ(remote_agent_->deregisterMem(reg_b, &remote_opts), NIXL_SUCCESS);
        EXPECT_EQ(local_agent_->deregisterMem(local_reg, &local_opts), NIXL_SUCCESS);
    }

    TEST_F(dualAgentBridgeFixture, RollbackRestoresEvictedDescriptorWhenBackendLoadFails) {
        nixl_b_params_t local_params, remote_params;
        nixlBackendH *local_backend = nullptr, *remote_backend = nullptr;
        ASSERT_EQ(local_agent_helper_->createBackendWithGMock(local_params, local_backend),
                  NIXL_SUCCESS);
        ASSERT_EQ(remote_agent_helper_->createBackendWithGMock(remote_params, remote_backend),
                  NIXL_SUCCESS);

        auto &local_engine = local_agent_helper_->getGMockEngine();
        auto &remote_engine = remote_agent_helper_->getGMockEngine();

        int rkey_epoch = 0;
        ON_CALL(remote_engine, getPublicData(testing::_, testing::_))
            .WillByDefault([&](const nixlBackendMD *, std::string &str) {
                str = "rkey_rb_" + std::to_string(++rkey_epoch);
                return NIXL_SUCCESS;
            });

        constexpr uintptr_t base = 0x400000;
        constexpr size_t len = 1024;
        nixl_opt_args_t remote_opts;
        remote_opts.backends.push_back(remote_backend);
        remote_opts.includeConnInfo = true;

        nixl_reg_dlist_t reg(DRAM_SEG);
        reg.addDesc(nixlBlobDesc(base, len, 0));
        ASSERT_EQ(remote_agent_->registerMem(reg, &remote_opts), NIXL_SUCCESS);

        std::string md_v1, md_v2, peer;
        ASSERT_EQ(remote_agent_->getLocalPartialMD(reg, md_v1, &remote_opts), NIXL_SUCCESS);

        nixlBackendMD md_old(false), md_restored(false);
        EXPECT_CALL(local_engine, loadRemoteMD(testing::_, DRAM_SEG, remote_agent_name, testing::_))
            .WillOnce(
                testing::DoAll(testing::SetArgReferee<3>(&md_old), testing::Return(NIXL_SUCCESS)));
        ASSERT_EQ(local_agent_->loadRemoteMD(md_v1, peer), NIXL_SUCCESS);

        ASSERT_EQ(remote_agent_->deregisterMem(reg, &remote_opts), NIXL_SUCCESS);
        ASSERT_EQ(remote_agent_->registerMem(reg, &remote_opts), NIXL_SUCCESS);
        ASSERT_EQ(remote_agent_->getLocalPartialMD(reg, md_v2), NIXL_SUCCESS);

        // Replacement unloads md_old, fails unpacking v2, and rolls back by restoring v1!
        {
            testing::InSequence seq;
            EXPECT_CALL(local_engine, unloadMD(&md_old)).WillOnce(testing::Return(NIXL_SUCCESS));
            EXPECT_CALL(local_engine,
                        loadRemoteMD(testing::Field(&nixlBlobDesc::metaInfo, "rkey_rb_2"),
                                     DRAM_SEG,
                                     remote_agent_name,
                                     testing::_))
                .WillOnce(testing::Return(NIXL_ERR_BACKEND));
            EXPECT_CALL(local_engine,
                        loadRemoteMD(testing::Field(&nixlBlobDesc::metaInfo, "rkey_rb_1"),
                                     DRAM_SEG,
                                     remote_agent_name,
                                     testing::_))
                .WillOnce(testing::DoAll(testing::SetArgReferee<3>(&md_restored),
                                         testing::Return(NIXL_SUCCESS)));
        }
        {
            const LogIgnoreGuard lig("with status NIXL_ERR_BACKEND");
            EXPECT_EQ(local_agent_->loadRemoteMD(md_v2, peer), NIXL_ERR_BACKEND);
        }

        nixl_xfer_dlist_t query(DRAM_SEG);
        query.addDesc(nixlBasicDesc(base, len, 0));
        EXPECT_EQ(local_agent_->checkRemoteMD(remote_agent_name, query), NIXL_SUCCESS);

        EXPECT_CALL(local_engine, unloadMD(&md_restored)).WillOnce(testing::Return(NIXL_SUCCESS));
        EXPECT_EQ(local_agent_->invalidateRemoteMD(remote_agent_name), NIXL_SUCCESS);
        EXPECT_EQ(remote_agent_->deregisterMem(reg, &remote_opts), NIXL_SUCCESS);
    }

} // namespace agent
} // namespace gtest
