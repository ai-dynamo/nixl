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
#include "common/hw_info.h"
#include "common/nixl_time.h"
#include "common/scoped_fd.h"
#include "nixl.h"
#include "plugin_manager.h"
#include "serdes/serdes.h"
#include "tracing/core/trace.h"
#include "tracing/core/trace_context.h"
#include "transfer_request.h"
#include "ucx_backend.h"
#include "ucx_trace_peer.h"
#include "unit/allocation_counter.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

extern "C" char **environ;

namespace {

using span_record_t = std::vector<std::string>;
using ucx_trace_peer::address;
using ucx_trace_peer::agentConfig;
using ucx_trace_peer::buffer_size;
using ucx_trace_peer::efa_warning;
using ucx_trace_peer::poll_interval;
using ucx_trace_peer::receiver_name;
using ucx_trace_peer::sender_name;
using ucx_trace_peer::tagged_msg;
using ucx_trace_peer::untagged_msg;
using ucx_trace_peer::wait_timeout;

constexpr int wait_timeout_ms = static_cast<int>(std::chrono::milliseconds(wait_timeout).count());
constexpr const char *target_name = "target";
constexpr const char *unsampled_name = "unsampled";
constexpr const char *untraced_name = "untraced";
constexpr const char *unsplit_name = "unsplit";
constexpr const char *default_engine_name = "default_engine";
constexpr size_t split_desc_count = 2;
constexpr std::array<const char *, 5> sender_phases{"nixl::submit",
                                                    "nixl::wire.submitted",
                                                    "nixl::wire.completed",
                                                    "nixl::notif.sent",
                                                    "nixl::wire.inflight.write"};
constexpr std::uint64_t tagged_request_id = 0x8090a0b0c0d0e0f0;
constexpr std::uint64_t tagged_execution = 0x0102030405060708;
constexpr std::string_view tagged_request_bytes =
    "\xf0\xe0\xd0\xc0\xb0\xa0\x90\x80\x08\x07\x06\x05\x04\x03\x02\x01";

[[nodiscard]] nixl::trace::TraceContext
drawContext(double sample_ratio) {
    const nixl::trace::CompositeTracer tracer{
        std::vector<std::unique_ptr<nixl::trace::TraceBackend>>{}, sample_ratio};
    return nixl::trace::generateRequestIdentity(&tracer).context;
}

[[nodiscard]] std::string
olderSenderNotif(const std::string &agent, const std::string &msg) {
    nixlSerDes ser_des;
    ser_des.addStr("name", agent);
    ser_des.addStr("msg", msg);
    return ser_des.exportStr();
}

[[nodiscard]] std::string
handBuiltNotif(const std::vector<std::pair<std::string, std::string>> &tags) {
    nixlSerDes ser_des;
    ser_des.addStr("name", sender_name);
    ser_des.addStr("msg", "msg");
    for (const auto &[tag, value] : tags) {
        ser_des.addStr(tag, value);
    }
    return ser_des.exportStr();
}

[[nodiscard]] std::string
encodedRecord(const nixl::trace::TraceContext &context) {
    std::array<std::uint8_t, nixl::trace::traceContextWireSize> record{};
    const size_t size = nixl::trace::encodeTraceContext(context, record).value_or(0);
    return std::string(record.begin(), record.begin() + size);
}

class recordingSink final : public nixlBackendTraceSink {
public:
    struct receivedNotif {
        nixl::trace::TraceIdentity identity;
        std::string baggage;
    };

    void
    recordPhase(nixl_trace_phase_t,
                nixlTime::us_t,
                const nixl::trace::TraceIdentity &,
                std::span<const nixlBackendTraceAttr>,
                std::string_view) noexcept override {}

    void
    recordSpan(nixl_trace_span_t,
               nixl_xfer_op_t,
               nixlTime::us_t,
               nixlTime::us_t,
               const nixl::trace::TraceIdentity &,
               std::span<const nixlBackendTraceAttr>,
               std::string_view) noexcept override {}

    [[nodiscard]] const nixl::trace::TraceIdentity *
    currentIdentity() const noexcept override {
        return nullptr;
    }

    [[nodiscard]] std::string_view
    currentBaggage() const noexcept override {
        return {};
    }

    void
    writeTraceTags(nixlSerDes &ser_des,
                   const nixl::trace::TraceIdentity &identity,
                   std::string_view baggage) const override {
        nixl::trace::encodeTraceTags(ser_des, identity, baggage);
    }

    [[nodiscard]] std::size_t
    traceTagsSize(const nixl::trace::TraceIdentity &identity,
                  std::string_view baggage) const noexcept override {
        return nixl::trace::encodedTraceTagsSize(identity, baggage);
    }

    void
    recordNotifReceived(nixlSerDes &ser_des, std::string_view) noexcept override {
        const auto tags = nixl::trace::decodeTraceTags(ser_des);
        if (tags && tags->identity.context.sampled()) {
            received = receivedNotif{tags->identity, std::string(tags->baggage)};
        }
    }

    void
    recordFailedPhase(nixl_trace_phase_t,
                      nixlTime::us_t,
                      const nixl::trace::TraceIdentity &,
                      nixl_status_t) noexcept override {}

    std::optional<receivedNotif> received;
};

[[nodiscard]] std::string
tracedNotif(const nixl::trace::TraceIdentity &identity, std::string_view baggage = {}) {
    recordingSink sink;
    return nixl::ucx::serializeNotif(
        sender_name, "msg", nixlBackendPostTrace{&sink, identity, baggage});
}

[[nodiscard]] bool
awaitBytes(int fd, void *data, size_t size) {
    pollfd pfd{fd, POLLIN, 0};
    return (::poll(&pfd, 1, wait_timeout_ms) > 0) &&
        (::read(fd, data, size) == static_cast<ssize_t>(size));
}

[[nodiscard]] nixlAgentConfig
idleConfig() {
    nixlAgentConfig cfg;
    cfg.useProgThread = false;
    return cfg;
}

[[nodiscard]] std::string
idleTargetTls() {
    return (nixl::hwInfo::instance().numNvidiaGpus == 0) ? "tcp" : "tcp,cuda_copy";
}

[[nodiscard]] nixl_b_params_t
threadPoolParams() {
    return {{"num_threads", "2"}, {"split_batch_size", std::to_string(split_desc_count)}};
}

enum class completionPoll { sleeping, spinning };

[[nodiscard]] nixl_status_t
awaitCompletion(nixlAgent &agent,
                nixlXferReqH *req,
                nixl_status_t status,
                completionPoll poll = completionPoll::sleeping) {
    const auto deadline = std::chrono::steady_clock::now() + wait_timeout;
    while ((status == NIXL_IN_PROG) && (std::chrono::steady_clock::now() < deadline)) {
        if (poll == completionPoll::sleeping) {
            std::this_thread::sleep_for(poll_interval);
        }
        status = agent.getXferStatus(req);
    }
    return status;
}

void
writeToSelf(const std::string &name,
            const nixl_b_params_t &backend_params,
            size_t desc_count,
            const std::vector<std::optional<std::string>> &post_notifs,
            std::vector<nixl::trace::TraceContext> &contexts,
            std::uint64_t &request_id,
            const nixlAgentConfig &config = agentConfig(),
            completionPoll poll = completionPoll::sleeping,
            const nixl_blob_t &baggage = {}) {
    const gtest::LogIgnoreGuard efa(efa_warning);
    nixlAgent agent(name, config);
    nixlBackendH *backend = nullptr;
    ASSERT_EQ(agent.createBackend("UCX", backend_params, backend), NIXL_SUCCESS);
    const std::vector<char> src_buffer(desc_count * buffer_size, 'x');
    const std::vector<char> dst_buffer(desc_count * buffer_size);
    nixl_reg_dlist_t regs(DRAM_SEG);
    regs.addDesc(nixlBlobDesc(address(src_buffer), src_buffer.size(), 0));
    regs.addDesc(nixlBlobDesc(address(dst_buffer), dst_buffer.size(), 0));
    ASSERT_EQ(agent.registerMem(regs), NIXL_SUCCESS);

    nixl_xfer_dlist_t src(DRAM_SEG);
    nixl_xfer_dlist_t dst(DRAM_SEG);
    for (size_t i = 0; i < desc_count; ++i) {
        src.addDesc(nixlBasicDesc(address(src_buffer) + i * buffer_size, buffer_size, 0));
        dst.addDesc(nixlBasicDesc(address(dst_buffer) + i * buffer_size, buffer_size, 0));
    }
    nixlXferReqH *req = nullptr;
    ASSERT_EQ(agent.createXferReq(NIXL_WRITE, src, dst, name, req), NIXL_SUCCESS);
    request_id = *req->traceable().requestIdentity().requestId;
    for (const auto &notif : post_notifs) {
        nixl_opt_args_t params;
        params.notif = notif;
        params.trace.baggage = baggage;
        ASSERT_EQ(awaitCompletion(agent, req, agent.postXferReq(req, &params), poll), NIXL_SUCCESS);
        contexts.push_back(req->traceable().postIdentity().context);
    }
    const auto notifying_posts = static_cast<size_t>(std::ranges::count_if(
        post_notifs, [](const std::optional<std::string> &notif) { return notif.has_value(); }));
    nixl_notifs_t notifs;
    const auto deadline = std::chrono::steady_clock::now() + wait_timeout;
    while ((notifs[name].size() < notifying_posts) &&
           (std::chrono::steady_clock::now() < deadline)) {
        ASSERT_EQ(agent.getNotifs(notifs), NIXL_SUCCESS);
        std::this_thread::sleep_for(poll_interval);
    }
    ASSERT_EQ(notifs[name].size(), notifying_posts);
    ASSERT_EQ(agent.releaseXferReq(req), NIXL_SUCCESS);
    ASSERT_EQ(agent.deregisterMem(regs), NIXL_SUCCESS);
}

[[nodiscard]] std::size_t
allocationsPerNotifications(
    const std::string &name,
    size_t warmup,
    size_t measured,
    const nixl_blob_t &trace_parent,
    const nixlAgentConfig &config = idleConfig(),
    gtest::AllocationCounter::scope counted = gtest::AllocationCounter::scope::thread) {
    const gtest::LogIgnoreGuard efa(efa_warning);
    nixlAgent agent(name, config);
    nixlBackendH *backend = nullptr;
    EXPECT_EQ(agent.createBackend("UCX", {}, backend), NIXL_SUCCESS);
    nixl_opt_args_t params;
    params.trace.context = trace_parent;
    nixl_notifs_t notifs;
    const auto run = [&](size_t notifications) {
        for (size_t i = 0; i < notifications; ++i) {
            ASSERT_EQ(agent.genNotif(name, tagged_msg, &params), NIXL_SUCCESS);
            notifs.clear();
            ASSERT_EQ(agent.getNotifs(notifs), NIXL_SUCCESS);
            const auto deadline = std::chrono::steady_clock::now() + wait_timeout;
            while (!notifs.contains(name) && (std::chrono::steady_clock::now() < deadline)) {
                std::this_thread::sleep_for(poll_interval);
                ASSERT_EQ(agent.getNotifs(notifs), NIXL_SUCCESS);
            }
            ASSERT_TRUE(notifs.contains(name));
        }
    };
    run(warmup);
    const gtest::AllocationCounter allocations(counted);
    run(measured);
    return allocations.count();
}

[[nodiscard]] bool
addNvtxPluginDirectory() {
    const std::string nvtx_dir = std::string(BUILD_DIR) + "/src/plugins/tracing/nvtx";
    if (!std::filesystem::exists(nvtx_dir)) {
        return false;
    }
    const gtest::LogIgnoreGuard registered("Plugin directory already registered");
    nixlPluginManager::getInstance().addPluginDirectory(nvtx_dir);
    return true;
}

[[nodiscard]] std::size_t
allocationsPerRequests(
    const std::string &name,
    size_t warmup,
    size_t measured,
    bool notify,
    const nixl_blob_t &trace_parent,
    const nixlAgentConfig &config = idleConfig(),
    const nixl_b_params_t &backend_params = {},
    size_t desc_count = 1,
    gtest::AllocationCounter::scope counted = gtest::AllocationCounter::scope::thread) {
    const gtest::LogIgnoreGuard efa(efa_warning);
    nixlAgent agent(name, config);
    nixlBackendH *backend = nullptr;
    EXPECT_EQ(agent.createBackend("UCX", backend_params, backend), NIXL_SUCCESS);
    const std::vector<char> src_buffer(desc_count * buffer_size, 'x');
    const std::vector<char> dst_buffer(desc_count * buffer_size);
    nixl_reg_dlist_t regs(DRAM_SEG);
    regs.addDesc(nixlBlobDesc(address(src_buffer), src_buffer.size(), 0));
    regs.addDesc(nixlBlobDesc(address(dst_buffer), dst_buffer.size(), 0));
    EXPECT_EQ(agent.registerMem(regs), NIXL_SUCCESS);
    nixl_xfer_dlist_t src(DRAM_SEG);
    nixl_xfer_dlist_t dst(DRAM_SEG);
    for (size_t i = 0; i < desc_count; ++i) {
        src.addDesc(nixlBasicDesc(address(src_buffer) + i * buffer_size, buffer_size, 0));
        dst.addDesc(nixlBasicDesc(address(dst_buffer) + i * buffer_size, buffer_size, 0));
    }

    nixl_opt_args_t creation;
    creation.trace.context = trace_parent;
    nixl_opt_args_t params;
    params.trace.context = trace_parent;
    if (notify) {
        params.notif = tagged_msg;
    }
    nixl_notifs_t notifs;
    const auto run = [&](size_t requests) {
        for (size_t i = 0; i < requests; ++i) {
            nixlXferReqH *req = nullptr;
            ASSERT_EQ(agent.createXferReq(NIXL_WRITE, src, dst, name, req, &creation),
                      NIXL_SUCCESS);
            ASSERT_EQ(awaitCompletion(agent, req, agent.postXferReq(req, &params)), NIXL_SUCCESS);
            ASSERT_EQ(agent.releaseXferReq(req), NIXL_SUCCESS);
            notifs.clear();
            ASSERT_EQ(agent.getNotifs(notifs), NIXL_SUCCESS);
            const auto deadline = std::chrono::steady_clock::now() + wait_timeout;
            while (notify && !notifs.contains(name) &&
                   (std::chrono::steady_clock::now() < deadline)) {
                std::this_thread::sleep_for(poll_interval);
                ASSERT_EQ(agent.getNotifs(notifs), NIXL_SUCCESS);
            }
            ASSERT_EQ(notifs.contains(name), notify);
        }
    };
    run(warmup);
    const gtest::AllocationCounter allocations(counted);
    run(measured);
    const std::size_t count = allocations.count();
    EXPECT_EQ(agent.deregisterMem(regs), NIXL_SUCCESS);
    return count;
}

[[nodiscard]] std::size_t
allocationsPerPost(nixlAgent &agent,
                   const std::string &name,
                   const nixl_xfer_dlist_t &src,
                   const nixl_xfer_dlist_t &dst,
                   size_t warmup,
                   size_t measured,
                   bool reuse) {
    nixlXferReqH *reused = nullptr;
    if (reuse) {
        EXPECT_EQ(agent.createXferReq(NIXL_WRITE, src, dst, name, reused), NIXL_SUCCESS);
    }
    std::size_t count = 0;
    const auto run = [&](size_t posts, bool counting) {
        for (size_t i = 0; i < posts; ++i) {
            nixlXferReqH *req = reused;
            if (!reuse) {
                ASSERT_EQ(agent.createXferReq(NIXL_WRITE, src, dst, name, req), NIXL_SUCCESS);
            }
            {
                const gtest::AllocationCounter allocations(
                    gtest::AllocationCounter::scope::process);
                ASSERT_EQ(
                    awaitCompletion(agent, req, agent.postXferReq(req), completionPoll::spinning),
                    NIXL_SUCCESS);
                if (counting) {
                    count += allocations.count();
                }
            }
            if (!reuse) {
                ASSERT_EQ(agent.releaseXferReq(req), NIXL_SUCCESS);
            }
        }
    };
    run(warmup, false);
    run(measured, true);
    if (reuse) {
        EXPECT_EQ(agent.releaseXferReq(reused), NIXL_SUCCESS);
    }
    return count;
}

template<typename afterPostType>
void
writeToIdleTarget(const nixl_b_params_t &sender_params,
                  size_t desc_count,
                  nixl::trace::TraceContext &context,
                  std::uint64_t &request_id,
                  afterPostType &&after_post) {
    gtest::ScopedEnv tls;
    tls.addVar("UCX_TLS", idleTargetTls());
    const gtest::LogIgnoreGuard efa(efa_warning);
    std::optional<nixlAgent> target(std::in_place, target_name, idleConfig());
    nixlBackendH *target_backend = nullptr;
    ASSERT_EQ(target->createBackend("UCX", {}, target_backend), NIXL_SUCCESS);
    const std::vector<char> dst_buffer(desc_count * buffer_size);
    nixl_reg_dlist_t target_regs(DRAM_SEG);
    target_regs.addDesc(nixlBlobDesc(address(dst_buffer), dst_buffer.size(), 0));
    ASSERT_EQ(target->registerMem(target_regs), NIXL_SUCCESS);
    std::string target_md;
    ASSERT_EQ(target->getLocalMD(target_md), NIXL_SUCCESS);

    nixlAgent sender(sender_name, agentConfig());
    nixlBackendH *sender_backend = nullptr;
    ASSERT_EQ(sender.createBackend("UCX", sender_params, sender_backend), NIXL_SUCCESS);
    const std::vector<char> src_buffer(dst_buffer.size(), 'x');
    nixl_reg_dlist_t sender_regs(DRAM_SEG);
    sender_regs.addDesc(nixlBlobDesc(address(src_buffer), src_buffer.size(), 0));
    ASSERT_EQ(sender.registerMem(sender_regs), NIXL_SUCCESS);
    std::string loaded_name;
    ASSERT_EQ(sender.loadRemoteMD(target_md, loaded_name), NIXL_SUCCESS);

    nixl_xfer_dlist_t src(DRAM_SEG);
    nixl_xfer_dlist_t dst(DRAM_SEG);
    for (size_t i = 0; i < desc_count; ++i) {
        src.addDesc(nixlBasicDesc(address(src_buffer) + i * buffer_size, buffer_size, 0));
        dst.addDesc(nixlBasicDesc(address(dst_buffer) + i * buffer_size, buffer_size, 0));
    }
    nixlXferReqH *req = nullptr;
    ASSERT_EQ(sender.createXferReq(NIXL_WRITE, src, dst, target_name, req), NIXL_SUCCESS);
    ASSERT_EQ(sender.postXferReq(req), NIXL_IN_PROG);
    nixl_xfer_trace_info_t info{};
    ASSERT_EQ(sender.getXferTraceInfo(req, info), NIXL_SUCCESS);
    request_id = info.requestId;
    const auto post_context = nixl::trace::parseTraceparent(info.traceparent);
    ASSERT_TRUE(post_context.has_value());
    context = *post_context;
    ASSERT_NO_FATAL_FAILURE(after_post(sender, target, req));
    ASSERT_EQ(sender.invalidateRemoteMD(target_name), NIXL_SUCCESS);
    ASSERT_EQ(sender.deregisterMem(sender_regs), NIXL_SUCCESS);
    if (target) {
        ASSERT_EQ(target->deregisterMem(target_regs), NIXL_SUCCESS);
    }
}

[[nodiscard]] std::optional<std::string>
pluginDirsArg() {
    std::ifstream cmdline("/proc/self/cmdline", std::ios::binary);
    for (std::string arg; std::getline(cmdline, arg, '\0');) {
        if (arg.starts_with("--tests_plugin_dirs=")) {
            return arg;
        }
    }
    return std::nullopt;
}

[[nodiscard]] std::vector<span_record_t>
recordedSpans(const std::filesystem::path &path, std::string_view agent) {
    std::vector<span_record_t> spans;
    std::ifstream file(path);
    for (std::string line; std::getline(file, line);) {
        std::istringstream fields(line);
        span_record_t span{std::istream_iterator<std::string>(fields),
                           std::istream_iterator<std::string>()};
        if ((span.size() >= 2) && (span[0] == agent)) {
            spans.push_back(std::move(span));
        }
    }
    return spans;
}

[[nodiscard]] std::ptrdiff_t
recordIndex(const std::vector<span_record_t> &spans, std::string_view name, size_t execution) {
    const std::string attr = "nixl.xfer_execution=" + std::to_string(execution);
    const auto it = std::ranges::find_if(spans, [&](const span_record_t &span) {
        return (span[1] == name) && (std::ranges::find(span, attr) != span.end());
    });
    return (it == spans.end()) ? -1 : std::distance(spans.begin(), it);
}

[[nodiscard]] std::string
parentField(const nixl::trace::TraceContext &parent) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string field = "parent=";
    for (const std::uint8_t byte : *parent.spanId) {
        field += digits[byte >> 4];
        field += digits[byte & 0x0f];
    }
    return field;
}

[[nodiscard]] std::vector<span_record_t>
recordedSpans(const std::filesystem::path &path, std::string_view agent, std::string_view name) {
    std::vector<span_record_t> spans;
    std::ifstream file(path);
    for (std::string line; std::getline(file, line);) {
        std::istringstream fields(line);
        span_record_t span{std::istream_iterator<std::string>(fields),
                           std::istream_iterator<std::string>()};
        if ((span.size() >= 2) && (span[0] == agent) && (span[1] == name)) {
            spans.push_back(std::move(span));
        }
    }
    return spans;
}

[[nodiscard]] testing::Matcher<const std::string &>
phaseEventTime(const span_record_t &span) {
    constexpr std::string_view key = "nixl.phase.timestamp_us=";
    for (const auto &field : span) {
        if (field.starts_with(key)) {
            return testing::Eq("at_us=" + field.substr(key.size()));
        }
    }
    return testing::StartsWith(std::string(key));
}

[[nodiscard]] std::uint64_t
eventTime(const span_record_t &span) {
    constexpr std::string_view key = "at_us=";
    for (const auto &field : span) {
        if (field.starts_with(key)) {
            return std::stoull(field.substr(key.size()));
        }
    }
    return 0;
}

class ucxTraceContextPropagation : public testing::Test {
protected:
    void
    SetUp() override {
        const auto prefix = std::filesystem::temp_directory_path() /
            ("nixl_trace_recorder_" + std::to_string(::getpid()));
        traceFile = prefix.string() + ".spans";
        mdFile = prefix.string() + ".md";
        receiverLog = prefix.string() + ".log";
        std::filesystem::remove(traceFile);
        std::filesystem::remove(mdFile);
        std::filesystem::remove(receiverLog);
        env.addVar("NIXL_TELEMETRY_ENABLE", "n");
        env.unsetVar("NIXL_ETCD_ENDPOINTS");
        env.unsetVar("NIXL_TCPSTORE_ENDPOINT");
        env.addVar("NIXL_TRACE_BACKENDS", "recorder");
        env.addVar("NIXL_TRACE_SAMPLE_RATIO", "1");
        env.addVar("NIXL_TEST_TRACE_FILE", traceFile.string());
    }

    void
    TearDown() override {
        if (receiverPid > 0) {
            ::kill(receiverPid, SIGKILL);
            ::waitpid(receiverPid, nullptr, 0);
        }
        std::filesystem::remove(traceFile);
        std::filesystem::remove(mdFile);
        std::filesystem::remove(receiverLog);
    }

    void
    startReceiver(int up_fd, int down_fd) {
        const auto binary = std::filesystem::read_symlink("/proc/self/exe").parent_path() /
            ucx_trace_peer::receiver_binary;
        ASSERT_TRUE(std::filesystem::exists(binary)) << binary;
        std::vector<std::string> args{binary.string()};
        if (const auto dirs = pluginDirsArg()) {
            args.push_back(*dirs);
        }
        std::vector<std::string> vars{
            std::string(ucx_trace_peer::up_fd_var) + "=" + std::to_string(up_fd),
            std::string(ucx_trace_peer::down_fd_var) + "=" + std::to_string(down_fd),
            std::string(ucx_trace_peer::md_file_var) + "=" + mdFile.string()};
        for (char **entry = environ; *entry != nullptr; ++entry) {
            const std::string_view var(*entry);
            if (!var.starts_with("GTEST_") && !var.starts_with("XML_OUTPUT_FILE=") &&
                !var.starts_with("TEST_PREMATURE_EXIT_FILE=")) {
                vars.emplace_back(var);
            }
        }
        std::vector<char *> argv;
        for (std::string &arg : args) {
            argv.push_back(arg.data());
        }
        argv.push_back(nullptr);
        std::vector<char *> envp;
        for (std::string &var : vars) {
            envp.push_back(var.data());
        }
        envp.push_back(nullptr);

        posix_spawn_file_actions_t actions;
        ASSERT_EQ(::posix_spawn_file_actions_init(&actions), 0);
        ::posix_spawn_file_actions_addopen(
            &actions, STDOUT_FILENO, receiverLog.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        ::posix_spawn_file_actions_adddup2(&actions, STDOUT_FILENO, STDERR_FILENO);
        const int rc = ::posix_spawn(
            &receiverPid, binary.c_str(), &actions, nullptr, argv.data(), envp.data());
        ::posix_spawn_file_actions_destroy(&actions);
        ASSERT_EQ(rc, 0) << std::strerror(rc);
    }

    [[nodiscard]] std::string
    receiverOutput() const {
        std::ifstream log(receiverLog);
        return "\nreceiver output:\n" + std::string(std::istreambuf_iterator<char>(log), {});
    }

    void
    expectSenderPhases(std::string_view agent,
                       const std::vector<nixl::trace::TraceContext> &contexts,
                       std::uint64_t request_id,
                       const std::vector<int> &posts,
                       const std::vector<int> &notifying_posts) const {
        ASSERT_EQ(contexts.size(), posts.size());
        ASSERT_NE(request_id, 0u);
        const std::vector<std::string> expected{"correlation=" + std::to_string(request_id),
                                                "nixl.xfer_request_id=" +
                                                    std::to_string(request_id),
                                                "nixl.backend=UCX"};
        const std::array<std::pair<const char *, std::vector<int>>, 3> expected_executions{
            {{"nixl::submit", posts},
             {"nixl::wire.submitted", posts},
             {"nixl::notif.sent", notifying_posts}}};
        for (const auto &[phase, executions] : expected_executions) {
            const auto spans = recordedSpans(traceFile, agent, phase);
            ASSERT_EQ(spans.size(), executions.size()) << phase;
            for (size_t i = 0; i < spans.size(); ++i) {
                const auto &context = contexts.at(static_cast<size_t>(executions[i] - 1));
                ASSERT_TRUE(context.sampled()) << phase;
                const std::string traceparent = nixl::trace::formatTraceparent(context);
                EXPECT_THAT(spans[i], testing::IsSupersetOf(expected)) << phase;
                EXPECT_THAT(spans[i], testing::Contains("context=" + traceparent)) << phase;
                EXPECT_THAT(
                    spans[i],
                    testing::Not(testing::Contains(testing::StartsWith("nixl.traceparent="))))
                    << phase;
                EXPECT_THAT(
                    spans[i],
                    testing::Contains("nixl.xfer_execution=" + std::to_string(executions[i])))
                    << phase;
                EXPECT_THAT(spans[i], testing::Contains(phaseEventTime(spans[i]))) << phase;
            }
        }
    }

    void
    expectWireCompletedPerPost(std::string_view agent,
                               const std::vector<nixl::trace::TraceContext> &contexts,
                               std::uint64_t request_id) const {
        const auto submitted = recordedSpans(traceFile, agent, "nixl::submit");
        const auto completed = recordedSpans(traceFile, agent, "nixl::wire.completed");
        ASSERT_EQ(submitted.size(), contexts.size());
        ASSERT_EQ(completed.size(), contexts.size());
        for (size_t i = 0; i < completed.size(); ++i) {
            const std::string traceparent = nixl::trace::formatTraceparent(contexts[i]);
            EXPECT_THAT(completed[i],
                        testing::IsSupersetOf({"correlation=" + std::to_string(request_id),
                                               "context=" + traceparent,
                                               "nixl.xfer_request_id=" + std::to_string(request_id),
                                               "nixl.xfer_execution=" + std::to_string(i + 1),
                                               std::string("nixl.backend=UCX")}));
            EXPECT_THAT(completed[i], testing::Contains(phaseEventTime(completed[i])));
            EXPECT_GE(eventTime(completed[i]), eventTime(submitted[i]));
        }
        const auto inflight = recordedSpans(traceFile, agent, "nixl::wire.inflight.write");
        ASSERT_EQ(inflight.size(), contexts.size());
        for (size_t i = 0; i < inflight.size(); ++i) {
            const std::string traceparent = nixl::trace::formatTraceparent(contexts[i]);
            EXPECT_THAT(
                inflight[i],
                testing::IsSupersetOf({"correlation=" + std::to_string(request_id),
                                       "context=" + traceparent,
                                       "start_us=" + std::to_string(eventTime(submitted[i])),
                                       "end_us=" + std::to_string(eventTime(completed[i])),
                                       "nixl.xfer_request_id=" + std::to_string(request_id),
                                       "nixl.xfer_execution=" + std::to_string(i + 1),
                                       std::string("nixl.backend=UCX")}));
        }
    }

    void
    expectWireCompletedPrecedesALatePoll(const nixl_b_params_t &sender_params,
                                         size_t desc_count) const {
        constexpr std::chrono::milliseconds late_poll{200};
        nixl::trace::TraceContext context;
        std::uint64_t request_id = 0;
        nixlTime::us_t progressed_at = 0;
        ASSERT_NO_FATAL_FAILURE(writeToIdleTarget(
            sender_params,
            desc_count,
            context,
            request_id,
            [&](nixlAgent &sender, std::optional<nixlAgent> &target, nixlXferReqH *req) {
                nixl_notifs_t notifs;
                progressed_at = nixlTime::getUs();
                const auto deadline = std::chrono::steady_clock::now() + wait_timeout;
                while (recordedSpans(traceFile, sender_name, "nixl::wire.completed").empty() &&
                       (std::chrono::steady_clock::now() < deadline)) {
                    ASSERT_EQ(target->getNotifs(notifs), NIXL_SUCCESS);
                    std::this_thread::sleep_for(poll_interval);
                }
                ASSERT_EQ(recordedSpans(traceFile, sender_name, "nixl::wire.completed").size(), 1u);
                std::this_thread::sleep_for(late_poll);
                ASSERT_EQ(awaitCompletion(sender, req, sender.getXferStatus(req)), NIXL_SUCCESS);
                ASSERT_EQ(sender.releaseXferReq(req), NIXL_SUCCESS);
            }));
        const auto completed = recordedSpans(traceFile, sender_name, "nixl::wire.completed");
        ASSERT_EQ(completed.size(), 1u);
        const std::string traceparent = nixl::trace::formatTraceparent(context);
        EXPECT_THAT(completed[0],
                    testing::IsSupersetOf({"context=" + traceparent,
                                           "nixl.xfer_request_id=" + std::to_string(request_id),
                                           std::string("nixl.xfer_execution=1")}));
        EXPECT_GE(eventTime(completed[0]), progressed_at);
        EXPECT_EQ(recordedSpans(traceFile, sender_name, "nixl::wire.inflight.write").size(), 1u);
        const auto observed = recordedSpans(traceFile, sender_name, "nixl::xfer.complete");
        ASSERT_EQ(observed.size(), 1u);
        EXPECT_GE(eventTime(observed[0]),
                  eventTime(completed[0]) + std::chrono::microseconds(late_poll).count());
    }

    void
    expectWireCompletedAfterARefusedRelease(const nixl_b_params_t &sender_params,
                                            size_t desc_count) const {
        nixl::trace::TraceContext context;
        std::uint64_t request_id = 0;
        ASSERT_NO_FATAL_FAILURE(writeToIdleTarget(
            sender_params,
            desc_count,
            context,
            request_id,
            [](nixlAgent &sender, std::optional<nixlAgent> &target, nixlXferReqH *req) {
                ASSERT_EQ(sender.releaseXferReq(req), NIXL_ERR_REPOST_ACTIVE);
                nixl_notifs_t notifs;
                nixl_status_t status = NIXL_IN_PROG;
                const auto deadline = std::chrono::steady_clock::now() + wait_timeout;
                while (((status = sender.getXferStatus(req)) == NIXL_IN_PROG) &&
                       (std::chrono::steady_clock::now() < deadline)) {
                    ASSERT_EQ(target->getNotifs(notifs), NIXL_SUCCESS);
                    std::this_thread::sleep_for(poll_interval);
                }
                ASSERT_EQ(status, NIXL_SUCCESS);
                ASSERT_EQ(sender.releaseXferReq(req), NIXL_SUCCESS);
            }));
        expectSenderPhases(sender_name, {context}, request_id, {1}, {});
        EXPECT_EQ(recordedSpans(traceFile, sender_name, "nixl::wire.completed").size(), 1u);
        EXPECT_EQ(recordedSpans(traceFile, sender_name, "nixl::wire.inflight.write").size(), 1u);
        EXPECT_EQ(recordedSpans(traceFile, sender_name, "nixl::xfer.complete").size(), 1u);
        EXPECT_TRUE(recordedSpans(traceFile, sender_name, "nixl::xfer.error").empty());
        const auto releases = recordedSpans(traceFile, sender_name, "nixl::releaseXferReq");
        ASSERT_EQ(releases.size(), 2u);
        EXPECT_THAT(releases[0],
                    testing::Contains("nixl.status=" + std::to_string(NIXL_ERR_REPOST_ACTIVE)));
        EXPECT_THAT(releases[1], testing::Contains("nixl.status=" + std::to_string(NIXL_SUCCESS)));
    }

    gtest::ScopedEnv env;
    std::filesystem::path traceFile;
    std::filesystem::path mdFile;
    std::filesystem::path receiverLog;
    pid_t receiverPid = -1;
};

} // namespace

TEST(SerDesProbe, PeekBufLenNeitherConsumesNorLogs) {
    nixlSerDes writer;
    writer.addStr("first", "1");
    writer.addStr("other", "22");
    nixlSerDes reader;
    ASSERT_EQ(reader.importStr(writer.exportStr()), NIXL_SUCCESS);
    const size_t problems = gtest::LogProblemCounter::getProblemCount();

    EXPECT_FALSE(reader.peekBufLen("other").has_value());
    EXPECT_EQ(reader.peekBufLen("first"), 1u);
    EXPECT_EQ(reader.getStr("first"), "1");
    EXPECT_EQ(reader.peekBufLen("other"), 2u);
    EXPECT_EQ(reader.getStr("other"), "22");
    EXPECT_FALSE(reader.peekBufLen("other").has_value());
    EXPECT_EQ(gtest::LogProblemCounter::getProblemCount(), problems);
}

TEST(SerDesProbe, PeekBufLenReportsEmptyValuesAndRejectsTruncatedOnes) {
    nixlSerDes writer;
    writer.addStr("empty", "");
    writer.addStr("value", "12345");
    const std::string complete = writer.exportStr();
    nixlSerDes reader;
    ASSERT_EQ(reader.importStr(complete.substr(0, complete.size() - 2)), NIXL_SUCCESS);
    const size_t problems = gtest::LogProblemCounter::getProblemCount();

    EXPECT_EQ(reader.peekBufLen("empty"), 0u);
    char unused;
    ASSERT_EQ(reader.getBuf("empty", &unused, 0), NIXL_SUCCESS);
    EXPECT_FALSE(reader.peekBufLen("value").has_value());
    EXPECT_EQ(gtest::LogProblemCounter::getProblemCount(), problems);
}

TEST(UcxTraceContextWire, OlderReceiverStillReadsTheMessage) {
    const auto context = drawContext(1.0);
    nixlSerDes older_receiver;
    ASSERT_EQ(older_receiver.importStr(tracedNotif(
                  {context, nixl::trace::RequestId{tagged_request_id}, tagged_execution})),
              NIXL_SUCCESS);

    EXPECT_EQ(older_receiver.getStr("name"), sender_name);
    EXPECT_EQ(older_receiver.getStr("msg"), "msg");
}

TEST(UcxTraceContextWire, UnsampledRequestWritesNoContextBytes) {
    auto unsampled = drawContext(1.0);
    unsampled.flags = 0x02;
    ASSERT_TRUE(unsampled.valid());
    ASSERT_FALSE(unsampled.sampled());

    EXPECT_EQ(tracedNotif({unsampled, nixl::trace::RequestId{tagged_request_id}, tagged_execution}),
              olderSenderNotif(sender_name, "msg"));
    EXPECT_EQ(tracedNotif({{}, nixl::trace::RequestId{tagged_request_id}, tagged_execution}),
              olderSenderNotif(sender_name, "msg"));
}

TEST(UcxTraceContextWire, SampledContextRoundTrips) {
    const auto context = drawContext(1.0);
    recordingSink sink;
    const auto notif = nixl::ucx::deserializeNotif(
        tracedNotif({context, nixl::trace::RequestId{tagged_request_id}, tagged_execution}), &sink);

    EXPECT_EQ(notif.agent, sender_name);
    EXPECT_EQ(notif.msg, "msg");
    ASSERT_TRUE(sink.received.has_value());
    EXPECT_EQ(sink.received->identity.context, context);
    EXPECT_EQ(*sink.received->identity.requestId, tagged_request_id);
    EXPECT_EQ(sink.received->identity.execution, tagged_execution);
}

TEST(UcxTraceContextWire, SampledBaggageRoundTrips) {
    const auto context = drawContext(1.0);
    recordingSink sink;
    const auto notif = nixl::ucx::deserializeNotif(
        tracedNotif({context, nixl::trace::RequestId{tagged_request_id}, tagged_execution},
                    "tenant=a,job=7"),
        &sink);

    EXPECT_EQ(notif.msg, "msg");
    ASSERT_TRUE(sink.received.has_value());
    EXPECT_EQ(sink.received->baggage, "tenant=a,job=7");
}

TEST(UcxTraceContextWire, UnsampledRequestWritesNoBaggage) {
    auto unsampled = drawContext(1.0);
    unsampled.flags = 0x02;
    ASSERT_TRUE(unsampled.valid());
    ASSERT_FALSE(unsampled.sampled());

    EXPECT_EQ(tracedNotif({unsampled, nixl::trace::RequestId{tagged_request_id}, tagged_execution},
                          "tenant=a"),
              olderSenderNotif(sender_name, "msg"));
}

TEST(UcxTraceContextWire, BaggageNixlCannotCarryIsDropped) {
    const std::string record = encodedRecord(drawContext(1.0));
    for (const std::string &baggage :
         {std::string(nixl::trace::maxBaggageSize + 1, 'k'), std::string("tab\there")}) {
        recordingSink sink;
        const auto notif = nixl::ucx::deserializeNotif(
            handBuiltNotif({{"tctx", record}, {"tbag", baggage}}), &sink);
        EXPECT_EQ(notif.msg, "msg");
        ASSERT_TRUE(sink.received.has_value());
        EXPECT_TRUE(sink.received->baggage.empty());
    }
}

TEST(UcxTraceContextWire, OlderReceiverStillReadsABaggagedMessage) {
    nixlSerDes older_receiver;
    ASSERT_EQ(older_receiver.importStr(tracedNotif(
                  {drawContext(1.0), nixl::trace::RequestId{tagged_request_id}, tagged_execution},
                  "tenant=a")),
              NIXL_SUCCESS);

    EXPECT_EQ(older_receiver.getStr("name"), sender_name);
    EXPECT_EQ(older_receiver.getStr("msg"), "msg");
}

TEST(UcxTraceContextWire, RequestTagHoldsTheIdThenTheExecutionLittleEndian) {
    const auto context = drawContext(1.0);

    EXPECT_EQ(tracedNotif({context, nixl::trace::RequestId{tagged_request_id}, tagged_execution}),
              handBuiltNotif(
                  {{"tctx", encodedRecord(context)}, {"treq", std::string(tagged_request_bytes)}}));
}

TEST(UcxTraceContextWire, ReceiverWithoutTracingIgnoresTheContext) {
    const auto context = drawContext(1.0);
    const auto notif = nixl::ucx::deserializeNotif(
        tracedNotif({context, nixl::trace::RequestId{tagged_request_id}, tagged_execution}),
        nullptr);

    EXPECT_EQ(notif.agent, sender_name);
    EXPECT_EQ(notif.msg, "msg");
}

TEST(UcxTraceContextWire, UndecodableContextKeepsTheMessage) {
    const std::string later_version(nixl::trace::traceContextWireSize,
                                    static_cast<char>(nixl::trace::traceContextWireVersion + 1));
    const std::string malformed(nixl::trace::traceContextWireSize - 1, '\x01');
    std::vector<std::string> notifications;
    for (const auto &record : {later_version, malformed, std::string{}}) {
        nixlSerDes sender;
        sender.addStr("name", sender_name);
        sender.addStr("msg", "msg");
        sender.addStr("tctx", record);
        notifications.push_back(sender.exportStr());
    }
    const auto context = drawContext(1.0);
    const std::string sampled = tracedNotif({context});
    notifications.push_back(sampled.substr(0, sampled.size() - 2));

    for (const auto &notification : notifications) {
        const size_t problems = gtest::LogProblemCounter::getProblemCount();
        recordingSink sink;

        const auto notif = nixl::ucx::deserializeNotif(notification, &sink);

        EXPECT_EQ(notif.agent, sender_name);
        EXPECT_EQ(notif.msg, "msg");
        EXPECT_FALSE(sink.received.has_value());
        EXPECT_EQ(gtest::LogProblemCounter::getProblemCount(), problems);
    }
}

TEST(UcxTraceContextWire, OlderSenderNotificationParsesWithoutLogging) {
    const size_t problems = gtest::LogProblemCounter::getProblemCount();
    recordingSink sink;
    const auto notif = nixl::ucx::deserializeNotif(olderSenderNotif(sender_name, "msg"), &sink);

    EXPECT_EQ(notif.agent, sender_name);
    EXPECT_EQ(notif.msg, "msg");
    EXPECT_FALSE(sink.received.has_value());
    EXPECT_EQ(gtest::LogProblemCounter::getProblemCount(), problems);
}

TEST(UcxTraceContextWire, SenderWithoutRequestTagGivesTheContextAlone) {
    const auto context = drawContext(1.0);
    const std::string context_only = handBuiltNotif({{"tctx", encodedRecord(context)}});
    EXPECT_EQ(tracedNotif({context, nixl::trace::RequestId{0}, tagged_execution}), context_only);
    const size_t problems = gtest::LogProblemCounter::getProblemCount();
    recordingSink sink;

    const auto notif = nixl::ucx::deserializeNotif(context_only, &sink);

    EXPECT_EQ(notif.msg, "msg");
    ASSERT_TRUE(sink.received.has_value());
    EXPECT_EQ(sink.received->identity.context, context);
    EXPECT_EQ(*sink.received->identity.requestId, 0u);
    EXPECT_EQ(sink.received->identity.execution, 0u);
    EXPECT_EQ(gtest::LogProblemCounter::getProblemCount(), problems);
}

TEST(UcxTraceContextWire, MalformedRequestTagKeepsTheContext) {
    const auto context = drawContext(1.0);
    const std::string record = encodedRecord(context);
    const std::string request(tagged_request_bytes);
    std::vector<std::string> notifications;
    for (const auto &value :
         {request.substr(1),
          request + '\x01',
          std::string{},
          std::string(sizeof(std::uint64_t), '\0') + request.substr(sizeof(std::uint64_t))}) {
        notifications.push_back(handBuiltNotif({{"tctx", record}, {"treq", value}}));
    }
    const std::string sampled =
        tracedNotif({context, nixl::trace::RequestId{tagged_request_id}, tagged_execution});
    notifications.push_back(sampled.substr(0, sampled.size() - 2));

    for (const auto &notification : notifications) {
        const size_t problems = gtest::LogProblemCounter::getProblemCount();
        recordingSink sink;

        const auto notif = nixl::ucx::deserializeNotif(notification, &sink);

        EXPECT_EQ(notif.msg, "msg");
        ASSERT_TRUE(sink.received.has_value());
        EXPECT_EQ(sink.received->identity.context, context);
        EXPECT_EQ(*sink.received->identity.requestId, 0u);
        EXPECT_EQ(sink.received->identity.execution, 0u);
        EXPECT_EQ(gtest::LogProblemCounter::getProblemCount(), problems);
    }
}

TEST(UcxTraceContextWire, MalformedRequestTagKeepsTheBaggage) {
    const auto context = drawContext(1.0);
    const std::string record = encodedRecord(context);
    const std::string request(tagged_request_bytes);
    for (const auto &value :
         {request.substr(1),
          request + '\x01',
          std::string{},
          std::string(sizeof(std::uint64_t), '\0') + request.substr(sizeof(std::uint64_t))}) {
        const size_t problems = gtest::LogProblemCounter::getProblemCount();
        recordingSink sink;

        const auto notif = nixl::ucx::deserializeNotif(
            handBuiltNotif({{"tctx", record}, {"treq", value}, {"tbag", "tenant=a"}}), &sink);

        EXPECT_EQ(notif.msg, "msg");
        ASSERT_TRUE(sink.received.has_value());
        EXPECT_EQ(sink.received->identity.context, context);
        EXPECT_EQ(*sink.received->identity.requestId, 0u);
        EXPECT_EQ(sink.received->baggage, "tenant=a");
        EXPECT_EQ(gtest::LogProblemCounter::getProblemCount(), problems);
    }
}

TEST(UcxTraceContextWire, RequestTagWithoutADecodedContextIsIgnored) {
    const std::string later_version(nixl::trace::traceContextWireSize,
                                    static_cast<char>(nixl::trace::traceContextWireVersion + 1));
    const std::string request(tagged_request_bytes);
    for (const auto &notification :
         {handBuiltNotif({{"treq", request}}),
          handBuiltNotif({{"tctx", later_version}, {"treq", request}})}) {
        const size_t problems = gtest::LogProblemCounter::getProblemCount();
        recordingSink sink;

        const auto notif = nixl::ucx::deserializeNotif(notification, &sink);

        EXPECT_EQ(notif.msg, "msg");
        EXPECT_FALSE(sink.received.has_value());
        EXPECT_EQ(gtest::LogProblemCounter::getProblemCount(), problems);
    }
}

TEST_F(ucxTraceContextPropagation, OneTraceIdIsObservedOnBothAgents) {
    const std::vector<char> sender_buffer(buffer_size, 'x');
    int up[2];
    int down[2];
    ASSERT_EQ(::pipe(up), 0);
    nixl::scopedFd up_read(up[0]);
    nixl::scopedFd up_write(up[1]);
    ASSERT_EQ(::pipe(down), 0);
    nixl::scopedFd down_read(down[0]);
    nixl::scopedFd down_write(down[1]);
    ASSERT_EQ(::fcntl(up_read.get(), F_SETFD, FD_CLOEXEC), 0);
    ASSERT_EQ(::fcntl(down_write.get(), F_SETFD, FD_CLOEXEC), 0);
    ASSERT_NO_FATAL_FAILURE(startReceiver(up_write.get(), down_read.get()));
    up_write.reset();
    down_read.reset();

    const size_t problems = gtest::LogProblemCounter::getProblemCount();
    const gtest::LogIgnoreGuard efa(efa_warning);
    nixlAgent sender(sender_name, agentConfig());
    nixlBackendH *backend = nullptr;
    ASSERT_EQ(sender.createBackend("UCX", {}, backend), NIXL_SUCCESS);
    nixl_reg_dlist_t regs(DRAM_SEG);
    regs.addDesc(nixlBlobDesc(address(sender_buffer), buffer_size, 0));
    ASSERT_EQ(sender.registerMem(regs), NIXL_SUCCESS);
    uintptr_t receiver_address = 0;
    ASSERT_TRUE(awaitBytes(up_read.get(), &receiver_address, sizeof(receiver_address)))
        << "the receiver did not publish its metadata" << receiverOutput();
    std::ifstream md_stream(mdFile, std::ios::binary);
    const std::string receiver_md{std::istreambuf_iterator<char>(md_stream), {}};
    std::string loaded_name;
    ASSERT_EQ(sender.loadRemoteMD(receiver_md, loaded_name), NIXL_SUCCESS);

    nixl_xfer_dlist_t src(DRAM_SEG);
    src.addDesc(nixlBasicDesc(address(sender_buffer), buffer_size, 0));
    nixl_xfer_dlist_t dst(DRAM_SEG);
    dst.addDesc(nixlBasicDesc(receiver_address, buffer_size, 0));
    const nixl::trace::TraceContext application =
        nixl::trace::parseTraceparent("00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01")
            .value();
    nixl_opt_args_t extra_params;
    extra_params.notif = tagged_msg;
    extra_params.trace.context = nixl::trace::formatTraceparent(application);
    nixlXferReqH *req = nullptr;
    ASSERT_EQ(sender.createXferReq(NIXL_WRITE, src, dst, receiver_name, req, &extra_params),
              NIXL_SUCCESS);
    const nixl::trace::TraceContext context = req->traceable().requestIdentity().context;
    const std::uint64_t request_id = *req->traceable().requestIdentity().requestId;
    ASSERT_TRUE(context.sampled());
    EXPECT_EQ(context.traceId, application.traceId);
    EXPECT_EQ(context.parentSpanId, application.spanId);

    ASSERT_EQ(awaitCompletion(sender, req, sender.postXferReq(req)), NIXL_SUCCESS);
    const nixl::trace::TraceContext post = req->traceable().postIdentity().context;
    EXPECT_EQ(post.traceId, context.traceId);
    EXPECT_NE(post.spanId, context.spanId);
    EXPECT_EQ(post.parentSpanId, context.spanId);
    ASSERT_EQ(sender.releaseXferReq(req), NIXL_SUCCESS);
    nixl_opt_args_t notif_params;
    notif_params.trace.context = nixl::trace::formatTraceparent(application);
    ASSERT_EQ(sender.genNotif(receiver_name, untagged_msg, &notif_params), NIXL_SUCCESS);

    char ack = 0;
    ASSERT_TRUE(awaitBytes(up_read.get(), &ack, 1))
        << "the receiver did not get both notifications" << receiverOutput();
    ASSERT_EQ(sender.invalidateRemoteMD(receiver_name), NIXL_SUCCESS);
    ASSERT_EQ(sender.deregisterMem(regs), NIXL_SUCCESS);
    down_write.reset();
    int receiver_status = 0;
    ASSERT_EQ(::waitpid(receiverPid, &receiver_status, 0), receiverPid);
    receiverPid = -1;
    ASSERT_TRUE(WIFEXITED(receiver_status)) << receiverOutput();
    EXPECT_EQ(WEXITSTATUS(receiver_status), 0) << receiverOutput();
    EXPECT_EQ(gtest::LogProblemCounter::getProblemCount(), problems);

    const std::string correlation = "correlation=" + std::to_string(request_id);
    const std::string traceparent = nixl::trace::formatTraceparent(post);
    const auto posted = recordedSpans(traceFile, sender_name, "nixl::postXferReq.write");
    ASSERT_EQ(posted.size(), 1u);
    EXPECT_THAT(posted[0],
                testing::IsSupersetOf({correlation,
                                       "span=" + traceparent,
                                       parentField(context),
                                       std::string("remote_agent=") + receiver_name}));
    const auto requests = recordedSpans(traceFile, sender_name, "nixl::xferReq");
    ASSERT_EQ(requests.size(), 1u);
    EXPECT_THAT(requests[0],
                testing::IsSupersetOf({correlation,
                                       "span=" + nixl::trace::formatTraceparent(context),
                                       parentField(application),
                                       std::string("nixl.xfer_execution=1")}));
    const auto received = recordedSpans(traceFile, receiver_name, "nixl::notif.received");
    ASSERT_EQ(received.size(), 2u);
    const bool transfer_first = std::ranges::find(received[0], correlation) != received[0].end();
    const span_record_t &transfer_notif = transfer_first ? received[0] : received[1];
    const span_record_t &standalone_notif = transfer_first ? received[1] : received[0];
    EXPECT_THAT(transfer_notif,
                testing::IsSupersetOf({correlation,
                                       "context=" + traceparent,
                                       "nixl.xfer_request_id=" + std::to_string(request_id),
                                       std::string("nixl.xfer_execution=1"),
                                       std::string("nixl.remote_agent=") + sender_name}));
    EXPECT_THAT(transfer_notif, testing::Contains(phaseEventTime(transfer_notif)));
    EXPECT_THAT(standalone_notif,
                testing::AllOf(
                    testing::Contains(std::string("nixl.remote_agent=") + sender_name),
                    testing::Not(testing::Contains(testing::StartsWith("correlation="))),
                    testing::Not(testing::Contains(testing::StartsWith("nixl.xfer_request_id=")))));
    const auto standalone_field = std::ranges::find_if(
        standalone_notif, [](const std::string &field) { return field.starts_with("context="); });
    ASSERT_NE(standalone_field, standalone_notif.end());
    const std::string standalone_traceparent = standalone_field->substr(8);
    const auto standalone = nixl::trace::parseTraceparent(standalone_traceparent);
    ASSERT_TRUE(standalone.has_value());
    EXPECT_EQ(standalone->traceId, application.traceId);
    EXPECT_NE(standalone->spanId, application.spanId);
    const auto notified = recordedSpans(traceFile, sender_name, "nixl::genNotif");
    ASSERT_EQ(notified.size(), 1u);
    EXPECT_THAT(
        notified[0],
        testing::IsSupersetOf({"span=" + standalone_traceparent, parentField(application)}));
    expectSenderPhases(sender_name, {post}, request_id, {1}, {1});
}

TEST_F(ucxTraceContextPropagation, SenderRecordsItsPhasesOncePerPost) {
    std::vector<nixl::trace::TraceContext> contexts;
    std::uint64_t request_id = 0;
    ASSERT_NO_FATAL_FAILURE(
        writeToSelf(sender_name, {}, 1, {std::nullopt, tagged_msg}, contexts, request_id));
    expectSenderPhases(sender_name, contexts, request_id, {1, 2}, {2});
}

TEST_F(ucxTraceContextPropagation, ReceiverRecordsEachNotifyingPostsExecution) {
    std::vector<nixl::trace::TraceContext> contexts;
    std::uint64_t request_id = 0;
    ASSERT_NO_FATAL_FAILURE(
        writeToSelf(sender_name, {}, 1, {tagged_msg, tagged_msg}, contexts, request_id));
    ASSERT_EQ(contexts.size(), 2u);
    EXPECT_EQ(contexts[1].traceId, contexts[0].traceId);
    ASSERT_NE(contexts[1].spanId, contexts[0].spanId);
    expectSenderPhases(sender_name, contexts, request_id, {1, 2}, {1, 2});
    const auto posted = recordedSpans(traceFile, sender_name, "nixl::postXferReq.write");
    ASSERT_EQ(posted.size(), contexts.size());
    for (size_t i = 0; i < posted.size(); ++i) {
        EXPECT_THAT(posted[i],
                    testing::Contains("span=" + nixl::trace::formatTraceparent(contexts[i])));
    }

    const auto received = recordedSpans(traceFile, sender_name, "nixl::notif.received");
    ASSERT_EQ(received.size(), 2u);
    for (size_t i = 0; i < received.size(); ++i) {
        const std::string traceparent = nixl::trace::formatTraceparent(contexts[i]);
        EXPECT_THAT(received[i],
                    testing::IsSupersetOf({"correlation=" + std::to_string(request_id),
                                           "context=" + traceparent,
                                           "nixl.xfer_request_id=" + std::to_string(request_id),
                                           "nixl.xfer_execution=" + std::to_string(i + 1),
                                           std::string("nixl.remote_agent=") + sender_name}));
    }
}

TEST_F(ucxTraceContextPropagation, ReceiverRecordsTheSendersBaggage) {
    std::string baggage = "tenant=";
    baggage.resize(nixl::trace::maxBaggageSize, 'a');
    const std::string recorded = "nixl.baggage=" + baggage;
    for (const auto &[name, params, desc_count] :
         {std::tuple{std::string(sender_name), nixl_b_params_t{}, size_t{1}},
          std::tuple{std::string(sender_name) + "-split", threadPoolParams(), split_desc_count}}) {
        std::vector<nixl::trace::TraceContext> contexts;
        std::uint64_t request_id = 0;
        ASSERT_NO_FATAL_FAILURE(writeToSelf(name,
                                            params,
                                            desc_count,
                                            {tagged_msg},
                                            contexts,
                                            request_id,
                                            agentConfig(),
                                            completionPoll::sleeping,
                                            baggage));

        const auto posted = recordedSpans(traceFile, name, "nixl::postXferReq.write");
        ASSERT_EQ(posted.size(), 1u) << name;
        EXPECT_THAT(posted[0], testing::Contains(recorded)) << name;
        const auto received = recordedSpans(traceFile, name, "nixl::notif.received");
        ASSERT_EQ(received.size(), 1u) << name;
        EXPECT_THAT(received[0], testing::Contains(recorded)) << name;
    }
}

TEST_F(ucxTraceContextPropagation, ThreadPoolRecordsItsPhasesOncePerPostNotPerChunk) {
    std::vector<nixl::trace::TraceContext> contexts;
    std::uint64_t request_id = 0;
    ASSERT_NO_FATAL_FAILURE(writeToSelf(sender_name,
                                        threadPoolParams(),
                                        split_desc_count,
                                        {std::nullopt, tagged_msg},
                                        contexts,
                                        request_id));
    expectSenderPhases(sender_name, contexts, request_id, {1, 2}, {2});
}

TEST_F(ucxTraceContextPropagation, ThreadPoolRecordsWireCompletedOncePerSplitPost) {
    std::vector<nixl::trace::TraceContext> contexts;
    std::uint64_t request_id = 0;
    ASSERT_NO_FATAL_FAILURE(writeToSelf(sender_name,
                                        threadPoolParams(),
                                        split_desc_count,
                                        {std::nullopt, tagged_msg},
                                        contexts,
                                        request_id));
    expectWireCompletedPerPost(sender_name, contexts, request_id);
}

TEST_F(ucxTraceContextPropagation, ThreadPoolRecordsWireCompletedBeforeItsCompletionIsSeen) {
    constexpr size_t posts = 16;
    std::vector<nixl::trace::TraceContext> contexts;
    std::uint64_t request_id = 0;
    ASSERT_NO_FATAL_FAILURE(writeToSelf(sender_name,
                                        threadPoolParams(),
                                        split_desc_count,
                                        std::vector<std::optional<std::string>>(posts),
                                        contexts,
                                        request_id,
                                        agentConfig(),
                                        completionPoll::spinning));
    const auto spans = recordedSpans(traceFile, sender_name);
    for (size_t execution = 1; execution <= posts; ++execution) {
        const auto completed = recordIndex(spans, "nixl::wire.completed", execution);
        ASSERT_GE(completed, 0) << "post " << execution;
        const auto seen = recordIndex(spans, "nixl::xfer.complete", execution);
        ASSERT_GE(seen, 0) << "post " << execution;
        EXPECT_LT(completed, seen) << "post " << execution;
    }
}

TEST_F(ucxTraceContextPropagation, ThreadPoolRecordsNotifSentBeforeItsCompletionIsSeen) {
    constexpr size_t agents = 8;
    constexpr size_t posts = 4;
    for (size_t round = 0; round < agents; ++round) {
        const std::string name = std::string(sender_name) + std::to_string(round);
        std::vector<nixl::trace::TraceContext> contexts;
        std::uint64_t request_id = 0;
        ASSERT_NO_FATAL_FAILURE(
            writeToSelf(name,
                        threadPoolParams(),
                        split_desc_count,
                        std::vector<std::optional<std::string>>(posts, tagged_msg),
                        contexts,
                        request_id,
                        agentConfig(),
                        completionPoll::spinning));
        const auto spans = recordedSpans(traceFile, name);
        for (size_t execution = 1; execution <= posts; ++execution) {
            const auto sent = recordIndex(spans, "nixl::notif.sent", execution);
            ASSERT_GE(sent, 0) << name << " post " << execution;
            const auto seen = recordIndex(spans, "nixl::xfer.complete", execution);
            ASSERT_GE(seen, 0) << name << " post " << execution;
            EXPECT_LT(sent, seen) << name << " post " << execution;
        }
    }
}

TEST_F(ucxTraceContextPropagation, ThreadPoolWireCompletedPrecedesALatePoll) {
    expectWireCompletedPrecedesALatePoll(threadPoolParams(), split_desc_count);
}

TEST_F(ucxTraceContextPropagation,
       PostsWithoutADedicatedOrProgressThreadRecordWireCompletedWhenPolled) {
    std::vector<nixl::trace::TraceContext> unsplit;
    std::uint64_t unsplit_id = 0;
    ASSERT_NO_FATAL_FAILURE(writeToSelf(unsplit_name,
                                        threadPoolParams(),
                                        1,
                                        {std::nullopt, std::nullopt},
                                        unsplit,
                                        unsplit_id,
                                        idleConfig()));
    std::vector<nixl::trace::TraceContext> default_engine;
    std::uint64_t default_engine_id = 0;
    ASSERT_NO_FATAL_FAILURE(writeToSelf(default_engine_name,
                                        {},
                                        1,
                                        {std::nullopt, std::nullopt},
                                        default_engine,
                                        default_engine_id,
                                        idleConfig()));
    expectSenderPhases(unsplit_name, unsplit, unsplit_id, {1, 2}, {});
    expectSenderPhases(default_engine_name, default_engine, default_engine_id, {1, 2}, {});
    expectWireCompletedPerPost(unsplit_name, unsplit, unsplit_id);
    expectWireCompletedPerPost(default_engine_name, default_engine, default_engine_id);
    for (const char *name : {unsplit_name, default_engine_name}) {
        const auto spans = recordedSpans(traceFile, name);
        for (size_t execution = 1; execution <= 2; ++execution) {
            const auto completed = recordIndex(spans, "nixl::wire.completed", execution);
            ASSERT_GE(completed, 0) << name << " post " << execution;
            EXPECT_LT(completed, recordIndex(spans, "nixl::xfer.complete", execution))
                << name << " post " << execution;
        }
    }
}

TEST_F(ucxTraceContextPropagation, ThreadPoolPostRecordsWireCompletedAfterARefusedRelease) {
    expectWireCompletedAfterARefusedRelease(threadPoolParams(), split_desc_count);
}

TEST_F(ucxTraceContextPropagation, ProgressThreadWireCompletedPrecedesALatePoll) {
    expectWireCompletedPrecedesALatePoll({}, 1);
}

TEST_F(ucxTraceContextPropagation, ThreadPoolRecordsWireCompletedOncePerPostUnderAProgressThread) {
    std::vector<nixl::trace::TraceContext> unsplit;
    std::uint64_t unsplit_id = 0;
    ASSERT_NO_FATAL_FAILURE(
        writeToSelf(unsplit_name, threadPoolParams(), 1, {std::nullopt}, unsplit, unsplit_id));
    std::vector<nixl::trace::TraceContext> split;
    std::uint64_t split_id = 0;
    ASSERT_NO_FATAL_FAILURE(writeToSelf(
        sender_name, threadPoolParams(), split_desc_count, {std::nullopt}, split, split_id));
    expectWireCompletedPerPost(unsplit_name, unsplit, unsplit_id);
    expectWireCompletedPerPost(sender_name, split, split_id);
}

TEST_F(ucxTraceContextPropagation, ProgressThreadRecordsWireCompletedOncePerPost) {
    std::vector<nixl::trace::TraceContext> contexts;
    std::uint64_t request_id = 0;
    ASSERT_NO_FATAL_FAILURE(
        writeToSelf(sender_name, {}, 1, {std::nullopt, std::nullopt}, contexts, request_id));
    expectWireCompletedPerPost(sender_name, contexts, request_id);
}

TEST_F(ucxTraceContextPropagation, ProgressThreadPostRecordsWireCompletedAfterARefusedRelease) {
    expectWireCompletedAfterARefusedRelease({}, 1);
}

TEST_F(ucxTraceContextPropagation, FailedPostCarriesUcxsNativeStatus) {
    for (const auto &[engine, params, desc_count] :
         {std::tuple{"default", nixl_b_params_t{}, size_t{1}},
          std::tuple{"thread pool", threadPoolParams(), split_desc_count}}) {
        const gtest::LogIgnoreGuard in_progress(
            "request handle .* released with .* requests in progress");
        nixl::trace::TraceContext context;
        std::uint64_t request_id = 0;
        nixl_status_t status = NIXL_IN_PROG;
        ASSERT_NO_FATAL_FAILURE(writeToIdleTarget(
            params,
            desc_count,
            context,
            request_id,
            [&](nixlAgent &sender, std::optional<nixlAgent> &target, nixlXferReqH *req) {
                target.reset();
                const auto deadline = std::chrono::steady_clock::now() + wait_timeout;
                while (((status = sender.getXferStatus(req)) == NIXL_IN_PROG) &&
                       (std::chrono::steady_clock::now() < deadline)) {
                    std::this_thread::sleep_for(poll_interval);
                }
                ASSERT_EQ(sender.releaseXferReq(req), NIXL_SUCCESS);
            }))
            << engine;
        EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, status) << engine;
        const std::string request = "nixl.xfer_request_id=" + std::to_string(request_id);
        const auto errors = recordedSpans(traceFile, sender_name, "nixl::xfer.error");
        const auto error = std::ranges::find_if(errors, [&](const span_record_t &span) {
            return std::ranges::find(span, request) != span.end();
        });
        ASSERT_NE(error, errors.end()) << engine;
        EXPECT_THAT(*error, testing::Contains(testing::StartsWith("nixl.backend_status_code=-")))
            << engine;
        EXPECT_THAT(*error, testing::Contains(testing::StartsWith("nixl.backend_status_name=")))
            << engine;
        const auto completions = recordedSpans(traceFile, sender_name, "nixl::wire.completed");
        const auto completion = std::ranges::find_if(completions, [&](const span_record_t &span) {
            return std::ranges::find(span, request) != span.end();
        });
        ASSERT_NE(completion, completions.end()) << engine;
        EXPECT_THAT(*completion, testing::Contains(testing::StartsWith("nixl.status=-"))) << engine;
    }
}

TEST_F(ucxTraceContextPropagation, PostToAFailedEndpointCarriesUcxsNativeStatus) {
    for (const auto &[engine, params, desc_count] :
         {std::tuple{"default", nixl_b_params_t{}, size_t{1}},
          std::tuple{"thread pool", threadPoolParams(), split_desc_count}}) {
        gtest::ScopedEnv tls;
        tls.addVar("UCX_TLS", idleTargetTls());
        const gtest::LogIgnoreGuard efa(efa_warning);
        const gtest::LogIgnoreGuard disconnected(
            "was disconnected after transfer request creation");
        const gtest::LogIgnoreGuard in_progress(
            "request handle .* released with .* requests in progress");
        std::optional<nixlAgent> target(std::in_place, target_name, idleConfig());
        nixlBackendH *target_backend = nullptr;
        ASSERT_EQ(target->createBackend("UCX", {}, target_backend), NIXL_SUCCESS);
        const std::vector<char> dst_buffer(desc_count * buffer_size);
        nixl_reg_dlist_t target_regs(DRAM_SEG);
        target_regs.addDesc(nixlBlobDesc(address(dst_buffer), dst_buffer.size(), 0));
        ASSERT_EQ(target->registerMem(target_regs), NIXL_SUCCESS);
        std::string target_md;
        ASSERT_EQ(target->getLocalMD(target_md), NIXL_SUCCESS);

        nixlAgent sender(sender_name, agentConfig());
        nixlBackendH *sender_backend = nullptr;
        ASSERT_EQ(sender.createBackend("UCX", params, sender_backend), NIXL_SUCCESS);
        const std::vector<char> src_buffer(dst_buffer.size(), 'x');
        nixl_reg_dlist_t sender_regs(DRAM_SEG);
        sender_regs.addDesc(nixlBlobDesc(address(src_buffer), src_buffer.size(), 0));
        ASSERT_EQ(sender.registerMem(sender_regs), NIXL_SUCCESS);
        std::string loaded_name;
        ASSERT_EQ(sender.loadRemoteMD(target_md, loaded_name), NIXL_SUCCESS);

        nixl_xfer_dlist_t src(DRAM_SEG);
        nixl_xfer_dlist_t dst(DRAM_SEG);
        for (size_t i = 0; i < desc_count; ++i) {
            src.addDesc(nixlBasicDesc(address(src_buffer) + i * buffer_size, buffer_size, 0));
            dst.addDesc(nixlBasicDesc(address(dst_buffer) + i * buffer_size, buffer_size, 0));
        }
        nixlXferReqH *first = nullptr;
        ASSERT_EQ(sender.createXferReq(NIXL_WRITE, src, dst, target_name, first), NIXL_SUCCESS);
        ASSERT_EQ(sender.postXferReq(first), NIXL_IN_PROG) << engine;
        target.reset();
        EXPECT_LT(awaitCompletion(sender, first, NIXL_IN_PROG), 0) << engine;
        ASSERT_EQ(sender.releaseXferReq(first), NIXL_SUCCESS) << engine;

        nixlXferReqH *refused = nullptr;
        ASSERT_EQ(sender.createXferReq(NIXL_WRITE, src, dst, target_name, refused), NIXL_SUCCESS);
        const std::uint64_t refused_id = *refused->traceable().requestIdentity().requestId;
        const nixl_status_t posted = sender.postXferReq(refused);
        if (desc_count == split_desc_count) {
            EXPECT_EQ(awaitCompletion(sender, refused, posted), NIXL_ERR_REMOTE_DISCONNECT)
                << engine;
        } else {
            EXPECT_EQ(posted, NIXL_ERR_REMOTE_DISCONNECT) << engine;
        }
        ASSERT_EQ(sender.releaseXferReq(refused), NIXL_SUCCESS) << engine;
        ASSERT_EQ(sender.invalidateRemoteMD(target_name), NIXL_SUCCESS) << engine;
        ASSERT_EQ(sender.deregisterMem(sender_regs), NIXL_SUCCESS) << engine;

        const std::string request = "nixl.xfer_request_id=" + std::to_string(refused_id);
        const auto errors = recordedSpans(traceFile, sender_name, "nixl::xfer.error");
        const auto error = std::ranges::find_if(errors, [&](const span_record_t &span) {
            return std::ranges::find(span, request) != span.end();
        });
        ASSERT_NE(error, errors.end()) << engine;
        EXPECT_THAT(*error, testing::Contains(testing::StartsWith("nixl.backend_status_code=-")))
            << engine;
        EXPECT_THAT(*error, testing::Contains(testing::StartsWith("nixl.backend_status_name=")))
            << engine;
        for (const char *phase : {"nixl::wire.submitted", "nixl::wire.completed"}) {
            EXPECT_TRUE(std::ranges::none_of(recordedSpans(traceFile, sender_name, phase),
                                             [&](const span_record_t &span) {
                                                 return std::ranges::find(span, request) !=
                                                     span.end();
                                             }))
                << engine << ": " << phase;
        }
    }
}

TEST_F(ucxTraceContextPropagation, ProgressThreadRecordsTheNotificationItSends) {
    env.addVar("UCX_TLS", idleTargetTls());
    const gtest::LogIgnoreGuard efa(efa_warning);
    nixlAgent target(target_name, idleConfig());
    nixlBackendH *target_backend = nullptr;
    ASSERT_EQ(target.createBackend("UCX", {}, target_backend), NIXL_SUCCESS);
    const std::vector<char> dst_buffer(buffer_size);
    nixl_reg_dlist_t target_regs(DRAM_SEG);
    target_regs.addDesc(nixlBlobDesc(address(dst_buffer), buffer_size, 0));
    ASSERT_EQ(target.registerMem(target_regs), NIXL_SUCCESS);
    std::string target_md;
    ASSERT_EQ(target.getLocalMD(target_md), NIXL_SUCCESS);

    nixlAgent sender(sender_name, agentConfig());
    nixlBackendH *sender_backend = nullptr;
    ASSERT_EQ(sender.createBackend("UCX", {}, sender_backend), NIXL_SUCCESS);
    const std::vector<char> src_buffer(buffer_size, 'x');
    nixl_reg_dlist_t sender_regs(DRAM_SEG);
    sender_regs.addDesc(nixlBlobDesc(address(src_buffer), buffer_size, 0));
    ASSERT_EQ(sender.registerMem(sender_regs), NIXL_SUCCESS);
    std::string loaded_name;
    ASSERT_EQ(sender.loadRemoteMD(target_md, loaded_name), NIXL_SUCCESS);

    nixl_xfer_dlist_t src(DRAM_SEG);
    src.addDesc(nixlBasicDesc(address(src_buffer), buffer_size, 0));
    nixl_xfer_dlist_t dst(DRAM_SEG);
    dst.addDesc(nixlBasicDesc(address(dst_buffer), buffer_size, 0));
    nixl_opt_args_t params;
    params.notif = tagged_msg;
    nixlXferReqH *req = nullptr;
    ASSERT_EQ(sender.createXferReq(NIXL_WRITE, src, dst, target_name, req, &params), NIXL_SUCCESS);
    const std::uint64_t request_id = *req->traceable().requestIdentity().requestId;

    nixl_status_t status = sender.postXferReq(req);
    ASSERT_EQ(status, NIXL_IN_PROG);
    const nixl::trace::TraceContext context = req->traceable().postIdentity().context;
    EXPECT_TRUE(recordedSpans(traceFile, sender_name, "nixl::notif.sent").empty());
    nixl_notifs_t notifs;
    const auto deadline = std::chrono::steady_clock::now() + wait_timeout;
    while (notifs[sender_name].empty() && (std::chrono::steady_clock::now() < deadline)) {
        ASSERT_EQ(target.getNotifs(notifs), NIXL_SUCCESS);
        std::this_thread::sleep_for(poll_interval);
    }
    ASSERT_FALSE(notifs[sender_name].empty());
    while (recordedSpans(traceFile, sender_name, "nixl::notif.sent").empty() &&
           (std::chrono::steady_clock::now() < deadline)) {
        std::this_thread::sleep_for(poll_interval);
    }
    EXPECT_EQ(recordedSpans(traceFile, sender_name, "nixl::notif.sent").size(), 1u);
    while ((status == NIXL_IN_PROG) && (std::chrono::steady_clock::now() < deadline)) {
        status = sender.getXferStatus(req);
        std::this_thread::sleep_for(poll_interval);
    }
    ASSERT_EQ(status, NIXL_SUCCESS);
    ASSERT_EQ(sender.releaseXferReq(req), NIXL_SUCCESS);
    ASSERT_EQ(sender.invalidateRemoteMD(target_name), NIXL_SUCCESS);
    ASSERT_EQ(sender.deregisterMem(sender_regs), NIXL_SUCCESS);
    ASSERT_EQ(target.deregisterMem(target_regs), NIXL_SUCCESS);
    expectSenderPhases(sender_name, {context}, request_id, {1}, {1});
}

TEST_F(ucxTraceContextPropagation, UnsampledAndUntracedPostsRecordNoPhases) {
    std::vector<nixl::trace::TraceContext> unsampled;
    std::uint64_t request_id = 0;
    env.addVar("NIXL_TRACE_SAMPLE_RATIO", "0");
    ASSERT_NO_FATAL_FAILURE(
        writeToSelf(unsampled_name, {}, 1, {tagged_msg}, unsampled, request_id));
    ASSERT_FALSE(unsampled.at(0).valid());

    std::vector<nixl::trace::TraceContext> untraced;
    env.addVar("NIXL_TRACE_BACKENDS", "");
    ASSERT_NO_FATAL_FAILURE(writeToSelf(untraced_name, {}, 1, {tagged_msg}, untraced, request_id));
    ASSERT_FALSE(untraced.at(0).valid());

    for (const char *phase : sender_phases) {
        EXPECT_TRUE(recordedSpans(traceFile, unsampled_name, phase).empty()) << phase;
        EXPECT_TRUE(recordedSpans(traceFile, untraced_name, phase).empty()) << phase;
    }
    EXPECT_TRUE(recordedSpans(traceFile, unsampled_name, "nixl::postXferReq.write").empty());
}

TEST_F(ucxTraceContextPropagation, SampledRequestAllocatesNoMoreThanAnUntracedOne) {
    if (!addNvtxPluginDirectory()) {
        GTEST_SKIP() << "NVTX trace plugin (libtrace_backend_nvtx.so) was not built";
    }
    constexpr size_t warmup = 50;
    constexpr size_t measured = 200;

    env.addVar("NIXL_TRACE_NVTX_WITHOUT_PROFILER", "1");
    const nixl_blob_t application = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
    for (const bool notify : {false, true}) {
        for (const nixl_blob_t &parent : {nixl_blob_t(), application}) {
            env.addVar("NIXL_TRACE_BACKENDS", "nvtx");
            const std::size_t traced =
                allocationsPerRequests(sender_name, warmup, measured, notify, parent);
            env.popVar();
            env.addVar("NIXL_TRACE_BACKENDS", "");
            const std::size_t untraced =
                allocationsPerRequests(untraced_name, warmup, measured, notify, parent);
            env.popVar();

            EXPECT_GT(untraced, 0u) << "notify " << notify << ", parent '" << parent << "'";
            EXPECT_EQ(traced, untraced) << "notify " << notify << ", parent '" << parent << "'";
        }
    }
    env.popVar();
}

TEST_F(ucxTraceContextPropagation, SampledNotificationAllocatesNoMoreThanAnUntracedOne) {
    if (!addNvtxPluginDirectory()) {
        GTEST_SKIP() << "NVTX trace plugin (libtrace_backend_nvtx.so) was not built";
    }
    constexpr size_t warmup = 50;
    constexpr size_t measured = 200;

    env.addVar("NIXL_TRACE_NVTX_WITHOUT_PROFILER", "1");
    const nixl_blob_t application = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
    for (const nixl_blob_t &parent : {nixl_blob_t(), application}) {
        env.addVar("NIXL_TRACE_BACKENDS", "nvtx");
        const std::size_t traced =
            allocationsPerNotifications(sender_name, warmup, measured, parent);
        env.popVar();
        env.addVar("NIXL_TRACE_BACKENDS", "");
        const std::size_t untraced =
            allocationsPerNotifications(untraced_name, warmup, measured, parent);
        env.popVar();

        EXPECT_GT(untraced, 0u) << "parent '" << parent << "'";
        EXPECT_EQ(traced, untraced) << "parent '" << parent << "'";
    }
    env.popVar();
}

TEST_F(ucxTraceContextPropagation, SampledRequestAllocatesNoMoreThanAnUntracedOneOnEveryThread) {
    if (!addNvtxPluginDirectory()) {
        GTEST_SKIP() << "NVTX trace plugin (libtrace_backend_nvtx.so) was not built";
    }
    constexpr size_t warmup = 50;
    constexpr size_t measured = 200;
    constexpr auto every_thread = gtest::AllocationCounter::scope::process;

    struct engineSetup {
        const char *name;
        nixlAgentConfig config;
        nixl_b_params_t params;
        size_t descCount;
    };

    const engineSetup engines[] = {
        {"progress thread", agentConfig(), {}, 1},
        {"thread pool", idleConfig(), threadPoolParams(), split_desc_count},
        {"thread pool under a progress thread",
         agentConfig(),
         threadPoolParams(),
         split_desc_count},
    };

    env.addVar("NIXL_TRACE_NVTX_WITHOUT_PROFILER", "1");
    for (const engineSetup &engine : engines) {
        for (const bool notify : {false, true}) {
            env.addVar("NIXL_TRACE_BACKENDS", "nvtx");
            const std::size_t traced = allocationsPerRequests(sender_name,
                                                              warmup,
                                                              measured,
                                                              notify,
                                                              {},
                                                              engine.config,
                                                              engine.params,
                                                              engine.descCount,
                                                              every_thread);
            env.popVar();
            env.addVar("NIXL_TRACE_BACKENDS", "");
            const std::size_t untraced = allocationsPerRequests(untraced_name,
                                                                warmup,
                                                                measured,
                                                                notify,
                                                                {},
                                                                engine.config,
                                                                engine.params,
                                                                engine.descCount,
                                                                every_thread);
            env.popVar();

            EXPECT_GT(untraced, 0u) << engine.name << ", notify " << notify;
            EXPECT_EQ(traced, untraced) << engine.name << ", notify " << notify;
        }
    }
    env.popVar();
}

TEST_F(ucxTraceContextPropagation,
       SampledNotificationAllocatesNoMoreThanAnUntracedOneOnEveryThread) {
    if (!addNvtxPluginDirectory()) {
        GTEST_SKIP() << "NVTX trace plugin (libtrace_backend_nvtx.so) was not built";
    }
    constexpr size_t warmup = 50;
    constexpr size_t measured = 200;
    constexpr auto every_thread = gtest::AllocationCounter::scope::process;
    const nixl_blob_t application = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";

    env.addVar("NIXL_TRACE_NVTX_WITHOUT_PROFILER", "1");
    env.addVar("NIXL_TRACE_BACKENDS", "nvtx");
    const std::size_t traced = allocationsPerNotifications(
        sender_name, warmup, measured, application, agentConfig(), every_thread);
    env.popVar();
    env.addVar("NIXL_TRACE_BACKENDS", "");
    const std::size_t untraced = allocationsPerNotifications(
        untraced_name, warmup, measured, application, agentConfig(), every_thread);
    env.popVar();

    EXPECT_GT(untraced, 0u);
    EXPECT_EQ(traced, untraced);
    env.popVar();
}

TEST_F(ucxTraceContextPropagation, UntracedPostWithoutNotificationAllocatesNothing) {
    constexpr size_t warmup = 10;
    constexpr size_t measured = 20;
    constexpr size_t desc_counts[] = {1, 8, 16, 17, 64, 1024};
    constexpr size_t max_desc_count = 1024;

    struct engineSetup {
        const char *name;
        nixlAgentConfig config;
        nixl_b_params_t params;
    };

    const engineSetup engines[] = {
        {"default", idleConfig(), {}},
        {"progress thread", agentConfig(), {}},
        {"thread pool", idleConfig(), threadPoolParams()},
    };

    env.addVar("NIXL_TRACE_BACKENDS", "");
    const std::vector<char> src_buffer(max_desc_count * buffer_size, 'x');
    const std::vector<char> dst_buffer(max_desc_count * buffer_size);
    for (const engineSetup &engine : engines) {
        const gtest::LogIgnoreGuard efa(efa_warning);
        nixlAgent agent(untraced_name, engine.config);
        nixlBackendH *backend = nullptr;
        ASSERT_EQ(agent.createBackend("UCX", engine.params, backend), NIXL_SUCCESS);
        nixl_reg_dlist_t regs(DRAM_SEG);
        regs.addDesc(nixlBlobDesc(address(src_buffer), src_buffer.size(), 0));
        regs.addDesc(nixlBlobDesc(address(dst_buffer), dst_buffer.size(), 0));
        ASSERT_EQ(agent.registerMem(regs), NIXL_SUCCESS);
        for (const size_t desc_count : desc_counts) {
            nixl_xfer_dlist_t src(DRAM_SEG);
            nixl_xfer_dlist_t dst(DRAM_SEG);
            for (size_t i = 0; i < desc_count; ++i) {
                src.addDesc(nixlBasicDesc(address(src_buffer) + i * buffer_size, buffer_size, 0));
                dst.addDesc(nixlBasicDesc(address(dst_buffer) + i * buffer_size, buffer_size, 0));
            }
            for (const bool reuse : {true, false}) {
                EXPECT_EQ(
                    allocationsPerPost(agent, untraced_name, src, dst, warmup, measured, reuse), 0u)
                    << engine.name << ", " << desc_count << " descriptors, "
                    << (reuse ? "reused" : "fresh") << " request";
            }
        }
        EXPECT_EQ(agent.deregisterMem(regs), NIXL_SUCCESS);
    }
    env.popVar();
}

TEST_F(ucxTraceContextPropagation, NvtxWithoutAProfilerLeavesTracingOff) {
    if (std::getenv("NVTX_INJECTION64_PATH") != nullptr) {
        GTEST_SKIP() << "a profiler is attached";
    }
    if (!addNvtxPluginDirectory()) {
        GTEST_SKIP() << "NVTX trace plugin (libtrace_backend_nvtx.so) was not built";
    }
    env.unsetVar("NIXL_TRACE_NVTX_WITHOUT_PROFILER");
    const std::vector<char> src_buffer(buffer_size, 'x');
    const std::vector<char> dst_buffer(buffer_size);
    const auto traceInfoStatus = [&] {
        const gtest::LogIgnoreGuard efa(efa_warning);
        nixlAgent agent(sender_name, idleConfig());
        nixlBackendH *backend = nullptr;
        EXPECT_EQ(agent.createBackend("UCX", {}, backend), NIXL_SUCCESS);
        nixl_reg_dlist_t regs(DRAM_SEG);
        regs.addDesc(nixlBlobDesc(address(src_buffer), src_buffer.size(), 0));
        regs.addDesc(nixlBlobDesc(address(dst_buffer), dst_buffer.size(), 0));
        EXPECT_EQ(agent.registerMem(regs), NIXL_SUCCESS);
        nixl_xfer_dlist_t src(DRAM_SEG);
        nixl_xfer_dlist_t dst(DRAM_SEG);
        src.addDesc(nixlBasicDesc(address(src_buffer), buffer_size, 0));
        dst.addDesc(nixlBasicDesc(address(dst_buffer), buffer_size, 0));
        nixlXferReqH *req = nullptr;
        EXPECT_EQ(agent.createXferReq(NIXL_WRITE, src, dst, sender_name, req), NIXL_SUCCESS);
        nixl_xfer_trace_info_t info;
        const nixl_status_t status = agent.getXferTraceInfo(req, info);
        EXPECT_EQ(agent.releaseXferReq(req), NIXL_SUCCESS);
        EXPECT_EQ(agent.deregisterMem(regs), NIXL_SUCCESS);
        return status;
    };

    env.addVar("NIXL_TRACE_BACKENDS", "nvtx");
    EXPECT_EQ(traceInfoStatus(), NIXL_ERR_NOT_FOUND);
    env.addVar("NIXL_TRACE_NVTX_WITHOUT_PROFILER", "1");
    EXPECT_EQ(traceInfoStatus(), NIXL_SUCCESS);
    env.popVar();
    env.popVar();
}
