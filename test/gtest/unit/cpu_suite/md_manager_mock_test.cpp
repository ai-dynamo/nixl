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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common.h"
#include "nixl_md_config.h"
#include "nixl_md_manager.h"
#include "nixl_metadata_backend.h"
#include "nixl_metadata_context.h"
#include "nixl_metadata_worker.h"
#include "nixl_types.h"

namespace gtest {
namespace cpu_suite {

    namespace {

        constexpr auto worker_deadline = std::chrono::seconds(5);
        constexpr auto fast_poll_delay = std::chrono::microseconds(1000);

        // Pure in-memory metadata context simulating an agent's local serializer
        // and remote-section cache (including checkRemoteMD semantics).
        class mockMetadataContext : public nixlMetadataContext {
        public:
            explicit mockMetadataContext(std::string agent_name,
                                         std::string base_payload = "local_md")
                : agentName_(std::move(agent_name)),
                  basePayload_(std::move(base_payload)) {}

            [[nodiscard]] nixl_status_t
            getLocalMD(nixl_blob_t &blob) override {
                const std::lock_guard lock(mutex_);
                ++getLocalCalls_;
                if (getLocalStatus_ != NIXL_SUCCESS) {
                    return getLocalStatus_;
                }
                blob = agentName_ + "|" + default_metadata_label + "|" + basePayload_;
                return NIXL_SUCCESS;
            }

            [[nodiscard]] nixl_status_t
            getLocalPartialMD(const nixl_reg_dlist_t &descs,
                              nixl_blob_t &blob,
                              const nixl_opt_args_t *extra_params) override {
                const std::lock_guard lock(mutex_);
                ++getLocalPartialCalls_;
                if (getLocalPartialStatus_ != NIXL_SUCCESS) {
                    return getLocalPartialStatus_;
                }
                const std::string label =
                    (extra_params != nullptr && !extra_params->metadataLabel.empty()) ?
                    extra_params->metadataLabel :
                    default_metadata_label;
                blob = agentName_ + "|" + label + "|partial:" + std::to_string(descs.descCount());
                return NIXL_SUCCESS;
            }

            [[nodiscard]] const std::string &
            agentName() const noexcept override {
                return agentName_;
            }

            [[nodiscard]] nixl_status_t
            loadRemoteMD(const nixl_blob_t &blob, std::string &out_name) override {
                const auto first_sep = blob.find('|');
                const auto second_sep = (first_sep != std::string::npos) ?
                    blob.find('|', first_sep + 1) :
                    std::string::npos;
                if (first_sep == std::string::npos || second_sep == std::string::npos) {
                    return NIXL_ERR_INVALID_PARAM;
                }

                const std::string remote = blob.substr(0, first_sep);
                const std::string label = blob.substr(first_sep + 1, second_sep - first_sep - 1);
                const std::string payload = blob.substr(second_sep + 1);

                {
                    const std::lock_guard lock(mutex_);
                    if (loadRemoteStatus_ != NIXL_SUCCESS) {
                        return loadRemoteStatus_;
                    }
                    out_name = remote;
                    remoteCache_[remote][label] = payload;
                }
                cv_.notify_all();
                return NIXL_SUCCESS;
            }

            nixl_status_t
            invalidateRemoteMD(const std::string &remote_name) override {
                bool existed = false;
                {
                    const std::lock_guard lock(mutex_);
                    existed = (remoteCache_.erase(remote_name) > 0U);
                    invalidatedPeers_.push_back(remote_name);
                }
                cv_.notify_all();
                return existed ? NIXL_SUCCESS : NIXL_ERR_NOT_FOUND;
            }

            [[nodiscard]] nixl_status_t
            checkRemoteMD(const std::string &remote_name,
                          const std::string &label = default_metadata_label) const {
                const std::lock_guard lock(mutex_);
                const auto peer_it = remoteCache_.find(remote_name);
                if (peer_it == remoteCache_.end()) {
                    return NIXL_ERR_NOT_FOUND;
                }
                return (peer_it->second.find(label) != peer_it->second.end()) ? NIXL_SUCCESS :
                                                                                NIXL_ERR_NOT_FOUND;
            }

            [[nodiscard]] bool
            waitForCheckRemoteMD(const std::string &remote_name,
                                 nixl_status_t expected,
                                 const std::string &label = default_metadata_label,
                                 std::chrono::milliseconds timeout = worker_deadline) {
                std::unique_lock lock(mutex_);
                return cv_.wait_for(lock, timeout, [&]() {
                    const auto peer_it = remoteCache_.find(remote_name);
                    const nixl_status_t actual =
                        (peer_it != remoteCache_.end() &&
                         peer_it->second.find(label) != peer_it->second.end()) ?
                        NIXL_SUCCESS :
                        NIXL_ERR_NOT_FOUND;
                    return actual == expected;
                });
            }

            [[nodiscard]] std::string
            cachedPayload(const std::string &remote_name,
                          const std::string &label = default_metadata_label) const {
                const std::lock_guard lock(mutex_);
                const auto peer_it = remoteCache_.find(remote_name);
                if (peer_it == remoteCache_.end()) {
                    return {};
                }
                const auto label_it = peer_it->second.find(label);
                return (label_it == peer_it->second.end()) ? std::string{} : label_it->second;
            }

            void
            setGetLocalStatus(nixl_status_t status) {
                const std::lock_guard lock(mutex_);
                getLocalStatus_ = status;
            }

            void
            setGetLocalPartialStatus(nixl_status_t status) {
                const std::lock_guard lock(mutex_);
                getLocalPartialStatus_ = status;
            }

            void
            setLoadRemoteStatus(nixl_status_t status) {
                const std::lock_guard lock(mutex_);
                loadRemoteStatus_ = status;
            }

            [[nodiscard]] std::size_t
            getLocalCalls() const {
                const std::lock_guard lock(mutex_);
                return getLocalCalls_;
            }

            [[nodiscard]] std::size_t
            getLocalPartialCalls() const {
                const std::lock_guard lock(mutex_);
                return getLocalPartialCalls_;
            }

            [[nodiscard]] std::size_t
            invalidationCount(const std::string &remote_name) const {
                const std::lock_guard lock(mutex_);
                return static_cast<std::size_t>(
                    std::count(invalidatedPeers_.begin(), invalidatedPeers_.end(), remote_name));
            }

        private:
            const std::string agentName_;
            const std::string basePayload_;
            mutable std::mutex mutex_;
            std::condition_variable cv_;
            nixl_status_t getLocalStatus_ = NIXL_SUCCESS;
            nixl_status_t getLocalPartialStatus_ = NIXL_SUCCESS;
            nixl_status_t loadRemoteStatus_ = NIXL_SUCCESS;
            std::size_t getLocalCalls_ = 0;
            std::size_t getLocalPartialCalls_ = 0;
            std::unordered_map<std::string, std::unordered_map<std::string, std::string>>
                remoteCache_;
            std::vector<std::string> invalidatedPeers_;
        };

        // Shared in-memory KV + watch broker (zero sockets, zero etcd/TCPStore).
        class inMemoryMetadataStore {
        public:
            using watch_cb_t = std::function<void(const std::string &)>;

            void
            put(const std::string &agent, const std::string &label, nixl_blob_t blob) {
                const std::lock_guard lock(mutex_);
                entries_[makeKey(agent, label)] = std::move(blob);
            }

            [[nodiscard]] nixl_status_t
            get(const std::string &agent, const std::string &label, nixl_blob_t &out_blob) const {
                const std::lock_guard lock(mutex_);
                const auto it = entries_.find(makeKey(agent, label));
                if (it == entries_.end()) {
                    return NIXL_ERR_NOT_FOUND;
                }
                out_blob = it->second;
                return NIXL_SUCCESS;
            }

            void
            watchInvalidation(const std::string &agent, const void *owner, watch_cb_t cb) {
                const std::lock_guard lock(mutex_);
                watchers_[agent].push_back(watchEntry{owner, std::move(cb)});
            }

            void
            removeWatchersFor(const void *owner) {
                const std::lock_guard lock(mutex_);
                for (auto &[_, entries] : watchers_) {
                    std::erase_if(
                        entries, [owner](const watchEntry &entry) { return entry.owner == owner; });
                }
            }

            void
            eraseAllForAgent(const std::string &agent,
                             const std::unordered_set<std::string> &labels) {
                std::vector<watch_cb_t> callbacks;
                {
                    const std::lock_guard lock(mutex_);
                    for (const auto &label : labels) {
                        entries_.erase(makeKey(agent, label));
                    }
                    const auto it = watchers_.find(agent);
                    if (it != watchers_.end()) {
                        callbacks.reserve(it->second.size());
                        for (const auto &entry : it->second) {
                            callbacks.push_back(entry.callback);
                        }
                    }
                }
                for (const auto &cb : callbacks) {
                    cb(agent);
                }
            }

        private:
            struct watchEntry {
                const void *owner;
                watch_cb_t callback;
            };

            [[nodiscard]] static std::string
            makeKey(const std::string &agent, const std::string &label) {
                return label + "/" + agent;
            }

            mutable std::mutex mutex_;
            std::unordered_map<std::string, nixl_blob_t> entries_;
            std::unordered_map<std::string, std::vector<watchEntry>> watchers_;
        };

        // Pure in-memory nixlMetadataBackend built on nixlMetadataWorker.
        class inMemoryMetadataBackend : public nixlMetadataBackend {
        public:
            inMemoryMetadataBackend(nixlMetadataContext &ctx, inMemoryMetadataStore &store)
                : ctx_(ctx),
                  store_(store) {}

            ~inMemoryMetadataBackend() override {
                stop();
            }

            [[nodiscard]] std::string_view
            name() const override {
                return "IN_MEMORY_MOCK";
            }

            [[nodiscard]] bool
            usesThread() const override {
                return true;
            }

            void
            start() override {
                worker_.start([]() {}, fast_poll_delay);
            }

            void
            stop() override {
                store_.removeWatchersFor(this);
                worker_.stop();
            }

            [[nodiscard]] nixl_status_t
            sendLocal(const nixl_opt_args_t * /*extra_params*/) override {
                nixl_blob_t blob;
                const nixl_status_t ret = ctx_.getLocalMD(blob);
                if (ret != NIXL_SUCCESS) {
                    return ret;
                }
                worker_.submit([this, blob = std::move(blob)]() mutable {
                    publishedLabels_.insert(default_metadata_label);
                    store_.put(ctx_.agentName(), default_metadata_label, std::move(blob));
                    ++completedTasks_;
                });
                return NIXL_SUCCESS;
            }

            [[nodiscard]] nixl_status_t
            sendLocalPartial(const nixl_reg_dlist_t &descs,
                             const nixl_opt_args_t *extra_params) override {
                if (extra_params == nullptr || extra_params->metadataLabel.empty()) {
                    return NIXL_ERR_INVALID_PARAM;
                }
                nixl_blob_t blob;
                const nixl_status_t ret = ctx_.getLocalPartialMD(descs, blob, extra_params);
                if (ret != NIXL_SUCCESS) {
                    return ret;
                }
                const std::string label = extra_params->metadataLabel;
                worker_.submit([this, label, blob = std::move(blob)]() mutable {
                    publishedLabels_.insert(label);
                    store_.put(ctx_.agentName(), label, std::move(blob));
                    ++completedTasks_;
                });
                return NIXL_SUCCESS;
            }

            [[nodiscard]] nixl_status_t
            fetchRemote(const std::string &remote_name,
                        const nixl_opt_args_t *extra_params) override {
                if (remote_name.empty()) {
                    return NIXL_ERR_INVALID_PARAM;
                }
                const std::string label =
                    (extra_params != nullptr && !extra_params->metadataLabel.empty()) ?
                    extra_params->metadataLabel :
                    default_metadata_label;

                worker_.submit([this, remote_name, label]() {
                    nixl_blob_t blob;
                    const nixl_status_t get_status = store_.get(remote_name, label, blob);
                    if (get_status != NIXL_SUCCESS) {
                        lastFetchStatus_.store(get_status, std::memory_order_release);
                        ++completedTasks_;
                        return;
                    }
                    std::string loaded_name;
                    const nixl_status_t load_status = ctx_.loadRemoteMD(blob, loaded_name);
                    lastFetchStatus_.store(load_status, std::memory_order_release);
                    if (load_status == NIXL_SUCCESS) {
                        store_.watchInvalidation(
                            remote_name, this, [this](const std::string &peer) {
                                worker_.submit(
                                    [this, peer]() { (void)ctx_.invalidateRemoteMD(peer); });
                            });
                    }
                    ++completedTasks_;
                });
                return NIXL_SUCCESS;
            }

            [[nodiscard]] nixl_status_t
            invalidateLocal(const nixl_opt_args_t * /*extra_params*/) override {
                worker_.submit([this]() {
                    store_.eraseAllForAgent(ctx_.agentName(), publishedLabels_);
                    publishedLabels_.clear();
                    ++completedTasks_;
                });
                return NIXL_SUCCESS;
            }

            void
            submitCustomTask(nixl_metadata_task_t task) {
                worker_.submit(std::move(task));
            }

            [[nodiscard]] std::size_t
            completedTasks() const noexcept {
                return completedTasks_.load(std::memory_order_acquire);
            }

            [[nodiscard]] nixl_status_t
            lastFetchStatus() const noexcept {
                return lastFetchStatus_.load(std::memory_order_acquire);
            }

        private:
            nixlMetadataContext &ctx_;
            inMemoryMetadataStore &store_;
            std::unordered_set<std::string> publishedLabels_;
            std::atomic<std::size_t> completedTasks_{0};
            std::atomic<nixl_status_t> lastFetchStatus_{NIXL_SUCCESS};
            nixlMetadataWorker worker_;
        };

        class minimalDefaultBackend : public nixlMetadataBackend {
        public:
            [[nodiscard]] std::string_view
            name() const override {
                return "MINIMAL_DEFAULT";
            }

            [[nodiscard]] nixl_status_t
            sendLocal(const nixl_opt_args_t *) override {
                return NIXL_SUCCESS;
            }

            [[nodiscard]] nixl_status_t
            sendLocalPartial(const nixl_reg_dlist_t &, const nixl_opt_args_t *) override {
                return NIXL_SUCCESS;
            }

            [[nodiscard]] nixl_status_t
            fetchRemote(const std::string &, const nixl_opt_args_t *) override {
                return NIXL_SUCCESS;
            }

            [[nodiscard]] nixl_status_t
            invalidateLocal(const nixl_opt_args_t *) override {
                return NIXL_SUCCESS;
            }
        };

        class gmockMetadataBackend : public nixlMetadataBackend {
        public:
            MOCK_METHOD(std::string_view, name, (), (const, override));
            MOCK_METHOD(nixl_status_t, sendLocal, (const nixl_opt_args_t *), (override));
            MOCK_METHOD(nixl_status_t,
                        sendLocalPartial,
                        (const nixl_reg_dlist_t &, const nixl_opt_args_t *),
                        (override));
            MOCK_METHOD(nixl_status_t,
                        fetchRemote,
                        (const std::string &, const nixl_opt_args_t *),
                        (override));
            MOCK_METHOD(nixl_status_t, invalidateLocal, (const nixl_opt_args_t *), (override));
        };

    } // namespace

    // -------------------------------------------------------------------------
    // 1. nixlMDManager pure CPU / zero-socket unit tests
    // -------------------------------------------------------------------------

    class mdManagerUnitTest : public testing::Test {
    protected:
        void
        SetUp() override {
            env_.unsetVar("NIXL_ETCD_ENDPOINTS");
            env_.unsetVar("NIXL_TCPSTORE_ENDPOINT");
            config_.useListenThread = false;
            config_.listenPort = 0;
            config_.workerDelay = fast_poll_delay;
        }

        ScopedEnv env_;
        nixlMDConfig config_;
    };

    TEST_F(mdManagerUnitTest, DefaultNoCentralizedBackendReportsP2PAndRejectsNoAddressCalls) {
        EXPECT_FALSE(nixlMDManager::etcdConfigured());

        mockMetadataContext ctx("no_store_agent");
        nixlMDManager manager(ctx, config_);

        EXPECT_EQ(manager.backendName(), "P2P");
        EXPECT_TRUE(manager.usesThread());

#if HAVE_ETCD
        constexpr nixl_status_t expected_no_transport = NIXL_ERR_INVALID_PARAM;
#else
        constexpr nixl_status_t expected_no_transport = NIXL_ERR_NOT_SUPPORTED;
#endif

        const nixl_reg_dlist_t descs(DRAM_SEG);
        EXPECT_EQ(manager.sendLocalMD(nullptr), expected_no_transport);
        EXPECT_EQ(manager.sendLocalPartialMD(descs, nullptr), expected_no_transport);
        EXPECT_EQ(manager.fetchRemoteMD("peer_x", nullptr), expected_no_transport);
        EXPECT_EQ(manager.invalidateLocalMD(nullptr), expected_no_transport);

        // extra_params with an empty ipAddr still routes to the (absent) name backend.
        nixl_opt_args_t empty_addr;
        empty_addr.metadataLabel = "custom_label";
        EXPECT_EQ(manager.sendLocalMD(&empty_addr), expected_no_transport);
        EXPECT_EQ(manager.sendLocalPartialMD(descs, &empty_addr), expected_no_transport);
        EXPECT_EQ(manager.fetchRemoteMD("peer_x", &empty_addr), expected_no_transport);
        EXPECT_EQ(manager.invalidateLocalMD(&empty_addr), expected_no_transport);
    }

    TEST_F(mdManagerUnitTest, AddressRoutedCallsPropagateContextErrorsWithoutSockets) {
        mockMetadataContext ctx("addr_error_agent");
        ctx.setGetLocalStatus(NIXL_ERR_BACKEND);
        ctx.setGetLocalPartialStatus(NIXL_ERR_INVALID_PARAM);

        nixlMDManager manager(ctx, config_);

        nixl_opt_args_t peer_args;
        peer_args.ipAddr = "127.0.0.1";
        peer_args.port = 12345;

        // P2P backend validates and serializes synchronously before posting any I/O.
        EXPECT_EQ(manager.sendLocalMD(&peer_args), NIXL_ERR_BACKEND);
        EXPECT_EQ(ctx.getLocalCalls(), 1U);

        const nixl_reg_dlist_t descs(DRAM_SEG);
        EXPECT_EQ(manager.sendLocalPartialMD(descs, &peer_args), NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(ctx.getLocalPartialCalls(), 1U);
    }

    TEST_F(mdManagerUnitTest, MalformedTcpStoreEndpointThrowsInConstructor) {
        env_.addVar("NIXL_TCPSTORE_ENDPOINT", "missing_port");
        mockMetadataContext ctx("bad_endpoint_agent");
        EXPECT_THROW((void)nixlMDManager(ctx, config_), std::runtime_error);
    }

    TEST_F(mdManagerUnitTest, StartStopIdempotentAndDestructionWithoutStart) {
        mockMetadataContext ctx("lifecycle_agent");

        {
            nixlMDManager unstarted_manager(ctx, config_);
            EXPECT_EQ(unstarted_manager.backendName(), "P2P");
        }

        nixlMDManager manager(ctx, config_);
        manager.start();
        manager.stop();
        manager.stop();
        manager.stop();
    }

#if HAVE_ETCD
    TEST_F(mdManagerUnitTest, EtcdAndTcpStoreAreMutuallyExclusive) {
        env_.addVar("NIXL_ETCD_ENDPOINTS", "http://127.0.0.1:2379");
        env_.addVar("NIXL_TCPSTORE_ENDPOINT", "127.0.0.1:29500");

        EXPECT_TRUE(nixlMDManager::etcdConfigured());
        mockMetadataContext ctx("conflict_agent");
        EXPECT_THROW((void)nixlMDManager(ctx, config_), std::runtime_error);
    }
#endif

    // -------------------------------------------------------------------------
    // 2. Pure in-memory mock nixlMetadataBackend tests (zero sockets)
    // -------------------------------------------------------------------------

    TEST(metadataBackendMockTest, DefaultInterfaceVirtuals) {
        minimalDefaultBackend backend;
        nixlMetadataBackend &iface = backend;

        EXPECT_EQ(iface.name(), "MINIMAL_DEFAULT");
        EXPECT_FALSE(iface.usesThread());
        iface.start();
        iface.stop();
    }

    TEST(metadataBackendMockTest, SendFetchCheckRemoteMDAndLabelIsolation) {
        inMemoryMetadataStore store;
        mockMetadataContext ctx_a("agent_alpha", "alpha_full");
        mockMetadataContext ctx_b("agent_beta", "beta_full");

        inMemoryMetadataBackend backend_a(ctx_a, store);
        inMemoryMetadataBackend backend_b(ctx_b, store);
        backend_a.start();
        backend_b.start();

        EXPECT_EQ(backend_a.name(), "IN_MEMORY_MOCK");
        EXPECT_TRUE(backend_a.usesThread());
        EXPECT_EQ(ctx_b.checkRemoteMD("agent_alpha"), NIXL_ERR_NOT_FOUND);

        const auto waitForTasks = [](const inMemoryMetadataBackend &backend,
                                     const std::size_t expected) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (backend.completedTasks() < expected &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return backend.completedTasks() >= expected;
        };

        // Publish full metadata and fetch by name.
        ASSERT_EQ(backend_a.sendLocal(nullptr), NIXL_SUCCESS);
        ASSERT_TRUE(waitForTasks(backend_a, 1U));
        ASSERT_EQ(backend_b.fetchRemote("agent_alpha", nullptr), NIXL_SUCCESS);

        ASSERT_TRUE(ctx_b.waitForCheckRemoteMD("agent_alpha", NIXL_SUCCESS));
        EXPECT_EQ(ctx_b.checkRemoteMD("agent_alpha"), NIXL_SUCCESS);
        EXPECT_EQ(ctx_b.cachedPayload("agent_alpha"), "alpha_full");

        // Partial metadata requires a non-empty metadataLabel.
        nixl_reg_dlist_t descs_one(DRAM_SEG);
        descs_one.addDesc(nixlBlobDesc(0x1000, 64, 0, ""));
        nixl_reg_dlist_t descs_two(DRAM_SEG);
        descs_two.addDesc(nixlBlobDesc(0x2000, 64, 0, ""));
        descs_two.addDesc(nixlBlobDesc(0x3000, 64, 0, ""));

        EXPECT_EQ(backend_a.sendLocalPartial(descs_one, nullptr), NIXL_ERR_INVALID_PARAM);
        nixl_opt_args_t empty_label;
        EXPECT_EQ(backend_a.sendLocalPartial(descs_one, &empty_label), NIXL_ERR_INVALID_PARAM);

        nixl_opt_args_t label_a;
        label_a.metadataLabel = "shard_a";
        nixl_opt_args_t label_b;
        label_b.metadataLabel = "shard_b";

        ASSERT_EQ(backend_a.sendLocalPartial(descs_one, &label_a), NIXL_SUCCESS);
        ASSERT_EQ(backend_a.sendLocalPartial(descs_two, &label_b), NIXL_SUCCESS);
        ASSERT_TRUE(waitForTasks(backend_a, 3U));

        ASSERT_EQ(backend_b.fetchRemote("agent_alpha", &label_a), NIXL_SUCCESS);
        ASSERT_TRUE(ctx_b.waitForCheckRemoteMD("agent_alpha", NIXL_SUCCESS, "shard_a"));
        EXPECT_EQ(ctx_b.cachedPayload("agent_alpha", "shard_a"), "partial:1");
        EXPECT_EQ(ctx_b.checkRemoteMD("agent_alpha", "shard_b"), NIXL_ERR_NOT_FOUND);

        ASSERT_EQ(backend_b.fetchRemote("agent_alpha", &label_b), NIXL_SUCCESS);
        ASSERT_TRUE(ctx_b.waitForCheckRemoteMD("agent_alpha", NIXL_SUCCESS, "shard_b"));
        EXPECT_EQ(ctx_b.cachedPayload("agent_alpha", "shard_b"), "partial:2");

        // Default metadata remained intact alongside labeled partial entries.
        EXPECT_EQ(ctx_b.cachedPayload("agent_alpha"), "alpha_full");

        backend_a.stop();
        backend_b.stop();
    }

    TEST(metadataBackendMockTest, InvalidateLocalTriggersWatchInvalidationCallback) {
        inMemoryMetadataStore store;
        mockMetadataContext ctx_a("watched_sender", "watched_blob");
        mockMetadataContext ctx_b("watcher_peer");

        // Declare backend_b before backend_a so even on early ASSERT failure,
        // backend_a stops and joins before backend_b is destroyed.
        inMemoryMetadataBackend backend_b(ctx_b, store);
        inMemoryMetadataBackend backend_a(ctx_a, store);
        backend_a.start();
        backend_b.start();

        nixl_reg_dlist_t descs(DRAM_SEG);
        descs.addDesc(nixlBlobDesc(0x4000, 64, 0, ""));
        nixl_opt_args_t partial_args;
        partial_args.metadataLabel = "partial_lbl";

        ASSERT_EQ(backend_a.sendLocal(nullptr), NIXL_SUCCESS);
        ASSERT_EQ(backend_a.sendLocalPartial(descs, &partial_args), NIXL_SUCCESS);
        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (backend_a.completedTasks() < 2U &&
               std::chrono::steady_clock::now() < wait_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ASSERT_GE(backend_a.completedTasks(), 2U);
        ASSERT_EQ(backend_b.fetchRemote("watched_sender", nullptr), NIXL_SUCCESS);
        ASSERT_TRUE(ctx_b.waitForCheckRemoteMD("watched_sender", NIXL_SUCCESS));

        ASSERT_EQ(backend_a.invalidateLocal(nullptr), NIXL_SUCCESS);

        ASSERT_TRUE(ctx_b.waitForCheckRemoteMD("watched_sender", NIXL_ERR_NOT_FOUND));
        EXPECT_EQ(ctx_b.checkRemoteMD("watched_sender"), NIXL_ERR_NOT_FOUND);
        EXPECT_GE(ctx_b.invalidationCount("watched_sender"), 1U);

        // Stop sender first so no invalidation callbacks can fire while stopping watcher.
        backend_a.stop();

        // Re-fetching either default or partial label now observes NIXL_ERR_NOT_FOUND.
        ASSERT_EQ(backend_b.fetchRemote("watched_sender", nullptr), NIXL_SUCCESS);
        ASSERT_EQ(backend_b.fetchRemote("watched_sender", &partial_args), NIXL_SUCCESS);
        backend_b.stop();
        EXPECT_EQ(backend_b.lastFetchStatus(), NIXL_ERR_NOT_FOUND);
        EXPECT_EQ(ctx_b.checkRemoteMD("watched_sender"), NIXL_ERR_NOT_FOUND);
    }

    TEST(metadataBackendMockTest, ErrorPropagationFromMockBackendAndContext) {
        using testing::_;
        using testing::Return;

        gmockMetadataBackend mock_backend;
        nixlMetadataBackend &iface = mock_backend;
        const nixl_reg_dlist_t descs(DRAM_SEG);

        EXPECT_CALL(mock_backend, sendLocal(nullptr)).WillOnce(Return(NIXL_ERR_BACKEND));
        EXPECT_CALL(mock_backend, sendLocalPartial(_, nullptr))
            .WillOnce(Return(NIXL_ERR_INVALID_PARAM));
        EXPECT_CALL(mock_backend, fetchRemote("missing_peer", nullptr))
            .WillOnce(Return(NIXL_ERR_NOT_FOUND));
        EXPECT_CALL(mock_backend, invalidateLocal(nullptr))
            .WillOnce(Return(NIXL_ERR_NOT_SUPPORTED));

        EXPECT_EQ(iface.sendLocal(nullptr), NIXL_ERR_BACKEND);
        EXPECT_EQ(iface.sendLocalPartial(descs, nullptr), NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(iface.fetchRemote("missing_peer", nullptr), NIXL_ERR_NOT_FOUND);
        EXPECT_EQ(iface.invalidateLocal(nullptr), NIXL_ERR_NOT_SUPPORTED);

        // Also verify context error propagation in the in-memory backend.
        inMemoryMetadataStore store;
        mockMetadataContext ctx_a("err_source");
        mockMetadataContext ctx_b("err_dest");

        ctx_a.setGetLocalStatus(NIXL_ERR_BACKEND);
        ctx_a.setGetLocalPartialStatus(NIXL_ERR_MISMATCH);
        ctx_b.setLoadRemoteStatus(NIXL_ERR_BACKEND);

        inMemoryMetadataBackend backend_a(ctx_a, store);
        inMemoryMetadataBackend backend_b(ctx_b, store);
        backend_a.start();
        backend_b.start();

        EXPECT_EQ(backend_a.sendLocal(nullptr), NIXL_ERR_BACKEND);
        nixl_opt_args_t labeled;
        labeled.metadataLabel = "err_lbl";
        EXPECT_EQ(backend_a.sendLocalPartial(descs, &labeled), NIXL_ERR_MISMATCH);
        EXPECT_EQ(backend_b.fetchRemote("", nullptr), NIXL_ERR_INVALID_PARAM);

        // Put a blob directly so fetchRemote reaches ctx_b.loadRemoteMD and records the error.
        store.put("err_source", default_metadata_label, "err_source|metadata|payload");
        ASSERT_EQ(backend_b.fetchRemote("err_source", nullptr), NIXL_SUCCESS);

        backend_a.stop();
        backend_b.stop();
        EXPECT_EQ(backend_b.lastFetchStatus(), NIXL_ERR_BACKEND);
        EXPECT_EQ(ctx_b.checkRemoteMD("err_source"), NIXL_ERR_NOT_FOUND);
    }

    TEST(metadataBackendMockTest, CleanTeardownDrainsPendingRequests) {
        constexpr std::size_t pending_requests = 20;

        inMemoryMetadataStore store;
        mockMetadataContext ctx("drain_agent");
        inMemoryMetadataBackend backend(ctx, store);
        backend.start();

        std::promise<void> gate_entered;
        auto gate_entered_future = gate_entered.get_future();
        std::promise<void> release_gate;
        auto release_gate_future = release_gate.get_future().share();

        backend.submitCustomTask([&gate_entered, release_gate_future]() {
            gate_entered.set_value();
            release_gate_future.wait();
        });
        ASSERT_EQ(gate_entered_future.wait_for(worker_deadline), std::future_status::ready);

        // Queue requests behind the blocked worker task.
        for (std::size_t i = 0; i < pending_requests; ++i) {
            ASSERT_EQ(backend.sendLocal(nullptr), NIXL_SUCCESS);
        }

        // Release the gate and stop concurrently so stop() drains every queued request.
        std::thread releaser([&release_gate]() { release_gate.set_value(); });
        backend.stop();
        releaser.join();

        EXPECT_EQ(backend.completedTasks(), pending_requests);
    }

    // -------------------------------------------------------------------------
    // 3. Direct nixlMetadataWorker unit tests
    // -------------------------------------------------------------------------

    TEST(metadataWorkerCpuTest, QueuedTasksExecuteInFifoOrder) {
        constexpr std::size_t task_count = 32;

        nixlMetadataWorker worker;
        worker.start([]() {}, fast_poll_delay);

        std::promise<void> started;
        auto started_future = started.get_future();
        std::promise<void> go;
        auto go_future = go.get_future().share();

        worker.submit([&started, go_future]() {
            started.set_value();
            go_future.wait();
        });
        ASSERT_EQ(started_future.wait_for(worker_deadline), std::future_status::ready);

        std::vector<std::size_t> observed;
        observed.reserve(task_count);
        for (std::size_t i = 0; i < task_count; ++i) {
            worker.submit([&observed, i]() { observed.push_back(i); });
        }

        go.set_value();
        worker.stop();

        ASSERT_EQ(observed.size(), task_count);
        for (std::size_t i = 0; i < task_count; ++i) {
            EXPECT_EQ(observed[i], i);
        }
    }

    TEST(metadataWorkerCpuTest, ExceptionsInTasksAndPollCallbacksAreIsolated) {
        nixlMetadataWorker worker;
        std::atomic<int> poll_throws{0};
        std::atomic<int> surviving_tasks{0};
        std::promise<void> poll_threw;
        auto poll_threw_future = poll_threw.get_future();

        worker.start(
            [&poll_throws, &poll_threw]() {
                if (poll_throws.fetch_add(1, std::memory_order_relaxed) == 0) {
                    poll_threw.set_value();
                    throw std::runtime_error("simulated poll failure");
                }
            },
            fast_poll_delay);

        worker.submit([]() { throw std::runtime_error("simulated std exception"); });
        worker.submit([]() { throw 42; });
        ASSERT_EQ(poll_threw_future.wait_for(worker_deadline), std::future_status::ready);
        worker.submit(
            [&surviving_tasks]() { surviving_tasks.fetch_add(1, std::memory_order_relaxed); });
        worker.submit(
            [&surviving_tasks]() { surviving_tasks.fetch_add(1, std::memory_order_relaxed); });

        worker.stop();

        EXPECT_GE(poll_throws.load(std::memory_order_relaxed), 1);
        EXPECT_EQ(surviving_tasks.load(std::memory_order_relaxed), 2);
    }

    TEST(metadataWorkerCpuTest, IdempotentStartStopAndRestartability) {
        nixlMetadataWorker worker;
        const auto main_tid = std::this_thread::get_id();

        // Idle worker runs tasks inline on caller thread.
        std::thread::id inline_tid;
        worker.submit([&inline_tid]() { inline_tid = std::this_thread::get_id(); });
        EXPECT_EQ(inline_tid, main_tid);

        // Double start is a no-op; task runs on worker thread.
        worker.start([]() {}, fast_poll_delay);
        worker.start([]() {}, fast_poll_delay);

        std::atomic<std::thread::id> first_run_tid{};
        worker.submit([&first_run_tid]() { first_run_tid.store(std::this_thread::get_id()); });
        worker.stop();
        worker.stop();

        EXPECT_NE(first_run_tid.load(), std::thread::id{});
        EXPECT_NE(first_run_tid.load(), main_tid);

        // After stop, worker runs inline again until restarted.
        std::thread::id between_tid;
        worker.submit([&between_tid]() { between_tid = std::this_thread::get_id(); });
        EXPECT_EQ(between_tid, main_tid);

        // Restart runs tasks on a worker thread again.
        worker.start([]() {}, fast_poll_delay);
        std::atomic<std::thread::id> second_run_tid{};
        worker.submit([&second_run_tid]() { second_run_tid.store(std::this_thread::get_id()); });
        worker.stop();

        EXPECT_NE(second_run_tid.load(), std::thread::id{});
        EXPECT_NE(second_run_tid.load(), main_tid);
    }

    TEST(metadataWorkerCpuTest, DestructorDrainsPendingTasksCleanly) {
        constexpr int total_tasks = 16;
        std::atomic<int> completed{0};

        {
            nixlMetadataWorker worker;
            worker.start([]() {}, fast_poll_delay);
            for (int i = 0; i < total_tasks; ++i) {
                worker.submit(
                    [&completed]() { completed.fetch_add(1, std::memory_order_relaxed); });
            }
        }

        EXPECT_EQ(completed.load(std::memory_order_relaxed), total_tasks);
    }

} // namespace cpu_suite
} // namespace gtest
