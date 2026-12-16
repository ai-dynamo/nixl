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
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <latch>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <asio.hpp>

#include "common.h"
#include "mocks/fake_tcpstore_server.h"
#include "nixl_md_config.h"
#include "nixl_md_manager.h"
#include "nixl_metadata_context.h"
#include "nixl_tcpstore_client_async.h"
#include "nixl_tcpstore_metadata_backend.h"
#include "nixl_types.h"

namespace gtest {
namespace cpu_suite {

    namespace {

        constexpr auto test_deadline = std::chrono::seconds(5);
        constexpr auto default_connect_timeout = std::chrono::milliseconds(1000);
        constexpr auto default_op_timeout = std::chrono::milliseconds(1000);
        constexpr auto short_timeout = std::chrono::milliseconds(60);
        constexpr auto slow_server_delay = std::chrono::milliseconds(350);

        template<typename predicateT>
        [[nodiscard]] bool
        waitUntil(predicateT &&pred, std::chrono::milliseconds timeout = test_deadline) {
            const auto deadline = std::chrono::steady_clock::now() + timeout;
            while (!pred()) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    return false;
                }
                std::this_thread::yield();
            }
            return true;
        }

        class ioThreadRunner {
        public:
            ioThreadRunner() : workGuard_(asio::make_work_guard(ioContext_)) {
                thread_ = std::thread([this]() { ioContext_.run(); });
            }

            ~ioThreadRunner() {
                stop();
            }

            ioThreadRunner(const ioThreadRunner &) = delete;
            ioThreadRunner &
            operator=(const ioThreadRunner &) = delete;

            [[nodiscard]] asio::io_context &
            context() noexcept {
                return ioContext_;
            }

            void
            flush() {
                std::promise<void> done;
                auto future = done.get_future();
                asio::post(ioContext_, [&done]() { done.set_value(); });
                ASSERT_EQ(future.wait_for(test_deadline), std::future_status::ready);
            }

            void
            stop() {
                workGuard_.reset();
                if (thread_.joinable()) {
                    thread_.join();
                }
            }

        private:
            asio::io_context ioContext_;
            asio::executor_work_guard<asio::io_context::executor_type> workGuard_;
            std::thread thread_;
        };

        class scopedTcpStoreClient {
        public:
            scopedTcpStoreClient(std::string host,
                                 std::uint16_t port,
                                 std::chrono::milliseconds connect_timeout,
                                 std::chrono::milliseconds op_timeout)
                : client_(std::move(host), port, connect_timeout, op_timeout, io_.context()) {}

            ~scopedTcpStoreClient() {
                stop();
            }

            scopedTcpStoreClient(const scopedTcpStoreClient &) = delete;
            scopedTcpStoreClient &
            operator=(const scopedTcpStoreClient &) = delete;

            [[nodiscard]] nixlTcpStoreClientAsync &
            client() noexcept {
                return client_;
            }

            [[nodiscard]] ioThreadRunner &
            io() noexcept {
                return io_;
            }

            void
            stop() {
                if (stopped_) {
                    return;
                }
                stopped_ = true;
                client_.close();
                io_.stop();
            }

        private:
            ioThreadRunner io_;
            nixlTcpStoreClientAsync client_;
            bool stopped_ = false;
        };

        struct getResult {
            asio::error_code error;
            std::optional<std::string> value;
            std::thread::id callbackThread;
        };

        struct deleteResult {
            asio::error_code error;
            bool deleted = false;
            std::thread::id callbackThread;
        };

        struct setResult {
            asio::error_code error;
            std::thread::id callbackThread;
        };

        [[nodiscard]] setResult
        syncSet(nixlTcpStoreClientAsync &client,
                const std::string &key,
                std::string value,
                std::chrono::milliseconds timeout = test_deadline) {
            auto promise = std::make_shared<std::promise<setResult>>();
            auto future = promise->get_future();
            client.set(key, std::move(value), [promise](asio::error_code ec) {
                promise->set_value(setResult{ec, std::this_thread::get_id()});
            });
            if (future.wait_for(timeout) != std::future_status::ready) {
                ADD_FAILURE() << "Timed out waiting for async TCPStore SET on key: " << key;
                return setResult{asio::error::timed_out, std::thread::id{}};
            }
            return future.get();
        }

        [[nodiscard]] getResult
        syncGet(nixlTcpStoreClientAsync &client,
                const std::string &key,
                std::chrono::milliseconds timeout = test_deadline) {
            auto promise = std::make_shared<std::promise<getResult>>();
            auto future = promise->get_future();
            client.get(key, [promise](asio::error_code ec, std::optional<std::string> val) {
                promise->set_value(getResult{ec, std::move(val), std::this_thread::get_id()});
            });
            if (future.wait_for(timeout) != std::future_status::ready) {
                ADD_FAILURE() << "Timed out waiting for async TCPStore GET on key: " << key;
                return getResult{asio::error::timed_out, std::nullopt, std::thread::id{}};
            }
            return future.get();
        }

        [[nodiscard]] deleteResult
        syncDelete(nixlTcpStoreClientAsync &client,
                   const std::string &key,
                   std::chrono::milliseconds timeout = test_deadline) {
            auto promise = std::make_shared<std::promise<deleteResult>>();
            auto future = promise->get_future();
            client.deleteKey(key, [promise](asio::error_code ec, bool deleted) {
                promise->set_value(deleteResult{ec, deleted, std::this_thread::get_id()});
            });
            if (future.wait_for(timeout) != std::future_status::ready) {
                ADD_FAILURE() << "Timed out waiting for async TCPStore DELETE on key: " << key;
                return deleteResult{asio::error::timed_out, false, std::thread::id{}};
            }
            return future.get();
        }

        [[nodiscard]] std::string
        encodeFakeBlob(const std::string &embedded_agent_name, const std::string &payload) {
            const std::uint32_t name_len = static_cast<std::uint32_t>(embedded_agent_name.size());
            std::string blob;
            blob.reserve(sizeof(name_len) + embedded_agent_name.size() + payload.size());
            blob.append(reinterpret_cast<const char *>(&name_len), sizeof(name_len));
            blob.append(embedded_agent_name);
            blob.append(payload);
            return blob;
        }

        [[nodiscard]] bool
        decodeFakeBlob(const nixl_blob_t &blob, std::string &out_name, std::string &out_payload) {
            if (blob.size() < sizeof(std::uint32_t)) {
                return false;
            }
            std::uint32_t name_len = 0;
            std::memcpy(&name_len, blob.data(), sizeof(name_len));
            if (sizeof(name_len) + name_len > blob.size()) {
                return false;
            }
            out_name.assign(blob.data() + sizeof(name_len), name_len);
            out_payload.assign(blob.data() + sizeof(name_len) + name_len,
                               blob.size() - sizeof(name_len) - name_len);
            return true;
        }

        class fakeMetadataContext : public nixlMetadataContext {
        public:
            explicit fakeMetadataContext(std::string agent_name,
                                         std::string payload = "default_payload")
                : agentName_(std::move(agent_name)),
                  embeddedName_(agentName_),
                  localPayload_(std::move(payload)) {}

            [[nodiscard]] nixl_status_t
            getLocalMD(nixl_blob_t &blob) override {
                const std::lock_guard lock(mutex_);
                if (getLocalStatus_ != NIXL_SUCCESS) {
                    return getLocalStatus_;
                }
                blob = encodeFakeBlob(embeddedName_, localPayload_);
                return NIXL_SUCCESS;
            }

            [[nodiscard]] nixl_status_t
            getLocalPartialMD(const nixl_reg_dlist_t &descs,
                              nixl_blob_t &blob,
                              const nixl_opt_args_t *extra_params) override {
                const std::lock_guard lock(mutex_);
                if (getLocalPartialStatus_ != NIXL_SUCCESS) {
                    return getLocalPartialStatus_;
                }
                const std::string label =
                    (extra_params != nullptr) ? extra_params->metadataLabel : std::string{};
                const std::string payload = "partial:" + label + ":" +
                    std::to_string(descs.descCount()) + ":" + localPayload_;
                blob = encodeFakeBlob(embeddedName_, payload);
                return NIXL_SUCCESS;
            }

            [[nodiscard]] const std::string &
            agentName() const noexcept override {
                return agentName_;
            }

            [[nodiscard]] nixl_status_t
            loadRemoteMD(const nixl_blob_t &blob, std::string &out_name) override {
                std::string decoded_name;
                std::string decoded_payload;
                if (!decodeFakeBlob(blob, decoded_name, decoded_payload)) {
                    return NIXL_ERR_INVALID_PARAM;
                }
                {
                    const std::lock_guard lock(mutex_);
                    if (loadRemoteStatus_ != NIXL_SUCCESS) {
                        return loadRemoteStatus_;
                    }
                    out_name = decoded_name;
                    loadedBlobs_[decoded_name].push_back(decoded_payload);
                }
                cv_.notify_all();
                return NIXL_SUCCESS;
            }

            nixl_status_t
            invalidateRemoteMD(const std::string &remote_name) override {
                {
                    const std::lock_guard lock(mutex_);
                    invalidatedNames_.push_back(remote_name);
                    loadedBlobs_.erase(remote_name);
                }
                cv_.notify_all();
                return NIXL_SUCCESS;
            }

            void
            setLocalPayload(std::string payload) {
                const std::lock_guard lock(mutex_);
                localPayload_ = std::move(payload);
            }

            void
            setEmbeddedAgentName(std::string name) {
                const std::lock_guard lock(mutex_);
                embeddedName_ = std::move(name);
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

            [[nodiscard]] bool
            waitForLoaded(const std::string &remote_name,
                          std::size_t min_count = 1,
                          std::chrono::milliseconds timeout = test_deadline) {
                std::unique_lock lock(mutex_);
                return cv_.wait_for(lock, timeout, [&]() {
                    const auto it = loadedBlobs_.find(remote_name);
                    return it != loadedBlobs_.end() && it->second.size() >= min_count;
                });
            }

            [[nodiscard]] bool
            waitForInvalidated(const std::string &remote_name,
                               std::chrono::milliseconds timeout = test_deadline) {
                std::unique_lock lock(mutex_);
                return cv_.wait_for(lock, timeout, [&]() {
                    return std::find(invalidatedNames_.begin(),
                                     invalidatedNames_.end(),
                                     remote_name) != invalidatedNames_.end();
                });
            }

            [[nodiscard]] std::vector<std::string>
            loadedPayloads(const std::string &remote_name) const {
                const std::lock_guard lock(mutex_);
                const auto it = loadedBlobs_.find(remote_name);
                if (it == loadedBlobs_.end()) {
                    return {};
                }
                return it->second;
            }

            [[nodiscard]] std::size_t
            loadedCount(const std::string &remote_name) const {
                const std::lock_guard lock(mutex_);
                const auto it = loadedBlobs_.find(remote_name);
                return (it == loadedBlobs_.end()) ? 0U : it->second.size();
            }

        private:
            const std::string agentName_;
            mutable std::mutex mutex_;
            std::condition_variable cv_;
            std::string embeddedName_;
            std::string localPayload_;
            nixl_status_t getLocalStatus_ = NIXL_SUCCESS;
            nixl_status_t getLocalPartialStatus_ = NIXL_SUCCESS;
            nixl_status_t loadRemoteStatus_ = NIXL_SUCCESS;
            std::unordered_map<std::string, std::vector<std::string>> loadedBlobs_;
            std::vector<std::string> invalidatedNames_;
        };

        class scopedTcpStoreBackend {
        public:
            scopedTcpStoreBackend(std::string agent_name,
                                  const nixlMDConfig &config,
                                  std::string payload = "default_payload")
                : ctx_(std::move(agent_name), std::move(payload)),
                  backend_(ctx_, config, io_.context()) {}

            ~scopedTcpStoreBackend() {
                stop();
            }

            scopedTcpStoreBackend(const scopedTcpStoreBackend &) = delete;
            scopedTcpStoreBackend &
            operator=(const scopedTcpStoreBackend &) = delete;

            [[nodiscard]] fakeMetadataContext &
            ctx() noexcept {
                return ctx_;
            }

            [[nodiscard]] ioThreadRunner &
            io() noexcept {
                return io_;
            }

            [[nodiscard]] nixlTcpStoreMetadataBackend &
            backend() noexcept {
                return backend_;
            }

            void
            stop() {
                if (stopped_) {
                    return;
                }
                stopped_ = true;
                backend_.stop();
                io_.stop();
            }

        private:
            fakeMetadataContext ctx_;
            ioThreadRunner io_;
            nixlTcpStoreMetadataBackend backend_;
            bool stopped_ = false;
        };

        [[nodiscard]] std::string
        tcpstoreKey(const std::string &label, const std::string &src_agent) {
            return "nixl/agents/" + label + "/" + src_agent + "/" + nixl_null_agent;
        }

    } // namespace

    // -------------------------------------------------------------------------
    // 1. nixlTcpStoreClientAsync unit tests against FakeTcpStoreServer
    // -------------------------------------------------------------------------

    class tcpStoreClientAsyncTest : public testing::Test {
    protected:
        void
        SetUp() override {
            env_.unsetVar("NIXL_ETCD_ENDPOINTS");
            env_.addVar("NIXL_TCPSTORE_RECONNECT_INTERVAL_MS", "50");
        }

        ScopedEnv env_;
        mocks::FakeTcpStoreServer server_;
    };

    TEST_F(tcpStoreClientAsyncTest, ConnectSetGetDeleteRoundTrip) {
        scopedTcpStoreClient scoped(
            "127.0.0.1", server_.port(), default_connect_timeout, default_op_timeout);
        auto &client = scoped.client();
        client.connect();

        const auto set_res = syncSet(client, "alpha", "value_1");
        EXPECT_FALSE(set_res.error) << set_res.error.message();

        const auto get_res = syncGet(client, "alpha");
        EXPECT_FALSE(get_res.error) << get_res.error.message();
        ASSERT_TRUE(get_res.value.has_value());
        EXPECT_EQ(*get_res.value, "value_1");

        // Upsert overwrites the existing value.
        const auto overwrite_res = syncSet(client, "alpha", "value_2");
        EXPECT_FALSE(overwrite_res.error) << overwrite_res.error.message();
        const auto get_after_overwrite = syncGet(client, "alpha");
        EXPECT_FALSE(get_after_overwrite.error);
        ASSERT_TRUE(get_after_overwrite.value.has_value());
        EXPECT_EQ(*get_after_overwrite.value, "value_2");

        // Missing key resolves via CHECK -> NOT_READY -> nullopt with no error.
        const auto missing_res = syncGet(client, "does_not_exist");
        EXPECT_FALSE(missing_res.error);
        EXPECT_FALSE(missing_res.value.has_value());

        // Deleting an existing key returns true; deleting again returns false.
        const auto del_res = syncDelete(client, "alpha");
        EXPECT_FALSE(del_res.error);
        EXPECT_TRUE(del_res.deleted);

        const auto get_after_del = syncGet(client, "alpha");
        EXPECT_FALSE(get_after_del.error);
        EXPECT_FALSE(get_after_del.value.has_value());

        const auto del_missing = syncDelete(client, "alpha");
        EXPECT_FALSE(del_missing.error);
        EXPECT_FALSE(del_missing.deleted);

        EXPECT_EQ(server_.acceptedConnectionCount(), 1U);
    }

    TEST_F(tcpStoreClientAsyncTest, BinaryPayloadsWithEmbeddedNulsAndLargeBlob) {
        scopedTcpStoreClient scoped(
            "127.0.0.1", server_.port(), default_connect_timeout, default_op_timeout);
        auto &client = scoped.client();

        // Implicit auto-connect without calling connect() first.
        const std::string binary_payload("\x00\x01\xfe\xff\x00nixl\x00\x7f\x80", 13);
        const auto set_bin = syncSet(client, "bin_key", binary_payload);
        EXPECT_FALSE(set_bin.error);

        const auto get_bin = syncGet(client, "bin_key");
        EXPECT_FALSE(get_bin.error);
        ASSERT_TRUE(get_bin.value.has_value());
        EXPECT_EQ(get_bin.value->size(), binary_payload.size());
        EXPECT_EQ(*get_bin.value, binary_payload);

        // Large 256 KiB binary payload containing periodic NUL bytes.
        std::string large_payload(256U * 1024U, '\0');
        for (std::size_t i = 0; i < large_payload.size(); ++i) {
            large_payload[i] = static_cast<char>(i & 0xFFU);
        }
        const auto set_large = syncSet(client, "large_key", large_payload);
        EXPECT_FALSE(set_large.error);

        const auto get_large = syncGet(client, "large_key");
        EXPECT_FALSE(get_large.error);
        ASSERT_TRUE(get_large.value.has_value());
        EXPECT_EQ(*get_large.value, large_payload);

        // Empty value maps to nullopt per nixlTcpStoreClientAsync::get().
        const auto set_empty = syncSet(client, "empty_key", "");
        EXPECT_FALSE(set_empty.error);
        const auto get_empty = syncGet(client, "empty_key");
        EXPECT_FALSE(get_empty.error);
        EXPECT_FALSE(get_empty.value.has_value());

        EXPECT_EQ(server_.acceptedConnectionCount(), 1U);
    }

    TEST_F(tcpStoreClientAsyncTest, ReconnectAfterServerDrop) {
        scopedTcpStoreClient scoped(
            "127.0.0.1", server_.port(), default_connect_timeout, default_op_timeout);
        auto &client = scoped.client();

        ASSERT_FALSE(syncSet(client, "persist_key", "persist_val").error);
        const auto initial_get = syncGet(client, "persist_key");
        ASSERT_FALSE(initial_get.error);
        ASSERT_TRUE(initial_get.value.has_value());
        EXPECT_EQ(*initial_get.value, "persist_val");
        ASSERT_EQ(server_.acceptedConnectionCount(), 1U);

        server_.dropConnections();

        // First request after drop may fail on the closed socket and schedule
        // the 50ms reconnect; subsequent requests queue until reconnect finishes.
        getResult recovered;
        const auto deadline = std::chrono::steady_clock::now() + test_deadline;
        while (std::chrono::steady_clock::now() < deadline) {
            recovered = syncGet(client, "persist_key");
            if (!recovered.error && recovered.value.has_value()) {
                break;
            }
        }

        EXPECT_FALSE(recovered.error) << recovered.error.message();
        ASSERT_TRUE(recovered.value.has_value());
        EXPECT_EQ(*recovered.value, "persist_val");
        EXPECT_GE(server_.acceptedConnectionCount(), 2U);

        ASSERT_FALSE(syncSet(client, "post_drop_key", "fresh_val").error);
        const auto post_get = syncGet(client, "post_drop_key");
        EXPECT_FALSE(post_get.error);
        ASSERT_TRUE(post_get.value.has_value());
        EXPECT_EQ(*post_get.value, "fresh_val");
    }

    TEST_F(tcpStoreClientAsyncTest, OperationTimeoutAndRecovery) {
        scopedTcpStoreClient scoped(
            "127.0.0.1", server_.port(), default_connect_timeout, short_timeout);
        auto &client = scoped.client();

        ASSERT_FALSE(syncSet(client, "timeout_key", "timeout_val").error);
        const auto initial = syncGet(client, "timeout_key");
        ASSERT_FALSE(initial.error);
        ASSERT_TRUE(initial.value.has_value());

        server_.setDelay(slow_server_delay);
        const auto timed_out = syncGet(client, "timeout_key");
        EXPECT_TRUE(static_cast<bool>(timed_out.error));
        EXPECT_FALSE(timed_out.value.has_value());

        server_.setDelay(std::chrono::milliseconds(0));
        server_.dropConnections();

        getResult recovered;
        const auto deadline = std::chrono::steady_clock::now() + test_deadline;
        while (std::chrono::steady_clock::now() < deadline) {
            recovered = syncGet(client, "timeout_key");
            if (!recovered.error && recovered.value.has_value()) {
                break;
            }
        }

        EXPECT_FALSE(recovered.error) << recovered.error.message();
        ASSERT_TRUE(recovered.value.has_value());
        EXPECT_EQ(*recovered.value, "timeout_val");
    }

    TEST_F(tcpStoreClientAsyncTest, ConnectHandshakeTimeoutAndRecovery) {
        env_.addVar("NIXL_TCPSTORE_RECONNECT_INTERVAL_MS", "25");
        server_.setDelay(slow_server_delay);

        scopedTcpStoreClient scoped("127.0.0.1", server_.port(), short_timeout, short_timeout);
        auto &client = scoped.client();
        client.connect();

        // First handshake times out during PING and triggers a second connection attempt.
        ASSERT_TRUE(waitUntil([this]() { return server_.acceptedConnectionCount() >= 2U; }));

        server_.setDelay(std::chrono::milliseconds(0));
        server_.dropConnections();

        setResult set_res;
        const auto deadline = std::chrono::steady_clock::now() + test_deadline;
        while (std::chrono::steady_clock::now() < deadline) {
            set_res = syncSet(client, "after_handshake_timeout", "ok");
            if (!set_res.error) {
                break;
            }
        }
        EXPECT_FALSE(set_res.error) << set_res.error.message();

        const auto get_res = syncGet(client, "after_handshake_timeout");
        EXPECT_FALSE(get_res.error);
        ASSERT_TRUE(get_res.value.has_value());
        EXPECT_EQ(*get_res.value, "ok");
    }

    TEST_F(tcpStoreClientAsyncTest, MalformedGetOversizedFrameAndRecovery) {
        scopedTcpStoreClient scoped(
            "127.0.0.1", server_.port(), default_connect_timeout, default_op_timeout);
        auto &client = scoped.client();

        ASSERT_FALSE(syncSet(client, "malformed_get_key", "safe_value").error);
        ASSERT_TRUE(syncGet(client, "malformed_get_key").value.has_value());

        server_.setInjectMalformedResponse(true);
        const auto bad_get = syncGet(client, "malformed_get_key");
        EXPECT_EQ(bad_get.error, asio::error::message_size);
        EXPECT_FALSE(bad_get.value.has_value());

        server_.setInjectMalformedResponse(false);

        getResult recovered;
        const auto deadline = std::chrono::steady_clock::now() + test_deadline;
        while (std::chrono::steady_clock::now() < deadline) {
            recovered = syncGet(client, "malformed_get_key");
            if (!recovered.error && recovered.value.has_value()) {
                break;
            }
        }
        EXPECT_FALSE(recovered.error) << recovered.error.message();
        ASSERT_TRUE(recovered.value.has_value());
        EXPECT_EQ(*recovered.value, "safe_value");
        EXPECT_GE(server_.acceptedConnectionCount(), 2U);
    }

    TEST_F(tcpStoreClientAsyncTest, MalformedDeleteTruncatedFrameAndRecovery) {
        scopedTcpStoreClient scoped(
            "127.0.0.1", server_.port(), default_connect_timeout, default_op_timeout);
        auto &client = scoped.client();

        ASSERT_FALSE(syncSet(client, "malformed_del_key", "to_delete").error);
        ASSERT_TRUE(syncGet(client, "malformed_del_key").value.has_value());

        server_.setInjectMalformedResponse(true);
        const auto bad_del = syncDelete(client, "malformed_del_key");
        EXPECT_TRUE(static_cast<bool>(bad_del.error));
        EXPECT_FALSE(bad_del.deleted);

        server_.setInjectMalformedResponse(false);

        deleteResult recovered;
        const auto deadline = std::chrono::steady_clock::now() + test_deadline;
        while (std::chrono::steady_clock::now() < deadline) {
            recovered = syncDelete(client, "malformed_del_key");
            if (!recovered.error) {
                break;
            }
        }
        EXPECT_FALSE(recovered.error) << recovered.error.message();
        EXPECT_TRUE(recovered.deleted);
    }

    TEST_F(tcpStoreClientAsyncTest, MalformedPingNonceRejectsHandshakeUntilFixed) {
        env_.addVar("NIXL_TCPSTORE_RECONNECT_INTERVAL_MS", "25");
        server_.setInjectMalformedResponse(true);

        scopedTcpStoreClient scoped(
            "127.0.0.1", server_.port(), default_connect_timeout, default_op_timeout);
        auto &client = scoped.client();

        auto pending_promise = std::make_shared<std::promise<getResult>>();
        auto pending_future = pending_promise->get_future();
        client.get("nonce_test_key",
                   [pending_promise](asio::error_code ec, std::optional<std::string> val) {
                       pending_promise->set_value(
                           getResult{ec, std::move(val), std::this_thread::get_id()});
                   });

        // Inverted PING nonce forces handshake retry without completing the queued get.
        ASSERT_TRUE(waitUntil([this]() { return server_.acceptedConnectionCount() >= 2U; }));
        EXPECT_EQ(pending_future.wait_for(std::chrono::milliseconds(0)),
                  std::future_status::timeout);

        server_.setInjectMalformedResponse(false);

        ASSERT_EQ(pending_future.wait_for(test_deadline), std::future_status::ready);
        const auto res = pending_future.get();
        EXPECT_FALSE(res.error) << res.error.message();
        EXPECT_FALSE(res.value.has_value());
    }

    TEST_F(tcpStoreClientAsyncTest, RequestsAfterCloseFailSynchronouslyWithShutDown) {
        scopedTcpStoreClient scoped(
            "127.0.0.1", server_.port(), default_connect_timeout, default_op_timeout);
        auto &client = scoped.client();

        ASSERT_FALSE(syncSet(client, "before_close", "v").error);
        client.close();
        scoped.io().flush();

        const auto caller_tid = std::this_thread::get_id();

        const auto set_res = syncSet(client, "after_close", "v");
        EXPECT_EQ(set_res.error, asio::error::shut_down);
        EXPECT_EQ(set_res.callbackThread, caller_tid);

        const auto get_res = syncGet(client, "before_close");
        EXPECT_EQ(get_res.error, asio::error::shut_down);
        EXPECT_FALSE(get_res.value.has_value());
        EXPECT_EQ(get_res.callbackThread, caller_tid);

        const auto del_res = syncDelete(client, "before_close");
        EXPECT_EQ(del_res.error, asio::error::shut_down);
        EXPECT_FALSE(del_res.deleted);
        EXPECT_EQ(del_res.callbackThread, caller_tid);
    }

    TEST_F(tcpStoreClientAsyncTest, ConcurrentMultiThreadedOperations) {
        constexpr std::size_t num_threads = 4;
        constexpr std::size_t ops_per_thread = 15;

        scopedTcpStoreClient scoped(
            "127.0.0.1", server_.port(), default_connect_timeout, default_op_timeout);
        auto &client = scoped.client();
        client.connect();

        std::latch start_gate(static_cast<std::ptrdiff_t>(num_threads));
        std::vector<std::jthread> workers;
        workers.reserve(num_threads);

        for (std::size_t t = 0; t < num_threads; ++t) {
            workers.emplace_back([&, t]() {
                start_gate.arrive_and_wait();
                for (std::size_t i = 0; i < ops_per_thread; ++i) {
                    const std::string key = "mt_" + std::to_string(t) + "_" + std::to_string(i);
                    const std::string val =
                        "payload_" + std::to_string(t) + '\0' + std::to_string(i);

                    const auto set_res = syncSet(client, key, val);
                    EXPECT_FALSE(set_res.error) << set_res.error.message();

                    const auto get_res = syncGet(client, key);
                    EXPECT_FALSE(get_res.error) << get_res.error.message();
                    ASSERT_TRUE(get_res.value.has_value());
                    EXPECT_EQ(*get_res.value, val);

                    const auto del_res = syncDelete(client, key);
                    EXPECT_FALSE(del_res.error) << del_res.error.message();
                    EXPECT_TRUE(del_res.deleted);
                }
            });
        }
    }

    // -------------------------------------------------------------------------
    // 2. nixlTcpStoreMetadataBackend unit tests against FakeTcpStoreServer
    // -------------------------------------------------------------------------

    class tcpStoreMetadataBackendTest : public testing::Test {
    protected:
        void
        SetUp() override {
            env_.unsetVar("NIXL_ETCD_ENDPOINTS");
            env_.addVar("NIXL_TCPSTORE_ENDPOINT", server_.endpoint());
            env_.addVar("NIXL_TCPSTORE_TIMEOUT_MS", "3000");
            env_.addVar("NIXL_TCPSTORE_OP_TIMEOUT_MS", "1000");
            env_.addVar("NIXL_TCPSTORE_RECONNECT_INTERVAL_MS", "50");

            config_.workerDelay = std::chrono::microseconds(10000); // 10ms retry interval
        }

        ScopedEnv env_;
        mocks::FakeTcpStoreServer server_;
        nixlMDConfig config_;
    };

    TEST_F(tcpStoreMetadataBackendTest, EndpointValidationRejectsMalformedValues) {
        fakeMetadataContext ctx("endpoint_validator");
        ioThreadRunner io;

        {
            ScopedEnv missing_env;
            missing_env.unsetVar("NIXL_TCPSTORE_ENDPOINT");
            EXPECT_THROW((void)nixlTcpStoreMetadataBackend(ctx, config_, io.context()),
                         std::runtime_error);
        }

        const std::vector<std::string> bad_endpoints = {
            "",
            "127.0.0.1",
            ":8080",
            "127.0.0.1:",
            "127.0.0.1:0",
            "127.0.0.1:65536",
            "127.0.0.1:80abc",
            "127.0.0.1:-1",
        };

        for (const auto &bad : bad_endpoints) {
            ScopedEnv bad_env;
            bad_env.addVar("NIXL_TCPSTORE_ENDPOINT", bad);
            EXPECT_THROW((void)nixlTcpStoreMetadataBackend(ctx, config_, io.context()),
                         std::runtime_error)
                << "Expected throw for malformed endpoint: '" << bad << "'";
        }
    }

    TEST_F(tcpStoreMetadataBackendTest, SendLocalAndFetchRemoteRoundTrip) {
        const std::string binary_md("\x00\x02blob\x00\xff", 8);
        scopedTcpStoreBackend peer_a("agent_a", config_, binary_md);
        scopedTcpStoreBackend peer_b("agent_b", config_);

        EXPECT_EQ(peer_a.backend().name(), "TCPStore");
        EXPECT_TRUE(peer_a.backend().usesThread());

        peer_a.backend().start();
        peer_b.backend().start();

        ASSERT_EQ(peer_a.backend().sendLocal(nullptr), NIXL_SUCCESS);
        ASSERT_EQ(peer_b.backend().fetchRemote("agent_a", nullptr), NIXL_SUCCESS);

        ASSERT_TRUE(peer_b.ctx().waitForLoaded("agent_a"));
        const auto payloads = peer_b.ctx().loadedPayloads("agent_a");
        ASSERT_EQ(payloads.size(), 1U);
        EXPECT_EQ(payloads[0], binary_md);
    }

    TEST_F(tcpStoreMetadataBackendTest, FetchRemoteBeforePublishConvergesViaRetry) {
        scopedTcpStoreBackend peer_a("delayed_publisher", config_, "late_payload");
        scopedTcpStoreBackend peer_b("early_fetcher", config_);

        peer_a.backend().start();
        peer_b.backend().start();

        // Issue fetch twice before publish to exercise pending-key dedup and retry timer.
        ASSERT_EQ(peer_b.backend().fetchRemote("delayed_publisher", nullptr), NIXL_SUCCESS);
        ASSERT_EQ(peer_b.backend().fetchRemote("delayed_publisher", nullptr), NIXL_SUCCESS);
        peer_b.io().flush();
        EXPECT_EQ(peer_b.ctx().loadedCount("delayed_publisher"), 0U);

        ASSERT_EQ(peer_a.backend().sendLocal(nullptr), NIXL_SUCCESS);

        ASSERT_TRUE(peer_b.ctx().waitForLoaded("delayed_publisher"));
        const auto payloads = peer_b.ctx().loadedPayloads("delayed_publisher");
        ASSERT_EQ(payloads.size(), 1U);
        EXPECT_EQ(payloads[0], "late_payload");
    }

    TEST_F(tcpStoreMetadataBackendTest, FetchRemoteExpiresWhenKeyNeverPublished) {
        env_.addVar("NIXL_TCPSTORE_TIMEOUT_MS", "80");

        scopedTcpStoreBackend peer("expiry_fetcher", config_);
        peer.backend().start();

        LogMessageCounter give_up_counter("gave up waiting for key");
        ASSERT_EQ(peer.backend().fetchRemote("ghost_agent", nullptr), NIXL_SUCCESS);

        EXPECT_TRUE(waitUntil([&give_up_counter]() { return give_up_counter.count() >= 1U; }));
        EXPECT_EQ(peer.ctx().loadedCount("ghost_agent"), 0U);
    }

    TEST_F(tcpStoreMetadataBackendTest, SendLocalPartialRequiresLabelAndIsolatesLabels) {
        scopedTcpStoreBackend peer_a("labeled_sender", config_, "base");
        scopedTcpStoreBackend peer_b("labeled_receiver", config_);

        peer_a.backend().start();
        peer_b.backend().start();

        nixl_reg_dlist_t descs(DRAM_SEG);
        descs.addDesc(nixlBlobDesc(0x1000, 64, 0, ""));

        // Partial send without extra_params or with empty metadataLabel fails synchronously.
        EXPECT_EQ(peer_a.backend().sendLocalPartial(descs, nullptr), NIXL_ERR_INVALID_PARAM);
        nixl_opt_args_t empty_label;
        EXPECT_EQ(peer_a.backend().sendLocalPartial(descs, &empty_label), NIXL_ERR_INVALID_PARAM);

        nixl_opt_args_t dram_label;
        dram_label.metadataLabel = "dram_pool";
        nixl_opt_args_t gpu_label;
        gpu_label.metadataLabel = "gpu_pool";

        ASSERT_EQ(peer_a.backend().sendLocal(nullptr), NIXL_SUCCESS);
        ASSERT_EQ(peer_a.backend().sendLocalPartial(descs, &dram_label), NIXL_SUCCESS);
        ASSERT_EQ(peer_a.backend().sendLocalPartial(descs, &gpu_label), NIXL_SUCCESS);

        ASSERT_EQ(peer_b.backend().fetchRemote("labeled_sender", &gpu_label), NIXL_SUCCESS);
        ASSERT_TRUE(peer_b.ctx().waitForLoaded("labeled_sender", 1U));
        EXPECT_EQ(peer_b.ctx().loadedPayloads("labeled_sender").back(), "partial:gpu_pool:1:base");

        ASSERT_EQ(peer_b.backend().fetchRemote("labeled_sender", &dram_label), NIXL_SUCCESS);
        ASSERT_TRUE(peer_b.ctx().waitForLoaded("labeled_sender", 2U));
        EXPECT_EQ(peer_b.ctx().loadedPayloads("labeled_sender").back(), "partial:dram_pool:1:base");

        ASSERT_EQ(peer_b.backend().fetchRemote("labeled_sender", nullptr), NIXL_SUCCESS);
        ASSERT_TRUE(peer_b.ctx().waitForLoaded("labeled_sender", 3U));
        EXPECT_EQ(peer_b.ctx().loadedPayloads("labeled_sender").back(), "base");
    }

    TEST_F(tcpStoreMetadataBackendTest, InvalidateLocalRemovesDefaultAndLabeledKeys) {
        scopedTcpStoreBackend peer_a("inv_sender", config_, "ephemeral_md");
        peer_a.backend().start();

        // Invalidating before publishing anything succeeds cleanly.
        EXPECT_EQ(peer_a.backend().invalidateLocal(nullptr), NIXL_SUCCESS);

        nixl_reg_dlist_t descs(DRAM_SEG);
        descs.addDesc(nixlBlobDesc(0x2000, 128, 0, ""));
        nixl_opt_args_t labeled;
        labeled.metadataLabel = "shard_0";

        ASSERT_EQ(peer_a.backend().sendLocal(nullptr), NIXL_SUCCESS);
        ASSERT_EQ(peer_a.backend().sendLocalPartial(descs, &labeled), NIXL_SUCCESS);
        ASSERT_EQ(peer_a.backend().invalidateLocal(nullptr), NIXL_SUCCESS);

        // stop() waits for the queued write/invalidate tasks to drain before closing.
        peer_a.stop();

        scopedTcpStoreClient probe(
            "127.0.0.1", server_.port(), default_connect_timeout, default_op_timeout);

        const auto default_key = tcpstoreKey(default_metadata_label, "inv_sender");
        const auto labeled_key = tcpstoreKey("shard_0", "inv_sender");

        const auto res_default = syncGet(probe.client(), default_key);
        EXPECT_FALSE(res_default.error);
        EXPECT_FALSE(res_default.value.has_value());

        const auto res_labeled = syncGet(probe.client(), labeled_key);
        EXPECT_FALSE(res_labeled.error);
        EXPECT_FALSE(res_labeled.value.has_value());
    }

    TEST_F(tcpStoreMetadataBackendTest, ContextSerializationErrorsPropagateSynchronously) {
        scopedTcpStoreBackend peer("err_sender", config_);

        peer.ctx().setGetLocalStatus(NIXL_ERR_BACKEND);
        EXPECT_EQ(peer.backend().sendLocal(nullptr), NIXL_ERR_BACKEND);

        peer.ctx().setGetLocalPartialStatus(NIXL_ERR_NOT_FOUND);
        nixl_reg_dlist_t descs(DRAM_SEG);
        nixl_opt_args_t labeled;
        labeled.metadataLabel = "lbl";
        EXPECT_EQ(peer.backend().sendLocalPartial(descs, &labeled), NIXL_ERR_NOT_FOUND);
    }

    TEST_F(tcpStoreMetadataBackendTest, MismatchedEmbeddedAgentNameTriggersInvalidation) {
        scopedTcpStoreBackend peer_a("honest_key_name", config_, "spoofed_payload");
        peer_a.ctx().setEmbeddedAgentName("impostor_agent");
        scopedTcpStoreBackend peer_b("victim_agent", config_);

        peer_a.backend().start();
        peer_b.backend().start();

        ASSERT_EQ(peer_a.backend().sendLocal(nullptr), NIXL_SUCCESS);
        ASSERT_EQ(peer_b.backend().fetchRemote("honest_key_name", nullptr), NIXL_SUCCESS);

        ASSERT_TRUE(peer_b.ctx().waitForInvalidated("impostor_agent"));
        EXPECT_EQ(peer_b.ctx().loadedCount("impostor_agent"), 0U);
        EXPECT_EQ(peer_b.ctx().loadedCount("honest_key_name"), 0U);
    }

    TEST_F(tcpStoreMetadataBackendTest, BackendRecoversAfterServerDrop) {
        scopedTcpStoreBackend peer_a("reconnect_sender", config_, "v1");
        scopedTcpStoreBackend peer_b("reconnect_receiver", config_);

        peer_a.backend().start();
        peer_b.backend().start();

        ASSERT_EQ(peer_a.backend().sendLocal(nullptr), NIXL_SUCCESS);
        ASSERT_EQ(peer_b.backend().fetchRemote("reconnect_sender", nullptr), NIXL_SUCCESS);
        ASSERT_TRUE(peer_b.ctx().waitForLoaded("reconnect_sender", 1U));
        EXPECT_EQ(peer_b.ctx().loadedPayloads("reconnect_sender").back(), "v1");

        const auto conns_before = server_.acceptedConnectionCount();
        server_.dropConnections();

        peer_a.ctx().setLocalPayload("v2");
        ASSERT_EQ(peer_a.backend().sendLocal(nullptr), NIXL_SUCCESS);

        // Wait until the new value is published after reconnect, then fetch it.
        {
            scopedTcpStoreClient probe(
                "127.0.0.1", server_.port(), default_connect_timeout, default_op_timeout);
            const auto expected_blob = encodeFakeBlob("reconnect_sender", "v2");
            const auto key = tcpstoreKey(default_metadata_label, "reconnect_sender");
            const auto deadline = std::chrono::steady_clock::now() + test_deadline;
            auto next_publish = std::chrono::steady_clock::now() + std::chrono::milliseconds(25);
            bool published_v2 = false;
            while (std::chrono::steady_clock::now() < deadline) {
                const auto res = syncGet(probe.client(), key);
                if (!res.error && res.value.has_value() && *res.value == expected_blob) {
                    published_v2 = true;
                    break;
                }
                if (std::chrono::steady_clock::now() >= next_publish) {
                    ASSERT_EQ(peer_a.backend().sendLocal(nullptr), NIXL_SUCCESS);
                    next_publish = std::chrono::steady_clock::now() + std::chrono::milliseconds(25);
                }
            }
            ASSERT_TRUE(published_v2);
        }

        ASSERT_EQ(peer_b.backend().fetchRemote("reconnect_sender", nullptr), NIXL_SUCCESS);
        ASSERT_TRUE(peer_b.ctx().waitForLoaded("reconnect_sender", 2U));
        EXPECT_EQ(peer_b.ctx().loadedPayloads("reconnect_sender").back(), "v2");
        EXPECT_GT(server_.acceptedConnectionCount(), conns_before);
    }

    TEST_F(tcpStoreMetadataBackendTest, MDManagerRoutesThroughTcpStoreEndToEnd) {
        fakeMetadataContext ctx_a("mgr_sender", "mgr_payload");
        fakeMetadataContext ctx_b("mgr_receiver");

        nixlMDManager mgr_a(ctx_a, config_);
        nixlMDManager mgr_b(ctx_b, config_);

        EXPECT_EQ(mgr_a.backendName(), "TCPStore");
        EXPECT_EQ(mgr_b.backendName(), "TCPStore");
        EXPECT_TRUE(mgr_a.usesThread());

        mgr_a.start();
        mgr_b.start();

        ASSERT_EQ(mgr_a.sendLocalMD(nullptr), NIXL_SUCCESS);
        ASSERT_EQ(mgr_b.fetchRemoteMD("mgr_sender", nullptr), NIXL_SUCCESS);

        ASSERT_TRUE(ctx_b.waitForLoaded("mgr_sender", 1U));
        EXPECT_EQ(ctx_b.loadedPayloads("mgr_sender").back(), "mgr_payload");

        ASSERT_EQ(mgr_a.invalidateLocalMD(nullptr), NIXL_SUCCESS);

        mgr_a.stop();
        mgr_b.stop();
    }

} // namespace cpu_suite
} // namespace gtest
