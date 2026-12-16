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

#include <link.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <latch>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "common.h"
#include "mocks/gmock_engine.h"
#include "nixl.h"
#include "plugin_manager.h"

namespace gtest {
namespace cpu_suite {

    namespace {

        constexpr const char *mock_backend_b_name = "MOCK_BACKEND_B";
        constexpr const char *mock_backend_no_notif_name = "MOCK_BACKEND_NO_NOTIF";
        constexpr size_t notif_sync_threads = 4;
        constexpr size_t notif_sync_iterations = 25;
        constexpr size_t test_buf_len = 256;
        constexpr size_t large_payload_bytes = 64 * 1024;

        using niceMockEngine = testing::NiceMock<mocks::GMockBackendEngine>;

        bool
        ensureSecondaryMockBackendsRegistered() {
            static std::once_flag init_flag;
            static bool registered = false;

            std::call_once(init_flag, []() {
                auto &pm = nixlPluginManager::getInstance();
                if (!pm.loadBackendPlugin(GetMockBackendName())) {
                    return;
                }

                std::string mock_so_path;
                dl_iterate_phdr(
                    [](struct dl_phdr_info *info, size_t, void *data) -> int {
                        if (info->dlpi_name == nullptr) {
                            return 0;
                        }
                        const std::string_view name(info->dlpi_name);
                        if (name.find("libplugin_MOCK_BACKEND.so") != std::string_view::npos) {
                            *static_cast<std::string *>(data) = std::string(name);
                            return 1;
                        }
                        return 0;
                    },
                    &mock_so_path);

                if (mock_so_path.empty()) {
                    return;
                }

                std::error_code ec;
                const auto canonical_path = std::filesystem::canonical(mock_so_path, ec);
                const std::string plugin_path = ec ? mock_so_path : canonical_path.string();

                const auto list_path = std::filesystem::temp_directory_path(ec) /
                    ("nixl_notif_mock_plugins_" + std::to_string(getpid()) + ".list");
                if (ec) {
                    return;
                }

                {
                    std::ofstream out(list_path);
                    if (!out.is_open()) {
                        return;
                    }
                    out << mock_backend_b_name << "=" << plugin_path << '\n';
                    out << mock_backend_no_notif_name << "=" << plugin_path << '\n';
                    if (!out) {
                        std::filesystem::remove(list_path, ec);
                        return;
                    }
                }

                pm.discoverPluginsFromList(list_path.string());
                std::filesystem::remove(list_path, ec);
                registered = true;
            });

            return registered;
        }

        class memBuffer {
        public:
            explicit memBuffer(size_t len = test_buf_len, uint64_t dev_id = 0)
                : buf_(len, 0),
                  desc_(reinterpret_cast<uintptr_t>(buf_.data()), buf_.size(), dev_id) {}

            memBuffer(const memBuffer &) = delete;
            memBuffer &
            operator=(const memBuffer &) = delete;
            memBuffer(memBuffer &&) noexcept = default;
            memBuffer &
            operator=(memBuffer &&) noexcept = default;

            [[nodiscard]] const nixlBlobDesc &
            desc() const noexcept {
                return desc_;
            }

        private:
            std::vector<char> buf_;
            nixlBlobDesc desc_;
        };

        class multiBackendAgent {
        public:
            multiBackendAgent(const std::string &name, const nixlAgentConfig &cfg = {})
                : name_(name),
                  agent_(std::make_unique<nixlAgent>(name, cfg)) {}

            ~multiBackendAgent() {
                // Release nixlAgent before engines_ because agent teardown invokes
                // backend cleanup (deregisterMem / unloadMD).
                agent_.reset();
            }

            multiBackendAgent(const multiBackendAgent &) = delete;
            multiBackendAgent &
            operator=(const multiBackendAgent &) = delete;

            [[nodiscard]] nixlAgent &
            agent() noexcept {
                return *agent_;
            }

            [[nodiscard]] const std::string &
            name() const noexcept {
                return name_;
            }

            [[nodiscard]] nixl_status_t
            addBackend(const std::string &backend_type,
                       nixlBackendH *&backend_out,
                       niceMockEngine *&engine_out,
                       const std::function<void(niceMockEngine &)> &configure = {}) {
                auto engine = std::make_unique<niceMockEngine>();
                if (configure) {
                    configure(*engine);
                }

                nixl_b_params_t params;
                engine->SetToParams(params);

                backend_out = nullptr;
                const nixl_status_t status =
                    agent_->createBackend(backend_type, params, backend_out);
                engine_out = engine.get();
                engines_.push_back(std::move(engine));
                return status;
            }

        private:
            std::string name_;
            std::vector<std::unique_ptr<niceMockEngine>> engines_;
            std::unique_ptr<nixlAgent> agent_;
        };

        nixl_reg_dlist_t
        makeRegDlist(const memBuffer &buf) {
            nixl_reg_dlist_t dlist(DRAM_SEG);
            dlist.addDesc(buf.desc());
            return dlist;
        }

        nixl_xfer_dlist_t
        makeXferDlist(const memBuffer &buf) {
            nixl_xfer_dlist_t dlist(DRAM_SEG);
            dlist.addDesc(buf.desc());
            return dlist;
        }

        nixl_opt_args_t
        makeBackendsOptArgs(std::initializer_list<nixlBackendH *> backends) {
            nixl_opt_args_t args;
            args.backends.assign(backends.begin(), backends.end());
            return args;
        }

        void
        loadPeerMD(nixlAgent &local_agent, nixlAgent &peer_agent, std::string &peer_name_out) {
            nixl_blob_t peer_md;
            ASSERT_EQ(peer_agent.getLocalMD(peer_md), NIXL_SUCCESS);
            ASSERT_FALSE(peer_md.empty());
            ASSERT_EQ(local_agent.loadRemoteMD(peer_md, peer_name_out), NIXL_SUCCESS);
        }

        std::string
        makeLargeBinaryPayload() {
            std::string payload(large_payload_bytes, '\0');
            for (size_t i = 0; i < payload.size(); ++i) {
                payload[i] = static_cast<char>((i * 131U + 17U) & 0xffU);
            }
            payload.front() = '\0';
            payload[payload.size() / 2] = '\0';
            payload.back() = '\0';
            return payload;
        }

        std::string
        syncModeParamName(const testing::TestParamInfo<nixl_thread_sync_t> &info) {
            switch (info.param) {
            case nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT:
                return "Strict";
            case nixl_thread_sync_t::NIXL_THREAD_SYNC_RW:
                return "RW";
            case nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE:
                return "None";
            }
            return "Unknown";
        }

    } // namespace

    class notificationsMockTest : public testing::Test {
    protected:
        void
        SetUp() override {
            env_.unsetVar("NIXL_ETCD_ENDPOINTS");
            env_.unsetVar("NIXL_TCPSTORE_ENDPOINT");
            env_.unsetVar("NIXL_TELEMETRY_ENABLE");
            env_.addVar("NIXL_TRACE_BACKENDS", "");

            ASSERT_TRUE(ensureSecondaryMockBackendsRegistered());
        }

        ScopedEnv env_;
    };

    // -------------------------------------------------------------------------
    // 1. genNotif & getNotifs backend filtering (opt_args.backends)
    // -------------------------------------------------------------------------

    TEST_F(notificationsMockTest, GenNotifDefaultVsExplicitBackendSelection) {
        using testing::_;
        using testing::Return;

        multiBackendAgent local("NotifLocalAgent");
        nixlBackendH *backend_a = nullptr;
        nixlBackendH *backend_b = nullptr;
        niceMockEngine *engine_a = nullptr;
        niceMockEngine *engine_b = nullptr;
        ASSERT_EQ(local.addBackend(GetMockBackendName(), backend_a, engine_a), NIXL_SUCCESS);
        ASSERT_EQ(local.addBackend(mock_backend_b_name, backend_b, engine_b), NIXL_SUCCESS);

        // Remote peer supporting both Backend A and Backend B.
        multiBackendAgent peer_ab("NotifPeerAB");
        nixlBackendH *peer_ab_a = nullptr;
        nixlBackendH *peer_ab_b = nullptr;
        niceMockEngine *peer_ab_eng_a = nullptr;
        niceMockEngine *peer_ab_eng_b = nullptr;
        ASSERT_EQ(peer_ab.addBackend(GetMockBackendName(), peer_ab_a, peer_ab_eng_a), NIXL_SUCCESS);
        ASSERT_EQ(peer_ab.addBackend(mock_backend_b_name, peer_ab_b, peer_ab_eng_b), NIXL_SUCCESS);

        std::string peer_ab_name;
        loadPeerMD(local.agent(), peer_ab.agent(), peer_ab_name);
        ASSERT_EQ(peer_ab_name, peer_ab.name());

        // Remote peer supporting only Backend B.
        multiBackendAgent peer_b_only("NotifPeerBOnly");
        nixlBackendH *peer_b_h = nullptr;
        niceMockEngine *peer_b_eng = nullptr;
        ASSERT_EQ(peer_b_only.addBackend(mock_backend_b_name, peer_b_h, peer_b_eng), NIXL_SUCCESS);

        std::string peer_b_only_name;
        loadPeerMD(local.agent(), peer_b_only.agent(), peer_b_only_name);
        ASSERT_EQ(peer_b_only_name, peer_b_only.name());

        // Default selection picks the first created remote backend (Backend A) when both match.
        {
            EXPECT_CALL(*engine_a, genNotif(peer_ab_name, "default-msg"))
                .WillOnce(Return(NIXL_SUCCESS));
            EXPECT_CALL(*engine_b, genNotif(_, _)).Times(0);
            EXPECT_EQ(local.agent().genNotif(peer_ab_name, "default-msg"), NIXL_SUCCESS);
            testing::Mock::VerifyAndClearExpectations(engine_a);
            testing::Mock::VerifyAndClearExpectations(engine_b);
        }

        // Empty opt_args.backends behaves identically to nullptr (default selection).
        {
            const nixl_opt_args_t empty_args;
            EXPECT_CALL(*engine_a, genNotif(peer_ab_name, "empty-opt"))
                .WillOnce(Return(NIXL_SUCCESS));
            EXPECT_CALL(*engine_b, genNotif(_, _)).Times(0);
            EXPECT_EQ(local.agent().genNotif(peer_ab_name, "empty-opt", &empty_args), NIXL_SUCCESS);
            testing::Mock::VerifyAndClearExpectations(engine_a);
            testing::Mock::VerifyAndClearExpectations(engine_b);
        }

        // Explicit opt_args.backends routes exclusively to Backend B.
        {
            const auto args_b = makeBackendsOptArgs({backend_b});
            EXPECT_CALL(*engine_a, genNotif(_, _)).Times(0);
            EXPECT_CALL(*engine_b, genNotif(peer_ab_name, "explicit-b"))
                .WillOnce(Return(NIXL_SUCCESS));
            EXPECT_EQ(local.agent().genNotif(peer_ab_name, "explicit-b", &args_b), NIXL_SUCCESS);
            testing::Mock::VerifyAndClearExpectations(engine_a);
            testing::Mock::VerifyAndClearExpectations(engine_b);
        }

        // Explicit opt_args.backends routes exclusively to Backend A.
        {
            const auto args_a = makeBackendsOptArgs({backend_a});
            EXPECT_CALL(*engine_a, genNotif(peer_ab_name, "explicit-a"))
                .WillOnce(Return(NIXL_SUCCESS));
            EXPECT_CALL(*engine_b, genNotif(_, _)).Times(0);
            EXPECT_EQ(local.agent().genNotif(peer_ab_name, "explicit-a", &args_a), NIXL_SUCCESS);
            testing::Mock::VerifyAndClearExpectations(engine_a);
            testing::Mock::VerifyAndClearExpectations(engine_b);
        }

        // Default selection falls through to Backend B when the peer only shares Backend B.
        {
            EXPECT_CALL(*engine_a, genNotif(_, _)).Times(0);
            EXPECT_CALL(*engine_b, genNotif(peer_b_only_name, "fallback-b"))
                .WillOnce(Return(NIXL_SUCCESS));
            EXPECT_EQ(local.agent().genNotif(peer_b_only_name, "fallback-b"), NIXL_SUCCESS);
            testing::Mock::VerifyAndClearExpectations(engine_a);
            testing::Mock::VerifyAndClearExpectations(engine_b);
        }

        // Intra-agent genNotif honors explicit backend selection as well as default selection.
        {
            const auto args_b = makeBackendsOptArgs({backend_b});
            EXPECT_CALL(*engine_a, genNotif(_, _)).Times(0);
            EXPECT_CALL(*engine_b, genNotif(local.name(), "self-b")).WillOnce(Return(NIXL_SUCCESS));
            EXPECT_EQ(local.agent().genNotif(local.name(), "self-b", &args_b), NIXL_SUCCESS);
            testing::Mock::VerifyAndClearExpectations(engine_a);
            testing::Mock::VerifyAndClearExpectations(engine_b);
        }
    }

    TEST_F(notificationsMockTest, GetNotifsFilteredByBackendVsUnfiltered) {
        using testing::_;

        multiBackendAgent receiver("GetNotifsFilterReceiver");
        nixlBackendH *backend_a = nullptr;
        nixlBackendH *backend_b = nullptr;
        niceMockEngine *engine_a = nullptr;
        niceMockEngine *engine_b = nullptr;
        ASSERT_EQ(receiver.addBackend(GetMockBackendName(), backend_a, engine_a), NIXL_SUCCESS);
        ASSERT_EQ(receiver.addBackend(mock_backend_b_name, backend_b, engine_b), NIXL_SUCCESS);

        // Filter to Backend A only: Backend B must not be queried.
        {
            EXPECT_CALL(*engine_a, getNotifs(_)).WillOnce([](notif_list_t &list) {
                list.emplace_back("PeerA", "msg-from-a");
                return NIXL_SUCCESS;
            });
            EXPECT_CALL(*engine_b, getNotifs(_)).Times(0);

            nixl_notifs_t notif_map;
            const auto args_a = makeBackendsOptArgs({backend_a});
            EXPECT_EQ(receiver.agent().getNotifs(notif_map, &args_a), NIXL_SUCCESS);
            ASSERT_EQ(notif_map.size(), 1U);
            EXPECT_EQ(notif_map["PeerA"], (std::vector<nixl_blob_t>{"msg-from-a"}));
            testing::Mock::VerifyAndClearExpectations(engine_a);
            testing::Mock::VerifyAndClearExpectations(engine_b);
        }

        // Filter to Backend B only: Backend A must not be queried.
        {
            EXPECT_CALL(*engine_a, getNotifs(_)).Times(0);
            EXPECT_CALL(*engine_b, getNotifs(_)).WillOnce([](notif_list_t &list) {
                list.emplace_back("PeerB", "msg-from-b");
                return NIXL_SUCCESS;
            });

            nixl_notifs_t notif_map;
            const auto args_b = makeBackendsOptArgs({backend_b});
            EXPECT_EQ(receiver.agent().getNotifs(notif_map, &args_b), NIXL_SUCCESS);
            ASSERT_EQ(notif_map.size(), 1U);
            EXPECT_EQ(notif_map["PeerB"], (std::vector<nixl_blob_t>{"msg-from-b"}));
            testing::Mock::VerifyAndClearExpectations(engine_a);
            testing::Mock::VerifyAndClearExpectations(engine_b);
        }

        // Unfiltered call queries all notification-capable backends.
        {
            EXPECT_CALL(*engine_a, getNotifs(_)).WillOnce([](notif_list_t &list) {
                list.emplace_back("PeerA", "all-a");
                return NIXL_SUCCESS;
            });
            EXPECT_CALL(*engine_b, getNotifs(_)).WillOnce([](notif_list_t &list) {
                list.emplace_back("PeerB", "all-b");
                return NIXL_SUCCESS;
            });

            nixl_notifs_t notif_map;
            EXPECT_EQ(receiver.agent().getNotifs(notif_map), NIXL_SUCCESS);
            ASSERT_EQ(notif_map.size(), 2U);
            EXPECT_EQ(notif_map["PeerA"], (std::vector<nixl_blob_t>{"all-a"}));
            EXPECT_EQ(notif_map["PeerB"], (std::vector<nixl_blob_t>{"all-b"}));
        }
    }

    TEST_F(notificationsMockTest, GenNotifErrorPaths) {
        using testing::_;
        using testing::Return;

        multiBackendAgent local("GenNotifErrLocal");
        nixlBackendH *backend_a = nullptr;
        nixlBackendH *no_notif_backend = nullptr;
        niceMockEngine *engine_a = nullptr;
        niceMockEngine *no_notif_engine = nullptr;

        ASSERT_EQ(local.addBackend(GetMockBackendName(), backend_a, engine_a), NIXL_SUCCESS);
        ASSERT_EQ(local.addBackend(mock_backend_no_notif_name,
                                   no_notif_backend,
                                   no_notif_engine,
                                   [](niceMockEngine &eng) {
                                       ON_CALL(eng, supportsRemote()).WillByDefault(Return(false));
                                       ON_CALL(eng, supportsLocal()).WillByDefault(Return(true));
                                       ON_CALL(eng, capabilities())
                                           .WillByDefault(Return(nixl_backend_capability_t::NONE));
                                   }),
                  NIXL_SUCCESS);

        multiBackendAgent peer("GenNotifErrPeer");
        nixlBackendH *peer_a = nullptr;
        niceMockEngine *peer_eng_a = nullptr;
        ASSERT_EQ(peer.addBackend(GetMockBackendName(), peer_a, peer_eng_a), NIXL_SUCCESS);

        std::string peer_name;
        loadPeerMD(local.agent(), peer.agent(), peer_name);
        ASSERT_EQ(peer_name, peer.name());

        // Separate agent owns MOCK_BACKEND_B, which is NOT owned by local.
        multiBackendAgent foreign_agent("ForeignBackendOwner");
        nixlBackendH *foreign_backend_b = nullptr;
        niceMockEngine *foreign_engine_b = nullptr;
        ASSERT_EQ(
            foreign_agent.addBackend(mock_backend_b_name, foreign_backend_b, foreign_engine_b),
            NIXL_SUCCESS);

        // 1. Unknown remote agent returns NIXL_ERR_NOT_FOUND without calling backend genNotif.
        {
            EXPECT_CALL(*engine_a, genNotif(_, _)).Times(0);
            EXPECT_EQ(local.agent().genNotif("UnknownRemotePeer", "payload"), NIXL_ERR_NOT_FOUND);
            testing::Mock::VerifyAndClearExpectations(engine_a);
        }

        // 2. Backend without supportsNotif() is rejected with NIXL_ERR_BACKEND.
        {
            EXPECT_CALL(*no_notif_engine, genNotif(_, _)).Times(0);
            const auto no_notif_args = makeBackendsOptArgs({no_notif_backend});
            EXPECT_EQ(local.agent().genNotif(peer_name, "payload", &no_notif_args),
                      NIXL_ERR_BACKEND);
            testing::Mock::VerifyAndClearExpectations(no_notif_engine);
        }

        // 3. Unowned backend handle (type not shared with remote peer on local agent) fails cleanly
        //    with NIXL_ERR_NOT_FOUND and never invokes the foreign engine.
        {
            EXPECT_CALL(*foreign_engine_b, genNotif(_, _)).Times(0);
            const auto foreign_args = makeBackendsOptArgs({foreign_backend_b});
            EXPECT_EQ(local.agent().genNotif(peer_name, "payload", &foreign_args),
                      NIXL_ERR_NOT_FOUND);
            testing::Mock::VerifyAndClearExpectations(foreign_engine_b);
        }

        // 4. Owned backend that the remote peer does not support returns NIXL_ERR_NOT_FOUND.
        {
            nixlBackendH *local_backend_b = nullptr;
            niceMockEngine *local_engine_b = nullptr;
            ASSERT_EQ(local.addBackend(mock_backend_b_name, local_backend_b, local_engine_b),
                      NIXL_SUCCESS);

            EXPECT_CALL(*local_engine_b, genNotif(_, _)).Times(0);
            const auto args_b = makeBackendsOptArgs({local_backend_b});
            EXPECT_EQ(local.agent().genNotif(peer_name, "payload", &args_b), NIXL_ERR_NOT_FOUND);
            testing::Mock::VerifyAndClearExpectations(local_engine_b);
        }

        // 5. Backend genNotif returning errors propagates the exact error code.
        {
            EXPECT_CALL(*engine_a, genNotif(peer_name, "fail-backend"))
                .WillOnce(Return(NIXL_ERR_BACKEND));
            EXPECT_EQ(local.agent().genNotif(peer_name, "fail-backend"), NIXL_ERR_BACKEND);

            EXPECT_CALL(*engine_a, genNotif(peer_name, "fail-disconnect"))
                .WillOnce(Return(NIXL_ERR_REMOTE_DISCONNECT));
            EXPECT_EQ(local.agent().genNotif(peer_name, "fail-disconnect"),
                      NIXL_ERR_REMOTE_DISCONNECT);
        }

        // 6. Intra-agent genNotif fails with NIXL_ERR_NOT_FOUND when no backend supportsLocal().
        {
            multiBackendAgent remote_only("RemoteOnlyNotifAgent");
            nixlBackendH *remote_only_h = nullptr;
            niceMockEngine *remote_only_eng = nullptr;
            ASSERT_EQ(remote_only.addBackend(
                          GetMockBackendName(),
                          remote_only_h,
                          remote_only_eng,
                          [](niceMockEngine &eng) {
                              ON_CALL(eng, supportsRemote()).WillByDefault(Return(true));
                              ON_CALL(eng, supportsLocal()).WillByDefault(Return(false));
                          }),
                      NIXL_SUCCESS);

            EXPECT_CALL(*remote_only_eng, genNotif(_, _)).Times(0);
            EXPECT_EQ(remote_only.agent().genNotif(remote_only.name(), "self-msg"),
                      NIXL_ERR_NOT_FOUND);
        }
    }

    // -------------------------------------------------------------------------
    // 2. Multi-backend notification merge & accumulation
    // -------------------------------------------------------------------------

    TEST_F(notificationsMockTest, GetNotifsMergesMultiBackendAndPreservesCallerMapEntries) {
        using testing::_;

        multiBackendAgent receiver("MergeReceiver");
        nixlBackendH *backend_a = nullptr;
        nixlBackendH *backend_b = nullptr;
        niceMockEngine *engine_a = nullptr;
        niceMockEngine *engine_b = nullptr;
        ASSERT_EQ(receiver.addBackend(GetMockBackendName(), backend_a, engine_a), NIXL_SUCCESS);
        ASSERT_EQ(receiver.addBackend(mock_backend_b_name, backend_b, engine_b), NIXL_SUCCESS);

        EXPECT_CALL(*engine_a, getNotifs(_)).WillOnce([](notif_list_t &list) {
            list.emplace_back("SharedPeer", "a-first");
            list.emplace_back("SharedPeer", "a-second");
            list.emplace_back("PeerOnlyA", "only-a");
            return NIXL_SUCCESS;
        });
        EXPECT_CALL(*engine_b, getNotifs(_)).WillOnce([](notif_list_t &list) {
            list.emplace_back("SharedPeer", "b-first");
            list.emplace_back("PeerOnlyB", "only-b");
            return NIXL_SUCCESS;
        });

        // Pre-populate caller map to verify nixlAgent::getNotifs preserves existing keys and
        // appends new messages rather than clearing or overwriting earlier entries.
        nixl_notifs_t notif_map;
        notif_map["SharedPeer"].push_back("pre-existing-shared");
        notif_map["UntouchedPeer"].push_back("pre-existing-untouched");

        EXPECT_EQ(receiver.agent().getNotifs(notif_map), NIXL_SUCCESS);
        ASSERT_EQ(notif_map.size(), 4U);
        EXPECT_EQ(notif_map["UntouchedPeer"], (std::vector<nixl_blob_t>{"pre-existing-untouched"}));
        EXPECT_EQ(
            notif_map["SharedPeer"],
            (std::vector<nixl_blob_t>{"pre-existing-shared", "a-first", "a-second", "b-first"}));
        EXPECT_EQ(notif_map["PeerOnlyA"], (std::vector<nixl_blob_t>{"only-a"}));
        EXPECT_EQ(notif_map["PeerOnlyB"], (std::vector<nixl_blob_t>{"only-b"}));
    }

    TEST_F(notificationsMockTest, GetNotifsReturnsSuccessWithEmptyMapWhenNoPendingNotifs) {
        using testing::_;
        using testing::Return;

        multiBackendAgent receiver("EmptyNotifReceiver");
        nixlBackendH *backend_a = nullptr;
        nixlBackendH *backend_b = nullptr;
        niceMockEngine *engine_a = nullptr;
        niceMockEngine *engine_b = nullptr;
        ASSERT_EQ(receiver.addBackend(GetMockBackendName(), backend_a, engine_a), NIXL_SUCCESS);
        ASSERT_EQ(receiver.addBackend(mock_backend_b_name, backend_b, engine_b), NIXL_SUCCESS);

        EXPECT_CALL(*engine_a, getNotifs(_)).WillOnce(Return(NIXL_SUCCESS));
        EXPECT_CALL(*engine_b, getNotifs(_)).WillOnce(Return(NIXL_SUCCESS));

        nixl_notifs_t notif_map;
        EXPECT_EQ(receiver.agent().getNotifs(notif_map), NIXL_SUCCESS);
        EXPECT_TRUE(notif_map.empty());

        EXPECT_CALL(*engine_a, getNotifs(_)).WillOnce(Return(NIXL_SUCCESS));
        EXPECT_CALL(*engine_b, getNotifs(_)).Times(0);
        const auto args_a = makeBackendsOptArgs({backend_a});
        EXPECT_EQ(receiver.agent().getNotifs(notif_map, &args_a), NIXL_SUCCESS);
        EXPECT_TRUE(notif_map.empty());
    }

    TEST_F(notificationsMockTest, GetNotifsBestEffortContinuesAfterOneBackendErrors) {
        using testing::_;
        using testing::Return;

        multiBackendAgent receiver("BestEffortReceiver");
        nixlBackendH *backend_a = nullptr;
        nixlBackendH *backend_b = nullptr;
        niceMockEngine *engine_a = nullptr;
        niceMockEngine *engine_b = nullptr;
        ASSERT_EQ(receiver.addBackend(GetMockBackendName(), backend_a, engine_a), NIXL_SUCCESS);
        ASSERT_EQ(receiver.addBackend(mock_backend_b_name, backend_b, engine_b), NIXL_SUCCESS);

        EXPECT_CALL(*engine_a, getNotifs(_)).WillOnce(Return(NIXL_ERR_BACKEND));
        EXPECT_CALL(*engine_b, getNotifs(_)).WillOnce([](notif_list_t &list) {
            list.emplace_back("PeerB", "delivered-despite-a-error");
            return NIXL_SUCCESS;
        });

        nixl_notifs_t notif_map;
        EXPECT_EQ(receiver.agent().getNotifs(notif_map), NIXL_ERR_BACKEND);
        ASSERT_EQ(notif_map.size(), 1U);
        EXPECT_EQ(notif_map["PeerB"], (std::vector<nixl_blob_t>{"delivered-despite-a-error"}));
    }

    // -------------------------------------------------------------------------
    // 3. Payload edge cases (empty, embedded NUL binary, 64 KiB)
    // -------------------------------------------------------------------------

    TEST_F(notificationsMockTest, PayloadEdgeCasesThroughGenNotifAndGetNotifs) {
        using testing::_;

        multiBackendAgent sender("PayloadGenSender");
        multiBackendAgent receiver("PayloadGenReceiver");
        nixlBackendH *sender_h = nullptr;
        nixlBackendH *receiver_h = nullptr;
        niceMockEngine *sender_eng = nullptr;
        niceMockEngine *receiver_eng = nullptr;
        ASSERT_EQ(sender.addBackend(GetMockBackendName(), sender_h, sender_eng), NIXL_SUCCESS);
        ASSERT_EQ(receiver.addBackend(GetMockBackendName(), receiver_h, receiver_eng),
                  NIXL_SUCCESS);

        std::string receiver_name;
        loadPeerMD(sender.agent(), receiver.agent(), receiver_name);
        ASSERT_EQ(receiver_name, receiver.name());

        notif_list_t delivered_queue;
        ON_CALL(*sender_eng, genNotif(_, _))
            .WillByDefault([&](const std::string &remote_agent, const std::string &msg) {
                EXPECT_EQ(remote_agent, receiver.name());
                delivered_queue.emplace_back(sender.name(), msg);
                return NIXL_SUCCESS;
            });
        ON_CALL(*receiver_eng, getNotifs(_)).WillByDefault([&](notif_list_t &list) {
            list.swap(delivered_queue);
            return NIXL_SUCCESS;
        });

        const std::vector<std::string> payloads = {
            std::string(""),
            std::string("a\0b\0c", 5),
            std::string("\x00\x01\xff\x00\xfe", 5),
            makeLargeBinaryPayload(),
        };

        for (const auto &payload : payloads) {
            ASSERT_EQ(sender.agent().genNotif(receiver_name, payload), NIXL_SUCCESS);

            nixl_notifs_t notif_map;
            ASSERT_EQ(receiver.agent().getNotifs(notif_map), NIXL_SUCCESS);
            ASSERT_EQ(notif_map.size(), 1U);
            ASSERT_EQ(notif_map[sender.name()].size(), 1U);
            EXPECT_EQ(notif_map[sender.name()][0].size(), payload.size());
            EXPECT_EQ(notif_map[sender.name()][0], payload);
        }
    }

    TEST_F(notificationsMockTest, PayloadEdgeCasesThroughPostXferReqAndGetNotifs) {
        using testing::_;

        memBuffer local_buf;
        memBuffer remote_buf;
        multiBackendAgent sender("PayloadXferSender");
        multiBackendAgent receiver("PayloadXferReceiver");
        nixlBackendH *sender_h = nullptr;
        nixlBackendH *receiver_h = nullptr;
        niceMockEngine *sender_eng = nullptr;
        niceMockEngine *receiver_eng = nullptr;
        ASSERT_EQ(sender.addBackend(GetMockBackendName(), sender_h, sender_eng), NIXL_SUCCESS);
        ASSERT_EQ(receiver.addBackend(GetMockBackendName(), receiver_h, receiver_eng),
                  NIXL_SUCCESS);

        const auto local_reg = makeRegDlist(local_buf);
        const auto remote_reg = makeRegDlist(remote_buf);
        const auto sender_reg_args = makeBackendsOptArgs({sender_h});
        const auto receiver_reg_args = makeBackendsOptArgs({receiver_h});
        ASSERT_EQ(sender.agent().registerMem(local_reg, &sender_reg_args), NIXL_SUCCESS);
        ASSERT_EQ(receiver.agent().registerMem(remote_reg, &receiver_reg_args), NIXL_SUCCESS);

        std::string receiver_name;
        loadPeerMD(sender.agent(), receiver.agent(), receiver_name);
        ASSERT_EQ(receiver_name, receiver.name());

        notif_list_t delivered_queue;
        ON_CALL(*sender_eng, postXfer(_, _, _, _, _, _))
            .WillByDefault([&](const nixl_xfer_op_t &,
                               const nixl_meta_dlist_t &,
                               const nixl_meta_dlist_t &,
                               const std::string &remote_agent,
                               nixlBackendReqH *&,
                               const nixl_opt_b_args_t *opt_args) {
                EXPECT_EQ(remote_agent, receiver.name());
                if ((opt_args != nullptr) && opt_args->hasNotif) {
                    delivered_queue.emplace_back(sender.name(), opt_args->notifMsg);
                }
                return NIXL_SUCCESS;
            });
        ON_CALL(*receiver_eng, getNotifs(_)).WillByDefault([&](notif_list_t &list) {
            list.swap(delivered_queue);
            return NIXL_SUCCESS;
        });

        const auto local_xfer = makeXferDlist(local_buf);
        const auto remote_xfer = makeXferDlist(remote_buf);
        nixlXferReqH *req = nullptr;
        ASSERT_EQ(sender.agent().createXferReq(
                      NIXL_WRITE, local_xfer, remote_xfer, receiver_name, req, &sender_reg_args),
                  NIXL_SUCCESS);
        ASSERT_NE(req, nullptr);

        const std::vector<std::string> payloads = {
            std::string(""),
            std::string("a\0b\0c", 5),
            makeLargeBinaryPayload(),
        };

        // Pass each payload via hasNotif/notifMsg on postXferReq -> getNotifs.
        for (const auto &payload : payloads) {
            nixl_opt_args_t post_args;
            post_args.hasNotif = true;
            post_args.notifMsg = payload;
            ASSERT_EQ(sender.agent().postXferReq(req, &post_args), NIXL_SUCCESS);

            nixl_notifs_t notif_map;
            ASSERT_EQ(receiver.agent().getNotifs(notif_map), NIXL_SUCCESS);
            ASSERT_EQ(notif_map.size(), 1U);
            ASSERT_EQ(notif_map[sender.name()].size(), 1U);
            EXPECT_EQ(notif_map[sender.name()][0].size(), payload.size());
            EXPECT_EQ(notif_map[sender.name()][0], payload);
        }

        // Verify std::optional notif on postXferReq overrides the previous request notification
        // and carries over on a subsequent postXferReq(req, nullptr).
        const std::string binary_override("x\0y\0z", 5);
        nixl_opt_args_t override_args;
        override_args.notif = binary_override;
        ASSERT_EQ(sender.agent().postXferReq(req, &override_args), NIXL_SUCCESS);
        ASSERT_EQ(sender.agent().postXferReq(req), NIXL_SUCCESS);

        nixl_notifs_t notif_map;
        ASSERT_EQ(receiver.agent().getNotifs(notif_map), NIXL_SUCCESS);
        ASSERT_EQ(notif_map[sender.name()].size(), 2U);
        EXPECT_EQ(notif_map[sender.name()][0], binary_override);
        EXPECT_EQ(notif_map[sender.name()][1], binary_override);

        EXPECT_EQ(sender.agent().releaseXferReq(req), NIXL_SUCCESS);
    }

    // -------------------------------------------------------------------------
    // 4. Missing NOTIF capability error path
    // -------------------------------------------------------------------------

    TEST_F(notificationsMockTest, MissingNotifCapabilityErrorPaths) {
        using testing::_;
        using testing::Return;

        // Remote-capable backend without NOTIF capability is rejected at createBackend().
        {
            multiBackendAgent bad_agent("RemoteWithoutNotifAgent");
            nixlBackendH *bad_h = nullptr;
            niceMockEngine *bad_eng = nullptr;
            const nixl_status_t ret =
                bad_agent.addBackend(GetMockBackendName(), bad_h, bad_eng, [](niceMockEngine &eng) {
                    ON_CALL(eng, supportsRemote()).WillByDefault(Return(true));
                    ON_CALL(eng, capabilities())
                        .WillByDefault(Return(nixl_backend_capability_t::NONE));
                });
            EXPECT_EQ(ret, NIXL_ERR_BACKEND);
            EXPECT_EQ(bad_h, nullptr);
        }

        // Local-only backend with supportsNotif() == false creates cleanly.
        memBuffer local_buf;
        multiBackendAgent local_only("NoNotifLocalAgent");
        nixlBackendH *no_notif_h = nullptr;
        niceMockEngine *no_notif_eng = nullptr;
        ASSERT_EQ(
            local_only.addBackend(mock_backend_no_notif_name,
                                  no_notif_h,
                                  no_notif_eng,
                                  [](niceMockEngine &eng) {
                                      ON_CALL(eng, supportsRemote()).WillByDefault(Return(false));
                                      ON_CALL(eng, supportsLocal()).WillByDefault(Return(true));
                                      ON_CALL(eng, capabilities())
                                          .WillByDefault(Return(nixl_backend_capability_t::NONE));
                                  }),
            NIXL_SUCCESS);
        ASSERT_NE(no_notif_h, nullptr);

        // genNotif and getNotifs both fail with NIXL_ERR_BACKEND and never invoke the engine.
        {
            EXPECT_CALL(*no_notif_eng, genNotif(_, _)).Times(0);
            EXPECT_CALL(*no_notif_eng, getNotifs(_)).Times(0);

            const auto explicit_no_notif = makeBackendsOptArgs({no_notif_h});
            nixl_notifs_t notif_map;
            EXPECT_EQ(local_only.agent().genNotif(local_only.name(), "msg"), NIXL_ERR_BACKEND);
            EXPECT_EQ(local_only.agent().genNotif(local_only.name(), "msg", &explicit_no_notif),
                      NIXL_ERR_BACKEND);
            EXPECT_EQ(local_only.agent().getNotifs(notif_map), NIXL_ERR_BACKEND);
            EXPECT_EQ(local_only.agent().getNotifs(notif_map, &explicit_no_notif),
                      NIXL_ERR_BACKEND);
            EXPECT_TRUE(notif_map.empty());
            testing::Mock::VerifyAndClearExpectations(no_notif_eng);
        }

        // Register local memory to test createXferReq / postXferReq with hasNotif = true.
        const auto reg_dlist = makeRegDlist(local_buf);
        const auto xfer_dlist = makeXferDlist(local_buf);
        const auto no_notif_args = makeBackendsOptArgs({no_notif_h});
        ASSERT_EQ(local_only.agent().registerMem(reg_dlist, &no_notif_args), NIXL_SUCCESS);

        // createXferReq with hasNotif = true (or notif set) fails with NIXL_ERR_BACKEND before
        // prepXfer is called.
        {
            EXPECT_CALL(*no_notif_eng, prepXfer(_, _, _, _, _, _)).Times(0);

            nixl_opt_args_t create_has_notif = no_notif_args;
            create_has_notif.hasNotif = true;
            create_has_notif.notifMsg = "unsupported";
            nixlXferReqH *bad_req = nullptr;
            EXPECT_EQ(local_only.agent().createXferReq(NIXL_WRITE,
                                                       xfer_dlist,
                                                       xfer_dlist,
                                                       local_only.name(),
                                                       bad_req,
                                                       &create_has_notif),
                      NIXL_ERR_BACKEND);
            EXPECT_EQ(bad_req, nullptr);

            nixl_opt_args_t create_opt_notif = no_notif_args;
            create_opt_notif.notif = "unsupported-opt";
            EXPECT_EQ(local_only.agent().createXferReq(NIXL_WRITE,
                                                       xfer_dlist,
                                                       xfer_dlist,
                                                       local_only.name(),
                                                       bad_req,
                                                       &create_opt_notif),
                      NIXL_ERR_BACKEND);
            EXPECT_EQ(bad_req, nullptr);
            testing::Mock::VerifyAndClearExpectations(no_notif_eng);
        }

        // createXferReq without notif succeeds, but postXferReq with hasNotif = true fails with
        // NIXL_ERR_BACKEND before postXfer is called; postXferReq without notif still succeeds.
        {
            nixlXferReqH *req = nullptr;
            ASSERT_EQ(
                local_only.agent().createXferReq(
                    NIXL_WRITE, xfer_dlist, xfer_dlist, local_only.name(), req, &no_notif_args),
                NIXL_SUCCESS);
            ASSERT_NE(req, nullptr);

            EXPECT_CALL(*no_notif_eng, postXfer(_, _, _, _, _, _)).Times(0);
            nixl_opt_args_t post_has_notif;
            post_has_notif.hasNotif = true;
            post_has_notif.notifMsg = "post-unsupported";
            EXPECT_EQ(local_only.agent().postXferReq(req, &post_has_notif), NIXL_ERR_BACKEND);

            nixl_opt_args_t post_opt_notif;
            post_opt_notif.notif = "post-unsupported-opt";
            EXPECT_EQ(local_only.agent().postXferReq(req, &post_opt_notif), NIXL_ERR_BACKEND);
            testing::Mock::VerifyAndClearExpectations(no_notif_eng);

            EXPECT_CALL(*no_notif_eng, postXfer(_, _, _, _, _, _)).WillOnce(Return(NIXL_SUCCESS));
            EXPECT_EQ(local_only.agent().postXferReq(req), NIXL_SUCCESS);
            EXPECT_EQ(local_only.agent().releaseXferReq(req), NIXL_SUCCESS);
        }

        // Adding a notif-capable backend alongside the non-notif backend: getNotifs skips the
        // non-notif backend without calling its getNotifs(), both unfiltered and when both handles
        // are passed in opt_args.backends.
        {
            nixlBackendH *notif_h = nullptr;
            niceMockEngine *notif_eng = nullptr;
            ASSERT_EQ(local_only.addBackend(GetMockBackendName(), notif_h, notif_eng),
                      NIXL_SUCCESS);

            EXPECT_CALL(*no_notif_eng, getNotifs(_)).Times(0);
            EXPECT_CALL(*notif_eng, getNotifs(_)).WillOnce([](notif_list_t &list) {
                list.emplace_back("PeerOk", "from-notif-only");
                return NIXL_SUCCESS;
            });

            nixl_notifs_t unfiltered_map;
            EXPECT_EQ(local_only.agent().getNotifs(unfiltered_map), NIXL_SUCCESS);
            EXPECT_EQ(unfiltered_map["PeerOk"], (std::vector<nixl_blob_t>{"from-notif-only"}));
            testing::Mock::VerifyAndClearExpectations(no_notif_eng);
            testing::Mock::VerifyAndClearExpectations(notif_eng);

            EXPECT_CALL(*no_notif_eng, getNotifs(_)).Times(0);
            EXPECT_CALL(*notif_eng, getNotifs(_)).WillOnce([](notif_list_t &list) {
                list.emplace_back("PeerOk", "from-mixed-filter");
                return NIXL_SUCCESS;
            });

            nixl_notifs_t mixed_map;
            const auto mixed_args = makeBackendsOptArgs({no_notif_h, notif_h});
            EXPECT_EQ(local_only.agent().getNotifs(mixed_map, &mixed_args), NIXL_SUCCESS);
            EXPECT_EQ(mixed_map["PeerOk"], (std::vector<nixl_blob_t>{"from-mixed-filter"}));
        }
    }

    // -------------------------------------------------------------------------
    // 5. Concurrent genNotif + getNotifs stress test (STRICT & RW)
    // -------------------------------------------------------------------------

    class notificationsThreadSyncTest : public testing::TestWithParam<nixl_thread_sync_t> {
    protected:
        void
        SetUp() override {
            env_.unsetVar("NIXL_ETCD_ENDPOINTS");
            env_.unsetVar("NIXL_TCPSTORE_ENDPOINT");
            env_.unsetVar("NIXL_TELEMETRY_ENABLE");
            env_.addVar("NIXL_TRACE_BACKENDS", "");

            nixlAgentConfig cfg;
            cfg.useProgThread = false;
            cfg.useListenThread = false;
            cfg.syncMode = GetParam();

            agentCtx_ = std::make_unique<multiBackendAgent>("NotifSyncAgent", cfg);
            ASSERT_EQ(agentCtx_->addBackend(GetMockBackendName(), backend_, engine_), NIXL_SUCCESS);
            ASSERT_NE(backend_, nullptr);
            ASSERT_NE(engine_, nullptr);

            multiBackendAgent peer("NotifSyncPeer");
            nixlBackendH *peer_h = nullptr;
            niceMockEngine *peer_eng = nullptr;
            ASSERT_EQ(peer.addBackend(GetMockBackendName(), peer_h, peer_eng), NIXL_SUCCESS);
            loadPeerMD(agentCtx_->agent(), peer.agent(), peerName_);
            ASSERT_EQ(peerName_, peer.name());
        }

        void
        TearDown() override {
            agentCtx_.reset();
        }

        ScopedEnv env_;
        std::mutex queueMutex_;
        notif_list_t pendingQueue_;
        std::unique_ptr<multiBackendAgent> agentCtx_;
        nixlBackendH *backend_ = nullptr;
        niceMockEngine *engine_ = nullptr;
        std::string peerName_;
    };

    TEST_P(notificationsThreadSyncTest, ConcurrentGenNotifAndGetNotifs) {
        using testing::_;

        // genNotif holds a shared lock under NIXL_THREAD_SYNC_RW, so concurrent genNotif calls
        // enter the mock engine simultaneously and must guard the test-side queue with a mutex.
        ON_CALL(*engine_, genNotif(_, _))
            .WillByDefault([this](const std::string &remote_agent, const std::string &msg) {
                const std::lock_guard lock(queueMutex_);
                pendingQueue_.emplace_back(remote_agent, msg);
                return NIXL_SUCCESS;
            });
        ON_CALL(*engine_, getNotifs(_)).WillByDefault([this](notif_list_t &list) {
            const std::lock_guard lock(queueMutex_);
            list.swap(pendingQueue_);
            return NIXL_SUCCESS;
        });

        const auto filtered_args = makeBackendsOptArgs({backend_});
        std::vector<std::vector<std::string>> per_thread_received(notif_sync_threads);
        std::latch start_gate(static_cast<std::ptrdiff_t>(notif_sync_threads));
        std::vector<std::thread> workers;
        workers.reserve(notif_sync_threads);

        for (size_t t = 0; t < notif_sync_threads; ++t) {
            workers.emplace_back([&, t]() {
                const nixl_opt_args_t *opt_args = ((t % 2) == 0) ? nullptr : &filtered_args;
                start_gate.arrive_and_wait();
                for (size_t i = 0; i < notif_sync_iterations; ++i) {
                    const std::string payload = "t" + std::to_string(t) + "_i" + std::to_string(i);
                    EXPECT_EQ(agentCtx_->agent().genNotif(peerName_, payload, opt_args),
                              NIXL_SUCCESS);

                    nixl_notifs_t batch;
                    EXPECT_EQ(agentCtx_->agent().getNotifs(batch, opt_args), NIXL_SUCCESS);
                    if (const auto it = batch.find(peerName_); it != batch.end()) {
                        per_thread_received[t].insert(
                            per_thread_received[t].end(), it->second.begin(), it->second.end());
                    }
                }
            });
        }

        for (auto &worker : workers) {
            worker.join();
        }

        nixl_notifs_t remaining;
        ASSERT_EQ(agentCtx_->agent().getNotifs(remaining), NIXL_SUCCESS);

        std::vector<std::string> all_received;
        for (const auto &bucket : per_thread_received) {
            all_received.insert(all_received.end(), bucket.begin(), bucket.end());
        }
        if (const auto it = remaining.find(peerName_); it != remaining.end()) {
            all_received.insert(all_received.end(), it->second.begin(), it->second.end());
        }

        constexpr size_t expected_total = notif_sync_threads * notif_sync_iterations;
        ASSERT_EQ(all_received.size(), expected_total);

        std::set<std::string> unique_received(all_received.begin(), all_received.end());
        EXPECT_EQ(unique_received.size(), expected_total);

        for (size_t t = 0; t < notif_sync_threads; ++t) {
            for (size_t i = 0; i < notif_sync_iterations; ++i) {
                const std::string expected = "t" + std::to_string(t) + "_i" + std::to_string(i);
                EXPECT_TRUE(unique_received.contains(expected)) << "Missing payload: " << expected;
            }
        }
    }

    INSTANTIATE_TEST_SUITE_P(SyncModes,
                             notificationsThreadSyncTest,
                             testing::Values(nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT,
                                             nixl_thread_sync_t::NIXL_THREAD_SYNC_RW),
                             syncModeParamName);

} // namespace cpu_suite
} // namespace gtest
