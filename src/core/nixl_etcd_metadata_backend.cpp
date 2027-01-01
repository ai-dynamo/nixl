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
#if HAVE_ETCD

#include "nixl_etcd_metadata_backend.h"

#include "nixl_metadata_context.h"
#include "nixl_types.h"
#include "common/configuration.h"
#include "common/nixl_log.h"

#include <etcd/SyncClient.hpp>
#include <etcd/Watcher.hpp>

#include <chrono>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace {
constexpr char default_namespace[] = "/nixl/agents/";
constexpr auto sync_op_timeout = std::chrono::seconds(2);
} // namespace

// Hand-rolled etcd client (connection + watchers). Moved from the former
// nixl_listener.cpp, with processInvalidatedAgents now driving the cache through
// nixlMetadataContext instead of a nixlAgent pointer. Nested in the backend so
// this implementation type has no linkage of its own to collide with.
class nixlEtcdMetadataBackend::etcdClient {
private:
    using rev_t = int64_t;

    struct agentState {
        rev_t defaultLabelRev_ = 0;
        std::unordered_map<std::string, rev_t> labelRevs_{};
        std::unique_ptr<etcd::Watcher> watcher_{nullptr};
    };

    struct retryState {
        std::unique_ptr<asio::steady_timer> timer_;
        std::unique_ptr<etcd::Watcher> watcher_;
        rev_t watch_index_ = 0;
    };

private:
    nixlEtcdMetadataBackend &backend_;
    std::unique_ptr<etcd::SyncClient> etcd_;
    const std::string namespacePrefix_;
    const std::string agentName_;
    std::unordered_map<std::string, agentState> agentStates_;
    std::unordered_map<std::string, retryState> retryStates_;
    std::mutex retryStatesMutex_;
    std::chrono::microseconds watchTimeout_;
    bool agentPrefixStored_ = false;

    [[nodiscard]] std::string
    makeKey(const std::string &agent_name, const std::string &metadata_type) const {
        return namespacePrefix_ + "/" + agent_name + "/" + metadata_type;
    }

    // Announce this agent by writing its prefix key. Deferred to the first
    // publish so construction does no I/O and a store that is briefly
    // unreachable does not fail agent construction.
    nixl_status_t
    ensureAgentPrefix() {
        if (agentPrefixStored_) {
            return NIXL_SUCCESS;
        }
        const etcd::Response response = etcd_->put(makeKey(agentName_, ""), "");
        if (!response.is_ok()) {
            NIXL_ERROR << "Failed to store agent " << agentName_
                       << " prefix key in etcd: " << response.error_message();
            return NIXL_ERR_BACKEND;
        }
        agentPrefixStored_ = true;
        return NIXL_SUCCESS;
    }

public:
    // Builds the client object (no connection is established here; the gRPC
    // channel connects on first use). Throws only when the endpoint list itself
    // is unusable.
    etcdClient(nixlEtcdMetadataBackend &backend,
               std::string my_agent_name,
               std::chrono::microseconds timeout)
        : backend_(backend),
          namespacePrefix_(nixl::config::getValueDefaulted<std::string>("NIXL_ETCD_NAMESPACE",
                                                                        default_namespace)),
          agentName_(std::move(my_agent_name)),
          watchTimeout_(timeout) {
        const auto etcd_endpoints = nixl::config::getNonEmptyString("NIXL_ETCD_ENDPOINTS");
        etcd_ = std::make_unique<etcd::SyncClient>(etcd_endpoints);
        etcd_->set_grpc_timeout(sync_op_timeout);
        NIXL_DEBUG << "Created etcd client to endpoints: " << etcd_endpoints;
        NIXL_DEBUG << "Using etcd namespace for agents: " << namespacePrefix_;
    }

    void
    stop() {
        std::unordered_map<std::string, retryState> pending_retries;
        {
            std::lock_guard<std::mutex> lock(retryStatesMutex_);
            pending_retries = std::move(retryStates_);
        }
        for (const auto &[_, retry_state] : pending_retries) {
            if (retry_state.timer_) {
                retry_state.timer_->cancel();
            }
            if (retry_state.watcher_) {
                retry_state.watcher_->Cancel();
            }
        }
    }

    // First store round-trip, run once at start-up: it both announces this agent
    // and reports an unreachable endpoint at bring-up instead of at the first
    // publish. Later publishes find the prefix already stored and skip it.
    nixl_status_t
    announceAgent() {
        try {
            return ensureAgentPrefix();
        }
        catch (const std::exception &e) {
            NIXL_ERROR << "Failed to announce agent " << agentName_ << " in etcd: " << e.what();
            return NIXL_ERR_BACKEND;
        }
    }

    nixl_status_t
    storeMetadataInEtcd(const std::string &agent_name,
                        const std::string &metadata_type,
                        const nixl_blob_t &metadata) {
        try {
            if (const nixl_status_t ret = ensureAgentPrefix(); ret != NIXL_SUCCESS) {
                return ret;
            }
            const std::string metadata_key = makeKey(agent_name, metadata_type);
            const etcd::Response response = etcd_->put(metadata_key, metadata);
            if (response.is_ok()) {
                NIXL_DEBUG << "Successfully stored " << metadata_type
                           << " in etcd with key: " << metadata_key << " (rev "
                           << response.value().modified_index() << ")";
                return NIXL_SUCCESS;
            }
            NIXL_ERROR << "Failed to store " << metadata_type
                       << " in etcd: " << response.error_message();
            return NIXL_ERR_BACKEND;
        }
        catch (const std::exception &e) {
            NIXL_ERROR << "Error sending " << metadata_type << " to etcd: " << e.what();
            return NIXL_ERR_BACKEND;
        }
    }

    nixl_status_t
    removeMetadataFromEtcd(const std::string &agent_name) {
        // Nothing published means nothing to remove, and rmdir on a prefix with
        // no keys is a client-side error rather than a no-op, so invalidating
        // twice (an explicit call, then teardown) would report a failure.
        if (agent_name == agentName_ && !agentPrefixStored_) {
            return NIXL_SUCCESS;
        }
        try {
            const std::string agent_prefix = makeKey(agent_name, "");
            const etcd::Response response = etcd_->rmdir(agent_prefix, true);
            if (agent_name == agentName_) {
                // Our own prefix key went with it, so a later publish re-announces.
                agentPrefixStored_ = false;
            }
            if (response.is_ok()) {
                NIXL_DEBUG << "Successfully removed " << response.values().size()
                           << " etcd keys for agent: " << agent_name;
                return NIXL_SUCCESS;
            }
            NIXL_ERROR << "Failed to remove etcd keys for agent: " << agent_name << " : "
                       << response.error_message();
            return NIXL_ERR_BACKEND;
        }
        catch (const std::exception &e) {
            NIXL_ERROR << "Exception removing etcd keys for agent: " << agent_name << " : "
                       << e.what();
            return NIXL_ERR_BACKEND;
        }
    }

    nixl_status_t
    fetchMetadataFromEtcd(const std::string &agent_name,
                          const std::string &metadata_type,
                          nixl_blob_t &metadata,
                          rev_t &revision,
                          rev_t &watch_index) {
        const std::string metadata_key = makeKey(agent_name, metadata_type);
        try {
            const etcd::Response response = etcd_->get(metadata_key);
            watch_index = response.index();
            if (response.is_ok()) {
                metadata = response.value().as_string();
                if (metadata.empty()) {
                    // A present-but-empty value is never a valid MD blob (e.g. the
                    // agent-prefix anchor, or a key observed mid-write). Treat as
                    // not-found so the caller watches/retries instead of handing an
                    // empty blob to loadRemoteMD.
                    NIXL_INFO << "Fetched empty value for key: " << metadata_key
                              << "; treating as not found";
                    return NIXL_ERR_NOT_FOUND;
                }
                NIXL_DEBUG << "Successfully fetched key: " << metadata_key << " (rev "
                           << response.value().modified_index() << ")";
                revision = response.value().modified_index();
                return NIXL_SUCCESS;
            }
            NIXL_INFO << "Failed to fetch key: " << metadata_key
                      << " from etcd: " << response.error_message();
            return NIXL_ERR_NOT_FOUND;
        }
        catch (const std::exception &e) {
            NIXL_ERROR << "Error fetching key: " << metadata_key << " from etcd: " << e.what();
            return NIXL_ERR_UNKNOWN;
        }
    }

    void
    waitForMetadataFromEtcd(const std::string &remote_agent,
                            const std::string &metadata_label,
                            rev_t watch_index) {
        const std::string metadata_key = makeKey(remote_agent, metadata_label);
        NIXL_DEBUG << "Metadata not found, setting up watch for: " << metadata_key;

        try {
            std::lock_guard<std::mutex> lock(retryStatesMutex_);
            if (retryStates_.contains(metadata_key)) {
                NIXL_DEBUG << "Metadata already being fetched, skipping watch for: "
                           << metadata_key;
                return;
            }

            retryState retry_state;
            retry_state.watch_index_ = watch_index;
            retry_state.timer_ = std::make_unique<asio::steady_timer>(backend_.ioContext_);
            retry_state.timer_->expires_after(watchTimeout_);
            retry_state.timer_->async_wait(
                [this, remote_agent, metadata_key, watch_index](const asio::error_code &error) {
                    if (!error) {
                        std::unique_ptr<etcd::Watcher> watcher;
                        {
                            std::lock_guard<std::mutex> lock(retryStatesMutex_);
                            auto itor = retryStates_.find(metadata_key);
                            if (itor != retryStates_.end() &&
                                itor->second.watch_index_ == watch_index) {
                                NIXL_ERROR << "Watch timed out for key: " << metadata_key;
                                NIXL_ERROR << "Failed to fetch metadata from etcd for agent: "
                                           << remote_agent;
                                watcher = std::move(itor->second.watcher_);
                                retryStates_.erase(itor);
                            }
                        }
                        if (watcher) {
                            watcher->Cancel();
                            watcher.reset();
                        }
                    }
                });

            auto watcher_callback = [this, remote_agent, metadata_label, metadata_key, watch_index](
                                        etcd::Response response) -> void {
                bool ok = true;
                if (!response.is_ok()) {
                    NIXL_ERROR << "Watch failed for key: " << metadata_key << " : "
                               << response.error_message();
                    ok = false;
                } else if (response.action() == "delete") {
                    NIXL_ERROR << "Watch response: metadata key deleted: " << metadata_key;
                    ok = false;
                } else if (response.value().as_string().empty()) {
                    NIXL_INFO << "Watch response: metadata key is empty: " << metadata_key
                              << "; continuing to wait for new value";
                    return;
                }

                std::unique_ptr<etcd::Watcher> watcher;
                {
                    std::lock_guard<std::mutex> lock(retryStatesMutex_);
                    auto itor = retryStates_.find(metadata_key);
                    if (itor != retryStates_.end() && itor->second.watch_index_ == watch_index) {
                        watcher = std::move(itor->second.watcher_);
                        itor->second.timer_->cancel();
                        retryStates_.erase(itor);
                    }
                }
                if (!watcher) {
                    NIXL_DEBUG << "Ignoring subsequent watch event for key: " << metadata_key;
                    return;
                }

                if (!ok) {
                    NIXL_ERROR << "Failed to fetch metadata from etcd for agent: " << remote_agent;
                    if (watcher) {
                        asio::post(backend_.ioContext_, [watcher = std::move(watcher)]() mutable {
                            watcher->Cancel();
                            watcher.reset();
                        });
                    }
                    return;
                }

                nixl_blob_t remote_metadata = response.value().as_string();
                rev_t revision = response.value().modified_index();
                rev_t response_index = response.index();
                NIXL_DEBUG << "Watch response: metadata key fetched: " << metadata_key;

                asio::post(backend_.ioContext_,
                           [this,
                            watcher = std::move(watcher),
                            remote_agent,
                            metadata_label,
                            remote_metadata,
                            revision,
                            response_index]() mutable {
                               if (watcher) {
                                   watcher->Cancel();
                                   watcher.reset();
                               }
                               processFetchResult(remote_agent,
                                                  metadata_label,
                                                  remote_metadata,
                                                  revision,
                                                  response_index);
                           });
            };

            retry_state.watcher_ = std::make_unique<etcd::Watcher>(
                *etcd_, metadata_key, watch_index, std::move(watcher_callback));

            retryStates_.emplace(metadata_key, std::move(retry_state));
        }
        catch (const std::exception &e) {
            NIXL_ERROR << "Error watching etcd for key: " << metadata_key << " : " << e.what();
        }
    }

    void
    fetchOrWaitForMetadataFromEtcd(const std::string &remote_agent,
                                   const std::string &metadata_label) {
        nixl_blob_t remote_metadata;
        rev_t revision = 0;
        rev_t watch_index = 0;
        nixl_status_t ret = fetchMetadataFromEtcd(
            remote_agent, metadata_label, remote_metadata, revision, watch_index);
        if (ret == NIXL_SUCCESS) {
            processFetchResult(
                remote_agent, metadata_label, remote_metadata, revision, watch_index);
        } else {
            waitForMetadataFromEtcd(remote_agent, metadata_label, watch_index);
        }
    }

    void
    processFetchResult(const std::string &remote_agent,
                       const std::string &metadata_label,
                       const nixl_blob_t &remote_metadata,
                       rev_t revision,
                       rev_t watch_index) {
        try {
            auto itor = agentStates_.find(remote_agent);
            if (itor == agentStates_.end()) {
                itor = agentStates_.emplace(remote_agent, agentState()).first;
            }
            auto &agent_state = itor->second;

            // Intentionally allowing a fetch at the same revision to be loaded.
            // This is an attempt to guard against the following scenario:
            // 1. Fetch peer A at revision 100.
            // 2. invalidateRemoteMD(A) is called by the application. This removes
            //    A's metadata from the agent, but this client still holds A's
            //    agent state which says that the latest revision is 100.
            // 3. A new fetch of peer A at revision 100 is received. The current
            //    code will allow the metadata to be loaded again.
            // This scenario is considered as a bad practice, but it is allowed for now.
            bool new_state = revision >= agent_state.defaultLabelRev_;
            if (new_state && metadata_label != default_metadata_label &&
                agent_state.labelRevs_.contains(metadata_label)) {
                new_state = revision >= agent_state.labelRevs_.at(metadata_label);
            }

            if (new_state) {
                std::string loaded_name;
                const nixl_status_t ret = backend_.ctx_.loadRemoteMD(remote_metadata, loaded_name);
                if (ret != NIXL_SUCCESS) {
                    NIXL_ERROR << "Failed to load remote metadata for agent: " << remote_agent
                               << ": " << ret;
                    return;
                }
                if (loaded_name != remote_agent) {
                    NIXL_ERROR << "Metadata mismatch for agent: " << remote_agent
                               << " from md: " << loaded_name;
                    return;
                }

                NIXL_DEBUG << "Successfully loaded metadata for agent: " << remote_agent;
                if (metadata_label == default_metadata_label) {
                    agent_state.defaultLabelRev_ = revision;
                } else {
                    agent_state.labelRevs_[metadata_label] = revision;
                }
            }

            setupAgentWatcher(remote_agent, watch_index, agent_state);
        }
        catch (const std::exception &e) {
            NIXL_ERROR << "Error processing fetch result for agent: " << remote_agent << " : "
                       << e.what();
        }
    }

    void
    setupAgentWatcher(const std::string &agent_name, rev_t revision, agentState &agent_state) {
        try {
            if (agent_state.watcher_) {
                // Expected: fetchRemote re-arms after every successful fetch, and
                // this is what keeps watchers from stacking up per fetch. The
                // existing watcher is kept and this fetch's revision is unused: it
                // started at an earlier revision, so it already covers this one
                // (unless its stream failed, which is logged and not recovered).
                // The revision is only used when no watcher exists, i.e. on the
                // first fetch or after an invalidation erased the watcher.
                NIXL_DEBUG << "Watcher already registered for agent: " << agent_name;
                return;
            }
            // DELETE events are enqueued to be processed in the I/O thread (can't be
            // done inside the Watcher callback).
            const auto process_response = [this, agent_name](etcd::Response response) -> void {
                if (!response.is_ok() || response.compact_revision() > 0) {
                    // Not queued for invalidation: erasing a watcher whose stream
                    // failed can block in ~Watcher.
                    NIXL_ERROR << "Watcher failed to watch agent " << agent_name
                               << " from etcd: " << response.error_message();
                    return;
                }
                NIXL_DEBUG << "Watcher received " << response.events().size()
                           << " events from etcd";
                // A replay from the fetch revision can batch several events.
                rev_t max_delete_rev = 0;
                for (const auto &event : response.events()) {
                    if (event.event_type() == etcd::Event::EventType::DELETE_) {
                        const rev_t rev = event.kv().modified_index();
                        NIXL_DEBUG << "Watcher DELETE: " << event.kv().key() << " (rev " << rev
                                   << ")";
                        if (rev > max_delete_rev) {
                            max_delete_rev = rev;
                        }
                    } else {
                        NIXL_ERROR << "Watcher for " << event.kv().key()
                                   << " received unexpected event from etcd: "
                                   << static_cast<int>(event.event_type());
                    }
                }
                if (max_delete_rev > 0) {
                    asio::post(backend_.ioContext_, [this, agent_name, max_delete_rev]() {
                        invalidateAgent(agent_name, max_delete_rev);
                    });
                }
            };
            const std::string agent_prefix = makeKey(agent_name, "");
            // Start right after the revision the metadata was read at, so a DELETE
            // issued before the watch is registered on the server is replayed.
            agent_state.watcher_ = (revision > 0) ?
                std::make_unique<etcd::Watcher>(
                    *etcd_, agent_prefix, revision + 1, process_response) :
                std::make_unique<etcd::Watcher>(*etcd_, agent_prefix, process_response);
        }
        catch (const std::exception &e) {
            NIXL_ERROR << "Error setting up watcher for agent: " << agent_name << " : " << e.what();
        }
    }

    void
    invalidateAgent(const std::string &agent_name, rev_t rev) {
        try {
            auto itor = agentStates_.find(agent_name);
            if (itor == agentStates_.end()) {
                NIXL_INFO << "Agent not found for invalidation: " << agent_name;
                return;
            }
            auto &agent_state = itor->second;
            rev_t max_rev = agent_state.defaultLabelRev_;
            for (const auto &[_, rev] : agent_state.labelRevs_) {
                if (rev > max_rev) {
                    max_rev = rev;
                }
            }

            if (rev > max_rev) {
                NIXL_DEBUG << "Invalidating agent: " << agent_name << " (rev " << rev << ")";
                agentStates_.erase(agent_name);
                const nixl_status_t ret = backend_.ctx_.invalidateRemoteMD(agent_name);
                if (ret != NIXL_SUCCESS) {
                    NIXL_ERROR << "Failed to invalidate remote metadata for agent: " << agent_name
                               << ": " << ret;
                } else {
                    NIXL_DEBUG << "Successfully invalidated remote metadata for agent: "
                               << agent_name;
                }
            } else {
                NIXL_DEBUG << "Stale invalidation for agent: " << agent_name << " (rev " << rev
                           << "). Latest rev is " << max_rev;
            }
        }
        catch (const std::exception &e) {
            NIXL_ERROR << "Error invalidating agent: " << agent_name << " : " << e.what();
        }
    }
};

nixlEtcdMetadataBackend::nixlEtcdMetadataBackend(nixlMetadataContext &ctx,
                                                 const nixlMDConfig &config,
                                                 asio::io_context &io_context)
    : ctx_(ctx),
      client_(std::make_unique<etcdClient>(*this, ctx.agentName(), config.etcdWatchTimeout)),
      ioContext_(io_context) {}

nixlEtcdMetadataBackend::~nixlEtcdMetadataBackend() = default;

std::string_view
nixlEtcdMetadataBackend::name() const {
    return "ETCD";
}

void
nixlEtcdMetadataBackend::start() {
    // Announcing here rather than in the constructor keeps network I/O off agent
    // construction; queueing it rather than waiting for the first publish still
    // surfaces an unreachable store at bring-up.
    asio::post(ioContext_, [this] { (void)client_->announceAgent(); });
}

void
nixlEtcdMetadataBackend::stop() {
    client_->stop();
}

nixl_status_t
nixlEtcdMetadataBackend::sendLocal(const nixl_opt_args_t * /*extra_params*/) {
    nixl_blob_t blob;
    const nixl_status_t ret = ctx_.getLocalMD(blob);
    if (ret < 0) {
        return ret;
    }
    const std::string agent = ctx_.agentName();
    asio::post(ioContext_, [this, agent, blob = std::move(blob)]() {
        (void)client_->storeMetadataInEtcd(agent, default_metadata_label, blob);
    });
    return NIXL_SUCCESS;
}

nixl_status_t
nixlEtcdMetadataBackend::sendLocalPartial(const nixl_reg_dlist_t &descs,
                                          const nixl_opt_args_t *extra_params) {
    if (!extra_params || extra_params->metadataLabel.empty()) {
        NIXL_ERROR_FUNC << "metadata label is required for etcd send of local partial metadata";
        return NIXL_ERR_INVALID_PARAM;
    }
    nixl_blob_t blob;
    const nixl_status_t ret = ctx_.getLocalPartialMD(descs, blob, extra_params);
    if (ret < 0) {
        return ret;
    }
    const std::string agent = ctx_.agentName();
    const std::string label = extra_params->metadataLabel;
    asio::post(ioContext_, [this, agent, label, blob = std::move(blob)]() {
        (void)client_->storeMetadataInEtcd(agent, label, blob);
    });
    return NIXL_SUCCESS;
}

nixl_status_t
nixlEtcdMetadataBackend::fetchRemote(const std::string &remote_name,
                                     const nixl_opt_args_t *extra_params) {
    const std::string label = (extra_params && !extra_params->metadataLabel.empty()) ?
        extra_params->metadataLabel :
        default_metadata_label;
    asio::post(ioContext_, [this, remote_name, label]() {
        client_->fetchOrWaitForMetadataFromEtcd(remote_name, label);
    });
    return NIXL_SUCCESS;
}

nixl_status_t
nixlEtcdMetadataBackend::invalidateLocal(const nixl_opt_args_t * /*extra_params*/) {
    const std::string agent = ctx_.agentName();
    asio::post(ioContext_, [this, agent]() { (void)client_->removeMetadataFromEtcd(agent); });
    return NIXL_SUCCESS;
}

#endif // HAVE_ETCD
