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

#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
constexpr char default_namespace[] = "/nixl/agents/";
constexpr auto sync_op_timeout = std::chrono::seconds(2);

constexpr uint32_t default_priority = 10;
constexpr uint32_t high_priority = 20;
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

    struct taskWithPriority {
        uint32_t priority_ = default_priority;
        // Assigned in submitTask. Smaller means submitted earlier.
        uint64_t seq_ = 0;
        std::function<void()> task_;
    };

    // Max-heap: higher priority first. Equal priorities are not equivalent;
    // the earlier submission (smaller seq_) compares greater so it is popped
    // first. That keeps sendLocal snapshots, and invalidateLocal, in
    // submission order when several default-priority tasks are queued.
    struct priorityLess {
        bool
        operator()(const taskWithPriority &a, const taskWithPriority &b) const {
            if (a.priority_ != b.priority_) {
                return a.priority_ < b.priority_;
            }
            return a.seq_ > b.seq_;
        }
    };

private:
    nixlEtcdMetadataBackend &backend_;
    std::unique_ptr<etcd::SyncClient> etcd_;
    const std::string namespacePrefix_;
    const std::string agentName_;
    std::unordered_map<std::string, agentState> agentStates_;
    std::priority_queue<taskWithPriority, std::vector<taskWithPriority>, priorityLess> taskQueue_;
    uint64_t taskSeq_ = 0;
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

    void
    processOneTask() {
        if (taskQueue_.empty()) {
            return;
        }
        auto task = std::move(taskQueue_.top().task_);
        taskQueue_.pop();
        try {
            task();
        }
        catch (const std::exception &e) {
            NIXL_ERROR << "Error processing task: " << e.what();
        }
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
    submitTask(uint32_t priority, std::function<void()> task) {
        // Order tasks by priority, so high-priority tasks can run before lower-priority
        // ones. This allows an urgent event (i.e. invalidation of a remote agent due
        // to a DELETE event) to run before pending lower-priority tasks (i.e. a fetch
        // of remote metadata) to avoid the urgent event being blocked by continued stall
        // of the lower-priority tasks.
        //
        // The implementation assumes that lambda captures posted to the I/O context are
        // processed in order of submission.
        // The following example illustrates how this works:
        //   submitTask(default_priority, [] { NIXL_DEBUG << "Task 1"; sleep(10); });
        //
        // Task 1 is enqueued, and processOneTask() is posted to the I/O context.
        // Because no other tasks are submitted, the task is processed immediately.
        // The following tasks are submitted while Task 1 is still running:
        //   submitTask(default_priority, [] { NIXL_DEBUG << "Task 2"; sleep(10); });
        //   submitTask(high_priority, [] { NIXL_DEBUG << "Task 3"; });
        //
        // When Task 1 is finished, Task 2 is enqueued, and processOneTask() is posted to
        // the I/O context. Note that the insertion of Task 3 is posted before the
        // processOneTask() call posted by Task 2, so Task 3 will be enqueued before either
        // task is processed. This allows Task 3 to run before Task 2. The execution order
        // as seen from the I/O context is:
        //   enqueue Task 2
        //   enqueue Task 3
        //   processOneTask() -> process Task 3
        //   processOneTask() -> process Task 2
        //
        // Without this feature, Task 3 would run after Task 2, and the urgent event
        // would be blocked by the long-running Task 2.
        asio::post(backend_.ioContext_, [this, priority, task = std::move(task)]() {
            taskQueue_.emplace(priority, taskSeq_++, std::move(task));
            asio::post(backend_.ioContext_, [this]() { processOneTask(); });
        });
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

    nixl_status_t
    waitForMetadataFromEtcd(const std::string &remote_agent,
                            const std::string &metadata_label,
                            nixl_blob_t &remote_metadata,
                            rev_t &revision,
                            rev_t &watch_index) {
        const std::string metadata_key = makeKey(remote_agent, metadata_label);
        NIXL_DEBUG << "Metadata not found, setting up watch for: " << metadata_key;

        try {
            std::promise<nixl_status_t> ret_prom;
            auto future = ret_prom.get_future();
            std::atomic<bool> promise_set{false};

            auto watcher_callback = [&](etcd::Response response) -> void {
                if (promise_set.exchange(true)) {
                    NIXL_DEBUG << "Ignoring subsequent watch event for key: " << metadata_key;
                    return;
                }
                if (!response.is_ok()) {
                    NIXL_ERROR << "Watch failed for key: " << metadata_key << " : "
                               << response.error_message();
                    ret_prom.set_value(NIXL_ERR_BACKEND);
                    return;
                }
                if (response.action() == "delete") {
                    NIXL_ERROR << "Watch response: metadata key deleted: " << metadata_key;
                    ret_prom.set_value(NIXL_ERR_INVALID_PARAM);
                    return;
                }
                remote_metadata = response.value().as_string();
                revision = response.value().modified_index();
                watch_index = response.index();
                NIXL_DEBUG << "Watch response: metadata key fetched: " << metadata_key;
                ret_prom.set_value(NIXL_SUCCESS);
            };

            auto watcher = etcd::Watcher(*etcd_, metadata_key, watch_index, watcher_callback);

            const auto status = future.wait_for(watchTimeout_);
            // Cancel before returning so the callback cannot fire after the
            // stack locals it captures by reference go out of scope.
            watcher.Cancel();
            if (status == std::future_status::timeout) {
                NIXL_ERROR << "Watch timed out for key: " << metadata_key;
                return NIXL_ERR_BACKEND;
            }
            return future.get();
        }
        catch (const std::exception &e) {
            NIXL_ERROR << "Error watching etcd for key: " << metadata_key << " : " << e.what();
            return NIXL_ERR_BACKEND;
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
        if (ret != NIXL_SUCCESS) {
            ret = waitForMetadataFromEtcd(
                remote_agent, metadata_label, remote_metadata, revision, watch_index);
        }
        if (ret == NIXL_SUCCESS) {
            processFetchResult(
                remote_agent, metadata_label, remote_metadata, revision, watch_index);
        } else {
            NIXL_ERROR << "Failed to fetch metadata from etcd for agent: " << remote_agent;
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
                    submitTask(high_priority, [this, agent_name, max_delete_rev]() {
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
    client_->submitTask(default_priority, [this] { (void)client_->announceAgent(); });
}

void
nixlEtcdMetadataBackend::stop() {}

nixl_status_t
nixlEtcdMetadataBackend::sendLocal(const nixl_opt_args_t * /*extra_params*/) {
    nixl_blob_t blob;
    const nixl_status_t ret = ctx_.getLocalMD(blob);
    if (ret < 0) {
        return ret;
    }
    const std::string agent = ctx_.agentName();
    client_->submitTask(default_priority, [this, agent, blob = std::move(blob)]() {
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
    client_->submitTask(default_priority, [this, agent, label, blob = std::move(blob)]() {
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
    client_->submitTask(default_priority, [this, remote_name, label]() {
        client_->fetchOrWaitForMetadataFromEtcd(remote_name, label);
    });
    return NIXL_SUCCESS;
}

nixl_status_t
nixlEtcdMetadataBackend::invalidateLocal(const nixl_opt_args_t * /*extra_params*/) {
    const std::string agent = ctx_.agentName();
    client_->submitTask(default_priority,
                        [this, agent]() { (void)client_->removeMetadataFromEtcd(agent); });
    return NIXL_SUCCESS;
}

#endif // HAVE_ETCD
