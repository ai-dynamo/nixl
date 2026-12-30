/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 Amazon.com, Inc. and affiliates.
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
#ifndef NIXL_SRC_PLUGINS_LIBFABRIC_LIBFABRIC_BACKEND_H
#define NIXL_SRC_PLUGINS_LIBFABRIC_LIBFABRIC_BACKEND_H

#include <vector>
#include <array>
#include <memory>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <chrono>
#include <unordered_map>
#include <unordered_set>
#include <deque>

#include "nixl.h"
#include "backend/backend_engine.h"
#include "common/nixl_time.h"
#include "serdes/serdes.h"

#include "libfabric/libfabric_rail_manager.h"
#include "libfabric/libfabric_common.h"
#include "libfabric_connection.h"

#ifdef HAVE_CUDA
#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>
// Define CUDA types as HIP equivalents for AMD
typedef hipCtx_t CUcontext;
typedef hipDevice_t CUdevice;
#else
#include <cuda.h>
#include <cuda_runtime.h>
#endif
#endif

// Forward declarations
class nixlLibfabricEngine;
class nixlLibfabricPostThreadPool;

#ifdef HAVE_CUDA
/** CUDA context management for libfabric backend */
class nixlLibfabricCudaCtx {
private:
    CUcontext pthrCudaCtx_;
    int myDevId_;

public:
    nixlLibfabricCudaCtx() {
        pthrCudaCtx_ = NULL;
        myDevId_ = -1;
    }

    /** Reset CUDA context pointer to initial state */
    void
    cudaResetCtxPtr();

    /** Update CUDA context pointer for given memory address and device */
    int
    cudaUpdateCtxPtr(void *address, int expected_dev, bool &was_updated);

    /** Set the current CUDA context */
    int
    cudaSetCtx();
};
#endif

/** Private metadata for locally registered memory */
class nixlLibfabricPrivateMetadata : public nixlBackendMD {
private:
    void *buffer_; // Local memory buffer address
    size_t length_; // Buffer length in bytes
    int device_id_; // Device ID for VRAM, -1 for DRAM
    nixl_mem_t mem_type_; // Memory type the buffer was registered with
    std::vector<struct fid_mr *> rail_mr_list_; // Memory registrations, one per rail
    std::vector<uint64_t> rail_key_list_; // Remote access keys, one per rail
    std::vector<char *> src_ep_names_; // Source endpoint names, one per rail
    std::vector<size_t> selected_rails_; // Rails selected based on memory topology

public:
    nixlLibfabricPrivateMetadata() : nixlBackendMD(true), device_id_(-1), mem_type_(DRAM_SEG) {}
    friend class nixlLibfabricEngine;
};

/** Public metadata for remote memory access */
class nixlLibfabricPublicMetadata : public nixlBackendMD {
private:
    uint64_t remote_buf_addr_; // Remote buffer base address
    std::shared_ptr<nixlLibfabricConnection> conn_; // Connection to remote agent
    std::vector<uint64_t> rail_remote_key_list_; // Remote access keys, one per rail
    std::vector<char *> src_ep_names_; // Source endpoint names, one per rail
    std::vector<size_t>
        remote_selected_endpoints_; // Remote rails selected, derived from rail_remote_key_list_.

public:
    nixlLibfabricPublicMetadata() : nixlBackendMD(false) {}

    void
    derive_remote_selected_endpoints();

    friend class nixlLibfabricEngine;
};

/** Request handle for multi-rail transfer operations */
class nixlLibfabricBackendH : public nixlBackendReqH {
private:
    std::atomic<size_t> completed_requests_; // Atomic count of completed requests
    std::atomic<size_t> submitted_requests_; // Total number of submitted requests
    std::atomic<nixl_status_t> error_status_; // Error status from CQ failures
    std::atomic<size_t> successful_requests_; // Requests that completed without an error
    std::atomic<bool> xfer_error_sent_; // Target already told about the failure
    // WRITE notification fragments posted whose send has not completed yet. is_completed() waits
    // for them too: a send can still fail in its CQ, and the handle must outlive the callback.
    std::atomic<size_t> notif_sends_pending_;
    std::atomic<bool> notif_send_failed_; // A notification fragment failed in its send CQ
    // A failed post gave up waiting for its writes (waitForSubmittedRequests timed out): their
    // completions still point at this handle, so it must not be freed or reposted before then
    std::atomic<bool> abandoned_;

public:
    uint32_t post_xfer_id;
    const nixl_xfer_op_t operation_;
    const std::string remote_agent_;
    bool has_notif;
    uint32_t total_notif_msg_len; // Total length of notification message across all fragments

    std::vector<BinaryNotification> binary_notifs; // Vector of BinaryNotification for fragmentation

    nixlLibfabricBackendH(nixl_xfer_op_t op, const std::string &remote_agent);
    ~nixlLibfabricBackendH();

    /** Check if all requests in this transfer have completed */
    bool
    is_completed() const;

    /** Initialize completion tracking for multi-request transfer */
    void
    init_request_tracking(size_t num_requests);

    /** Record completion of one request (with status).
     *  Stores error and bumps successful_requests_ before incrementing the counter so that
     *  is_completed() observers always see the error_status_ that caused the transition and the
     *  final successful count. */
    void
    complete_request(nixl_status_t status);

    /** Get current count of requests completed as part of this transfer */
    size_t
    get_completed_requests_count() const;

    /** Get the number of requests that completed without an error. Meaningful once
     *  is_completed() is true, when it is the count of writes that actually reached the target. */
    size_t
    get_successful_requests_count() const;

    /** Get total number of requests submitted as part of this transfer */
    size_t
    get_submitted_requests_count() const;

    /** Adjust total submitted request count to actual value after submissions complete */
    void
    adjust_total_submitted_requests(size_t actual_count);

    /** Get error status */
    nixl_status_t
    get_error_status() const;

    /** A notification fragment of this transfer was posted; its send completion is pending */
    void
    begin_notif_send();

    /** The send of a notification fragment completed with status (or failed to post) */
    void
    end_notif_send(nixl_status_t status);

    /** A notification fragment failed in its send CQ: the target may never get all of it */
    bool
    notif_send_failed() const;

    /** A failed post stopped waiting for this handle's requests while some were in flight */
    void
    mark_abandoned();

    /** mark_abandoned() was called and requests are still in flight. Clears the mark once they
     *  have all completed. */
    bool
    abandoned_in_flight();

    /** Claim the right to send the transfer-error message to the target.
     * @return true for the first caller of each post only, so the message is sent at most once
     *         per post however many times checkXfer is polled. init_request_tracking() resets
     *         the claim when the handle is posted again. There is deliberately no way to give
     *         the claim back within a post: delivery is best effort. */
    bool
    claim_xfer_error_send();
};

class nixlLibfabricEngine : public nixlBackendEngine {
    friend class nixlLibfabricRail; // Allow nixlLibfabricRail to access private members
    friend struct nixlLibfabricEngineTestAccess; // Unit tests: drive handleHandshake directly

private:
    // Store user's original progress thread preference
    bool progress_thread_enabled_;

    // Progress thread delay in microseconds
    std::chrono::microseconds progress_thread_delay_;

    // Handles released while requests of a failed post were still in flight (see
    // waitForSubmittedRequests). They are freed once those complete. Declared before
    // rail_manager_ so they outlive the rails, whose completions may still point at them.
    mutable std::vector<std::unique_ptr<nixlLibfabricBackendH>> abandoned_handles_;
    mutable std::mutex abandoned_handles_mutex_;

    // Rail Manager - Stack allocated for better performance (mutable for const methods)
    mutable nixlLibfabricRailManager rail_manager_;

    // Descriptor-posting thread pool configuration
    size_t post_thread_count_;
    size_t post_split_batch_size_;
    std::unique_ptr<nixlLibfabricPostThreadPool> post_thread_pool_;

    mutable size_t total_transfer_size_;

    // Map of agent name to connection info
    // <remoteAgent, <connection>>
    mutable std::unordered_map<std::string, std::shared_ptr<nixlLibfabricConnection>> connections_;
    mutable std::vector<std::string> agent_names_; // List of agent names for easy access

    // Threading infrastructure - remaining members
    // Connection Management (CM) thread: sends re-establishment replies queued by the
    // progress thread (handleHandshake), which must not post from its own completion context
    std::mutex cm_mutex_;
    std::thread cm_thread_;
    std::condition_variable cm_cv_;
    std::deque<std::shared_ptr<nixlLibfabricConnection>> pending_replies_;
    std::atomic<bool> cm_thread_stop_{false};

    // Progress thread for rail CQs
    std::thread progress_thread_;
    std::atomic<bool> progress_thread_stop_;

    // Mutex for connection state tracking
    mutable std::mutex connection_state_mutex_;


    // System runtime type (set during initialization from rail_manager_)
    fi_hmem_iface runtime_;

    void
    cleanup();

    // Central notification storage
    std::mutex notif_mutex_;
    notif_list_t notifMainList_;

    // Receiver Side XFER_ID Tracking
    std::mutex receiver_tracking_mutex_;

    // Notification Queuing
    struct PendingNotification {
        std::string remote_agent;
        std::vector<std::string> message_fragments; // Store each fragment separately
        uint32_t notif_xfer_id;
        uint32_t expected_completions; // Expected transfer requests for this notif_xfer_id
        uint32_t received_completions; // Actual remote transfer completions received for this
                                       // notif_xfer_id
        uint16_t expected_msg_fragments; // Total fragments expected (from notif_seq_len)
        uint16_t received_msg_fragments; // Fragments received so far
        uint32_t total_message_length; // Total length of complete message (all fragments)
        uint16_t agent_name_length; // Length of agent_name in combined payload
        bool xfer_failed; // Initiator reported the transfer failed; stop waiting for its writes
        // Initiator reported that the notification was not (fully) sent: retire the entry once
        // its writes are in, without delivering anything
        bool notif_aborted;
        // When the entry was created; see sweepStalePendingLocked()
        std::chrono::steady_clock::time_point created_at;

        PendingNotification(uint32_t xfer_id)
            : notif_xfer_id(xfer_id),
              expected_completions(0),
              received_completions(0),
              expected_msg_fragments(0),
              received_msg_fragments(0),
              total_message_length(0),
              agent_name_length(0),
              xfer_failed(false),
              notif_aborted(false),
              created_at(std::chrono::steady_clock::now()) {}
    };

    // O(1) lookup with composite key = (sender_peer_idx << 32) | notif_xfer_id.
    // The peer_idx half of the key is the SENDER's index in OUR agent_names_ table,
    // resolved from the completion's source address.
    static inline uint64_t
    makePendingKey(uint32_t sender_peer_idx, uint32_t notif_xfer_id) {
        return (static_cast<uint64_t>(sender_peer_idx) << 32) | notif_xfer_id;
    }

    using pending_map_t = std::unordered_map<uint64_t, PendingNotification>;
    pending_map_t pending_notifications_;

    // Backstop for entries that can never complete. A transfer's notification and its writes
    // arrive within network latency of each other, and a 28-bit XFER_ID takes minutes to come
    // round even at a million posts per second. So an entry that has waited this long with its
    // notification still incomplete (only writes, or some fragments), or one the initiator told
    // us to drop, is stranded: it is dropped before a later transfer could reuse its key. An
    // entry with its whole notification, waiting for writes, is never dropped: its data may just
    // be slow. Backend parameter "stale_entry_timeout_ms".
    std::chrono::milliseconds stale_entry_timeout_;
    // Keys of transfers the initiator told us to drop, until when to ignore late traffic for
    // them: a notification fragment, or a write, that arrives after the entry was retired.
    std::unordered_map<uint64_t, std::chrono::steady_clock::time_point> retired_keys_;
    std::chrono::steady_clock::time_point last_stale_sweep_;

    // Agents whose handshake arrived before the local createAgentConnection had registered
    // them in connections_. Drained inside createAgentConnection.
    std::unordered_set<std::string> pending_inbound_handshakes_;
    // Same, for handshakes rejected for their protocol version: agent name -> peer's version.
    std::unordered_map<std::string, uint16_t> pending_rejected_handshakes_;
    std::mutex pending_handshake_mutex_;

    // Connection management helpers
    nixl_status_t
    establishConnection(const std::string &remote_agent) const;

    // Common connection creation helper
    nixl_status_t
    createAgentConnection(const std::string &agent_name,
                          const std::vector<std::array<char, 56>> &data_rail_endpoints);

    // Private notification implementation with unified binary notification system.
    // tracking_handle: the WRITE whose notification this is. Each fragment's send completion is
    // then tracked in it, so a send that fails in its CQ is reported by checkXfer.
    nixl_status_t
    notifSendPriv(const std::string &remote_agent,
                  std::vector<BinaryNotification> &binary_notifications,
                  uint32_t total_message_length,
                  uint32_t notif_xfer_id,
                  uint32_t expected_completions,
                  nixlLibfabricBackendH *tracking_handle = nullptr) const;

    // Tell the target that notif_xfer_id failed on this side and that only final_completions of
    // its writes will arrive, so it stops waiting for the rest. flags: NIXL_XFER_ERROR_FLAG_*.
    nixl_status_t
    notifXferErrorPriv(const std::string &remote_agent,
                       uint32_t notif_xfer_id,
                       uint32_t final_completions,
                       uint32_t flags) const;

    // Receiver-side handler for NIXL_LIBFABRIC_MSG_XFER_ERROR
    void
    handleXferError(uint32_t notif_xfer_id,
                    uint32_t sender_peer_idx,
                    uint32_t final_completions,
                    uint32_t flags);

    // Wait until every request the handle has submitted has completed locally, progressing the
    // rails when there is no progress thread to do it. Gives up after stale_entry_timeout_, marks
    // the handle abandoned (releaseReqH then parks it instead of freeing it) and returns false.
    bool
    waitForSubmittedRequests(nixlLibfabricBackendH *backend_handle) const;

    // Split a whole notification payload into the sender's agent name and the message, and
    // queue it for getNotifs. @pre receiver_tracking_mutex_ is held
    void
    deliverNotificationLocked(const std::string &combined_payload, uint16_t agent_name_len);

    // Free the abandoned handles whose requests have all completed
    void
    reapAbandonedHandles() const;

    // postXfer is about to fail a WRITE with a notification after submitted of its writes went
    // out, and the notification was not sent, or not all of it. Wait for those writes, then tell
    // the target to retire the transfer's pending entry without delivering it; otherwise the
    // entry would sit there holding write counts until a later transfer reused its XFER_ID.
    // notif_attempted: some notification fragments may have been sent.
    void
    abortPostedWrite(nixlLibfabricBackendH *backend_handle,
                     size_t submitted,
                     bool notif_attempted) const;

    // Tell the target once to retire this WRITE's pending entry without delivering its
    // notification. Call once every request of the handle has completed, or once
    // waitForSubmittedRequests gave up: the target then ignores the writes still to come.
    void
    notifXferAbort(nixlLibfabricBackendH *backend_handle, const char *reason) const;

    // Drop every pending entry from the sender with index sender_peer_idx in agent_names_: the
    // sender went away or rebuilt its side, so none of them can complete.
    void
    purgePendingNotifications(uint32_t sender_peer_idx);

    // Drop stranded entries and expired retired keys (see stale_entry_timeout_). Runs at most once
    // per sweep interval, so it can be called on every new entry.
    // @pre receiver_tracking_mutex_ is held
    void
    sweepStalePendingLocked(std::chrono::steady_clock::time_point now);

    // Late traffic for key must be ignored: the initiator told us to drop that transfer.
    // @pre receiver_tracking_mutex_ is held
    bool
    isRetiredKeyLocked(uint64_t key, std::chrono::steady_clock::time_point now);

    // Remember that the transfer with this key was dropped (see retired_keys_)
    // @pre receiver_tracking_mutex_ is held
    void
    retireKeyLocked(uint64_t key, std::chrono::steady_clock::time_point now);

    // Tell the target once that this transfer failed, so it stops waiting for writes that never
    // went out. Called only from checkXfer: an asynchronous post failure must not turn postXfer
    // into an error.
    void
    notifXferFailure(nixlLibfabricBackendH *backend_handle, nixl_status_t error_status) const;

    // Private function to fragment notification messages to binary notifications
    void
    fragmentNotificationMessage(const std::string &message,
                                const std::string &agent_name,
                                uint32_t &total_message_length,
                                std::vector<BinaryNotification> &fragments_out) const;

#ifdef HAVE_CUDA
    // CUDA context management
    std::unique_ptr<nixlLibfabricCudaCtx> cudaCtx_;
    bool cuda_addr_wa_; // CUDA address workaround flag
    mutable std::mutex cuda_ctx_mutex_; // Protects cudaCtx_ and cuda_addr_wa_.
#endif

    void
    postShutdownCompletion();
    // Progress thread for rail CQs
    nixl_status_t
    progressThread();


    // Engine message processing methods.
    // sender_peer_idx is the SENDER's index in OUR agent_names_ table, resolved from the
    // completion's source address.
    void
    processNotification(const std::string &serialized_notif, uint32_t sender_peer_idx);

    // Send the per-peer handshake message to a peer, telling it we hold its endpoints in
    // our AV, so we can attribute its traffic. Sent when a connection is created, and as
    // a reply to a peer's fresh (has_conn) handshake. If the peer may not have seen us
    // (i.e. never sent us a handshake), embed our own connection info in the message.
    nixl_status_t
    sendHandshakeTo(const nixlLibfabricConnection &conn) const;

    // Records that a peer has us in its address vectors, so we may start sending to it.
    // Will load the peer's connection info from the handshake payload, if it's a new peer.
    void
    handleHandshake(const std::string &raw_payload);
    // Queues a re-establishment reply for the CM thread; dropped once teardown started.
    void
    queueHandshakeReply(std::shared_ptr<nixlLibfabricConnection> conn);
    // CM thread body: sends queued re-establishment replies off the progress thread.
    void
    cmThread();
    // Marks a peer rejected for its protocol version; establishConnection() then fails fast.
    void
    rejectHandshake(const std::string &peer_agent_name, uint16_t peer_proto_ver);
    nixl_status_t
    loadMetadataHelper(const std::vector<uint64_t> &rail_keys,
                       void *buffer,
                       std::shared_ptr<nixlLibfabricConnection> conn,
                       nixlBackendMD *&output);
    void
    initPostThreadPool();
    nixl_status_t
    postXferDescriptors(nixlLibfabricReq::OpType op_type,
                        const nixl_meta_dlist_t &local,
                        const nixl_meta_dlist_t &remote,
                        const std::shared_ptr<nixlLibfabricConnection> &conn,
                        nixlLibfabricBackendH *backend_handle,
                        int start_idx,
                        int end_idx,
                        size_t xfer_base_offset,
                        bool allow_fi_more,
                        size_t &submitted_count) const;

    /** Rail a WRITE descriptor posts on, or -1 if it does not participate in FI_MORE batching
     *  (no metadata, no selected rails, or striped across multiple rails). */
    int
    batchingRail(const nixl_meta_dlist_t &local, int desc_idx, size_t xfer_base_offset) const;

    /** Whether descriptor desc_idx should carry FI_MORE: false (flush) for a rail's last post
     *  in [start,end) and when the rail's batch reaches NIXL_LIBFABRIC_FI_MORE_BATCH_SIZE.
     *  Updates posts_since_flush. */
    bool
    useFiMore(int desc_idx,
              int rail_id,
              const std::vector<int> &last_desc_idx_per_rail,
              std::vector<int> &posts_since_flush) const;

#ifdef HAVE_CUDA
    // CUDA context management methods
    void
    vramInitCtx();
    int
    vramUpdateCtx(void *address, uint64_t devId, bool &restart_reqd);
    int
    vramApplyCtx();
    void
    vramFiniCtx();

    // same as vramApplyCtx, but with additional output parameter
    nixl_status_t
    vramApplyCtxEx(bool &use_cuda_addr_wa) const;
    friend class nixlLibfaricCudaCtxEngineMediator;
#endif

public:
    /** Initialize multi-rail libfabric backend engine */
    nixlLibfabricEngine(const nixlBackendInitParams *init_params);
    /** Destroy engine and cleanup all resources */
    ~nixlLibfabricEngine();

    /** Get list of supported memory types */
    nixl_mem_list_t
    getSupportedMems() const override;

    /* Object management */
    /** Serialize memory metadata for remote access */
    nixl_status_t
    getPublicData(const nixlBackendMD *meta, std::string &str) const override;

    /** Get local connection information for all rails */
    nixl_status_t
    getConnInfo(std::string &str) const override;

    /** Load remote agent connection information */
    nixl_status_t
    loadRemoteConnInfo(const std::string &remote_agent,
                       const std::string &remote_conn_info) override;

    /** Establish connection to remote agent */
    nixl_status_t
    connect(const std::string &remote_agent) override;
    /**
     * @brief Gracefully disconnects from a remote agent and cleans up associated resources
     *
     * This function performs a complete disconnect sequence that ensures proper cleanup
     * of all libfabric resources and notifies the remote peer of the disconnection.
     *
     * The disconnect process follows these steps:
     * 1. Validates that an active connection exists for the specified remote agent
     * 2. Sends disconnect notification message to the remote peer via control rail, with best
     * effort semantics
     * 3. Releases libfabric resources like address vector entries via rail manager
     * 4. Updates internal connection state to DISCONNECTED
     * 5. Removes connection entry from the active connection map
     *
     * @param[in] remote_agent The identifier of the remote agent to disconnect from
     *
     * @return nixl_status_t Status code indicating the result of the disconnect operation
     * @retval NIXL_SUCCESS Connection successfully disconnected and cleaned up
     * @retval NIXL_ERR_NOT_FOUND No active connection exists for the specified remote agent
     * @retval NIXL_ERR_TIMEOUT Remote peer did not acknowledge disconnect within timeout period
     * @retval NIXL_ERR_BACKEND Libfabric resource cleanup failed
     *
     * @note This function is thread-safe and can be called concurrently from multiple threads
     * @note Active transfers will be cancelled, which may result in incomplete data transmission
     * @note The function implements best-effort graceful disconnect; if acknowledgment times out,
     *       local cleanup still proceeds to prevent resource leaks
     *
     * @warning Calling disconnect on a non-existent connection returns NIXL_ERR_NOT_FOUND
     * @warning This operation is irreversible; a new connection must be established to resume
     * communication
     *
     * @see connect() for establishing connections
     * @see getConnectionState() for querying connection status
     */
    nixl_status_t
    disconnect(const std::string &remote_agent) override;

    /**
     * @brief Register memory for RDMA operations with GPU Direct support
     *
     * Registers memory buffer with libfabric on topology-appropriate rails.
     * Supports both DRAM and VRAM with automatic rail selection based on
     * memory location and system topology.
     *
     * @param[in] mem Memory descriptor with address, length, and device info
     * @param[in] nixl_mem Memory type (DRAM_SEG or VRAM_SEG)
     * @param[out] out Private metadata containing registration information
     * @return NIXL_SUCCESS on success, error code on failure
     */
    nixl_status_t
    registerMem(const nixlBlobDesc &mem, const nixl_mem_t &nixl_mem, nixlBackendMD *&out) override;

    /**
     * @brief Deregister memory from libfabric
     *
     * Cleans up memory registrations on all rails where the memory was registered.
     *
     * @param[in] meta Private metadata from registerMem()
     * @return NIXL_SUCCESS on success, error code on failure
     */
    nixl_status_t
    deregisterMem(nixlBackendMD *meta) override;

    /**
     * @brief Create public metadata from local private metadata
     *
     * Converts private memory registration into public metadata that can be
     * used for local transfers (loopback operations).
     *
     * @param[in] input Private metadata from registerMem()
     * @param[out] output Public metadata for local operations
     * @return NIXL_SUCCESS on success, error code on failure
     */
    nixl_status_t
    loadLocalMD(nixlBackendMD *input, nixlBackendMD *&output) override;

    /**
     * @brief Create public metadata from remote serialized data
     *
     * Deserializes remote memory information and creates public metadata
     * for accessing remote memory via RDMA operations.
     *
     * @param[in] input Blob descriptor containing serialized remote metadata
     * @param[in] nixl_mem Memory type of the remote memory
     * @param[in] remote_agent Name of the remote agent owning the memory
     * @param[out] output Public metadata for remote memory access
     * @return NIXL_SUCCESS on success, error code on failure
     */
    nixl_status_t
    loadRemoteMD(const nixlBlobDesc &input,
                 const nixl_mem_t &nixl_mem,
                 const std::string &remote_agent,
                 nixlBackendMD *&output) override;

    /**
     * @brief Release metadata resources
     *
     * Cleans up metadata object and associated resources.
     *
     * @param[in] input Metadata to release
     * @return NIXL_SUCCESS on success, error code on failure
     */
    nixl_status_t
    unloadMD(nixlBackendMD *input) override;

    // Data transfer
    /**
     * @brief Prepare transfer operation handle
     *
     * Creates and initializes a request handle for upcoming data transfer.
     * Validates connection and prepares internal structures.
     *
     * @param[in] operation Transfer operation type (NIXL_WRITE or NIXL_READ)
     * @param[in] local Local memory descriptors
     * @param[in] remote Remote memory descriptors
     * @param[in] remote_agent Target remote agent name
     * @param[out] handle Request handle for the transfer
     * @param[in] opt_args Optional arguments (notifications, etc.)
     * @return NIXL_SUCCESS on success, error code on failure
     */
    nixl_status_t
    prepXfer(const nixl_xfer_op_t &operation,
             const nixl_meta_dlist_t &local,
             const nixl_meta_dlist_t &remote,
             const std::string &remote_agent,
             nixlBackendReqH *&handle,
             const nixl_opt_b_args_t *opt_args = nullptr) const override;

    /**
     * @brief Estimate transfer cost and timing
     *
     * Provides cost estimation for the specified transfer operation.
     * Currently returns success without detailed estimation.
     *
     * @param[in] operation Transfer operation type
     * @param[in] local Local memory descriptors
     * @param[in] remote Remote memory descriptors
     * @param[in] remote_agent Target remote agent name
     * @param[in] handle Request handle
     * @param[out] duration Estimated transfer duration
     * @param[out] err_margin Error margin for the estimate
     * @param[out] method Cost estimation method used
     * @param[in] opt_args Optional arguments
     * @return NIXL_SUCCESS on success, error code on failure
     */
    nixl_status_t
    estimateXferCost(const nixl_xfer_op_t &operation,
                     const nixl_meta_dlist_t &local,
                     const nixl_meta_dlist_t &remote,
                     const std::string &remote_agent,
                     nixlBackendReqH *const &handle,
                     std::chrono::microseconds &duration,
                     std::chrono::microseconds &err_margin,
                     nixl_cost_t &method,
                     const nixl_opt_args_t *opt_args = nullptr) const override;

    /**
     * @brief Execute data transfer with multi-rail striping
     *
     * Performs high-performance data transfer using multiple rails with automatic
     * striping for large transfers or round-robin for small transfers. Supports
     * immediate notifications and completion tracking.
     *
     * @param[in] operation Transfer operation type (NIXL_WRITE or NIXL_READ)
     * @param[in] local Local memory descriptors
     * @param[in] remote Remote memory descriptors
     * @param[in] remote_agent Target remote agent name
     * @param[in,out] handle Request handle for tracking completion
     * @param[in] opt_args Optional arguments including notifications
     * @return NIXL_SUCCESS if complete, NIXL_IN_PROG if ongoing, error code on failure
     */
    nixl_status_t
    postXfer(const nixl_xfer_op_t &operation,
             const nixl_meta_dlist_t &local,
             const nixl_meta_dlist_t &remote,
             const std::string &remote_agent,
             nixlBackendReqH *&handle,
             const nixl_opt_b_args_t *opt_args = nullptr) const override;

    /**
     * @brief Check transfer completion status
     *
     * Polls for transfer completion and processes any pending completions
     * if progress thread is disabled.
     *
     * @param[in] handle Request handle to check
     * @return NIXL_SUCCESS if complete, NIXL_IN_PROG if ongoing, error code on failure
     */
    nixl_status_t
    checkXfer(nixlBackendReqH *handle) const override;

    /**
     * @brief Release request handle resources
     *
     * Cleans up request handle after transfer completion.
     *
     * @param[in] handle Request handle to release
     * @return NIXL_SUCCESS on success, error code on failure
     */
    nixl_status_t
    releaseReqH(nixlBackendReqH *handle) const override;

    // Notification system
    /**
     * @brief Retrieve available notifications
     *
     * Returns all currently available notifications and processes any pending
     * completions if progress thread is disabled.
     *
     * @param[out] notif_list List to store retrieved notifications
     * @return NIXL_SUCCESS if notifications available, NIXL_IN_PROG if none, error code on failure
     */
    nixl_status_t
    getNotifs(notif_list_t &notif_list) override;

    /**
     * @brief Send notification to remote agent
     *
     * Sends a notification message to the specified remote agent using
     * the binary notification protocol.
     *
     * @param[in] remote_agent Target remote agent name
     * @param[in] msg Notification message to send
     * @return NIXL_SUCCESS on success, error code on failure
     */
    nixl_status_t
    genNotif(const std::string &remote_agent, const std::string &msg) const override;

    // Receiver Side XFER_ID Tracking Helper Methods
    /**
     * @brief Add received XFER_ID with counter-based matching
     *
     * Thread-safe method to track received data transfers.
     *
     * @param[in] xfer_id Transfer ID that was received
     * @param[in] sender_peer_idx The SENDER's index in our agent_names_ table, resolved
     *            from the source address of the write completion. Combined with
     *            xfer_id to form the pending_notifications_ joint key.
     */
    void
    addReceivedXferId(uint32_t xfer_id, uint32_t sender_peer_idx);

    /** Number of notifications waiting on this agent as a target: for their writes, their
     *  fragments, or to be retired. For tests and diagnostics. */
    size_t
    getPendingNotificationCount();

    // Notification Queuing Helper Methods
    /**
     * @brief Release one pending notification if it is now ready
     *
     * If @p it has all its message fragments and all its expected write
     * completions, moves it to the main notification list and erases it.
     *
     * Every caller has just updated exactly that one entry, and an entry's
     * readiness depends only on its own counters, so no other entry can have
     * become ready. The caller passes the iterator it updated, without releasing
     * receiver_tracking_mutex_ in between, so each event (a remote write
     * completion, a notification fragment, a transfer error) costs one lock and
     * one map lookup.
     *
     * @pre receiver_tracking_mutex_ is held by the caller
     * @param[in] it The entry of pending_notifications_ the caller just updated
     */
    void
    completePendingIfReadyLocked(pending_map_t::iterator it);
};

#endif
