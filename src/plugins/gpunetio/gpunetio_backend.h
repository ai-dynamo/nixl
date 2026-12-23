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

#ifndef GPUNETIO_BACKEND_H
#define GPUNETIO_BACKEND_H

#include "gpunetio_backend_aux.h"
#include "gpunetio_device_memview.h"

class nixlDocaEngine : public nixlBackendEngine {
public:
    CUcontext main_cuda_ctx;
    int oob_sock_server;
    std::atomic<int> activeOobSocket{-1};
    mutable std::mutex notifLock;
    mutable std::mutex qpLock;
    std::mutex connectLock;
    mutable std::mutex remoteConnLock;
    std::vector<std::pair<uint32_t, doca_gpu *>> gdevs; /* List of DOCA GPUNetIO device handlers */
    doca_dev *ddev = nullptr; /* DOCA device handler associated to queues */
    doca_verbs_context *verbs_context = nullptr; /* DOCA Verbs Context */
    doca_verbs_pd *verbs_pd = nullptr; /* DOCA Verbs Protection Domain */
    doca_verbs_ah_attr *verbs_ah_attr = nullptr; /* DOCA Verbs address handle */
    struct ibv_pd *pd = nullptr; /* local protection domain */
    doca_verbs_gid gid; /* local gid address */
    doca_verbs_gid remote_gid; /* remote gid address */
    int lid = 0; /* IB: local ID */
    int dlid; /* IB: destination ID */
    int gid_index;
    struct ibv_port_attr port_attr;
    doca_mtu_size path_mtu = DOCA_MTU_SIZE_4K_BYTES; /* QP path MTU: the port's active MTU */
    std::vector<std::string> oobdev;

    nixl_status_t
    addRdmaQp(const std::string &remote_agent);
    nixl_status_t
    connectServerRdmaQp(int oob_sock_client, const std::string &remote_agent);
    nixl_status_t
    nixlDocaInitNotif(const std::string &remote_agent, doca_dev *dev, doca_gpu *gpu);

    volatile uint32_t *pthrStop;
    nixlDocaEngine(const nixlBackendInitParams *init_params);
    ~nixlDocaEngine();

    /**
     * Prepare a device GET view while the engine GPU is active on the calling thread.
     * Requires native_qp_count > 0. Select the same native_channel for matching local and
     * remote views; remote descriptors require a completed connection, and every remote
     * view must name the same peer while device channels are bound to it.
     * Keep registrations, buffers and views alive through kernels and NIC work.
     */
    nixl_status_t
    prepMemView(const nixl_meta_dlist_t &,
                nixlMemViewH &,
                const nixl_opt_b_args_t *) const override;
    nixl_status_t
    prepMemView(const nixl_remote_meta_dlist_t &,
                nixlMemViewH &,
                const nixl_opt_b_args_t *) const override;
    /**
     * Release a view after its kernels and accepted NIC work finish.
     * Active or failed lanes retain the view and MR pins; their buffers must
     * remain allocated until safe teardown. Release does not cancel GPU work.
     */
    void releaseMemView(nixlMemViewH) const override;

    bool
    supportsProgTh() const {
        return false;
    }

    nixl_mem_list_t
    getSupportedMems() const;

    /* Object management */
    nixl_status_t
    getPublicData(const nixlBackendMD *meta, std::string &str) const override;
    nixl_status_t
    getConnInfo(std::string &str) const override;
    nixl_status_t
    loadRemoteConnInfo(const std::string &remote_agent,
                       const std::string &remote_conn_info) override;

    nixl_status_t
    connect(const std::string &remote_agent) override;
    nixl_status_t
    disconnect(const std::string &remote_agent) override;

    nixl_status_t
    registerMem(const nixlBlobDesc &mem, const nixl_mem_t &nixl_mem, nixlBackendMD *&out) override;
    nixl_status_t
    deregisterMem(nixlBackendMD *meta) override;

    nixl_status_t
    loadRemoteMD(const nixlBlobDesc &input,
                 const nixl_mem_t &nixl_mem,
                 const std::string &remote_agent,
                 nixlBackendMD *&output) override;
    nixl_status_t
    unloadMD(nixlBackendMD *input) override;

    // Data transfer
    nixl_status_t
    prepXfer(const nixl_xfer_op_t &operation,
             const nixl_meta_dlist_t &local,
             const nixl_meta_dlist_t &remote,
             const std::string &remote_agent,
             nixlBackendReqH *&handle,
             const nixl_opt_b_args_t *opt_args = nullptr) const override;

    nixl_status_t
    postXfer(const nixl_xfer_op_t &operation,
             const nixl_meta_dlist_t &local,
             const nixl_meta_dlist_t &remote,
             const std::string &remote_agent,
             nixlBackendReqH *&handle,
             const nixl_opt_b_args_t *opt_args = nullptr) const override;

    nixl_status_t
    checkXfer(nixlBackendReqH *handle) const override;
    nixl_status_t
    releaseReqH(nixlBackendReqH *handle) const override;

    nixl_status_t
    getNotifs(notif_list_t &notif_list);
    nixl_status_t
    genNotif(const std::string &remote_agent, const std::string &msg) const override;

    void
    addConnection(struct doca_rdma_connection *connection);
    uint32_t
    getConnectionLast();
    void
    removeConnection(uint32_t connection_idx);
    uint32_t
    getGpuCudaId();

    nixl_status_t
    sendLocalAgentName(int oob_sock_client);
    nixl_status_t
    recvRemoteAgentName(int oob_sock_client, std::string &remote_agent);

private:
    // Acquires the devices, memory and streams after the constructor opened the verbs context.
    // Throws on failure; the destructor releases whatever was acquired.
    void
    acquireResources(bool explicit_oob);
    template<typename stateType>
    void
    allocateMailbox(stateType *&gpu, stateType *&cpu, const char *what);

    // Device GET QPs per peer, next to the host transfer and notification QPs.
    uint32_t nativeQpCount_ = 0;
    // Device GET channels; null when nativeQpCount_ is 0.
    mutable std::unique_ptr<nixlGpunetioNativeState> nativeState_;
    void
    initializeNativeState();
    nixl_status_t
    prepareNativeView(const nixl_meta_dlist_t *,
                      const nixl_remote_meta_dlist_t *,
                      nixlMemViewH &,
                      const nixl_opt_b_args_t *) const;
    struct doca_log_backend *sdk_log;
    std::string msg_tag_start = "DOCAS";
    std::string msg_tag_end = "DOCAE";
    std::vector<struct nixlDocaRdmaQp> rdma_qp_v;
    int nstreams = 0;
    uint32_t dataQpCount_ = 1;
    bool writeStripeBytes_ = false;
    size_t writeStripeMinBytes_ = 4 * 1024 * 1024;

    uint16_t local_port;
    int noSyncIters;
    uint8_t ipv4_addr[4];
    struct sockaddr oob_saddr;
    struct sockaddr oob_netmask;
    std::thread pthr;
    cudaStream_t post_stream[DOCA_POST_STREAM_NUM]{};
    cudaStream_t wait_stream = nullptr;
    mutable std::atomic<uint32_t> xferStream;
    mutable std::mutex postLock_;
    // postXfer and genNotif hand work to the GPU under a shared lock; holdPosts() takes it
    // exclusively, with a deadline.
    mutable std::shared_timed_mutex postGate_;
    // Ring slots with a launched post kernel; holdPosts() waits until each slot completes.
    mutable std::atomic<uint32_t> launchedSlots_{0};

    struct docaSlotDesc *xferReqRingGpu = nullptr;
    struct docaSlotDesc *xferReqRingCpu = nullptr;
    mutable std::atomic<uint32_t> xferRingPos;
    mutable std::array<std::atomic_bool, DOCA_XFER_REQ_MAX> xferReqReserved_;
    docaHostState *host_state_cpu_ = nullptr;
    docaHostState *host_state_gpu_ = nullptr;

    struct docaGpuState *gpu_state_gpu = nullptr;
    struct docaGpuState *gpu_state_cpu = nullptr;
    struct docaNotif *notif_fill_gpu = nullptr;
    struct docaNotif *notif_fill_cpu = nullptr;
    struct docaNotif *notif_progress_gpu = nullptr;
    struct docaNotif *notif_progress_cpu = nullptr;

    struct docaNotif *notif_send_gpu = nullptr;
    struct docaNotif *notif_send_cpu = nullptr;

    // Map of agent name to saved nixlDocaConnection info
    std::unordered_map<std::string, nixlDocaConnection> remoteConnMap;
    std::unordered_map<std::string, struct nixlDocaRdmaQp *> qpMap;
    std::unique_ptr<nixlDocaRdmaQp> retainedQp_;
    bool qpRollbackFailed_ = false;
    // Closing QPs and freeing GPU memory wait for this engine's progress kernel, so neither happens
    // before the destructor pauses it: QPs and CQs hand their GPU memory to gpuFreeList_, and
    // failedQps_ keeps the QPs of each setup that failed. Like qpMap's QPs, the destructor closes
    // and deletes them, or keeps them when it keeps the other device resources.
    nixl::doca::verbs::gpu_free_list gpuFreeList_;
    std::vector<nixlDocaRdmaQp *> failedQps_;
    std::unordered_map<std::string, int> connMap;
    std::unordered_map<std::string, struct nixlDocaNotif *> notifMap;

    pthread_t server_thread_id;
    bool serverThreadStarted = false;

    class nixlDocaBckndReq : public nixlBackendReqH {
    private:
    public:
        enum class completion_state : uint8_t { IN_PROGRESS, COMPLETING, COMPLETE };

        cudaStream_t stream;
        bool attachedStream = false;
        uint32_t devId;
        std::vector<uint32_t> positions;
        std::vector<uint32_t> qpOwners;
        doca_gpu_dev_verbs_qp *qpData = nullptr;
        uintptr_t backendHandleGpu;
        size_t postedCount = 0;
        nixl_status_t postStatus = NIXL_SUCCESS;
        std::atomic<completion_state> completionState{completion_state::IN_PROGRESS};
        nixlDocaNotif *notif = nullptr;
        uint32_t notifSlot = 0;

        nixlDocaBckndReq() : nixlBackendReqH() {}

        ~nixlDocaBckndReq() {
            if (notif != nullptr) {
                notif->releaseSendSlot(notifSlot);
            }
        }
    };

    void
    retireRequest(nixlDocaBckndReq *request) const;

    void
    markFailed() const;
    // True once the progress kernel stopped for good, and nothing waiting on it ever completes:
    // its stream reported a CUDA error, since the kernel died with its context, or it did not
    // launch again after a pause. Marks the engine failed then. A paused kernel is not dead.
    // Queries the stream at most once per millisecond.
    bool
    progressKernelDied() const;
    mutable std::atomic<bool> progressDied_{false};
    mutable std::atomic<std::chrono::steady_clock::rep> nextProgressQuery_{0};
    nixl_status_t
    postStripedWrite(nixlDocaBckndReq *request, const std::string &remote_agent) const;

    nixl_status_t
    progressThreadStart();
    void
    progressThreadStop();

    // Freeing CUDA memory or unregistering host memory waits for every kernel in the process, and
    // a progress kernel runs until its engine is destroyed. Another engine's teardown calls
    // holdPosts() on every engine, then pauseProgress(), and finally resumeProgress(). When
    // holdPosts() misses the deadline or pauseProgress() fails, both return false and the
    // teardown releases the engines it holds instead. launchProgress() returns false, and marks
    // the engine failed, when the kernel does not start.
    bool
    launchProgress();
    bool
    holdPosts(std::chrono::steady_clock::time_point deadline);
    void
    releasePosts();
    bool
    pauseProgress();
    void
    resumeProgress();


    nixl_status_t
    connectClientRdmaQp(int oob_sock_client, const std::string &remote_agent);
    nixl_status_t
    nixlDocaDestroyNotif(doca_gpu *gpu, struct nixlDocaNotif *notif);

    mutable std::mutex notifSendLock;
};

#endif
