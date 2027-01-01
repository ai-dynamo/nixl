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
#ifndef NIXL_SRC_UTILS_LIBFABRIC_LIBFABRIC_RAIL_MANAGER_H
#define NIXL_SRC_UTILS_LIBFABRIC_LIBFABRIC_RAIL_MANAGER_H

#include <vector>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <functional>
#include <mutex>
#include <array>
#include <atomic>
#include <stop_token>
#include <thread>
#include "libfabric_rail.h"

#ifdef HAVE_CUDA
#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
#else
#include <cuda.h>
#include <cuda_runtime.h>
#endif
#endif

/** WRITEs prepared for one rail but not yet posted, so that a FI_MORE group is posted under a
 * single endpoint-lock hold (see nixlLibfabricRail::postWriteBatch). Each entry owns its
 * request until the batch is flushed or discarded.
 */
struct nixlLibfabricWriteBatch {
    size_t rail_id = 0;
    size_t count = 0;
    std::array<nixlLibfabricPostRequest, NIXL_LIBFABRIC_FI_MORE_BATCH_SIZE> writes{};
};

// Forward declarations
class nixlLibfabricTopology;
class nixlLibfabricRailManager;

/** @brief Rail selection policy parent interface type. */
class nixlLibfabricRailSelectionPolicy {
public:
    virtual ~nixlLibfabricRailSelectionPolicy() {}

    nixlLibfabricRailSelectionPolicy(const nixlLibfabricRailSelectionPolicy &) = delete;
    nixlLibfabricRailSelectionPolicy &
    operator=(const nixlLibfabricRailSelectionPolicy &) = delete;

    /**
     * @brief Loads the policy from custom engine configuration.
     * @param rail_manager The rail manager.
     * @return True if succeeded.
     */
    virtual bool
    load(nixlLibfabricRailManager &rail_manager) = 0;

    /**
     * @brief Selects a set of rails for memory registration.
     * @param buffer The memory buffer for which data rails are to be selected.
     * @param[out] selected_rails The resulting selected rail (index list).
     * @return True if succeeded.
     */
    virtual bool
    selectRails(void *buffer, std::vector<size_t> &selected_rails) = 0;

protected:
    nixlLibfabricRailSelectionPolicy() {}
};

/** Central manager for multi-rail RDMA operations with topology awareness */
class nixlLibfabricRailManager {
public:
    /** Initialize rail manager with topology discovery and create rails based on available
     * network devices
     * @param striping_threshold Size threshold for enabling multi-rail striping
     * @param custom_params Backend parameters read during topology discovery
     * @throws std::runtime_error if initialization fails
     */
    nixlLibfabricRailManager(size_t striping_threshold,
                             const nixl_b_params_t &custom_params = nixl_b_params_t());
    /** Destroy rail manager and cleanup all resources */
    ~nixlLibfabricRailManager();

    /**
     * @brief Initialize rail manager with provided configuration.
     * @param custom_params Custom configuration parameters from engine.
     * @return NIXL_SUCCESS on success, error code on failure
     *
     * @note Currently the following parameters can be passed in the parameter map to control the
     * behavior of the rail manager:
     *
     * - max_bw_per_dram_seg (matching environment variable NIXL_LIBFABRIC_MAX_BW_PER_DRAM_SEG):
     * Controls the bandwidth limit on DRAM_SEG memory type buffers per NUMA node. Specified in
     * decimal Gbps, as multiples of 10^9 (e.g. 100, 200, etc.). If passed as key-value pair to the
     * custom parameter map, the value should be passed as a string that can be parsed as integer
     * (e.g. {"max_bw_per_dram_seg", "100"}). If not specified, then computed as the maximum
     * possible bandwidth that would not saturate the topmost PCIe bridge/switch devices of the NUMA
     * node of the origin buffer. This value (whether computed or provided by user) is converted to
     * rail count limit and used in NUMA-aware rail selection policy for DRAM_SEG, in order to limit
     * the number of rails used for this memory type. Rail selection is also limited to NUMA node of
     * the origin buffer. If user override exceeds the total topmost PCIe switch capacity of the
     * NUMA node, then rail selection spills over to additional rails on the PCI switches of the
     * NUMA node, and subsequently, if still not reaching user-specified limit, spills over to
     * adjacent NUMA nodes if required. If user override exceeds total machine network capacity,
     * then all rails will be used for DRAM_SEG memory type.
     *
     * - striping_threshold (matching environment variable NIXL_LIBFABRIC_STRIPING_THRESHOLD):
     * Transfer size in bytes from which a transfer is split across all the rails selected for its
     * buffer, instead of being posted on one of them. If not specified, the value given to the
     * constructor is used.
     */
    nixl_status_t
    init(const nixl_b_params_t &custom_params);

    // Rail management
    /** Create rails for high-bandwidth transfers (one per EFA device)
     * @param efa_devices List of EFA device names to create rails on
     * @param provider_name Provider name ("efa" or "efa-direct")
     * @return NIXL_SUCCESS on success, error code on failure
     */
    nixl_status_t
    createRails(const std::vector<std::string> &efa_devices, const std::string &provider_name);

    // Access rails
    /** Get reference to rail by ID */
    nixlLibfabricRail &
    getRail(size_t rail_id) {
        return *rails_[rail_id];
    }

    /** Get const reference to rail by ID */
    const nixlLibfabricRail &
    getRail(size_t rail_id) const {
        return *rails_[rail_id];
    }

    /** Get total number of rails */
    size_t
    getNumRails() const {
        return rails_.size();
    }

    /** Number of EQs, one per fabric name among the rails */
    size_t
    getNumEqs() const {
        return eqs_.size();
    }

    /** Read every EQ once, as one tick of the EQ poller does. Returns the entries read. */
    size_t
    drainEventQueues();

    /** One fabric and EQ per fabric name, shared by every rail whose fi_info reports that
     *  name: one on EFA, one per subnet on tcp. Each rail opens its domain on the fabric and
     *  binds its endpoint to the EQ. */
    struct FabricEq {
        std::string fabric_name;
        std::string provider;
        // EFA writes the EQ only for errors it can't report on the CQ, so any entry is fatal.
        // Other providers' entries are logged only.
        bool abort_on_event = false;
        struct fid_fabric *fabric = nullptr;
        struct fid_eq *eq = nullptr; // nullptr if it couldn't be opened: rails run without one

        /** Opens a fabric from info's fabric_attr and an EQ on it. Throws if the fabric can't
         *  be opened; if only the EQ can't, logs and keeps the fabric without one. */
        FabricEq(const struct fi_info &info, const std::string &provider_name);
        FabricEq(const FabricEq &) = delete;
        FabricEq &
        operator=(const FabricEq &) = delete;
        /** Final drain (aborts on EFA), then closes the EQ and the fabric. The rails on the
         *  fabric must be destroyed first, or fi_close fails with -FI_EBUSY. */
        ~FabricEq();

        /** Reads and logs up to NIXL_LIBFABRIC_EQ_BATCH_SIZE entries; returns how many were
         *  read (0 without an EQ). On EFA aborts when any was read. Takes no rail lock: the
         *  EQ has its own, so this is safe while other threads use the endpoints and CQs. */
        size_t
        drain();
    };

    /** Round-robin index of a descriptor into a selection array of `count` entries.
     * batch_write groups NIXL_LIBFABRIC_FI_MORE_BATCH_SIZE consecutive descriptors per entry.
     * The FI_MORE flush precompute and the rail selection must agree, so both call this. */
    static size_t
    railSelectionIndex(size_t base_offset, int desc_idx, bool batch_write, size_t count) {
        const size_t rr_idx = batch_write ?
            (base_offset + static_cast<size_t>(desc_idx) / NIXL_LIBFABRIC_FI_MORE_BATCH_SIZE) :
            (base_offset + static_cast<size_t>(desc_idx));
        return rr_idx % count;
    }

    // Memory registration management
    /** Register memory with topology-aware rail selection based on memory type and location
     * @param buffer Memory buffer to register
     * @param length Buffer size in bytes
     * @param mem_type Memory type (DRAM_SEG or VRAM_SEG)
     * @param device_id Device ID (used for VRAM_SEG, ignored for DRAM_SEG)
     * @param device_pci_bus_id PCI bus ID for VRAM device (queried in backend layer), empty for
     * DRAM
     * @param mr_list_out Memory registration handles, indexed by rail ID
     * @param key_list_out Remote access keys, indexed by rail ID
     * @param selected_rails_out List of rail IDs where memory was registered
     * @return NIXL_SUCCESS on success, error code on failure
     */
    nixl_status_t
    registerMemory(void *buffer,
                   size_t length,
                   nixl_mem_t mem_type,
                   int device_id,
                   const std::string &device_pci_bus_id,
                   std::vector<struct fid_mr *> &mr_list_out,
                   std::vector<uint64_t> &key_list_out,
                   std::vector<size_t> &selected_rails_out);
    /** Deregister memory from specified rails
     * @param selected_rails List of rail IDs to deregister from
     * @param mr_list Memory registration handles to deregister
     * @param mem_type Memory type the buffer was registered with
     * @param device_id Device ID the buffer was registered with
     * @return NIXL_SUCCESS on success, error code on failure
     */
    nixl_status_t
    deregisterMemory(const std::vector<size_t> &selected_rails,
                     const std::vector<struct fid_mr *> &mr_list,
                     nixl_mem_t mem_type,
                     int device_id);

    // Connection Management APIs
    /** Insert addresses into address vectors for all rails
     * @param endpoints Remote endpoint addresses to insert
     * @param agent_idx Local index of the agent owning these endpoints, for sender lookup
     * @param fi_addrs_out Libfabric address handles for inserted endpoints,
     *                     indexed by local rail id.
     * @param ep_names_out Local endpoint names for reference
     * @return NIXL_SUCCESS on success, error code on failure
     */
    nixl_status_t
    insertAllAddresses(const std::vector<std::array<char, LF_EP_NAME_MAX_LEN>> &endpoints,
                       uint32_t agent_idx,
                       std::unordered_map<size_t, std::vector<fi_addr_t>> &fi_addrs_out,
                       std::vector<char *> &ep_names_out);
    /** Clean up connection resources for rails
     * @param fi_addrs_to_remove Libfabric addresses to remove
     * @return NIXL_SUCCESS on success, error code on failure
     */
    nixl_status_t
    cleanupConnection(const std::vector<fi_addr_t> &fi_addrs_to_remove);

    /** Single-pass transfer preparation and submission with automatic striping/round-robin
     * @param op_type Operation type (WRITE or READ)
     * @param local_addr Local memory address
     * @param transfer_size Total transfer size
     * @param remote_target_addr Remote memory target address (where to read/write)
     * @param remote_registered_base Remote registered buffer base address (for offset calculation)
     * @param selected_rails Rails to use for the transfer
     * @param local_mrs Local memory registrations
     * @param remote_keys Remote access keys
     * @param remote_selected_endpoints Selected remote endpoints, where remote keys are registered
     * @param dest_addrs Destination addresses for each rail
     * @param xfer_id Transfer ID for tracking
     * @param remote_cq_data WRITE only: post with FI_REMOTE_CQ_DATA and xfer_id as immediate data,
     *        so the target counts the write towards the transfer's notification
     * @param completion_callback Callback for completion notification
     * @param submitted_count_out Number of requests successfully submitted
     * @param desc_idx Index of current descriptor within the transfer
     * @param base_offset Pre-reserved round-robin offset from reserveBaseOffset()
     * @param apply_fi_more Precomputed by the caller: true keeps a non-striped WRITE batched
     *        (posted with FI_MORE); false flushes the rail's batch. The caller passes false for
     *        a rail's last post and when a batch reaches NIXL_LIBFABRIC_FI_MORE_BATCH_SIZE.
     *        Defaults to false so an unmarked descriptor flushes safely.
     * @param device_id Device id when multi-GPU is enabled.
     * @param is_cuda_device Specifies whether this is CUDA-VRAM transfer.
     * @param write_batch Progress-thread-off only: when non-null, a non-striped WRITE is
     *        prepared now but posted when its FI_MORE group ends (apply_fi_more false), when
     *        the next write goes to another rail, or by flushWriteBatch(). submitted_count_out
     *        then counts the writes actually posted during this call.
     * @return NIXL_SUCCESS on success, error code on failure
     */
    nixl_status_t
    prepareAndSubmitTransfer(nixlLibfabricReq::OpType op_type,
                             void *local_addr,
                             size_t transfer_size,
                             uint64_t remote_target_addr,
                             uint64_t remote_registered_base,
                             const std::vector<size_t> &selected_rails,
                             const std::vector<struct fid_mr *> &local_mrs,
                             const std::vector<uint64_t> &remote_keys,
                             const std::vector<size_t> &remote_selected_endpoints,
                             const std::unordered_map<size_t, std::vector<fi_addr_t>> &dest_addrs,
                             uint16_t xfer_id,
                             bool remote_cq_data,
                             std::function<void(nixl_status_t)> completion_callback,
                             size_t &submitted_count_out,
                             int desc_idx,
                             size_t base_offset,
                             bool apply_fi_more = false,
                             int device_id = -1,
                             bool is_cuda_vram = false,
                             nixlLibfabricWriteBatch *write_batch = nullptr);

    /** Post every write held in @p batch and empty it.
     * @param posted_out Number of writes posted. On failure the unposted requests are released.
     */
    nixl_status_t
    flushWriteBatch(nixlLibfabricWriteBatch &batch, size_t &posted_out);

    /** Release the requests of every unposted write in @p batch and empty it (error paths). */
    void
    discardWriteBatch(nixlLibfabricWriteBatch &batch);

    void
    deferTransferRequest(nixlLibfabricReq::OpType op_type,
                         uint64_t imm_data,
                         uint64_t fi_flags,
                         fi_addr_t dest_addr,
                         int device_id,
                         bool is_cuda_vram,
                         size_t rail_id,
                         nixlLibfabricReq *req);

    /** Reserve a base offset for a transfer to ensure stable rail assignment
     *  across all descriptors in the transfer. Call once per postXfer. */
    size_t
    reserveBaseOffset();

    /** True when a transfer of this size across this many rails is striped (split across the
     *  rails) rather than posted on a single rail. A transfer smaller than the rail count is
     *  never striped, because it cannot give every rail a chunk.
     * @param transfer_size Size of the transfer in bytes
     * @param rail_count Number of rails selected for the transfer
     */
    bool
    usesStriping(size_t transfer_size, size_t rail_count) const {
        return transfer_size >= striping_threshold_ && rail_count > 1 &&
            transfer_size >= rail_count;
    }

    // Control Message APIs
    /** Control message types for rail communication */
    enum class ControlMessageType : int {
        NOTIFICATION, ///< User notification message
        HANDSHAKE, ///< Peer-idx assignment (NIXL_LIBFABRIC_MSG_HANDSHAKE)
        XFER_ERROR, ///< Batch had unpostable writes (NIXL_LIBFABRIC_MSG_XFER_ERROR)
    };
    /** Send control message via control rail
     * @param msg_type Type of control message
     * @param req Control request with data buffer
     * @param dest_addr Destination address
     * @param completion_callback Optional completion callback
     * @return NIXL_SUCCESS on success, error code on failure
     */
    nixl_status_t
    postControlMessage(ControlMessageType msg_type,
                       nixlLibfabricReq *req,
                       fi_addr_t dest_addr,
                       std::function<void(nixl_status_t)> completion_callback = nullptr);
    // Progress APIs
    /** How progressActiveRails() handles the calling thread's current CUDA device */
    enum class ProgressCudaDevice {
        /** Before progressing each rail, make the CUDA device of the VRAM registered on it
         *  current, and leave it current. For threads NIXL owns (the progress thread). */
        Set,
        /** Like Set, then restore the caller's CUDA context before returning. For progress
         *  driven from an application thread (progress thread disabled). */
        SetAndRestore,
    };

    /** Process completions on active rails only (optimized for CPU overhead)
     * @param cuda_device  see ProgressCudaDevice. Same-host RMA through the shm peer provider
     *                     runs CUDA IPC copies inside CQ progress, on the current CUDA device.
     * @return NIXL_SUCCESS if completions processed, NIXL_IN_PROG if none, error on failure
     */
    nixl_status_t
    progressActiveRails(ProgressCudaDevice cuda_device);

    /** Validate that all rails are properly initialized
     * @return NIXL_SUCCESS if all rails initialized, error code otherwise
     */
    nixl_status_t
    validateAllRailsInitialized();

    // Active Rail Management APIs
    /** Increment active reference count on a rail */
    void
    incRailActive(size_t rail_id);

    /** Decrement active reference count on a rail; rail becomes inactive when count reaches zero */
    void
    decRailActive(size_t rail_id);

    /** Clear all active rail markings */
    void
    clearActiveRails();

    /** Get count of currently active rails */
    size_t
    getActiveRailCount() const;

    // Memory Descriptor APIs
    /** Get memory descriptor for specified rail and MR */
    struct fid_mr *
    getMemoryDescriptor(size_t rail_id, struct fid_mr *mr);

    // SerDes-based Memory Key Serialization
    /** Serialize memory keys and buffer address for remote access
     * @param keys Remote access keys for all rails
     * @param buffer Memory buffer address
     * @param str Serialized data string
     * @return NIXL_SUCCESS on success, error code on failure
     */
    nixl_status_t
    serializeMemoryKeys(const std::vector<uint64_t> &keys, void *buffer, std::string &str) const;
    /** Deserialize memory keys and remote address
     * @param serialized_data Serialized memory information
     * @param num_keys Number of keys
     * @param keys_out Remote access keys for all rails
     * @param remote_addr_out Remote buffer address
     * @return NIXL_SUCCESS on success, error code on failure
     */
    nixl_status_t
    deserializeMemoryKeys(const std::string &serialized_data,
                          const size_t num_keys,
                          std::vector<uint64_t> &keys_out,
                          uint64_t &remote_addr_out) const;
    // SerDes-based Connection Info Serialization
    /** Serialize connection information for all rails
     * @param user_prefix Prefix for serialization keys (e.g., "src" or "dest")
     * @param str Serialized connection information
     * @return NIXL_SUCCESS on success, error code on failure
     */
    nixl_status_t
    serializeConnectionInfo(const std::string &user_prefix, std::string &str) const;
    /** Deserialize connection information for all rails
     * @param user_prefix Prefix used during serialization
     * @param serialized_data Serialized connection information
     * @param data_endpoints_out Rail endpoint addresses
     * @return NIXL_SUCCESS on success, error code on failure
     */
    nixl_status_t
    deserializeConnectionInfo(
        const std::string &user_prefix,
        const std::string &serialized_data,
        std::vector<std::array<char, LF_EP_NAME_MAX_LEN>> &data_endpoints_out) const;

    const nixlLibfabricTopology *
    getTopology() const {
        return topology.get();
    }

    /**
     * @brief Retrieves the rail selection policy in use for DRAM_SEG memory type.
     * @return The rail selection policy.
     */
    const std::unique_ptr<nixlLibfabricRailSelectionPolicy> &
    getDramRailSelectionPolicy() const {
        return dram_rail_selection_policy_;
    }

    /** Get the system's runtime type.
     * @return fi_hmem_iface runtime type (CUDA, NEURON, or SYSTEM)
     */
    fi_hmem_iface
    getRuntime() const;

private:
    /** Whether a registration of mem_type on device_id is counted in the rails' VRAM device
     *  tracking (nixlLibfabricRail::addVramDevice) */
    bool
    tracksVramDevice(nixl_mem_t mem_type, int device_id) const;

    size_t striping_threshold_;

    /** Mapping type that a VRAM registration requests when it exports a CUDA dmabuf. Auto
     * takes a per-NIC verdict from the PCIe-path topology; ForcePcie and ForceDefault request
     * the PCIe (BAR1) mapping and the platform default mapping on every device; Off registers
     * by virtual address. init() sets the mode from the dmabuf_mapping parameter. */
    enum class DmabufMappingMode { Auto, ForcePcie, ForceDefault, Off };
    DmabufMappingMode dmabuf_mapping_mode_ = DmabufMappingMode::Auto;
    // Whether the loaded libfabric's EFA provider bounds GDRCopy copies out of device memory by
    // message size (libfabric 2.8 and later)
    bool efa_bounds_gdrcopy_from_hmem_ = false;
    // Per rail: whether a CUDA registration registers by virtual address instead of exporting
    // a dmabuf (cudaAutoRegistersByVirtualAddress). Its inputs are fixed once init() has set
    // the mapping mode, so init() computes it once instead of every registration doing so.
    std::vector<bool> auto_registers_cuda_by_va_;

    void
    updateAutoRegistersCudaByVa();

    // Before init() has computed the flags, a rail keeps the dmabuf choice the topology makes
    [[nodiscard]] bool
    autoRegistersCudaByVa(size_t rail_idx) const {
        return rail_idx < auto_registers_cuda_by_va_.size() && auto_registers_cuda_by_va_[rail_idx];
    }

    // System runtime type (determined once at initialization)
    fi_hmem_iface runtime_;

    // Declared before rails_, so the rails are destroyed first even when a constructor throws
    std::vector<std::unique_ptr<FabricEq>> eqs_;

    // Rail allocation
    std::vector<std::unique_ptr<nixlLibfabricRail>> rails_;

    // Returns the fabric and EQ for info's fabric name, opening them on first use. The EQ is
    // nullptr if it couldn't be opened.
    std::pair<struct fid_fabric *, struct fid_eq *>
    getFabric(const struct fi_info &info, const std::string &provider_name);

    // Reads every EQ every NIXL_LIBFABRIC_EQ_POLL_INTERVAL_MS, independently of CQ progress:
    // EFA can write the EQ from calls other than fi_cq_readfrom(). Started at the end of the
    // constructor, joined in the destructor before rails_ is destroyed. rails_ and eqs_ must
    // not change while it runs.
    std::jthread eq_poller_;

    void
    eqPollerLoop(std::stop_token stop);

    size_t num_rails_;

    std::unique_ptr<nixlLibfabricTopology> topology;

    // EFA device to rail mapping
    std::unordered_map<std::string, size_t> efa_device_to_rail_map;

    // active rails with reference counting (always positive)
    std::unordered_map<size_t, size_t> active_rails_;
    mutable std::mutex active_rails_mutex_;

    // rail selection policy for DRAM memory type
    std::unique_ptr<nixlLibfabricRailSelectionPolicy> dram_rail_selection_policy_;

    // get rail count limit for DRAM memory type, either computed or from user
    bool
    getDramRailLimit(const nixl_b_params_t &custom_params,
                     size_t &max_bw,
                     size_t &max_rails,
                     size_t &recommended_rails);

    // Internal rail selection method
    std::vector<size_t>
    selectRailsForMemory(void *mem_addr,
                         nixl_mem_t mem_type,
                         int device_id,
                         const std::string &pci_bus_id = "") const;

    // Helper functions for connection SerDes
    void
    serializeRailEndpoints(nixlSerDes &ser_des, const std::string &key_prefix) const;
    nixl_status_t
    deserializeRailEndpoints(
        nixlSerDes &ser_des,
        const std::string &key_prefix,
        std::vector<std::array<char, LF_EP_NAME_MAX_LEN>> &endpoints_out) const;
};

#endif // NIXL_SRC_UTILS_LIBFABRIC_LIBFABRIC_RAIL_MANAGER_H
