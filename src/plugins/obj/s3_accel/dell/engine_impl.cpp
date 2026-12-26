/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "engine_impl.h"
#include "client.h"
#include "rdma_interface.h"
#include "common/nixl_log.h"
#include <absl/strings/str_format.h>
#include <memory>
#include <future>
#include <optional>
#include <vector>
#include <chrono>
#include <algorithm>

#include "obj_engine_registry.h"

namespace {

objAccelEngineRegistrar reg_dell(
    "dell",
    [](const nixlBackendInitParams *p) { return std::make_unique<S3DellObsObjEngineImpl>(p); },
    [](const nixlBackendInitParams *p, std::shared_ptr<iS3Client> s3, std::shared_ptr<iS3Client>) {
        return std::make_unique<S3DellObsObjEngineImpl>(p, std::move(s3));
    });

/**
 * RDMA context structure for cuObject operations.
 */
typedef struct rdma_ctx {
    /// RDMA descriptor string
    std::string rdma_desc;
} rdma_ctx_t;

/**
 * Validate parameters for prepXfer operation.
 * Ensures operation type, memory types, and descriptor counts are valid.
 *
 * @param operation Transfer operation type
 * @param local Local memory descriptor list
 * @param remote Remote memory descriptor list
 * @param remote_agent Remote agent identifier
 * @param local_agent Local agent identifier
 * @return true if parameters are valid, false otherwise
 */
bool
isValidPrepXferParams(const nixl_xfer_op_t &operation,
                      const nixl_meta_dlist_t &local,
                      const nixl_meta_dlist_t &remote,
                      const std::string &remote_agent,
                      const std::string &local_agent) {
    if (operation != NIXL_WRITE && operation != NIXL_READ) {
        NIXL_ERROR << absl::StrFormat("Error: Invalid operation type: %d", operation);
        return false;
    }

    if (remote_agent != local_agent) {
        NIXL_WARN << absl::StrFormat(
            "Warning: Remote agent doesn't match the requesting agent (%s). Got %s",
            local_agent,
            remote_agent);
    }

    if ((local.getType() != DRAM_SEG) && (local.getType() != VRAM_SEG)) {
        NIXL_ERROR << absl::StrFormat(
            "Error: Local memory type must be VRAM_SEG or DRAM_SEG, got %d", local.getType());
        return false;
    }

    if (remote.getType() != OBJ_SEG) {
        NIXL_ERROR << absl::StrFormat("Error: Remote memory type must be OBJ_SEG, got %d",
                                      remote.getType());
        return false;
    }

    if (local.descCount() != remote.descCount()) {
        NIXL_ERROR << absl::StrFormat(
            "Error: Local and remote descriptor counts must match. Got %d local, %d remote",
            local.descCount(),
            remote.descCount());
        return false;
    }

    return true;
}

/**
 * Transfer request handle for ObjectScale operations.
 * Contains information needed for RDMA-accelerated S3 transfers.
 */
class obsObjTransferRequestH {
public:
    /// Memory address for transfer
    uintptr_t addr;
    /// Size of data to transfer
    size_t size;
    /// Offset within object
    size_t offset;
    /// RDMA descriptor for acceleration
    std::string rdma_desc;
    /// Object key in S3
    std::string obj_key;
    /// RDMA context for async operations
    rdma_ctx_t ctx;

    /**
     * Default constructor - initializes all fields to zero/empty.
     */
    obsObjTransferRequestH() : addr(0), size(0), offset(0), rdma_desc(""), obj_key("") {}

    /**
     * Constructor with basic transfer parameters.
     *
     * @param a Memory address
     * @param s Size of transfer
     * @param off Offset within object
     */
    obsObjTransferRequestH(uintptr_t a, size_t s, size_t off)
        : addr(a),
          size(s),
          offset(off),
          rdma_desc(""),
          obj_key("") {}

    ~obsObjTransferRequestH() = default;
};

/**
 * Backend request handle for ObjectScale operations.
 * Manages multiple transfer requests and their completion status.
 */
class nixlObsObjBackendReqH : public nixlBackendReqH {
public:
    /// Vector of transfer requests
    std::vector<obsObjTransferRequestH> reqs_;
    /// Futures for tracking completion status
    std::vector<std::future<nixl_status_t>> statusFutures_;
    /// First error observed while waiting for all in-flight futures to finish
    nixl_status_t firstError_ = NIXL_SUCCESS;

    /**
     * Default constructor.
     */
    nixlObsObjBackendReqH() = default;

    /**
     * Destructor.
     */
    ~nixlObsObjBackendReqH() = default;

    /**
     * Get the overall status of all transfer requests.
     * Reaps ready futures, retains the first error encountered, and keeps
     * returning NIXL_IN_PROG until every in-flight operation finishes so caller
     * buffers are not reused or unmapped while transfers are still active.
     *
     * @return NIXL_IN_PROG if any are pending, first error seen if any failed,
     *         or NIXL_SUCCESS if all complete successfully
     */
    nixl_status_t
    getOverallStatus() {
        auto write_it = statusFutures_.begin();
        for (auto it = statusFutures_.begin(); it != statusFutures_.end(); ++it) {
            if (it->wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                auto current_status = it->get();
                if (current_status != NIXL_SUCCESS && firstError_ == NIXL_SUCCESS) {
                    firstError_ = current_status;
                }
            } else {
                if (write_it != it) {
                    *write_it = std::move(*it);
                }
                ++write_it;
            }
        }
        statusFutures_.erase(write_it, statusFutures_.end());
        if (!statusFutures_.empty()) {
            return NIXL_IN_PROG;
        }
        return firstError_;
    }
};

/**
 * Metadata for ObjectScale operations.
 * Contains information about registered memory regions.
 */
class nixlObsObjMetadata : public nixlBackendMD {
public:
    /**
     * Constructor for object segments.
     *
     * @param nixl_mem Memory type
     * @param dev_id Device ID
     * @param obj_key Object key in S3
     */
    nixlObsObjMetadata(nixl_mem_t nixl_mem, uint64_t dev_id, std::string obj_key)
        : nixlBackendMD(true),
          nixlMem(nixl_mem),
          devId(dev_id),
          objKey(obj_key),
          localAddr(0) {}

    /**
     * Constructor for memory segments (DRAM/VRAM).
     *
     * @param nixl_mem Memory type
     * @param addr Local memory address
     */
    nixlObsObjMetadata(nixl_mem_t nixl_mem, uintptr_t addr)
        : nixlBackendMD(true),
          nixlMem(nixl_mem),
          devId(0),
          objKey(""),
          localAddr(addr) {}

    ~nixlObsObjMetadata() = default;

    /// NIXL memory type
    nixl_mem_t nixlMem;
    /// Device ID for object segments
    uint64_t devId;
    /// Object key in S3
    std::string objKey;
    /// Local memory address
    uintptr_t localAddr;
};

/**
 * cuObject get callback function.
 * Extracts RDMA descriptor from cuFile RDMA info and stores it in context.
 *
 * @param handle cuObject handle
 * @param buf Buffer to fill (unused in this implementation)
 * @param size Size of data (unused in this implementation)
 * @param offset Offset within object (unused in this implementation)
 * @param infop RDMA info containing descriptor
 * @return 0 on success
 */
static ssize_t
objectGet(const void *handle,
          char *buf,
          size_t size,
          loff_t offset,
          const cufileRDMAInfo_t *infop) {
    if (infop == nullptr || infop->desc_str == nullptr) {
        NIXL_ERROR << "objectGet: infop or infop->desc_str is null";
        return -EINVAL;
    }

    void *ctx = cuObjClient::getCtx(handle);
    if (ctx == nullptr) {
        NIXL_ERROR << "objectGet: context is null";
        return -EINVAL;
    }
    NIXL_DEBUG << "objectGet: handle=" << handle << ", buf=" << static_cast<const void *>(buf)
               << ", size=" << size << ", offset=" << offset << ", infop=" << infop;
    rdma_ctx_t *rctx = static_cast<rdma_ctx_t *>(ctx);
    rctx->rdma_desc = infop->desc_str;
    return 0;
}

/**
 * cuObject put callback function.
 * Extracts RDMA descriptor from cuFile RDMA info and stores it in context.
 *
 * @param handle cuObject handle
 * @param buf Buffer containing data (unused in this implementation)
 * @param size Size of data (unused in this implementation)
 * @param offset Offset within object (unused in this implementation)
 * @param infop RDMA info containing descriptor
 * @return 0 on success
 */
static ssize_t
objectPut(const void *handle,
          const char *buf,
          size_t size,
          loff_t offset,
          const cufileRDMAInfo_t *infop) {
    if (infop == nullptr || infop->desc_str == nullptr) {
        NIXL_ERROR << "objectPut: infop or infop->desc_str is null";
        return -EINVAL;
    }

    void *ctx = cuObjClient::getCtx(handle);
    if (ctx == nullptr) {
        NIXL_ERROR << "objectPut: context is null";
        return -EINVAL;
    }
    NIXL_DEBUG << "objectPut: handle=" << handle << ", buf=" << static_cast<const void *>(buf)
               << ", size=" << size << ", offset=" << offset << ", infop=" << infop;
    rdma_ctx_t *rctx = static_cast<rdma_ctx_t *>(ctx);
    rctx->rdma_desc = infop->desc_str;
    return 0;
}

/// cuObject I/O operations for ObjectScale
CUObjIOOps obs_ops = {.get = objectGet, .put = objectPut};
} // namespace

/**
 * Constructor for S3DellObsObjEngineImpl.
 * Initializes the S3 Dell ObjectScale engine with both S3 client and cuObject client.
 *
 * @param init_params Backend initialization parameters containing custom S3 configuration
 */
S3DellObsObjEngineImpl::S3DellObsObjEngineImpl(const nixlBackendInitParams *init_params)
    : S3AccelObjEngineImpl(init_params) {
    // Disable SDK response checksum validation by default for RDMA. RDMA GET
    // responses have an empty HTTP body (Content-Length: 0) with data delivered
    // out-of-band, so SDK body-checksum validation always fails when the server
    // returns checksum headers. Transport integrity is ensured by RoCEv2 iCRC.
    // emplace() preserves any user-provided override.
    nixl_b_params_t *params_to_use = init_params->customParams;
    nixl_b_params_t local_params;
    if (!init_params->customParams) {
        local_params["resp_checksum"] = "required";
        params_to_use = &local_params;
    } else {
        init_params->customParams->emplace("resp_checksum", "required");
    }
    s3Client_ = std::make_shared<awsS3DellObsClient>(params_to_use, executor_);
    NIXL_INFO << "Object storage backend initialized with S3 Dell ObjectScale client";

    cuClient_ = std::make_shared<cuObjClient>(obs_ops, CUOBJ_PROTO_RDMA_DC_V1);
    if (!cuClient_->isConnected()) {
        NIXL_ERROR << "CUObjClient failed to connect.";
        return;
    }
}

/**
 * Constructor for S3DellObsObjEngineImpl with injected S3 client.
 * Used primarily for testing with mock S3 clients.
 *
 * @param init_params Backend initialization parameters
 * @param s3_client Pre-configured S3 client (can be mock for testing)
 */
S3DellObsObjEngineImpl::S3DellObsObjEngineImpl(const nixlBackendInitParams *init_params,
                                               std::shared_ptr<iS3Client> s3_client)
    : S3AccelObjEngineImpl(init_params, s3_client) {
    // See primary constructor for rationale.
    nixl_b_params_t *params_to_use = init_params->customParams;
    nixl_b_params_t local_params;
    if (!init_params->customParams) {
        local_params["resp_checksum"] = "required";
        params_to_use = &local_params;
    } else {
        init_params->customParams->emplace("resp_checksum", "required");
    }
    // Use the injected client if provided, otherwise create a new one
    if (s3_client) {
        s3Client_ = s3_client; // Use the injected mock client for testing
    } else {
        s3Client_ = std::make_shared<awsS3DellObsClient>(params_to_use, executor_);
    }

    NIXL_INFO << "Object storage backend initialized with S3 Dell ObjectScale client";

    cuClient_ = std::make_shared<cuObjClient>(obs_ops, CUOBJ_PROTO_RDMA_DC_V1);
    if (!cuClient_->isConnected()) {
        NIXL_ERROR << "CUObjClient failed to connect.";
        return;
    }
}

/**
 * Register memory with the backend for RDMA operations.
 * Supports OBJ_SEG, DRAM_SEG, and VRAM_SEG memory types.
 * For OBJ_SEG, creates object metadata and maps device ID to object key.
 * For DRAM_SEG/VRAM_SEG, obtains cuObject descriptor for the memory region.
 *
 * @param mem Memory blob descriptor containing address, length, device ID, and metadata
 * @param nixl_mem Memory type (OBJ_SEG, DRAM_SEG, or VRAM_SEG)
 * @param out Output backend metadata handle
 * @return NIXL_SUCCESS on success, NIXL_ERR_INVALID_PARAM if the OBJ devId is already registered,
 * NIXL_ERR_BACKEND on cuObject failure, or NIXL_ERR_NOT_SUPPORTED for unsupported memory types
 */
nixl_status_t
S3DellObsObjEngineImpl::registerMem(const nixlBlobDesc &mem,
                                    const nixl_mem_t &nixl_mem,
                                    nixlBackendMD *&out) {
    if (!cuClient_->isConnected()) {
        NIXL_ERROR << "CUObjClient is not connected.";
        return NIXL_ERR_BACKEND;
    }

    auto supported_mems = {OBJ_SEG, DRAM_SEG, VRAM_SEG};
    if (std::find(supported_mems.begin(), supported_mems.end(), nixl_mem) == supported_mems.end()) {
        return NIXL_ERR_NOT_SUPPORTED;
    }

    if (nixl_mem == OBJ_SEG) {
        std::unique_ptr<nixlObsObjMetadata> obj_md = std::make_unique<nixlObsObjMetadata>(
            nixl_mem, mem.devId, mem.metaInfo.empty() ? std::to_string(mem.devId) : mem.metaInfo);
        const bool inserted = devIdToObjKey_.emplace(mem.devId, obj_md->objKey).second;
        if (!inserted) {
            NIXL_ERROR << "OBJ requires a unique devId per object (devId=" << mem.devId
                       << " already registered)";
            return NIXL_ERR_INVALID_PARAM;
        }
        out = obj_md.release();
    } else if ((nixl_mem == DRAM_SEG) || (nixl_mem == VRAM_SEG)) {

        if (mem.len > CUOBJ_MAX_MEMORY_REG_SIZE) {
            NIXL_ERROR << "Memory size too large for cuObject registration: " << mem.len;
            return NIXL_ERR_NOT_SUPPORTED;
        }

        NIXL_DEBUG << "registerMem: addr=" << mem.addr << ", len=" << mem.len
                   << ", nixl_mem=" << nixl_mem;
        std::unique_ptr<nixlObsObjMetadata> mem_md =
            std::make_unique<nixlObsObjMetadata>(nixl_mem, mem.addr);

        cuObjErr_t cuda_status = cuClient_->cuMemObjGetDescriptor((void *)(mem.addr), mem.len);
        if (cuda_status != CU_OBJ_SUCCESS) {
            NIXL_ERROR << "cuMemObjGetDescriptor failed with status: " << cuda_status;
            return NIXL_ERR_BACKEND;
        }
        out = mem_md.release();
    }

    return NIXL_SUCCESS;
}

/**
 * Deregister memory from the backend.
 * Cleans up cuObject descriptors and removes device ID mappings.
 *
 * @param meta Backend metadata handle to deregister
 * @return NIXL_SUCCESS on success, NIXL_ERR_BACKEND on cuObject failure
 */
nixl_status_t
S3DellObsObjEngineImpl::deregisterMem(nixlBackendMD *meta) {
    nixlObsObjMetadata *md = static_cast<nixlObsObjMetadata *>(meta);
    if (md) {
        if (md->nixlMem == OBJ_SEG) {
            std::unique_ptr<nixlObsObjMetadata> obj_md_ptr =
                std::unique_ptr<nixlObsObjMetadata>(md);
            devIdToObjKey_.erase(obj_md_ptr->devId);
        } else if ((md->nixlMem == DRAM_SEG) || (md->nixlMem == VRAM_SEG)) {
            std::unique_ptr<nixlObsObjMetadata> mem_md_ptr =
                std::unique_ptr<nixlObsObjMetadata>(md);
            cuObjErr_t cuda_status =
                cuClient_->cuMemObjPutDescriptor((void *)(mem_md_ptr->localAddr));
            if (cuda_status != CU_OBJ_SUCCESS) {
                NIXL_ERROR << "cuMemObjPutDescriptor failed with status: " << cuda_status;
                // Transfer ownership back to caller since cuObject cleanup failed
                // The nixlObsObjMetadata remains valid for caller to retry or clean up
                mem_md_ptr.release();
                return NIXL_ERR_BACKEND;
            }
        }
    }
    return NIXL_SUCCESS;
}

/**
 * Prepare a transfer operation between local and remote memory.
 * Validates parameters, sets up RDMA contexts using cuObject, and creates
 * transfer request handles for subsequent execution.
 *
 * @param operation Transfer operation (NIXL_READ or NIXL_WRITE)
 * @param local Local memory descriptor list (must be DRAM_SEG or VRAM_SEG)
 * @param remote Remote memory descriptor list (must be OBJ_SEG)
 * @param remote_agent Remote agent identifier
 * @param local_agent Local agent identifier
 * @param handle Output transfer request handle
 * @param opt_args Optional backend arguments (unused)
 * @return NIXL_SUCCESS on success, NIXL_ERR_BACKEND on cuObject failure, NIXL_ERR_INVALID_PARAM on
 * validation failure
 */
nixl_status_t
S3DellObsObjEngineImpl::prepXfer(const nixl_xfer_op_t &operation,
                                 const nixl_meta_dlist_t &local,
                                 const nixl_meta_dlist_t &remote,
                                 const std::string &remote_agent,
                                 const std::string &local_agent,
                                 nixlBackendReqH *&handle,
                                 const nixl_opt_b_args_t *opt_args) const {

    if (!cuClient_->isConnected()) {
        NIXL_ERROR << "CUObjClient is not connected.";
        return NIXL_ERR_BACKEND;
    }

    if (!isValidPrepXferParams(operation, local, remote, remote_agent, local_agent)) {
        return NIXL_ERR_INVALID_PARAM;
    }

    auto req_h = std::make_unique<nixlObsObjBackendReqH>();

    for (int i = 0; i < local.descCount(); ++i) {
        obsObjTransferRequestH req(local[i].addr, local[i].len, remote[i].addr);

        // Validate devId-to-object-key mapping before cuObj operations
        auto obj_key_search = devIdToObjKey_.find(remote[i].devId);
        if (obj_key_search == devIdToObjKey_.end()) {
            NIXL_ERROR << "The object segment key " << remote[i].devId
                       << " is not registered with the backend";
            return NIXL_ERR_INVALID_PARAM;
        }
        req.obj_key = obj_key_search->second;

        if (operation == NIXL_WRITE) {
            ssize_t cuda_status =
                cuClient_->cuObjPut(&req.ctx, (void *)req.addr, req.size, req.offset);
            if (cuda_status < 0) {
                NIXL_ERROR << "cuObjPut failed with status: " << cuda_status;
                return NIXL_ERR_BACKEND;
            }
        } else if (operation == NIXL_READ) {
            ssize_t cuda_status =
                cuClient_->cuObjGet(&req.ctx, (void *)req.addr, req.size, req.offset);
            if (cuda_status < 0) {
                NIXL_ERROR << "cuObjGet failed with status: " << cuda_status;
                return NIXL_ERR_BACKEND;
            }
        }
        req.rdma_desc = req.ctx.rdma_desc;

        req_h->reqs_.push_back(req);
    }

    handle = req_h.release();

    return NIXL_SUCCESS;
}

/**
 * Post a transfer operation for execution.
 * Initiates asynchronous S3 operations with RDMA descriptors obtained
 * from the preparation phase. Uses futures/promises to bridge callback
 * and polling interfaces.
 *
 * @param operation Transfer operation (NIXL_READ or NIXL_WRITE)
 * @param local Local memory descriptor list
 * @param remote Remote memory descriptor list
 * @param remote_agent Remote agent identifier
 * @param handle Transfer request handle from prepXfer
 * @param opt_args Optional backend arguments (unused)
 * @return NIXL_IN_PROG if operation started successfully
 */
nixl_status_t
S3DellObsObjEngineImpl::postXfer(const nixl_xfer_op_t &operation,
                                 const nixl_meta_dlist_t &local,
                                 const nixl_meta_dlist_t &remote,
                                 const std::string &remote_agent,
                                 nixlBackendReqH *&handle,
                                 const nixl_opt_b_args_t *opt_args) const {
    if (handle == nullptr) {
        NIXL_ERROR << "transfer request handle is null";
        return NIXL_ERR_INVALID_PARAM;
    }

    nixlObsObjBackendReqH *req_h = static_cast<nixlObsObjBackendReqH *>(handle);
    if (req_h->statusFutures_.empty()) {
        req_h->firstError_ = NIXL_SUCCESS;
    }

    for (const auto &req : req_h->reqs_) {

        auto status_promise = std::make_shared<std::promise<nixl_status_t>>();
        req_h->statusFutures_.push_back(status_promise->get_future());

        // S3 client interface signals completion via a callback, but NIXL API polls request handle
        // for the status code. Use future/promise pair to bridge the gap.
        // Cast to RDMA-capable client to access RDMA methods
        auto rdmaClient = dynamic_cast<iDellS3RdmaClient *>(s3Client_.get());
        if (!rdmaClient) {
            NIXL_ERROR << "Dell RDMA operations require iDellS3RdmaClient";
            status_promise->set_value(NIXL_ERR_BACKEND);
            return NIXL_IN_PROG;
        }

        if (operation == NIXL_WRITE) {
            rdmaClient->putObjectRdmaAsync(req.obj_key,
                                           req.addr,
                                           req.size,
                                           req.offset,
                                           req.rdma_desc,
                                           [status_promise](bool success) {
                                               status_promise->set_value(
                                                   success ? NIXL_SUCCESS : NIXL_ERR_BACKEND);
                                           });
        } else {
            rdmaClient->getObjectRdmaAsync(req.obj_key,
                                           req.addr,
                                           req.size,
                                           req.offset,
                                           req.rdma_desc,
                                           [status_promise](bool success) {
                                               status_promise->set_value(
                                                   success ? NIXL_SUCCESS : NIXL_ERR_BACKEND);
                                           });
        }
    }

    return NIXL_IN_PROG;
}

/**
 * Check the status of an ongoing transfer operation.
 * Polls the futures associated with the transfer request to determine
 * completion status.
 *
 * @param handle Transfer request handle to check
 * @return NIXL_SUCCESS if completed, NIXL_IN_PROG if ongoing, error code on failure
 */
nixl_status_t
S3DellObsObjEngineImpl::checkXfer(nixlBackendReqH *handle) const {
    if (handle == nullptr) {
        NIXL_ERROR << "transfer request handle is null";
        return NIXL_ERR_INVALID_PARAM;
    }
    nixlObsObjBackendReqH *req_h = static_cast<nixlObsObjBackendReqH *>(handle);
    return req_h->getOverallStatus();
}

/**
 * Release a transfer request handle.
 * Cleans up resources associated with the transfer request.
 *
 * @param handle Transfer request handle to release
 * @return NIXL_SUCCESS on success
 */
nixl_status_t
S3DellObsObjEngineImpl::releaseReqH(nixlBackendReqH *handle) const {
    if (handle == nullptr) {
        NIXL_ERROR << "transfer request handle is null";
        return NIXL_ERR_INVALID_PARAM;
    }
    nixlObsObjBackendReqH *req_h = static_cast<nixlObsObjBackendReqH *>(handle);
    delete req_h;
    return NIXL_SUCCESS;
}

/**
 * Get the S3 client instance.
 *
 * @return Pointer to the S3 client interface
 */
iS3Client *
S3DellObsObjEngineImpl::getClient() const {
    return s3Client_.get();
}
