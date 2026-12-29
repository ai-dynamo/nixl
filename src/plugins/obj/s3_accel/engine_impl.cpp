/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "engine_impl.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <string>

#include "client.h"
#include "object/engine_utils.h"
#include "object/rdma/rdma.h"
#include "obj_engine_registry.h"
#include "common/nixl_log.h"

#ifdef HAVE_CUDA
#include "device/device_ops.h"
#include "device/scoped_active_device.h"
#endif

namespace {

// Registered-memory metadata for the accel engine. It records what to clean up
// on deregister: an OBJ_SEG key mapping, or a DRAM/VRAM buffer pinned for RDMA.
class accelObjMetadata : public nixlBackendMD {
public:
    accelObjMetadata(nixl_mem_t nixl_mem, uint64_t dev_id, std::string obj_key)
        : nixlBackendMD(true),
          nixlMem(nixl_mem),
          devId(dev_id),
          objKey(std::move(obj_key)) {}

    accelObjMetadata(nixl_mem_t nixl_mem, uintptr_t addr)
        : nixlBackendMD(true),
          nixlMem(nixl_mem),
          localAddr(addr),
          rdmaRegistered(true) {}

    ~accelObjMetadata() = default;

    nixl_mem_t nixlMem;
    uint64_t devId = 0;
    std::string objKey;
    uintptr_t localAddr = 0;
    bool rdmaRegistered = false;
};

// Register the standard-S3 engine as the default accelerated engine; the
// registry resolves a missing `type` to it, so `accelerated=true` with no type
// lands here too.
objAccelEngineRegistrar reg_s3_accel(
    default_accel_engine_type,
    [](const nixlBackendInitParams *p) { return std::make_unique<S3AccelObjEngineImpl>(p); },
    [](const nixlBackendInitParams *p, std::shared_ptr<iS3Client> s3, std::shared_ptr<iS3Client>) {
        return std::make_unique<S3AccelObjEngineImpl>(p, std::move(s3));
    });

} // namespace

S3AccelObjEngineImpl::S3AccelObjEngineImpl(const nixlBackendInitParams *init_params)
    : DefaultObjEngineImpl(init_params) {
    s3Client_ = std::make_shared<awsS3AccelClient>(init_params->customParams, executor_);
    NIXL_INFO << "Object storage backend initialized with S3 Accel client";
}

S3AccelObjEngineImpl::S3AccelObjEngineImpl(const nixlBackendInitParams *init_params,
                                           std::shared_ptr<iS3Client> s3_client)
    : DefaultObjEngineImpl(init_params, s3_client, nullptr) {
    if (!s3_client) {
        s3Client_ = std::make_shared<awsS3AccelClient>(init_params->customParams, executor_);
    }
    NIXL_INFO << "Object storage backend initialized with S3 Accel client (injected)";
}

iS3Client *
S3AccelObjEngineImpl::getClient() const {
    return s3Client_.get();
}

bool
S3AccelObjEngineImpl::rdmaEngReady() const {
    const auto *client = dynamic_cast<const awsS3AccelClient *>(s3Client_.get());
    return client != nullptr && client->supportsRdma();
}

nixl_mem_list_t
S3AccelObjEngineImpl::getSupportedMems() const {
    // VRAM_SEG (GPU-direct) is advertised only when the RDMA fast path is ready,
    // so a GPU pointer can never reach the HTTP path.
    if (rdmaEngReady()) {
        return {DRAM_SEG, OBJ_SEG, VRAM_SEG};
    }
    return {DRAM_SEG, OBJ_SEG};
}

nixl_status_t
S3AccelObjEngineImpl::registerMem(const nixlBlobDesc &mem,
                                  const nixl_mem_t &nixl_mem,
                                  nixlBackendMD *&out) {
    const nixl_mem_list_t supported_mems = getSupportedMems();
    if (std::find(supported_mems.begin(), supported_mems.end(), nixl_mem) == supported_mems.end()) {
        return NIXL_ERR_NOT_SUPPORTED;
    }

    if (nixl_mem == OBJ_SEG) {
        auto obj_md = std::make_unique<accelObjMetadata>(
            nixl_mem, mem.devId, mem.metaInfo.empty() ? std::to_string(mem.devId) : mem.metaInfo);
        const bool inserted = devIdToObjKey_.emplace(mem.devId, obj_md->objKey).second;
        if (!inserted) {
            NIXL_ERROR << "OBJ requires a unique devId per object (devId=" << mem.devId
                       << " already registered)";
            return NIXL_ERR_INVALID_PARAM;
        }
        out = obj_md.release();
        return NIXL_SUCCESS;
    }

    // DRAM_SEG / VRAM_SEG: pin the buffer so the client can mint a cuObject token
    // for it. The accelerated path is RDMA-only (no HTTP fallback), so when the
    // fast path is ready a registration failure is a hard error rather than a
    // silent success that fails later at transfer time.
    if (rdmaEngReady()) {
#ifdef HAVE_CUDA
        // cuObject registers device memory in the calling thread's current context, so
        // select the buffer's device until this function returns.
        std::optional<nixl::scopedActiveDevice> device;
        if (nixl_mem == VRAM_SEG) {
            nixl::deviceOps *ops = nixl::getDeviceOps();
            if (ops == nullptr) {
                NIXL_ERROR << "Cannot register VRAM on device " << mem.devId
                           << ": CUDA is unavailable: " << nixl::getDeviceOpsError();
                return NIXL_ERR_BACKEND;
            }
            device.emplace(*ops, static_cast<int>(mem.devId));
            if (device->status() != NIXL_SUCCESS) {
                NIXL_ERROR << "Cannot register VRAM on device " << mem.devId
                           << ": the device could not be selected";
                return NIXL_ERR_BACKEND;
            }
        }
#endif
        auto *rdma = nixl_obj_rdma::SharedCuObjClient::instance();
        if (!rdma || !rdma->registerBuffer(reinterpret_cast<void *>(mem.addr), mem.len)) {
            NIXL_ERROR << "RDMA buffer registration failed; the accelerated path has no HTTP "
                          "fallback";
            return NIXL_ERR_BACKEND;
        }
        out = std::make_unique<accelObjMetadata>(nixl_mem, mem.addr).release();
        return NIXL_SUCCESS;
    }

    // Not RDMA-ready (e.g. an injected non-accel client in tests): VRAM is never
    // advertised, so this is DRAM, which needs no pinning.
    out = nullptr;
    return NIXL_SUCCESS;
}

nixl_status_t
S3AccelObjEngineImpl::deregisterMem(nixlBackendMD *meta) {
    auto *obj_md = static_cast<accelObjMetadata *>(meta);
    if (obj_md) {
        std::unique_ptr<accelObjMetadata> obj_md_ptr(obj_md);
        if (obj_md->nixlMem == OBJ_SEG) {
            devIdToObjKey_.erase(obj_md->devId);
        } else if (obj_md->rdmaRegistered) {
            if (auto *rdma = nixl_obj_rdma::SharedCuObjClient::instance()) {
                rdma->deregisterBuffer(reinterpret_cast<void *>(obj_md->localAddr));
            }
        }
    }
    return NIXL_SUCCESS;
}
