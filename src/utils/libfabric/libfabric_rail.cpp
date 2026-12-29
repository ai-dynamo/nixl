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

#include "libfabric_rail.h"
#include "common/nixl_log.h"
#include "serdes/serdes.h"
#include "libfabric_common.h"

#ifdef HAVE_CUDA
#include <cuda.h>
#include <cuda_runtime.h>
#endif

#include <cstring>
#include <optional>
#include <unordered_set>
#include <stdexcept>
#include <stack>

/*
 * The value of the following libfabric EFA provider option is hard-coded on purpose.
 * FI_OPT_EFA_USE_UNSOLICITED_WRITE_RECV first appears in the libfabric 2.5 headers, but NIXL (e.g.
 * the PyPI wheels) can be built against older headers and still run on libfabric >= 2.5, where
 * unsolicited write recv is on by default and can silently lose remote write completions. With the
 * hard-coded value, the LIBFABRIC backend always calls fi_setopt() to disable it whenever the
 * runtime libfabric supports the option, regardless of the headers it was built against. The value
 * is ABI-stable, is checked by the static_assert below whenever the headers declare it, and older
 * runtimes reject it with -FI_ENOPROTOOPT. Remove once all builds use libfabric >= 2.5 headers.
 */
#define NIXL_OPT_EFA_USE_UNSOLICITED_WRITE_RECV (-FI_PROV_SPECIFIC_EFA + 8)
#ifdef HAVE_FI_OPT_EFA_USE_UNSOLICITED_WRITE_RECV
static_assert(NIXL_OPT_EFA_USE_UNSOLICITED_WRITE_RECV == FI_OPT_EFA_USE_UNSOLICITED_WRITE_RECV,
              "NIXL_OPT_EFA_USE_UNSOLICITED_WRITE_RECV does not match libfabric's value");
#endif

namespace {

// Whether libfabric's shared memory (shm) provider can move data for an HMEM runtime.
//
// shm has no Neuron HMEM support. Every other runtime keeps shm, so that intra-node
// transfers retain its acceleration.
//
// Update this when a runtime's shm support changes.
bool
shmProviderSupportsRuntime(enum fi_hmem_iface runtime) {
    return runtime != FI_HMEM_NEURON;
}

} // namespace

// RequestPool Base Class Implementation

RequestPool::RequestPool(size_t pool_size, size_t rail_id)
    : rail_id_(rail_id),
      initial_pool_size_(pool_size) {
    initializeBasePool(pool_size);
}

void
RequestPool::initializeBasePool(size_t pool_size) {
    size_t current_size = requests_.size();
    requests_.resize(current_size + pool_size);

    for (size_t i = current_size; i < requests_.size(); ++i) {
        requests_[i].rail_id = rail_id_;
        requests_[i].pool_index = i; // Set the pool index for deque compatibility
        requests_[i].in_use = false;
        free_indices_.push(i);
    }

    NIXL_DEBUG << "InitializeBasePool - Rail " << rail_id_
               << " completed. Total requests: " << requests_.size()
               << " Free requests: " << free_indices_.size();
}

void
RequestPool::release(nixlLibfabricReq *req) const {
    if (!req) {
        NIXL_WARN << "ReleaseReq on Rail " << rail_id_ << " received null request";
        return;
    }

    std::lock_guard<std::mutex> lock(pool_mutex_);

    // GUARD: Check if already released
    if (!req->in_use) {
        NIXL_WARN << "Attempt to double-release request XFER_ID=" << req->xfer_id << " on rail "
                  << rail_id_ << " - ignoring to prevent corruption";
        return;
    }

    NIXL_TRACE << "ReleaseReq on Rail " << rail_id_ << " releasing request XFER_ID=" << req->xfer_id
               << " pool_index=" << req->pool_index;

    req->in_use = false;
    req->xfer_id = 0;
    req->chunk_offset = 0;
    req->chunk_size = 0;
    req->completion_callback = nullptr;
    memset(&req->ctx, 0, sizeof(fi_context));

    // Use pool_index instead of pointer arithmetic for deque compatibility
    size_t idx = req->pool_index;

    // Validate the index is within bounds
    if (idx >= requests_.size()) {
        NIXL_ERROR << "Release Req on Rail " << rail_id_ << " invalid pool index " << idx
                   << " for request release (pool size=" << requests_.size() << ")";
        return;
    }

    free_indices_.push(idx);
}

size_t
RequestPool::getActiveRequestCount() const {
    std::lock_guard<std::mutex> lock(pool_mutex_);
    return requests_.size() - free_indices_.size();
}

size_t
RequestPool::getPoolUtilization() const {
    std::lock_guard<std::mutex> lock(pool_mutex_);
    return ((requests_.size() - free_indices_.size()) * 100) / requests_.size();
}

nixlLibfabricReq *
RequestPool::allocateReq(uint32_t req_id) {
    std::lock_guard<std::mutex> lock(pool_mutex_);

    if (free_indices_.empty()) {
        size_t old_size = requests_.size();

        // Try to expand the pool using the derived class implementation
        nixl_status_t expand_status = expandPool();
        if (expand_status != NIXL_SUCCESS) {
            NIXL_ERROR << "AllocateReq on Rail " << rail_id_
                       << " failed to expand pool, status=" << expand_status;
            return nullptr;
        }

        // Check if expansion provided new requests
        if (free_indices_.empty()) {
            NIXL_ERROR << "AllocateReq on Rail " << rail_id_
                       << " pool still exhausted after expansion";
            return nullptr;
        }

        NIXL_DEBUG << "AllocateReq on Rail " << rail_id_ << " successfully expanded pool from "
                   << old_size << " to " << requests_.size() << " requests";
    }

    size_t idx = free_indices_.top();
    free_indices_.pop();

    nixlLibfabricReq *req = &requests_[idx];
    req->in_use = true;
    req->xfer_id = req_id;

    return req;
}

// ControlRequestPool Implementation

ControlRequestPool::ControlRequestPool(size_t pool_size, size_t rail_id)
    : RequestPool(pool_size, rail_id),
      domain_(nullptr),
      chunk_size_(NIXL_LIBFABRIC_SEND_RECV_BUFFER_SIZE * pool_size) {}

ControlRequestPool::~ControlRequestPool() {
    // Cleanup should have been called explicitly before domain destruction
    // This is just a safety check
    cleanup();
}

void
ControlRequestPool::cleanup() {
    if (buffer_chunks_.empty()) {
        return; // Already cleaned up
    }

    for (auto &chunk : buffer_chunks_) {
        if (chunk.mr) {
            fi_close(&chunk.mr->fid);
            chunk.mr = nullptr;
        }
        if (chunk.buffer) {
            free(chunk.buffer);
            chunk.buffer = nullptr;
        }
    }
    buffer_chunks_.clear();
}

nixl_status_t
ControlRequestPool::createBufferChunk(size_t chunk_size, BufferChunk &chunk) {
    // Allocate buffer memory
    chunk.buffer = malloc(chunk_size);
    if (!chunk.buffer) {
        NIXL_ERROR << "CreateBufferChunk on Rail " << rail_id_
                   << " failed to allocate buffer chunk of size " << chunk_size << " bytes";
        return NIXL_ERR_BACKEND;
    }

    chunk.size = chunk_size;

    // Register buffer chunk with libfabric
    int ret =
        fi_mr_reg(domain_, chunk.buffer, chunk_size, FI_SEND | FI_RECV, 0, 0, 0, &chunk.mr, NULL);
    if (ret) {
        NIXL_ERROR << "CreateBufferChunk on Rail " << rail_id_
                   << " fi_mr_reg failed for buffer chunk: " << fi_strerror(-ret)
                   << " buffer=" << chunk.buffer << " size=" << chunk_size;
        free(chunk.buffer);
        chunk.buffer = nullptr;
        return NIXL_ERR_BACKEND;
    }

    NIXL_DEBUG << "CreateBufferChunk on Rail " << rail_id_
               << " successfully created buffer chunk:" << " buffer=" << chunk.buffer
               << " size=" << chunk.size << " mr=" << chunk.mr << " mr_key=" << fi_mr_key(chunk.mr);

    return NIXL_SUCCESS;
}

nixl_status_t
ControlRequestPool::initialize(struct fid_domain *domain) {

    // Store domain for future expansions
    domain_ = domain;

    // Create initial buffer chunk
    BufferChunk initial_chunk;
    nixl_status_t status = createBufferChunk(chunk_size_, initial_chunk);
    if (status != NIXL_SUCCESS) {
        NIXL_ERROR << "InitializeWithBuffers on Rail " << rail_id_
                   << " failed to create initial buffer chunk";
        return status;
    }

    buffer_chunks_.push_back(initial_chunk);

    // Pre-assign buffers to requests
    for (size_t i = 0; i < requests_.size(); ++i) {
        void *buffer_addr =
            static_cast<char *>(initial_chunk.buffer) + (i * NIXL_LIBFABRIC_SEND_RECV_BUFFER_SIZE);
        requests_[i].buffer = buffer_addr;
        requests_[i].mr = initial_chunk.mr;
        requests_[i].buffer_size = NIXL_LIBFABRIC_SEND_RECV_BUFFER_SIZE;
        requests_[i].operation_type = nixlLibfabricReq::SEND; // Default for control
    }

    NIXL_DEBUG << "InitializeWithBuffers on Rail " << rail_id_ << " successfully initialized with "
               << buffer_chunks_.size() << " buffer chunks";

    return NIXL_SUCCESS;
}

nixl_status_t
ControlRequestPool::expandPool() {
    NIXL_DEBUG << "Expanding control request pool on rail " << rail_id_ << " from "
               << requests_.size() << " to " << (requests_.size() * 2) << " requests";

    size_t current_size = requests_.size();
    size_t expansion_size = initial_pool_size_; // Add same amount as initial size

    // Create new buffer chunk for the expansion
    BufferChunk new_chunk;
    nixl_status_t status = createBufferChunk(chunk_size_, new_chunk);
    if (status != NIXL_SUCCESS) {
        NIXL_ERROR << "ExpandPool on Rail " << rail_id_
                   << " failed to create buffer chunk for pool expansion";
        return status;
    }

    buffer_chunks_.push_back(new_chunk);

    // Expand the base pool (adds new requests to requests_ vector and free_indices_)
    initializeBasePool(expansion_size);

    // Assign buffers to new requests
    for (size_t i = current_size; i < requests_.size(); ++i) {
        size_t local_idx = i - current_size;
        void *buffer_addr = static_cast<char *>(new_chunk.buffer) +
            (local_idx * NIXL_LIBFABRIC_SEND_RECV_BUFFER_SIZE);

        // Validate buffer address is within chunk bounds
        size_t buffer_offset = local_idx * NIXL_LIBFABRIC_SEND_RECV_BUFFER_SIZE;
        if (buffer_offset + NIXL_LIBFABRIC_SEND_RECV_BUFFER_SIZE > new_chunk.size) {
            NIXL_ERROR << " Rail " << rail_id_ << " buffer assignment out of bounds for request["
                       << i << "]:" << " local_idx=" << local_idx
                       << " buffer_offset=" << buffer_offset
                       << " buffer_size=" << NIXL_LIBFABRIC_SEND_RECV_BUFFER_SIZE
                       << " chunk_size=" << new_chunk.size;
            return NIXL_ERR_BACKEND;
        }

        requests_[i].buffer = buffer_addr;
        requests_[i].mr = new_chunk.mr;
        requests_[i].buffer_size = NIXL_LIBFABRIC_SEND_RECV_BUFFER_SIZE;
        requests_[i].operation_type = nixlLibfabricReq::SEND;
    }

    NIXL_DEBUG << "Successfully expanded control request pool on rail " << rail_id_ << " to "
               << requests_.size() << " requests with " << buffer_chunks_.size()
               << " buffer chunks";

    return NIXL_SUCCESS;
}

nixlLibfabricReq *
ControlRequestPool::allocate(size_t needed_size, uint32_t req_id) {
    // Validate size before attempting allocation
    if (needed_size > NIXL_LIBFABRIC_SEND_RECV_BUFFER_SIZE) {
        NIXL_ERROR << "Control pool allocation failed on rail " << rail_id_ << " - requested size "
                   << needed_size << " exceeds buffer size "
                   << NIXL_LIBFABRIC_SEND_RECV_BUFFER_SIZE;
        return nullptr;
    }

    // Use common allocation logic from base class
    nixlLibfabricReq *req = allocateReq(req_id);

    if (req) {
        // Always reset buffer_size to the actual message size needed
        // The buffer itself is always NIXL_LIBFABRIC_SEND_RECV_BUFFER_SIZE, but we need
        // to set buffer_size to the actual message size for libfabric operations
        req->buffer_size = needed_size;

        NIXL_TRACE << "Allocate on Rail " << rail_id_
                   << " allocated control request XFER_ID=" << req->xfer_id
                   << " buffer_size=" << req->buffer_size;
    } else {
        NIXL_ERROR << "Allocate on Rail " << rail_id_ << " failed to allocate control request";
    }

    return req;
}

// DataRequestPool Implementation

DataRequestPool::DataRequestPool(size_t pool_size, size_t rail_id)
    : RequestPool(pool_size, rail_id) {}

nixl_status_t
DataRequestPool::initialize() {
    // Initialize data requests
    for (size_t i = 0; i < requests_.size(); ++i) {
        requests_[i].buffer = nullptr; // No buffers for data requests
        requests_[i].mr = nullptr;
        requests_[i].buffer_size = 0;
        requests_[i].operation_type = nixlLibfabricReq::WRITE; // Default for data
    }
    return NIXL_SUCCESS;
}

nixl_status_t
DataRequestPool::expandPool() {
    NIXL_DEBUG << "Expanding data request pool on rail " << rail_id_ << " from " << requests_.size()
               << " to " << (requests_.size() * 2) << " requests";

    size_t current_size = requests_.size();
    size_t expansion_size = initial_pool_size_; // Add same amount as initial size

    // Expand the base pool (adds new requests to requests_ vector and free_indices_)
    initializeBasePool(expansion_size);

    // Initialize new requests
    for (size_t i = current_size; i < requests_.size(); ++i) {
        requests_[i].buffer = nullptr; // No buffers for data requests
        requests_[i].mr = nullptr;
        requests_[i].buffer_size = 0;
        requests_[i].operation_type = nixlLibfabricReq::WRITE; // Default for data
    }

    NIXL_DEBUG << "Successfully expanded data request pool on rail " << rail_id_ << " to "
               << requests_.size() << " requests";

    return NIXL_SUCCESS;
}

nixlLibfabricReq *
DataRequestPool::allocate(nixlLibfabricReq::OpType op_type, uint32_t req_id) {
    // Use common allocation logic from base class
    nixlLibfabricReq *req = allocateReq(req_id);
    if (req) {
        // Set the operation type specific to data requests
        req->operation_type = op_type;
    }
    return req;
}

// Rail Class Implementation

nixlLibfabricRail::nixlLibfabricRail(const std::string &device,
                                     const std::string &provider,
                                     uint16_t id,
                                     enum fi_hmem_iface runtime)
    : rail_id(id),
      device_name(device),
      provider_name(provider),
      control_request_pool_(NIXL_LIBFABRIC_CONTROL_REQUESTS_PER_RAIL, id),
      data_request_pool_(NIXL_LIBFABRIC_DATA_REQUESTS_PER_RAIL, id),
      provider_supports_hmem_(false),
      runtime_(runtime) {
    // Initialize all pointers to nullptr
    info = nullptr;
    fabric = nullptr;
    domain = nullptr;
    endpoint = nullptr;
    cq = nullptr;
    av = nullptr;
    memset(ep_name, 0, sizeof(ep_name));

    // Initialize all Libfabric resources for this rail
    NIXL_TRACE << "Initializing rail " << rail_id << " with device=" << device_name
               << ", provider=" << provider;

    // Initialize hints for this rail
    struct fi_info *hints = fi_allocinfo();
    if (!hints) {
        NIXL_ERROR << "fi_allocinfo failed for rail " << rail_id;
        throw std::runtime_error("Failed to allocate fi_info for rail " + std::to_string(rail_id));
    }
    hints->caps = 0;
    hints->caps = FI_MSG | FI_RMA | FI_HMEM; // Try with FI_HMEM first
    hints->caps |= FI_LOCAL_COMM | FI_REMOTE_COMM;
    hints->caps |= FI_SOURCE;
    hints->mode = FI_CONTEXT;
    hints->ep_attr->type = FI_EP_RDM;
    // Configure memory registration mode based on provider capabilities
    if (provider == "tcp" || provider == "sockets") {
        // TCP provider doesn't support FI_MR_PROV_KEY or FI_MR_VIRT_ADDR, use basic mode
        hints->domain_attr->mr_mode = FI_MR_LOCAL | FI_MR_ALLOCATED;
        hints->domain_attr->mr_key_size = 0; // Let provider decide
    } else if (provider == "cxi") {
        hints->caps |= FI_RMA_EVENT;
        hints->domain_attr->mr_mode = FI_MR_LOCAL | FI_MR_HMEM | FI_MR_VIRT_ADDR | FI_MR_ALLOCATED |
            FI_MR_PROV_KEY | FI_MR_ENDPOINT;
    } else {
        // EFA and other providers support advanced memory registration
        hints->domain_attr->mr_mode =
            FI_MR_LOCAL | FI_MR_HMEM | FI_MR_VIRT_ADDR | FI_MR_ALLOCATED | FI_MR_PROV_KEY;
        hints->domain_attr->mr_key_size = 2;
    }
    hints->domain_attr->name = strdup(device_name.c_str());
    hints->domain_attr->threading = FI_THREAD_COMPLETION;

    // The EFA provider accepts FI_MR_DMABUF from libfabric API 1.20 on, so request 1.20
    // where the library provides it and 1.18 elsewhere. The fabric carries the requested
    // version, and canRegisterWithDmabuf() checks it.
    //
    // A build whose headers predate FI_MR_DMABUF compiles the registration path out, so it
    // asks for 1.18: an application states the API version it was built against, and 1.20
    // buys nothing once the only feature that needs it is absent.
#ifdef FI_MR_DMABUF
    const uint32_t requested_api_version =
        FI_VERSION_GE(fi_version(), FI_VERSION(1, 20)) ? FI_VERSION(1, 20) : FI_VERSION(1, 18);
#else
    const uint32_t requested_api_version = FI_VERSION(1, 18);
#endif

    try {
        // Get fabric info for this specific device - first try with FI_HMEM
        int ret = fi_getinfo(requested_api_version, NULL, NULL, 0, hints, &info);

        // If no provider found with FI_HMEM, retry without it
        if (ret || !info) {
            NIXL_INFO << "No provider found with FI_HMEM capability for rail " << rail_id
                      << ", retrying without FI_HMEM";

            // Retry without FI_HMEM
            hints->caps = FI_MSG | FI_RMA;
            hints->caps |= FI_LOCAL_COMM | FI_REMOTE_COMM;
            hints->caps |= FI_SOURCE;

            ret = fi_getinfo(requested_api_version, NULL, NULL, 0, hints, &info);
            if (ret) {
                // A provider that cannot support FI_SOURCE fails fi_getinfo rather than returning
                // info without it. Probe once without FI_SOURCE to check whether it caused the
                // failure.
                hints->caps &= ~FI_SOURCE;
                struct fi_info *probe = nullptr;
                const int probe_ret = fi_getinfo(FI_VERSION(1, 18), NULL, NULL, 0, hints, &probe);
                if (probe) {
                    fi_freeinfo(probe);
                }
                if (probe_ret == 0) {
                    NIXL_ERROR << "Provider " << provider << " does not support FI_SOURCE on rail "
                               << rail_id
                               << "; the libfabric backend cannot attribute incoming transfers "
                                  "to a sender without it";
                    throw std::runtime_error("FI_SOURCE not supported for rail " +
                                             std::to_string(rail_id));
                }
                NIXL_ERROR << "fi_getinfo failed for rail " << rail_id << ": " << fi_strerror(-ret);
                throw std::runtime_error("fi_getinfo failed for rail " + std::to_string(rail_id));
            }

            provider_supports_hmem_ = false;
            NIXL_INFO << "Using provider without FI_HMEM support for rail " << rail_id;
        } else {
            // Provider found with FI_HMEM
            provider_supports_hmem_ = true;
            NIXL_INFO << "Using provider with FI_HMEM support for rail " << rail_id;
        }

        // Create fabric for this rail
        ret = fi_fabric(info->fabric_attr, &fabric, NULL);
        if (ret) {
            NIXL_ERROR << "fi_fabric failed for rail " << rail_id << ": " << fi_strerror(-ret);
            throw std::runtime_error("fi_fabric failed for rail " + std::to_string(rail_id));
        }
        NIXL_INFO << "fabric_attr->name " << info->fabric_attr->name;
        // Create domain for this rail
        ret = fi_domain(fabric, info, &domain, NULL);
        if (ret) {
            NIXL_ERROR << "fi_domain failed for rail " << rail_id << ": " << fi_strerror(-ret);
            throw std::runtime_error("fi_domain failed for rail " + std::to_string(rail_id));
        }

        // Create CQ for this rail
        struct fi_cq_attr cq_attr = {};
        cq_attr.format = FI_CQ_FORMAT_DATA;
        cq_attr.wait_obj = FI_WAIT_NONE;
        cq_attr.size = 12288;
        ret = fi_cq_open(domain, &cq_attr, &cq, NULL);
        if (ret) {
            NIXL_ERROR << "fi_cq_open with FI_WAIT_NONE failed for rail " << rail_id << ": "
                       << fi_strerror(-ret);
            throw std::runtime_error("fi_cq_open with FI_WAIT_NONE failed for rail " +
                                     std::to_string(rail_id));
        }
        NIXL_TRACE << "fi_cq_open with FI_WAIT_NONE succeeded for rail " << rail_id;

        // Verify CQ was properly created
        if (!cq) {
            NIXL_ERROR << "CQ is null after fi_cq_open for rail " << rail_id;
            throw std::runtime_error("CQ creation returned success but pointer is null for rail " +
                                     std::to_string(rail_id));
        }
        // Create AV for this rail
        struct fi_av_attr av_attr = {};
        av_attr.type = FI_AV_TABLE;
        ret = fi_av_open(domain, &av_attr, &av, NULL);
        if (ret) {
            NIXL_ERROR << "fi_av_open failed for rail " << rail_id << ": " << fi_strerror(-ret);
            throw std::runtime_error("fi_av_open failed for rail " + std::to_string(rail_id));
        }

        // Create endpoint for this rail
        ret = fi_endpoint(domain, info, &endpoint, NULL);
        if (ret) {
            NIXL_ERROR << "fi_endpoint failed for rail " << rail_id << ": " << fi_strerror(-ret);
            throw std::runtime_error("fi_endpoint failed for rail " + std::to_string(rail_id));
        }

        // Bind endpoint with CQ and AV for this rail
        ret = fi_ep_bind(endpoint, &cq->fid, FI_TRANSMIT | FI_RECV);
        if (ret) {
            NIXL_ERROR << "fi_ep_bind cq failed for rail " << rail_id << ": " << fi_strerror(-ret);
            throw std::runtime_error("fi_ep_bind cq failed for rail " + std::to_string(rail_id));
        }

        ret = fi_ep_bind(endpoint, &av->fid, 0);
        if (ret) {
            NIXL_ERROR << "fi_ep_bind av failed for rail " << rail_id << ": " << fi_strerror(-ret);
            throw std::runtime_error("fi_ep_bind av failed for rail " + std::to_string(rail_id));
        }

        // On runtimes the shm provider cannot serve, disable it so that intra-node
        // transfers stay on the EFA path.
        if (!shmProviderSupportsRuntime(runtime_)) {
            const bool shared_memory_permitted = false;
            ret = fi_setopt(&endpoint->fid,
                            FI_OPT_ENDPOINT,
                            FI_OPT_SHARED_MEMORY_PERMITTED,
                            &shared_memory_permitted,
                            sizeof(shared_memory_permitted));
            if (ret) {
                NIXL_ERROR << "fi_setopt FI_OPT_SHARED_MEMORY_PERMITTED failed for rail " << rail_id
                           << " (provider: " << provider_name << "): " << fi_strerror(-ret);
                throw std::runtime_error(
                    "fi_setopt FI_OPT_SHARED_MEMORY_PERMITTED failed for rail " +
                    std::to_string(rail_id));
            }
            NIXL_INFO << "Disabled shared memory provider for rail " << rail_id
                      << " (runtime has no shm support)";
        }

        if (provider_name == "efa") {
            // Disable unsolicited write recv for EFA RDM to reduce CQ overflow likelihood
            const bool use_unsolicited_write_recv = false; // Set to false to disable the feature
            ret = fi_setopt(&endpoint->fid,
                            FI_OPT_ENDPOINT,
                            NIXL_OPT_EFA_USE_UNSOLICITED_WRITE_RECV,
                            &use_unsolicited_write_recv,
                            sizeof(use_unsolicited_write_recv));
            if (ret && ret != -FI_ENOSYS && ret != -FI_ENOPROTOOPT) {
                NIXL_WARN << "fi_setopt FI_OPT_EFA_USE_UNSOLICITED_WRITE_RECV failed for rail "
                          << rail_id << ": " << fi_strerror(-ret) << " - continuing anyway";
            } else if (ret == 0) {
                NIXL_INFO << "Successfully disabled unsolicited write recv for rail " << rail_id;
            } else if (ret == -FI_ENOSYS || ret == -FI_ENOPROTOOPT) {
                NIXL_INFO << "FI_OPT_EFA_USE_UNSOLICITED_WRITE_RECV not supported for rail "
                          << rail_id << " (provider: " << provider_name
                          << ") - skipping. Set FI_EFA_USE_UNSOLICITED_WRITE_RECV=0 to disable";
            }

            size_t rnr_retry = 7; // EFA_RNR_INFINITE_RETRY
            ret = fi_setopt(&endpoint->fid,
                            FI_OPT_ENDPOINT,
                            FI_OPT_EFA_RNR_RETRY,
                            &rnr_retry,
                            sizeof(rnr_retry));
            if (ret) {
                NIXL_WARN << "fi_setopt FI_OPT_EFA_RNR_RETRY failed for rail " << rail_id << ": "
                          << fi_strerror(-ret) << " - continuing with default";
            } else {
                NIXL_INFO << "Set RNR retry to infinite (7) for rail " << rail_id;
            }

            // The EFA provider defaults the endpoint's P2P option to FI_HMEM_P2P_DISABLED when
            // its device cannot reach CUDA memory, and then copies every CUDA transfer through
            // host bounce buffers
            if (provider_supports_hmem_ && runtime_ == FI_HMEM_CUDA) {
                int p2p_opt = 0;
                size_t p2p_optlen = sizeof(p2p_opt);
                ret = fi_getopt(
                    &endpoint->fid, FI_OPT_ENDPOINT, FI_OPT_FI_HMEM_P2P, &p2p_opt, &p2p_optlen);
                cuda_copies_through_host_ = ret == 0 && p2p_opt == FI_HMEM_P2P_DISABLED;
                NIXL_DEBUG << "Rail " << rail_id << " copies CUDA memory through host bounce "
                           << "buffers: " << (cuda_copies_through_host_ ? "yes" : "no")
                           << " (fi_getopt FI_OPT_FI_HMEM_P2P: "
                           << (ret ? fi_strerror(-ret) : std::to_string(p2p_opt)) << ")";
            }
        }

        // Enable endpoint for this rail
        ret = fi_enable(endpoint);
        if (ret) {
            NIXL_ERROR << "fi_enable failed for rail " << rail_id << ": " << fi_strerror(-ret);
            throw std::runtime_error("fi_enable failed for rail " + std::to_string(rail_id));
        }


        // Get endpoint name for this rail
        size_t ep_name_len = sizeof(ep_name);
        ret = fi_getname(&endpoint->fid, ep_name, &ep_name_len);
        if (ret) {
            NIXL_ERROR << "fi_getname failed for rail " << rail_id << ": " << fi_strerror(-ret);
            throw std::runtime_error("fi_getname failed for rail " + std::to_string(rail_id));
        }

        // Initialize control request pool with buffers
        nixl_status_t status = control_request_pool_.initialize(domain);
        if (status != NIXL_SUCCESS) {
            throw std::runtime_error("Failed to initialize control request pool for rail " +
                                     std::to_string(rail_id));
        }
        // Initialize data request pool
        status = data_request_pool_.initialize();
        if (status != NIXL_SUCCESS) {
            throw std::runtime_error("Failed to initialize data request pool for rail " +
                                     std::to_string(rail_id));
        }

        NIXL_TRACE << "Initialized request pools: " << NIXL_LIBFABRIC_CONTROL_REQUESTS_PER_RAIL
                   << " control requests, " << NIXL_LIBFABRIC_DATA_REQUESTS_PER_RAIL
                   << " data requests for rail " << rail_id;

        // Post initial pool of receives using new resource management system
        NIXL_DEBUG << "Pre-posting " << NIXL_LIBFABRIC_RECV_POOL_SIZE << " recv requests for rail "
                   << rail_id;

        for (size_t i = 0; i < NIXL_LIBFABRIC_RECV_POOL_SIZE; ++i) {
            nixlLibfabricReq *recv_req = allocateControlRequest(
                NIXL_LIBFABRIC_SEND_RECV_BUFFER_SIZE, LibfabricUtils::getNextXferId());
            if (!recv_req) {
                NIXL_ERROR << "Failed to allocate request for recv " << i << " on rail " << rail_id;
                throw std::runtime_error("Failed to allocate request for recv pool on rail " +
                                         std::to_string(rail_id));
            }
            status = postRecv(recv_req);
            if (status != NIXL_SUCCESS) {
                NIXL_ERROR << "Failed to post recv " << i << " on rail " << rail_id;
                releaseRequest(recv_req);
                throw std::runtime_error("Failed to post recv pool on rail " +
                                         std::to_string(rail_id));
            }
        }

        NIXL_DEBUG << "Successfully pre-posted " << NIXL_LIBFABRIC_RECV_POOL_SIZE
                   << " recv requests for rail " << rail_id;
        NIXL_TRACE << "Successfully initialized rail " << rail_id;
    }
    catch (...) {
        fi_freeinfo(hints);
        throw;
    }
    fi_freeinfo(hints);
}

nixlLibfabricRail::~nixlLibfabricRail() {
    cleanup();
}

bool
nixlLibfabricRail::isProperlyInitialized() const {
    return (cq != nullptr && endpoint != nullptr && domain != nullptr);
}

void
nixlLibfabricRail::cleanup() {
    NIXL_TRACE << "Starting cleanup for rail " << rail_id;

    // STEP 1: Close endpoint first to stop any new operations
    if (endpoint) {
        NIXL_TRACE << "Closing endpoint for rail " << rail_id;
        int ret = fi_close(&endpoint->fid);
        if (ret) {
            NIXL_WARN << "fi_close endpoint failed for rail " << rail_id << ": "
                      << fi_strerror(-ret);
        }
        endpoint = nullptr;
    }

    // STEP 2: Close CQ after endpoint
    if (cq) {
        NIXL_TRACE << "Closing completion queue for rail " << rail_id;
        int ret = fi_close(&cq->fid);
        if (ret) {
            NIXL_WARN << "fi_close cq failed for rail " << rail_id << ": " << fi_strerror(-ret);
        }
        cq = nullptr;
    }

    if (av) {
        NIXL_TRACE << "Closing address vector for rail " << rail_id;
        int ret = fi_close(&av->fid);
        if (ret) {
            NIXL_WARN << "fi_close av failed for rail " << rail_id << ": " << fi_strerror(-ret);
        }
        av = nullptr;
    }

    // Release any pending requests that were never posted before teardown.
    // Progress thread is already joined before rail destruction, so single-threaded access is safe.
    for (fi_addr_t peer : deferred_peer_order_) {
        auto it = deferred_by_peer_.find(peer);
        if (it == deferred_by_peer_.end()) {
            continue;
        }
        while (!it->second.empty()) {
            nixlLibfabricReq *req = it->second.front().pr.req;
            it->second.pop_front();
            if (req) {
                releaseRequest(req);
            }
        }
    }
    deferred_peer_order_.clear();
    deferred_by_peer_.clear();
    deferred_post_count_ = 0;
    nixlLibfabricPostRequest pending_pr;
    while (post_ring_.pop(pending_pr)) {
        if (pending_pr.req) {
            releaseRequest(pending_pr.req);
        }
    }

    // STEP 3: Clean up request pools while domain is still valid
    // This ensures all memory registrations (MRs) are properly deregistered before domain closure
    NIXL_TRACE << "Cleaning up request pools for rail " << rail_id;
    control_request_pool_.cleanup();
    // STEP 4: Close domain AFTER all MRs, endpoint, CQ, AV are closed
    if (domain) {
        NIXL_TRACE << "Closing domain for rail " << rail_id;
        int ret = fi_close(&domain->fid);
        if (ret) {
            NIXL_WARN << "fi_close domain failed for rail " << rail_id << ": " << fi_strerror(-ret);
        }
        domain = nullptr;
    }
    // STEP 5: Close fabric
    if (fabric) {
        NIXL_TRACE << "Closing fabric for rail " << rail_id;
        int ret = fi_close(&fabric->fid);
        if (ret) {
            NIXL_WARN << "fi_close fabric failed for rail " << rail_id << ": " << fi_strerror(-ret);
        }
        fabric = nullptr;
    }
    // STEP 6: Free info structure
    if (info) {
        NIXL_INFO << "Freeing info structure for rail " << rail_id;
        fi_freeinfo(info);
        info = nullptr;
    }
    NIXL_TRACE << "Cleanup completed for rail " << rail_id;
}

void
nixlLibfabricRail::setNotificationCallback(
    std::function<void(const std::string &, uint32_t)> callback) {
    notificationCallback = callback;
}

void
nixlLibfabricRail::setHandshakeCallback(std::function<void(const std::string &)> callback) {
    handshakeCallback = callback;
}

void
nixlLibfabricRail::setProgressThreadEnabled(bool enabled) {
    progress_thread_enabled_ = enabled;
}

void
nixlLibfabricRail::addVramDevice(int device_id) {
    if (device_id < 0) {
        return;
    }
    const std::lock_guard<std::mutex> lock(vram_devices_mutex_);
    ++vram_device_refs_[device_id];
    updateVramDeviceLocked();
}

void
nixlLibfabricRail::removeVramDevice(int device_id) {
    const std::lock_guard<std::mutex> lock(vram_devices_mutex_);
    auto it = vram_device_refs_.find(device_id);
    if (it == vram_device_refs_.end()) {
        return;
    }
    if (--it->second == 0) {
        vram_device_refs_.erase(it);
    }
    updateVramDeviceLocked();
}

void
nixlLibfabricRail::updateVramDeviceLocked() {
    // Most live registrations wins. std::map iterates in device order, so a tie keeps the lower id.
    int selected = VRAM_DEVICE_NONE;
    size_t selected_refs = 0;
    for (const auto &[device_id, refs] : vram_device_refs_) {
        if (refs > selected_refs) {
            selected = device_id;
            selected_refs = refs;
        }
    }
    vram_device_id_.store(selected, std::memory_order_relaxed);

    if (vram_device_refs_.size() > 1 && !vram_shared_warned_) {
        vram_shared_warned_ = true;
        std::string devices;
        for (const auto &[device_id, refs] : vram_device_refs_) {
            devices += (devices.empty() ? "" : ", ") + std::to_string(device_id);
        }
        NIXL_WARN << "Rail " << rail_id << " has VRAM from CUDA devices " << devices
                  << ". Progress uses device " << selected
                  << ", so same-host (shm) RMA into the other devices' buffers may be slower";
    }
}

void
nixlLibfabricRail::applyVramDeviceForProgress() const {
#ifdef HAVE_CUDA
    const int device_id = vram_device_id_.load(std::memory_order_relaxed);
    if (device_id < 0) {
        return;
    }
    int current_device = -1;
    if (cudaGetDevice(&current_device) == cudaSuccess && current_device == device_id) {
        return;
    }
    const cudaError_t cuda_ret = cudaSetDevice(device_id);
    if (cuda_ret != cudaSuccess) {
        NIXL_WARN << "Failed to set CUDA device " << device_id << " for progress on rail "
                  << rail_id << ": " << cudaGetErrorString(cuda_ret);
    }
#endif
}

bool
nixlLibfabricRail::initPostQueue(size_t post_queue_size) {
    return post_ring_.initialize(post_queue_size);
}

void
nixlLibfabricRail::setXferIdCallback(std::function<void(uint64_t, uint32_t)> callback) {
    xferIdCallback = callback;
}

void
nixlLibfabricRail::setXferErrorCallback(
    std::function<void(uint16_t, uint32_t, uint32_t)> callback) {
    xferErrorCallback = callback;
}

// Per-rail completion processing - handles one rail's CQ with configurable blocking behavior
nixl_status_t
nixlLibfabricRail::progressCompletionQueue() {
    // Completion processing FIRST — process arrivals before posting new items
    struct fi_cq_data_entry completions[NIXL_LIBFABRIC_CQ_BATCH_SIZE];
    fi_addr_t src_addrs[NIXL_LIBFABRIC_CQ_BATCH_SIZE];

    int ret;
    struct fi_cq_err_entry err_entry;
    int err_ret = 0;

    // Only protect libfabric CQ hardware operations
    {
        std::lock_guard<std::mutex> ep_lock(ep_mutex_);

        // Non-blocking read (used by progress thread or fallback)
        ret = fi_cq_readfrom(cq, completions, NIXL_LIBFABRIC_CQ_BATCH_SIZE, src_addrs);

        if (ret < 0 && ret != -FI_EAGAIN) {
            // Handle error - but be careful about fi_cq_readerr
            memset(&err_entry, 0, sizeof(err_entry));
            err_ret = fi_cq_readerr(cq, &err_entry, 0);
        }
    }
    // CQ lock released here - completion is now local data

    if (ret < 0 && ret != -FI_EAGAIN) {
        NIXL_ERROR << "fi_cq_readfrom returned error " << ret << " on rail " << rail_id << ": "
                   << fi_strerror(-ret);
        if (err_ret > 0) {
            NIXL_ERROR << "CQ read failed on rail " << rail_id
                       << " with error: " << fi_strerror(err_entry.err)
                       << " prov_errno: " << err_entry.prov_errno << " len: " << err_entry.len;

            // Notify the owning handle of the error and release the request. Done without the
            // EP lock: the callback and the request pool take their own locks.
            if (err_entry.op_context) {
                nixlLibfabricReq *req = findRequestFromContext(err_entry.op_context);
                if (req && req->in_use) {
                    if (req->completion_callback) {
                        req->completion_callback(NIXL_ERR_BACKEND);
                    }
                    releaseRequest(req);
                }
            }
        } else {
            NIXL_ERROR << "fi_cq_readerr failed with " << err_ret;
        }
        return NIXL_ERR_BACKEND;
    }

    if (ret == -FI_EAGAIN) {
        // No completions - fall through to drainPostQueue
    }

    if (ret > 0) {
        nixl_status_t first_error = NIXL_SUCCESS;
        for (int i = 0; i < ret; ++i) {
            // Process completion using local data. Callbacks have their own thread safety
            nixl_status_t status = processCompletionQueueEntry(&completions[i], src_addrs[i]);
            if (status != NIXL_SUCCESS) {
                NIXL_ERROR << "Failed to process completion " << i << " out of batch of " << ret
                           << " on rail " << rail_id << " with status " << status;
                // Keep draining: these entries are already dequeued, so stopping here would
                // drop the valid ones behind the failure. Report the first error afterwards.
                if (first_error == NIXL_SUCCESS) {
                    first_error = status;
                }
            }
        }

        if (first_error != NIXL_SUCCESS) {
            return first_error;
        }

        NIXL_DEBUG << "Processed " << ret << " completions on rail " << rail_id;
    }

    // PT-owns-endpoint: drain pending posts AFTER processing completions
    if (progress_thread_enabled_) {
        nixl_status_t status = drainPostQueue();
        if (status != NIXL_SUCCESS) {
            NIXL_ERROR << "Failed to drain post-qeueu";
            return status;
        }
    }

    return (ret > 0) ? NIXL_SUCCESS : NIXL_IN_PROG;
}

void
nixlLibfabricRail::pollForCompletions() {
    struct fi_cq_data_entry cq_buf[NIXL_LIBFABRIC_CQ_BATCH_SIZE];
    fi_addr_t src_addrs[NIXL_LIBFABRIC_CQ_BATCH_SIZE];
    struct fi_cq_err_entry err_entry = {};
    int cq_ret;
    int err_ret = 0;
    {
        const std::lock_guard<std::mutex> ep_lock(ep_mutex_);
        cq_ret = fi_cq_readfrom(cq, cq_buf, NIXL_LIBFABRIC_CQ_BATCH_SIZE, src_addrs);
        if (cq_ret < 0 && cq_ret != -FI_EAGAIN) {
            err_ret = fi_cq_readerr(cq, &err_entry, 0);
        }
    }
    if (cq_ret > 0) {
        for (int c = 0; c < cq_ret; c++) {
            processCompletionQueueEntry(&cq_buf[c], src_addrs[c]);
        }
    } else if (cq_ret < 0 && cq_ret != -FI_EAGAIN) {
        if (err_ret > 0) {
            NIXL_ERROR << "CQ error in drain interleave on rail " << rail_id << ": "
                       << fi_strerror(err_entry.err) << " prov_errno: " << err_entry.prov_errno;
            if (err_entry.op_context) {
                nixlLibfabricReq *req = findRequestFromContext(err_entry.op_context);
                if (req && req->in_use) {
                    failPostRequest(req, NIXL_ERR_BACKEND);
                }
            }
        } else {
            NIXL_ERROR << "CQ error in drain interleave on rail " << rail_id
                       << " (fi_cq_readerr returned " << err_ret << ")";
        }
    }
}

// Route completion to appropriate handler (rail-specific)
nixl_status_t
nixlLibfabricRail::processCompletionQueueEntry(struct fi_cq_data_entry *comp,
                                               fi_addr_t src_addr) const {
    uint64_t flags = comp->flags;

    NIXL_TRACE << "Routing completion from rail " << rail_id << " with flags=" << std::hex << flags
               << " FI_SEND: " << (flags & FI_SEND) << " FI_RECV: " << (flags & FI_RECV)
               << " FI_WRITE: " << (flags & FI_WRITE)
               << " FI_REMOTE_WRITE: " << (flags & FI_REMOTE_WRITE) << std::dec;

    if (flags & FI_SEND) {
        // Local send completions (fi_senddata) - use context
        return processLocalSendCompletion(comp);

    } else if (flags & FI_RECV) {
        // Receive completions - use immediate data and the source address
        return processRecvCompletion(comp, src_addr);

    } else if (flags & FI_WRITE) {
        // Local write completions (fi_writemsg with remote completion) - use context
        return processLocalTransferCompletion(comp, "write");

    } else if (flags & FI_READ) {
        // Local read completions (fi_readdata) - use context
        return processLocalTransferCompletion(comp, "read");

    } else if (flags & FI_REMOTE_WRITE || flags & FI_REMOTE_CQ_DATA) {
        // Remote write completions (from fi_writemsg with remote completion) - use immediate data
        return processRemoteWriteCompletion(comp, src_addr);

    } else {
        // Add more detailed warning for unknown completion flags
        NIXL_WARN << "Unknown completion flags detected on rail " << rail_id
                  << " - flags=" << std::hex << flags << std::dec
                  << " (FI_SEND=" << !!(flags & FI_SEND) << " FI_RECV=" << !!(flags & FI_RECV)
                  << " FI_WRITE=" << !!(flags & FI_WRITE) << " FI_READ=" << !!(flags & FI_READ)
                  << " FI_REMOTE_WRITE=" << !!(flags & FI_REMOTE_WRITE)
                  << " FI_REMOTE_READ=" << !!(flags & FI_REMOTE_READ) << ")"
                  << " data=" << comp->data << " context=" << comp->op_context
                  << " len=" << comp->len;

        // Try to find the request associated with this context for debugging
        nixlLibfabricReq *req = findRequestFromContext(comp->op_context);
        if (req) {
            NIXL_WARN << "Found request for zero-flags completion: XFER_ID=" << req->xfer_id
                      << " context=" << &req->ctx << " req_ptr=" << req << " rail=" << rail_id
                      << " in_use=" << req->in_use << " op_type="
                      << (req->operation_type == nixlLibfabricReq::WRITE    ? "WRITE" :
                              req->operation_type == nixlLibfabricReq::READ ? "READ" :
                              req->operation_type == nixlLibfabricReq::SEND ? "SEND" :
                                                                              "RECV");
        } else {
            NIXL_WARN << "No request found for zero-flags completion context " << comp->op_context;
        }

        // Check if this might be a spurious completion with flags=0
        if (flags == 0) {
            NIXL_WARN << "Completion with zero flags detected - this may be a spurious completion "
                         "or cleanup event";
            // Don't treat zero flags as a fatal error, just skip processing
            return NIXL_SUCCESS;
        }

        NIXL_ERROR << "Unknown completion flags=" << std::hex << flags << " data=" << comp->data
                   << " context=" << comp->op_context;
        return NIXL_ERR_BACKEND;
    }
}

// Handle local send completions (establishConnection, genNotif)
nixl_status_t
nixlLibfabricRail::processLocalSendCompletion(struct fi_cq_data_entry *comp) const {
    // Find the request from context to access the completion callback
    nixlLibfabricReq *req = findRequestFromContext(comp->op_context);
    if (req && req->in_use) { // Only process if request is still valid and in use
        // Call completion callback if it exists
        if (req->completion_callback) {
            NIXL_TRACE << "Calling completion callback for send request " << req->xfer_id;
            req->completion_callback(NIXL_SUCCESS);
            NIXL_TRACE << "Completion callback completed for send";
        }
        releaseRequest(req);
    } else if (req && !req->in_use) {
        NIXL_WARN << "Completion received for already released send request " << req->xfer_id
                  << " on rail " << rail_id << " - skipping to prevent double-free";
    } else {
        NIXL_ERROR << "No request found for send completion context " << comp->op_context
                   << " on rail " << rail_id;
        return NIXL_ERR_BACKEND;
    }

    return NIXL_SUCCESS;
}

// Handle local transfer completions (both read and write operations from postXfer)
nixl_status_t
nixlLibfabricRail::processLocalTransferCompletion(struct fi_cq_data_entry *comp,
                                                  const char *operation_type) const {
    // Find the request from context to access the completion callback
    nixlLibfabricReq *req = findRequestFromContext(comp->op_context);
    if (req && req->in_use) { // Only process if request is still valid and in use
        // Call completion callback if it exists
        if (req->completion_callback) {
            NIXL_TRACE << "Calling completion callback for " << operation_type << " request "
                       << req->xfer_id;
            req->completion_callback(NIXL_SUCCESS);
            NIXL_TRACE << "Completion callback completed for " << operation_type;
        }
        releaseRequest(req);
    } else if (req && !req->in_use) {
        NIXL_WARN << "Completion received for already released " << operation_type << " request "
                  << req->xfer_id << " on rail " << rail_id << " - skipping to prevent double-free";
    } else {
        NIXL_ERROR << "No request found for " << operation_type << " completion context "
                   << comp->op_context << " on rail " << rail_id;
        return NIXL_ERR_BACKEND;
    }

    return NIXL_SUCCESS;
}

// Handle remote receive completions (conn_req, conn_ack, notification messages)
nixl_status_t
nixlLibfabricRail::processRecvCompletion(struct fi_cq_data_entry *comp, fi_addr_t src_addr) const {
    // Get the request from context to access the received buffer
    nixlLibfabricReq *req = findRequestFromContext(comp->op_context);
    if (!req) {
        NIXL_ERROR << "No request found for receive completion context on rail " << rail_id;
        return NIXL_ERR_BACKEND;
    }
    // Decode the immediate data format
    uint64_t msg_type = NIXL_GET_MSG_TYPE_FROM_IMM(comp->data);
    uint32_t xfer_id = NIXL_GET_XFER_ID_FROM_IMM(comp->data);
    NIXL_TRACE << "Received control message type " << msg_type << " src_addr=" << src_addr
               << " XFER_ID=" << xfer_id << " imm_data=" << std::hex << comp->data << std::dec;

    nixl_status_t result = NIXL_SUCCESS;

    // HANDSHAKE needs no sender: it can arrive before we have inserted the peer into our AV,
    // and it carries the sender's name in its payload.
    const bool needs_sender =
        (msg_type == NIXL_LIBFABRIC_MSG_NOTIFICTION || msg_type == NIXL_LIBFABRIC_MSG_XFER_ERROR);
    const uint32_t agent_idx = needs_sender ? resolveSourceAddress(src_addr) : kUnknownAgentIdx;

    if (needs_sender && agent_idx == kUnknownAgentIdx) {
        NIXL_ERROR << "Cannot attribute control message type " << msg_type << " XFER_ID=" << xfer_id
                   << " on rail " << rail_id << " to a peer: src_addr=" << src_addr
                   << " is not a known sender. Dropping the message; the initiator will not "
                      "see this transfer complete.";
        // Handled by dropping it; not an error for whichever caller progressed the CQ.
    } else if (msg_type == NIXL_LIBFABRIC_MSG_NOTIFICTION) {
        NIXL_TRACE << "Processing notification request on rail " << rail_id
                   << " Xfer_id :" << xfer_id;

        // Create string from received buffer using the actual received length from completion entry
        std::string message(static_cast<char *>(req->buffer), comp->len);

        NIXL_TRACE << "Adding message: " << message << " to the notification list on rail "
                   << rail_id;

        if (notificationCallback) {
            notificationCallback(message, agent_idx);
            NIXL_TRACE << "Notification stored via callback";
        } else {
            NIXL_ERROR << "No notification callback set!";
            result = NIXL_ERR_BACKEND;
        }
    } else if (msg_type == NIXL_LIBFABRIC_MSG_XFER_ERROR) {
        if (comp->len < sizeof(XferErrorPayload)) {
            NIXL_ERROR << "Transfer-error message too short on rail " << rail_id
                       << " (len=" << comp->len << ")";
            result = NIXL_ERR_BACKEND;
        } else if (xferErrorCallback) {
            XferErrorPayload payload;
            memcpy(&payload, req->buffer, sizeof(payload));
            NIXL_DEBUG << "Received transfer-error message on rail " << rail_id
                       << " XFER_ID=" << xfer_id << " agent_idx=" << agent_idx
                       << " final_completions=" << payload.final_completions;
            xferErrorCallback(static_cast<uint16_t>(xfer_id), agent_idx, payload.final_completions);
        } else {
            NIXL_ERROR << "No transfer-error callback set on rail " << rail_id;
            result = NIXL_ERR_BACKEND;
        }
    } else if (msg_type == NIXL_LIBFABRIC_MSG_HANDSHAKE) {
        if (comp->len < 4) {
            NIXL_ERROR << "Handshake message too short on rail " << rail_id << " (len=" << comp->len
                       << ")";
            result = NIXL_ERR_BACKEND;
        } else if (handshakeCallback) {
            std::string payload(static_cast<const char *>(req->buffer), comp->len);
            handshakeCallback(payload);
        } else {
            NIXL_WARN << "No handshake callback set; dropping handshake message";
        }
    } else {
        NIXL_ERROR << "Unknown message type: " << std::hex << msg_type << std::dec;
        result = NIXL_ERR_BACKEND;
    }

    // Clear the receive buffer after processing
    memset(req->buffer, 0, req->buffer_size);

    releaseRequest(req);

    // Post a new receive using new resource management system
    nixlLibfabricReq *new_req = allocateControlRequest(NIXL_LIBFABRIC_SEND_RECV_BUFFER_SIZE,
                                                       LibfabricUtils::getNextXferId());
    if (!new_req) {
        NIXL_ERROR << "Failed to allocate request for subsequent receive on rail " << rail_id;
        return NIXL_ERR_BACKEND;
    }
    nixl_status_t status = postRecv(new_req);
    if (status != NIXL_SUCCESS) {
        NIXL_ERROR << "Failed to post subsequent receive on rail " << rail_id;
        releaseRequest(new_req);
        return status;
    }
    return result;
}

// Handle remote write completions (data arrival notification)
nixl_status_t
nixlLibfabricRail::processRemoteWriteCompletion(struct fi_cq_data_entry *comp,
                                                fi_addr_t src_addr) const {
    // Decode the immediate data format
    uint64_t msg_type = NIXL_GET_MSG_TYPE_FROM_IMM(comp->data);
    uint32_t xfer_id = NIXL_GET_XFER_ID_FROM_IMM(comp->data);

    // For remote write completions, we don't need to post a new receive
    // The write operation doesn't consume a receive buffer
    if (msg_type == NIXL_LIBFABRIC_MSG_TRANSFER) {
        const uint32_t agent_idx = resolveSourceAddress(src_addr);
        if (agent_idx == kUnknownAgentIdx) {
            NIXL_ERROR << "Remote write completion on rail " << rail_id
                       << " from unknown src_addr=" << src_addr << " XFER_ID=" << xfer_id
                       << "; cannot credit it to a pending notification";
            // Handled by dropping it; not an error for whichever caller progressed the CQ.
            return NIXL_SUCCESS;
        }

        NIXL_TRACE << "Remote write completion on rail " << rail_id << " - received " << comp->len
                   << " bytes" << " agent_idx=" << agent_idx << " XFER_ID=" << xfer_id
                   << " imm_data=" << std::hex << comp->data << std::dec;

        if (xferIdCallback) {
            xferIdCallback(comp->data, agent_idx);
            NIXL_TRACE << "Called XFER_ID callback for XFER_ID " << xfer_id;
        } else {
            NIXL_ERROR << "No XFER_ID callback set for rail " << rail_id;
            return NIXL_ERR_BACKEND;
        }
    }
    return NIXL_SUCCESS;
}

// Per-Rail Libfabric Operation Wrappers

nixl_status_t
nixlLibfabricRail::postRecv(nixlLibfabricReq *req) const {
    if (!req || !req->buffer) {
        NIXL_ERROR << "Invalid request or buffer for receive on rail " << rail_id;
        return NIXL_ERR_INVALID_PARAM;
    }

    struct fi_msg msg = {};
    struct iovec msg_iov;
    void *desc = fi_mr_desc(req->mr); // Use request's MR

    // Setup message structure using request's buffer
    msg_iov.iov_base = req->buffer;
    msg_iov.iov_len = req->buffer_size;

    msg.msg_iov = &msg_iov;
    msg.desc = &desc;
    msg.iov_count = 1;
    msg.addr = FI_ADDR_UNSPEC;
    msg.context = &req->ctx; // Use request's context directly
    msg.data = 0;

    NIXL_TRACE << "Posting receive on endpoint=" << endpoint << " buffer=" << req->buffer
               << " size=" << req->buffer_size << " context=" << &req->ctx;

    int ret;
    {
        const std::lock_guard<std::mutex> ep_lock(ep_mutex_);
        ret = fi_recvmsg(endpoint, &msg, 0);
    }
    if (ret) {
        NIXL_ERROR << "fi_recvmsg failed on rail " << rail_id << ": " << fi_strerror(-ret);
        return NIXL_ERR_BACKEND;
    }

    NIXL_TRACE << "Receive posted successfully";
    return NIXL_SUCCESS;
}

nixl_status_t
nixlLibfabricRail::postSend(uint64_t immediate_data, fi_addr_t dest_addr, nixlLibfabricReq *req) {
    if (req->buffer_size == 0 || req->buffer_size > NIXL_LIBFABRIC_SEND_RECV_BUFFER_SIZE) {
        NIXL_ERROR << "Invalid message size=" << req->buffer_size
                   << " (max: " << NIXL_LIBFABRIC_SEND_RECV_BUFFER_SIZE << ")";
        return NIXL_ERR_INVALID_PARAM;
    }

    // Prepare descriptor
    void *desc = fi_mr_desc(req->mr);

    NIXL_TRACE << "Sending data on endpoint=" << endpoint << " buffer=" << req->buffer
               << " size=" << req->buffer_size << " immediate_data=" << std::hex << immediate_data
               << " msg_type=" << NIXL_GET_MSG_TYPE_FROM_IMM(immediate_data)
               << " XFER_ID=" << NIXL_GET_XFER_ID_FROM_IMM(immediate_data)
               << " dest_addr=" << dest_addr << std::dec << " context=" << &req->ctx;

    int ret = -FI_EAGAIN;
    int attempt = 0;
    const auto eagain_timeout = getEagainTimeout();
    std::optional<std::chrono::steady_clock::time_point> first_eagain;

    while (true) {
        // Libfabric fi_senddata call
        {
            const std::lock_guard<std::mutex> ep_lock(ep_mutex_);
            ret = fi_senddata(endpoint,
                              req->buffer,
                              req->buffer_size,
                              desc,
                              immediate_data,
                              dest_addr,
                              &req->ctx);
        }

        if (ret == 0) {
            NIXL_TRACE << "Send posted successfully"
                       << (attempt > 0 ? " after " + std::to_string(attempt + 1) + " attempts" :
                                         "");
            return NIXL_SUCCESS;
        }

        if (ret == -FI_EAGAIN) {
            attempt++;
            const auto now = std::chrono::steady_clock::now();
            if (!first_eagain.has_value()) {
                first_eagain = now;
            }
            const auto elapsed_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(now - *first_eagain).count();
            if (eagain_timeout.count() == 0 || (now - *first_eagain) >= eagain_timeout) {
                NIXL_ERROR << "fi_senddata timed out on -FI_EAGAIN on rail " << rail_id
                           << " dest_addr=" << dest_addr << " after " << elapsed_ms << " ms ("
                           << attempt << " attempts)";
                return NIXL_ERR_BACKEND;
            }

            if (attempt % NIXL_LIBFABRIC_LOG_INTERVAL_ATTEMPTS == 0) {
                NIXL_DEBUG << "fi_senddata still retrying EAGAIN on rail " << rail_id << " after "
                           << attempt << " attempts (" << elapsed_ms << " ms)";
            } else {
                NIXL_TRACE << "fi_senddata returned EAGAIN on rail " << rail_id
                           << ", retrying (attempt " << attempt << ")";
            }

            // Progress completion queue to drain pending completions before retry
            if (!progress_thread_enabled_) {
                nixl_status_t progress_status = progressCompletionQueue();
                if (progress_status != NIXL_SUCCESS && progress_status != NIXL_IN_PROG) {
                    NIXL_ERROR << "progressCompletionQueue failed on rail " << rail_id
                               << " during fi_senddata retry";
                    return progress_status;
                }
                if (progress_status == NIXL_SUCCESS) {
                    NIXL_TRACE << "Progressed completions on rail " << rail_id << " before retry";
                } else {
                    std::this_thread::yield();
                }
            } else {
                std::this_thread::yield();
            }

            continue;
        } else {
            // Other error - don't retry, fail immediately
            break;
        }
    }

    NIXL_ERROR << "fi_senddata failed on rail " << rail_id << ": " << fi_strerror(-ret);
    return NIXL_ERR_BACKEND;
}

/****************************************
 * PT-owns-endpoint: post queue methods
 ****************************************/

void
nixlLibfabricRail::failPostRequest(nixlLibfabricReq *req, nixl_status_t status) {
    if (!req) {
        return;
    }
    if (req->completion_callback) {
        // Completion is notified also for failed requests so transfer counters still converge.
        req->completion_callback(status);
    }
    releaseRequest(req);
}

int
nixlLibfabricRail::tryPostOneDeferred(const nixlLibfabricPostRequest &pr) {
    if (pr.type == nixlLibfabricPostRequest::WRITE) {
        struct iovec iov {};

        iov.iov_base = pr.local_addr;
        iov.iov_len = pr.length;

        struct fi_rma_iov rma_iov {};

        rma_iov.addr = pr.remote_addr;
        rma_iov.len = pr.length;
        rma_iov.key = pr.remote_key;

        void *desc = pr.local_desc;
        struct fi_msg_rma msg = {};
        msg.msg_iov = &iov;
        msg.desc = &desc;
        msg.iov_count = 1;
        msg.addr = pr.dest_addr;
        msg.rma_iov = &rma_iov;
        msg.rma_iov_count = 1;
        msg.context = &pr.req->ctx;
        msg.data = pr.immediate_data;

        const std::lock_guard<std::mutex> ep_lock(ep_mutex_);
        return fi_writemsg(endpoint, &msg, pr.fi_flags | FI_REMOTE_CQ_DATA);
    }

    struct iovec iov {};

    iov.iov_base = pr.local_addr;
    iov.iov_len = pr.length;

    struct fi_rma_iov rma_iov {};

    rma_iov.addr = pr.remote_addr;
    rma_iov.len = pr.length;
    rma_iov.key = pr.remote_key;

    void *desc = pr.local_desc;
    struct fi_msg_rma msg = {};
    msg.msg_iov = &iov;
    msg.desc = &desc;
    msg.iov_count = 1;
    msg.addr = pr.dest_addr;
    msg.rma_iov = &rma_iov;
    msg.rma_iov_count = 1;
    msg.context = &pr.req->ctx;

    const std::lock_guard<std::mutex> ep_lock(ep_mutex_);
    return fi_readmsg(endpoint, &msg, pr.fi_flags);
}

nixl_status_t
nixlLibfabricRail::enqueuePost(const nixlLibfabricPostRequest &req) {
    const auto timeout = getEagainTimeout();
    if (!post_ring_.tryPush(req, timeout)) {
        NIXL_ERROR << "Post queue full on rail " << rail_id << " after waiting " << timeout.count()
                   << " ms";
        return NIXL_ERR_BACKEND;
    }
    return NIXL_SUCCESS;
}

void
nixlLibfabricRail::enqueueDeferredPost(const DeferredPostEntry &entry) {
    auto &peer_q = deferred_by_peer_[entry.pr.dest_addr];
    if (peer_q.empty()) {
        deferred_peer_order_.push_back(entry.pr.dest_addr);
    }
    peer_q.push_back(entry);
    ++deferred_post_count_;
}

nixl_status_t
nixlLibfabricRail::drainPostQueue() {
    int posted = 0;
    const auto eagain_timeout = getEagainTimeout();
#if HAVE_CUDA
    // Applying the engine's CUDA context takes the engine's context lock, so a CUDA post reuses
    // the context that an earlier CUDA post of this drain applied, as long as:
    // - the post is for the same device,
    // - the engine has not changed what it applies since (cudaCtxGeneration()). A registration
    //   that turns the CUDA address workaround off, or sets its context, changes the generation
    //   before it returns, so a post of the memory it registered always sees the change,
    // - this thread's current context is still the one the apply left. Provider code that a post
    //   or a CQ read runs can change it.
    // None of these checks takes a lock. A failed apply is not reused: the next post applies again.
    bool cuda_ctx_valid = false;
    int cuda_ctx_device = -1;
    uint64_t cuda_ctx_gen = 0;
    CUcontext cuda_ctx_current = nullptr;
#endif

    auto ensureCudaContext = [&](const nixlLibfabricPostRequest &pr) -> bool {
#if HAVE_CUDA
        if (!pr.is_cuda_vram) {
            return true;
        }
        const uint64_t ctx_gen = LibfabricUtils::cudaCtxGeneration();
        CUcontext current_ctx = nullptr;
        if (!cuda_ctx_valid || pr.device_id != cuda_ctx_device || ctx_gen != cuda_ctx_gen ||
            cuCtxGetCurrent(&current_ctx) != CUDA_SUCCESS || current_ctx != cuda_ctx_current) {
            cuda_ctx_valid = false;
            bool use_cuda_addr_wa = false;
            nixl_status_t status = LibfabricUtils::cudaSetCtx(use_cuda_addr_wa);
            if (status != NIXL_SUCCESS) {
                failPostRequest(pr.req, status);
                NIXL_ERROR << "Failed to set CUDA context, while posting deferred descriptor";
                return false;
            }
            if (!use_cuda_addr_wa) {
                cudaError_t cuda_ret = cudaSetDevice(pr.device_id);
                if (cuda_ret != cudaSuccess) {
                    failPostRequest(pr.req, NIXL_ERR_BACKEND);
                    NIXL_ERROR << "Failed to set CUDA device " << pr.device_id
                               << " while posting deferred descriptor: "
                               << cudaGetErrorString(cuda_ret);
                    return false;
                }
            }
            cuda_ctx_valid = cuCtxGetCurrent(&cuda_ctx_current) == CUDA_SUCCESS;
            cuda_ctx_device = pr.device_id;
            cuda_ctx_gen = ctx_gen;
        }
#else
        (void)pr;
#endif
        return true;
    };

    // Drain up to POST_MAX_BATCH_SIZE hardware post attempts per tick so other rails and
    // healthy peers are never head-of-line blocked by a single degraded peer returning -FI_EAGAIN.
    size_t post_attempts = 0;

    // Phase 1: Fairly retry deferred peers in round-robin order while preserving strict per-peer
    // FIFO inside deferred_by_peer_[peer]. Reserve half of the per-tick attempt budget for Phase 2
    // whenever fresh requests are waiting in post_ring_, so congested peers cannot starve fresh
    // traffic and rotating peers to the back prevents a congested prefix from starving recovered
    // deferred peers beyond phase1_budget.
    const size_t phase1_budget =
        post_ring_.empty() ? POST_MAX_BATCH_SIZE : (POST_MAX_BATCH_SIZE / 2);
    const size_t initial_peers = deferred_peer_order_.size();
    for (size_t p_idx = 0; p_idx < initial_peers && post_attempts < phase1_budget; ++p_idx) {
        const fi_addr_t peer = deferred_peer_order_.front();
        deferred_peer_order_.pop_front();

        auto peer_it = deferred_by_peer_.find(peer);
        if (peer_it == deferred_by_peer_.end() || peer_it->second.empty()) {
            if (peer_it != deferred_by_peer_.end()) {
                deferred_by_peer_.erase(peer_it);
            }
            continue;
        }

        auto &peer_q = peer_it->second;
        while (!peer_q.empty() && post_attempts < phase1_budget) {
            // Charge every processed deferred entry (including expired and CUDA-failed entries)
            // against phase1_budget so one peer cannot monopolize a tick or starve Phase 2.
            ++post_attempts;
            DeferredPostEntry &entry = peer_q.front();
            const auto now = std::chrono::steady_clock::now();
            if (eagain_timeout.count() == 0 || (now - entry.first_eagain) >= eagain_timeout) {
                const auto elapsed_ms =
                    std::chrono::duration_cast<std::chrono::milliseconds>(now - entry.first_eagain)
                        .count();
                NIXL_ERROR << "drainPostQueue: deferred post timed out on -FI_EAGAIN on rail "
                           << rail_id << " dest_addr=" << entry.pr.dest_addr << " after "
                           << elapsed_ms << " ms (" << entry.retries << " retries)";
                nixlLibfabricReq *req = entry.pr.req;
                peer_q.pop_front();
                --deferred_post_count_;
                failPostRequest(req, NIXL_ERR_BACKEND);
                continue;
            }

            if (!ensureCudaContext(entry.pr)) {
                peer_q.pop_front();
                --deferred_post_count_;
                continue;
            }
            // Deferred posts have FI_MORE stripped so they never leave a partial batch unflushed.
            entry.pr.fi_flags &= ~static_cast<uint64_t>(FI_MORE);
            const int ret = tryPostOneDeferred(entry.pr);
            if (ret == 0) {
                peer_q.pop_front();
                --deferred_post_count_;
                posted++;
                if (posted % POST_POLL_INTERLEAVE_RATIO == 0) {
                    pollForCompletions();
                }
            } else if (ret == -FI_EAGAIN) {
                entry.retries++;
                pollForCompletions();
                break; // Stop retrying this peer on this tick; rotate it to the back below.
            } else {
                NIXL_ERROR << "drainPostQueue: deferred post failed ret=" << ret << " ("
                           << fi_strerror(-ret) << ") on rail " << rail_id;
                nixlLibfabricReq *req = entry.pr.req;
                peer_q.pop_front();
                --deferred_post_count_;
                failPostRequest(req, NIXL_ERR_BACKEND);
            }
        }

        if (peer_q.empty()) {
            deferred_by_peer_.erase(peer_it);
        } else {
            deferred_peer_order_.push_back(peer);
        }
    }

    // Phase 2: Pop fresh entries from the MPSC ring within the remaining tick budget.
    // Always clear FI_MORE on the asynchronous drain path: any entry may independently defer on
    // -FI_EAGAIN, fail with a provider/CUDA error, or be truncated by an enqueuePost() timeout,
    // and portable libfabric providers do not guarantee a flush recovery op when a terminating
    // write fails. Direct synchronous batching (postWriteBatch) remains unaffected.
    size_t ring_pops = 0;
    nixlLibfabricPostRequest pr;
    while (post_attempts < POST_MAX_BATCH_SIZE && ring_pops < POST_MAX_BATCH_SIZE &&
           post_ring_.pop(pr)) {
        ++ring_pops;
        pr.fi_flags &= ~static_cast<uint64_t>(FI_MORE);

        if (deferred_by_peer_.count(pr.dest_addr) > 0 && eagain_timeout.count() > 0) {
            // Preserve per-peer FIFO behind any older deferred entry for the same peer.
            enqueueDeferredPost(DeferredPostEntry{pr, std::chrono::steady_clock::now(), 0});
            continue;
        }

        if (!ensureCudaContext(pr)) {
            continue;
        }

        ++post_attempts;
        const int ret = tryPostOneDeferred(pr);
        if (ret == 0) {
            posted++;
            if (posted % POST_POLL_INTERLEAVE_RATIO == 0) {
                pollForCompletions();
            }
        } else if (ret == -FI_EAGAIN) {
            if (eagain_timeout.count() == 0) {
                NIXL_ERROR << "drainPostQueue: post failed immediately on -FI_EAGAIN "
                           << "(eagain_timeout_ms=0) on rail " << rail_id
                           << " dest_addr=" << pr.dest_addr;
                failPostRequest(pr.req, NIXL_ERR_BACKEND);
            } else {
                enqueueDeferredPost(DeferredPostEntry{pr, std::chrono::steady_clock::now(), 1});
                pollForCompletions();
            }
        } else {
            NIXL_ERROR << "drainPostQueue: post failed ret=" << ret << " (" << fi_strerror(-ret)
                       << ") on rail " << rail_id;
            failPostRequest(pr.req, NIXL_ERR_BACKEND);
        }
    }

    return NIXL_SUCCESS;
}

nixl_status_t
nixlLibfabricRail::postWrite(const void *local_buffer,
                             size_t length,
                             void *local_desc,
                             uint64_t immediate_data,
                             fi_addr_t dest_addr,
                             uint64_t remote_addr,
                             uint64_t remote_key,
                             nixlLibfabricReq *req,
                             uint64_t fi_flags) {
    if (!req) {
        NIXL_ERROR << "Invalid request for write on rail " << rail_id;
        return NIXL_ERR_INVALID_PARAM;
    }

    NIXL_TRACE << "Posting RDMA write on endpoint=" << endpoint << " local_buffer=" << local_buffer
               << " length=" << length << " immediate_data=" << immediate_data
               << " dest_addr=" << dest_addr << " remote_addr=" << (void *)remote_addr
               << " remote_key=" << remote_key << " context=" << &req->ctx;

    int ret = -FI_EAGAIN;
    int attempt = 0;
    const auto eagain_timeout = getEagainTimeout();
    std::optional<std::chrono::steady_clock::time_point> first_eagain;

    struct iovec iov {};

    iov.iov_base = const_cast<void *>(local_buffer);
    iov.iov_len = length;

    struct fi_rma_iov rma_iov {};

    rma_iov.addr = remote_addr;
    rma_iov.len = length;
    rma_iov.key = remote_key;

    struct fi_msg_rma msg = {};
    msg.msg_iov = &iov;
    msg.desc = &local_desc;
    msg.iov_count = 1;
    msg.addr = dest_addr;
    msg.rma_iov = &rma_iov;
    msg.rma_iov_count = 1;
    msg.context = &req->ctx;
    msg.data = immediate_data;

    while (true) {
        {
            const std::lock_guard<std::mutex> ep_lock(ep_mutex_);
            const uint64_t effective_flags =
                (fi_flags & ~static_cast<uint64_t>(FI_MORE)) | FI_REMOTE_CQ_DATA;
            ret = fi_writemsg(endpoint, &msg, effective_flags);
        }

        if (ret == 0) {
            NIXL_TRACE << "RDMA write posted successfully"
                       << (attempt > 0 ? " after " + std::to_string(attempt + 1) + " attempts" :
                                         "");
            return NIXL_SUCCESS;
        }

        if (ret == -FI_EAGAIN) {
            attempt++;
            const auto now = std::chrono::steady_clock::now();
            if (!first_eagain.has_value()) {
                first_eagain = now;
            }
            const auto elapsed_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(now - *first_eagain).count();
            if (eagain_timeout.count() == 0 || (now - *first_eagain) >= eagain_timeout) {
                NIXL_ERROR << "fi_writemsg timed out on -FI_EAGAIN on rail " << rail_id
                           << " dest_addr=" << dest_addr << " after " << elapsed_ms << " ms ("
                           << attempt << " attempts)";
                return NIXL_ERR_BACKEND;
            }

            if (attempt % NIXL_LIBFABRIC_LOG_INTERVAL_ATTEMPTS == 0) {
                NIXL_DEBUG << "fi_writemsg still retrying EAGAIN on rail " << rail_id << " after "
                           << attempt << " attempts (" << elapsed_ms << " ms)";
            } else {
                NIXL_TRACE << "fi_writemsg returned EAGAIN on rail " << rail_id
                           << ", retrying (attempt " << attempt << ")";
            }

            if (!progress_thread_enabled_) {
                nixl_status_t progress_status = progressCompletionQueue();
                if (progress_status != NIXL_SUCCESS && progress_status != NIXL_IN_PROG) {
                    NIXL_ERROR << "progressCompletionQueue failed on rail " << rail_id
                               << " during fi_writemsg retry";
                    return progress_status;
                }
                if (progress_status == NIXL_SUCCESS) {
                    NIXL_TRACE << "Progressed completions on rail " << rail_id << " before retry";
                } else {
                    std::this_thread::yield();
                }
            } else {
                std::this_thread::yield();
            }

            continue;
        } else {
            break;
        }
    }

    NIXL_ERROR << "fi_writemsg failed on rail " << rail_id << ": " << fi_strerror(-ret);
    return NIXL_ERR_BACKEND;
}

nixl_status_t
nixlLibfabricRail::postWriteBatch(const nixlLibfabricPostRequest *writes,
                                  size_t count,
                                  size_t &posted_out) {
    posted_out = 0;
    int attempt = 0;
    const auto eagain_timeout = getEagainTimeout();
    std::optional<std::chrono::steady_clock::time_point> first_eagain;
    std::unique_lock<std::mutex> ep_lock(ep_mutex_);

    while (posted_out < count) {
        const nixlLibfabricPostRequest &write = writes[posted_out];
        if (!write.req) {
            NIXL_ERROR << "Invalid request for batched write on rail " << rail_id;
            return NIXL_ERR_INVALID_PARAM;
        }

        struct iovec iov {};

        iov.iov_base = write.local_addr;
        iov.iov_len = write.length;

        struct fi_rma_iov rma_iov {};

        rma_iov.addr = write.remote_addr;
        rma_iov.len = write.length;
        rma_iov.key = write.remote_key;

        void *local_desc = write.local_desc;
        struct fi_msg_rma msg = {};
        msg.msg_iov = &iov;
        msg.desc = &local_desc;
        msg.iov_count = 1;
        msg.addr = write.dest_addr;
        msg.rma_iov = &rma_iov;
        msg.rma_iov_count = 1;
        msg.context = &write.req->ctx;
        msg.data = write.immediate_data;

        // Strip FI_MORE on direct batched writes: with bounded -FI_EAGAIN deadlines (or mid-batch
        // errors), a failing entry can return early after an accepted prefix without a terminating
        // write, and libfabric provides no portable flush op to submit buffered FI_MORE prefixes.
        // Single-ep_mutex_ batching across the write group is still preserved.
        const uint64_t effective_flags =
            (write.fi_flags & ~static_cast<uint64_t>(FI_MORE)) | FI_REMOTE_CQ_DATA;
        const int ret = fi_writemsg(endpoint, &msg, effective_flags);
        if (ret == 0) {
            NIXL_TRACE << "RDMA write " << posted_out << "/" << count << " posted on rail "
                       << rail_id
                       << (attempt > 0 ? " after " + std::to_string(attempt + 1) + " attempts" :
                                         "");
            ++posted_out;
            attempt = 0;
            first_eagain.reset();
            continue;
        }

        if (ret != -FI_EAGAIN) {
            NIXL_ERROR << "fi_writemsg failed on rail " << rail_id << ": " << fi_strerror(-ret);
            return NIXL_ERR_BACKEND;
        }

        attempt++;
        const auto now = std::chrono::steady_clock::now();
        if (!first_eagain.has_value()) {
            first_eagain = now;
        }
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(now - *first_eagain).count();
        if (eagain_timeout.count() == 0 || (now - *first_eagain) >= eagain_timeout) {
            NIXL_ERROR << "fi_writemsg batch timed out on -FI_EAGAIN on rail " << rail_id
                       << " dest_addr=" << write.dest_addr << " at entry " << posted_out << "/"
                       << count << " after " << elapsed_ms << " ms (" << attempt << " attempts)";
            return NIXL_ERR_BACKEND;
        }

        if (attempt % NIXL_LIBFABRIC_LOG_INTERVAL_ATTEMPTS == 0) {
            NIXL_DEBUG << "fi_writemsg still retrying EAGAIN on rail " << rail_id << " after "
                       << attempt << " attempts (" << elapsed_ms << " ms)";
        }

        ep_lock.unlock();
        if (!progress_thread_enabled_) {
            const nixl_status_t progress_status = progressCompletionQueue();
            if (progress_status != NIXL_SUCCESS && progress_status != NIXL_IN_PROG) {
                NIXL_ERROR << "progressCompletionQueue failed on rail " << rail_id
                           << " during batched fi_writemsg retry";
                return progress_status;
            }
            if (progress_status == NIXL_IN_PROG) {
                std::this_thread::yield();
            }
        } else {
            std::this_thread::yield();
        }
        ep_lock.lock();
    }

    return NIXL_SUCCESS;
}

nixl_status_t
nixlLibfabricRail::postRead(void *local_buffer,
                            size_t length,
                            void *local_desc,
                            fi_addr_t dest_addr,
                            uint64_t remote_addr,
                            uint64_t remote_key,
                            nixlLibfabricReq *req) {
    if (!req) {
        NIXL_ERROR << "Invalid request for read on rail " << rail_id;
        return NIXL_ERR_INVALID_PARAM;
    }

    NIXL_TRACE << "Posting RDMA read on endpoint=" << std::hex << endpoint
               << " local_buffer=" << local_buffer << " length=" << length
               << " dest_addr=" << dest_addr << " remote_addr=" << (void *)remote_addr
               << " remote_key=" << remote_key << " context=" << &req->ctx;

    int ret = -FI_EAGAIN;
    int attempt = 0;
    const auto eagain_timeout = getEagainTimeout();
    std::optional<std::chrono::steady_clock::time_point> first_eagain;

    while (true) {
        {
            const std::lock_guard<std::mutex> ep_lock(ep_mutex_);
            ret = fi_read(endpoint,
                          local_buffer,
                          length,
                          local_desc,
                          dest_addr,
                          remote_addr,
                          remote_key,
                          &req->ctx);
        }

        if (ret == 0) {
            NIXL_TRACE << "RDMA read posted successfully"
                       << (attempt > 0 ? " after " + std::to_string(attempt + 1) + " attempts" :
                                         "");
            return NIXL_SUCCESS;
        }

        if (ret == -FI_EAGAIN) {
            attempt++;
            const auto now = std::chrono::steady_clock::now();
            if (!first_eagain.has_value()) {
                first_eagain = now;
            }
            const auto elapsed_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(now - *first_eagain).count();
            if (eagain_timeout.count() == 0 || (now - *first_eagain) >= eagain_timeout) {
                NIXL_ERROR << "fi_read timed out on -FI_EAGAIN on rail " << rail_id
                           << " dest_addr=" << dest_addr << " after " << elapsed_ms << " ms ("
                           << attempt << " attempts)";
                return NIXL_ERR_BACKEND;
            }

            if (attempt % NIXL_LIBFABRIC_LOG_INTERVAL_ATTEMPTS == 0) {
                NIXL_DEBUG << "fi_read still retrying EAGAIN on rail " << rail_id << " after "
                           << attempt << " attempts (" << elapsed_ms << " ms)";
            } else {
                NIXL_TRACE << "fi_read returned EAGAIN on rail " << rail_id
                           << ", retrying (attempt " << attempt << ")";
            }

            if (!progress_thread_enabled_) {
                nixl_status_t progress_status = progressCompletionQueue();
                if (progress_status != NIXL_SUCCESS && progress_status != NIXL_IN_PROG) {
                    NIXL_ERROR << "progressCompletionQueue failed on rail " << rail_id
                               << " during fi_read retry";
                    return progress_status;
                }
                if (progress_status == NIXL_SUCCESS) {
                    NIXL_TRACE << "Progressed completions on rail " << rail_id << " before retry";
                } else {
                    std::this_thread::yield();
                }
            } else {
                std::this_thread::yield();
            }

            continue;
        } else {
            break;
        }
    }

    NIXL_ERROR << "fi_read failed on rail " << rail_id << ": " << fi_strerror(-ret);
    return NIXL_ERR_BACKEND;
}

// Memory Registration Methods

bool
nixlLibfabricRail::canRegisterWithDmabuf(nixl_mem_t mem_type, enum fi_hmem_iface iface) const {
#ifdef FI_MR_DMABUF
    // The CUDA driver exports the dmabuf, so the registration covers VRAM_SEG memory
    // whose iface is FI_HMEM_CUDA.
    if (mem_type != VRAM_SEG || iface != FI_HMEM_CUDA) {
        return false;
    }

    // The provider registers device memory through its FI_HMEM support.
    if (!provider_supports_hmem_) {
        return false;
    }

    // The EFA provider accepts FI_MR_DMABUF, and the prefix match also covers efa-direct.
    if (provider_name.rfind("efa", 0) != 0) {
        return false;
    }

    // The provider accepts the flag on a fabric carrying api_version 1.20 or newer.
    if (info == nullptr || info->fabric_attr == nullptr ||
        !FI_VERSION_GE(info->fabric_attr->api_version, FI_VERSION(1, 20))) {
        return false;
    }

    return true;
#else
    (void)mem_type;
    (void)iface;
    return false;
#endif
}

nixl_status_t
nixlLibfabricRail::registerMemory(void *buffer,
                                  size_t length,
                                  nixl_mem_t mem_type,
                                  int device_id,
                                  enum fi_hmem_iface iface,
                                  struct fid_mr **mr_out,
                                  uint64_t *key_out,
                                  const LibfabricUtils::CudaDmabufExport *dmabuf) const {
    if (!buffer || !mr_out || !key_out) {
        NIXL_ERROR << "Invalid parameters on rail " << rail_id;
        return NIXL_ERR_INVALID_PARAM;
    }
    if (!domain) {
        NIXL_ERROR << "Domain not initialized on rail " << rail_id;
        return NIXL_ERR_BACKEND;
    }

    // Determine access flags based on provider capabilities
    uint64_t provider_access_flags;
    if (provider_name == "tcp" || provider_name == "sockets") {
        // TCP provider has more limited memory registration capabilities
        // Use basic flags that are commonly supported
        provider_access_flags = FI_READ | FI_WRITE | FI_REMOTE_READ | FI_REMOTE_WRITE;
    } else if (provider_name == "cxi") {
        // CXI requires FI_RMA_EVENT to allow fi_writedata/fi_writemsg with target events.
        provider_access_flags = FI_REMOTE_WRITE | FI_REMOTE_READ | FI_RMA_EVENT;
    } else {
        // EFA and other providers use standard remote access flags
        provider_access_flags = FI_REMOTE_WRITE | FI_REMOTE_READ;
    }

    struct fid_mr *mr;

    uint64_t requested_key = 0;
    if (provider_name == "tcp" || provider_name == "sockets") {
        // For providers that lack FI_MR_PROV_KEY, use a unique key to avoid conflicts.
        // Under FI_MR_PROV_KEY, requested_key param will be ignored; otherwise, not.
        requested_key = reinterpret_cast<uint64_t>(buffer);

        NIXL_DEBUG << provider_name << " provider=using requested key " << requested_key << " ("
                   << std::hex << requested_key << std::dec << ") for buffer " << buffer
                   << " on rail " << rail_id;
    }

    NIXL_TRACE << "Memory Registration: rail=" << rail_id << " provider=" << provider_name
               << " buffer=" << buffer << " length=" << length << " access_flags=" << std::hex
               << provider_access_flags << std::dec << " requested_key=" << requested_key;

    // Use fi_mr_regattr for enhanced memory registration control
    struct fi_mr_attr mr_attr = {};
    mr_attr.access = provider_access_flags;
    mr_attr.offset = 0;
    mr_attr.requested_key = requested_key;
    mr_attr.context = nullptr;
    mr_attr.auth_key_size = 0;
    mr_attr.auth_key = nullptr;

    // Set HMEM interface based on memory type and provider capability
    if (mem_type == VRAM_SEG) {
        if (provider_supports_hmem_) {
            mr_attr.iface = iface;
            if (iface == FI_HMEM_CUDA) {
                mr_attr.device.cuda = device_id;
                NIXL_DEBUG << "CUDA memory registration - iface: FI_HMEM_CUDA, device.cuda: "
                           << device_id;
            } else if (iface == FI_HMEM_ROCR) {
                // AMD ROCr memory registration
                // ROCr uses HSA agent handles for device identification.
                // The device_id corresponds to the GPU index (0-based).
                // The device.rocr union member was added in libfabric v2.5; on
                // older libfabric the union has no rocr member (and the EFA
                // provider ignores the device handle for ROCr), so the
                // zero-initialized union is sufficient.
#if FI_VERSION(FI_MAJOR_VERSION, FI_MINOR_VERSION) >= FI_VERSION(2, 5)
                mr_attr.device.rocr = device_id;
#endif
                NIXL_DEBUG << "ROCr memory registration - iface: FI_HMEM_ROCR, device_id: "
                           << device_id;
            } else if (iface == FI_HMEM_NEURON) {
                /*
                 * Store a sentinel; libfabric requires this to be initialized.
                 * Libfabric requires the device.neuron field to be set for Neuron HMEM,
                 * but the EFA provider does not use the value. Store an invalid device id
                 * sentinel to both follow the Libfabric spec and cause an error if a
                 * provider uses the value in the future.
                 */
                mr_attr.device.neuron = -1;
                NIXL_DEBUG << "NEURON memory registration - iface: FI_HMEM_NEURON, device_id: "
                           << device_id;
            }
        } else {
            NIXL_WARN << "VRAM memory requested but provider does not support FI_HMEM - falling "
                         "back to system memory registration";
            mr_attr.iface = FI_HMEM_SYSTEM;
        }
    } else {
        mr_attr.iface = FI_HMEM_SYSTEM;
        NIXL_DEBUG << "System memory registration - iface: FI_HMEM_SYSTEM";
    }

    // mr_iov and dmabuf share a union in fi_mr_attr, and the FI_MR_DMABUF flag selects the
    // member the provider reads.
    struct iovec iov;
    uint64_t regattr_flags = 0;
    const bool use_dmabuf =
        dmabuf != nullptr && dmabuf->fd >= 0 && canRegisterWithDmabuf(mem_type, iface);

#ifdef FI_MR_DMABUF
    struct fi_mr_dmabuf dmabuf_desc = {};
    if (use_dmabuf) {
        // The provider registers len bytes at base_addr + offset, where base_addr is the
        // page-aligned start of the exported range.
        dmabuf_desc.fd = dmabuf->fd;
        dmabuf_desc.offset = dmabuf->offset;
        dmabuf_desc.len = length;
        dmabuf_desc.base_addr = dmabuf->base_addr;
        mr_attr.dmabuf = &dmabuf_desc;
        mr_attr.iov_count = 1;
        regattr_flags = FI_MR_DMABUF;
    } else
#endif
    {
        iov.iov_base = buffer;
        iov.iov_len = length;
        mr_attr.mr_iov = &iov;
        mr_attr.iov_count = 1;
    }

    // fi_mr_regattr is a domain-level call, not tied to the endpoint or CQ, so it runs
    // without the EP lock.
    int ret = fi_mr_regattr(domain, &mr_attr, regattr_flags, &mr);

    if (ret && use_dmabuf) {
        // The retry registers the same region by virtual address, which libfabric exports
        // as a dmabuf of its own.
        NIXL_WARN << "fi_mr_regattr with FI_MR_DMABUF failed on rail " << rail_id << ": "
                  << fi_strerror(-ret) << " (buffer=" << buffer << ", length=" << length
                  << ", fd=" << dmabuf->fd << "); retrying as a virtual-address registration";
        mr_attr.mr_iov = &iov;
        iov.iov_base = buffer;
        iov.iov_len = length;
        mr_attr.iov_count = 1;
        // Carries the path that ran into the log below, which is the only per-rail record of
        // which registration a rail ended up with.
        regattr_flags = 0;
        ret = fi_mr_regattr(domain, &mr_attr, 0, &mr);
    }

    if (ret) {
        NIXL_ERROR << "fi_mr_reg failed on rail " << rail_id << ": " << fi_strerror(-ret)
                   << " (buffer=" << buffer << ", length=" << length
                   << ", requested_key=" << requested_key << ")";
        return NIXL_ERR_BACKEND;
    }

    NIXL_DEBUG << "Registered on rail " << rail_id << " via "
               << (regattr_flags == 0 ? "virtual address" : "FI_MR_DMABUF");

    // Only an MR bound to the endpoint (FI_MR_ENDPOINT) needs the lock.
    if (info->domain_attr->mr_mode & FI_MR_ENDPOINT) {
        const std::lock_guard<std::mutex> ep_lock(ep_mutex_);
        ret = fi_mr_bind(mr, &endpoint->fid, 0);
        if (ret) {
            NIXL_ERROR << "fi_mr_bind failed on rail " << rail_id << ": " << fi_strerror(-ret);
            fi_close(&mr->fid);
            return NIXL_ERR_BACKEND;
        }

        ret = fi_mr_enable(mr);
        if (ret) {
            NIXL_ERROR << "fi_mr_enable failed on rail " << rail_id << ": " << fi_strerror(-ret);
            fi_close(&mr->fid);
            return NIXL_ERR_BACKEND;
        }
    }

    uint64_t key = fi_mr_key(mr);
    if (key == FI_KEY_NOTAVAIL) {
        NIXL_ERROR << "fi_mr_key returned FI_KEY_NOTAVAIL on rail " << rail_id;
        deregisterMemory(mr);
        return NIXL_ERR_BACKEND;
    } else {
        NIXL_TRACE << "MR key obtained: " << key << " (" << std::hex << key << std::dec << ")";
    }
    *mr_out = mr;
    *key_out = key;

    NIXL_TRACE << "Memory Registration SUCCESS: rail=" << rail_id << " provider=" << provider_name
               << " buffer=" << buffer << " length=" << length << " mr=" << mr
               << " key=" << *key_out << " registered_range=[" << buffer << " - "
               << (void *)((char *)buffer + length) << "]";

    return NIXL_SUCCESS;
}

nixl_status_t
nixlLibfabricRail::deregisterMemory(struct fid_mr *mr) const {
    if (!mr) {
        NIXL_ERROR << "Invalid MR parameter on rail " << rail_id;
        return NIXL_ERR_INVALID_PARAM;
    }

    // Same rule as registerMemory: only an MR bound to the endpoint needs the EP lock.
    std::unique_lock<std::mutex> ep_lock(ep_mutex_, std::defer_lock);
    if (info->domain_attr->mr_mode & FI_MR_ENDPOINT) {
        ep_lock.lock();
    }
    int ret = fi_close(&mr->fid);
    if (ret) {
        NIXL_ERROR << "fi_close failed on rail " << rail_id << ": " << fi_strerror(-ret);
        return NIXL_ERR_BACKEND;
    }

    return NIXL_SUCCESS;
}

// Address Vector Management Methods

nixl_status_t
nixlLibfabricRail::insertAddress(const void *addr,
                                 uint32_t agent_idx,
                                 fi_addr_t *fi_addr_out) const {
    if (!addr || !fi_addr_out) {
        NIXL_ERROR << "Invalid parameters on rail " << rail_id;
        return NIXL_ERR_INVALID_PARAM;
    }
    if (!av) {
        NIXL_ERROR << "Address vector not initialized on rail " << rail_id;
        return NIXL_ERR_BACKEND;
    }

    int ret;
    {
        const std::lock_guard<std::mutex> ep_lock(ep_mutex_);
        ret = fi_av_insert(av, addr, 1, fi_addr_out, 0, NULL);
    }
    if (ret != 1) {
        NIXL_ERROR << "fi_av_insert failed on rail " << rail_id << ": " << fi_strerror(-ret);
        return NIXL_ERR_BACKEND;
    }

    // Kept together with the insert so the table cannot drift from the AV.
    mapSourceAddress(*fi_addr_out, agent_idx);

    return NIXL_SUCCESS;
}

nixl_status_t
nixlLibfabricRail::removeAddress(fi_addr_t fi_addr) const {
    if (fi_addr == FI_ADDR_UNSPEC) {
        NIXL_ERROR << "Invalid fi_addr parameter on rail " << rail_id;
        return NIXL_ERR_INVALID_PARAM;
    }
    if (!av) {
        NIXL_ERROR << "Address vector not initialized on rail " << rail_id;
        return NIXL_ERR_BACKEND;
    }

    int ret;
    {
        const std::lock_guard<std::mutex> ep_lock(ep_mutex_);
        ret = fi_av_remove(av, &fi_addr, 1, 0);
    }
    if (ret != 0) {
        NIXL_ERROR << "fi_av_remove failed on rail " << rail_id << ": " << fi_strerror(-ret);
        return NIXL_ERR_BACKEND;
    }

    // Clear the mapping so a reused fi_addr is not misattributed to a different peer.
    // Not reachable yet: cleanupConnection() has no callers; disconnect() never removes AV entries.
    {
        std::unique_lock<std::shared_mutex> lk(src_addr_mutex_);
        if (fi_addr < src_addr_to_agent_.size()) {
            src_addr_to_agent_[fi_addr] = kUnknownAgentIdx;
        }
    }

    return NIXL_SUCCESS;
}

void
nixlLibfabricRail::mapSourceAddress(fi_addr_t fi_addr, uint32_t agent_idx) const {
    if (fi_addr == FI_ADDR_NOTAVAIL) {
        NIXL_ERROR << "Refusing to map invalid fi_addr " << fi_addr << " on rail " << rail_id;
        return;
    }

    std::unique_lock<std::shared_mutex> lk(src_addr_mutex_);
    if (fi_addr >= src_addr_to_agent_.size()) {
        src_addr_to_agent_.resize(fi_addr + 1, kUnknownAgentIdx);
    }

    const uint32_t prev = src_addr_to_agent_[fi_addr];
    if (prev != kUnknownAgentIdx && prev != agent_idx) {
        // A reconnect: a duplicate fi_av_insert() returns the existing fi_addr under a fresh
        // index. Last writer wins; transfers in flight under the old index are orphaned.
        NIXL_WARN << "Re-mapping fi_addr " << fi_addr << " on rail " << rail_id
                  << " from agent index " << prev << " to " << agent_idx;
    }
    src_addr_to_agent_[fi_addr] = agent_idx;

    NIXL_TRACE << "Mapped fi_addr " << fi_addr << " -> agent index " << agent_idx << " on rail "
               << rail_id;
}

uint32_t
nixlLibfabricRail::resolveSourceAddress(fi_addr_t src_addr) const {
    if (src_addr == FI_ADDR_NOTAVAIL) {
        return kUnknownAgentIdx;
    }

    std::shared_lock<std::shared_mutex> lk(src_addr_mutex_);
    if (src_addr >= src_addr_to_agent_.size()) {
        return kUnknownAgentIdx;
    }
    return src_addr_to_agent_[src_addr];
}

// Memory Descriptor Helper Methods

void *
nixlLibfabricRail::getMemoryDescriptor(struct fid_mr *mr) const {
    if (!mr) {
        NIXL_ERROR << "Invalid MR parameter on rail " << rail_id;
        return nullptr;
    }
    return fi_mr_desc(mr);
}

uint64_t
nixlLibfabricRail::getMemoryKey(struct fid_mr *mr) const {
    if (!mr) {
        NIXL_ERROR << "Invalid MR parameter on rail " << rail_id;
        return 0;
    }
    return fi_mr_key(mr);
}

// Optimized Resource Management Methods

nixlLibfabricReq *
nixlLibfabricRail::allocateControlRequest(size_t needed_size, uint32_t req_id) const {
    return const_cast<ControlRequestPool &>(control_request_pool_).allocate(needed_size, req_id);
}

nixlLibfabricReq *
nixlLibfabricRail::allocateDataRequest(nixlLibfabricReq::OpType op_type, uint32_t req_id) const {
    return const_cast<DataRequestPool &>(data_request_pool_).allocate(op_type, req_id);
}

void
nixlLibfabricRail::releaseRequest(nixlLibfabricReq *req) const {
    if (!req) {
        NIXL_ERROR << "Null request provided to releaseRequest on rail " << rail_id;
        return;
    }

    // Determine which pool to release to based on operation type
    if (req->operation_type == nixlLibfabricReq::SEND ||
        req->operation_type == nixlLibfabricReq::RECV) {
        control_request_pool_.release(req);
    } else {
        data_request_pool_.release(req);
    }
}

nixlLibfabricReq *
nixlLibfabricRail::findRequestFromContext(void *context) const {
    if (!context) {
        NIXL_ERROR << "Null context provided to findRequestFromContext on rail " << rail_id;
        return nullptr;
    }
    // Every request is posted with &req->ctx as its context, and ctx is the first member of
    // nixlLibfabricReq (static_assert in libfabric_rail.h), so the context is the request itself.
    // Neither pool needs to be consulted or locked.
    nixlLibfabricReq *req = reinterpret_cast<nixlLibfabricReq *>(context);
    NIXL_TRACE << "From context the request xfer_id is : " << req->xfer_id;
    return req;
}

fi_info *
nixlLibfabricRail::getRailInfo() const {
    return info;
}
