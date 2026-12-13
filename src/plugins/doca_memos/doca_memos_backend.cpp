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

#include "doca_memos_backend.h"
#include "doca_memos_cache_layout.h"
#include "doca_memos_transfer_limit.h"

#include <unistd.h>

#include "common/backend.h"
#include "common/nixl_log.h"
#include "nixl_types.h"

#include <absl/strings/str_format.h>
#include <charconv>
#include <cctype>
#include <iomanip>
#include <memory>
#include <algorithm>
#include <chrono>
#include <cstring>

#include <blake2.h>

// DOCA headers
#include <doca_kv_dev.h>
#include <doca_kv_io.h>
#include <doca_kv_nvme_kernel_dev.h>
#include <doca_pe.h>
#include <doca_ctx.h>
#include <doca_error.h>

namespace {

// Metadata for OBJ_SEG memory
class nixlDocaMemosMetadata : public nixlBackendMD {
public:
    nixlDocaMemosMetadata(nixl_mem_t nixl_mem, uint64_t dev_id, const docaMemosKey &key)
        : nixlBackendMD(true),
          nixlMem(nixl_mem),
          devId(dev_id),
          objKey(key) {}

    ~nixlDocaMemosMetadata() = default;

    nixl_mem_t nixlMem;
    uint64_t devId;
    docaMemosKey objKey;
};

[[nodiscard]] bool
isValidPrepXferParams(nixl_xfer_op_t operation,
                      const nixl_meta_dlist_t &local,
                      const nixl_meta_dlist_t &remote,
                      const std::string &remote_agent,
                      const std::string &local_agent) {
    if (operation != NIXL_WRITE && operation != NIXL_READ) {
        NIXL_ERROR << absl::StrFormat("Invalid operation type: %d", operation);
        return false;
    }

    if (remote_agent != local_agent) {
        NIXL_ERROR << absl::StrFormat(
            "Remote agent must match the requesting agent (%s). Got %s", local_agent, remote_agent);
        return false;
    }

    if (local.getType() != DRAM_SEG) {
        NIXL_ERROR << absl::StrFormat("Local memory type must be DRAM_SEG, got %d",
                                      local.getType());
        return false;
    }

    if (remote.getType() != OBJ_SEG) {
        NIXL_ERROR << absl::StrFormat("Remote memory type must be OBJ_SEG, got %d",
                                      remote.getType());
        return false;
    }

    return true;
}

} // anonymous namespace

std::ostream &
operator<<(std::ostream &os, const docaMemosKey &k) {
    NIXL_ASSERT(k.keyLen <= DOCA_MEMOS_MAX_OBJECT_KEY_LEN);
    std::ios::fmtflags flags(os.flags());
    char fill = os.fill();
    os << std::hex << std::setfill('0');
    for (uint32_t i = 0; i < k.keyLen; ++i) {
        os << std::setw(2) << static_cast<unsigned>(k.key[i]);
    }
    os.flags(flags);
    os.fill(fill);
    return os;
}

void
nixlDocaMemosEngine::NvmeKvdevDeleter::operator()(doca_kv_nvme_kernel_dev *dev) const noexcept {
    if (!dev) {
        return;
    }
    // A device is live from create to destroy; there is no started state to unwind.
    doca_error_t result = doca_kv_nvme_kernel_dev_destroy(dev);
    if (result != DOCA_SUCCESS) {
        NIXL_WARN << "Failed to destroy NVMe kernel KV device: " << doca_error_get_descr(result);
    }
}

void
nixlDocaMemosEngine::NvmeKvdevAttrDeleter::operator()(
    doca_kv_nvme_kernel_dev_create_attr *attr) const noexcept {
    if (!attr) {
        return;
    }
    doca_error_t result = doca_kv_nvme_kernel_dev_create_attr_destroy(attr);
    if (result != DOCA_SUCCESS) {
        NIXL_WARN << "Failed to destroy DOCA KV device attributes: "
                  << doca_error_get_descr(result);
    }
}

void
nixlDocaMemosEngine::cleanupDocaResources() {
    kvdev_ = nullptr;
    nvmeKvdev_.reset();
}

nixl_b_params_t
nixlDocaMemosEngine::getPluginParams() {
    return {{"device_name", ""},
            {"num_tasks", std::to_string(kDefaultNumTasks)},
            {"chunk_size", "0"}, // Automatic transfer-limit discovery.
            {"buffer_layout", "ordinary"},
            {"cache_layout_file", ""},
            {"cache_layout_create", "false"},
            {"nguid", kDefaultNguid},
            {"convert_key_to_128bit", "false"}};
}

void
nixlDocaMemosEngine::parseInitParams(const nixl_b_params_t *params) {
    deviceName_ = nixl::getBackendParamDefaulted(params, "device_name", std::string());
    numTasks_ = nixl::getBackendParamDefaulted(params, "num_tasks", kDefaultNumTasks);
    if (numTasks_ == 0) {
        throw std::runtime_error("DOCA_MEMOS: num_tasks must be non-zero");
    }

    // The task-pool ceiling belongs to the I/O context, not the device, so it can be
    // applied here rather than after the device exists. doca_kv_io_set_num_tasks()
    // rejects anything above it outright.
    uint32_t io_max_tasks = 0;
    doca_error_t result = doca_kv_io_cap_get_max_tasks(&io_max_tasks);
    if (result != DOCA_SUCCESS) {
        throw std::runtime_error(std::string("DOCA_MEMOS: doca_kv_io_cap_get_max_tasks failed: ") +
                                 doca_error_get_descr(result));
    }
    if (io_max_tasks > 0 && numTasks_ > io_max_tasks) {
        NIXL_INFO << "Clamping num_tasks from " << numTasks_ << " to I/O context max "
                  << io_max_tasks;
        numTasks_ = io_max_tasks;
    }

    nguid_ = nixl::getBackendParamDefaulted(params, "nguid", std::string(kDefaultNguid));
    convertKeyTo128bit_ = nixl::getBackendParamDefaulted(params, "convert_key_to_128bit", false);
    chunkSize_ = nixl::getBackendParamDefaulted<uint32_t>(params, "chunk_size", 0);
    const auto layout =
        nixl::getBackendParamDefaulted(params, "buffer_layout", std::string("ordinary"));
    if (layout != "ordinary" && layout != "hugetlb_2m") {
        throw std::runtime_error("DOCA_MEMOS: buffer_layout must be ordinary or hugetlb_2m");
    }
    hugepageBuffers_ = layout == "hugetlb_2m";
    cacheLayoutFile_ = nixl::getBackendParamDefaulted(params, "cache_layout_file", std::string());
    createCacheLayout_ = nixl::getBackendParamDefaulted(params, "cache_layout_create", false);
    if (cacheLayoutFile_.empty() && (hugepageBuffers_ || createCacheLayout_)) {
        throw std::runtime_error(
            "DOCA_MEMOS: hugepage mode and layout creation require cache_layout_file");
    }
    if (!cacheLayoutFile_.empty() && (!std::filesystem::path(cacheLayoutFile_).is_absolute() ||
                                      nguid_.empty() || nguid_ == kDefaultNguid)) {
        throw std::runtime_error(
            "DOCA_MEMOS: a managed cache requires an absolute layout path and explicit NGUID");
    }

    if (!params || !params->count("nguid")) {
        NIXL_WARN << "Using default nguid (all zeros); set 'nguid' to override";
    }
}

nixl_status_t
nixlDocaMemosEngine::initDocaDevice() {
    uint32_t max_path_len = 0;
    doca_error_t result = doca_kv_nvme_kernel_dev_cap_get_max_path_len(&max_path_len);
    if (result != DOCA_SUCCESS) {
        NIXL_ERROR << "doca_kv_nvme_kernel_dev_cap_get_max_path_len failed: "
                   << doca_error_get_descr(result);
        return NIXL_ERR_BACKEND;
    }
    if (deviceName_.size() + 1 > max_path_len) {
        NIXL_ERROR << "device_name length " << deviceName_.size() << " exceeds device-reported max "
                   << (max_path_len - 1);
        return NIXL_ERR_INVALID_PARAM;
    }

    uint8_t nguid_bytes[DOCA_KV_DEV_NGUID_LEN] = {0};
    if (!nguid_.empty()) {
        if (nguid_.length() != DOCA_KV_DEV_NGUID_LEN * 2) {
            NIXL_ERROR << "Invalid nguid '" << nguid_ << "' (expected 32 hex chars)";
            return NIXL_ERR_INVALID_PARAM;
        }
        for (size_t i = 0; i < DOCA_KV_DEV_NGUID_LEN; i++) {
            unsigned val = 0;
            const char *first = nguid_.data() + i * 2;
            auto [ptr, ec] = std::from_chars(first, first + 2, val, 16);
            if (ec != std::errc{} || ptr != first + 2) {
                NIXL_ERROR << "Invalid nguid '" << nguid_ << "' (expected 32 hex chars)";
                return NIXL_ERR_INVALID_PARAM;
            }
            nguid_bytes[i] = static_cast<uint8_t>(val);
        }
    }

    // The device is configured through an attribute object and validated at create:
    // the path and the NGUID are both checked against the underlying namespace there,
    // so a mismatch surfaces as a create failure rather than a later start failure.
    doca_kv_nvme_kernel_dev_create_attr *raw_attr = nullptr;
    result = doca_kv_nvme_kernel_dev_create_attr_create(&raw_attr);
    if (result != DOCA_SUCCESS) {
        NIXL_ERROR << "Failed to create DOCA KV device attributes: "
                   << doca_error_get_descr(result);
        return NIXL_ERR_BACKEND;
    }
    std::unique_ptr<doca_kv_nvme_kernel_dev_create_attr, NvmeKvdevAttrDeleter> attr(raw_attr);

    result = doca_kv_nvme_kernel_dev_create_attr_set_path(attr.get(), deviceName_.c_str());
    if (result != DOCA_SUCCESS) {
        NIXL_ERROR << "Failed to set NVMe kernel KV device path: " << doca_error_get_descr(result);
        return NIXL_ERR_BACKEND;
    }

    doca_kv_dev_create_attr *kv_attr =
        doca_kv_nvme_kernel_dev_create_attr_as_kv_dev_create_attr(attr.get());
    if (!kv_attr) {
        NIXL_ERROR << "Failed to convert NVMe kernel KV device attributes to generic";
        return NIXL_ERR_BACKEND;
    }

    result = doca_kv_dev_create_attr_set_nguid(kv_attr, nguid_bytes);
    if (result != DOCA_SUCCESS) {
        NIXL_ERROR << "Failed to set DOCA KV device NGUID: " << doca_error_get_descr(result);
        return NIXL_ERR_BACKEND;
    }

    doca_kv_nvme_kernel_dev *raw_nvme_kvdev = nullptr;
    result = doca_kv_nvme_kernel_dev_create(attr.get(), &raw_nvme_kvdev);
    if (result != DOCA_SUCCESS) {
        NIXL_ERROR << "Failed to create DOCA NVMe kernel KV device: "
                   << doca_error_get_descr(result);
        return NIXL_ERR_BACKEND;
    }
    nvmeKvdev_.reset(raw_nvme_kvdev);

    kvdev_ = doca_kv_nvme_kernel_dev_as_kv_dev(nvmeKvdev_.get());
    if (!kvdev_) {
        NIXL_ERROR << "Failed to convert NVMe kernel KV device to generic KV device";
        cleanupDocaResources();
        return NIXL_ERR_BACKEND;
    }

    NIXL_INFO << "DOCA KV device initialized successfully";

    result = doca_kv_dev_get_max_key_len(kvdev_, &maxKeyLen_);
    if (result != DOCA_SUCCESS) {
        NIXL_ERROR << "doca_kv_dev_get_max_key_len failed: " << doca_error_get_descr(result);
        cleanupDocaResources();
        return NIXL_ERR_BACKEND;
    }
    // Hash mode always submits full-width keys, so a device that can't take them
    // would fail every transfer.
    if (convertKeyTo128bit_ && maxKeyLen_ < DOCA_MEMOS_MAX_OBJECT_KEY_LEN) {
        NIXL_ERROR << "Device max key length " << maxKeyLen_ << " is below the "
                   << DOCA_MEMOS_MAX_OBJECT_KEY_LEN << "-byte keys convert_key_to_128bit produces";
        cleanupDocaResources();
        return NIXL_ERR_INVALID_PARAM;
    }

    result = doca_kv_dev_get_max_value_len(kvdev_, &maxValueLen_);
    if (result != DOCA_SUCCESS) {
        NIXL_ERROR << "doca_kv_dev_get_max_value_len failed: " << doca_error_get_descr(result);
        cleanupDocaResources();
        return NIXL_ERR_BACKEND;
    }
    const long page_size = sysconf(_SC_PAGESIZE);
    const auto base_page_size = page_size > 0 ? static_cast<uint64_t>(page_size) : 0;
    const auto buffer_page_size = hugepageBuffers_ ? nixlMemosHugepageBytes : base_page_size;
    const auto limits = nixlMemosKernelQueueLimits(deviceName_, buffer_page_size);
    if (cacheLayoutFile_.empty()) {
        chunkSize_ = nixlMemosChunkSize(maxValueLen_, limits, chunkSize_);
    } else {
        const auto safe_size = nixlMemosChunkSize(maxValueLen_, limits, 0);
        if (!chunkSize_) {
            chunkSize_ = safe_size;
        }
        if (!chunkSize_ || chunkSize_ > safe_size) {
            NIXL_ERROR << "Cache layout exceeds the safe transfer limit of " << safe_size
                       << " bytes for the configured buffer layout";
            cleanupDocaResources();
            return NIXL_ERR_INVALID_PARAM;
        }

        auto nguid = nguid_;
        std::transform(nguid.begin(), nguid.end(), nguid.begin(), [](unsigned char digit) {
            return static_cast<char>(std::tolower(digit));
        });
        const auto record =
            std::string("nixl-memos-chunk-v1 ") + nguid + " " +
            (hugepageBuffers_ ? "hugetlb_2m" : "ordinary") + " " +
            (convertKeyTo128bit_ ? "hash" : "raw") + " " + std::to_string(chunkSize_) + "\n";
        if (createCacheLayout_) {
            const auto error = nixlMemosCreateLayout(cacheLayoutFile_, record);
            if (error) {
                NIXL_ERROR << "Cannot create cache layout " << cacheLayoutFile_ << ": "
                           << error.message();
                cleanupDocaResources();
                return NIXL_ERR_BACKEND;
            }
        } else if (!nixlMemosMatchesLayout(cacheLayoutFile_, record)) {
            NIXL_ERROR << "Cache layout missing or incompatible: " << cacheLayoutFile_
                       << "; expected " << record;
            cleanupDocaResources();
            return NIXL_ERR_INVALID_PARAM;
        }
    }
    if (chunkSize_ == 0) {
        NIXL_ERROR << "Cannot determine NVMe-KV transfer or segment limit; provide chunk_size "
                      "explicitly and ensure the namespace maximum value length is nonzero";
        cleanupDocaResources();
        return NIXL_ERR_BACKEND;
    }
    if (limits.transferBytes == 0) {
        NIXL_WARN << "Kernel transfer limit unavailable; using explicit chunk_size capped by MXVL";
    }
    NIXL_INFO << "Device max value length: " << maxValueLen_
              << " bytes, kernel transfer limit: " << limits.transferBytes
              << " bytes, buffer-page segment limit: " << limits.segmentBytes
              << " bytes, effective chunk size: " << chunkSize_ << " bytes";

    return NIXL_SUCCESS;
}

nixl_status_t
nixlDocaMemosEngine::createProgressEngine(const nixlBackendInitParams *init_params) {
    try {
        if (init_params->enableProgTh) {
            if (init_params->pthrDelay == 0) {
                NIXL_WARN << "Progress-thread delay is 0us; thread will busy-spin";
            }
            progressEngine_ = std::make_unique<nixlThreadedProgressEngine>(
                nvmeKvdev_.get(),
                numTasks_,
                maxValueLen_,
                std::chrono::microseconds(init_params->pthrDelay));
        } else {
            progressEngine_ = std::make_unique<nixlNoThreadProgressEngine>(
                nvmeKvdev_.get(), numTasks_, maxValueLen_, init_params->syncMode);
        }
    }
    catch (const std::exception &e) {
        NIXL_ERROR << "Failed to create progress engine: " << e.what();
        return NIXL_ERR_BACKEND;
    }

    if (progressEngine_->hasInitError()) {
        NIXL_ERROR << "Progress engine initialization failed";
        return NIXL_ERR_BACKEND;
    }

    return NIXL_SUCCESS;
}

nixlDocaMemosEngine::nixlDocaMemosEngine(const nixlBackendInitParams *init_params)
    : nixlBackendEngine(init_params, nixl_backend_capability_t::LOCAL) {

    NIXL_INFO << "Initializing DOCA KV backend";

    parseInitParams(init_params->customParams);

    if (deviceName_.empty()) {
        NIXL_ERROR << "DOCA KV backend requires 'device_name' parameter to be set";
        NIXL_ERROR << "Example: params[\"device_name\"] = \"/dev/nvme0n1\"";
        throw std::runtime_error("DOCA_MEMOS: device_name is required");
    }

    NIXL_INFO << "Initializing DOCA KV with device_name=" << deviceName_
              << ", num_tasks=" << numTasks_ << ", nguid=" << nguid_
              << ", convert_key_to_128bit=" << (convertKeyTo128bit_ ? "true" : "false");

    if (initDocaDevice() != NIXL_SUCCESS) {
        throw std::runtime_error("DOCA_MEMOS: failed to initialize DOCA device");
    }

    NIXL_INFO << "Creating progress engine";
    if (createProgressEngine(init_params) != NIXL_SUCCESS) {
        throw std::runtime_error("DOCA_MEMOS: failed to create progress engine");
    }

    NIXL_INFO << "DOCA KV backend initialized successfully";
}

nixlDocaMemosEngine::~nixlDocaMemosEngine() {
    NIXL_INFO << "Destroying DOCA KV backend";

    progressEngine_.reset();

    cleanupDocaResources();

    NIXL_INFO << "DOCA KV backend destroyed";
}

bool
nixlDocaMemosEngine::convertToMemosKey(const std::string &meta_info, docaMemosKey &key) {
    if (meta_info.empty()) {
        return false;
    }
    if (meta_info.size() > DOCA_MEMOS_MAX_OBJECT_KEY_LEN * 2) {
        return false;
    }
    if (meta_info.size() & 1) {
        return false;
    }
    auto minfo = meta_info.data();
    key.keyLen = meta_info.size() / 2;
    for (uint32_t i = 0; i < key.keyLen; i++) {
        auto [ptr, ec] = std::from_chars(minfo + i * 2, minfo + i * 2 + 2, key.key[i], 16);
        if (ec != std::errc{} || ptr != minfo + i * 2 + 2) {
            return false;
        }
    }
    return true;
}

bool
nixlDocaMemosEngine::convertStringToBlake2Key(const std::string &meta_info, docaMemosKey &key) {
    if (meta_info.empty()) {
        return false;
    }

    docaMemosKey converted;
    int result = blake2b(converted.key,
                         meta_info.data(),
                         nullptr,
                         DOCA_MEMOS_MAX_OBJECT_KEY_LEN,
                         meta_info.size(),
                         0);
    if (result != 0) {
        return false;
    }

    converted.keyLen = DOCA_MEMOS_MAX_OBJECT_KEY_LEN;
    key = converted;
    return true;
}

// An empty meta_info uses the dev_id bytes. Otherwise meta_info is a hex string,
// or with convert_key_to_128bit an arbitrary string hashed to 128 bits.
bool
nixlDocaMemosEngine::resolveMemosKey(uint64_t dev_id,
                                     const std::string &meta_info,
                                     docaMemosKey &key,
                                     bool convert_key_to_128bit,
                                     size_t max_key_len) {
    if (meta_info.empty()) {
        key.keyLen = sizeof(dev_id);
        memcpy(key.key, &dev_id, key.keyLen);
        NIXL_DEBUG << "resolveMemosKey: empty meta_info, using dev_id bytes";
    } else if (convert_key_to_128bit) {
        if (!convertStringToBlake2Key(meta_info, key)) {
            NIXL_ERROR << "resolveMemosKey: failed to convert meta_info to Blake2b-128 key";
            return false;
        }
        NIXL_DEBUG << "resolveMemosKey: converted meta_info to Blake2b-128 key";
    } else if (convertToMemosKey(meta_info, key)) {
        NIXL_DEBUG << "resolveMemosKey: parsed meta_info as hex (" << key.keyLen << " bytes)";
    } else {
        return false;
    }

    if (key.keyLen > max_key_len) {
        NIXL_ERROR << "resolveMemosKey: " << key.keyLen << "-byte key exceeds device max "
                   << max_key_len;
        return false;
    }
    return true;
}

nixl_status_t
nixlDocaMemosEngine::registerMem(const nixlBlobDesc &mem,
                                 const nixl_mem_t &nixl_mem,
                                 nixlBackendMD *&out) {
    auto supported_mems = getSupportedMems();
    if (std::find(supported_mems.begin(), supported_mems.end(), nixl_mem) == supported_mems.end()) {
        return NIXL_ERR_NOT_SUPPORTED;
    }

    if (nixl_mem == OBJ_SEG) {
        docaMemosKey key;
        if (!resolveMemosKey(mem.devId, mem.metaInfo, key, convertKeyTo128bit_, maxKeyLen_)) {
            NIXL_ERROR << "Failed to convert metaInfo to docaMemosKey: " << mem.metaInfo;
            return NIXL_ERR_INVALID_PARAM;
        }

        auto kv_md = std::make_unique<nixlDocaMemosMetadata>(nixl_mem, mem.devId, key);

        NIXL_DEBUG << "Registered OBJ_SEG memory with devId: " << mem.devId;
        out = kv_md.release();
    } else if (nixl_mem == DRAM_SEG && hugepageBuffers_) {
        std::ifstream maps("/proc/self/smaps");
        if (!nixlMemosIsHugepageRange(mem.addr, mem.len, maps)) {
            NIXL_ERROR << "hugetlb_2m cache layout requires a verified 2 MiB hugetlb DRAM registration";
            return NIXL_ERR_INVALID_PARAM;
        }
        out = new nixlBackendMD(true);
    } else {
        out = nullptr;
    }

    return NIXL_SUCCESS;
}

nixl_status_t
nixlDocaMemosEngine::deregisterMem(nixlBackendMD *meta) {
    delete meta;

    return NIXL_SUCCESS;
}

nixl_status_t
nixlDocaMemosEngine::queryMem(const nixl_reg_dlist_t &descs,
                              std::vector<nixl_query_resp_t> &resp) const {
    return progressEngine_->queryMem(descs, resp, convertKeyTo128bit_, maxKeyLen_);
}

nixl_status_t
nixlDocaMemosEngine::prepXfer(const nixl_xfer_op_t &operation,
                              const nixl_meta_dlist_t &local,
                              const nixl_meta_dlist_t &remote,
                              const std::string &remote_agent,
                              nixlBackendReqH *&handle,
                              const nixl_opt_b_args_t *opt_args) const {
    if (!isValidPrepXferParams(operation, local, remote, remote_agent, localAgent)) {
        return NIXL_ERR_INVALID_PARAM;
    }

    int desc_count = local.descCount();
    if (desc_count == 0) {
        NIXL_ERROR << "Empty descriptor lists";
        return NIXL_ERR_INVALID_PARAM;
    }

    if (remote.descCount() != desc_count) {
        NIXL_ERROR << "Descriptor count mismatch: local=" << desc_count
                   << " remote=" << remote.descCount();
        return NIXL_ERR_INVALID_PARAM;
    }

    auto req_h = std::make_unique<nixlDocaMemosBackendReqH>(0);
    // All writers and readers of a cache share the same chunk boundaries.
    const size_t chunk_size = chunkSize_;
    for (int i = 0; i < desc_count; i++) {
        const auto &local_desc = local[i];
        if (hugepageBuffers_ && !local_desc.metadataP) {
            NIXL_ERROR << "Missing verified hugetlb registration for transfer";
            return NIXL_ERR_INVALID_PARAM;
        }
        if (local_desc.len > chunk_size && maxKeyLen_ < DOCA_MEMOS_MAX_OBJECT_KEY_LEN) {
            return NIXL_ERR_INVALID_PARAM; // Continuations use full-width keys.
        }
        auto *kv_md = static_cast<nixlDocaMemosMetadata *>(remote[i].metadataP);
        if (!kv_md) {
            return NIXL_ERR_INVALID_PARAM;
        }
        size_t offset = 0;
        uint64_t chunk = 0;
        do {
            auto key = kv_md->objKey; // Keep chunk zero at the original key (EXIST).
            if (chunk != 0) {
                std::string input("nixl-memos-chunk-v1");
                input.push_back(static_cast<char>(key.keyLen));
                input.append(reinterpret_cast<const char *>(key.key), key.keyLen);
                for (unsigned b = 0; b < 8; ++b) {
                    input.push_back(static_cast<char>((chunk >> (8 * b)) & 0xff));
                }
                if (!convertStringToBlake2Key(input, key)) {
                    return NIXL_ERR_BACKEND;
                }
            }
            const size_t length = std::min(chunk_size, local_desc.len - offset);
            req_h->objectKeys_.push_back(key);
            req_h->valueIovecs_.push_back(
                {reinterpret_cast<void *>(local_desc.addr + offset), length});
            offset += length;
            ++chunk;
        } while (offset < local_desc.len);
    }
    req_h->taskContexts_.resize(req_h->valueIovecs_.size());
    NIXL_DEBUG << "Prepared transfer: operation=" << operation << ", " << req_h->valueIovecs_.size()
               << " tasks";
    handle = req_h.release();

    return NIXL_SUCCESS;
}

nixl_status_t
nixlDocaMemosEngine::postXfer(const nixl_xfer_op_t &operation,
                              const nixl_meta_dlist_t &local,
                              const nixl_meta_dlist_t &remote,
                              const std::string &remote_agent,
                              nixlBackendReqH *&handle,
                              const nixl_opt_b_args_t *opt_args) const {
    auto req_h = static_cast<nixlDocaMemosBackendReqH *>(handle);
    if (!req_h) {
        return NIXL_ERR_INVALID_PARAM;
    }

    if (operation != NIXL_WRITE && operation != NIXL_READ) {
        NIXL_ERROR << "Unsupported operation type: " << operation;
        return NIXL_ERR_INVALID_PARAM;
    }

    return progressEngine_->postXfer(req_h, operation, local, remote);
}

nixl_status_t
nixlDocaMemosEngine::checkXfer(nixlBackendReqH *handle) const {
    auto req_h = static_cast<nixlDocaMemosBackendReqH *>(handle);
    return progressEngine_->checkXfer(req_h);
}

nixl_status_t
nixlDocaMemosEngine::releaseReqH(nixlBackendReqH *handle) const {
    auto req_h = static_cast<nixlDocaMemosBackendReqH *>(handle);
    if (!req_h) {
        return NIXL_ERR_INVALID_PARAM;
    }

    NIXL_DEBUG << "Releasing request handle with " << req_h->totalTasks_ << " tasks";

    return progressEngine_->releaseRequest(req_h);
}
