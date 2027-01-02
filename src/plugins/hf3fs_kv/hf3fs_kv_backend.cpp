/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "hf3fs_kv_backend.h"

#include "common/backend.h"
#include "common/nixl_log.h"
#include <KvCacheLib.h>
#include <taskflow/taskflow.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <future>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>

namespace {
namespace kv = hf3fs::kvcache::lib;

// StorageClientCode::kChunkNotFound is not exported in the SDK headers.
constexpr int32_t chunk_not_found = 7007;

enum class MemoryMode { DRAM, DRAM_ZC, AUTO };

struct kvConfig {
    static constexpr auto defaultMemConfig = "dram";
    std::string launcher;
    std::string table;
    MemoryMode mode = MemoryMode::DRAM;
    size_t maxBlobBytes = 4 * 1024 * 1024;
    size_t slotBytes = 6 * 1024 * 1024;
    size_t batchSize = 8;
    size_t threadCount = 1;

    explicit kvConfig(const nixl_b_params_t &params) {
        using nixl::getBackendParamDefaulted;
        launcher = getBackendParamDefaulted(params, "launcher_path", launcher);
        table = getBackendParamDefaulted(params, "table", table);
        maxBlobBytes = getBackendParamDefaulted(params, "max_blob_bytes", maxBlobBytes);
        slotBytes = getBackendParamDefaulted(params, "slot_bytes", slotBytes);
        batchSize = getBackendParamDefaulted(params, "batch_size", batchSize);
        threadCount = getBackendParamDefaulted(params, "thread_count", threadCount);
        if (launcher.empty() || table.empty()) {
            throw std::invalid_argument("HF3FS_KV requires launcher_path and table");
        }
        const auto memConfig =
            getBackendParamDefaulted<std::string>(params, "mem_config", defaultMemConfig);
        if (memConfig == "dram_zc") {
            if (slotBytes != maxBlobBytes) {
                throw std::invalid_argument(
                    "HF3FS_KV dram_zc requires slot_bytes == max_blob_bytes");
            }
            mode = MemoryMode::DRAM_ZC;
        } else if (memConfig == "auto") {
            // Parity needs extra space, so direct I/O is never eligible in this case.
            mode = slotBytes == maxBlobBytes ? MemoryMode::AUTO : MemoryMode::DRAM;
        } else if (memConfig != "dram") {
            throw std::invalid_argument("HF3FS_KV mem_config must be dram, dram_zc or auto");
        }
        if (maxBlobBytes == 0 || slotBytes < maxBlobBytes || batchSize == 0 || threadCount == 0 ||
            slotBytes > SIZE_MAX / batchSize / threadCount) {
            throw std::invalid_argument("Invalid HF3FS_KV staging or worker configuration");
        }
    }

    kvConfig() = default;
};

// The SDK shuts down process-wide IB and monitoring services. Hold the lease
// across initialization, open_table failures, worker teardown and client destruction.
struct clientLease {
    inline static std::atomic_flag active{};

    clientLease() {
        if (active.test_and_set()) {
            throw std::runtime_error("HF3FS_KV client already active");
        }
    }

    ~clientLease() {
        active.clear();
    }

    clientLease(const clientLease &) = delete;
    clientLease &
    operator=(const clientLease &) = delete;
};

std::shared_ptr<kv::KvCacheLibClient>
openClient(const std::string &launcher) {
    auto result = kv::KvCacheLibClient::createFromMgmtd(
        launcher, kv::RuntimeConfigType::KVCACHE, std::nullopt);
    if (!result) {
        throw std::runtime_error(result.error().describe());
    }
    return std::move(*result);
}

bool
validKey(const std::string &key) {
    return !key.empty() && key.size() <= std::numeric_limits<uint32_t>::max();
}

// A batch can be reordered or start mid-prefix. Route every complete binary
// key as its own root, independent of descriptor IDs and batch position.
kv::BlobKey
blobKey(const std::string &key) {
    kv::SmallBytesKey bytes(reinterpret_cast<const uint8_t *>(key.data()), key.size());
    return {bytes, std::move(bytes), 0};
}

struct objectMetadata final : nixlBackendMD {
    explicit objectMetadata(const nixlBlobDesc &desc)
        : nixlBackendMD(true),
          key(desc.metaInfo),
          length(desc.len) {}

    std::string key;
    size_t length;
};

struct dramMetadata final : nixlBackendMD {
    explicit dramMetadata(const nixlBlobDesc &desc) : nixlBackendMD(true), region(desc) {}

    nixlBasicDesc region;
    std::shared_ptr<kv::IoBufHandle> buffer;
};

struct kvBlock {
    void *data;
    size_t length;
    kv::BlobKey key;
    std::shared_ptr<kv::IoBufHandle> direct;
};

struct kvRequest final : nixlBackendReqH {
    nixl_xfer_op_t operation;
    std::vector<kvBlock> blocks;
    tf::Taskflow tasks;
    std::future<void> completion;
    std::atomic<nixl_status_t> status{NIXL_ERR_NOT_POSTED};

    ~kvRequest() override {
        if (completion.valid()) {
            completion.wait();
        }
    }
};

// Each worker runs one blocking SDK call at a time. Release the registered
// slices before freeing their backing memory. EC may use the tail for parity.
struct stagingBuffer {
    std::unique_ptr<uint8_t[]> data;
    std::vector<std::shared_ptr<kv::IoBufHandle>> slots;

    stagingBuffer(const kv::KvCacheLibClient &client, const kvConfig &config) {
        const size_t bytes = config.slotBytes * config.batchSize;
        data = std::make_unique_for_overwrite<uint8_t[]>(bytes);
        auto buffer = client.register_io_buf(data.get(), bytes, -1);
        if (!buffer) {
            throw std::runtime_error("HF3FS_KV buffer registration failed");
        }
        slots.reserve(config.batchSize);
        for (size_t i = 0; i < config.batchSize; ++i) {
            auto slot = client.sub_slice(*buffer, i * config.slotBytes, config.slotBytes);
            if (!slot) {
                throw std::runtime_error("HF3FS_KV buffer slicing failed");
            }
            slots.push_back(std::move(slot));
        }
    }
};
} // namespace

struct nixlHf3fsKvEngine::impl {
    kvConfig config;
    // Reverse destruction order drains the executor, then releases the buffers,
    // table and client before another engine can acquire the lease.
    clientLease lease;
    std::shared_ptr<kv::KvCacheLibClient> client;
    std::shared_ptr<kv::KvCacheLibTable> table;
    std::vector<std::optional<stagingBuffer>> staging;
    tf::Executor executor;

    impl(const nixl_b_params_t &params, client_factory_t factory)
        : config(params),
          staging(config.threadCount),
          executor(config.threadCount) {
        static std::once_flag init;
        std::call_once(init, kv::init);
        client = factory(config.launcher);
        if (!client) {
            throw std::runtime_error("HF3FS_KV client creation failed");
        }
        auto opened = client->open_table(config.table);
        if (!opened) {
            throw std::runtime_error(opened.error().describe());
        }
        table = std::move(*opened);
        if (!table) {
            throw std::runtime_error("HF3FS_KV open_table returned no table");
        }
    }

    bool
    transfer(nixl_xfer_op_t operation, std::span<const kvBlock> blocks) {
        auto &worker = staging.at(executor.this_worker_id());
        auto bufferFor = [&](size_t i) -> const std::shared_ptr<kv::IoBufHandle> & {
            if (blocks[i].direct) {
                return blocks[i].direct;
            }
            if (!worker) {
                worker.emplace(*client, config);
            }
            return worker->slots[i];
        };
        if (operation == NIXL_WRITE) {
            std::vector<kv::WriteRequest> writes(blocks.size());
            for (size_t i = 0; i < blocks.size(); ++i) {
                writes[i].key = blocks[i].key;
                writes[i].buf = bufferFor(i);
                writes[i].dataLength = blocks[i].length;
                if (!blocks[i].direct) {
                    std::memcpy(worker->data.get() + i * config.slotBytes,
                                blocks[i].data,
                                blocks[i].length);
                }
            }
            auto results = table->write(writes, 0);
            for (const auto &result : results) {
                if (!result) {
                    NIXL_ERROR << "HF3FS_KV write failed: " << result.describe();
                    return false;
                }
            }
            return results.size() == blocks.size();
        }

        std::vector<kv::ReadRequest> reads;
        reads.reserve(blocks.size());
        for (size_t i = 0; i < blocks.size(); ++i) {
            reads.push_back({blocks[i].key, bufferFor(i), blocks[i].length});
        }
        auto results = table->read(reads, kv::ReadOptions::withTimeout(0));
        if (results.size() != blocks.size()) {
            return false;
        }
        bool success = true;
        for (size_t i = 0; i < blocks.size(); ++i) {
            // RDMA uses the stored length. A direct read may already have modified the buffer.
            if (!results[i]) {
                if (results[i].error().code() != chunk_not_found) {
                    NIXL_ERROR << "HF3FS_KV read failed: " << results[i].error().describe();
                }
                success = false;
                continue;
            }
            if (results[i]->dataLength != blocks[i].length) {
                NIXL_ERROR << "HF3FS_KV read length mismatch: expected " << blocks[i].length
                           << ", received " << results[i]->dataLength;
                success = false;
                continue;
            }
            if (!blocks[i].direct) {
                std::memcpy(
                    blocks[i].data, worker->data.get() + i * config.slotBytes, blocks[i].length);
            }
        }
        return success;
    }
};

nixl_b_params_t
nixlHf3fsKvEngine::defaults() {
    const kvConfig config;
    return {{"launcher_path", ""},
            {"table", ""},
            {"mem_config", kvConfig::defaultMemConfig},
            {"max_blob_bytes", std::to_string(config.maxBlobBytes)},
            {"slot_bytes", std::to_string(config.slotBytes)},
            {"batch_size", std::to_string(config.batchSize)},
            {"thread_count", std::to_string(config.threadCount)}};
}

nixlHf3fsKvEngine::nixlHf3fsKvEngine(const nixlBackendInitParams *params)
    : nixlHf3fsKvEngine(params, openClient) {}

nixlHf3fsKvEngine::nixlHf3fsKvEngine(const nixlBackendInitParams *params, client_factory_t factory)
    : nixlBackendEngine(params, nixl_backend_capability_t::LOCAL),
      impl_(std::make_unique<impl>(getCustomParams(), factory)) {
    for (const auto &[key, value] : defaults()) {
        (void)setInitParam(key, value);
    }
}

nixlHf3fsKvEngine::~nixlHf3fsKvEngine() = default;

nixl_status_t
nixlHf3fsKvEngine::registerMem(const nixlBlobDesc &mem,
                               const nixl_mem_t &type,
                               nixlBackendMD *&out) {
    out = nullptr;
    if (type == DRAM_SEG) {
        if (!mem.addr || !mem.len || mem.len > UINTPTR_MAX - mem.addr) {
            return NIXL_ERR_INVALID_PARAM;
        }
        const auto &config = impl_->config;
        auto md = std::make_unique<dramMetadata>(mem);
        if (config.mode != MemoryMode::DRAM) {
            try {
                md->buffer = impl_->client->register_io_buf(
                    reinterpret_cast<uint8_t *>(mem.addr), mem.len, -1);
            }
            catch (const std::exception &e) {
                NIXL_WARN << "HF3FS_KV DRAM registration failed: " << e.what();
            }
            if (!md->buffer && config.mode == MemoryMode::DRAM_ZC) {
                return NIXL_ERR_BACKEND;
            }
        }
        out = md.release();
    } else if (type == OBJ_SEG) {
        if (mem.addr != 0 || !validKey(mem.metaInfo) || mem.len > impl_->config.maxBlobBytes) {
            return NIXL_ERR_INVALID_PARAM;
        }
        out = new objectMetadata(mem);
    } else {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    return NIXL_SUCCESS;
}

nixl_status_t
nixlHf3fsKvEngine::deregisterMem(nixlBackendMD *meta) {
    delete meta;
    return NIXL_SUCCESS;
}

nixl_status_t
nixlHf3fsKvEngine::queryMem(const nixl_reg_dlist_t &descs,
                            std::vector<nixl_query_resp_t> &resp) const {
    resp.clear();
    if (descs.getType() != OBJ_SEG) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    std::vector<kv::BlobKey> keys;
    keys.reserve(descs.descCount());
    for (const auto &desc : descs) {
        if (desc.addr != 0 || !validKey(desc.metaInfo)) {
            return NIXL_ERR_INVALID_PARAM;
        }
        keys.push_back(blobKey(desc.metaInfo));
    }
    if (keys.empty()) {
        return NIXL_SUCCESS;
    }
    try {
        auto results = impl_->table->check(keys, 0);
        if (results.size() != keys.size()) {
            return NIXL_ERR_BACKEND;
        }
        resp.resize(keys.size());
        for (size_t i = 0; i < results.size(); ++i) {
            if (results[i]) {
                resp[i].emplace();
            } else if (results[i].error().code() != chunk_not_found) {
                NIXL_ERROR << "HF3FS_KV check failed: " << results[i].error().describe();
                resp.clear();
                return NIXL_ERR_BACKEND;
            }
        }
        return NIXL_SUCCESS;
    }
    catch (const std::exception &e) {
        NIXL_ERROR << "HF3FS_KV check failed: " << e.what();
        return NIXL_ERR_BACKEND;
    }
}

nixl_status_t
nixlHf3fsKvEngine::prepXfer(const nixl_xfer_op_t &operation,
                            const nixl_meta_dlist_t &local,
                            const nixl_meta_dlist_t &remote,
                            const std::string &remote_agent,
                            nixlBackendReqH *&handle,
                            const nixl_opt_b_args_t *) const {
    handle = nullptr;
    if ((operation != NIXL_READ && operation != NIXL_WRITE) || remote_agent != localAgent ||
        local.getType() != DRAM_SEG || remote.getType() != OBJ_SEG || local.descCount() == 0 ||
        local.descCount() != remote.descCount()) {
        return NIXL_ERR_INVALID_PARAM;
    }

    auto req = std::make_unique<kvRequest>();
    req->operation = operation;
    req->blocks.reserve(local.descCount());
    const auto &config = impl_->config;
    for (int i = 0; i < local.descCount(); ++i) {
        const auto *md = static_cast<const objectMetadata *>(remote[i].metadataP);
        const auto *dram = static_cast<const dramMetadata *>(local[i].metadataP);
        const size_t length = local[i].len;
        if (!md || !dram || !dram->region.covers(local[i]) || remote[i].addr != 0 || length == 0 ||
            length > config.maxBlobBytes || (md->length != 0 && md->length != length)) {
            return NIXL_ERR_INVALID_PARAM;
        }
        // Bound every SDK handle to the exact transfer. Neighbouring registered bytes
        // may belong to a different request, even when one large region covers both.
        std::shared_ptr<kv::IoBufHandle> direct;
        if (dram->buffer) {
            try {
                direct = length == dram->region.len ?
                    dram->buffer :
                    impl_->client->sub_slice(
                        *dram->buffer, local[i].addr - dram->region.addr, length);
            }
            catch (const std::exception &e) {
                NIXL_WARN << "HF3FS_KV DRAM slicing failed: " << e.what();
            }
        }
        if (!direct && config.mode == MemoryMode::DRAM_ZC) {
            return NIXL_ERR_BACKEND;
        }
        req->blocks.push_back(
            {reinterpret_cast<void *>(local[i].addr), length, blobKey(md->key), std::move(direct)});
    }

    // Validate the whole request before queuing any write. SDK batches may
    // complete independently, so a failed transfer does not imply rollback.
    auto remaining = std::span<const kvBlock>(req->blocks);
    while (!remaining.empty()) {
        auto batch = remaining.first(std::min(remaining.size(), impl_->config.batchSize));
        req->tasks.emplace([engine = impl_.get(), batch, request = req.get()] {
            try {
                if (!engine->transfer(request->operation, batch)) {
                    request->status.store(NIXL_ERR_BACKEND);
                }
            }
            catch (const std::exception &e) {
                NIXL_ERROR << "HF3FS_KV transfer failed: " << e.what();
                request->status.store(NIXL_ERR_BACKEND);
            }
        });
        remaining = remaining.subspan(batch.size());
    }
    handle = req.release();
    return NIXL_SUCCESS;
}

nixl_status_t
nixlHf3fsKvEngine::postXfer(const nixl_xfer_op_t &operation,
                            const nixl_meta_dlist_t &,
                            const nixl_meta_dlist_t &,
                            const std::string &,
                            nixlBackendReqH *&handle,
                            const nixl_opt_b_args_t *) const {
    auto *req = static_cast<kvRequest *>(handle);
    if (!req || req->operation != operation) {
        return NIXL_ERR_INVALID_PARAM;
    }
    if (checkXfer(handle) == NIXL_IN_PROG) {
        return NIXL_ERR_REPOST_ACTIVE;
    }
    req->status.store(NIXL_SUCCESS);
    try {
        req->completion = impl_->executor.run(req->tasks);
    }
    catch (const std::exception &e) {
        NIXL_ERROR << "HF3FS_KV submission failed: " << e.what();
        req->status.store(NIXL_ERR_BACKEND);
        return NIXL_ERR_BACKEND;
    }
    return NIXL_IN_PROG;
}

nixl_status_t
nixlHf3fsKvEngine::checkXfer(nixlBackendReqH *handle) const {
    auto *req = static_cast<kvRequest *>(handle);
    if (!req) {
        return NIXL_ERR_INVALID_PARAM;
    }
    if (req->completion.valid()) {
        if (req->completion.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            return NIXL_IN_PROG;
        }
        try {
            req->completion.get();
        }
        catch (const std::exception &e) {
            NIXL_ERROR << "HF3FS_KV worker failed: " << e.what();
            req->status.store(NIXL_ERR_BACKEND);
        }
    }
    return req->status.load();
}

nixl_status_t
nixlHf3fsKvEngine::releaseReqH(nixlBackendReqH *handle) const {
    delete handle;
    return NIXL_SUCCESS;
}
