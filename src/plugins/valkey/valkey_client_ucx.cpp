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
// The UCX flavour of the VALKEY client, for InfiniBand and RoCE. It replaces
// valkey_client.cpp (GLIDE over libfabric) when NIXL is configured with
// -Dvalkey_transport=ucx, and talks to a valkey-large-object server started
// with largeobj.fabric-provider Ucx.
//
// RESP goes over hiredis. Each client that carries transfers owns one UCP
// worker. The server is the RMA initiator, so a transfer is one command; the
// wait for its reply also progresses the worker, which UCX needs when it
// emulates RMA in software (tcp, shared memory).

#include "valkey_client.h"

#include "common/backend.h"
#include "common/exception.h"
#include "common/nixl_log.h"

#include <atomic>
#include <chrono>
#include <mutex>

#include <hiredis/hiredis.h>
#include <poll.h>
#include <sys/socket.h>
#include <ucp/api/ucp.h>

namespace {

struct conn {
    redisContext *redis = nullptr;
    ucp_worker_h worker = nullptr;
    int worker_fd = -1; // readable when the worker has events to progress
    std::atomic<bool> cancelled{false};
    bool broken = false; // the RESP stream is unusable
    int timeoutMs = 0;
};

} // namespace

namespace glide {
// The engine only passes this around; with UCX it is one mapped host range and
// the id the server gave its remote key.
struct RdmaRegion {
    conn *owner;
    ucp_mem_h memh;
    long long id;
    uintptr_t addr;
    size_t len;
};
} // namespace glide

namespace {

std::mutex context_lock;
ucp_context_h context = nullptr; // process lifetime

ucp_context_h
ucxContext() {
    std::lock_guard<std::mutex> lk(context_lock);
    if (context) {
        return context;
    }
    ucp_config_t *config = nullptr;
    ucs_status_t st = ucp_config_read(nullptr, nullptr, &config);
    if (st != UCS_OK) {
        NIXL_ERROR << "VALKEY: ucp_config_read failed: " << ucs_status_string(st);
        return nullptr;
    }
    ucp_params_t params = {};
    params.field_mask = UCP_PARAM_FIELD_FEATURES | UCP_PARAM_FIELD_MT_WORKERS_SHARED;
    // WAKEUP lets a waiting transfer sleep on the worker's event fd instead of spinning.
    params.features = UCP_FEATURE_RMA | UCP_FEATURE_WAKEUP;
    params.mt_workers_shared = 1;
    st = ucp_init(&params, config, &context);
    ucp_config_release(config);
    if (st != UCS_OK) {
        NIXL_ERROR << "VALKEY: ucp_init failed: " << ucs_status_string(st);
        context = nullptr;
    }
    return context;
}

std::string
toHex(const void *data, size_t len) {
    static const char digits[] = "0123456789abcdef";
    const auto *bytes = static_cast<const unsigned char *>(data);
    std::string hex(len * 2, '0');
    for (size_t i = 0; i < len; i++) {
        hex[2 * i] = digits[bytes[i] >> 4];
        hex[2 * i + 1] = digits[bytes[i] & 15];
    }
    return hex;
}

uint32_t
crc32c(const unsigned char *data, size_t len) {
    static uint32_t table[256];
    static std::once_flag once;
    std::call_once(once, [] {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) {
                c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1)));
            }
            table[i] = c;
        }
    });
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc = table[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
    }
    return ~crc;
}

// Queue one command on the connection without waiting for its reply.
bool
send(conn &c, const std::vector<std::string> &args) {
    if (c.broken) {
        return false;
    }
    std::vector<const char *> argv(args.size());
    std::vector<size_t> lens(args.size());
    for (size_t i = 0; i < args.size(); i++) {
        argv[i] = args[i].data();
        lens[i] = args[i].size();
    }
    redisAppendCommandArgv(c.redis, static_cast<int>(args.size()), argv.data(), lens.data());
    int done = 0;
    while (!done) {
        if (redisBufferWrite(c.redis, &done) != REDIS_OK) {
            c.broken = true;
            return false;
        }
    }
    return true;
}

// The next reply; null when the connection broke, timed out or was cancelled.
// deadline_ms 0 waits until the reply or a cancel. While it waits it progresses
// the UCP worker, then sleeps until the socket or the worker has something.
redisReply *
receive(conn &c, int deadline_ms) {
    if (c.broken) {
        return nullptr;
    }
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
        void *reply = nullptr;
        if (redisGetReplyFromReader(c.redis, &reply) != REDIS_OK) {
            c.broken = true;
            return nullptr;
        }
        if (reply) {
            return static_cast<redisReply *>(reply);
        }
        if (c.cancelled.load(std::memory_order_relaxed)) {
            c.broken = true;
            return nullptr;
        }
        if (deadline_ms > 0 &&
            std::chrono::steady_clock::now() - start > std::chrono::milliseconds(deadline_ms)) {
            c.broken = true;
            return nullptr;
        }
        if (c.worker) {
            while (ucp_worker_progress(c.worker)) {}
            // BUSY: events arrived since the last progress, go around again.
            if (ucp_worker_arm(c.worker) == UCS_ERR_BUSY) {
                continue;
            }
        }
        struct pollfd fds[2] = {{c.redis->fd, POLLIN, 0}, {c.worker_fd, POLLIN, 0}};
        // The timeout bounds how late a cancel or a deadline is noticed.
        if (poll(fds, c.worker ? 2 : 1, 50) > 0 &&
            (fds[0].revents & (POLLIN | POLLHUP | POLLERR)) &&
            redisBufferRead(c.redis) != REDIS_OK) {
            c.broken = true;
            return nullptr;
        }
    }
}

// One command and its reply.
redisReply *
run(conn &c, const std::vector<std::string> &args, int deadline_ms) {
    return send(c, args) ? receive(c, deadline_ms) : nullptr;
}

bool
isError(const redisReply *r) {
    return !r || r->type == REDIS_REPLY_ERROR;
}

std::string
errText(const conn &c, const redisReply *r) {
    if (r) {
        return std::string(r->str, r->len);
    }
    return c.redis->err ? c.redis->errstr : "no reply (cancelled or timed out)";
}

void
destroy(conn *c) {
    if (c->redis) {
        redisFree(c->redis);
    }
    if (c->worker) {
        ucp_worker_destroy(c->worker);
    }
    delete c;
}

long long
blobLenReply(const conn &c, const redisReply *r, const std::string &key) {
    using namespace nixl::valkey;
    if (r && r->type == REDIS_REPLY_NIL) {
        return BLOB_MISSING;
    }
    if (r && r->type == REDIS_REPLY_INTEGER) {
        return r->integer;
    }
    const std::string msg = errText(c, r);
    if (r && msg.find("WRONGTYPE") != std::string::npos) {
        return BLOB_MISSING;
    }
    NIXL_ERROR << "VALKEY: BLOB.INFO " << key << " failed: " << msg;
    return BLOB_ERROR;
}

} // namespace

// Same checks as the GLIDE client, with the provider set this transport has. Kept here
// so the GLIDE client stays untouched; the two can be merged once both are in tree.
nixlValkeyConfig
nixlValkeyConfig::fromBackendParams(const nixl_b_params_t *params) {
    nixlValkeyConfig c;
    c.rdmaProvider = "ucx";
    c.host = nixl::getBackendParamDefaulted(params, "host", c.host);
    c.port = nixl::getBackendParamDefaulted(params, "port", c.port);
    c.tls = nixl::getBackendParamDefaulted(params, "tls", c.tls);
    c.clusterMode = nixl::getBackendParamDefaulted(params, "cluster_mode", c.clusterMode);
    c.username = nixl::getBackendParamDefaulted(params, "username", c.username);
    c.password = nixl::getBackendParamDefaulted(params, "password", c.password);
    c.rdmaProvider = nixl::getBackendParamDefaulted(params, "rdma_provider", c.rdmaProvider);
    c.rdmaInterface = nixl::getBackendParamDefaulted(params, "rdma_interface", c.rdmaInterface);
    c.keyPrefix = nixl::getBackendParamDefaulted(params, "key_prefix", c.keyPrefix);
    c.timeoutMs = nixl::getBackendParamDefaulted(params, "timeout_ms", c.timeoutMs);
    c.transferTimeoutMs =
        nixl::getBackendParamDefaulted(params, "transfer_timeout_ms", c.transferTimeoutMs);
    c.numWorkers = nixl::getBackendParamDefaulted(params, "num_workers", c.numWorkers);
    c.writeChecksum = nixl::getBackendParamDefaulted(params, "write_checksum", c.writeChecksum);

    if (c.port <= 0 || c.port > 65535) {
        nixl::throwRuntimeError("VALKEY: invalid port ", c.port);
    }
    if (c.tls != "off" && c.tls != "on" && c.tls != "insecure") {
        nixl::throwRuntimeError("VALKEY: tls must be off, on or insecure, got ", c.tls);
    }
    if (c.rdmaProvider != "ucx") {
        nixl::throwRuntimeError("VALKEY: this build only has rdma_provider ucx, got ",
                                c.rdmaProvider);
    }
    if (c.tls != "off" || c.clusterMode) {
        nixl::throwRuntimeError("VALKEY: the ucx transport has no tls or cluster mode yet");
    }
    if (!c.username.empty() && c.password.empty()) {
        nixl::throwRuntimeError("VALKEY: username requires a password");
    }
    if (c.timeoutMs <= 0) {
        nixl::throwRuntimeError("VALKEY: timeout_ms must be positive");
    }
    if (c.transferTimeoutMs < 0) {
        nixl::throwRuntimeError("VALKEY: transfer_timeout_ms must be 0 or positive");
    }
    if (c.numWorkers <= 0) {
        nixl::throwRuntimeError("VALKEY: num_workers must be positive");
    }
    return c;
}

namespace nixl::valkey {

bool
rdmaUsable() {
    return ucxContext() != nullptr;
}

client *
client::open(const nixlValkeyConfig &config, bool rdma) {
    auto *c = new conn;
    c->timeoutMs = config.timeoutMs;
    const struct timeval tv = {config.timeoutMs / 1000, (config.timeoutMs % 1000) * 1000};
    c->redis = redisConnectWithTimeout(config.host.c_str(), config.port, tv);
    if (!c->redis || c->redis->err) {
        NIXL_ERROR << "VALKEY: connect to " << config.host << ":" << config.port
                   << " failed: " << (c->redis ? c->redis->errstr : "out of memory");
        destroy(c);
        return nullptr;
    }
    if (!config.password.empty()) {
        std::vector<std::string> auth = {"AUTH"};
        if (!config.username.empty()) {
            auth.push_back(config.username);
        }
        auth.push_back(config.password);
        redisReply *r = run(*c, auth, config.timeoutMs);
        const bool failed = isError(r);
        if (failed) {
            NIXL_ERROR << "VALKEY: AUTH failed: " << errText(*c, r);
        }
        freeReplyObject(r);
        if (failed) {
            destroy(c);
            return nullptr;
        }
    }
    if (!rdma) {
        return new client(c);
    }

    ucp_context_h ctx = ucxContext();
    ucp_worker_params_t wp = {};
    wp.field_mask = UCP_WORKER_PARAM_FIELD_THREAD_MODE;
    wp.thread_mode = UCS_THREAD_MODE_SINGLE;
    ucs_status_t st = ctx ? ucp_worker_create(ctx, &wp, &c->worker) : UCS_ERR_NO_DEVICE;
    ucp_address_t *address = nullptr;
    size_t address_len = 0;
    if (st == UCS_OK) {
        st = ucp_worker_get_efd(c->worker, &c->worker_fd);
    }
    if (st == UCS_OK) {
        st = ucp_worker_get_address(c->worker, &address, &address_len);
    }
    if (st != UCS_OK) {
        NIXL_ERROR << "VALKEY: UCX worker setup failed: " << ucs_status_string(st);
        destroy(c);
        return nullptr;
    }
    redisReply *r = run(*c, {"BLOB.RDMA_HELLO", toHex(address, address_len)}, config.timeoutMs);
    ucp_worker_release_address(c->worker, address);
    const bool failed = isError(r) || r->type != REDIS_REPLY_ARRAY;
    if (failed) {
        NIXL_ERROR << "VALKEY: BLOB.RDMA_HELLO failed: " << errText(*c, r);
    }
    freeReplyObject(r);
    if (failed) {
        destroy(c);
        return nullptr;
    }
    return new client(c);
}

void
client::close() {
    destroy(const_cast<conn *>(static_cast<const conn *>(handle_)));
    delete this;
}

std::vector<long long>
client::blobLens(const std::vector<std::string> &keys) {
    auto &c = *const_cast<conn *>(static_cast<const conn *>(handle_));
    std::vector<long long> lens(keys.size(), BLOB_ERROR);
    // One pipeline: every command goes out before the first reply is read.
    size_t sent = 0;
    while (sent < keys.size() && send(c, {"BLOB.INFO", keys[sent], "LEN"})) {
        sent++;
    }
    for (size_t i = 0; i < sent; i++) {
        redisReply *r = receive(c, c.timeoutMs);
        lens[i] = blobLenReply(c, r, keys[i]);
        freeReplyObject(r);
    }
    return lens;
}

long long
client::blobLen(const std::string &key) {
    return blobLens({key})[0];
}

glide::RdmaRegion *
client::registerHost(uintptr_t addr, size_t len) {
    auto &c = *const_cast<conn *>(static_cast<const conn *>(handle_));
    ucp_mem_map_params_t map = {};
    map.field_mask = UCP_MEM_MAP_PARAM_FIELD_ADDRESS | UCP_MEM_MAP_PARAM_FIELD_LENGTH;
    map.address = reinterpret_cast<void *>(addr);
    map.length = len;
    ucp_mem_h memh = nullptr;
    ucs_status_t st = ucp_mem_map(ucxContext(), &map, &memh);
    if (st != UCS_OK) {
        NIXL_ERROR << "VALKEY: ucp_mem_map of " << len
                   << " bytes failed: " << ucs_status_string(st);
        return nullptr;
    }
    void *packed = nullptr;
    size_t packed_len = 0;
    st = ucp_rkey_pack(ucxContext(), memh, &packed, &packed_len);
    if (st != UCS_OK) {
        NIXL_ERROR << "VALKEY: ucp_rkey_pack failed: " << ucs_status_string(st);
        ucp_mem_unmap(ucxContext(), memh);
        return nullptr;
    }
    redisReply *r = run(c, {"BLOB.RDMA_REGISTER", toHex(packed, packed_len)}, c.timeoutMs);
    ucp_rkey_buffer_release(packed);
    if (isError(r) || r->type != REDIS_REPLY_INTEGER) {
        NIXL_ERROR << "VALKEY: BLOB.RDMA_REGISTER failed: " << errText(c, r);
        freeReplyObject(r);
        ucp_mem_unmap(ucxContext(), memh);
        return nullptr;
    }
    auto *region = new glide::RdmaRegion{&c, memh, r->integer, addr, len};
    freeReplyObject(r);
    return region;
}

nixl_status_t
client::transfer(bool write,
                 const std::string &key,
                 glide::RdmaRegion *region,
                 size_t offset,
                 size_t len,
                 bool checksum,
                 bool &closed) {
    auto &c = *const_cast<conn *>(static_cast<const conn *>(handle_));
    const std::string id = std::to_string(region->id);
    const std::string addr = std::to_string(region->addr + offset);
    const std::string size = std::to_string(len);
    std::vector<std::string> args;
    if (write) {
        args = {"BLOB.RDMA_SET", key, size};
        if (checksum) {
            const auto *data = reinterpret_cast<const unsigned char *>(region->addr + offset);
            args.insert(args.end(), {"CRC", std::to_string(crc32c(data, len))});
        }
    } else {
        args = {"BLOB.RDMA_GET", key};
    }
    args.insert(args.end(), {id, addr, size});

    redisReply *r = run(c, args, 0);
    nixl_status_t st = NIXL_SUCCESS;
    // Without a reply the server may still be moving bytes.
    closed = (r == nullptr);
    if (isError(r)) {
        NIXL_ERROR << "VALKEY: " << (write ? "write " : "read ") << key
                   << " failed: " << errText(c, r);
        st = NIXL_ERR_BACKEND;
    } else if (!write && r->type == REDIS_REPLY_NIL) {
        st = NIXL_ERR_NOT_FOUND;
    } else if (!write &&
               (r->type != REDIS_REPLY_ARRAY || r->elements < 1 ||
                r->element[0]->integer != static_cast<long long>(len))) {
        NIXL_ERROR << "VALKEY: read " << key << " returned an unexpected length";
        st = NIXL_ERR_MISMATCH;
    }
    freeReplyObject(r);
    return st;
}

void
client::closeRegions() {
    auto &c = *const_cast<conn *>(static_cast<const conn *>(handle_));
    // The waiting transfer sees the flag, or the dead socket, and returns closed.
    c.cancelled.store(true, std::memory_order_relaxed);
    shutdown(c.redis->fd, SHUT_RDWR);
}

void
releaseRegion(glide::RdmaRegion *region) {
    conn &c = *region->owner;
    redisReply *r = run(c, {"BLOB.RDMA_UNREGISTER", std::to_string(region->id)}, c.timeoutMs);
    freeReplyObject(r);
    ucp_mem_unmap(ucxContext(), region->memh);
    delete region;
}

void
closeWithRegions(client *c, const std::vector<glide::RdmaRegion *> &regions, int) {
    // Unmapping revokes the remote key, so a transfer the server still has in
    // flight fails there instead of touching the memory.
    for (auto *region : regions) {
        ucp_mem_unmap(ucxContext(), region->memh);
        delete region;
    }
    if (c) {
        c->close();
    }
}

} // namespace nixl::valkey
