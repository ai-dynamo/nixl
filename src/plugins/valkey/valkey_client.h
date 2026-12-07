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

#ifndef NIXL_SRC_PLUGINS_VALKEY_VALKEY_CLIENT_H
#define NIXL_SRC_PLUGINS_VALKEY_VALKEY_CLIENT_H

#include "nixl_types.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

// Everything that talks to GLIDE's C FFI and the valkey-large-object commands.
// The engine never includes glide_ffi.h.

struct nixlValkeyConfig {
    std::string host = "127.0.0.1";
    int port = 6379;
    std::string tls = "off"; // on: verify the server certificate; insecure: do not
    bool clusterMode = false;
    std::string username;
    std::string password;
    std::string rdmaProvider = "efa-direct"; // efa-direct, or tcp (libfabric emulation)
    std::string rdmaInterface; // fabric domain, if the host has several
    std::string keyPrefix;
    int timeoutMs = 30000;
    int transferTimeoutMs = 0; // cancel an RDMA transfer after this; 0 = never
    int numWorkers = 8;
    bool writeChecksum = false; // server verifies a CRC-32c of each write

    static nixlValkeyConfig
    fromBackendParams(const nixl_b_params_t *params);
};

namespace nixl::valkey {

// GLIDE built with rdma and libfabric loadable.
bool
rdmaUsable();

constexpr long long BLOB_MISSING = -1;
constexpr long long BLOB_ERROR = -2;

nixl_status_t
rdmaReadErrorStatus(std::string_view message);

struct region;
struct memoryHold;

// One blocking GLIDE client: a RESP connection and, with rdma, a fabric
// session. Only one thread may use a region at a time, but a different region
// may be registered or freed during a transfer. close() must not overlap any
// client call, including closeRegions().
class iValkeyClient {
public:
    virtual ~iValkeyClient() = default;

    virtual void
    close() = 0;

    // BLOB.INFO key LEN for every key in one pipeline: size, BLOB_MISSING (also
    // for a key of another type) or BLOB_ERROR.
    virtual std::vector<long long>
    blobLens(const std::vector<std::string> &keys) = 0;

    virtual long long
    blobLen(const std::string &key) = 0;

    virtual region *
    registerHost(uintptr_t addr, size_t len) = 0; // null on failure

    // BLOB.RDMA_SET/GET of len bytes at offset of region. Blocks until the
    // reply, connection failure, or successful cancellation. closed: the
    // server may still reach the memory, so drop the client.
    virtual nixl_status_t
    transfer(bool write,
             const std::string &key,
             region *reg,
             size_t offset,
             size_t len,
             bool checksum,
             bool &closed) = 0;

    // Try to cancel in-flight transfers; those cancelled return with closed
    // set. Safe from another thread; the client takes no transfer afterwards.
    virtual void
    closeRegions() = 0;

    virtual memoryHold *
    freeRegion(region *reg) = 0;
    // Hold operations remain valid after close().
    virtual bool
    holdReleased(const memoryHold *hold) = 0;
    virtual bool
    holdLeaked(const memoryHold *hold) = 0;
    virtual void
    freeHold(memoryHold *hold) = 0;
};

using client_factory_t =
    std::function<std::unique_ptr<iValkeyClient>(const nixlValkeyConfig &, bool rdma)>;

std::unique_ptr<iValkeyClient>
openGlide(const nixlValkeyConfig &config, bool rdma);

} // namespace nixl::valkey

#endif // NIXL_SRC_PLUGINS_VALKEY_VALKEY_CLIENT_H
