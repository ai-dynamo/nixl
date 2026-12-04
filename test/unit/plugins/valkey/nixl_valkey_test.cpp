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
// End-to-end check of the VALKEY backend through the NIXL agent API: write
// objects from one registered buffer, read them back into another, compare.
// Needs a running valkey-server with the valkey-large-object module.
//
//   nixl_valkey_test -h host -p port [-s object-bytes] [-n objects] [-w workers] [-P provider]

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

#include "nixl.h"
#include "nixl_descriptors.h"
#include "nixl_params.h"

namespace {

const char *AGENT = "ValkeyTester";

bool
runXfer(nixlAgent &agent,
        nixl_xfer_op_t op,
        const nixl_xfer_dlist_t &local,
        const nixl_xfer_dlist_t &remote,
        nixlBackendH *backend,
        nixl_status_t expect = NIXL_SUCCESS) {
    nixl_opt_args_t extra;
    extra.backends = {backend};
    nixlXferReqH *req = nullptr;
    nixl_status_t st = agent.createXferReq(op, local, remote, AGENT, req, &extra);
    if (st != NIXL_SUCCESS) {
        std::cerr << "createXferReq failed: " << nixlEnumStrings::statusStr(st) << std::endl;
        return expect == st;
    }
    st = agent.postXferReq(req);
    while (st == NIXL_IN_PROG) {
        usleep(50);
        st = agent.getXferStatus(req);
    }
    agent.releaseXferReq(req);
    if (st != expect) {
        std::cerr << "transfer ended with " << nixlEnumStrings::statusStr(st) << ", expected "
                  << nixlEnumStrings::statusStr(expect) << std::endl;
    }
    return st == expect;
}

double
seconds(std::chrono::steady_clock::time_point since) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

} // namespace

int
main(int argc, char **argv) {
    std::string host = "127.0.0.1", port = "6379", provider = "ucx", workers = "4";
    size_t size = 16u << 20;
    int objects = 16;
    for (int opt; (opt = getopt(argc, argv, "h:p:s:n:w:P:")) != -1;) {
        switch (opt) {
        case 'h':
            host = optarg;
            break;
        case 'p':
            port = optarg;
            break;
        case 's':
            size = std::strtoull(optarg, nullptr, 10);
            break;
        case 'n':
            objects = std::atoi(optarg);
            break;
        case 'w':
            workers = optarg;
            break;
        case 'P':
            provider = optarg;
            break;
        default:
            return 2;
        }
    }

    nixlAgentConfig cfg;
    nixlAgent agent(AGENT, cfg);
    nixl_b_params_t params = {{"host", host},
                              {"port", port},
                              {"rdma_provider", provider},
                              {"num_workers", workers},
                              {"key_prefix", "nixl-test/"}};
    nixlBackendH *backend = nullptr;
    nixl_status_t st = agent.createBackend("VALKEY", params, backend);
    if (st != NIXL_SUCCESS) {
        std::cerr << "FAIL createBackend: " << nixlEnumStrings::statusStr(st) << std::endl;
        return 1;
    }
    nixl_opt_args_t extra;
    extra.backends = {backend};

    // Two pools, as a KV cache would have: one to write from, one to read into.
    const size_t pool = size * objects;
    std::vector<unsigned char> source(pool), sink(pool, 0);
    unsigned seed = 42;
    for (auto &byte : source) {
        seed = seed * 1103515245u + 12345u;
        byte = static_cast<unsigned char>(seed >> 16);
    }

    nixl_reg_dlist_t source_reg(DRAM_SEG), sink_reg(DRAM_SEG), object_reg(OBJ_SEG);
    source_reg.addDesc(nixlBlobDesc(reinterpret_cast<uintptr_t>(source.data()), pool, 0));
    sink_reg.addDesc(nixlBlobDesc(reinterpret_cast<uintptr_t>(sink.data()), pool, 0));
    nixl_xfer_dlist_t write_local(DRAM_SEG), read_local(DRAM_SEG), remote(OBJ_SEG);
    for (int i = 0; i < objects; i++) {
        const std::string key = "block-" + std::to_string(i);
        object_reg.addDesc(nixlBlobDesc(0, size, i, key));
        remote.addDesc(nixlBasicDesc(0, size, i));
        write_local.addDesc(
            nixlBasicDesc(reinterpret_cast<uintptr_t>(source.data()) + i * size, size, 0));
        read_local.addDesc(
            nixlBasicDesc(reinterpret_cast<uintptr_t>(sink.data()) + i * size, size, 0));
    }
    if (agent.registerMem(source_reg, &extra) != NIXL_SUCCESS ||
        agent.registerMem(sink_reg, &extra) != NIXL_SUCCESS ||
        agent.registerMem(object_reg, &extra) != NIXL_SUCCESS) {
        std::cerr << "FAIL registerMem" << std::endl;
        return 1;
    }

    int failures = 0;
    const double megabytes = pool / 1048576.0;

    auto start = std::chrono::steady_clock::now();
    failures += !runXfer(agent, NIXL_WRITE, write_local, remote, backend);
    const double write_s = seconds(start);

    std::vector<nixl_query_resp_t> found;
    st = agent.queryMem(object_reg, found, &extra);
    int present = 0;
    for (const auto &entry : found) {
        present += entry.has_value();
    }
    std::cout << "queryMem: " << present << " of " << objects << " objects present" << std::endl;
    failures += (st != NIXL_SUCCESS || present != objects);

    start = std::chrono::steady_clock::now();
    failures += !runXfer(agent, NIXL_READ, read_local, remote, backend);
    const double read_s = seconds(start);

    const bool same = std::memcmp(source.data(), sink.data(), pool) == 0;
    failures += !same;
    std::cout << objects << " objects of " << size / 1048576.0 << " MiB, " << workers
              << " workers: write " << static_cast<long>(megabytes / write_s) << " MiB/s, read "
              << static_cast<long>(megabytes / read_s) << " MiB/s, data "
              << (same ? "match" : "MISMATCH") << std::endl;

    // A key nobody wrote must read back as not found.
    nixl_reg_dlist_t missing_reg(OBJ_SEG);
    missing_reg.addDesc(nixlBlobDesc(0, size, objects + 1, "never-written"));
    nixl_xfer_dlist_t missing(OBJ_SEG), one_local(DRAM_SEG);
    missing.addDesc(nixlBasicDesc(0, size, objects + 1));
    one_local.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(sink.data()), size, 0));
    if (agent.registerMem(missing_reg, &extra) == NIXL_SUCCESS) {
        const bool ok = runXfer(agent, NIXL_READ, one_local, missing, backend, NIXL_ERR_NOT_FOUND);
        std::cout << "missing key: " << (ok ? "not found, as expected" : "WRONG") << std::endl;
        failures += !ok;
        agent.deregisterMem(missing_reg, &extra);
    }

    agent.deregisterMem(object_reg, &extra);
    agent.deregisterMem(sink_reg, &extra);
    agent.deregisterMem(source_reg, &extra);
    std::cout << (failures ? "RESULT: FAIL" : "RESULT: PASS") << std::endl;
    return failures ? 1 : 0;
}
