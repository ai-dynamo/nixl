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

#include <nixl.h>
#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
void
check(nixl_status_t status, const char *operation) {
    if (status != NIXL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}
} // namespace

int
main(int argc, char **argv) {
    if (argc != 4 && argc != 5) {
        std::cerr
            << "Usage: nixl_hf3fs_kv_test LAUNCHER TABLE UNUSED_KEY_PREFIX [dram|auto|dram_zc]\n";
        return 1;
    }
    try {
        constexpr size_t block_bytes = 64 * 1024;
        std::array<std::vector<uint8_t>, 5> blocks;
        nixlAgent agent("hf3fs-kv-test", nixlAgentConfig{});
        nixlBackendH *backend = nullptr;
        nixl_b_params_t params{{"launcher_path", argv[1]}, {"table", argv[2]}, {"batch_size", "2"}};
        if (argc == 5) {
            params["mem_config"] = argv[4];
            params["max_blob_bytes"] = params["slot_bytes"] = std::to_string(block_bytes);
        }
        check(agent.createBackend("HF3FS_KV", params, backend), "createBackend");
        nixl_opt_args_t opts;
        opts.backends = {backend};
        nixl_reg_dlist_t dram(DRAM_SEG), objects(OBJ_SEG);
        for (size_t i = 0; i < blocks.size(); ++i) {
            blocks[i].resize(block_bytes);
            for (size_t j = 0; j < block_bytes; ++j) {
                blocks[i][j] = static_cast<uint8_t>(i + j);
            }
            dram.addDesc(
                nixlBlobDesc(reinterpret_cast<uintptr_t>(blocks[i].data()), block_bytes, 0, ""));
            objects.addDesc(
                nixlBlobDesc(0, block_bytes, i, std::string(argv[3]) + "/" + std::to_string(i)));
        }
        std::vector<nixl_query_resp_t> results;
        check(agent.queryMem(objects, results, &opts), "initial query");
        if (results.size() != blocks.size() ||
            std::any_of(
                results.begin(), results.end(), [](const auto &hit) { return hit.has_value(); })) {
            throw std::runtime_error("Expected an unused key prefix");
        }
        check(agent.registerMem(dram, &opts), "register DRAM");
        check(agent.registerMem(objects, &opts), "register objects");
        auto transfer = [&](nixl_xfer_op_t op) {
            nixlXferReqH *req = nullptr;
            check(agent.createXferReq(op, dram.trim(), objects.trim(), "hf3fs-kv-test", req, &opts),
                  "createXferReq");
            auto status = agent.postXferReq(req);
            while (status == NIXL_IN_PROG) {
                std::this_thread::yield();
                status = agent.getXferStatus(req);
            }
            check(agent.releaseXferReq(req), "releaseXferReq");
            check(status, op == NIXL_WRITE ? "write" : "read");
        };
        transfer(NIXL_WRITE);
        check(agent.queryMem(objects, results, &opts), "readback query");
        if (results.size() != blocks.size() ||
            !std::all_of(
                results.begin(), results.end(), [](const auto &hit) { return hit.has_value(); })) {
            throw std::runtime_error("Expected all keys after writing");
        }
        for (auto &block : blocks) {
            std::fill(block.begin(), block.end(), 0);
        }
        transfer(NIXL_READ);
        check(agent.deregisterMem(objects, &opts), "deregister objects");
        check(agent.deregisterMem(dram, &opts), "deregister DRAM");
        for (size_t i = 0; i < blocks.size(); ++i) {
            for (size_t j = 0; j < block_bytes; ++j) {
                if (blocks[i][j] != static_cast<uint8_t>(i + j)) {
                    throw std::runtime_error("Readback mismatch in block " + std::to_string(i));
                }
            }
        }
        std::cout << "Verified " << blocks.size() << " blocks of " << block_bytes << " bytes\n";
    }
    catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
