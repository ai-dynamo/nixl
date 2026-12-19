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

// Two-agent GPUNETIO WRITE tests on one GPU.
// 1. compact-write: affine compact plan with remote_stride=1 (gathered rows) and remote_stride>1
//    (strided remote rows), with a tail ordering marker, NIXL notifications, full destination byte
//    verification and request reuse.
// 2. error-injection: a WRITE slot whose middle WQE carries a remote rkey deregistered after
//    request preparation, with later requests already posted on the same data QP. The failing
//    request and every later request must end in NIXL_ERR_BACKEND, none in success, with a
//    bounded wait and complete cleanup.
// 3. compact-error-injection: the same failure inside a compact sparse-CQE WRITE slot, followed by
//    ordinary dense requests, checking the sparse error drain and ordinal alignment.

#include <cuda_runtime.h>
#include <nixl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

struct options {
    std::string network_device;
    std::string gpu = "0";
    std::string mode = "compact-write";
    std::string oob_interface;
    std::string gid_index;
    std::string cuda_streams;
    std::vector<int> ports{47310, 47311};
};

constexpr int watchdogSeconds = 120;

[[noreturn]] void
fail(const std::string &message) {
    std::fprintf(stderr, "FAIL: %s\n", message.c_str());
    std::fflush(stderr);
    std::_Exit(EXIT_FAILURE);
}

void
check(bool ok, const std::string &what) {
    if (!ok) {
        fail(what);
    }
}

void
checkCuda(cudaError_t result, const std::string &what) {
    if (result != cudaSuccess) {
        fail(what + ": " + cudaGetErrorString(result));
    }
}

double
secondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

std::unique_ptr<nixlAgent>
makeAgent(const std::string &name, const options &opt, int port, nixlBackendH *&backend) {
    auto agent = std::make_unique<nixlAgent>(name, nixlAgentConfig(false, false));
    nixl_b_params_t params;
    nixl_mem_list_t mems;
    check(agent->getPluginParams("GPUNETIO", mems, params) == NIXL_SUCCESS,
          "GPUNETIO plugin not found");
    if (!opt.network_device.empty()) {
        params["network_devices"] = opt.network_device;
    }
    params["gpu_devices"] = opt.gpu;
    if (!opt.oob_interface.empty()) {
        params["oob_interface"] = opt.oob_interface;
    }
    if (!opt.gid_index.empty()) {
        params["gid_index"] = opt.gid_index;
    }
    if (!opt.cuda_streams.empty()) {
        params["cuda_streams"] = opt.cuda_streams;
    }
    params["oob_port"] = std::to_string(port);
    check(agent->createBackend("GPUNETIO", params, backend) == NIXL_SUCCESS,
          "createBackend " + name);
    return agent;
}

struct deviceBuffer {
    int device;
    size_t bytes;
    void *gpu = nullptr;
    unsigned char *host = nullptr;
    cudaStream_t stream = nullptr;
    nixl_reg_dlist_t regs{VRAM_SEG};

    deviceBuffer(int dev, size_t size) : device(dev), bytes(size) {
        checkCuda(cudaSetDevice(device), "set buffer device");
        checkCuda(cudaMalloc(&gpu, bytes), "cudaMalloc");
        checkCuda(cudaMallocHost(reinterpret_cast<void **>(&host), bytes), "cudaMallocHost");
        checkCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create copy stream");
        regs.addDesc(nixlBlobDesc(reinterpret_cast<uintptr_t>(gpu), bytes, device, ""));
    }

    void
    upload() {
        checkCuda(cudaSetDevice(device), "set upload device");
        checkCuda(cudaMemcpyAsync(gpu, host, bytes, cudaMemcpyHostToDevice, stream),
                  "copy to device");
        checkCuda(cudaStreamSynchronize(stream), "complete upload");
    }

    void
    download() {
        checkCuda(cudaSetDevice(device), "set download device");
        checkCuda(cudaMemcpyAsync(host, gpu, bytes, cudaMemcpyDeviceToHost, stream),
                  "copy from device");
        checkCuda(cudaStreamSynchronize(stream), "complete download");
    }

    void
    free() {
        checkCuda(cudaSetDevice(device), "set free device");
        checkCuda(cudaStreamDestroy(stream), "destroy copy stream");
        checkCuda(cudaFree(gpu), "cudaFree");
        checkCuda(cudaFreeHost(host), "cudaFreeHost");
        gpu = nullptr;
        host = nullptr;
    }
};

void
registerMem(nixlAgent &agent, nixlBackendH *backend, nixl_reg_dlist_t &regs) {
    nixl_opt_args_t args;
    args.backends.push_back(backend);
    check(agent.registerMem(regs, &args) == NIXL_SUCCESS, "registerMem");
}

void
deregisterMem(nixlAgent &agent, nixlBackendH *backend, nixl_reg_dlist_t &regs) {
    nixl_opt_args_t args;
    args.backends.push_back(backend);
    check(agent.deregisterMem(regs, &args) == NIXL_SUCCESS, "deregisterMem");
}

void
connectAgents(nixlAgent &a, nixlAgent &b, nixlBackendH *backend_a, nixlBackendH *backend_b) {
    std::string md_a, md_b, name_a, name_b;
    check(a.getLocalMD(md_a) == NIXL_SUCCESS && b.getLocalMD(md_b) == NIXL_SUCCESS, "getLocalMD");
    check(a.loadRemoteMD(md_b, name_b) == NIXL_SUCCESS, "A loads B");
    check(b.loadRemoteMD(md_a, name_a) == NIXL_SUCCESS, "B loads A");
    nixl_opt_args_t args_a;
    args_a.backends.push_back(backend_a);
    check(a.makeConnection(name_b, &args_a) == NIXL_SUCCESS, "A connects to B");
    nixl_opt_args_t args_b;
    args_b.backends.push_back(backend_b);
    check(b.makeConnection(name_a, &args_b) == NIXL_SUCCESS, "B connects to A");
}

// Compact WRITE: affine rows from a gapped local buffer to a contiguous or gapped remote buffer.
struct compactCase {
    const char *name;
    uint32_t rows;
    uint32_t itemSize;
    uint32_t localStride;
    uint32_t remoteStride;
};

constexpr size_t compactBufferBytes = 1 << 16;
constexpr size_t compactMarkerOffset = 1 << 15;
constexpr size_t compactMarkerBytes = 64;
constexpr size_t compactRounds = 2;

size_t
affineSpan(uint32_t rows, uint32_t itemSize, uint32_t stride) {
    return size_t(rows - 1) * stride * itemSize + itemSize;
}

unsigned char
compactPayloadByte(size_t case_index, size_t round, size_t row, size_t offset) {
    return static_cast<unsigned char>((case_index * 53 + round * 29 + row * 7 + offset * 3) % 251);
}

void
testCompactWrite(const options &opt) {
    const int device = std::atoi(opt.gpu.c_str());
    const compactCase cases[] = {
        {"gathered", 32, 64, 2, 1},
        {"strided", 20, 96, 1, 3},
    };
    checkCuda(cudaSetDevice(device), "set device");
    deviceBuffer source(device, compactBufferBytes);
    deviceBuffer target(device, compactBufferBytes);
    nixlBackendH *backend_a = nullptr;
    nixlBackendH *backend_b = nullptr;
    const std::string run =
        "compact-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    auto a = makeAgent(run + "-A", opt, opt.ports[0], backend_a);
    auto b = makeAgent(run + "-B", opt, opt.ports[1], backend_b);
    registerMem(*a, backend_a, source.regs);
    registerMem(*b, backend_b, target.regs);
    connectAgents(*a, *b, backend_a, backend_b);

    std::vector<unsigned char> expected(compactBufferBytes);
    size_t received_total = 0;

    for (size_t case_index = 0; case_index < sizeof(cases) / sizeof(cases[0]); ++case_index) {
        const auto &c = cases[case_index];
        const size_t payload_bytes = size_t(c.rows) * c.itemSize;
        check(affineSpan(c.rows, c.itemSize, c.localStride) <= compactMarkerOffset,
              "local span overlaps marker");
        check(affineSpan(c.rows, c.itemSize, c.remoteStride) <= compactMarkerOffset,
              "remote span overlaps marker");
        check(c.localStride != 0 && c.remoteStride != 0, "zero stride");

        nixl_xfer_dlist_t local(VRAM_SEG), remote(VRAM_SEG);
        local.addDesc(
            nixlBasicDesc(reinterpret_cast<uintptr_t>(source.gpu), payload_bytes, device));
        remote.addDesc(
            nixlBasicDesc(reinterpret_cast<uintptr_t>(target.gpu), payload_bytes, device));
        local.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(source.gpu) + compactMarkerOffset,
                                    compactMarkerBytes,
                                    device));
        remote.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(target.gpu) + compactMarkerOffset,
                                     compactMarkerBytes,
                                     device));
        const std::string plan = "gpunetio_strided_write_v1=" + std::to_string(c.rows) + "," +
            std::to_string(c.itemSize) + "," + std::to_string(c.localStride) + "," +
            std::to_string(c.remoteStride);
        const std::string marker = run + "-" + c.name + "-marker";
        nixl_opt_args_t xfer_args;
        xfer_args.backends.push_back(backend_a);
        xfer_args.notif = marker;
        xfer_args.customParam = plan;
        nixlXferReqH *request = nullptr;
        check(a->createXferReq(NIXL_WRITE, local, remote, run + "-B", request, &xfer_args) ==
                  NIXL_SUCCESS,
              "create compact WRITE " + std::string(c.name));
        check(request != nullptr, "compact WRITE handle");

        for (size_t round = 0; round < compactRounds; ++round) {
            const size_t local_stride_bytes = size_t(c.localStride) * c.itemSize;
            const size_t remote_stride_bytes = size_t(c.remoteStride) * c.itemSize;
            std::memset(source.host, 0, compactBufferBytes);
            for (uint32_t row = 0; row < c.rows; ++row) {
                for (uint32_t offset = 0; offset < c.itemSize; ++offset) {
                    source.host[size_t(row) * local_stride_bytes + offset] =
                        compactPayloadByte(case_index, round, row, offset);
                }
            }
            for (size_t offset = 0; offset < compactMarkerBytes; ++offset) {
                source.host[compactMarkerOffset + offset] =
                    static_cast<unsigned char>(0x80 + case_index * 13 + round * 5 + offset);
            }
            std::memset(target.host, 0xa5, compactBufferBytes);
            source.upload();
            target.upload();

            std::memset(expected.data(), 0xa5, compactBufferBytes);
            for (uint32_t row = 0; row < c.rows; ++row) {
                for (uint32_t offset = 0; offset < c.itemSize; ++offset) {
                    expected[size_t(row) * remote_stride_bytes + offset] =
                        source.host[size_t(row) * local_stride_bytes + offset];
                }
            }
            std::memcpy(expected.data() + compactMarkerOffset,
                        source.host + compactMarkerOffset,
                        compactMarkerBytes);

            checkCuda(cudaSetDevice(device), "set posting device");
            const nixl_status_t posted = a->postXferReq(request);
            check(posted == NIXL_SUCCESS || posted == NIXL_IN_PROG, "post compact WRITE");
            const size_t wanted_received = received_total + 1;
            const auto start = std::chrono::steady_clock::now();
            nixl_status_t status = posted;
            bool got_marker = false;
            while (status == NIXL_IN_PROG || !got_marker) {
                check(secondsSince(start) < 15.0,
                      "compact WRITE timeout " + std::string(c.name) + " round " +
                          std::to_string(round));
                if (status == NIXL_IN_PROG) {
                    status = a->getXferStatus(request);
                    check(status == NIXL_IN_PROG || status == NIXL_SUCCESS,
                          "compact WRITE status " + std::to_string(int(status)));
                }
                nixl_notifs_t notifs;
                checkCuda(cudaSetDevice(device), "set notification device");
                check(b->getNotifs(notifs) == NIXL_SUCCESS, "getNotifs");
                auto it = notifs.find(run + "-A");
                if (it != notifs.end()) {
                    for (const auto &message : it->second) {
                        check(message == marker, "compact WRITE marker mismatch");
                        received_total++;
                    }
                }
                got_marker = received_total == wanted_received;
                if (!got_marker || status == NIXL_IN_PROG) {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
            }
            check(status == NIXL_SUCCESS, "compact WRITE did not succeed");
            check(received_total == wanted_received, "compact WRITE notification count");
            target.download();
            for (size_t index = 0; index < compactBufferBytes; ++index) {
                check(target.host[index] == expected[index],
                      "compact WRITE byte mismatch " + std::string(c.name) + " round " +
                          std::to_string(round) + " offset " + std::to_string(index));
            }
            std::printf(
                "compact case=%s rows=%u item=%u local_stride=%u remote_stride=%u round=%zu "
                "status=0 marker=1 bytes_checked=%zu\n",
                c.name,
                c.rows,
                c.itemSize,
                c.localStride,
                c.remoteStride,
                round,
                compactBufferBytes);
        }
        checkCuda(cudaSetDevice(device), "set release device");
        check(a->releaseXferReq(request) == NIXL_SUCCESS, "release compact WRITE");
    }

    checkCuda(cudaSetDevice(device), "set deregister device");
    deregisterMem(*a, backend_a, source.regs);
    deregisterMem(*b, backend_b, target.regs);
    a.reset();
    b.reset();
    source.free();
    target.free();
    std::puts("PASS compact two-agent WRITE");
}

// Error injection: a prepared WRITE slot of 36 WQEs has its 4 middle WQEs target a remote MR
// that is deregistered before posting. 16 valid WQEs precede the invalid rkey, so the failure
// lands in the middle of the slot. Two later requests post behind it on the same data QP.
constexpr size_t errorWqeBytes = 1 << 20;
constexpr size_t errorWqeSpacing = 2 * errorWqeBytes;
constexpr uint32_t errorPrefixWqes = 16;
constexpr uint32_t errorInvalidWqes = 4;
constexpr uint32_t errorSuffixWqes = 16;
constexpr uint32_t errorFailingWqes = errorPrefixWqes + errorInvalidWqes + errorSuffixWqes;
constexpr uint32_t errorValidWqes = errorPrefixWqes + errorSuffixWqes;
constexpr uint32_t errorLaterWqes = 4;
constexpr size_t errorRequests = 3;

void
waitStreamBounded(cudaStream_t stream, double timeout_seconds, const std::string &what) {
    const auto start = std::chrono::steady_clock::now();
    while (true) {
        const cudaError_t status = cudaStreamQuery(stream);
        if (status == cudaSuccess) {
            return;
        }
        if (status != cudaErrorNotReady) {
            checkCuda(status, what);
        }
        check(secondsSince(start) < timeout_seconds, what + " timeout");
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}

void
testErrorInjection(const options &opt) {
    const int device = std::atoi(opt.gpu.c_str());
    checkCuda(cudaSetDevice(device), "set device");
    deviceBuffer source(device, size_t(errorFailingWqes) * errorWqeSpacing);
    deviceBuffer remote_valid(device, size_t(errorValidWqes) * errorWqeSpacing);
    deviceBuffer remote_bad(device, size_t(errorInvalidWqes) * errorWqeSpacing);
    std::memset(source.host, 0x5a, source.bytes);
    source.upload();

    nixlBackendH *backend_a = nullptr;
    nixlBackendH *backend_b = nullptr;
    const std::string run =
        "inject-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    auto a = makeAgent(run + "-A", opt, opt.ports[0], backend_a);
    auto b = makeAgent(run + "-B", opt, opt.ports[1], backend_b);
    registerMem(*a, backend_a, source.regs);
    registerMem(*b, backend_b, remote_valid.regs);
    registerMem(*b, backend_b, remote_bad.regs);
    connectAgents(*a, *b, backend_a, backend_b);

    cudaStream_t stream = nullptr;
    checkCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create posting stream");
    nixl_opt_args_t xfer_args;
    xfer_args.backends.push_back(backend_a);
    xfer_args.customParam.resize(sizeof(stream));
    std::memcpy(xfer_args.customParam.data(), &stream, sizeof(stream));

    nixl_xfer_dlist_t failing_local(VRAM_SEG), failing_remote(VRAM_SEG);
    for (uint32_t index = 0; index < errorFailingWqes; ++index) {
        failing_local.addDesc(
            nixlBasicDesc(reinterpret_cast<uintptr_t>(source.gpu) + size_t(index) * errorWqeSpacing,
                          errorWqeBytes,
                          device));
        uintptr_t remote_addr;
        if (index >= errorPrefixWqes && index < errorPrefixWqes + errorInvalidWqes) {
            remote_addr = reinterpret_cast<uintptr_t>(remote_bad.gpu) +
                size_t(index - errorPrefixWqes) * errorWqeSpacing;
        } else {
            const uint32_t valid_index = index < errorPrefixWqes ? index : index - errorInvalidWqes;
            remote_addr = reinterpret_cast<uintptr_t>(remote_valid.gpu) +
                size_t(valid_index) * errorWqeSpacing;
        }
        failing_remote.addDesc(nixlBasicDesc(remote_addr, errorWqeBytes, device));
    }

    std::array<nixlXferReqH *, errorRequests> requests{};
    check(a->createXferReq(
              NIXL_WRITE, failing_local, failing_remote, run + "-B", requests[0], &xfer_args) ==
              NIXL_SUCCESS,
          "create failing WRITE");
    for (size_t request_index = 1; request_index < errorRequests; ++request_index) {
        nixl_xfer_dlist_t local(VRAM_SEG), remote(VRAM_SEG);
        for (uint32_t index = 0; index < errorLaterWqes; ++index) {
            local.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(source.gpu) +
                                            size_t(index) * errorWqeSpacing,
                                        errorWqeBytes,
                                        device));
            remote.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(remote_valid.gpu) +
                                             size_t(index) * errorWqeSpacing,
                                         errorWqeBytes,
                                         device));
        }
        check(a->createXferReq(
                  NIXL_WRITE, local, remote, run + "-B", requests[request_index], &xfer_args) ==
                  NIXL_SUCCESS,
              "create later WRITE " + std::to_string(request_index));
    }

    // Deregister only the remote MR used by the middle WQEs. The staged request keeps its rkey.
    checkCuda(cudaSetDevice(device), "set deregister device");
    deregisterMem(*b, backend_b, remote_bad.regs);

    std::array<nixl_status_t, errorRequests> posted{};
    for (size_t request_index = 0; request_index < errorRequests; ++request_index) {
        checkCuda(cudaSetDevice(device), "set posting device");
        posted[request_index] = a->postXferReq(requests[request_index]);
        check(posted[request_index] == NIXL_SUCCESS || posted[request_index] == NIXL_IN_PROG,
              "post failing/later WRITE " + std::to_string(request_index) + " status " +
                  std::to_string(int(posted[request_index])));
        std::printf("post index=%zu status=%d order=%zu\n",
                    request_index,
                    int(posted[request_index]),
                    request_index);
    }
    waitStreamBounded(stream, 15.0, "posting stream");
    std::printf("posted failing=0 later=1,2 same_qp=1 failing_wqes=%u invalid_start_wqe=%u "
                "later_wqes=%u\n",
                errorFailingWqes,
                errorPrefixWqes,
                errorLaterWqes);
    std::fflush(stdout);

    std::array<nixl_status_t, errorRequests> status{};
    status.fill(NIXL_IN_PROG);
    std::array<bool, errorRequests> ever_success{};
    ever_success.fill(false);
    std::array<bool, errorRequests> terminal{};
    terminal.fill(false);
    const auto start = std::chrono::steady_clock::now();
    while (true) {
        bool all_terminal = true;
        for (size_t request_index = 0; request_index < errorRequests; ++request_index) {
            if (terminal[request_index]) {
                continue;
            }
            checkCuda(cudaSetDevice(device), "set status device");
            status[request_index] = a->getXferStatus(requests[request_index]);
            if (status[request_index] == NIXL_SUCCESS) {
                ever_success[request_index] = true;
            }
            if (status[request_index] != NIXL_IN_PROG) {
                terminal[request_index] = true;
                std::printf("terminal index=%zu status=%d elapsed_us=%.1f\n",
                            request_index,
                            int(status[request_index]),
                            secondsSince(start) * 1e6);
                std::fflush(stdout);
            } else {
                all_terminal = false;
            }
        }
        if (all_terminal) {
            break;
        }
        check(secondsSince(start) < 20.0, "error-injection status timeout");
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    for (size_t request_index = 0; request_index < errorRequests; ++request_index) {
        check(status[request_index] == NIXL_ERR_BACKEND,
              "request " + std::to_string(request_index) + " status " +
                  std::to_string(int(status[request_index])) + " (expected NIXL_ERR_BACKEND)");
        check(!ever_success[request_index],
              "request " + std::to_string(request_index) + " reported success");
    }

    for (size_t request_index = 0; request_index < errorRequests; ++request_index) {
        checkCuda(cudaSetDevice(device), "set release device");
        check(a->releaseXferReq(requests[request_index]) == NIXL_SUCCESS,
              "release WRITE " + std::to_string(request_index));
    }
    checkCuda(cudaStreamDestroy(stream), "destroy posting stream");
    checkCuda(cudaSetDevice(device), "set deregister cleanup device");
    deregisterMem(*a, backend_a, source.regs);
    deregisterMem(*b, backend_b, remote_valid.regs);
    a.reset();
    b.reset();
    remote_bad.free();
    remote_valid.free();
    source.free();
    std::puts("PASS error-injection failing-and-later-error");
}

// A compact WRITE slot keeps one CQE per slot when it gathers more than two rows per WQE. Its
// second run targets a remote MR deregistered after request preparation; two ordinary dense
// requests follow on the same data QP. The failing sparse slot must drain its flush CQEs and the
// later dense slots must fail rather than report success.
void
testCompactErrorInjection(const options &opt) {
    const int device = std::atoi(opt.gpu.c_str());
    constexpr uint32_t rows = 32;
    constexpr uint32_t itemSize = 64;
    constexpr uint32_t runCount = 4;
    constexpr uint32_t badRun = 1;
    constexpr size_t tailBytes = 64;
    constexpr uint32_t laterWqes = 4;
    constexpr size_t laterWqeBytes = 64 * 1024;
    constexpr size_t errorRequests = 3;
    const size_t runBytes = size_t(rows) * itemSize;
    const size_t compactBytes = size_t(runCount) * runBytes + tailBytes;

    checkCuda(cudaSetDevice(device), "set device");
    deviceBuffer source(device, compactBytes);
    deviceBuffer remote_valid(device, compactBytes);
    deviceBuffer remote_bad(device, runBytes);
    deviceBuffer later_source(device, size_t(laterWqes) * laterWqeBytes);
    deviceBuffer later_target(device, size_t(laterWqes) * laterWqeBytes);
    std::memset(source.host, 0x3c, source.bytes);
    source.upload();

    nixlBackendH *backend_a = nullptr;
    nixlBackendH *backend_b = nullptr;
    const std::string run = "compact-error-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    options single_stream = opt;
    single_stream.cuda_streams = "1";
    auto a = makeAgent(run + "-A", single_stream, opt.ports[0], backend_a);
    auto b = makeAgent(run + "-B", single_stream, opt.ports[1], backend_b);
    registerMem(*a, backend_a, source.regs);
    registerMem(*a, backend_a, later_source.regs);
    registerMem(*b, backend_b, remote_valid.regs);
    registerMem(*b, backend_b, remote_bad.regs);
    registerMem(*b, backend_b, later_target.regs);
    connectAgents(*a, *b, backend_a, backend_b);

    nixl_xfer_dlist_t compact_local(VRAM_SEG), compact_remote(VRAM_SEG);
    for (uint32_t index = 0; index < runCount; ++index) {
        compact_local.addDesc(nixlBasicDesc(
            reinterpret_cast<uintptr_t>(source.gpu) + size_t(index) * runBytes, runBytes, device));
        const uintptr_t remote_addr = index == badRun ?
            reinterpret_cast<uintptr_t>(remote_bad.gpu) :
            reinterpret_cast<uintptr_t>(remote_valid.gpu) + size_t(index) * runBytes;
        compact_remote.addDesc(nixlBasicDesc(remote_addr, runBytes, device));
    }
    compact_local.addDesc(nixlBasicDesc(
        reinterpret_cast<uintptr_t>(source.gpu) + size_t(runCount) * runBytes, tailBytes, device));
    compact_remote.addDesc(
        nixlBasicDesc(reinterpret_cast<uintptr_t>(remote_valid.gpu) + size_t(runCount) * runBytes,
                      tailBytes,
                      device));
    nixl_opt_args_t compact_args;
    compact_args.backends.push_back(backend_a);
    compact_args.customParam = "gpunetio_strided_write_v1=" + std::to_string(rows) + "," +
        std::to_string(itemSize) + ",1,1";

    nixl_xfer_dlist_t later_local(VRAM_SEG), later_remote(VRAM_SEG);
    for (uint32_t index = 0; index < laterWqes; ++index) {
        later_local.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(later_source.gpu) +
                                              size_t(index) * laterWqeBytes,
                                          laterWqeBytes,
                                          device));
        later_remote.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(later_target.gpu) +
                                               size_t(index) * laterWqeBytes,
                                           laterWqeBytes,
                                           device));
    }
    nixl_opt_args_t later_args;
    later_args.backends.push_back(backend_a);

    std::array<nixlXferReqH *, errorRequests> requests{};
    check(a->createXferReq(
              NIXL_WRITE, compact_local, compact_remote, run + "-B", requests[0], &compact_args) ==
              NIXL_SUCCESS,
          "create compact failing WRITE");
    for (size_t request_index = 1; request_index < errorRequests; ++request_index) {
        check(a->createXferReq(NIXL_WRITE,
                               later_local,
                               later_remote,
                               run + "-B",
                               requests[request_index],
                               &later_args) == NIXL_SUCCESS,
              "create later dense WRITE " + std::to_string(request_index));
    }

    checkCuda(cudaSetDevice(device), "set deregister device");
    deregisterMem(*b, backend_b, remote_bad.regs);

    for (size_t request_index = 0; request_index < errorRequests; ++request_index) {
        checkCuda(cudaSetDevice(device), "set posting device");
        const nixl_status_t posted = a->postXferReq(requests[request_index]);
        check(posted == NIXL_SUCCESS || posted == NIXL_IN_PROG,
              "post compact error WRITE " + std::to_string(request_index) + " status " +
                  std::to_string(int(posted)));
        std::printf("compact-error post index=%zu status=%d\n", request_index, int(posted));
    }

    std::array<nixl_status_t, errorRequests> status{};
    status.fill(NIXL_IN_PROG);
    std::array<bool, errorRequests> ever_success{};
    ever_success.fill(false);
    std::array<bool, errorRequests> terminal{};
    terminal.fill(false);
    const auto start = std::chrono::steady_clock::now();
    while (true) {
        bool all_terminal = true;
        for (size_t request_index = 0; request_index < errorRequests; ++request_index) {
            if (terminal[request_index]) {
                continue;
            }
            checkCuda(cudaSetDevice(device), "set status device");
            status[request_index] = a->getXferStatus(requests[request_index]);
            if (status[request_index] == NIXL_SUCCESS) {
                ever_success[request_index] = true;
            }
            if (status[request_index] != NIXL_IN_PROG) {
                terminal[request_index] = true;
                std::printf("compact-error terminal index=%zu status=%d elapsed_us=%.1f\n",
                            request_index,
                            int(status[request_index]),
                            secondsSince(start) * 1e6);
            } else {
                all_terminal = false;
            }
        }
        if (all_terminal) {
            break;
        }
        check(secondsSince(start) < 20.0, "compact-error status timeout");
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    for (size_t request_index = 0; request_index < errorRequests; ++request_index) {
        check(status[request_index] == NIXL_ERR_BACKEND,
              "compact-error request " + std::to_string(request_index) + " status " +
                  std::to_string(int(status[request_index])) + " (expected NIXL_ERR_BACKEND)");
        check(!ever_success[request_index],
              "compact-error request " + std::to_string(request_index) + " reported success");
    }

    for (size_t request_index = 0; request_index < errorRequests; ++request_index) {
        checkCuda(cudaSetDevice(device), "set release device");
        check(a->releaseXferReq(requests[request_index]) == NIXL_SUCCESS,
              "release compact-error WRITE " + std::to_string(request_index));
    }
    checkCuda(cudaSetDevice(device), "set deregister cleanup device");
    deregisterMem(*a, backend_a, source.regs);
    deregisterMem(*a, backend_a, later_source.regs);
    deregisterMem(*b, backend_b, remote_valid.regs);
    deregisterMem(*b, backend_b, later_target.regs);
    a.reset();
    b.reset();
    later_target.free();
    later_source.free();
    remote_bad.free();
    remote_valid.free();
    source.free();
    std::puts("PASS compact error-injection sparse-mid-slot");
}

options
parse(int argc, char **argv) {
    options opt;
    if (argc == 1) {
        return opt;
    }
    check((argc - 1) % 2 == 0, "options need key/value pairs");
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string key = argv[i];
        const std::string value = argv[i + 1];
        if (key == "--mode") {
            opt.mode = value;
        } else if (key == "--network-device") {
            opt.network_device = value;
        } else if (key == "--gpu") {
            opt.gpu = value;
        } else if (key == "--oob-interface") {
            opt.oob_interface = value;
        } else if (key == "--gid-index") {
            opt.gid_index = value;
        } else if (key == "--ports") {
            opt.ports.clear();
            for (size_t start = 0; start <= value.size();) {
                const size_t end = std::min(value.find(',', start), value.size());
                opt.ports.push_back(std::atoi(value.substr(start, end - start).c_str()));
                start = end + 1;
            }
            check(opt.ports.size() == 2, "--ports needs two comma-separated ports");
        } else {
            fail("unknown option " + key +
                 "; use --mode, --network-device, --gpu, --oob-interface, --gid-index or --ports");
        }
    }
    check(opt.mode == "compact-write" || opt.mode == "error-injection" ||
              opt.mode == "compact-error-injection",
          "unknown test mode");
    for (size_t i = 0; i < opt.ports.size(); ++i) {
        check(opt.ports[i] > 0 && opt.ports[i] <= 65535, "invalid OOB port");
        for (size_t j = 0; j < i; ++j) {
            check(opt.ports[i] != opt.ports[j], "distinct OOB ports required");
        }
    }
    return opt;
}

} // namespace

int
main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const options opt = parse(argc, argv);
    std::atomic<bool> done{false};
    std::thread watchdog([&done] {
        const auto start = std::chrono::steady_clock::now();
        while (!done.load()) {
            if (secondsSince(start) > watchdogSeconds) {
                fail("no progress after " + std::to_string(watchdogSeconds) + " s");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    });

    if (opt.mode == "compact-write") {
        testCompactWrite(opt);
    } else if (opt.mode == "error-injection") {
        testErrorInjection(opt);
    } else {
        testCompactErrorInjection(opt);
    }

    done = true;
    watchdog.join();
    std::printf("PASS\n");
    return EXIT_SUCCESS;
}
