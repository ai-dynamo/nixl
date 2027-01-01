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

// Destroys GPUNETIO backends while other GPUNETIO backends on the same GPU keep running in the
// same process. Each backend keeps a progress kernel resident, and CUDA frees wait for every
// kernel in the process, so a destructor must pause the other backends' kernels.
// 1. Idle: destroy the first of two backends, then the second.
// 2. Busy: one backend READs from another, with notifications, while a third is destroyed.

#include <cuda_runtime.h>
#include <nixl.h>

#include <algorithm>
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
    std::string target_gpu = "1";
    std::string mode = "teardown";
    int owners = 1;
    std::string oob_interface;
    std::string gid_index;
    // One OOB port per backend: A, B, then the busy test's B, C and A.
    std::vector<int> ports{47300, 47301, 47302, 47303, 47304};
};

constexpr size_t bufferBytes = 1 << 20;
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
    params["oob_port"] = std::to_string(port);
    if (opt.mode == "ordered-owners") {
        params["data_qp_count"] = "1";
        params["progress_owners"] = std::to_string(opt.owners);
        params["ordered_notifications"] = "1";
    }
    check(agent->createBackend("GPUNETIO", params, backend) == NIXL_SUCCESS,
          "createBackend " + name);
    return agent;
}

// Returns the seconds the destruction took.
double
destroy(std::unique_ptr<nixlAgent> &agent) {
    const auto start = std::chrono::steady_clock::now();
    agent.reset();
    return secondsSince(start);
}

void
testIdle(const options &opt) {
    nixlBackendH *backend_a = nullptr;
    nixlBackendH *backend_b = nullptr;
    auto a = makeAgent("A", opt, opt.ports[0], backend_a);
    auto b = makeAgent("B", opt, opt.ports[1], backend_b);
    const double a_seconds = destroy(a);
    const double b_seconds = destroy(b);
    std::printf(
        "idle: destroyed A in %.2f s while B ran, then B in %.2f s\n", a_seconds, b_seconds);
}

struct registeredBuffer {
    void *addr = nullptr;
    nixl_reg_dlist_t regs{VRAM_SEG};
};

// Call before creating any backend: cudaMalloc can wait for running kernels, and a backend's
// progress kernel runs until the backend is destroyed.
registeredBuffer
allocateBuffer(int device, int fill) {
    registeredBuffer buffer;
    checkCuda(cudaMalloc(&buffer.addr, bufferBytes), "cudaMalloc");
    checkCuda(cudaMemset(buffer.addr, fill, bufferBytes), "cudaMemset");
    checkCuda(cudaStreamSynchronize(0), "cudaStreamSynchronize");
    buffer.regs.addDesc(
        nixlBlobDesc(reinterpret_cast<uintptr_t>(buffer.addr), bufferBytes, device, ""));
    return buffer;
}

void
registerBuffer(nixlAgent &agent, nixlBackendH *backend, registeredBuffer &buffer) {
    nixl_opt_args_t args;
    args.backends.push_back(backend);
    check(agent.registerMem(buffer.regs, &args) == NIXL_SUCCESS, "registerMem");
}

void
testBusy(const options &opt) {
    const int device = std::atoi(opt.gpu.c_str());
    checkCuda(cudaSetDevice(device), "cudaSetDevice");
    auto local = allocateBuffer(device, 0x00);
    auto remote = allocateBuffer(device, 0x5a);

    nixlBackendH *backend_a = nullptr;
    nixlBackendH *backend_b = nullptr;
    nixlBackendH *backend_c = nullptr;
    auto b = makeAgent("B", opt, opt.ports[2], backend_b);
    registerBuffer(*b, backend_b, local);
    auto c = makeAgent("C", opt, opt.ports[3], backend_c);
    registerBuffer(*c, backend_c, remote);
    auto a = makeAgent("A", opt, opt.ports[4], backend_a);

    std::string md_b, md_c, name;
    check(b->getLocalMD(md_b) == NIXL_SUCCESS && c->getLocalMD(md_c) == NIXL_SUCCESS, "getLocalMD");
    check(b->loadRemoteMD(md_c, name) == NIXL_SUCCESS && name == "C", "B loads C");
    check(c->loadRemoteMD(md_b, name) == NIXL_SUCCESS && name == "B", "C loads B");

    nixl_xfer_dlist_t local_list(VRAM_SEG);
    nixl_xfer_dlist_t remote_list(VRAM_SEG);
    local_list.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(local.addr), bufferBytes, device));
    remote_list.addDesc(
        nixlBasicDesc(reinterpret_cast<uintptr_t>(remote.addr), bufferBytes, device));
    nixl_opt_args_t xfer_args;
    xfer_args.backends.push_back(backend_b);
    xfer_args.notif = "teardown";
    nixlXferReqH *request = nullptr;
    check(b->createXferReq(NIXL_READ, local_list, remote_list, "C", request, &xfer_args) ==
              NIXL_SUCCESS,
          "createXferReq");

    std::atomic<bool> stop{false};
    std::atomic<int> completed{0};
    std::atomic<bool> xfer_failed{false};
    std::thread reader([&] {
        while (!stop.load()) {
            nixl_status_t status = b->postXferReq(request);
            while (status == NIXL_IN_PROG) {
                status = b->getXferStatus(request);
            }
            if (status != NIXL_SUCCESS) {
                xfer_failed = true;
                return;
            }
            ++completed;
        }
    });
    std::atomic<bool> reader_done{false};
    std::atomic<int> notified{0};
    std::thread notifications([&] {
        nixl_notifs_t notifs;
        // completed is final once the reader is done.
        while (!reader_done.load() || notified.load() < completed.load()) {
            if (c->getNotifs(notifs) != NIXL_SUCCESS) {
                return;
            }
            notified = static_cast<int>(notifs["B"].size());
            std::this_thread::yield();
        }
    });

    while (completed.load() < 20 && !xfer_failed.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const int before = completed.load();
    const double a_seconds = destroy(a);
    const int during = completed.load() - before;
    const int at_destroy = completed.load();
    while (completed.load() < at_destroy + 20 && !xfer_failed.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    stop = true;
    reader.join();
    reader_done = true;
    notifications.join();
    check(!xfer_failed.load(), "READ failed while another backend was destroyed");
    check(notified.load() == completed.load(),
          "notifications " + std::to_string(notified.load()) + " != READs " +
              std::to_string(completed.load()));

    std::vector<unsigned char> host(bufferBytes);
    checkCuda(cudaMemcpy(host.data(), local.addr, bufferBytes, cudaMemcpyDeviceToHost),
              "cudaMemcpy");
    for (size_t i = 0; i < bufferBytes; ++i) {
        check(host[i] == 0x5a, "READ data mismatch at byte " + std::to_string(i));
    }
    std::printf("busy: destroyed A in %.2f s with READs in flight (%d completed meanwhile); "
                "%d READs and notifications in total\n",
                a_seconds,
                during,
                completed.load());

    check(b->releaseXferReq(request) == NIXL_SUCCESS, "releaseXferReq");
    nixl_opt_args_t b_args;
    b_args.backends.push_back(backend_b);
    nixl_opt_args_t c_args;
    c_args.backends.push_back(backend_c);
    check(b->deregisterMem(local.regs, &b_args) == NIXL_SUCCESS, "deregisterMem B");
    check(c->deregisterMem(remote.regs, &c_args) == NIXL_SUCCESS, "deregisterMem C");
    const double b_seconds = destroy(b);
    const double c_seconds = destroy(c);
    std::printf("busy: destroyed B in %.2f s, C in %.2f s\n", b_seconds, c_seconds);
    // No progress kernel is left, so freeing does not wait.
    checkCuda(cudaFree(local.addr), "cudaFree");
    checkCuda(cudaFree(remote.addr), "cudaFree");
}

// Extends the existing same-process backend lifecycle test to ordered peer completion.
constexpr size_t ownerBytes = 16384;
constexpr size_t ownerRounds = 128;

struct ownerBuffer {
    int device;
    void *gpu = nullptr;
    unsigned char *host = nullptr;
    cudaStream_t stream = nullptr;
    nixl_reg_dlist_t regs{VRAM_SEG};

    explicit ownerBuffer(int dev) : device(dev) {
        checkCuda(cudaSetDevice(device), "set device");
        checkCuda(cudaMalloc(&gpu, ownerBytes), "allocate buffer");
        checkCuda(cudaMallocHost(reinterpret_cast<void **>(&host), ownerBytes), "allocate staging");
        checkCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
        regs.addDesc(nixlBlobDesc(reinterpret_cast<uintptr_t>(gpu), ownerBytes, device, ""));
    }

    void
    copy(cudaMemcpyKind kind) {
        checkCuda(cudaSetDevice(device), "set copy device");
        checkCuda(cudaMemcpyAsync(kind == cudaMemcpyHostToDevice ? gpu : host,
                                  kind == cudaMemcpyHostToDevice ? host : gpu,
                                  ownerBytes,
                                  kind,
                                  stream),
                  "copy buffer");
        checkCuda(cudaStreamSynchronize(stream), "complete copy");
    }

    void
    free() {
        checkCuda(cudaSetDevice(device), "set free device");
        checkCuda(cudaStreamDestroy(stream), "destroy stream");
        checkCuda(cudaFree(gpu), "free buffer");
        checkCuda(cudaFreeHost(host), "free staging");
    }
};

unsigned char
pattern(size_t peer, size_t round, size_t offset) {
    return static_cast<unsigned char>((peer * 79 + round * 17 + offset * 3) % 251);
}

void
testOrderedOwners(const options &opt) {
    const int source = std::atoi(opt.gpu.c_str()), target = std::atoi(opt.target_gpu.c_str());
    check(source >= 0 && target >= 0 && source != target, "two distinct GPUs required");
    options source_opt = opt, target_opt = opt;
    source_opt.owners = 2;
    target_opt.owners = 1;
    target_opt.gpu = opt.target_gpu;
    // Allocate all CUDA resources before any persistent progress kernel starts.
    ownerBuffer src0(source), src1(source), dst0(target), dst1(target);
    ownerBuffer *src[] = {&src0, &src1}, *dst[] = {&dst0, &dst1};
    const std::string run = "owner-" +
        std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())) + "-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    std::string names[] = {run + "-A", run + "-B", run + "-C"};
    std::unique_ptr<nixlAgent> agents[3];
    nixlBackendH *backends[3] = {};
    nixl_opt_args_t args[3];
    for (int i = 0; i < 3; ++i) {
        const auto &agent_opt = i == 0 ? source_opt : target_opt;
        checkCuda(cudaSetDevice(i == 0 ? source : target), "set backend device");
        agents[i] = makeAgent(names[i], agent_opt, opt.ports[i], backends[i]);
        args[i].backends.push_back(backends[i]);
    }
    for (int p = 0; p < 2; ++p) {
        checkCuda(cudaSetDevice(source), "set source registration device");
        check(agents[0]->registerMem(src[p]->regs, &args[0]) == NIXL_SUCCESS, "register source");
        checkCuda(cudaSetDevice(target), "set target registration device");
        check(agents[p + 1]->registerMem(dst[p]->regs, &args[p + 1]) == NIXL_SUCCESS,
              "register target");
    }
    std::string md[3];
    for (int i = 0; i < 3; ++i) {
        check(agents[i]->getLocalMD(md[i]) == NIXL_SUCCESS, "export metadata");
    }
    nixlXferReqH *requests[2] = {};
    nixl_notifs_t notifications[2];
    std::string markers[2] = {run + "-B-marker", run + "-C-marker"};
    // Load A->B, then A->C: loadRemoteMD creates QPs; qpMap.size()%2 assigns 0, then 1.
    for (int p = 0; p < 2; ++p) {
        std::string name;
        checkCuda(cudaSetDevice(source), "set source metadata device");
        check(agents[0]->loadRemoteMD(md[p + 1], name) == NIXL_SUCCESS && name == names[p + 1],
              "load target metadata");
        checkCuda(cudaSetDevice(target), "set target metadata device");
        check(agents[p + 1]->loadRemoteMD(md[0], name) == NIXL_SUCCESS && name == names[0],
              "load source metadata");
        checkCuda(cudaSetDevice(source), "set connection device");
        check(agents[0]->makeConnection(names[p + 1], &args[0]) == NIXL_SUCCESS, "connect target");
        nixl_xfer_dlist_t local(VRAM_SEG), remote(VRAM_SEG);
        local.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(src[p]->gpu), ownerBytes, source));
        remote.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(dst[p]->gpu), ownerBytes, target));
        auto xfer_args = args[0];
        xfer_args.notif = markers[p];
        check(agents[0]->createXferReq(
                  NIXL_WRITE, local, remote, names[p + 1], requests[p], &xfer_args) == NIXL_SUCCESS,
              "create WRITE");
    }
    for (size_t round = 0; round < ownerRounds; ++round) {
        nixl_status_t status[2];
        for (size_t p = 0; p < 2; ++p) {
            for (size_t j = 0; j < ownerBytes; ++j) {
                src[p]->host[j] = pattern(p, round, j);
            }
            src[p]->copy(cudaMemcpyHostToDevice);
        }
        checkCuda(cudaSetDevice(source), "set posting device");
        for (int p = 0; p < 2; ++p) {
            status[p] = agents[0]->postXferReq(requests[p]);
        }
        bool complete[2] = {};
        while (!complete[0] || !complete[1]) {
            for (int p = 0; p < 2; ++p) {
                if (complete[p]) {
                    continue;
                }
                checkCuda(cudaSetDevice(source), "set progress device");
                if (status[p] == NIXL_IN_PROG) {
                    status[p] = agents[0]->getXferStatus(requests[p]);
                }
                check(status[p] == NIXL_SUCCESS || status[p] == NIXL_IN_PROG, "WRITE status");
                checkCuda(cudaSetDevice(target), "set notification device");
                check(agents[p + 1]->getNotifs(notifications[p]) == NIXL_SUCCESS,
                      "get notifications");
                const auto &received = notifications[p][names[0]];
                check(received.size() <= round + 1, "excess notification");
                if (status[p] != NIXL_SUCCESS || received.size() != round + 1) {
                    continue;
                }
                check(received.back() == markers[p], "notification marker");
                dst[p]->copy(cudaMemcpyDeviceToHost);
                for (size_t j = 0; j < ownerBytes; ++j) {
                    check(dst[p]->host[j] == pattern(p, round, j), "target data mismatch");
                }
                complete[p] = true;
            }
            std::this_thread::yield();
        }
    }
    for (int p = 0; p < 2; ++p) {
        std::printf("peer=%s configured_owner=%d completed=%zu notifications=%zu data_checks=%zu\n",
                    names[p + 1].c_str(),
                    p,
                    ownerRounds,
                    notifications[p][names[0]].size(),
                    ownerRounds);
        checkCuda(cudaSetDevice(source), "set request release device");
        check(agents[0]->releaseXferReq(requests[p]) == NIXL_SUCCESS, "release WRITE");
        check(agents[0]->deregisterMem(src[p]->regs, &args[0]) == NIXL_SUCCESS,
              "deregister source");
        checkCuda(cudaSetDevice(target), "set target deregistration device");
        check(agents[p + 1]->deregisterMem(dst[p]->regs, &args[p + 1]) == NIXL_SUCCESS,
              "deregister target");
    }
    // Stop every backend before freeing resources on either GPU.
    for (int i = 0; i < 3; ++i) {
        checkCuda(cudaSetDevice(i == 0 ? source : target), "set destruction device");
        agents[i].reset();
    }
    src0.free();
    src1.free();
    dst0.free();
    dst1.free();
    std::puts("PASS ordered two-owner WRITE");
}

options
parse(int argc, char **argv) {
    options opt;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string key = argv[i];
        const std::string value = argv[i + 1];
        if (key == "--mode") {
            opt.mode = value;
        } else if (key == "--target-gpu") {
            opt.target_gpu = value;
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
            check(opt.ports.size() == 5, "--ports needs five comma-separated ports");
        } else {
            fail("unknown option " + key +
                 "; use --network-device, --gpu, --oob-interface, --gid-index or --ports");
        }
    }
    check(opt.mode == "teardown" || opt.mode == "ordered-owners", "unknown test mode");
    if (opt.mode == "ordered-owners") {
        for (size_t i = 0; i < 3; ++i) {
            check(opt.ports[i] > 0 && opt.ports[i] <= 65535, "invalid OOB port");
            for (size_t j = 0; j < i; ++j) {
                check(opt.ports[i] != opt.ports[j], "distinct OOB ports required");
            }
        }
    }
    return opt;
}

} // namespace

int
main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0); // fail() exits without flushing.
    const options opt = parse(argc, argv);
    std::atomic<bool> done{false};
    std::thread watchdog([&done] {
        const auto start = std::chrono::steady_clock::now();
        while (!done.load()) {
            if (secondsSince(start) > watchdogSeconds) {
                fail("no progress after " + std::to_string(watchdogSeconds) +
                     " s: a backend teardown is blocked");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    });

    if (opt.mode == "ordered-owners") {
        testOrderedOwners(opt);
    } else {
        testIdle(opt);
        testBusy(opt);
    }

    done = true;
    watchdog.join();
    std::printf("PASS\n");
    return EXIT_SUCCESS;
}
