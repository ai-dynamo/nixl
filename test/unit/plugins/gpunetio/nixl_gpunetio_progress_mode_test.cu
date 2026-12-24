// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Verifies progress_mode=host|device_only constructor validation, handshake matching,
// host API guards, device GET channels and mixed-mode rejection on one node.
#include <nixl.h>
#include <cuda_runtime.h>
#include <gpu/nixl_device.cuh>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

std::string nic, iface, gid, gpu = "0";
int basePort = 33110;
constexpr size_t kBuf = 1 << 16;

[[noreturn]] void
fail(const char *m) {
    std::fprintf(stderr, "FAIL: %s\n", m);
    std::_Exit(1);
}

void
check(bool ok, const char *what) {
    if (!ok) {
        fail(what);
    }
}

struct Agent {
    std::unique_ptr<nixlAgent> agent;
    nixlBackendH *be = nullptr;
};

nixl_b_params_t
baseParams(nixlAgent &agent,
           int port,
           const std::string &mode,
           int native,
           const std::string &data = "1") {
    nixl_b_params_t params;
    nixl_mem_list_t mems;
    check(agent.getPluginParams("GPUNETIO", mems, params) == NIXL_SUCCESS, "getPluginParams");
    params["network_devices"] = nic;
    params["oob_interface"] = iface;
    params["gpu_devices"] = gpu;
    params["gid_index"] = gid;
    params["oob_port"] = std::to_string(port);
    params["native_qp_count"] = std::to_string(native);
    params["data_qp_count"] = data;
    if (!mode.empty()) {
        params["progress_mode"] = mode;
    }
    return params;
}

Agent
makeAgent(const std::string &name, int port, const std::string &mode, int native = 1) {
    Agent a;
    a.agent = std::make_unique<nixlAgent>(name, nixlAgentConfig(false, false));
    const auto params = baseParams(*a.agent, basePort + port - 33110, mode, native);
    check(a.agent->createBackend("GPUNETIO", params, a.be) == NIXL_SUCCESS,
          ("createBackend " + name).c_str());
    return a;
}

// Invalid constructor arguments make create_engine return nullptr, which nixlAgent
// surfaces as NIXL_ERR_BACKEND with a null handle.
void
expectCreateBackendFailure(const char *tag,
                           const std::string &mode,
                           int native,
                           const std::string &data = "1") {
    nixlAgent agent((std::string("invalid_") + tag).c_str(), nixlAgentConfig(false, false));
    const auto params = baseParams(agent, basePort, mode, native, data);
    nixlBackendH *be = nullptr;
    const auto status = agent.createBackend("GPUNETIO", params, be);
    std::printf(
        "INVALID %s createBackend=%d expected=%d\n", tag, (int)status, (int)NIXL_ERR_BACKEND);
    check(status == NIXL_ERR_BACKEND, "invalid backend params must return NIXL_ERR_BACKEND");
    check(be == nullptr, "failed createBackend must leave handle null");
}

void
registerBuf(nixlAgent &ag, nixlBackendH *be, void *p, nixl_reg_dlist_t &regs) {
    regs = nixl_reg_dlist_t(DRAM_SEG);
    regs.addDesc(nixlBlobDesc(reinterpret_cast<uintptr_t>(p), kBuf, 0, ""));
    nixl_opt_args_t args;
    args.backends.push_back(be);
    check(ag.registerMem(regs, &args) == NIXL_SUCCESS, "registerMem");
}

double
destroyMs(Agent &a) {
    auto t0 = std::chrono::steady_clock::now();
    a.agent.reset();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

__global__ void
getOnce(nixlMemViewH local, nixlMemViewH remote, int *result, unsigned channel) {
    nixl::gpu::xferStatusH status{};
    auto rc = nixl::gpu::get<nixl::gpu::level_t::THREAD>(
        {local, 0, 0}, {remote, 0, 0}, kBuf, channel, 0, &status);
    const unsigned long long start = clock64();
    while (rc == NIXL_IN_PROG && clock64() - start < 10000000000ULL) {
        rc = nixl::gpu::getXferStatus<nixl::gpu::level_t::THREAD>(status);
    }
    *result = static_cast<int>(rc);
}

void
verifyDeviceGet(void *remoteBytes, int native = 1, unsigned channel = 0) {
    Agent reader = makeAgent("gpuReader", 33116, "device_only", native);
    Agent owner = makeAgent("gpuOwner", 33117, "device_only", native);
    void *destination = nullptr;
    int *result = nullptr;
    check(cudaMalloc(&destination, kBuf) == cudaSuccess, "allocate GET destination");
    check(cudaMallocManaged(&result, sizeof(int)) == cudaSuccess, "allocate GET status");
    check(cudaMemset(destination, 0, kBuf) == cudaSuccess, "clear GET destination");
    std::memset(remoteBytes, 0x71, kBuf);
    nixl_opt_args_t rh, oh;
    rh.backends.push_back(reader.be);
    oh.backends.push_back(owner.be);
    nixl_reg_dlist_t rr(VRAM_SEG), ro(DRAM_SEG);
    rr.addDesc({reinterpret_cast<uintptr_t>(destination), kBuf, uint64_t(std::stoi(gpu)), ""});
    ro.addDesc({reinterpret_cast<uintptr_t>(remoteBytes), kBuf, 0, ""});
    check(reader.agent->registerMem(rr, &rh) == NIXL_SUCCESS, "register GET destination");
    check(owner.agent->registerMem(ro, &oh) == NIXL_SUCCESS, "register GET source");
    nixl_blob_t metadata;
    std::string peer;
    check(owner.agent->getLocalMD(metadata) == NIXL_SUCCESS, "GET owner metadata");
    check(reader.agent->loadRemoteMD(metadata, peer) == NIXL_SUCCESS, "GET connection");
    nixl_local_dlist_t local(VRAM_SEG);
    nixl_remote_dlist_t remote(DRAM_SEG);
    local.addDesc({reinterpret_cast<uintptr_t>(destination), kBuf, uint64_t(std::stoi(gpu))});
    remote.addDesc({reinterpret_cast<uintptr_t>(remoteBytes), kBuf, 0, peer});
    nixlMemViewH lv = nullptr, rv = nullptr;
    check(reader.agent->prepMemView(local, lv, &rh) == NIXL_SUCCESS, "local GET view");
    check(reader.agent->prepMemView(remote, rv, &rh) == NIXL_SUCCESS, "remote GET view");
    *result = NIXL_IN_PROG;
    getOnce<<<1, 1>>>(lv, rv, result, channel);
    check(cudaGetLastError() == cudaSuccess, "launch device GET");
    check(cudaDeviceSynchronize() == cudaSuccess, "synchronize device GET");
    check(*result == NIXL_SUCCESS, "device GET completion");
    std::vector<unsigned char> bytes(kBuf);
    check(cudaMemcpy(bytes.data(), destination, kBuf, cudaMemcpyDeviceToHost) == cudaSuccess,
          "copy device GET result");
    check(std::memcmp(bytes.data(), remoteBytes, kBuf) == 0, "device GET bytes");
    reader.agent->releaseMemView(rv);
    reader.agent->releaseMemView(lv);
    check(reader.agent->deregisterMem(rr, &rh) == NIXL_SUCCESS, "deregister GET destination");
    check(owner.agent->deregisterMem(ro, &oh) == NIXL_SUCCESS, "deregister GET source");
    check(cudaFree(result) == cudaSuccess, "free GET status");
    check(cudaFree(destination) == cudaSuccess, "free GET destination");
    std::printf(
        "DEVICE_ONLY_GET_BYTES_PASS native_qps=%d channel=%u bytes=%zu\n", native, channel, kBuf);
}

} // namespace

int
main(int argc, char **argv) {
    if (argc < 4 || argc > 6) {
        std::fprintf(stderr, "usage: %s NIC OOB_INTERFACE GID_INDEX [GPU] [BASE_PORT]\n", argv[0]);
        return 2;
    }
    nic = argv[1];
    iface = argv[2];
    gid = argv[3];
    if (argc > 4) {
        gpu = argv[4];
    }
    if (argc > 5) {
        basePort = std::stoi(argv[5]);
    }
    check(cudaSetDevice(std::stoi(gpu)) == cudaSuccess, "select allocated CUDA ordinal");
    // Invalid constructor parameters fail cleanly at createBackend.
    expectCreateBackendFailure("unknown_progress_mode", "invalid", 1);
    expectCreateBackendFailure("device_only_native_qps_0", "device_only", 0);
    expectCreateBackendFailure("device_only_data_qps_2", "device_only", 1, "2");
    // Alternating destruction orders exercise registry participation in a mixed process.
    for (int i = 0; i < 3; ++i) {
        Agent d = makeAgent("cycleD", 33110, "device_only");
        Agent h = makeAgent("cycleH", 33111, "", 0);
        if (i % 2) {
            destroyMs(h);
            destroyMs(d);
        } else {
            destroyMs(d);
            destroyMs(h);
        }
    }

    std::vector<void *> bufs;
    for (int i = 0; i < 8; ++i) {
        void *p = nullptr;
        check(posix_memalign(&p, 4096, kBuf) == 0, "malloc");
        memset(p, 0x5a, kBuf);
        bufs.push_back(p);
    }

    // 1. Host with native_qp_count=1 uses the v2 four-word header and device_only uses v3;
    //    mixed modes fail at connection with INVALID_PARAM in both directions.
    {
        Agent d = makeAgent("D1", 33110, "device_only");
        Agent h = makeAgent("H1", 33111, "host");
        nixl_blob_t md_d, md_h;
        check(d.agent->getLocalMD(md_d) == NIXL_SUCCESS, "getLocalMD d");
        check(h.agent->getLocalMD(md_h) == NIXL_SUCCESS, "getLocalMD h");
        std::string name;
        const auto s1 = d.agent->loadRemoteMD(md_h, name);
        const auto s2 = h.agent->loadRemoteMD(md_d, name);
        std::printf("MIXED host_native_qps=1 device_only_native_qps=1 device_only->host=%d "
                    "host->device_only=%d\n",
                    (int)s1,
                    (int)s2);
        check(s1 == NIXL_ERR_INVALID_PARAM, "device_only must reject host peer");
        check(s2 == NIXL_ERR_INVALID_PARAM, "host must reject device_only peer");
        const double dd = destroyMs(d), dh = destroyMs(h);
        std::printf("mixed_destroy_ms d=%.1f h=%.1f\n", dd, dh);
    }

    // 2. Two device_only agents connect over v3; host APIs return NOT_SUPPORTED.
    //    createXferReq covers the prepXfer guard. postXfer/checkXfer/releaseReqH have
    //    the same guard in the backend, and the public API needs a request handle that
    //    createXferReq cannot produce in device_only mode.
    {
        Agent a = makeAgent("D2", 33112, "device_only");
        Agent b = makeAgent("D3", 33113, "device_only");
        nixl_reg_dlist_t ra(DRAM_SEG), rb(DRAM_SEG);
        registerBuf(*a.agent, a.be, bufs[0], ra);
        registerBuf(*b.agent, b.be, bufs[1], rb);
        nixl_blob_t md_a, md_b;
        check(a.agent->getLocalMD(md_a) == NIXL_SUCCESS, "getLocalMD a");
        check(b.agent->getLocalMD(md_b) == NIXL_SUCCESS, "getLocalMD b");
        std::string name;
        check(a.agent->loadRemoteMD(md_b, name) == NIXL_SUCCESS && name == "D3",
              "device_only pair connect a->b");
        check(b.agent->loadRemoteMD(md_a, name) == NIXL_SUCCESS && name == "D2",
              "device_only pair connect b->a");

        nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
        local.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(bufs[0]), kBuf, 0));
        remote.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(bufs[1]), kBuf, 0));
        nixl_opt_args_t args;
        args.backends.push_back(a.be);
        nixlXferReqH *req = nullptr;
        const auto prep = a.agent->createXferReq(NIXL_READ, local, remote, "D3", req, &args);
        std::printf("DO prepXfer/createXferReq status=%d\n", (int)prep);
        check(prep == NIXL_ERR_NOT_SUPPORTED, "createXferReq must be NOT_SUPPORTED");
        const auto notif = a.agent->genNotif("D3", "x", &args);
        std::printf("DO genNotif status=%d\n", (int)notif);
        check(notif == NIXL_ERR_NOT_SUPPORTED, "genNotif must be NOT_SUPPORTED");
        nixl_opt_args_t ga;
        ga.backends.push_back(a.be);
        nixl_notifs_t notifs;
        const auto gn = a.agent->getNotifs(notifs, &ga);
        std::printf("DO getNotifs status=%d\n", (int)gn);
        check(gn == NIXL_ERR_NOT_SUPPORTED, "getNotifs must be NOT_SUPPORTED");
        const double da = destroyMs(a), db = destroyMs(b);
        std::printf("DO pair destroy_ms a=%.1f b=%.1f\n", da, db);
        check(da < 5000 && db < 5000, "device_only destruction too slow");
    }

    // 2a. device_only peers with native_qp_count=2 connect and expose both v3 QPs.
    {
        Agent a = makeAgent("D4", 33112, "device_only", 2);
        Agent b = makeAgent("D5", 33113, "device_only", 2);
        nixl_blob_t md_a, md_b;
        check(a.agent->getLocalMD(md_a) == NIXL_SUCCESS, "getLocalMD d4");
        check(b.agent->getLocalMD(md_b) == NIXL_SUCCESS, "getLocalMD d5");
        std::string name;
        const auto s1 = a.agent->loadRemoteMD(md_b, name);
        check(s1 == NIXL_SUCCESS && name == "D5", "device_only native2 pair connect a->b");
        const auto s2 = b.agent->loadRemoteMD(md_a, name);
        check(s2 == NIXL_SUCCESS && name == "D4", "device_only native2 pair connect b->a");
        std::printf("DO_NATIVE2_CONNECT native_qps=2 a->b=%d b->a=%d\n", (int)s1, (int)s2);
        const double da = destroyMs(a), db = destroyMs(b);
        std::printf("DO_NATIVE2 destroy_ms a=%.1f b=%.1f\n", da, db);
        check(da < 5000 && db < 5000, "device_only native2 destruction too slow");
    }

    // 2b. device_only peers with different native_qp_count reject in both directions.
    {
        Agent a = makeAgent("D6", 33114, "device_only", 2);
        Agent b = makeAgent("D7", 33115, "device_only", 1);
        nixl_blob_t md_a, md_b;
        check(a.agent->getLocalMD(md_a) == NIXL_SUCCESS, "getLocalMD d6");
        check(b.agent->getLocalMD(md_b) == NIXL_SUCCESS, "getLocalMD d7");
        std::string name;
        const auto s1 = a.agent->loadRemoteMD(md_b, name);
        const auto s2 = b.agent->loadRemoteMD(md_a, name);
        std::printf("DO_NATIVE_MISMATCH local=2_vs_1 a->b=%d b->a=%d\n", (int)s1, (int)s2);
        check(s1 == NIXL_ERR_INVALID_PARAM, "device_only native mismatch reject a->b");
        check(s2 == NIXL_ERR_INVALID_PARAM, "device_only native mismatch reject b->a");
    }

    // 3. Host pair with native_qp_count=0 keeps the raw-QPN protocol, host READ works.
    {
        Agent a = makeAgent("H2", 33114, "", 0);
        Agent b = makeAgent("H3", 33115, "", 0);
        memset(bufs[2], 0x00, kBuf);
        memset(bufs[3], 0x33, kBuf);
        nixl_reg_dlist_t ra(DRAM_SEG), rb(DRAM_SEG);
        registerBuf(*a.agent, a.be, bufs[2], ra);
        registerBuf(*b.agent, b.be, bufs[3], rb);
        nixl_blob_t md_a, md_b;
        check(a.agent->getLocalMD(md_a) == NIXL_SUCCESS, "getLocalMD ha");
        check(b.agent->getLocalMD(md_b) == NIXL_SUCCESS, "getLocalMD hb");
        std::string name;
        check(a.agent->loadRemoteMD(md_b, name) == NIXL_SUCCESS && name == "H3",
              "host pair connect a->b");
        check(b.agent->loadRemoteMD(md_a, name) == NIXL_SUCCESS && name == "H2",
              "host pair connect b->a");
        nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
        local.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(bufs[2]), kBuf, 0));
        remote.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(bufs[3]), kBuf, 0));
        nixl_opt_args_t args;
        args.backends.push_back(a.be);
        nixlXferReqH *req = nullptr;
        const auto prep = a.agent->createXferReq(NIXL_READ, local, remote, "H3", req, &args);
        std::printf("HOST createXferReq status=%d\n", (int)prep);
        check(prep == NIXL_SUCCESS, "host createXferReq");
        const auto post = a.agent->postXferReq(req);
        std::printf("HOST postXferReq status=%d\n", (int)post);
        nixl_status_t st = post;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (st == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
            st = a.agent->getXferStatus(req);
            std::this_thread::yield();
        }
        std::printf("HOST getXferStatus status=%d\n", (int)st);
        check(st == NIXL_SUCCESS, "host READ completion");
        bool same = true;
        for (size_t i = 0; i < kBuf; ++i) {
            if (static_cast<unsigned char *>(bufs[2])[i] != 0x33) {
                same = false;
            }
        }
        check(same, "host READ bytes");
        check(a.agent->releaseXferReq(req) == NIXL_SUCCESS, "releaseXferReq");
        const double da = destroyMs(a), db = destroyMs(b);
        std::printf("HOST pair destroy_ms a=%.1f b=%.1f\n", da, db);
    }
    // Raw-QPN host peers (native_qp_count=0) reject device-only engines in both directions.
    {
        Agent d = makeAgent("legacyD", 33110, "device_only");
        Agent h = makeAgent("legacyH", 33111, "", 0);
        nixl_blob_t dm, hm;
        check(d.agent->getLocalMD(dm) == NIXL_SUCCESS, "legacy D metadata");
        check(h.agent->getLocalMD(hm) == NIXL_SUCCESS, "legacy H metadata");
        std::string name;
        check(d.agent->loadRemoteMD(hm, name) == NIXL_ERR_INVALID_PARAM, "legacy host rejected");
        check(h.agent->loadRemoteMD(dm, name) == NIXL_ERR_INVALID_PARAM, "legacy device rejected");
    }
    verifyDeviceGet(bufs[4]);
    verifyDeviceGet(bufs[5], 2, 1);
    for (void *p : bufs) {
        std::free(p);
    }
    std::printf("UNION_TEST_PASS\n");
    return 0;
}
