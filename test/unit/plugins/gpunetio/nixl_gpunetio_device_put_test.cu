/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cuda_runtime.h>
#include <gpu/nixl_device.cuh>
#include <nixl.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <new>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
constexpr size_t payload = 64, guard = 64, bytes = guard + 128 * payload + guard;
// DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE is 1 GiB; a larger PUT spans multiple WQEs.
constexpr size_t bf_max_transfer = size_t{1} << 30;

[[noreturn]] void
fail(const std::string &message) {
    // Keep possibly active registrations alive through process teardown on failure.
    std::cerr << "FAIL " << message << '\n' << std::flush;
    std::_Exit(EXIT_FAILURE);
}

void
check(cudaError_t rc, const char *what) {
    if (rc != cudaSuccess) {
        fail(std::string(what) + ": " + cudaGetErrorString(rc));
    }
}

void
check(nixl_status_t rc, const char *what) {
    if (rc != NIXL_SUCCESS) {
        fail(std::string(what) + ": " + std::to_string(rc));
    }
}

__host__ __device__ uint8_t
value(unsigned group, unsigned index, unsigned seed) {
    return uint8_t((group * 7 + index * 13 + seed) % 251);
}

template<nixl::gpu::level_t level>
__global__ void
transfer(nixlMemViewH local,
         nixlMemViewH remote,
         uint8_t *source,
         unsigned seed,
         int *error,
         bool blueflame) {
    using namespace nixl::gpu;
    const unsigned group = level == level_t::THREAD ?
        threadIdx.x :
        (level == level_t::WARP ? blockIdx.x * 4 + threadIdx.x / 32 : blockIdx.x);
    const unsigned member =
        level == level_t::THREAD ? 0 : (level == level_t::WARP ? threadIdx.x % 32 : threadIdx.x);
    const unsigned width =
        level == level_t::THREAD ? 1 : (level == level_t::WARP ? 32 : blockDim.x);
    const size_t offset = guard + group * payload;
    xferStatusH thread_status{};
    xferStatusH *status = &thread_status;
    alignas(16) __shared__ unsigned char storage[4 * sizeof(xferStatusH)];
    if constexpr (level != level_t::THREAD) {
        status = reinterpret_cast<xferStatusH *>(storage) +
            (level == level_t::WARP ? threadIdx.x / 32 : 0);
        if (!member) {
            new (status) xferStatusH{};
        }
        if constexpr (level == level_t::WARP) {
            __syncwarp();
        } else {
            __syncthreads();
        }
    }
    // PUT must publish stores from every participating producer.
    for (unsigned i = member; i < payload; i += width) {
        source[offset + i] = value(group, i, seed);
    }
    const unsigned channel = blueflame ? 0 : group % 2;
    const uint64_t flags = blueflame ? 0 : nixl::gpu::flags::defer;
    auto rc =
        put<level>({local, 0, offset}, {remote, 0, offset}, payload / 2, channel, flags, nullptr);
    if (rc != NIXL_IN_PROG) {
        atomicExch(error, 1);
        return;
    }
    rc = put<level>({local, 0, offset + payload / 2},
                    {remote, 0, offset + payload / 2},
                    payload / 2,
                    channel,
                    0,
                    status);
    if (rc != NIXL_IN_PROG) {
        atomicExch(error, 2);
        return;
    }
    for (unsigned attempt = 0; attempt < 1000000 && rc == NIXL_IN_PROG; ++attempt) {
        rc = getXferStatus<level>(*status);
    }
    if (rc != NIXL_SUCCESS) {
        atomicExch(error, 3);
        return;
    }
    // Successful completion permits immediate source reuse, including the statusless prefix.
    for (unsigned i = member; i < payload; i += width) {
        source[offset + i] = 0xff;
    }
    __threadfence_system();
}

// A backend of another ABI allocates at least gpunetio_device_view_min_size bytes per view,
// the size of an ABI 3 or 4 view. Under Compute Sanitizer, an allocation of exactly that size
// also checks that the rejection reads nothing past it.
__global__ void
abiRejections(void *old_view, int *error) {
    using namespace nixl::gpu;
    using namespace nixl::gpu::impl::gpunetio;
    GpunetioDeviceLane lane{};
    GpunetioViewElem element{};
    element.base = reinterpret_cast<uint64_t>(old_view);
    element.length = 64;
    element.valid = 1;
    GpunetioDeviceView current{};
    current.abi_version = gpunetio_device_view_abi_version;
    current.context_cookie = 1;
    current.channels = &lane;
    current.channel_count = 1;
    current.elems = &element;
    current.count = 1;
    current.role = gpunetio_device_view_role_local;
    element.peer_slot = gpunetio_local_peer_slot;
    if (submit<operation::put, level_t::THREAD>(
            {&current, 0, 0}, {old_view, 0, 0}, 64, 0, 0, nullptr) != NIXL_ERR_INVALID_PARAM) {
        atomicExch(error, 23);
    }
    current.role = gpunetio_device_view_role_remote;
    element.peer_slot = gpunetio_remote_peer_slot;
    if (submit<operation::put, level_t::THREAD>(
            {old_view, 0, 0}, {&current, 0, 0}, 64, 0, 0, nullptr) != NIXL_ERR_INVALID_PARAM) {
        atomicExch(error, 24);
    }
}

void
checkAbiRejections(int *device_error) {
    using nixl::gpu::impl::gpunetio::gpunetio_device_view_min_size;
    void *old_view = nullptr;
    check(cudaMalloc(&old_view, gpunetio_device_view_min_size), "allocate old view");
    for (uint32_t version : {uint32_t{3}, uint32_t{4}, uint32_t{6}}) {
        check(cudaMemset(old_view, 0, gpunetio_device_view_min_size), "clear old view");
        check(cudaMemcpy(old_view, &version, sizeof(version), cudaMemcpyHostToDevice),
              "write old view ABI");
        check(cudaMemset(device_error, 0, sizeof(int)), "reset ABI result");
        abiRejections<<<1, 1>>>(old_view, device_error);
        check(cudaGetLastError(), "launch ABI rejection");
        check(cudaDeviceSynchronize(), "complete ABI rejection");
        int error = 0;
        check(cudaMemcpy(&error, device_error, sizeof(error), cudaMemcpyDeviceToHost),
              "read ABI rejection result");
        if (error) {
            fail("ABI " + std::to_string(version) + " rejection device status " +
                 std::to_string(error));
        }
    }
    check(cudaFree(old_view), "free old view");
}

// Deferred and multi-chunk shapes must fail before reserving a WQE; the lane stays usable.
__global__ void
bfRejections(nixlMemViewH local, nixlMemViewH remote, int *error) {
    using namespace nixl::gpu;
    auto rc = put<level_t::THREAD>({local, 0, 0}, {remote, 0, 0}, 64, 0, flags::defer, nullptr);
    if (rc != NIXL_ERR_NOT_SUPPORTED) {
        atomicExch(error, 20);
        return;
    }
    rc = put<level_t::THREAD>(
        {local, 0, 0}, {remote, 0, 0}, bf_max_transfer + 64, 0, 0, nullptr);
    if (rc != NIXL_ERR_NOT_SUPPORTED) {
        atomicExch(error, 21);
        return;
    }
    if (get<level_t::THREAD>({local, 0, 0}, {remote, 0, 0}, 64, 0, 0, nullptr) !=
        NIXL_ERR_NOT_SUPPORTED) {
        atomicExch(error, 22);
    }
}

template<nixl::gpu::level_t level>
void
launch(nixlMemViewH local,
       nixlMemViewH remote,
       uint8_t *source,
       unsigned seed,
       int *error,
       cudaStream_t stream,
       bool blueflame) {
    transfer<level><<<level == nixl::gpu::level_t::THREAD ? 1 : 2, 128, 0, stream>>>(
        local, remote, source, seed, error, blueflame);
}
} // namespace

int
main(int argc, char **argv) {
    if (argc == 2 && std::string(argv[1]) == "--abi-only") {
        int *device_error = nullptr;
        check(cudaMalloc(&device_error, sizeof(int)), "allocate ABI result");
        checkAbiRejections(device_error);
        check(cudaFree(device_error), "free ABI result");
        std::cout << "PASS ABI rejection\n";
        return 0;
    }
    if (argc != 8 && argc != 9) {
        std::cerr << "usage: " << argv[0]
                  << " <rdma-device> <oob-interface> <gid-index> <base-port>"
                     " <target-gpu> <DRAM|VRAM> <source-gpu> [bf]\n"
                     "       "
                  << argv[0] << " --abi-only\n";
        return 2;
    }
    try {
        const int port = std::stoi(argv[4]), target_gpu = std::stoi(argv[5]);
        const int source_gpu = std::stoi(argv[7]);
        const std::string memory = argv[6];
        const bool blueflame = argc == 9 && std::string(argv[8]) == "bf";
        if (port < 1 || port >= 65535 || target_gpu < 0 || source_gpu < 0 ||
            (memory != "DRAM" && memory != "VRAM") || (argc == 9 && !blueflame)) {
            fail("invalid arguments");
        }
        const bool host_target = memory == "DRAM";
        const auto target_type = host_target ? DRAM_SEG : VRAM_SEG;
        // A rejection check needs a registered range larger than one 1 GiB WQE.
        const size_t allocation = blueflame ? bf_max_transfer + 64 : bytes;
        uint8_t *target = nullptr, *source = nullptr;
        int *device_error = nullptr;
        check(cudaSetDevice(target_gpu), "select target GPU");
        if (host_target) {
            check(cudaHostAlloc(&target, allocation, cudaHostAllocDefault), "allocate target");
        } else {
            check(cudaMalloc(&target, allocation), "allocate target");
        }
        check(cudaSetDevice(source_gpu), "select source GPU");
        check(cudaMalloc(&source, allocation), "allocate source");
        check(cudaMalloc(&device_error, sizeof(int)), "allocate result");

        checkAbiRejections(device_error);

        // Load PUT kernels before starting the resident backend progress kernel.
        cudaFuncAttributes attributes{};
        if (blueflame) {
            check(cudaFuncGetAttributes(&attributes, bfRejections), "load rejection kernel");
        }
        check(cudaFuncGetAttributes(&attributes, transfer<nixl::gpu::level_t::THREAD>),
              "load THREAD kernel");
        check(cudaFuncGetAttributes(&attributes, transfer<nixl::gpu::level_t::WARP>),
              "load WARP kernel");
        check(cudaFuncGetAttributes(&attributes, transfer<nixl::gpu::level_t::BLOCK>),
              "load BLOCK kernel");

        {
            nixlAgentConfig config;
            config.useProgThread = true;
            config.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
            const auto suffix = std::to_string(getpid());
            nixlAgent owner("put-owner-" + suffix, config), writer("put-writer-" + suffix, config);
            auto params = [&](int gpu, int endpoint) {
                nixl_b_params_t result{{"native_qp_count", blueflame ? "1" : "2"},
                                       {"gpu_devices", std::to_string(gpu)},
                                       {"network_devices", argv[1]},
                                       {"oob_interface", argv[2]},
                                       {"gid_index", argv[3]},
                                       {"oob_port", std::to_string(endpoint)}};
                if (blueflame) {
                    result["doorbell_mode"] = "sm_bf";
                }
                return result;
            };
            if (blueflame) {
                // Reject unsupported host configurations instead of silently falling back.
                nixlAgent probe("put-probe-" + std::to_string(getpid()), config);
                nixlBackendH *rejected = nullptr;
                auto two_qps = params(target_gpu, port + 2);
                two_qps["native_qp_count"] = "2";
                if (probe.createBackend("GPUNETIO", two_qps, rejected) == NIXL_SUCCESS) {
                    fail("native_qp_count=2 accepted doorbell_mode=sm_bf");
                }
                auto unknown = params(target_gpu, port + 3);
                unknown["doorbell_mode"] = "bogus";
                if (probe.createBackend("GPUNETIO", unknown, rejected) == NIXL_SUCCESS) {
                    fail("unknown doorbell_mode accepted");
                }
            }
            nixlBackendH *owner_backend = nullptr, *writer_backend = nullptr;
            auto owner_params = params(target_gpu, port),
                 writer_params = params(source_gpu, port + 1);
            check(cudaSetDevice(target_gpu), "select target backend GPU");
            check(owner.createBackend("GPUNETIO", owner_params, owner_backend),
                  "create target backend");
            check(cudaSetDevice(source_gpu), "select source backend GPU");
            check(writer.createBackend("GPUNETIO", writer_params, writer_backend),
                  "create source backend");
            nixl_opt_args_t owner_hint, writer_hint;
            owner_hint.backends.push_back(owner_backend);
            writer_hint.backends.push_back(writer_backend);
            nixl_reg_dlist_t owner_reg(target_type), writer_reg(VRAM_SEG);
            owner_reg.addDesc(
                {reinterpret_cast<uintptr_t>(target), allocation, uint64_t(target_gpu), {}});
            writer_reg.addDesc(
                {reinterpret_cast<uintptr_t>(source), allocation, uint64_t(source_gpu), {}});
            check(cudaSetDevice(target_gpu), "select target registration GPU");
            check(owner.registerMem(owner_reg, &owner_hint), "register target");
            check(cudaSetDevice(source_gpu), "select source registration GPU");
            check(writer.registerMem(writer_reg, &writer_hint), "register source");
            nixl_blob_t metadata;
            std::string peer;
            check(owner.getLocalMD(metadata), "export target metadata");
            check(writer.loadRemoteMD(metadata, peer), "load target metadata");
            check(writer.makeConnection(peer, &writer_hint), "connect");
            nixl_local_dlist_t local(VRAM_SEG);
            local.addDesc({reinterpret_cast<uintptr_t>(source), allocation, uint64_t(source_gpu)});
            nixl_remote_dlist_t remote(target_type);
            remote.addDesc(
                {reinterpret_cast<uintptr_t>(target), allocation, uint64_t(target_gpu), peer});
            nixlMemViewH local_view = nullptr, remote_view = nullptr;
            check(writer.prepMemView(local, local_view, &writer_hint), "prepare source view");
            check(writer.prepMemView(remote, remote_view, &writer_hint), "prepare target view");

            cudaStream_t stream;
            check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
            if (blueflame) {
                int error = 0;
                check(cudaMemsetAsync(device_error, 0, sizeof(int), stream), "reset BF result");
                bfRejections<<<1, 1, 0, stream>>>(local_view, remote_view, device_error);
                check(cudaGetLastError(), "launch BF rejection");
                check(cudaStreamSynchronize(stream), "complete BF rejection");
                check(cudaMemcpy(&error, device_error, sizeof(error), cudaMemcpyDeviceToHost),
                      "read BF rejection result");
                if (error) {
                    fail("BF rejection device status " + std::to_string(error));
                }
            }
            using launch_fn = void (*)(
                nixlMemViewH, nixlMemViewH, uint8_t *, unsigned, int *, cudaStream_t, bool);

            struct testCase {
                const char *name;
                unsigned groups;
                unsigned seed;
                launch_fn run;
            };

            const std::array cases = {
                testCase{"THREAD", 128, 11, launch<nixl::gpu::level_t::THREAD>},
                testCase{"WARP", 8, 29, launch<nixl::gpu::level_t::WARP>},
                testCase{"BLOCK", 2, 53, launch<nixl::gpu::level_t::BLOCK>}};
            std::vector<uint8_t> expected(bytes), poison(bytes), source_poison(bytes),
                received(bytes);
            for (const auto &test : cases) {
                std::fill(expected.begin(), expected.end(), 0xc3);
                poison = expected;
                std::fill(source_poison.begin(), source_poison.end(), 0xd7);
                for (unsigned group = 0; group < test.groups; ++group) {
                    for (unsigned i = 0; i < payload; ++i) {
                        const auto offset = guard + group * payload + i;
                        expected[offset] = value(group, i, test.seed);
                        poison[offset] = expected[offset] ^ 0xff;
                        source_poison[offset] = poison[offset];
                    }
                }
                cudaGraph_t graph;
                cudaGraphExec_t executable;
                check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin capture");
                test.run(
                    local_view, remote_view, source, test.seed, device_error, stream, blueflame);
                check(cudaGetLastError(), "capture PUT");
                check(cudaStreamEndCapture(stream, &graph), "end capture");
                check(cudaGraphInstantiate(&executable, graph, 0), "instantiate graph");
                for (unsigned replay = 0; replay < 4; ++replay) {
                    check(cudaSetDevice(target_gpu), "select target for initialization");
                    if (host_target) {
                        std::copy(poison.begin(), poison.end(), target);
                    } else {
                        check(cudaMemcpy(target, poison.data(), bytes, cudaMemcpyHostToDevice),
                              "poison target");
                        check(cudaStreamSynchronize(nullptr), "complete target initialization");
                    }
                    check(cudaSetDevice(source_gpu), "select source for PUT");
                    check(cudaMemcpyAsync(
                              source, source_poison.data(), bytes, cudaMemcpyHostToDevice, stream),
                          "poison source");
                    check(cudaMemsetAsync(device_error, 0, sizeof(int), stream), "reset result");
                    if (!replay) {
                        test.run(local_view,
                                 remote_view,
                                 source,
                                 test.seed,
                                 device_error,
                                 stream,
                                 blueflame);
                    } else {
                        check(cudaGraphLaunch(executable, stream), "replay PUT graph");
                    }
                    check(cudaGetLastError(), "launch PUT");
                    check(cudaStreamSynchronize(stream), "complete PUT");
                    int error = 0;
                    check(cudaMemcpy(&error, device_error, sizeof(error), cudaMemcpyDeviceToHost),
                          "read result");
                    if (error) {
                        fail(std::string(test.name) + " device status " + std::to_string(error));
                    }
                    check(cudaSetDevice(target_gpu), "select target for verification");
                    if (host_target) {
                        std::copy(target, target + bytes, received.begin());
                    } else {
                        check(cudaMemcpy(received.data(), target, bytes, cudaMemcpyDeviceToHost),
                              "read target");
                    }
                    if (received != expected) {
                        fail(std::string(test.name) + " payload/guard mismatch");
                    }
                    check(cudaSetDevice(source_gpu), "restore source GPU");
                }
                check(cudaGraphExecDestroy(executable), "destroy executable");
                check(cudaGraphDestroy(graph), "destroy graph");
                std::cout << "PASS " << test.name << " PUT and Graph; target=" << memory << '\n';
            }
            check(cudaStreamDestroy(stream), "destroy stream");
            writer.releaseMemView(remote_view);
            writer.releaseMemView(local_view);
            check(writer.deregisterMem(writer_reg, &writer_hint), "deregister source");
            check(cudaSetDevice(target_gpu), "select target for cleanup");
            check(owner.deregisterMem(owner_reg, &owner_hint), "deregister target");
        } // Stop both backends before CUDA allocation teardown waits for the device.
        check(cudaSetDevice(source_gpu), "select source for cleanup");
        check(cudaFree(device_error), "free result");
        check(cudaFree(source), "free source");
        check(cudaSetDevice(target_gpu), "select target for cleanup");
        if (host_target) {
            check(cudaFreeHost(target), "free target");
        } else {
            check(cudaFree(target), "free target");
        }
        return 0;
    }
    catch (const std::exception &e) {
        fail(e.what());
    }
}
