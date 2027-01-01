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
#include <cstring>
#include <cstdio>
#include <iostream>
#include <memory>
#include <new>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

constexpr size_t guard = 64;
constexpr size_t scalarSlot = 256;
constexpr size_t scalarSlots = 64;
constexpr size_t scalarArea = scalarSlot * scalarSlots;
constexpr size_t batchSlot = 128;
constexpr size_t batchSlots = 4096;
constexpr size_t batchArea = batchSlot * batchSlots;
constexpr size_t scalarBase = guard;
constexpr size_t batchBase = scalarBase + scalarArea + guard;
constexpr size_t totalSize = batchBase + batchArea + guard;
constexpr uint8_t poison = 0xa5;

[[noreturn]] void
fail(const std::string &message) {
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

__device__ inline nixl_status_t
waitWarp(nixl::gpu::xferStatusH &status) {
    using namespace nixl::gpu;
    nixl_status_t rc = NIXL_IN_PROG;
    for (int i = 0; i < 1000000 && rc == NIXL_IN_PROG; ++i) {
        rc = getXferStatus<level_t::WARP>(status);
    }
    return rc;
}

__device__ inline nixl_status_t
waitThread(nixl::gpu::xferStatusH &status) {
    using namespace nixl::gpu;
    nixl_status_t rc = NIXL_IN_PROG;
    for (int i = 0; i < 1000000 && rc == NIXL_IN_PROG; ++i) {
        rc = getXferStatus<level_t::THREAD>(status);
    }
    return rc;
}

__device__ void
record(int *error, uint32_t lane, int code) {
    if (lane == 0) {
        atomicExch(error, code > 0 ? code : -code);
    }
}

__global__ void
scalarKernel(nixlMemViewH local,
             nixlMemViewH remote,
             nixlMemViewH remote2,
             size_t remote_size,
             int *error) {
    using namespace nixl::gpu;
    const uint32_t full = 0xffffffffu;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t rank = __popc(full & ((1u << lane) - 1u));
    __shared__ xferStatusH status;
    memViewElem le{local, 0, 0};
    auto reset = [&]() {
        if (lane == 0) {
            new (&status) xferStatusH{};
        }
        __syncwarp();
    };
    auto dstAt = [&](size_t offset) { return memViewElem{remote, 0, offset}; };

    // One contiguous 4-byte scalar per lane: 5 merged inline WQEs.
    reset();
    const uint32_t slot0 = scalarBase;
    nixl_status_t rc =
        putScalar<uint32_t>(0x11000000u + lane, dstAt(slot0 + lane * 4), full, 0, 0, &status);
    if (rc != NIXL_IN_PROG) {
        record(error, lane, 101);
        return;
    }
    if (waitWarp(status) != NIXL_SUCCESS) {
        record(error, lane, 102);
        return;
    }

    // Contiguous 8-byte scalars: 11 merged inline WQEs.
    reset();
    const size_t slot1 = slot0 + scalarSlot;
    rc = putScalar<uint64_t>(
        0x0102030405060708ull + uint64_t(lane), dstAt(slot1 + lane * 8), full, 0, 0, &status);
    if (rc != NIXL_IN_PROG || waitWarp(status) != NIXL_SUCCESS) {
        record(error, lane, 103);
        return;
    }

    // Partial active masks still pack active lanes by rank.
    reset();
    const size_t slot2 = slot1 + scalarSlot;
    const uint32_t mask3 = 0x7u;
    if (mask3 & (1u << lane)) {
        rc = putScalar<uint32_t>(0x33000000u + rank, dstAt(slot2 + rank * 4), mask3, 0, 0, &status);
    } else {
        rc = putScalar<uint32_t>(0, dstAt(slot2), mask3, 0, 0, &status);
    }
    if (rc != NIXL_IN_PROG || waitWarp(status) != NIXL_SUCCESS) {
        record(error, lane, 104);
        return;
    }

    reset();
    const size_t slot3 = slot2 + scalarSlot;
    const uint32_t mask7 = 0x7fu;
    if (mask7 & (1u << lane)) {
        rc = putScalar<uint64_t>(
            0x7700000000000000ull + rank, dstAt(slot3 + rank * 8), mask7, 0, 0, &status);
    } else {
        rc = putScalar<uint64_t>(0, dstAt(slot3), mask7, 0, 0, &status);
    }
    if (rc != NIXL_IN_PROG || waitWarp(status) != NIXL_SUCCESS) {
        record(error, lane, 105);
        return;
    }

    // Strided destinations are not contiguous: fall back to one inline WQE per lane.
    reset();
    const size_t slot4 = slot3 + scalarSlot;
    rc = putScalar<uint32_t>(0x44000000u + lane, dstAt(slot4 + lane * 8), full, 0, 0, &status);
    if (rc != NIXL_IN_PROG || waitWarp(status) != NIXL_SUCCESS) {
        record(error, lane, 106);
        return;
    }

    // Invalid flags and out-of-range elements mutate nothing.
    reset();
    if (putScalar<uint32_t>(1, dstAt(slot4), full, 0, 2, &status) != NIXL_ERR_INVALID_PARAM ||
        putScalar<uint32_t>(1, dstAt(remote_size - 2), full, 0, 0, &status) !=
            NIXL_ERR_INVALID_PARAM ||
        putScalar<uint32_t>(1, memViewElem{remote, 99, 0}, full, 0, 0, &status) !=
            NIXL_ERR_INVALID_PARAM) {
        record(error, lane, 107);
        return;
    }

    // Different remote view handles cannot share one merged WQE.
    reset();
    const size_t slot5 = slot4 + scalarSlot;
    memViewElem mixed =
        (lane & 1u) ? dstAt(slot5 + lane * 4) : memViewElem{remote2, 0, slot5 + lane * 4};
    if (putScalar<uint32_t>(0x55000000u + lane, mixed, full, 0, 0, &status) !=
        NIXL_ERR_NOT_SUPPORTED) {
        record(error, lane, 108);
        return;
    }

    // An active status cannot be reposted until final, then can be reused.
    reset();
    const size_t slot6 = slot5 + scalarSlot;
    const uint32_t mask1 = 0x1u;
    rc = putScalar<uint32_t>(0x66000000u, dstAt(slot6), mask1, 0, 0, &status);
    if (rc != NIXL_IN_PROG) {
        record(error, lane, 109);
        return;
    }
    if (putScalar<uint32_t>(0x66000001u, dstAt(slot6), mask1, 0, 0, &status) !=
        NIXL_ERR_REPOST_ACTIVE) {
        record(error, lane, 110);
        return;
    }
    if (waitWarp(status) != NIXL_SUCCESS) {
        record(error, lane, 111);
        return;
    }
    if (putScalar<uint32_t>(0x66000002u, dstAt(slot6 + 4), mask1, 0, 0, &status) != NIXL_IN_PROG ||
        waitWarp(status) != NIXL_SUCCESS) {
        record(error, lane, 112);
        return;
    }

    // Enough sequential operations to wrap the SQ ring.
    const size_t wrap_slot = slot6 + scalarSlot;
    for (uint32_t i = 0; i < 2100; ++i) {
        rc = putScalar<uint32_t>(0x70000000u + i, dstAt(wrap_slot), mask1, 0, 0, &status);
        if (rc != NIXL_IN_PROG || waitWarp(status) != NIXL_SUCCESS) {
            record(error, lane, 113);
            return;
        }
    }
}

__global__ void
bfScalarKernel(nixlMemViewH remote, int *error) {
    using namespace nixl::gpu;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t mask7 = 0x7fu;
    const uint32_t rank = __popc(mask7 & ((1u << lane) - 1u));
    __shared__ xferStatusH status[2];
    auto reset = [&](uint32_t i) {
        if (lane == 0) {
            new (&status[i]) xferStatusH{};
        }
        __syncwarp();
    };
    const size_t slot0 = scalarBase + 10 * scalarSlot;
    const size_t slot1 = slot0 + scalarSlot;
    const size_t slot2 = slot1 + scalarSlot;
    const size_t slot3 = slot2 + scalarSlot;

    // Up to 28 bytes of contiguous 4-byte scalars merge into one BF WQE.
    reset(0);
    nixl_status_t rc;
    if (mask7 & (1u << lane)) {
        rc = putScalar<uint32_t>(
            0xb1000000u + rank, memViewElem{remote, 0, slot0 + rank * 4}, mask7, 0, 0, &status[0]);
    } else {
        rc = putScalar<uint32_t>(0, memViewElem{remote, 0, slot0}, mask7, 0, 0, &status[0]);
    }
    if (rc != NIXL_IN_PROG || waitWarp(status[0]) != NIXL_SUCCESS) {
        record(error, lane, 201);
        return;
    }

    // More than one BF WQE is rejected before a reservation.
    reset(1);
    if (putScalar<uint32_t>(1, memViewElem{remote, 0, slot0}, 0xffffffffu, 0, 0, &status[1]) !=
            NIXL_ERR_NOT_SUPPORTED ||
        putScalar<uint32_t>(1, memViewElem{remote, 0, slot0}, mask7, 0, flags::defer, &status[1]) !=
            NIXL_ERR_NOT_SUPPORTED) {
        record(error, lane, 202);
        return;
    }
    if (mask7 & (1u << lane)) {
        if (putScalar<uint32_t>(0xb2000000u + rank,
                                memViewElem{remote, 0, slot1 + lane * 8},
                                mask7,
                                0,
                                0,
                                &status[1]) != NIXL_ERR_NOT_SUPPORTED) {
            record(error, lane, 203);
            return;
        }
    } else {
        if (putScalar<uint32_t>(0, memViewElem{remote, 0, slot1}, mask7, 0, 0, &status[1]) !=
            NIXL_ERR_NOT_SUPPORTED) {
            record(error, lane, 203);
            return;
        }
    }

    // Single-flight BF: a second outstanding scalar PUT is rejected, then works after completion.
    reset(0);
    reset(1);
    rc = putScalar<uint32_t>(0xb3000000u, memViewElem{remote, 0, slot2}, 0x1u, 0, 0, &status[0]);
    if (rc != NIXL_IN_PROG) {
        record(error, lane, 204);
        return;
    }
    if (putScalar<uint32_t>(0xb4000000u, memViewElem{remote, 0, slot3}, 0x1u, 0, 0, &status[1]) !=
        NIXL_ERR_NOT_ALLOWED) {
        record(error, lane, 205);
        return;
    }
    if (waitWarp(status[0]) != NIXL_SUCCESS ||
        putScalar<uint32_t>(0xb4000001u, memViewElem{remote, 0, slot3}, 0x1u, 0, 0, &status[1]) !=
            NIXL_IN_PROG ||
        waitWarp(status[1]) != NIXL_SUCCESS) {
        record(error, lane, 206);
        return;
    }
}

__global__ void
bfBatchKernel(nixlMemViewH local, nixlMemViewH remote, int *error) {
    using namespace nixl::gpu;
    if (threadIdx.x != 0) {
        return;
    }
    const size_t slot = batchBase;
    memViewElem le{local, 0, slot};
    memViewElem re{remote, 0, slot};
    xferStatusH status{};
    for (uint32_t mode : {put_batch_immediate, put_batch_manual, put_batch_auto}) {
        PutBatchState batch{};
        batch.mode = mode;
        if (putBatch(le, re, 64, 0, batch, 0, &status) != NIXL_ERR_NOT_SUPPORTED ||
            batch.pending != 0 || batch.doorbells != 0 || batch.lane != nullptr) {
            atomicExch(error, 210);
            return;
        }
    }
    PutBatchState batch{};
    if (flushBatch(re, 0, batch) != NIXL_ERR_NOT_SUPPORTED) {
        atomicExch(error, 211);
    }
}

__global__ void
batchKernel(nixlMemViewH local, nixlMemViewH remote, size_t remote_size, int *error) {
    using namespace nixl::gpu;
    if (threadIdx.x != 0) {
        return;
    }
    auto le = [&](size_t offset) { return memViewElem{local, 0, offset}; };
    auto re = [&](size_t offset) { return memViewElem{remote, 0, offset}; };
    xferStatusH st[64];
    for (auto &s : st) {
        s = xferStatusH{};
    }
    auto slot = [&](uint32_t i) { return batchBase + size_t(i) * batchSlot; };

    // Explicit 16-put batch: no doorbell until flush, then all statuses resolve in any order.
    {
        PutBatchState batch{};
        batch.mode = put_batch_manual;
        for (uint32_t i = 0; i < 16; ++i) {
            nixl_status_t rc = putBatch(le(slot(i)), re(slot(i)), 64, 0, batch, 0, &st[i]);
            if (rc != NIXL_IN_PROG || batch.pending != i + 1 || batch.doorbells != 0) {
                atomicExch(error, 301);
                return;
            }
        }
        if (flushBatch(re(slot(0)), 0, batch) != NIXL_SUCCESS || batch.pending != 0 ||
            batch.doorbells != 1) {
            atomicExch(error, 302);
            return;
        }
        const int order[16] = {15, 0, 8, 7, 3, 12, 1, 14, 2, 9, 4, 11, 5, 13, 6, 10};
        for (int k = 0; k < 16; ++k) {
            if (waitThread(st[order[k]]) != NIXL_SUCCESS) {
                atomicExch(error, 303);
                return;
            }
        }
    }

    // Auto threshold 8 with a 5-put remainder: one publish at 8, one on flush.
    {
        PutBatchState batch{};
        batch.mode = put_batch_auto;
        batch.threshold = 8;
        for (uint32_t i = 0; i < 13; ++i) {
            nixl_status_t rc =
                putBatch(le(slot(16 + i)), re(slot(16 + i)), 64, 0, batch, 0, &st[i]);
            if (rc != NIXL_IN_PROG) {
                atomicExch(error, 311);
                return;
            }
            if (i == 7 && (batch.doorbells != 1 || batch.pending != 0)) {
                atomicExch(error, 312);
                return;
            }
        }
        if (batch.doorbells != 1 || batch.pending != 5) {
            atomicExch(error, 313);
            return;
        }
        if (flushBatch(re(slot(16)), 0, batch) != NIXL_SUCCESS || batch.doorbells != 2 ||
            batch.pending != 0) {
            atomicExch(error, 314);
            return;
        }
        for (uint32_t i = 0; i < 13; ++i) {
            if (waitThread(st[i]) != NIXL_SUCCESS) {
                atomicExch(error, 315);
                return;
            }
        }
    }

    // Immediate mode publishes each put.
    {
        PutBatchState batch{};
        batch.mode = put_batch_immediate;
        for (uint32_t i = 0; i < 4; ++i) {
            if (putBatch(le(slot(30 + i)), re(slot(30 + i)), 64, 0, batch, 0, &st[i]) !=
                    NIXL_IN_PROG ||
                batch.doorbells != i + 1 || batch.pending != 0) {
                atomicExch(error, 321);
                return;
            }
        }
        for (uint32_t i = 0; i < 4; ++i) {
            if (waitThread(st[i]) != NIXL_SUCCESS) {
                atomicExch(error, 322);
                return;
            }
        }
    }

    // Reposting an active batch status is rejected; after completion the handle is reusable.
    {
        PutBatchState batch{};
        batch.mode = put_batch_manual;
        if (putBatch(le(slot(34)), re(slot(34)), 64, 0, batch, 0, &st[0]) != NIXL_IN_PROG) {
            atomicExch(error, 331);
            return;
        }
        if (putBatch(le(slot(35)), re(slot(35)), 64, 0, batch, 0, &st[0]) !=
            NIXL_ERR_REPOST_ACTIVE) {
            atomicExch(error, 332);
            return;
        }
        if (flushBatch(re(slot(34)), 0, batch) != NIXL_SUCCESS ||
            waitThread(st[0]) != NIXL_SUCCESS) {
            atomicExch(error, 333);
            return;
        }
        if (putBatch(le(slot(36)), re(slot(36)), 64, 0, batch, 0, &st[0]) != NIXL_IN_PROG ||
            flushBatch(re(slot(36)), 0, batch) != NIXL_SUCCESS ||
            waitThread(st[0]) != NIXL_SUCCESS) {
            atomicExch(error, 334);
            return;
        }
    }

    // Error paths leave batch and status untouched.
    {
        PutBatchState batch{};
        xferStatusH probe{};
        if (putBatch(le(slot(40)), re(remote_size - 16), 64, 0, batch, 0, &probe) !=
                NIXL_ERR_INVALID_PARAM ||
            putBatch(le(slot(40)), re(slot(40)), 0, 0, batch, 0, &probe) !=
                NIXL_ERR_INVALID_PARAM ||
            putBatch(le(slot(40)), re(slot(40)), (size_t{1} << 30) + 1, 0, batch, 0, &probe) !=
                NIXL_ERR_INVALID_PARAM ||
            putBatch(le(slot(40)), re(slot(40)), 64, 0, batch, 1, &probe) !=
                NIXL_ERR_INVALID_PARAM ||
            batch.pending != 0 || batch.doorbells != 0 || batch.lane != nullptr ||
            probe.mode != exec_mode_t{} ||
            flushBatch(memViewElem{remote, 99, 0}, 0, batch) != NIXL_ERR_INVALID_PARAM) {
            atomicExch(error, 341);
            return;
        }
        batch.mode = 3;
        if (putBatch(le(slot(40)), re(slot(40)), 64, 0, batch, 0, &probe) !=
            NIXL_ERR_INVALID_PARAM) {
            atomicExch(error, 342);
            return;
        }
        batch.mode = put_batch_auto;
        batch.threshold = 0;
        if (putBatch(le(slot(40)), re(slot(40)), 64, 0, batch, 0, &probe) !=
            NIXL_ERR_INVALID_PARAM) {
            atomicExch(error, 343);
            return;
        }
    }

    // Explicit stream long enough to cross SQ capacity and wrap.
    {
        PutBatchState batch{};
        batch.mode = put_batch_manual;
        constexpr uint32_t wrapBase = 100;
        constexpr uint32_t wrapCount = 2100;
        for (uint32_t i = 0; i < wrapCount; ++i) {
            const uint32_t idx = wrapBase + i;
            xferStatusH *s = (i + 1 == wrapCount) ? &st[0] : nullptr;
            if (putBatch(le(slot(idx)), re(slot(idx)), 64, 0, batch, 0, s) != NIXL_IN_PROG) {
                atomicExch(error, 351);
                return;
            }
        }
        if (flushBatch(re(slot(wrapBase)), 0, batch) != NIXL_SUCCESS ||
            waitThread(st[0]) != NIXL_SUCCESS || batch.pending != 0 || batch.doorbells == 0) {
            atomicExch(error, 352);
            return;
        }
    }
}

__global__ void
graphKernel(nixlMemViewH local, nixlMemViewH remote, bool blueflame, int *error) {
    using namespace nixl::gpu;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t full = blueflame ? 0x7fu : 0xffffffffu;
    const uint32_t rank = __popc(full & ((1u << lane) - 1u));
    __shared__ xferStatusH status;
    if (lane == 0) {
        new (&status) xferStatusH{};
    }
    __syncwarp();
    const size_t slot = scalarBase + 20 * scalarSlot;
    nixl_status_t rc;
    if (full & (1u << lane)) {
        rc = putScalar<uint32_t>(
            0x90000000u + rank, memViewElem{remote, 0, slot + rank * 4}, full, 0, 0, &status);
    } else {
        rc = putScalar<uint32_t>(0, memViewElem{remote, 0, slot}, full, 0, 0, &status);
    }
    if (rc != NIXL_IN_PROG || waitWarp(status) != NIXL_SUCCESS) {
        if (lane == 0) {
            atomicExch(error, 401);
        }
        return;
    }
    if (!blueflame && lane == 0) {
        PutBatchState batch{};
        batch.mode = put_batch_manual;
        xferStatusH bst{};
        for (uint32_t i = 0; i < 4; ++i) {
            const size_t off = batchBase + size_t(3900 + i) * batchSlot;
            if (putBatch(memViewElem{local, 0, off},
                         memViewElem{remote, 0, off},
                         64,
                         0,
                         batch,
                         0,
                         i == 3 ? &bst : nullptr) != NIXL_IN_PROG) {
                atomicExch(error, 402);
                return;
            }
        }
        if (flushBatch(memViewElem{remote, 0, batchBase + 3900 * batchSlot}, 0, batch) !=
                NIXL_SUCCESS ||
            waitThread(bst) != NIXL_SUCCESS) {
            atomicExch(error, 403);
        }
    }
}

struct Host {
    std::unique_ptr<nixlAgent> owner;
    std::unique_ptr<nixlAgent> writer;
    nixlBackendH *owner_backend = nullptr;
    nixlBackendH *writer_backend = nullptr;
    nixl_opt_args_t owner_hint;
    nixl_opt_args_t writer_hint;
    nixl_reg_dlist_t owner_reg{VRAM_SEG};
    nixl_reg_dlist_t writer_reg{VRAM_SEG};
    uint8_t *target = nullptr;
    uint8_t *source = nullptr;
    nixlMemViewH local_view = nullptr;
    nixlMemViewH remote_view = nullptr;
    nixlMemViewH remote_view2 = nullptr;
    std::string peer;

    Host(const char *rdma,
         const char *oob,
         const char *gid,
         int port,
         int target_gpu,
         int source_gpu,
         bool blueflame)
        : owner(std::make_unique<nixlAgent>("sb-owner-" + std::to_string(getpid()), config())),
          writer(std::make_unique<nixlAgent>("sb-writer-" + std::to_string(getpid()), config())) {
        check(cudaSetDevice(target_gpu), "select target GPU");
        check(cudaMalloc(&target, totalSize), "allocate target");
        check(cudaSetDevice(source_gpu), "select source GPU");
        check(cudaMalloc(&source, totalSize), "allocate source");
        auto params = [&](int gpu, int endpoint) {
            nixl_b_params_t result{{"native_qp_count", blueflame ? "1" : "2"},
                                   {"gpu_devices", std::to_string(gpu)},
                                   {"network_devices", rdma},
                                   {"oob_interface", oob},
                                   {"gid_index", gid},
                                   {"oob_port", std::to_string(endpoint)}};
            if (blueflame) {
                result["doorbell_mode"] = "sm_bf";
            }
            return result;
        };
        auto owner_params = params(target_gpu, port);
        auto writer_params = params(source_gpu, port + 1);
        check(cudaSetDevice(target_gpu), "select target backend GPU");
        check(owner->createBackend("GPUNETIO", owner_params, owner_backend),
              "create target backend");
        check(cudaSetDevice(source_gpu), "select source backend GPU");
        check(writer->createBackend("GPUNETIO", writer_params, writer_backend),
              "create source backend");
        owner_hint.backends.push_back(owner_backend);
        writer_hint.backends.push_back(writer_backend);
        owner_reg.addDesc(
            {reinterpret_cast<uintptr_t>(target), totalSize, uint64_t(target_gpu), {}});
        writer_reg.addDesc(
            {reinterpret_cast<uintptr_t>(source), totalSize, uint64_t(source_gpu), {}});
        check(cudaSetDevice(target_gpu), "select target registration GPU");
        check(owner->registerMem(owner_reg, &owner_hint), "register target");
        check(cudaSetDevice(source_gpu), "select source registration GPU");
        check(writer->registerMem(writer_reg, &writer_hint), "register source");
        nixl_blob_t metadata;
        check(owner->getLocalMD(metadata), "export target metadata");
        check(writer->loadRemoteMD(metadata, peer), "load target metadata");
        check(writer->makeConnection(peer, &writer_hint), "connect");
        nixl_local_dlist_t local(VRAM_SEG);
        local.addDesc({reinterpret_cast<uintptr_t>(source), totalSize, uint64_t(source_gpu)});
        nixl_remote_dlist_t remote(VRAM_SEG);
        remote.addDesc(
            {reinterpret_cast<uintptr_t>(target), totalSize, uint64_t(target_gpu), peer});
        check(writer->prepMemView(local, local_view, &writer_hint), "prepare source view");
        check(writer->prepMemView(remote, remote_view, &writer_hint), "prepare target view");
        check(writer->prepMemView(remote, remote_view2, &writer_hint),
              "prepare second target view");
    }

    static nixlAgentConfig
    config() {
        nixlAgentConfig cfg;
        cfg.useProgThread = true;
        cfg.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
        return cfg;
    }

    void
    shutdown() {
        if (writer) {
            if (remote_view2) {
                writer->releaseMemView(remote_view2);
                remote_view2 = nullptr;
            }
            if (remote_view) {
                writer->releaseMemView(remote_view);
                remote_view = nullptr;
            }
            if (local_view) {
                writer->releaseMemView(local_view);
                local_view = nullptr;
            }
            writer->deregisterMem(writer_reg, &writer_hint);
            writer.reset();
        }
        if (owner) {
            owner->deregisterMem(owner_reg, &owner_hint);
            owner.reset();
        }
        if (source) {
            cudaFree(source);
            source = nullptr;
        }
        if (target) {
            cudaFree(target);
            target = nullptr;
        }
    }

    ~Host() {
        shutdown();
    }
};

void
runKernel(void (*kernel)(nixlMemViewH, nixlMemViewH, nixlMemViewH, size_t, int *),
          nixlMemViewH local,
          nixlMemViewH remote,
          nixlMemViewH remote2,
          int *error) {
    check(cudaMemset(error, 0, sizeof(int)), "reset error");
    kernel<<<1, 32>>>(local, remote, remote2, totalSize, error);
    check(cudaGetLastError(), "launch scalar kernel");
    check(cudaStreamSynchronize(nullptr), "complete scalar kernel");
    int value = 0;
    check(cudaMemcpy(&value, error, sizeof(value), cudaMemcpyDeviceToHost), "read error");
    if (value) {
        fail("scalar kernel error " + std::to_string(value));
    }
}

} // namespace

int
main(int argc, char **argv) {
    if (argc != 7 && argc != 8) {
        std::cerr << "usage: " << argv[0]
                  << " <rdma-device> <oob-interface> <gid-index> <base-port> <target-gpu> "
                     "<source-gpu> [bf]\n";
        return 2;
    }
    try {
        const int port = std::stoi(argv[4]);
        const int target_gpu = std::stoi(argv[5]);
        const int source_gpu = std::stoi(argv[6]);
        const bool blueflame = argc == 8 && std::string(argv[7]) == "bf";
        check(cudaSetDevice(target_gpu), "select target GPU before stack setup");
        check(cudaDeviceSetLimit(cudaLimitStackSize, 32768), "raise device stack size");
        Host host(argv[1], argv[2], argv[3], port, target_gpu, source_gpu, blueflame);
        int *error = nullptr;
        check(cudaMalloc(&error, sizeof(int)), "allocate error");

        std::vector<uint8_t> source_expected(totalSize, poison);
        for (size_t i = 0; i < totalSize; ++i) {
            source_expected[i] = uint8_t((i * 37 + 11) & 0xff);
        }
        check(cudaSetDevice(source_gpu), "select source GPU before source copy");
        check(cudaDeviceSetLimit(cudaLimitStackSize, 32768),
              "raise device stack size on source GPU");
        check(cudaMemcpy(host.source, source_expected.data(), totalSize, cudaMemcpyHostToDevice),
              "initialize source");
        check(cudaSetDevice(target_gpu), "select target GPU before target poison");
        check(cudaMemset(host.target, poison, totalSize), "poison target");
        check(cudaSetDevice(source_gpu), "select source GPU for writer kernels");

        auto launchScalar = [&]() {
            runKernel(scalarKernel, host.local_view, host.remote_view, host.remote_view2, error);
        };
        if (!blueflame) {
            launchScalar();
        }
        // Batch kernel runs on the regular doorbell path; BF path only tests rejection.
        if (!blueflame) {
            check(cudaMemset(error, 0, sizeof(int)), "reset batch error");
            batchKernel<<<1, 1>>>(host.local_view, host.remote_view, totalSize, error);
            check(cudaGetLastError(), "launch batch kernel");
            check(cudaStreamSynchronize(nullptr), "complete batch kernel");
            int value = 0;
            check(cudaMemcpy(&value, error, sizeof(value), cudaMemcpyDeviceToHost),
                  "read batch error");
            if (value) {
                fail("batch kernel error " + std::to_string(value));
            }
        } else {
            check(cudaMemset(error, 0, sizeof(int)), "reset bf scalar error");
            bfScalarKernel<<<1, 32>>>(host.remote_view, error);
            check(cudaGetLastError(), "launch bf scalar kernel");
            check(cudaStreamSynchronize(nullptr), "complete bf scalar kernel");
            int value = 0;
            check(cudaMemcpy(&value, error, sizeof(value), cudaMemcpyDeviceToHost),
                  "read bf scalar error");
            if (value) {
                fail("bf scalar kernel error " + std::to_string(value));
            }
            check(cudaMemset(error, 0, sizeof(int)), "reset bf batch error");
            bfBatchKernel<<<1, 1>>>(host.local_view, host.remote_view, error);
            check(cudaGetLastError(), "launch bf batch kernel");
            check(cudaStreamSynchronize(nullptr), "complete bf batch kernel");
            check(cudaMemcpy(&value, error, sizeof(value), cudaMemcpyDeviceToHost),
                  "read bf batch error");
            if (value) {
                fail("bf batch kernel error " + std::to_string(value));
            }
        }

        // CUDA Graph replay of both new APIs.
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t executable = nullptr;
        cudaStream_t stream = nullptr;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin capture");
        graphKernel<<<1, 32, 0, stream>>>(host.local_view, host.remote_view, blueflame, error);
        check(cudaGetLastError(), "capture graph kernel");
        check(cudaStreamEndCapture(stream, &graph), "end capture");
        check(cudaGraphInstantiate(&executable, graph, 0), "instantiate graph");
        for (int replay = 0; replay < 2; ++replay) {
            check(cudaMemset(error, 0, sizeof(int)), "reset graph error");
            check(cudaGraphLaunch(executable, stream), "launch graph");
            check(cudaStreamSynchronize(stream), "complete graph");
            int value = 0;
            check(cudaMemcpy(&value, error, sizeof(value), cudaMemcpyDeviceToHost),
                  "read graph error");
            if (value) {
                fail("graph error " + std::to_string(value));
            }
        }
        check(cudaGraphExecDestroy(executable), "destroy executable");
        check(cudaGraphDestroy(graph), "destroy graph");
        check(cudaStreamDestroy(stream), "destroy stream");

        // Verify the target buffer.
        std::vector<uint8_t> target(totalSize);
        check(cudaMemcpy(target.data(), host.target, totalSize, cudaMemcpyDeviceToHost),
              "read target");
        std::vector<uint8_t> expected(totalSize, poison);
        auto put32 = [&](size_t off, uint32_t v) {
            std::memcpy(expected.data() + off, &v, sizeof(v));
        };
        auto put64 = [&](size_t off, uint64_t v) {
            std::memcpy(expected.data() + off, &v, sizeof(v));
        };
        auto copyBatch = [&](size_t idx) {
            const size_t off = batchBase + idx * batchSlot;
            std::copy(source_expected.begin() + off,
                      source_expected.begin() + off + 64,
                      expected.begin() + off);
        };
        if (!blueflame) {
            const size_t slot0 = scalarBase;
            for (uint32_t lane = 0; lane < 32; ++lane) {
                put32(slot0 + lane * 4, 0x11000000u + lane);
                put64(slot0 + scalarSlot + lane * 8, 0x0102030405060708ull + lane);
                put32(slot0 + 4 * scalarSlot + lane * 8, 0x44000000u + lane);
            }
            for (uint32_t rank = 0; rank < 3; ++rank) {
                put32(slot0 + 2 * scalarSlot + rank * 4, 0x33000000u + rank);
            }
            for (uint32_t rank = 0; rank < 7; ++rank) {
                put64(slot0 + 3 * scalarSlot + rank * 8, 0x7700000000000000ull + rank);
            }
            put32(slot0 + 6 * scalarSlot, 0x66000000u);
            put32(slot0 + 6 * scalarSlot + 4, 0x66000002u);
            put32(slot0 + 7 * scalarSlot, 0x70000000u + 2099);
            for (uint32_t i = 0; i < 16; ++i) {
                copyBatch(i);
            }
            for (uint32_t i = 16; i < 29; ++i) {
                copyBatch(i);
            }
            for (uint32_t i = 30; i < 34; ++i) {
                copyBatch(i);
            }
            copyBatch(34);
            copyBatch(36);
            for (uint32_t i = 0; i < 2100; ++i) {
                copyBatch(100 + i);
            }
        } else {
            const size_t slot0 = scalarBase + 10 * scalarSlot;
            for (uint32_t rank = 0; rank < 7; ++rank) {
                put32(slot0 + rank * 4, 0xb1000000u + rank);
            }
            put32(slot0 + 2 * scalarSlot, 0xb3000000u);
            put32(slot0 + 3 * scalarSlot, 0xb4000001u);
        }
        const size_t graphScalar = scalarBase + 20 * scalarSlot;
        const uint32_t graphLanes = blueflame ? 7u : 32u;
        for (uint32_t lane = 0; lane < graphLanes; ++lane) {
            put32(graphScalar + lane * 4, 0x90000000u + lane);
        }
        if (!blueflame) {
            for (uint32_t i = 0; i < 4; ++i) {
                const size_t off = batchBase + size_t(3900 + i) * batchSlot;
                std::copy(source_expected.begin() + off,
                          source_expected.begin() + off + 64,
                          expected.begin() + off);
            }
        }
        for (size_t i = 0; i < totalSize; ++i) {
            if (target[i] != expected[i]) {
                auto hex = [](const std::vector<uint8_t> &buf, size_t off, size_t n) {
                    std::string out;
                    char cell[4];
                    for (size_t k = 0; k < n && off + k < buf.size(); ++k) {
                        std::snprintf(cell, sizeof(cell), "%02x", buf[off + k]);
                        out += cell;
                    }
                    return out;
                };
                const size_t base = i & ~size_t{63};
                fail("payload/guard mismatch at offset " + std::to_string(i) +
                     " actual=" + hex(target, base, 64) + " expected=" + hex(expected, base, 64));
            }
        }
        std::cout << "PASS " << (blueflame ? "blueflame" : "regular")
                  << " scalar/batch PUT, guards, wrap, errors, and graph\n"
                  << std::flush;
        // Stop both backends before CUDA allocation teardown can wait on the device.
        host.shutdown();
        check(cudaFree(error), "free error");
        return 0;
    }
    catch (const std::exception &e) {
        fail(e.what());
    }
}
