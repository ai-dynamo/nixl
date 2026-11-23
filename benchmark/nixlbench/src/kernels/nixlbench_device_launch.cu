/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * GPU-side nixlPut, or GET for GPUNETIO, after host-side prepMemView (see
 * xferBenchNixlWorker::prepareGPULocalView and prepareGPURemoteView in nixl_worker.cpp).
 *
 * Flattening order (must match prepMemView):
 *   for each inner list in local_trans_lists / remote_trans_lists:
 *     for each IOV:
 *       addDesc -> consecutive indices 0 .. numRegions-1
 */

#include "nixlbench_device_launch.cuh"

#include <gpu/nixl_device.cuh>

#include <cstdio>
#include <iostream>

namespace {

constexpr unsigned kWarpSize = 32; // Assumed equal to device warpSize (CUDA guarantee);
constexpr unsigned kMaxGroups = 32; // 32 threads or max 1024 / 32 warps per block

__device__ __forceinline__ uint64_t
nixlbenchGetTimeNs() {
    uint64_t global_timer;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(global_timer));
    return global_timer;
}

template<nixl_gpu_level_t Level>
__device__ nixl_status_t
nixlbenchPollXferStatus(nixl_status_t status, nixlGpuXferStatusH &xfer_status) {
    while (status == NIXL_IN_PROG) {
        status = nixlGpuGetXferStatus<Level>(xfer_status);
    }
    return status;
}

template<nixl_gpu_level_t Level>
__device__ nixl_status_t
nixlbenchPostPut(const nixlbenchDeviceXferParams &params,
                 size_t region_idx,
                 unsigned channel_id,
                 uint64_t flags,
                 nixlGpuXferStatusH &xfer_status) {
    const nixlMemViewElem src{params.localMvh, region_idx, 0};
    const nixlMemViewElem dst{params.remoteMvh, region_idx, 0};
    return nixlPut<Level>(src, dst, params.regionSize, channel_id, flags, &xfer_status);
}

// First failing status of a read launch; one-sided GET has no remote error counter.
__device__ int nixlbenchDeviceReadStatus;

// GET every region but the last deferred and without a status: the last GET rings the doorbell,
// and GPUNETIO completes its status only after every earlier CQE on the channel.
template<nixl_gpu_level_t Level>
__device__ nixl_status_t
nixlbenchPostGet(const nixlbenchDeviceXferParams &params,
                 size_t region_idx,
                 bool last,
                 unsigned channel_id,
                 nixlGpuXferStatusH &xfer_status) {
    const nixlMemViewElem dst{params.localMvh, region_idx, 0};
    const nixlMemViewElem src{params.remoteMvh, region_idx, 0};
    return nixl::gpu::get<Level>(dst,
                                 src,
                                 params.regionSize,
                                 channel_id,
                                 last ? 0 : nixl_gpu_flags::defer,
                                 last ? &xfer_status : nullptr);
}

template<nixl_gpu_level_t Level>
__device__ nixl_status_t
nixlbenchSignalCounter(const nixlbenchDeviceXferParams &params,
                       size_t field_offset,
                       uint64_t value,
                       unsigned channel_id,
                       nixlGpuXferStatusH &xfer_status,
                       const char *counter_name) {
    const size_t counter_offset = channel_id * sizeof(nixlbenchDeviceCounters) + field_offset;
    const nixlMemViewElem counter{params.remoteMvh, params.counterIndex, counter_offset};
    nixl_status_t status = nixlAtomicAdd<Level>(value, counter, channel_id, 0, &xfer_status);
    status = nixlbenchPollXferStatus<Level>(status, xfer_status);

    if (status != NIXL_SUCCESS) {
        printf("[nixlbenchSignalCounter] nixlAtomicAdd(%s) did not complete: final_status=%d\n",
               counter_name,
               static_cast<int>(status));
    }
    return status;
}

template<nixl_gpu_level_t Level>
__device__ nixl_status_t
nixlbenchSignalCompletion(const nixlbenchDeviceXferParams &params,
                          uint64_t num_iterations,
                          unsigned channel_id,
                          nixlGpuXferStatusH &xfer_status) {
    return nixlbenchSignalCounter<Level>(params,
                                         offsetof(nixlbenchDeviceCounters, done),
                                         num_iterations,
                                         channel_id,
                                         xfer_status,
                                         "completion");
}

/**
 * Performs device-initiated NIXL PUT transfers, signals remote completion, and returns
 * per-group results to the local host.
 *
 * Every group runs @c numIterations iterations of the complete region list,
 * so the block as a whole performs @c numIterations * num_groups transfers of the list.
 * Groups keep independent transfer status and timing samples,
 * signal its own share of the completion counter, so no group synchronization is needed.
 */
template<nixl_gpu_level_t Level>
__global__ void
nixlbenchPutKernel(nixlbenchDeviceXferParams params, nixl_status_t *group_status) {
    __shared__ nixlGpuXferStatusH xfer_statuses[kMaxGroups];
    unsigned group_id, num_groups;
    if constexpr (Level == nixl_gpu_level_t::THREAD) {
        group_id = threadIdx.x;
        num_groups = blockDim.x;
    } else { // CUDA warpSize == kWarpSize == 32
        group_id = threadIdx.x / warpSize;
        num_groups = (blockDim.x + warpSize - 1) / warpSize;
    }
    nixlGpuXferStatusH &xfer_status = xfer_statuses[group_id];
    const unsigned channel_id = group_id % params.channelNum;
    const bool group_leader = Level == nixl_gpu_level_t::THREAD || threadIdx.x % warpSize == 0;
    const size_t region_base = group_id * params.numRegions;
    nixl_status_t final_status = NIXL_SUCCESS;
    if (group_leader) {
        xfer_status = nixlGpuXferStatusH{}; // Shared memory starts uninitialized.
    }
    if constexpr (Level == nixl_gpu_level_t::WARP) {
        __syncwarp();
    }

    for (uint64_t iter = 0; iter < params.numIterations && final_status == NIXL_SUCCESS; ++iter) {
        const uint64_t post_start_ns = nixlbenchGetTimeNs();

        nixl_status_t put_status = NIXL_SUCCESS;
        for (size_t region_idx = 0; region_idx < params.numRegions; ++region_idx) {
            const size_t region = region_base + region_idx;
            const bool last = region_idx + 1 == params.numRegions;
            if (params.read) {
                put_status = nixlbenchPostGet<Level>(params, region, last, channel_id, xfer_status);
            } else {
                // Always submit the tail before polling.
                const bool ring_db = params.postsPerDoorbell == 0 ||
                    (region_idx + 1) % params.postsPerDoorbell == 0 || last;
                const uint64_t flags = ring_db ? 0 : nixl_gpu_flags::defer;
                put_status =
                    nixlbenchPostPut<Level>(params, region, channel_id, flags, xfer_status);
            }
            if (put_status != NIXL_IN_PROG) {
                break;
            }
        }
        const uint64_t post_end_ns = nixlbenchGetTimeNs();

        if (put_status == NIXL_IN_PROG) {
            put_status = nixlbenchPollXferStatus<Level>(put_status, xfer_status);
        }
        if constexpr (Level == nixl_gpu_level_t::WARP) {
            __syncwarp();
        }
        const uint64_t xfer_end_ns = nixlbenchGetTimeNs();

        if (group_leader) {
            const size_t sample_idx = iter * num_groups + group_id;
            params.postDurationNs[sample_idx] = post_end_ns - post_start_ns;
            params.xferDurationNs[sample_idx] = xfer_end_ns - post_end_ns;
        }

        if (put_status != NIXL_SUCCESS) {
            if (group_leader) {
                printf("[nixlbenchPutKernel] transfer did not complete: "
                       "threadIdx.x=%u blockIdx.x=%u blockDim.x=%u final_status=%d\n",
                       threadIdx.x,
                       blockIdx.x,
                       blockDim.x,
                       static_cast<int>(put_status));
                if (params.read) {
                    atomicCAS(&nixlbenchDeviceReadStatus,
                              static_cast<int>(NIXL_SUCCESS),
                              static_cast<int>(put_status));
                }
            }
            final_status = put_status;
        }
    }

    if (!params.read && final_status == NIXL_SUCCESS) {
        final_status =
            nixlbenchSignalCompletion<Level>(params, params.numIterations, channel_id, xfer_status);
    }
    if (group_leader) {
        group_status[group_id] = final_status;
    }
}

} // namespace

nixl_status_t
nixlbenchLoadDeviceKernels() {
    cudaFuncAttributes attributes;
    void *read_status = nullptr;
    cudaError_t cuda_err =
        cudaFuncGetAttributes(&attributes, nixlbenchPutKernel<nixl_gpu_level_t::THREAD>);
    if (cuda_err == cudaSuccess) {
        cuda_err = cudaFuncGetAttributes(&attributes, nixlbenchPutKernel<nixl_gpu_level_t::WARP>);
    }
    if (cuda_err == cudaSuccess) {
        cuda_err = cudaGetSymbolAddress(&read_status, nixlbenchDeviceReadStatus);
    }
    if (cuda_err != cudaSuccess) {
        std::cerr << "nixlbench: nixlbenchLoadDeviceKernels: " << cudaGetErrorString(cuda_err)
                  << '\n';
        return NIXL_ERR_BACKEND;
    }
    return NIXL_SUCCESS;
}

nixl_status_t
nixlbenchLaunchDevicePut(const nixlbenchDeviceXferParams &params,
                         unsigned block_threads,
                         nixl_status_t *device_status) {
    if (params.localMvh == nullptr || params.remoteMvh == nullptr) {
        std::cerr << "nixlbench: nixlbenchLaunchDevicePut: valid local and remote memory views "
                     "are required\n";
        return NIXL_ERR_INVALID_PARAM;
    }

    if (params.postDurationNs == nullptr || params.xferDurationNs == nullptr) {
        std::cerr << "nixlbench: nixlbenchLaunchDevicePut: duration output buffers are required "
                     "(postDurationNs and xferDurationNs must hold numIterations * num_groups "
                     "entries)\n";
        return NIXL_ERR_INVALID_PARAM;
    }

    if (device_status == nullptr) {
        std::cerr
            << "nixlbench: nixlbenchLaunchDevicePut: group status output buffer is required\n";
        return NIXL_ERR_INVALID_PARAM;
    }

    if (params.channelNum == 0) {
        std::cerr << "nixlbench: nixlbenchLaunchDevicePut: channelNum must be greater than zero\n";
        return NIXL_ERR_INVALID_PARAM;
    }

    if (block_threads == 0 || block_threads > 1024u) {
        std::cerr << "nixlbench: nixlbenchLaunchDevicePut: invalid block_threads=" << block_threads
                  << " (must be 1..1024)\n";
        return NIXL_ERR_INVALID_PARAM;
    }
    if (block_threads > kWarpSize && block_threads % kWarpSize != 0) {
        std::cerr << "nixlbench: nixlbenchLaunchDevicePut: block_threads (" << block_threads
                  << ") must be a multiple of " << kWarpSize
                  << " (WARP-level nixlPut requires full warps)\n";
        return NIXL_ERR_INVALID_PARAM;
    }

    const unsigned num_groups =
        block_threads <= kWarpSize ? block_threads : block_threads / kWarpSize;
    if (num_groups % params.channelNum != 0) {
        std::cerr << "nixlbench: nixlbenchLaunchDevicePut: num_groups (" << num_groups
                  << ") must be divisible by channelNum (" << params.channelNum << ")\n";
        return NIXL_ERR_INVALID_PARAM;
    }

    const int no_failure = NIXL_SUCCESS;
    if (params.read &&
        cudaMemcpyToSymbol(nixlbenchDeviceReadStatus, &no_failure, sizeof(no_failure)) !=
            cudaSuccess) {
        std::cerr << "nixlbench: nixlbenchLaunchDevicePut: cannot reset the read status\n";
        return NIXL_ERR_BACKEND;
    }

    if (block_threads <= kWarpSize) {
        nixlbenchPutKernel<nixl_gpu_level_t::THREAD>
            <<<1, block_threads, 0, nullptr>>>(params, device_status);
    } else {
        nixlbenchPutKernel<nixl_gpu_level_t::WARP>
            <<<1, block_threads, 0, nullptr>>>(params, device_status);
    }

    cudaError_t cuda_err = cudaGetLastError();
    if (cuda_err != cudaSuccess) {
        std::cerr << "nixlbench: nixlbenchLaunchDevicePut: cudaGetLastError after launch: "
                  << cudaGetErrorString(cuda_err) << '\n';
        return NIXL_ERR_BACKEND;
    }

    // Wait for this kernel only: a GPUNETIO backend keeps a progress kernel resident on the
    // device, so a device-wide synchronization would not return.
    cuda_err = cudaStreamSynchronize(nullptr);
    if (cuda_err != cudaSuccess) {
        std::cerr << "nixlbench: nixlbenchLaunchDevicePut: synchronize failed: "
                  << cudaGetErrorString(cuda_err) << '\n';
        return NIXL_ERR_BACKEND;
    }

    if (params.read) {
        int read_status = NIXL_SUCCESS;
        if (cudaMemcpyFromSymbol(&read_status, nixlbenchDeviceReadStatus, sizeof(read_status)) !=
            cudaSuccess) {
            std::cerr << "nixlbench: nixlbenchLaunchDevicePut: cannot read the read status\n";
            return NIXL_ERR_BACKEND;
        }
        return static_cast<nixl_status_t>(read_status);
    }
    return NIXL_SUCCESS;
}
