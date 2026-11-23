/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef NIXL_BENCHMARK_NIXLBENCH_SRC_KERNELS_NIXLBENCH_DEVICE_LAUNCH_CUH
#define NIXL_BENCHMARK_NIXLBENCH_SRC_KERNELS_NIXLBENCH_DEVICE_LAUNCH_CUH

#include <nixl_types.h>
#include <stddef.h>
#include <stdint.h>

struct nixlbenchDeviceCounters {
    uint64_t done;
};

/**
 * @brief Parameters for @ref nixlbenchPutKernel (passed by value to the device).
 *
 * @a localMvh and @a remoteMvh must come from nixlAgent::prepMemView using the same flattening
 * order as xferBenchNixlWorker::prepareGPULocalView / prepareGPURemoteView (outer vector = group
 * lists, inner vector = IOVs for that group).
 *
 * @a numRegions is data region count: group @c g owns indices @c g*numRegions .. @c
 * (g+1)*numRegions-1. The host must append a counter buffer after all data descriptors, at index @a
 * counterIndex. The counter buffer contains one @ref nixlbenchDeviceCounters slot per channel.
 * Each slot contains a done counter. Errors are returned to the local host.
 *
 * Every group in the launched block transfers @a numIterations times.
 * The block as a whole performs @c numIterations * num_groups list transfers.
 *
 * Each group signals independently using @c nixlAtomicAdd over channel @c group_id%channelNum.
 * Duration outputs contain @c numIterations * num_groups entries in iteration-major order.
 *
 * With @a read set, groups GET their regions instead (GPUNETIO). GET is one-sided: the counter is
 * not signaled, and the launcher returns the first device failure.
 */
struct nixlbenchDeviceXferParams {
    nixlMemViewH localMvh; ///< Local memory view from prepMemView
    nixlMemViewH remoteMvh; ///< Remote memory view from prepMemView
    size_t numRegions; ///< Data region count (puts)
    size_t counterIndex; ///< Index of counter buffer (= numRegions * num_groups)
    size_t regionSize; ///< Bytes per region for this transfer pattern
    uint64_t numIterations; ///< Per-group number of complete region-list transfers
    unsigned channelNum; ///< Logical channels shared by groups using group_id % channelNum
    uint32_t postsPerDoorbell; ///< PUTs per group per doorbell; 0 or 1 means every PUT
    uint64_t *postDurationNs; ///< Per-iteration, per-group PUT posting duration output
    uint64_t *xferDurationNs; ///< Per-iteration, per-group completion polling duration output
    bool read = false; ///< GET the regions instead of PUT
};

/**
 * @brief Loads the kernels and device variables of @ref nixlbenchLaunchDevicePut into the current
 * device's context.
 *
 * With lazy module loading (CUDA_MODULE_LOADING=LAZY, the CUDA default), CUDA loads a module when
 * one of its kernels or variables is first used, and the load waits for the kernels running on
 * the device. A GPUNETIO backend keeps a progress kernel running while it exists, so call this
 * before creating the backend.
 *
 * @return NIXL_SUCCESS, or NIXL_ERR_BACKEND if CUDA cannot load them.
 */
nixl_status_t
nixlbenchLoadDeviceKernels();

/**
 * @brief Launches @ref nixlbenchPutKernel with a 1-D block of @a block_threads threads.
 *
 * If @a block_threads is less than or equal to the GPU warp size (32),
 * @c nixl_gpu_level_t::THREAD is used (one group per thread);
 * otherwise @c nixl_gpu_level_t::WARP is used (one group per warp).
 * Typical @a block_threads matches nixlbench @c --num_threads.
 *
 * Requires NIXL UCX GPU Device API support. @a block_threads must be in [1, 1024];
 * values greater than 32 must be a multiple of 32.
 *
 * On failure, logs to stderr. Synchronizes the launch stream so device printf output from the
 * kernel is flushed before returning.
 *
 * @param params        Transfer parameters (handles, counts, size).
 * @param block_threads CUDA block dimension in the x direction.
 * @param device_status Caller-owned device output buffer with one entry per group. Every group
 *                      leader writes its final NIXL status; no initialization is needed.
 *                      The caller must read and check these statuses after a successful return.
 * @return NIXL_SUCCESS if the kernel launches and synchronizes successfully;
 *         NIXL_ERR_INVALID_PARAM for invalid parameters;
 *         NIXL_ERR_BACKEND for CUDA runtime failures. With @a params.read, the first failing
 *         GET status is returned if the launch and synchronization succeed.
 */
nixl_status_t
nixlbenchLaunchDevicePut(const nixlbenchDeviceXferParams &params,
                         unsigned block_threads,
                         nixl_status_t *device_status);

#endif // NIXL_BENCHMARK_NIXLBENCH_SRC_KERNELS_NIXLBENCH_DEVICE_LAUNCH_CUH
