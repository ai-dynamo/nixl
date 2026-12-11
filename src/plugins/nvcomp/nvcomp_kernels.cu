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

#include "nvcomp_kernels.cuh"

#include <algorithm>
#include <cstdint>
#include <cooperative_groups.h>
#include <cub/device/device_scan.cuh>
#include <thrust/iterator/transform_iterator.h>
#include <cuda.h>
#include <cuda_runtime.h>

namespace nixl::nvcomp {

namespace {
    constexpr int threads_per_block = 256;

    int
    smCountForStream(cudaStream_t stream) {
        CUgreenCtx green_ctx = nullptr;
        if (cuStreamGetGreenCtx(stream, &green_ctx) == CUDA_SUCCESS && green_ctx != nullptr) {
            CUdevResource resource{};
            if (cuGreenCtxGetDevResource(green_ctx, &resource, CU_DEV_RESOURCE_TYPE_SM) ==
                CUDA_SUCCESS) {
                return static_cast<int>(resource.sm.smCount);
            }
            return 0;
        }
        int device = 0;
        int sm_count = 0;
        if (cudaStreamGetDevice(stream, &device) != cudaSuccess ||
            cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device) !=
                cudaSuccess) {
            return 0;
        }
        return sm_count;
    }

    __global__ void
    prepareCompressionKernel(const std::byte *src,
                             size_t plain_bytes,
                             phaseHeader *header,
                             std::byte *payload,
                             size_t stride,
                             size_t chunks,
                             const void **inputs,
                             size_t *input_sizes,
                             void **outputs,
                             nvcompStatus_t *statuses,
                             unsigned int *failed) {
        const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index == 0) {
            *header = {frame_magic, frame_version, phase_action::COMPRESS, 0, plain_bytes, chunks};
            *failed = 0;
        }
        if (index < chunks) {
            statuses[index] = nvcompErrorInvalidValue;
            inputs[index] = src + index * chunk_bytes;
            input_sizes[index] =
                index + 1 == chunks ? plain_bytes - index * chunk_bytes : chunk_bytes;
            outputs[index] = payload + index * stride;
        }
    }

    // A failed chunk may leave its output size undefined. Clear it before the scan so
    // the packing kernel only sees offsets and lengths bounded by the reservation.
    __global__ void
    boundChunkSizes(size_t *sizes,
                    const nvcompStatus_t *statuses,
                    size_t chunks,
                    size_t stride,
                    unsigned int *failed) {
        const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index < chunks &&
            (statuses[index] != nvcompSuccess || sizes[index] == 0 || sizes[index] > stride)) {
            sizes[index] = 0;
            atomicOr(failed, 1U);
        }
    }

    struct alignPackedSize {
        __host__ __device__ size_t
        operator()(size_t bytes) const {
            return (bytes + frame_alignment - 1) & ~(frame_alignment - 1);
        }
    };

    // Prefix sums of aligned sizes place each chunk at or before its reserved slot. Every
    // block first snapshots one chunk, so even overlapping slots in a wave can move safely.
    __global__ void
    coalesceInPlaceKernel(std::byte *payload,
                          void *const *outputs,
                          const size_t *sizes,
                          const size_t *offsets,
                          uint64_t *total_bytes,
                          size_t chunks,
                          const unsigned int *failed) {
        if (*failed != 0) {
            return;
        }
        const auto grid = cooperative_groups::this_grid();
        extern __shared__ uint64_t staging[];
        for (size_t wave = 0; wave < chunks; wave += gridDim.x) {
            const size_t index = wave + blockIdx.x;
            size_t words = 0;
            size_t bytes = 0;
            if (index < chunks) {
                bytes = sizes[index];
                words = bytes / sizeof(uint64_t);
                const auto *src = static_cast<const uint64_t *>(outputs[index]);
                for (size_t i = threadIdx.x; i < words; i += blockDim.x) {
                    staging[i] = src[i];
                }
                for (size_t i = threadIdx.x; i < bytes % sizeof(uint64_t); i += blockDim.x) {
                    reinterpret_cast<std::byte *>(staging)[words * sizeof(uint64_t) + i] =
                        reinterpret_cast<const std::byte *>(src)[words * sizeof(uint64_t) + i];
                }
            }

            grid.sync();

            if (index < chunks) {
                auto *dst = reinterpret_cast<uint64_t *>(payload + offsets[index]);
                for (size_t i = threadIdx.x; i < words; i += blockDim.x) {
                    dst[i] = staging[i];
                }
                for (size_t i = threadIdx.x; i < bytes % sizeof(uint64_t); i += blockDim.x) {
                    reinterpret_cast<std::byte *>(dst)[words * sizeof(uint64_t) + i] =
                        reinterpret_cast<const std::byte *>(staging)[words * sizeof(uint64_t) + i];
                }
            }
            __syncthreads();
        }
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            *total_bytes = offsets[chunks - 1] + sizes[chunks - 1];
        }
    }

    cudaError_t
    scanPackedSizes(void *scratch,
                    size_t &scratch_bytes,
                    const size_t *sizes,
                    size_t *offsets,
                    size_t chunks,
                    cudaStream_t stream) {
        const auto aligned_sizes = thrust::make_transform_iterator(sizes, alignPackedSize{});
        return cub::DeviceScan::ExclusiveSum(
            scratch, scratch_bytes, aligned_sizes, offsets, static_cast<int>(chunks), stream);
    }

    __global__ void
    writeCopyHeaderKernel(phaseHeader *header, size_t plain_bytes) {
        *header = {frame_magic, frame_version, phase_action::COPY, plain_bytes, plain_bytes, 0};
    }

    __global__ void
    validateChunkTablesKernel(const size_t *offsets,
                              const size_t *sizes,
                              size_t chunks,
                              size_t payload_bytes,
                              size_t alignment,
                              unsigned int *failed) {
        const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
        bool invalid = false;
        if (index < chunks) {
            const size_t offset = offsets[index];
            const size_t bytes = sizes[index];
            invalid = offset > payload_bytes || bytes == 0 || bytes > max_compressed_chunk_bytes ||
                bytes > payload_bytes - offset || offset % alignment != 0 ||
                (index == 0 && offset != 0);
            if (!invalid) {
                const size_t end = offset + bytes;
                if (index + 1 == chunks) {
                    invalid = end != payload_bytes;
                } else {
                    const size_t padding =
                        (frame_alignment - end % frame_alignment) % frame_alignment;
                    invalid = padding > payload_bytes - end || offsets[index + 1] != end + padding;
                }
            }
        }
        if (__syncthreads_or(invalid) != 0 && threadIdx.x == 0) {
            atomicOr(failed, 1U);
        }
    }

    __global__ void
    prepareDecompressionKernel(const std::byte *payload,
                               const size_t *offsets,
                               std::byte *dst,
                               size_t plain_bytes,
                               size_t chunks,
                               const void **inputs,
                               void **outputs,
                               size_t *expected_sizes,
                               nvcompStatus_t *statuses) {
        const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index < chunks) {
            inputs[index] = payload + offsets[index];
            outputs[index] = dst + index * chunk_bytes;
            expected_sizes[index] =
                index + 1 == chunks ? plain_bytes - index * chunk_bytes : chunk_bytes;
            statuses[index] = nvcompErrorInvalidValue;
        }
    }

    __global__ void
    verifyDecompressionKernel(const size_t *actual_sizes,
                              const size_t *expected_sizes,
                              const nvcompStatus_t *statuses,
                              size_t chunks,
                              unsigned int *failed) {
        bool invalid = false;
        for (size_t i = threadIdx.x; i < chunks; i += blockDim.x) {
            invalid =
                invalid || statuses[i] != nvcompSuccess || actual_sizes[i] != expected_sizes[i];
        }
        const bool any_invalid = __syncthreads_or(invalid) != 0;
        if (threadIdx.x == 0) {
            *failed = any_invalid ? 1U : 0U;
        }
    }
} // namespace

cudaError_t
getCoalesceLaunch(size_t stride, cudaStream_t stream, coalesceLaunch &config) {
    int device = 0;
    if (const auto err = cudaStreamGetDevice(stream, &device); err != cudaSuccess) {
        return err;
    }
    int max_shared = 0;
    if (const auto err =
            cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
        err != cudaSuccess) {
        return err;
    }
    if (stride > static_cast<size_t>(max_shared)) {
        return cudaErrorInvalidValue;
    }
    if (const auto err = cudaFuncSetAttribute(
            coalesceInPlaceKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, max_shared);
        err != cudaSuccess) {
        return err;
    }
    int blocks_per_sm = 0;
    if (const auto err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, coalesceInPlaceKernel, threads_per_block, stride);
        err != cudaSuccess) {
        return err;
    }
    const int sm_count = smCountForStream(stream);
    if (blocks_per_sm <= 0 || sm_count <= 0) {
        return cudaErrorInvalidConfiguration;
    }
    config = {static_cast<unsigned int>(blocks_per_sm * sm_count), stride};
    return cudaSuccess;
}

cudaError_t
getScanScratchSize(size_t chunks, cudaStream_t stream, size_t &bytes) {
    return scanPackedSizes(nullptr, bytes, nullptr, nullptr, chunks, stream);
}

cudaError_t
prepareCompression(const std::byte *src,
                   size_t plain_bytes,
                   std::byte *dst,
                   size_t stride,
                   size_t chunks,
                   const void **inputs,
                   size_t *input_sizes,
                   void **outputs,
                   nvcompStatus_t *statuses,
                   unsigned int *failed,
                   cudaStream_t stream) {
    const auto blocks =
        static_cast<unsigned int>((chunks + threads_per_block - 1) / threads_per_block);
    prepareCompressionKernel<<<blocks, threads_per_block, 0, stream>>>(
        src,
        plain_bytes,
        reinterpret_cast<phaseHeader *>(dst),
        dst + sizeof(phaseHeader) + tableBytes(chunks),
        stride,
        chunks,
        inputs,
        input_sizes,
        outputs,
        statuses,
        failed);
    return cudaGetLastError();
}

cudaError_t
packCompressed(std::byte *dst,
               void *const *outputs,
               size_t chunks,
               size_t stride,
               const nvcompStatus_t *statuses,
               unsigned int *failed,
               void *scratch,
               size_t scratch_bytes,
               const coalesceLaunch &config,
               cudaStream_t stream) {
    auto *offsets = reinterpret_cast<size_t *>(dst + sizeof(phaseHeader));
    auto *sizes = offsets + chunks;
    const auto blocks =
        static_cast<unsigned int>((chunks + threads_per_block - 1) / threads_per_block);
    boundChunkSizes<<<blocks, threads_per_block, 0, stream>>>(
        sizes, statuses, chunks, stride, failed);
    if (const auto err = cudaGetLastError(); err != cudaSuccess) {
        return err;
    }
    if (const auto err = scanPackedSizes(scratch, scratch_bytes, sizes, offsets, chunks, stream);
        err != cudaSuccess) {
        return err;
    }
    auto *payload = reinterpret_cast<std::byte *>(sizes + chunks);
    auto *total_bytes = &reinterpret_cast<phaseHeader *>(dst)->payloadSize;
    void *args[] = {&payload, &outputs, &sizes, &offsets, &total_bytes, &chunks, &failed};
    const auto grid_size = std::min(static_cast<size_t>(config.gridSize), chunks);
    return cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(coalesceInPlaceKernel),
                                       dim3(static_cast<unsigned int>(grid_size)),
                                       dim3(threads_per_block),
                                       args,
                                       config.sharedMemBytes,
                                       stream);
}

cudaError_t
writeCopyHeader(std::byte *dst, size_t plain_bytes, cudaStream_t stream) {
    writeCopyHeaderKernel<<<1, 1, 0, stream>>>(reinterpret_cast<phaseHeader *>(dst), plain_bytes);
    return cudaGetLastError();
}

cudaError_t
validateChunkTables(const std::byte *tables,
                    size_t chunks,
                    size_t payload_bytes,
                    size_t alignment,
                    unsigned int *failed,
                    cudaStream_t stream) {
    if (const auto err = cudaMemsetAsync(failed, 0, sizeof(*failed), stream); err != cudaSuccess) {
        return err;
    }
    const auto *offsets = reinterpret_cast<const size_t *>(tables);
    const auto blocks =
        static_cast<unsigned int>((chunks + threads_per_block - 1) / threads_per_block);
    validateChunkTablesKernel<<<blocks, threads_per_block, 0, stream>>>(
        offsets, offsets + chunks, chunks, payload_bytes, alignment, failed);
    return cudaGetLastError();
}

cudaError_t
prepareDecompression(const std::byte *payload,
                     const size_t *offsets,
                     std::byte *dst,
                     size_t plain_bytes,
                     size_t chunks,
                     const void **inputs,
                     void **outputs,
                     size_t *expected_sizes,
                     nvcompStatus_t *statuses,
                     cudaStream_t stream) {
    const auto blocks =
        static_cast<unsigned int>((chunks + threads_per_block - 1) / threads_per_block);
    prepareDecompressionKernel<<<blocks, threads_per_block, 0, stream>>>(
        payload, offsets, dst, plain_bytes, chunks, inputs, outputs, expected_sizes, statuses);
    return cudaGetLastError();
}

cudaError_t
verifyDecompression(const size_t *actual_sizes,
                    const size_t *expected_sizes,
                    const nvcompStatus_t *statuses,
                    size_t chunks,
                    unsigned int *failed,
                    cudaStream_t stream) {
    verifyDecompressionKernel<<<1, threads_per_block, 0, stream>>>(
        actual_sizes, expected_sizes, statuses, chunks, failed);
    return cudaGetLastError();
}

} // namespace nixl::nvcomp
