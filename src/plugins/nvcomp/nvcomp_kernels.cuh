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

#ifndef NIXL_SRC_PLUGINS_NVCOMP_NVCOMP_KERNELS_CUH
#define NIXL_SRC_PLUGINS_NVCOMP_NVCOMP_KERNELS_CUH

#include <cuda_runtime_api.h>
#include <nvcomp/ans.h>
#include "nvcomp_frame.h"

namespace nixl::nvcomp {

struct coalesceLaunch {
    unsigned int gridSize;
    size_t sharedMemBytes;
};

cudaError_t
getCoalesceLaunch(size_t stride, cudaStream_t stream, coalesceLaunch &config);

cudaError_t
getScanScratchSize(size_t chunks, cudaStream_t stream, size_t &bytes);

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
                   cudaStream_t stream);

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
               cudaStream_t stream);

cudaError_t
writeCopyHeader(std::byte *dst, size_t plain_bytes, cudaStream_t stream);

cudaError_t
validateChunkTables(const std::byte *tables,
                    size_t chunks,
                    size_t payload_bytes,
                    size_t alignment,
                    unsigned int *failed,
                    cudaStream_t stream);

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
                     cudaStream_t stream);

cudaError_t
verifyDecompression(const size_t *actual_sizes,
                    const size_t *expected_sizes,
                    const nvcompStatus_t *statuses,
                    size_t chunks,
                    unsigned int *failed,
                    cudaStream_t stream);

} // namespace nixl::nvcomp

#endif
