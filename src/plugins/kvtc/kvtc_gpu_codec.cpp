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

#include "kvtc_gpu_codec.h"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/backend.h"
#include "nixl_log.h"

namespace {

constexpr size_t elem_bytes = sizeof(uint16_t); // BF16

void
throwIfCuda(cudaError_t status, const char *what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("KVTC: ") + what + ": " + cudaGetErrorString(status));
    }
}

} // namespace

class kvtcGpuCodec::request final : public kvtcCodecRequest {
public:
    request(const kvtcGpuCodec &codec,
            bool compress,
            nixl_mem_t memory_type,
            std::vector<kvtcChunk> chunks)
        : kvtcCodecRequest(compress, std::move(chunks)),
          codec_(codec) {
        throwIfCuda(cudaSetDevice(codec_.device_), "select event device");
        if (!compress && memory_type == DRAM_SEG) {
            size_t bounce_bytes = 0;
            for (auto &chunk : this->chunks()) {
                cudaPointerAttributes attributes{};
                throwIfCuda(cudaPointerGetAttributes(&attributes, chunk.plain),
                            "query pinned output");
                if (attributes.type != cudaMemoryTypeHost || !attributes.devicePointer) {
                    throw std::invalid_argument(
                        "KVTC: GPU decompression requires CUDA-pinned DRAM output");
                }
                chunk.plain = static_cast<std::byte *>(attributes.devicePointer);
                bounce_bytes = std::max(bounce_bytes, chunk.layout.wireBytes);
            }
            void *bounce = nullptr;
            throwIfCuda(cudaMalloc(&bounce, bounce_bytes), "packed input bounce allocation");
            packedBounce_.reset(bounce);
        }
        throwIfCuda(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming), "event creation");
    }

    ~request() override {
        cudaSetDevice(codec_.device_);
        if (status() == NIXL_IN_PROG) {
            cudaEventSynchronize(done_);
        }
        cudaEventDestroy(done_);
    }

    nixl_status_t
    poll() override {
        if (status() == NIXL_IN_PROG) {
            const auto status = cudaEventQuery(done_);
            if (status == cudaSuccess) {
                setStatus(NIXL_SUCCESS);
            } else if (status != cudaErrorNotReady) {
                NIXL_ERROR << "KVTC: " << cudaGetErrorString(status);
                setStatus(NIXL_ERR_BACKEND);
            }
        }
        return status();
    }

private:
    nixl_status_t
    start() override {
        return codec_.launch(isCompression(), chunks(), packedBounce_.get(), done_);
    }

    const kvtcGpuCodec &codec_;
    std::unique_ptr<void, workspaceDeleter> packedBounce_;
    cudaEvent_t done_ = nullptr;
};

kvtcGpuCodec::kvtcGpuCodec(const nixl_b_params_t &params) {
    const auto config_path = nixl::kvtc::param::required(params, nixl::kvtc::param::configPath);
    const auto rank_id = nixl::kvtc::param::required(params, nixl::kvtc::param::rankId);
    device_ = nixl::getBackendParamDefaulted<int>(params, nixl::kvtc::param::cudaDevice, 0);
    const auto block_size =
        nixl::getBackendParamDefaulted<size_t>(params, nixl::kvtc::param::blockSize, 256);
    const auto stream_param = params.find(nixl::kvtc::param::cudaStream);
    const bool borrowed = stream_param != params.end() && !stream_param->second.empty();
    const auto handle = borrowed ?
        nixl::getBackendParamOptional<uintptr_t>(params, nixl::kvtc::param::cudaStream).value() :
        0;

    throwIfCuda(cudaSetDevice(device_), "cudaSetDevice");
    if (borrowed) {
        stream_ = handle == 0 ? cudaStreamLegacy : reinterpret_cast<cudaStream_t>(handle);
        if (stream_ == cudaStreamPerThread) {
            throw std::invalid_argument("KVTC requires one stream shared across callers");
        }
        int stream_device = -1;
        throwIfCuda(cudaStreamGetDevice(stream_, &stream_device), "cudaStreamGetDevice");
        if (stream_device != device_) {
            throw std::invalid_argument("KVTC: cuda_stream belongs to another device");
        }
    } else {
        throwIfCuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream creation");
        ownedStream_.reset(stream_);
    }
    bool key_present = true;
    keyConfig_.reset(kvtc_config_create_from_json(
        config_path.c_str(), rank_id.c_str(), true, false, &key_present));
    if (key_present && !keyConfig_) {
        throw std::runtime_error("KVTC: failed to load key calibration");
    }
    bool value_present = true;
    valueConfig_.reset(kvtc_config_create_from_json(
        config_path.c_str(), rank_id.c_str(), false, false, &value_present));
    if (!value_present || !valueConfig_) {
        throw std::runtime_error("KVTC: failed to load value calibration");
    }

    const nixl::kvtc::calibrationShape value_shape{kvtc_num_features(valueConfig_.get()),
                                                   kvtc_sink_tokens(valueConfig_.get())};
    std::optional<nixl::kvtc::calibrationShape> key_shape;
    if (keyConfig_) {
        key_shape = {{kvtc_num_features(keyConfig_.get()), kvtc_sink_tokens(keyConfig_.get())}};
    }
    geometry_ = nixl::kvtc::makeCodecGeometry(
        value_shape,
        key_shape,
        block_size,
        [this](size_t rows) { return kvtc_compressed_size_in_bytes(valueConfig_.get(), rows); },
        [this](size_t rows) { return kvtc_compressed_size_in_bytes(keyConfig_.get(), rows); });

    const auto workspace_size = [block_size](const kvtc_config_t *config) {
        const auto compression = kvtc_compress_bounce_size_in_bytes(config, block_size);
        if (compression == 0) {
            throw std::runtime_error("KVTC: invalid compression workspace geometry");
        }
        return std::max(compression, kvtc_decompress_bounce_size_in_bytes(config, block_size));
    };
    auto workspace_bytes = workspace_size(valueConfig_.get());
    if (keyConfig_) {
        workspace_bytes = std::max(workspace_bytes, workspace_size(keyConfig_.get()));
    }

    cublas_.reset(kvtc_cublas_create());
    if (!cublas_) {
        throw std::runtime_error("KVTC: kvtc_cublas_create failed");
    }
    void *workspace = nullptr;
    throwIfCuda(cudaMalloc(&workspace, workspace_bytes), "workspace allocation");
    workspace_.reset(workspace);
}

kvtcGpuCodec::~kvtcGpuCodec() {
    cudaSetDevice(device_);
    cudaStreamSynchronize(stream_);
}

nixl_b_params_t
kvtcGpuCodec::pluginParams() {
    return {{nixl::kvtc::param::configPath, ""},
            {nixl::kvtc::param::rankId, ""},
            {nixl::kvtc::param::cudaDevice, "0"},
            {nixl::kvtc::param::blockSize, "256"},
            {nixl::kvtc::param::cudaStream, ""},
            {nixl::kvtc::param::alignment, std::to_string(elem_bytes)},
            {nixl::kvtc::param::granularity, ""}};
}

nixl_b_params_t
kvtcGpuCodec::runtimeParams() const {
    auto params = kvtcCodec::runtimeParams();
    params.emplace(nixl::kvtc::param::cudaStream,
                   std::to_string(reinterpret_cast<uintptr_t>(stream_)));
    return params;
}

bool
kvtcGpuCodec::validateMemoryType(const nixlBlobDesc &mem, nixl_mem_t type) const noexcept {
    if ((type != VRAM_SEG && type != DRAM_SEG) ||
        (type == VRAM_SEG && mem.devId != static_cast<uint64_t>(device_)) ||
        (type == DRAM_SEG && mem.devId != 0) || cudaSetDevice(device_) != cudaSuccess) {
        return false;
    }
    cudaPointerAttributes attributes{};
    const auto status =
        cudaPointerGetAttributes(&attributes, reinterpret_cast<const void *>(mem.addr));
    if (status != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return type == VRAM_SEG ?
        attributes.type == cudaMemoryTypeDevice &&
            static_cast<uint64_t>(attributes.device) == static_cast<uint64_t>(device_) :
        attributes.type == cudaMemoryTypeHost && attributes.devicePointer != nullptr;
}

std::unique_ptr<kvtcCodecRequest>
kvtcGpuCodec::prepare(bool compress, nixl_mem_t memory_type, std::vector<kvtcChunk> chunks) const {
    return std::make_unique<request>(*this, compress, memory_type, std::move(chunks));
}

int
kvtcGpuCodec::enqueue(bool compress, const kvtcChunk &chunk, void *packed_bounce) const {
    auto *packed = chunk.packed;
    if (!compress && packed_bounce) {
        if (!packed_bounce) {
            return static_cast<int>(cudaErrorInvalidDevicePointer);
        }
        const auto status = cudaMemcpyAsync(
            packed_bounce, packed, chunk.layout.wireBytes, cudaMemcpyHostToDevice, stream_);
        if (status != cudaSuccess) {
            return static_cast<int>(status);
        }
        packed = static_cast<std::byte *>(packed_bounce);
    }
    for (const auto &segment : chunk.layout.segments) {
        const auto *config = segment.key ? keyConfig_.get() : valueConfig_.get();
        auto *plain = chunk.plain + segment.plainOffset;
        auto *segment_packed = packed + segment.packedOffset;
        int rc = 0;
        if (compress) {
            rc = kvtc_compress(config,
                               plain,
                               workspace_.get(),
                               segment_packed,
                               segment.rows,
                               segment.seqOffset,
                               stream_,
                               cublas_.get());
        } else {
            rc = kvtc_decompress(config,
                                 segment_packed,
                                 workspace_.get(),
                                 plain,
                                 segment.rows,
                                 segment.seqOffset,
                                 stream_,
                                 cublas_.get());
        }
        if (rc != 0) {
            return rc;
        }
    }
    return 0;
}

nixl_status_t
kvtcGpuCodec::launch(bool compress,
                     const std::vector<kvtcChunk> &chunks,
                     void *packed_bounce,
                     cudaEvent_t done) const {
    const std::lock_guard lock(launchMutex_);
    if (cudaSetDevice(device_) != cudaSuccess) {
        return NIXL_ERR_BACKEND;
    }
    int rc = 0;
    for (const auto &chunk : chunks) {
        rc = enqueue(compress, chunk, packed_bounce);
        if (rc != 0) {
            break;
        }
    }
    if (rc == 0) {
        rc = cudaEventRecord(done, stream_);
    }
    if (rc != 0) {
        NIXL_ERROR << "KVTC: launch failed: " << cudaGetErrorString(static_cast<cudaError_t>(rc));
        cudaStreamSynchronize(stream_);
        return NIXL_ERR_BACKEND;
    }
    return NIXL_IN_PROG;
}

void
kvtcGpuCodec::streamDeleter::operator()(cudaStream_t stream) const noexcept {
    cudaStreamDestroy(stream);
}

void
kvtcGpuCodec::configDeleter::operator()(kvtc_config_t *config) const noexcept {
    kvtc_config_destroy(config);
}

void
kvtcGpuCodec::cublasDeleter::operator()(kvtc_cublas_t *handle) const noexcept {
    kvtc_cublas_destroy(handle);
}

void
kvtcGpuCodec::workspaceDeleter::operator()(void *ptr) const noexcept {
    cudaFree(ptr);
}
