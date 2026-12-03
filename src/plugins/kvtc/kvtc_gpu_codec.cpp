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
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/backend.h"
#include "nixl_log.h"

namespace {

constexpr char config_path_key[] = "kvtc_config_path";
constexpr char rank_id_key[] = "rank_id";
constexpr char device_key[] = "cuda_device";
constexpr char block_size_key[] = "block_size";
constexpr char stream_key[] = "cuda_stream";
constexpr char decoded_bytes_key[] = "decoded_block_bytes";
constexpr char compressed_bytes_key[] = "compressed_block_bytes";
constexpr char alignment_key[] = "alignment_bytes";
constexpr char granularity_key[] = "granularity_bytes";
constexpr size_t elem_bytes = sizeof(uint16_t); // BF16

std::string
requiredParam(const nixl_b_params_t &params, const char *key) {
    const auto value = nixl::getBackendParamOptional<std::string>(params, key);
    if (!value || value->empty()) {
        throw std::invalid_argument(std::string("KVTC: required param '") + key + "' is missing");
    }
    return *value;
}

void
throwIfCuda(cudaError_t status, const char *what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("KVTC: ") + what + ": " + cudaGetErrorString(status));
    }
}

} // namespace

class kvtcGpuCodec::request final : public kvtcCodecRequest {
public:
    request(const kvtcGpuCodec &codec, bool compress, std::vector<kvtcChunk> chunks)
        : codec_(codec),
          compress_(compress),
          chunks_(std::move(chunks)) {
        for (const auto &chunk : chunks_) {
            wireBytes_ += (chunk.header ? sizeof(*chunk.header) : 0) + chunk.layout.wireBytes;
        }
        throwIfCuda(cudaSetDevice(codec_.device_), "select event device");
        throwIfCuda(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming), "event creation");
    }

    ~request() override {
        cudaSetDevice(codec_.device_);
        if (status_ == NIXL_IN_PROG) {
            cudaEventSynchronize(done_);
        }
        cudaEventDestroy(done_);
    }

    nixl_status_t
    post() override {
        if (status_ == NIXL_IN_PROG) {
            return NIXL_ERR_REPOST_ACTIVE;
        }
        // A decode checks every slot's header before it writes to any destination. status_ is
        // written once, so it never reads NIXL_SUCCESS before the work is launched.
        auto status = compress_ ? NIXL_SUCCESS : codec_.checkHeaders(chunks_);
        if (status == NIXL_SUCCESS) {
            status = codec_.launch(compress_, chunks_, done_);
        }
        status_ = status;
        return status_;
    }

    nixl_status_t
    poll() override {
        if (status_ == NIXL_IN_PROG) {
            const auto status = cudaEventQuery(done_);
            if (status == cudaSuccess) {
                status_ = NIXL_SUCCESS;
            } else if (status != cudaErrorNotReady) {
                NIXL_ERROR << "KVTC: " << cudaGetErrorString(status);
                status_ = NIXL_ERR_BACKEND;
            }
        }
        return status_;
    }

    nixl_status_t
    status() const noexcept override {
        return status_;
    }

    bool
    isCompression() const noexcept override {
        return compress_;
    }

    size_t
    wireBytes() const noexcept override {
        return wireBytes_;
    }

private:
    const kvtcGpuCodec &codec_;
    const bool compress_;
    // Owns the headers an encode copies asynchronously: they must outlive the request's work.
    const std::vector<kvtcChunk> chunks_;
    size_t wireBytes_ = 0;
    cudaEvent_t done_ = nullptr;
    nixl_status_t status_ = NIXL_ERR_NOT_ALLOWED;
};

kvtcGpuCodec::kvtcGpuCodec(const nixl_b_params_t &params) {
    const auto config_path = requiredParam(params, config_path_key);
    const auto rank_id = requiredParam(params, rank_id_key);
    device_ = nixl::getBackendParamDefaulted<int>(params, device_key, 0);
    const auto block_size = nixl::getBackendParamDefaulted<size_t>(params, block_size_key, 256);
    const auto stream_param = params.find(stream_key);
    const bool borrowed = stream_param != params.end() && !stream_param->second.empty();
    const auto handle =
        borrowed ? nixl::getBackendParamOptional<uintptr_t>(params, stream_key).value() : 0;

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
    cudaStream_t header_stream = nullptr;
    throwIfCuda(cudaStreamCreateWithFlags(&header_stream, cudaStreamNonBlocking),
                "header stream creation");
    headerStream_.reset(header_stream);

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

    const auto features = kvtc_num_features(valueConfig_.get());
    const auto sinks = kvtc_sink_tokens(valueConfig_.get());
    if (keyConfig_ &&
        (kvtc_num_features(keyConfig_.get()) != features ||
         kvtc_sink_tokens(keyConfig_.get()) != sinks)) {
        throw std::runtime_error("KVTC: key and value calibrations disagree on geometry");
    }
    if (features == 0 || block_size == 0 || block_size < sinks ||
        features > std::numeric_limits<size_t>::max() / elem_bytes ||
        block_size > std::numeric_limits<size_t>::max() / (features * elem_bytes)) {
        throw std::invalid_argument("KVTC: invalid block geometry");
    }

    const auto plane_bytes = block_size * features * elem_bytes;
    if (keyConfig_ && plane_bytes > std::numeric_limits<size_t>::max() / 2) {
        throw std::invalid_argument("KVTC: decoded block geometry overflows");
    }
    const auto decoded_bytes = keyConfig_ ? 2 * plane_bytes : plane_bytes;
    const auto key_compressed =
        keyConfig_ ? kvtc_compressed_size_in_bytes(keyConfig_.get(), block_size) : 0;
    const auto value_compressed = kvtc_compressed_size_in_bytes(valueConfig_.get(), block_size);
    if (value_compressed == 0 || (keyConfig_ && key_compressed == 0) ||
        key_compressed > std::numeric_limits<size_t>::max() - value_compressed) {
        throw std::runtime_error("KVTC: invalid compressed block geometry");
    }
    compressedBytes_ = key_compressed + value_compressed;
    if (compressedBytes_ > decoded_bytes) {
        throw std::runtime_error("KVTC: compressed block is larger than the decoded block");
    }

    // kvtc_compressed_size_in_bytes is affine in the row count (rows >= sinks).
    const auto plane_size = [sinks](const kvtc_config_t *config) {
        const size_t rows = size_t{sinks} + 1;
        const auto one = kvtc_compressed_size_in_bytes(config, rows);
        const auto two = kvtc_compressed_size_in_bytes(config, rows + 1);
        if (two < one || one < rows * (two - one)) {
            throw std::runtime_error("KVTC: calibration size is not a fixed part plus rows");
        }
        return nixl::kvtc::planeSize{one - rows * (two - one), two - one};
    };
    geometry_.features = features;
    geometry_.sinkTokens = sinks;
    geometry_.blockRows = block_size;
    geometry_.planes = keyConfig_ ? 2 : 1;
    if (keyConfig_) {
        geometry_.key = plane_size(keyConfig_.get());
    }
    geometry_.value = plane_size(valueConfig_.get());
    if (!geometry_.chunksFit()) {
        throw std::runtime_error(
            "KVTC: a row group cannot hold the chunk header and its compressed rows");
    }

    const auto pca = std::max(keyConfig_ ? kvtc_sum_pca_components(keyConfig_.get()) : 0,
                              kvtc_sum_pca_components(valueConfig_.get()));
    if (pca > std::numeric_limits<size_t>::max() / elem_bytes ||
        (pca != 0 && block_size > std::numeric_limits<size_t>::max() / (pca * elem_bytes))) {
        throw std::runtime_error("KVTC: workspace geometry overflows");
    }
    const auto workspace_bytes = std::max<size_t>(block_size * pca * elem_bytes, 1);

    cublas_.reset(kvtc_cublas_create());
    if (!cublas_) {
        throw std::runtime_error("KVTC: kvtc_cublas_create failed");
    }
    void *workspace = nullptr;
    throwIfCuda(cudaMalloc(&workspace, workspace_bytes), "workspace allocation");
    workspace_.reset(workspace);
    void *scratch = nullptr;
    throwIfCuda(cudaMalloc(&scratch, plane_bytes), "scratch allocation");
    scratch_.reset(scratch);
}

kvtcGpuCodec::~kvtcGpuCodec() {
    cudaSetDevice(device_);
    cudaStreamSynchronize(stream_);
}

nixl_b_params_t
kvtcGpuCodec::pluginParams() {
    return {{config_path_key, ""},
            {rank_id_key, ""},
            {device_key, "0"},
            {block_size_key, "256"},
            {stream_key, ""},
            {alignment_key, std::to_string(elem_bytes)},
            {granularity_key, ""}};
}

nixl_b_params_t
kvtcGpuCodec::runtimeParams() const {
    return {{stream_key, std::to_string(reinterpret_cast<uintptr_t>(stream_))},
            {decoded_bytes_key, std::to_string(geometry_.blockBytes())},
            {compressed_bytes_key, std::to_string(compressedBytes_)},
            {alignment_key, std::to_string(bufferAlignment())},
            {granularity_key, std::to_string(geometry_.groupBytes())}};
}

bool
kvtcGpuCodec::validateMemory(const nixlBlobDesc &mem, nixl_mem_t type) const noexcept {
    if (type != memoryType() || mem.addr == 0 || mem.len == 0 ||
        mem.len > std::numeric_limits<uintptr_t>::max() - mem.addr || mem.devId != deviceId()) {
        return false;
    }
    cudaPointerAttributes attributes{};
    const auto status =
        cudaPointerGetAttributes(&attributes, reinterpret_cast<const void *>(mem.addr));
    if (status != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return attributes.type == cudaMemoryTypeDevice &&
        static_cast<uint64_t>(attributes.device) == deviceId();
}

std::unique_ptr<kvtcCodecRequest>
kvtcGpuCodec::prepare(bool compress, std::vector<kvtcChunk> chunks) const {
    return std::make_unique<request>(*this, compress, std::move(chunks));
}

nixl_status_t
kvtcGpuCodec::checkHeaders(const std::vector<kvtcChunk> &chunks) const {
    std::vector<nixl::kvtc::chunkHeader> found(chunks.size());
    bool queued = false;
    auto status = cudaSetDevice(device_);
    for (size_t i = 0; i < chunks.size() && status == cudaSuccess; ++i) {
        if (chunks[i].header) {
            status = cudaMemcpyAsync(&found[i],
                                     chunks[i].packed,
                                     sizeof(found[i]),
                                     cudaMemcpyDeviceToHost,
                                     headerStream_.get());
            queued = true;
        }
    }
    // Wait even after a failed enqueue: earlier copies still write to `found`.
    if (queued) {
        const auto synced = cudaStreamSynchronize(headerStream_.get());
        status = status == cudaSuccess ? synced : status;
    }
    if (status != cudaSuccess) {
        NIXL_ERROR << "KVTC: reading chunk headers failed: " << cudaGetErrorString(status);
        return NIXL_ERR_BACKEND;
    }
    for (size_t i = 0; i < chunks.size(); ++i) {
        if (chunks[i].header && found[i] != *chunks[i].header) {
            NIXL_ERROR << "KVTC: chunk header mismatch in descriptor " << i;
            return NIXL_ERR_MISMATCH;
        }
    }
    return NIXL_SUCCESS;
}

int
kvtcGpuCodec::enqueue(bool compress, const kvtcChunk &chunk) const {
    auto *payload = chunk.packed + (chunk.header ? sizeof(*chunk.header) : 0);
    for (const auto &segment : chunk.layout.segments) {
        const auto *config = segment.key ? keyConfig_.get() : valueConfig_.get();
        auto *plain = chunk.plain + segment.plainOffset;
        auto *packed = payload + segment.packedOffset;
        int rc = 0;
        if (compress) {
            // kvtc_compress overwrites its input, so it runs on a copy and the source stays
            // intact. Scratch and bounce are reused in stream order.
            rc = cudaMemcpyAsync(scratch_.get(),
                                 plain,
                                 segment.rows * geometry_.rowBytes(),
                                 cudaMemcpyDeviceToDevice,
                                 stream_);
            rc = rc ? rc :
                      kvtc_compress(config,
                                    scratch_.get(),
                                    workspace_.get(),
                                    packed,
                                    segment.rows,
                                    segment.seqOffset,
                                    stream_,
                                    cublas_.get());
        } else {
            rc = kvtc_decompress(config,
                                 packed,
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
    if (compress && chunk.header) {
        // On stream_, so the header is ordered with everything else that writes the slot. The
        // copy is from pageable memory; CUDA stages 32 bytes at once and the call does not wait
        // for the stream (measured: microseconds behind 100 ms of queued work).
        return cudaMemcpyAsync(
            chunk.packed, &*chunk.header, sizeof(*chunk.header), cudaMemcpyHostToDevice, stream_);
    }
    return 0;
}

nixl_status_t
kvtcGpuCodec::launch(bool compress, const std::vector<kvtcChunk> &chunks, cudaEvent_t done) const {
    const std::lock_guard lock(launchMutex_);
    if (cudaSetDevice(device_) != cudaSuccess) {
        return NIXL_ERR_BACKEND;
    }
    int rc = 0;
    for (const auto &chunk : chunks) {
        rc = enqueue(compress, chunk);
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
