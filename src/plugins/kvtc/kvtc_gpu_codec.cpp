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
    request(const kvtcGpuCodec &codec,
            bool compress,
            uint32_t offset,
            std::vector<kvtcBufferPair> blocks)
        : codec_(codec),
          compress_(compress),
          offset_(offset),
          blocks_(std::move(blocks)) {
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
        status_ = codec_.launch(compress_, offset_, blocks_, done_);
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
    blockCount() const noexcept override {
        return blocks_.size();
    }

private:
    const kvtcGpuCodec &codec_;
    const bool compress_;
    const uint32_t offset_;
    const std::vector<kvtcBufferPair> blocks_;
    cudaEvent_t done_ = nullptr;
    nixl_status_t status_ = NIXL_ERR_NOT_ALLOWED;
};

kvtcGpuCodec::kvtcGpuCodec(const nixl_b_params_t &params) {
    const auto config_path = requiredParam(params, config_path_key);
    const auto rank_id = requiredParam(params, rank_id_key);
    device_ = nixl::getBackendParamDefaulted<int>(params, device_key, 0);
    blockSize_ = nixl::getBackendParamDefaulted<size_t>(params, block_size_key, 256);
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
    if (features == 0 || blockSize_ == 0 || blockSize_ < sinks ||
        features > std::numeric_limits<size_t>::max() / elem_bytes ||
        blockSize_ > std::numeric_limits<size_t>::max() / (features * elem_bytes)) {
        throw std::invalid_argument("KVTC: invalid block geometry");
    }

    decodedHalfBytes_ = blockSize_ * features * elem_bytes;
    if (keyConfig_ && decodedHalfBytes_ > std::numeric_limits<size_t>::max() / 2) {
        throw std::invalid_argument("KVTC: decoded block geometry overflows");
    }
    decodedBytes_ = keyConfig_ ? 2 * decodedHalfBytes_ : decodedHalfBytes_;
    keyCompressedBytes_ =
        keyConfig_ ? kvtc_compressed_size_in_bytes(keyConfig_.get(), blockSize_) : 0;
    const auto value_compressed = kvtc_compressed_size_in_bytes(valueConfig_.get(), blockSize_);
    if (value_compressed == 0 || (keyConfig_ && keyCompressedBytes_ == 0) ||
        keyCompressedBytes_ > std::numeric_limits<size_t>::max() - value_compressed) {
        throw std::runtime_error("KVTC: invalid compressed block geometry");
    }
    compressedBytes_ = keyCompressedBytes_ + value_compressed;
    if (compressedBytes_ > decodedBytes_) {
        throw std::runtime_error("KVTC: compressed block is larger than the decoded block");
    }

    const auto pca = std::max(keyConfig_ ? kvtc_sum_pca_components(keyConfig_.get()) : 0,
                              kvtc_sum_pca_components(valueConfig_.get()));
    if (pca > std::numeric_limits<size_t>::max() / elem_bytes ||
        (pca != 0 && blockSize_ > std::numeric_limits<size_t>::max() / (pca * elem_bytes))) {
        throw std::runtime_error("KVTC: workspace geometry overflows");
    }
    const auto workspace_bytes = std::max<size_t>(blockSize_ * pca * elem_bytes, 1);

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
            {decoded_bytes_key, std::to_string(decodedBytes_)},
            {compressed_bytes_key, std::to_string(compressedBytes_)},
            {alignment_key, std::to_string(bufferAlignment())},
            {granularity_key, std::to_string(decodedBytes_)}};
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
kvtcGpuCodec::prepare(bool compress, uint32_t offset, std::vector<kvtcBufferPair> blocks) const {
    return std::make_unique<request>(*this, compress, offset, std::move(blocks));
}

nixl_status_t
kvtcGpuCodec::launch(bool compress,
                     uint32_t offset,
                     const std::vector<kvtcBufferPair> &blocks,
                     cudaEvent_t done) const {
    const std::lock_guard lock(launchMutex_);
    if (cudaSetDevice(device_) != cudaSuccess) {
        return NIXL_ERR_BACKEND;
    }
    auto *bounce = workspace_.get();
    int rc = 0;
    for (const auto &block : blocks) {
        auto *plain_value = block.plain + (keyConfig_ ? decodedHalfBytes_ : 0);
        auto *packed_value = block.packed + keyCompressedBytes_;
        if (compress) {
            if (keyConfig_) {
                rc = kvtc_compress(keyConfig_.get(),
                                   block.plain,
                                   bounce,
                                   block.packed,
                                   blockSize_,
                                   offset,
                                   stream_,
                                   cublas_.get());
            }
            rc = rc ? rc :
                      kvtc_compress(valueConfig_.get(),
                                    plain_value,
                                    bounce,
                                    packed_value,
                                    blockSize_,
                                    offset,
                                    stream_,
                                    cublas_.get());
        } else {
            if (keyConfig_) {
                rc = kvtc_decompress(keyConfig_.get(),
                                     block.packed,
                                     bounce,
                                     block.plain,
                                     blockSize_,
                                     offset,
                                     stream_,
                                     cublas_.get());
            }
            rc = rc ? rc :
                      kvtc_decompress(valueConfig_.get(),
                                      packed_value,
                                      bounce,
                                      plain_value,
                                      blockSize_,
                                      offset,
                                      stream_,
                                      cublas_.get());
        }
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
