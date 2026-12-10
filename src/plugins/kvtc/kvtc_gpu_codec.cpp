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
#include "kvtc_permute.h"
#include "nixl_log.h"

namespace {

constexpr size_t elem_bytes = sizeof(uint16_t); // BF16
// The operations runtime never presents a codec payload larger than one slot.
constexpr size_t operations_payload_bytes = 32 * 1024 * 1024;

size_t
queryLayoutLayers(const kvtc_config_t *key, const kvtc_config_t *value) {
    kvtc_input_layout_v1_t value_layout{};
    if (!kvtc_get_input_layout_v1(value, &value_layout)) {
        throw std::invalid_argument(
            "KVTC: layer_major requires input_layout.json in the calibration archive");
    }
    if (value_layout.num_layers == 0 || !value_layout.layer_ids ||
        value_layout.full_tokens_per_codec_row != 1) {
        throw std::invalid_argument(
            "KVTC: layer_major requires nonzero layers and one full token per codec row");
    }
    if (!key) {
        if (value_layout.kind != KVTC_INPUT_MLA_LATENT) {
            throw std::invalid_argument(
                "KVTC: a value-only layer_major calibration must describe MLA latent input");
        }
        return value_layout.num_layers;
    }

    kvtc_input_layout_v1_t key_layout{};
    if (!kvtc_get_input_layout_v1(key, &key_layout)) {
        throw std::invalid_argument(
            "KVTC: layer_major requires key input_layout.json in the calibration archive");
    }
    const bool matching_layers = key_layout.layer_ids &&
        key_layout.num_layers == value_layout.num_layers &&
        key_layout.layer_id_space == value_layout.layer_id_space &&
        key_layout.calibration_pp_rank == value_layout.calibration_pp_rank &&
        key_layout.calibration_tp_rank == value_layout.calibration_tp_rank &&
        std::equal(key_layout.layer_ids,
                   key_layout.layer_ids + key_layout.num_layers,
                   value_layout.layer_ids);
    if (key_layout.kind != KVTC_INPUT_MHA_KEY ||
        value_layout.kind != KVTC_INPUT_MHA_VALUE ||
        key_layout.full_tokens_per_codec_row != 1 || !matching_layers ||
        key_layout.num_kv_heads != value_layout.num_kv_heads ||
        key_layout.head_dim != value_layout.head_dim) {
        throw std::invalid_argument(
            "KVTC: key and value layer_major calibration layouts are incompatible");
    }
    return value_layout.num_layers;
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
            nixl_mem_t memory_type,
            std::vector<kvtcChunk> chunks)
        : kvtcCodecRequest(compress, std::move(chunks)),
          codec_(codec) {
        throwIfCuda(cudaSetDevice(codec_.device_), "select event device");
        if (!compress && memory_type == DRAM_SEG) {
            if (!codec_.h2dStream_) {
                throw std::invalid_argument("KVTC: host decompression bounce is unavailable");
            }
            for (auto &chunk : this->chunks()) {
                cudaPointerAttributes attributes{};
                throwIfCuda(cudaPointerGetAttributes(&attributes, chunk.plain),
                            "query pinned output");
                if (attributes.type != cudaMemoryTypeHost || !attributes.devicePointer) {
                    throw std::invalid_argument(
                        "KVTC: GPU decompression requires CUDA-pinned DRAM output");
                }
                if (chunk.layout.wireBytes > codec_.packedBounceBytes_ ||
                    codec_.plainBytes(chunk) > codec_.plainStageBytes_) {
                    throw std::invalid_argument(
                        "KVTC: compressed chunk exceeds host decompression bounce");
                }
            }
            hostBounce_ = true;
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
        return codec_.launch(isCompression(), chunks(), hostBounce_, done_);
    }

    const kvtcGpuCodec &codec_;
    bool hostBounce_ = false;
    cudaEvent_t done_ = nullptr;
};

kvtcGpuCodec::kvtcGpuCodec(const nixl_b_params_t &params, decompressionMemory memory) {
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
    throwIfCuda(cudaDeviceGetAttribute(&smCount_, cudaDevAttrMultiProcessorCount, device_),
                "multiprocessor count");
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
    const auto no_sink_copy = [](const config_ptr &source) {
        config_ptr copy;
        if (source && kvtc_sink_tokens(source.get()) != 0) {
            copy.reset(kvtc_config_shallow_copy(source.get()));
            if (!copy || kvtc_config_set_sink_tokens(copy.get(), 0) != 0) {
                throw std::runtime_error("KVTC: failed to create zero-sink calibration view");
            }
        }
        return copy;
    };
    keyNoSinkConfig_ = no_sink_copy(keyConfig_);
    valueNoSinkConfig_ = no_sink_copy(valueConfig_);
    const auto *key_no_sink =
        keyNoSinkConfig_ ? keyNoSinkConfig_.get() : keyConfig_.get();
    const auto *value_no_sink =
        valueNoSinkConfig_ ? valueNoSinkConfig_.get() : valueConfig_.get();
    geometry_ = nixl::kvtc::makeCodecGeometry(
        value_shape,
        key_shape,
        block_size,
        [this](size_t rows) { return kvtc_compressed_size_in_bytes(valueConfig_.get(), rows); },
        [this](size_t rows) { return kvtc_compressed_size_in_bytes(keyConfig_.get(), rows); },
        [value_no_sink](size_t rows) {
            return kvtc_compressed_size_in_bytes(value_no_sink, rows);
        },
        [key_no_sink](size_t rows) {
            return kvtc_compressed_size_in_bytes(key_no_sink, rows);
        });
    if (nixl::kvtc::param::layerMajorLayout(params)) {
        geometry_.layers = queryLayoutLayers(keyConfig_.get(), valueConfig_.get());
        if (geometry_.features % geometry_.layers != 0) {
            throw std::invalid_argument(
                "KVTC: calibration layer count does not divide codec features");
        }
    }

    if (memory == decompressionMemory::DRAM) {
        packedBounceBytes_ = geometry_.compressedBytesBound(operations_payload_bytes);
        plainStageBytes_ = operations_payload_bytes;
        if (packedBounceBytes_ == 0) {
            throw std::runtime_error("KVTC: invalid host decompression staging geometry");
        }
        for (auto *stream : {&h2dStream_, &d2hStream_}) {
            cudaStream_t created = nullptr;
            throwIfCuda(cudaStreamCreateWithFlags(&created, cudaStreamNonBlocking),
                        "copy stream creation");
            stream->reset(created);
        }
        for (auto &slot : slots_) {
            void *packed = nullptr;
            throwIfCuda(cudaMalloc(&packed, packedBounceBytes_), "packed bounce allocation");
            slot.packed.reset(packed);
            void *plain = nullptr;
            throwIfCuda(cudaMalloc(&plain, plainStageBytes_), "plain stage allocation");
            slot.plain.reset(plain);
            for (auto *event : {&slot.h2dDone, &slot.computeDone, &slot.d2hDone}) {
                throwIfCuda(cudaEventCreateWithFlags(event, cudaEventDisableTiming),
                            "slot event creation");
            }
        }
    }

    const auto workspace_size = [block_size](const kvtc_config_t *config) {
        const auto compression = kvtc_compress_bounce_size_in_bytes(config, block_size);
        if (compression == 0) {
            throw std::runtime_error("KVTC: invalid compression workspace geometry");
        }
        return std::max(compression, kvtc_decompress_bounce_size_in_bytes(config, block_size));
    };
    auto workspace_bytes = workspace_size(valueConfig_.get());
    for (const auto *config : {keyConfig_.get(),
                               keyNoSinkConfig_.get(),
                               valueNoSinkConfig_.get()}) {
        if (config) {
            workspace_bytes = std::max(workspace_bytes, workspace_size(config));
        }
    }

    cublas_.reset(kvtc_cublas_create());
    if (!cublas_) {
        throw std::runtime_error("KVTC: kvtc_cublas_create failed");
    }
    void *workspace = nullptr;
    throwIfCuda(cudaMalloc(&workspace, workspace_bytes), "workspace allocation");
    workspace_.reset(workspace);
    if (geometry_.layers) {
        void *rows = nullptr; // a segment never leaves its plane
        throwIfCuda(cudaMalloc(&rows, geometry_.planeBytes()), "layer-major rows allocation");
        layerRows_.reset(rows);
    }
}

kvtcGpuCodec::~kvtcGpuCodec() {
    cudaSetDevice(device_);
    cudaStreamSynchronize(stream_);
    for (auto &slot : slots_) {
        if (slot.h2dDone) {
            cudaEventSynchronize(slot.d2hDone);
            cudaEventDestroy(slot.h2dDone);
            cudaEventDestroy(slot.computeDone);
            cudaEventDestroy(slot.d2hDone);
        }
    }
}

nixl_b_params_t
kvtcGpuCodec::pluginParams() {
    return {{nixl::kvtc::param::configPath, ""},
            {nixl::kvtc::param::rankId, ""},
            {nixl::kvtc::param::cudaDevice, "0"},
            {nixl::kvtc::param::blockSize, "256"},
            {nixl::kvtc::param::cudaStream, ""},
            {nixl::kvtc::param::kvLayout, nixl::kvtc::param::layerMajor},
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

size_t
kvtcGpuCodec::plainBytes(const kvtcChunk &chunk) const {
    const auto &last = chunk.layout.segments.back();
    return last.plainOffset + last.rows * geometry_.rowBytes();
}

int
kvtcGpuCodec::decodeSegment(bool compress,
                            const nixl::kvtc::segment &segment,
                            const std::byte *packed_base,
                            std::byte *plain) const {
    const auto *config = segment.key ?
        (segment.sinks || !keyNoSinkConfig_ ? keyConfig_.get() : keyNoSinkConfig_.get()) :
        (segment.sinks || !valueNoSinkConfig_ ? valueConfig_.get() : valueNoSinkConfig_.get());
    const auto *packed = packed_base + segment.packedOffset;
    if (compress) {
        return kvtc_compress(config,
                             plain,
                             workspace_.get(),
                             const_cast<std::byte *>(packed),
                             segment.rows,
                             segment.seqOffset,
                             stream_,
                             cublas_.get());
    }
    return kvtc_decompress(config,
                           packed,
                           workspace_.get(),
                           plain,
                           segment.rows,
                           segment.seqOffset,
                           stream_,
                           cublas_.get());
}

// Layer-major chunk: gathers/scatters all layers with one kernel launch.
cudaError_t
kvtcGpuCodec::copyLayers(bool gather,
                         const kvtcChunk &chunk,
                         const nixl::kvtc::segment &segment,
                         std::byte *rows) const {
    auto *anchor = chunk.plain - chunk.layout.anchorOffset;
    const size_t logical = chunk.layout.anchorOffset + segment.plainOffset;
    auto *physical = anchor + nixl::kvtc::layerMajorOffset(geometry_, logical, 0);
    return nixl::kvtc::permuteLayerRows(gather,
                                        physical,
                                        rows,
                                        segment.rows,
                                        geometry_.blockRows,
                                        geometry_.layers,
                                        geometry_.features / geometry_.layers,
                                        smCount_,
                                        stream_);
}

int
kvtcGpuCodec::enqueue(bool compress, const kvtcChunk &chunk) const {
    auto *rows = static_cast<std::byte *>(layerRows_.get());
    for (const auto &segment : chunk.layout.segments) {
        int rc = 0;
        if (!geometry_.layers) {
            rc = decodeSegment(compress, segment, chunk.packed, chunk.plain + segment.plainOffset);
        } else if (compress) {
            rc = copyLayers(true, chunk, segment, rows);
            rc = rc ? rc : decodeSegment(true, segment, chunk.packed, rows);
        } else {
            rc = decodeSegment(false, segment, chunk.packed, rows);
            rc = rc ? rc : copyLayers(false, chunk, segment, rows);
        }
        if (rc != 0) {
            return rc;
        }
    }
    return 0;
}

// Each segment is copied in, decoded and copied out on its own, so the copies of one segment
// overlap the decode of its neighbours. The slot's events are re-recorded per segment; every
// wait is enqueued right after its record, so it binds to that segment's record.
int
kvtcGpuCodec::enqueueHostDecompress(const kvtcChunk &chunk) const {
    auto &slot = slots_[nextSlot_];
    nextSlot_ = (nextSlot_ + 1) % slots_.size();
    const auto &segments = chunk.layout.segments;
    auto *packed_stage = static_cast<std::byte *>(slot.packed.get());
    auto *plain_stage = static_cast<std::byte *>(slot.plain.get());
    cudaError_t status = cudaSuccess;
    for (size_t i = 0; i < segments.size() && status == cudaSuccess; ++i) {
        const auto &segment = segments[i];
        if (i == 0) {
            status = cudaStreamWaitEvent(h2dStream_.get(), slot.computeDone, 0);
        }
        if (status == cudaSuccess) {
            status = cudaMemcpyAsync(packed_stage + segment.packedOffset,
                                     chunk.packed + segment.packedOffset,
                                     segment.packedBytes,
                                     cudaMemcpyHostToDevice,
                                     h2dStream_.get());
        }
        if (status == cudaSuccess) {
            status = cudaEventRecord(slot.h2dDone, h2dStream_.get());
        }
        if (status == cudaSuccess) {
            status = cudaStreamWaitEvent(stream_, slot.h2dDone, 0);
        }
        if (status == cudaSuccess && i == 0) {
            status = cudaStreamWaitEvent(stream_, slot.d2hDone, 0);
        }
        if (status != cudaSuccess) {
            break;
        }
        const int rc =
            decodeSegment(false, segment, packed_stage, plain_stage + segment.plainOffset);
        if (rc != 0) {
            return rc;
        }
        status = cudaEventRecord(slot.computeDone, stream_);
        if (status == cudaSuccess) {
            status = cudaStreamWaitEvent(d2hStream_.get(), slot.computeDone, 0);
        }
        if (status == cudaSuccess) {
            if (!geometry_.layers) {
                status = cudaMemcpyAsync(chunk.plain + segment.plainOffset,
                                         plain_stage + segment.plainOffset,
                                         segment.rows * geometry_.rowBytes(),
                                         cudaMemcpyDeviceToHost,
                                         d2hStream_.get());
            } else {
                auto *anchor = chunk.plain - chunk.layout.anchorOffset;
                const size_t logical = chunk.layout.anchorOffset + segment.plainOffset;
                const size_t layer_bytes = geometry_.layerBytes();
                const size_t row_bytes = geometry_.rowBytes();
                for (size_t layer = 0;
                     layer < geometry_.layers && status == cudaSuccess;
                     ++layer) {
                    auto *destination =
                        anchor + nixl::kvtc::layerMajorOffset(geometry_, logical, layer);
                    auto *source =
                        plain_stage + segment.plainOffset + layer * layer_bytes;
                    status = cudaMemcpy2DAsync(destination,
                                               layer_bytes,
                                               source,
                                               row_bytes,
                                               layer_bytes,
                                               segment.rows,
                                               cudaMemcpyDeviceToHost,
                                               d2hStream_.get());
                }
            }
        }
    }
    if (status == cudaSuccess) {
        status = cudaEventRecord(slot.d2hDone, d2hStream_.get());
    }
    return static_cast<int>(status);
}

nixl_status_t
kvtcGpuCodec::launch(bool compress,
                     const std::vector<kvtcChunk> &chunks,
                     bool host_bounce,
                     cudaEvent_t done) const {
    const std::lock_guard lock(launchMutex_);
    if (cudaSetDevice(device_) != cudaSuccess) {
        return NIXL_ERR_BACKEND;
    }
    int rc = 0;
    for (const auto &chunk : chunks) {
        rc = host_bounce ? enqueueHostDecompress(chunk) : enqueue(compress, chunk);
        if (rc != 0) {
            break;
        }
    }
    if (rc == 0) {
        rc = cudaEventRecord(done, host_bounce ? d2hStream_.get() : stream_);
    }
    if (rc != 0) {
        NIXL_ERROR << "KVTC: launch failed: " << cudaGetErrorString(static_cast<cudaError_t>(rc));
        cudaStreamSynchronize(stream_);
        if (host_bounce) {
            cudaStreamSynchronize(h2dStream_.get());
            cudaStreamSynchronize(d2hStream_.get());
        }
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
