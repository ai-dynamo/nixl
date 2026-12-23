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
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/backend.h"
#include "kvtc_permute.h"
#include "nixl_log.h"

namespace {

constexpr size_t elem_bytes = sizeof(uint16_t); // BF16
// The legacy Ops DRAM path presents at most one payload slot to host decompression.
constexpr size_t operations_payload_bytes = 32 * 1024 * 1024;
constexpr size_t storage_write_budget = 256 * 1024 * 1024;
constexpr size_t decode_alignment = 16; // KVTC blocked decoder scratch alignment

class storageDeviceScope {
public:
    explicit storageDeviceScope(int device) {
        status = cudaGetDevice(&previous_);
        if (status == cudaSuccess && previous_ != device) {
            status = cudaSetDevice(device);
            changed_ = status == cudaSuccess;
        }
    }

    ~storageDeviceScope() {
        if (changed_) {
            cudaSetDevice(previous_);
        }
    }

    cudaError_t status;

private:
    int previous_ = 0;
    bool changed_ = false;
};

class storageWriteSession final : public nixl::detail::StorageWriteSession {
public:
    storageWriteSession(int device, size_t bytes, size_t alignment,
                        nixl::detail::StorageRegistrar registrar)
        : device_(device),
          bytes_(bytes),
          alignment_(alignment),
          allocationBytes_(bytes + alignment - 1),
          registrar_(std::move(registrar)) {}

    nixl_status_t
    borrow(uint64_t device, std::shared_ptr<const nixlBasicDesc> &loan) override {
        if (device != static_cast<uint64_t>(device_)) {
            return NIXL_ERR_INVALID_PARAM;
        }
        for (const auto &buffer : buffers_) {
            if (buffer.use_count() == 1) {
                loan = {buffer, &buffer->desc};
                return NIXL_SUCCESS;
            }
        }
        if (buffers_.size() >= std::max(size_t{1}, storage_write_budget / allocationBytes_)) {
            return NIXL_ERR_NOT_ALLOWED;
        }
        const storageDeviceScope scope(device_);
        if (scope.status != cudaSuccess) {
            return NIXL_ERR_BACKEND;
        }
        auto buffer = std::make_shared<allocation>(device_);
        if (cudaMalloc(&buffer->base, allocationBytes_) != cudaSuccess) {
            return NIXL_ERR_BACKEND;
        }
        const auto addr = reinterpret_cast<uintptr_t>(buffer->base);
        const auto aligned = addr + (alignment_ - addr % alignment_) % alignment_;
        buffer->desc = {aligned, bytes_, device};
        const auto status = registrar_(VRAM_SEG, buffer->desc, buffer->registration);
        if (status != NIXL_SUCCESS) {
            return status;
        }
        buffers_.push_back(buffer);
        loan = {buffer, &buffer->desc};
        return NIXL_SUCCESS;
    }

private:
    struct allocation {
        explicit allocation(int device) : device(device) {}

        ~allocation() {
            const storageDeviceScope scope(device);
            registration.reset();
            if (base) {
                cudaFree(base);
            }
        }

        int device;
        void *base = nullptr;
        nixlBasicDesc desc{};
        std::unique_ptr<nixl::detail::StorageRegistration> registration;
    };

    int device_;
    size_t bytes_;
    size_t alignment_;
    size_t allocationBytes_;
    nixl::detail::StorageRegistrar registrar_;
    std::vector<std::shared_ptr<allocation>> buffers_;
};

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
    decodeBatchSize_ = nixl::getBackendParamDefaulted<size_t>(
        params, nixl::kvtc::param::decodeBatchSize, decodeBatchSize_);
    if (decodeBatchSize_ == 0 || decodeBatchSize_ > nixl::kvtc::block_decode_batch_size) {
        throw std::invalid_argument("KVTC: decode_batch_size must be between 1 and 16");
    }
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

    for (const auto *config : {keyConfig_.get(),
                               valueConfig_.get(),
                               keyNoSinkConfig_.get(),
                               valueNoSinkConfig_.get()}) {
        if (!config) {
            continue;
        }
        batchPackedStride_ =
            std::max(batchPackedStride_, kvtc_compressed_size_in_bytes(config, block_size));
        nonAliasBounceBytes_ =
            std::max(nonAliasBounceBytes_,
                     kvtc_decompress_blocks_bounce_size_in_bytes(
                         config, block_size, decodeBatchSize_));
    }
    if (batchPackedStride_ == 0 || nonAliasBounceBytes_ == 0) {
        throw std::runtime_error("KVTC: invalid batch decompression geometry");
    }
    void *batch_packed = nullptr;
    // The packed source for every partition must survive all writes to the caller's buffer.
    // Allow each of the four partitions its own aligned start in the shared allocation.
    throwIfCuda(cudaMalloc(&batch_packed,
                           decodeBatchSize_ * batchPackedStride_ * geometry_.planes + 4 * 255),
                "batch packed allocation");
    batchPacked_.reset(batch_packed);
    // A K/V run typically borrows about half of its whole blocks as scratch. Retain only
    // the earlier plane outputs whose final destinations are in that borrowed span.
    const size_t deferred = geometry_.planes == 2 ? (decodeBatchSize_ + 1) / 2 : 0;
    batchPlainBytes_ = (decodeBatchSize_ + deferred) * geometry_.planeBytes() +
        3 * (decode_alignment - 1);
    void *batch_plain = nullptr;
    throwIfCuda(cudaMalloc(&batch_plain, batchPlainBytes_), "batch output allocation");
    batchPlain_.reset(batch_plain);
    void *batch_offsets = nullptr;
    throwIfCuda(cudaMalloc(&batch_offsets, decodeBatchSize_ * sizeof(uint32_t)),
                "batch offsets allocation");
    batchOffsets_.reset(batch_offsets);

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
            {nixl::kvtc::param::decodeBatchSize, "8"},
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
    params.emplace(nixl::kvtc::param::decodeBatchSize, std::to_string(decodeBatchSize_));
    return params;
}

std::unique_ptr<nixl::detail::StorageWriteSession>
kvtcGpuCodec::openStorageWrite(size_t io_alignment, nixl::detail::StorageRegistrar registrar) const {
    if (io_alignment == 0 || io_alignment - 1 >
            std::numeric_limits<size_t>::max() - geometry_.blockBytes()) {
        return nullptr;
    }
    return std::make_unique<storageWriteSession>(
        device_, geometry_.blockBytes(), io_alignment, std::move(registrar));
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

const kvtc_config_t *
kvtcGpuCodec::segmentConfig(const nixl::kvtc::segment &segment) const noexcept {
    return segment.key ?
        (segment.sinks || !keyNoSinkConfig_ ? keyConfig_.get() : keyNoSinkConfig_.get()) :
        (segment.sinks || !valueNoSinkConfig_ ? valueConfig_.get() : valueNoSinkConfig_.get());
}

int
kvtcGpuCodec::decodeSegment(bool compress,
                            const nixl::kvtc::segment &segment,
                            const std::byte *packed_base,
                            std::byte *plain) const {
    const auto *config = segmentConfig(segment);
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
    if (compress && chunk.storagePadding) {
        return static_cast<int>(cudaMemsetAsync(
            chunk.packed + chunk.layout.wireBytes, 0, chunk.storagePadding, stream_));
    }
    return 0;
}

bool
kvtcGpuCodec::batchEligible(const std::vector<kvtcChunk> &chunks) const noexcept {
    if (chunks.empty() || chunks.size() > decodeBatchSize_) {
        return false;
    }
    const auto expected_segments = geometry_.planes;
    for (const auto &chunk : chunks) {
        if (chunk.layout.segments.size() != expected_segments ||
            plainBytes(chunk) != geometry_.blockBytes() ||
            chunk.layout.anchorOffset % geometry_.blockBytes() != 0 ||
            chunk.layout.wireBytes == 0) {
            return false;
        }
        for (size_t i = 0; i < expected_segments; ++i) {
            const auto &segment = chunk.layout.segments[i];
            if (segment.key != (geometry_.planes == 2 && i == 0) ||
                segment.plainOffset != i * geometry_.planeBytes() ||
                segment.rows != geometry_.blockRows) {
                return false;
            }
            const auto *config = segmentConfig(segment);
            if (!config ||
                segment.packedBytes !=
                    kvtc_compressed_size_in_bytes(config, geometry_.blockRows)) {
                return false;
            }
        }
    }
    return true;
}

int
kvtcGpuCodec::enqueueBatch(const std::vector<kvtcChunk> &chunks, bool alias) const {
    std::array<const kvtcChunk *, nixl::kvtc::block_decode_batch_size> ordered{};
    std::ranges::transform(chunks, ordered.begin(), [](const auto &chunk) { return &chunk; });
    auto ready = std::span<const kvtcChunk *const>(ordered).first(chunks.size());
    if (!alias) {
        return enqueueDecodeRun(ready, false).value_or(cudaErrorInvalidValue);
    }

    const auto address = [](const auto *chunk) { return reinterpret_cast<uintptr_t>(chunk->plain); };
    std::ranges::sort(std::span(ordered).first(chunks.size()), {}, address);
    while (!ready.empty()) {
        size_t count = 1;
        while (count < ready.size() &&
               address(ready[count]) - address(ready[count - 1]) == geometry_.blockBytes()) {
            ++count;
        }
        // No bytes from a gap belong to this decode (storage may still be writing them).
        while (count > 0) {
            const auto rc = enqueueDecodeRun(ready.first(count), true);
            if (rc) {
                if (*rc != 0) {
                    return *rc;
                }
                ready = ready.subspan(count);
                break;
            }
            --count;
        }
        if (count == 0) {
            return cudaErrorInvalidValue;
        }
    }
    return 0;
}

std::optional<int>
kvtcGpuCodec::enqueueDecodeRun(std::span<const kvtcChunk *const> chunks, bool alias) const {
    struct item {
        const kvtcChunk *chunk;
        const nixl::kvtc::segment *segment;
    };
    constexpr auto max_batch = nixl::kvtc::block_decode_batch_size;
    struct partition {
        std::array<item, max_batch> items;
        size_t count = 0;
        size_t held = 0;
        size_t stride = 0;
        const kvtc_config_t *config = nullptr;
        std::byte *packed = nullptr;
        std::byte *plain = nullptr;
    };
    std::array<partition, 4> partitions{};
    for (const auto *chunk : chunks) {
        for (const auto &segment : chunk->layout.segments) {
            auto &part = partitions[(segment.key ? 2 : 0) + (segment.sinks ? 1 : 0)];
            part.items[part.count++] = {chunk, &segment};
        }
    }

    auto *borrowed = chunks.front()->plain;
    const auto base = reinterpret_cast<uintptr_t>(borrowed);
    const auto plane_bytes = geometry_.planeBytes();
    size_t bounce_bytes = 0;
    partition *last = nullptr;
    for (auto &part : partitions) {
        if (part.count != 0) {
            last = &part;
            part.config = segmentConfig(*part.items[0].segment);
            part.stride = part.items[0].segment->packedBytes;
            bounce_bytes = std::max(bounce_bytes,
                                    kvtc_decompress_blocks_bounce_size_in_bytes(
                                        part.config, geometry_.blockRows, part.count));
        }
    }
    // A singleton with no eligible aligned span can use the existing ordinary decode workspace.
    // This also preserves the looser alignment accepted by the direct KVTC API.
    const bool ordinary = alias && (base % decode_alignment != 0 ||
                                    bounce_bytes > chunks.size() * geometry_.blockBytes());
    if (ordinary && chunks.size() != 1) {
        return std::nullopt;
    }

    auto *plain = static_cast<std::byte *>(batchPlain_.get());
    size_t retained = 0;
    for (auto &part : partitions) {
        if (part.count == 0) {
            continue;
        }
        const auto start = (retained + decode_alignment - 1) & ~(decode_alignment - 1);
        if (start + part.count * plane_bytes > batchPlainBytes_) {
            return std::nullopt;
        }
        part.plain = plain + start;
        if (alias && !ordinary && &part != last) {
            // Sorted by address, so outputs within the borrowed prefix are also a prefix
            // of this partition's decoder output. Leave them in place, without another copy.
            while (part.held < part.count) {
                const auto &[chunk, segment] = part.items[part.held];
                const auto dest = reinterpret_cast<uintptr_t>(chunk->plain) + segment->plainOffset;
                if (dest - base >= bounce_bytes) {
                    break;
                }
                ++part.held;
            }
            if (part.held != 0) {
                retained = start + part.held * plane_bytes;
            }
        }
    }

    void *bounce = borrowed;
    if (!alias) {
        if (bounce_bytes > nonAliasBounceBytes_) {
            return cudaErrorInvalidValue;
        }
        if (!nonAliasBounce_) {
            const auto status = cudaMalloc(&bounce, nonAliasBounceBytes_);
            if (status != cudaSuccess) {
                return status;
            }
            nonAliasBounce_.reset(bounce);
        }
        bounce = nonAliasBounce_.get();
    }
    auto *packed = static_cast<std::byte *>(batchPacked_.get());
    auto *device_offsets = static_cast<uint32_t *>(batchOffsets_.get());
    size_t packed_end = 0;
    // A later partition's input can live in the output range of an earlier partition (notably
    // both K and V blobs can land in the K plane). Gather them all before borrowing or scattering.
    for (auto &part : partitions) {
        if (part.count == 0) {
            continue;
        }
        packed_end = (packed_end + 255) & ~size_t{255};
        part.packed = packed + packed_end;
        for (size_t i = 0; i < part.count; ++i) {
            const auto &[chunk, segment] = part.items[i];
            const auto status = cudaMemcpyAsync(part.packed + i * part.stride,
                                                chunk->packed + segment->packedOffset,
                                                segment->packedBytes,
                                                cudaMemcpyDeviceToDevice,
                                                stream_);
            if (status != cudaSuccess) {
                return static_cast<int>(status);
            }
        }
        packed_end += part.count * part.stride;
    }

    const auto scatter = [&](const partition &part, size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            const auto &[chunk, segment] = part.items[i];
            auto *rows = part.plain + i * plane_bytes;
            const auto status = geometry_.layers ?
                copyLayers(false, *chunk, *segment, rows) :
                cudaMemcpyAsync(chunk->plain + segment->plainOffset,
                                rows,
                                plane_bytes,
                                cudaMemcpyDeviceToDevice,
                                stream_);
            if (status != cudaSuccess) {
                return status;
            }
        }
        return cudaSuccess;
    };
    for (const auto &part : partitions) {
        if (part.count == 0) {
            continue;
        }
        int rc;
        if (ordinary) {
            rc = kvtc_decompress(part.config,
                                 part.packed,
                                 workspace_.get(),
                                 part.plain,
                                 geometry_.blockRows,
                                 part.items[0].segment->seqOffset,
                                 stream_,
                                 cublas_.get());
        } else {
            std::array<uint32_t, max_batch> offsets{};
            for (size_t i = 0; i < part.count; ++i) {
                offsets[i] = part.items[i].segment->seqOffset;
            }
            rc = static_cast<int>(nixl::kvtc::uploadBlockSequenceOffsets(
                device_offsets, offsets, part.count, stream_));
            if (rc == 0) {
                rc = kvtc_decompress_blocks(part.config,
                                            part.packed,
                                            bounce,
                                            bounce_bytes,
                                            part.plain,
                                            geometry_.blockRows,
                                            part.count,
                                            part.stride,
                                            device_offsets,
                                            stream_,
                                            cublas_.get());
            }
        }
        if (rc != 0) {
            return rc;
        }
        const auto status = scatter(part, part.held, part.count);
        if (status != cudaSuccess) {
            return status;
        }
    }
    // Stream order keeps the borrowed span untouched until the last decoder is done with it.
    for (const auto &part : partitions) {
        const auto status = scatter(part, 0, part.held);
        if (status != cudaSuccess) {
            return status;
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
    const bool alias = !chunks.empty() && chunks.front().plain == chunks.front().packed;
    const bool batch = !compress && !host_bounce && batchEligible(chunks);
    if (alias && !batch) {
        return NIXL_ERR_INVALID_PARAM; // Never fall back to decode directly from an aliased input.
    }
    if (batch && (alias || chunks.size() > 1)) {
        rc = enqueueBatch(chunks, alias);
    } else {
        for (const auto &chunk : chunks) {
            rc = host_bounce ? enqueueHostDecompress(chunk) : enqueue(compress, chunk);
            if (rc != 0) {
                break;
            }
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
