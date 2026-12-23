/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "kvtc_cpu_codec.h"

#include <algorithm>
#include <new>
#include <optional>
#include <stdexcept>
#include <utility>

#include <kvtc_config.h>

#include "common/backend.h"
#include "nixl_log.h"

class kvtcCpuCodec::request final : public kvtcCodecRequest {
public:
    request(const kvtcCpuCodec &codec, std::vector<kvtcChunk> chunks)
        : kvtcCodecRequest(true, std::move(chunks)),
          codec_(codec) {}

private:
    nixl_status_t
    start() override {
        return codec_.launch(chunks());
    }

    const kvtcCpuCodec &codec_;
};

kvtcCpuCodec::kvtcCpuCodec(const nixl_b_params_t &params, size_t layout_layers) {
    const auto config_path = nixl::kvtc::param::required(params, nixl::kvtc::param::configPath);
    const auto rank_id = nixl::kvtc::param::required(params, nixl::kvtc::param::rankId);
    const auto block_size =
        nixl::getBackendParamDefaulted<size_t>(params, nixl::kvtc::param::blockSize, 256);

    const auto selected = KvtcConfig::loadFileForRank(config_path, rank_id);
    if (selected.hasArtifact(KvtcConfigSide::Key)) {
        const auto path = selected.archivePath(KvtcConfigSide::Key);
        keyCodec_ = std::make_unique<kvtc::cpu::Codec>(path);
        if (keyCodec_->sinkTokens() != 0) {
            keyNoSinkCodec_ = std::make_unique<kvtc::cpu::Codec>(path);
            keyNoSinkCodec_->setSinkTokens(0);
        }
    }
    const auto value_path = selected.archivePath(KvtcConfigSide::Value);
    valueCodec_ = std::make_unique<kvtc::cpu::Codec>(value_path);
    if (valueCodec_->sinkTokens() != 0) {
        valueNoSinkCodec_ = std::make_unique<kvtc::cpu::Codec>(value_path);
        valueNoSinkCodec_->setSinkTokens(0);
    }

    const nixl::kvtc::calibrationShape value_shape{valueCodec_->numFeatures(),
                                                   valueCodec_->sinkTokens()};
    std::optional<nixl::kvtc::calibrationShape> key_shape;
    if (keyCodec_) {
        key_shape = {{keyCodec_->numFeatures(), keyCodec_->sinkTokens()}};
    }
    geometry_ = nixl::kvtc::makeCodecGeometry(
        value_shape,
        key_shape,
        block_size,
        [this](size_t rows) { return valueCodec_->compressedSizeInBytes(rows); },
        [this](size_t rows) { return keyCodec_->compressedSizeInBytes(rows); },
        [this](size_t rows) {
            return (valueNoSinkCodec_ ? valueNoSinkCodec_ : valueCodec_)
                ->compressedSizeInBytes(rows);
        },
        [this](size_t rows) {
            return (keyNoSinkCodec_ ? keyNoSinkCodec_ : keyCodec_)->compressedSizeInBytes(rows);
        });
    if (layout_layers != 0 && geometry_.features % layout_layers != 0) {
        throw std::invalid_argument("KVTC: calibration layer count does not divide CPU features");
    }
    geometry_.layers = layout_layers;

    for (const auto *codec :
         {keyCodec_.get(), keyNoSinkCodec_.get(), valueCodec_.get(), valueNoSinkCodec_.get()}) {
        if (codec) {
            workspaceBytes_ =
                std::max(workspaceBytes_, codec->compressBounceSizeInBytes(block_size));
        }
    }
    workspace_.reset(static_cast<std::byte *>(::operator new(
        std::max<size_t>(workspaceBytes_, 1), std::align_val_t{kvtc::cpu::workspaceAlignment})));
    if (geometry_.layers) {
        layerRows_.reset(static_cast<std::byte *>(::operator new(
            geometry_.planeBytes(), std::align_val_t{kvtc::cpu::workspaceAlignment})));
    }
}

kvtcCpuCodec::~kvtcCpuCodec() = default;

bool
kvtcCpuCodec::validateMemoryType(const nixlBlobDesc &mem, nixl_mem_t type) const noexcept {
    return type == DRAM_SEG && mem.devId == 0;
}

std::unique_ptr<kvtcCodecRequest>
kvtcCpuCodec::prepare(bool compress, nixl_mem_t, std::vector<kvtcChunk> chunks) const {
    if (!compress) {
        throw std::invalid_argument("KVTC: CPU decompression is not supported");
    }
    return std::make_unique<request>(*this, std::move(chunks));
}

const kvtc::cpu::Codec &
kvtcCpuCodec::codec(bool key, bool sinks) const {
    if (key) {
        return sinks || !keyNoSinkCodec_ ? *keyCodec_ : *keyNoSinkCodec_;
    }
    return sinks || !valueNoSinkCodec_ ? *valueCodec_ : *valueNoSinkCodec_;
}

const kvtc::cpu::ExecutionPlan &
kvtcCpuCodec::plan(bool key, bool sinks, size_t rows) const {
    const auto id = std::tuple{key, sinks, rows};
    auto found = plans_.find(id);
    if (found == plans_.end()) {
        found = plans_.try_emplace(id, codec(key, sinks).prepareCompression(rows)).first;
    }
    return found->second;
}

nixl_status_t
kvtcCpuCodec::launch(const std::vector<kvtcChunk> &chunks) const {
    try {
        const std::lock_guard lock(workspaceMutex_);
        const kvtc::cpu::Bytes workspace{reinterpret_cast<uint8_t *>(workspace_.get()),
                                         workspaceBytes_};
        for (const auto &chunk : chunks) {
            for (const auto &segment : chunk.layout.segments) {
                const auto &side = codec(segment.key, segment.sinks);
                const auto &execution = plan(segment.key, segment.sinks, segment.rows);
                if (execution.workspaceSizeInBytes() > workspaceBytes_ ||
                    side.compressedSizeInBytes(segment.rows) != segment.packedBytes) {
                    throw std::runtime_error("KVTC: CPU segment geometry changed");
                }
                const uint16_t *plain = nullptr;
                if (geometry_.layers) {
                    const auto *anchor = chunk.plain - chunk.layout.anchorOffset;
                    nixl::kvtc::gatherRows(geometry_,
                                           anchor,
                                           chunk.layout.anchorOffset + segment.plainOffset,
                                           segment.rows,
                                           layerRows_.get());
                    plain = reinterpret_cast<const uint16_t *>(layerRows_.get());
                } else {
                    plain = reinterpret_cast<const uint16_t *>(
                        chunk.plain + segment.plainOffset);
                }
                side.compressPrepared(
                    execution,
                    {plain, segment.rows * geometry_.features},
                    workspace,
                    {reinterpret_cast<uint8_t *>(chunk.packed + segment.packedOffset),
                     segment.packedBytes},
                    kvtc::cpu::automaticStride,
                    {},
                    segment.seqOffset);
            }
        }
        return NIXL_SUCCESS;
    }
    catch (const std::exception &error) {
        NIXL_ERROR << "KVTC: CPU compression failed: " << error.what();
        return NIXL_ERR_BACKEND;
    }
}

void
kvtcCpuCodec::workspaceDeleter::operator()(std::byte *ptr) const noexcept {
    ::operator delete(ptr, std::align_val_t{kvtc::cpu::workspaceAlignment});
}
