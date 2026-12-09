/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef NIXL_SRC_PLUGINS_KVTC_KVTC_CPU_CODEC_H
#define NIXL_SRC_PLUGINS_KVTC_KVTC_CPU_CODEC_H

#include "kvtc_codec.h"

#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <utility>

#include <codec.h>

class kvtcCpuCodec final : public kvtcCodec {
public:
    explicit kvtcCpuCodec(const nixl_b_params_t &params, size_t layout_layers);
    ~kvtcCpuCodec() override;

    nixl_mem_t
    memoryType() const noexcept override {
        return DRAM_SEG;
    }

    const nixl::kvtc::layoutGeometry &
    geometry() const noexcept override {
        return geometry_;
    }

    size_t
    bufferAlignment() const noexcept override {
        return kvtc::cpu::workspaceAlignment;
    }

    std::unique_ptr<kvtcCodecRequest>
    prepare(bool compress, nixl_mem_t memory_type, std::vector<kvtcChunk> chunks) const override;

private:
    class request;

    bool
    validateMemoryType(const nixlBlobDesc &mem, nixl_mem_t type) const noexcept override;

    struct workspaceDeleter {
        void
        operator()(std::byte *ptr) const noexcept;
    };

    nixl_status_t
    launch(const std::vector<kvtcChunk> &chunks) const;

    const kvtc::cpu::Codec &
    codec(bool key, bool sinks) const;

    const kvtc::cpu::ExecutionPlan &
    plan(bool key, bool sinks, size_t rows) const;

    nixl::kvtc::layoutGeometry geometry_;
    size_t workspaceBytes_ = 0;
    std::unique_ptr<kvtc::cpu::Codec> keyCodec_;
    std::unique_ptr<kvtc::cpu::Codec> valueCodec_;
    std::unique_ptr<kvtc::cpu::Codec> keyNoSinkCodec_;
    std::unique_ptr<kvtc::cpu::Codec> valueNoSinkCodec_;
    std::unique_ptr<std::byte, workspaceDeleter> workspace_;
    std::unique_ptr<std::byte, workspaceDeleter> layerRows_;
    mutable std::map<std::tuple<bool, bool, size_t>, kvtc::cpu::ExecutionPlan> plans_;
    mutable std::mutex workspaceMutex_;
};

#endif
