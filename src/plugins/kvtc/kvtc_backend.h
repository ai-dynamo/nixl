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


#ifndef NIXL_SRC_PLUGINS_KVTC_KVTC_BACKEND_H
#define NIXL_SRC_PLUGINS_KVTC_KVTC_BACKEND_H

#include <memory>
#include <mutex>
#include <unordered_map>

#include "backend/backend_engine.h"
#include "codec_storage.h"
#include "kvtc_codec.h"

// Local-only KV-cache transform. WRITE uses the selected CPU or GPU compressor. READ uses GPU
// decompression; CPU-compressed data is staged in DRAM and decoded into pinned DRAM. Without
// base_addr each descriptor is exactly one KV block; with base_addr it is any whole number of
// row groups of a KV buffer (kvtc_layout.h).
class nixlKvtcEngine final : public nixlBackendEngine, public nixl::detail::StorageCodec {
public:
    explicit nixlKvtcEngine(const nixlBackendInitParams *init_params);
    ~nixlKvtcEngine() override;

    static nixl_b_params_t
    getPluginParams();

    nixl_mem_list_t
    getSupportedMems() const override;

    size_t
    storageBlockBytes(nixl_mem_t memory) const noexcept override;
    std::unique_ptr<nixl::detail::StorageWriteSession>
    openStorageWrite(size_t io_alignment, nixl::detail::StorageRegistrar registrar) const override;
    void
    setStorageWriteParams(size_t io_alignment, nixl_blob_t &params) const override;
    void
    setStorageReadParams(std::span<const size_t> wire_bytes, nixl_blob_t &params) const override;

    nixl_status_t
    registerMem(const nixlBlobDesc &mem, const nixl_mem_t &type, nixlBackendMD *&out) override;
    nixl_status_t
    deregisterMem(nixlBackendMD *meta) override;

    nixl_status_t
    connect(const std::string &remote_agent) override;
    nixl_status_t
    disconnect(const std::string &remote_agent) override;
    nixl_status_t
    loadLocalMD(nixlBackendMD *input, nixlBackendMD *&output) override;
    nixl_status_t
    unloadMD(nixlBackendMD *input) override;

    nixl_status_t
    prepXfer(const nixl_xfer_op_t &operation,
             const nixl_meta_dlist_t &local,
             const nixl_meta_dlist_t &remote,
             const std::string &remote_agent,
             nixlBackendReqH *&handle,
             const nixl_opt_b_args_t *opt_args) const override;
    nixl_status_t
    postXfer(const nixl_xfer_op_t &operation,
             const nixl_meta_dlist_t &local,
             const nixl_meta_dlist_t &remote,
             const std::string &remote_agent,
             nixlBackendReqH *&handle,
             const nixl_opt_b_args_t *opt_args) const override;
    nixl_status_t
    checkXfer(nixlBackendReqH *handle) const override;
    nixl_status_t
    releaseReqH(nixlBackendReqH *handle) const override;
    nixl_status_t
    checkXferEvents(nixlBackendReqH *handle, nixl_xfer_entry_events_t &events) const override;

private:
    struct initConfig;

    explicit nixlKvtcEngine(initConfig config);

    // Members are destroyed in reverse order: requests before their codecs.
    std::shared_ptr<kvtcCodec> compressor_;
    std::shared_ptr<kvtcCodec> decompressor_;
    mutable std::mutex requestsMutex_;
    mutable std::unordered_map<nixlBackendReqH *, std::unique_ptr<kvtcCodecRequest>> requests_;
};

#endif
