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

#ifndef NIXL_SRC_PLUGINS_NVCOMP_NVCOMP_BACKEND_H
#define NIXL_SRC_PLUGINS_NVCOMP_NVCOMP_BACKEND_H

#include <memory>
#include <mutex>
#include <type_traits>
#include <unordered_map>

#include "backend/backend_engine.h"
#include "nvcomp_codec.h"

class nixlNvcompEngine final : public nixlBackendEngine {
public:
    explicit nixlNvcompEngine(const nixlBackendInitParams *init_params);
    ~nixlNvcompEngine() override;

    static nixl_b_params_t
    getPluginParams();

    nixl_mem_list_t
    getSupportedMems() const override;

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
    checkXferEvents(nixlBackendReqH *handle, nixl_xfer_entry_events_t &events) const override;
    nixl_status_t
    releaseReqH(nixlBackendReqH *handle) const override;

private:
    struct initConfig;

    struct streamDeleter {
        void
        operator()(cudaStream_t stream) const noexcept;
    };

    using owned_stream_t = std::unique_ptr<std::remove_pointer_t<cudaStream_t>, streamDeleter>;

    class request;

    explicit nixlNvcompEngine(initConfig config);

    // Member destruction releases requests before the codec and its stream.
    owned_stream_t ownedStream_;
    mutable nixl::nvcomp::codec codec_;
    mutable std::mutex requestsMutex_;
    mutable std::unordered_map<nixlBackendReqH *, std::unique_ptr<request>> requests_;
};

#endif
