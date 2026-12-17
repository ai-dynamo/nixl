/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include "mock_backend_engine.h"
#include "gmock_engine.h"

namespace mocks {

MockBackendEngine::MockBackendEngine(const nixlBackendInitParams *init_params)
    : nixlBackendEngine(
          init_params,
          GMockBackendEngine::GetFromParams(init_params->customParams)->capabilities()),
      gmock_backend_engine(GMockBackendEngine::GetFromParams(init_params->customParams)),
      sharedState(1) {
    gmock_backend_engine->observeTraceSink(init_params->traceSink);
}

nixl_status_t
MockBackendEngine::registerMem(const nixlBlobDesc &mem,
                               const nixl_mem_t &nixl_mem,
                               nixlBackendMD *&out) {
    sharedState++;
    return gmock_backend_engine->registerMem(mem, nixl_mem, out);
}

nixl_status_t
MockBackendEngine::deregisterMem(nixlBackendMD *meta) {
    sharedState++;
    return gmock_backend_engine->deregisterMem(meta);
}

nixl_status_t
MockBackendEngine::connect(const std::string &remote_agent) {
    sharedState++;
    return gmock_backend_engine->connect(remote_agent);
}

nixl_status_t
MockBackendEngine::disconnect(const std::string &remote_agent) {
    sharedState++;
    return gmock_backend_engine->disconnect(remote_agent);
}

nixl_status_t
MockBackendEngine::unloadMD(nixlBackendMD *input) {
    sharedState++;
    return gmock_backend_engine->unloadMD(input);
}

nixl_status_t
MockBackendEngine::prepXfer(const nixl_xfer_op_t &operation,
                            const nixl_meta_dlist_t &local,
                            const nixl_meta_dlist_t &remote,
                            const std::string &remote_agent,
                            nixlBackendReqH *&handle,
                            const nixl_opt_b_args_t *opt_args) const {
    assert(sharedState > 0);
    gmock_backend_engine->observeTraceContext(opt_args);
    return gmock_backend_engine->prepXfer(operation, local, remote, remote_agent, handle, opt_args);
}

nixl_status_t
MockBackendEngine::postXfer(const nixl_xfer_op_t &operation,
                            const nixl_meta_dlist_t &local,
                            const nixl_meta_dlist_t &remote,
                            const std::string &remote_agent,
                            nixlBackendReqH *&handle,
                            const nixl_opt_b_args_t *opt_args) const {
    assert(sharedState > 0);
    gmock_backend_engine->observeTraceContext(opt_args);
    return gmock_backend_engine->postXfer(operation, local, remote, remote_agent, handle, opt_args);
}

nixl_status_t
MockBackendEngine::checkXfer(nixlBackendReqH *handle) const {
    assert(sharedState > 0);
    return gmock_backend_engine->checkXfer(handle);
}

nixl_status_t
MockBackendEngine::releaseReqH(nixlBackendReqH *handle) const {
    assert(sharedState > 0);
    return gmock_backend_engine->releaseReqH(handle);
}

nixl_status_t
MockBackendEngine::prepMemView(const nixl_meta_dlist_t &dlist,
                               nixlMemViewH &mvh,
                               const nixl_opt_b_args_t *opt_args) const {
    assert(sharedState > 0);
    return gmock_backend_engine->prepMemView(dlist, mvh, opt_args);
}

void
MockBackendEngine::releaseMemView(nixlMemViewH mvh) const {
    assert(sharedState > 0);
    gmock_backend_engine->releaseMemView(mvh);
}

nixl_status_t
MockBackendEngine::loadRemoteConnInfo(const std::string &remote_agent,
                                      const std::string &remote_conn_info) {
    sharedState++;
    return gmock_backend_engine->loadRemoteConnInfo(remote_agent, remote_conn_info);
}

nixl_status_t
MockBackendEngine::loadRemoteMD(const nixlBlobDesc &input,
                                const nixl_mem_t &nixl_mem,
                                const std::string &remote_agent,
                                nixlBackendMD *&output) {
    sharedState++;
    return gmock_backend_engine->loadRemoteMD(input, nixl_mem, remote_agent, output);
}

nixl_status_t
MockBackendEngine::loadLocalMD(nixlBackendMD *input, nixlBackendMD *&output) {
    sharedState++;
    return gmock_backend_engine->loadLocalMD(input, output);
}

nixl_status_t
MockBackendEngine::getNotifs(notif_list_t &notif_list) {
    sharedState++;
    return gmock_backend_engine->getNotifs(notif_list);
}

nixl_status_t
MockBackendEngine::genNotif(const std::string &remote_agent, const std::string &msg) const {
    assert(sharedState > 0);
    return gmock_backend_engine->genNotif(remote_agent, msg);
}

nixl_status_t
MockBackendEngine::genNotifWithCallback(const std::string &remote_agent,
                                        const std::string &msg,
                                        nixlBackendReqCallback &callback) const {
    assert(sharedState > 0);
    return gmock_backend_engine->genNotifWithCallback(remote_agent, msg, callback);
}

nixl_status_t
MockBackendEngine::queryMem(const nixl_reg_dlist_t &descs,
                            std::vector<nixl_query_resp_t> &resp) const {
    assert(sharedState > 0);
    return gmock_backend_engine->queryMem(descs, resp);
}

nixl_status_t
MockBackendEngine::estimateXferCost(const nixl_xfer_op_t &operation,
                                    const nixl_meta_dlist_t &local,
                                    const nixl_meta_dlist_t &remote,
                                    const std::string &remote_agent,
                                    nixlBackendReqH *const &handle,
                                    std::chrono::microseconds &duration,
                                    std::chrono::microseconds &err_margin,
                                    nixl_cost_t &method,
                                    const nixl_opt_args_t *extra_params) const {
    assert(sharedState > 0);
    return gmock_backend_engine->estimateXferCost(
        operation, local, remote, remote_agent, handle, duration, err_margin, method, extra_params);
}

} // namespace mocks
