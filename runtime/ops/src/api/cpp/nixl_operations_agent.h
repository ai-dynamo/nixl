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
/**
 * @file nixl_operations_agent.h
 * @brief nixlOperationsAgent - transfers made of an operation list (e.g. compress, transfer,
 *        decompress), executed through a nixlAgent owned by the caller.
 */
#ifndef NIXL_RUNTIME_OPS_SRC_API_CPP_NIXL_OPERATIONS_AGENT_H
#define NIXL_RUNTIME_OPS_SRC_API_CPP_NIXL_OPERATIONS_AGENT_H

#include "nixl.h"
#include "nixl_operations_agent_types.h"

#include <memory>
#include <optional>
#include <span>
#include <string>

class nixlOperationsAgentData;

/**
 * @class nixlOperationsAgent
 * @brief Executes transfers made of an operation list (nixlOperationsOptArgs::ops) through a
 *        nixlAgent owned by the caller. The operation list describes which transforms to apply
 *        and where data moves.
 *
 * Only descriptor list preparation, transfers, and notifications go through this class.
 * Backends, memory registration, metadata, connections, and genNotif stay on the nixlAgent.
 */
class nixlOperationsAgent {
public:
    /**
     * @brief  Attach an operations agent to cfg.agent.
     *
     * The application creates its transport and codec backends on cfg.agent and supplies
     * the codec handles in cfg.backends. This object borrows the agent and the handles for
     * its lifetime. Create this object before exchanging metadata with peers so it can
     * receive protocol notifications. With cfg.useProgThread, the nixlAgent must use a
     * thread-safe syncMode. A nixlAgent has at most one operations agent.
     *
     * @param  cfg  Operations agent configuration
     * @throw  std::runtime_error if cfg.agent is null or attachment fails
     */
    explicit nixlOperationsAgent(const nixlOperationsAgentConfig &cfg);

    /**
     * @brief  Detach from the owning nixlAgent after releasing requests and prepared lists.
     */
    ~nixlOperationsAgent();

    nixlOperationsAgent(nixlOperationsAgent &&) = delete;
    nixlOperationsAgent &
    operator=(nixlOperationsAgent &&) = delete;

    /**
     * @brief  Prepare a descriptor list for makeXferReq. Choose the operation list when creating
     *         each request from the prepared lists.
     * @see    nixlAgent::prepXferDlist
     *
     * @param  agent_name       NIXL_INIT_AGENT for a local list, the remote agent name for a
     *                          remote list, or the local agent name for a loopback list
     * @param  descs            Descriptor list to prepare
     * @param  dlist_hndl [out] Prepared descriptor list handle
     * @return nixl_status_t    Error code if call was not successful
     */
    nixl_status_t
    prepXferDlist(const std::string &agent_name,
                  const nixl_xfer_dlist_t &descs,
                  nixlOperationsDlistH *&dlist_hndl) const;

    /**
     * @brief  Prepare a local descriptor list, same as agent_name = NIXL_INIT_AGENT.
     *
     * @param  descs            Descriptor list to prepare
     * @param  dlist_hndl [out] Prepared descriptor list handle
     * @return nixl_status_t    Error code if call was not successful
     */
    nixl_status_t
    prepXferDlist(const nixl_xfer_dlist_t &descs, nixlOperationsDlistH *&dlist_hndl) const;

    /**
     * @brief  Prepare a strided descriptor list. Each run (addr, len, devId, stride, count)
     *         describes count blocks of len bytes, stride bytes apart, and the handle indexes
     *         the flattened blocks, as the nixl_xfer_dlist_t overload would. Each run must be
     *         covered by one registered memory region, including the gaps.
     *
     * @param  agent_name       Same as in the nixl_xfer_dlist_t overload
     * @param  descs            Strided descriptor list to prepare
     * @param  dlist_hndl [out] Prepared descriptor list handle
     * @return nixl_status_t    Error code if call was not successful
     */
    nixl_status_t
    prepXferDlist(const std::string &agent_name,
                  const nixl_stride_dlist_t &descs,
                  nixlOperationsDlistH *&dlist_hndl) const;

    /**
     * @brief  Prepare a local strided descriptor list, same as agent_name = NIXL_INIT_AGENT.
     *
     * @param  descs            Strided descriptor list to prepare
     * @param  dlist_hndl [out] Prepared descriptor list handle
     * @return nixl_status_t    Error code if call was not successful
     */
    nixl_status_t
    prepXferDlist(const nixl_stride_dlist_t &descs, nixlOperationsDlistH *&dlist_hndl) const;

    /**
     * @brief  Release a descriptor list handle from prepXferDlist. Requests made from it stay
     *         valid.
     *
     * @param  dlist_hndl    Prepared descriptor list handle to be released
     * @return nixl_status_t Error code if call was not successful
     */
    nixl_status_t
    releasedDlistH(nixlOperationsDlistH *dlist_hndl) const;

    /**
     * @brief  Create a transfer request from descriptor list handles prepared with
     *         prepXferDlist. local_indices[i] is paired with remote_indices[i], and the remote
     *         agent is the one that remote_side was prepared for.
     * @see    nixlAgent::makeXferReq
     *
     * @param  operation      NIXL_WRITE or NIXL_READ
     * @param  local_side     Local prepared descriptor list handle
     * @param  local_indices  Indices into local_side
     * @param  remote_side    Remote prepared descriptor list handle
     * @param  remote_indices Indices into remote_side
     * @param  req_hndl [out] Transfer request handle
     * @param  extra_params   Operations request options
     * @return nixl_status_t  Error code if call was not successful
     */
    nixl_status_t
    makeXferReq(const nixl_xfer_op_t &operation,
                const nixlOperationsDlistH *local_side,
                std::span<const int> local_indices,
                const nixlOperationsDlistH *remote_side,
                std::span<const int> remote_indices,
                nixlOperationsXferReqH *&req_hndl,
                const nixl_operations_opt_args_t *extra_params = nullptr) const;

    /**
     * @brief  Create a transfer request from two descriptor lists.
     * @see    nixlAgent::createXferReq
     *
     * @param  operation      NIXL_WRITE or NIXL_READ
     * @param  local_descs    Local descriptor list
     * @param  remote_descs   Remote descriptor list
     * @param  remote_agent   Remote agent name
     * @param  req_hndl [out] Transfer request handle
     * @param  extra_params   Operations request options
     * @return nixl_status_t  Error code if call was not successful
     */
    nixl_status_t
    createXferReq(const nixl_xfer_op_t &operation,
                  const nixl_xfer_dlist_t &local_descs,
                  const nixl_xfer_dlist_t &remote_descs,
                  const std::string &remote_agent,
                  nixlOperationsXferReqH *&req_hndl,
                  const nixl_operations_opt_args_t *extra_params = nullptr) const;

    /**
     * @brief  Post an operations request once. Posting again returns NIXL_ERR_REPOST_ACTIVE
     *         while the request is in progress and NIXL_ERR_NOT_ALLOWED after terminal
     *         success or failure. Reuse the prepared lists to create a new request for
     *         another transfer.
     *
     * @param  req_hndl      Transfer request handle from createXferReq or makeXferReq
     * @param  notif         Overrides the creation-time notification when present, even if empty
     * @return nixl_status_t NIXL_IN_PROG, NIXL_SUCCESS, or an error code
     */
    nixl_status_t
    postXferReq(nixlOperationsXferReqH *req_hndl,
                const std::optional<nixl_blob_t> &notif = std::nullopt) const;

    /**
     * @brief  Check the status of a transfer request. Drives progress unless a progress
     *         thread is used.
     *
     * @param  req_hndl      Transfer request handle after postXferReq
     * @return nixl_status_t NIXL_SUCCESS once every operation finished, NIXL_IN_PROG, or an
     *                       error code
     */
    nixl_status_t
    getXferStatus(nixlOperationsXferReqH *req_hndl) const;

    /**
     * @brief Append new terminal descriptor events selected by the request's trackFlags.
     *
     * An event index is the position of the original descriptor pair in the request.
     * For a symmetric compressed WRITE, success events appear only after successful
     * final completion, including peer confirmation. The size includes the original
     * lengths of raw chunks. A failing multi-descriptor WRITE appends no events.
     * Plain requests use the underlying agent's event support after success. A failed
     * single-pair plain request appends its terminal error once when error tracking
     * is enabled. Multi-pair requests append no results on failure, and polls during
     * progress append nothing.
     *
     * @param req_hndl Transfer request handle
     * @param events_out Append-only descriptor events
     * @return Progress or terminal status, NIXL_ERR_INVALID_PARAM without tracking flags, or
     *         NIXL_ERR_NOT_SUPPORTED when a successful plain transfer uses a backend without
     *         indexed event support, such as UCX. The scalar overload returns NIXL_SUCCESS
     *         for that successful transfer.
     */
    nixl_status_t
    getXferStatus(nixlOperationsXferReqH *req_hndl, nixl_xfer_entry_events_t &events_out) const;

    /**
     * @brief  Get telemetry for a transfer request.
     *
     * totalBytes counts the bytes moved by the nixl::ops::op_xfer_t step.
     * Requests with a codec step use the attachment's captureTelemetry setting,
     * including when all chunks are sent raw. Plain requests use core agent telemetry.
     * @see    nixlAgent::getXferTelemetry
     *
     * @param  req_hndl        Transfer request handle
     * @param  telemetry [out] Output telemetry information
     * @return nixl_status_t   NIXL_ERR_NO_TELEMETRY when capture is disabled. For a request with a
     *                         codec step and capture enabled, returns the request status and
     *                         fills telemetry on success.
     */
    nixl_status_t
    getXferTelemetry(const nixlOperationsXferReqH *req_hndl, nixl_xfer_telem_t &telemetry) const;

    /**
     * @brief  Release a transfer request that is not in progress: one not posted yet, or one for
     *         which getXferStatus reported a final status. A transfer in flight cannot be
     *         aborted, so a request in progress is left as it is.
     *
     * @param  req_hndl      Transfer request handle to be released
     * @return nixl_status_t NIXL_ERR_REPOST_ACTIVE if the request is in progress, or another
     *                       error code if call was not successful
     */
    nixl_status_t
    releaseXferReq(nixlOperationsXferReqH *req_hndl) const;

    /**
     * @brief  Add the notifications received by the nixlAgent to notif_map, after driving
     *         progress unless a progress thread is used. Notifications of the operations
     *         protocol are never returned.
     *
     * Poll notifications here rather than through nixlAgent::getNotifs while this object
     * exists. Without a progress thread, this call is what progresses transfers that peers
     * post to this agent.
     * @see    nixlAgent::getNotifs
     *
     * @param  notif_map     Input notifications list
     * @param  extra_params  Optional backends to get notifications from
     * @return nixl_status_t Error code if call was not successful
     */
    nixl_status_t
    getNotifs(nixl_notifs_t &notif_map, const nixl_opt_args_t *extra_params = nullptr);

private:
    std::unique_ptr<nixlOperationsAgentData> data_;
};

#endif // NIXL_RUNTIME_OPS_SRC_API_CPP_NIXL_OPERATIONS_AGENT_H
