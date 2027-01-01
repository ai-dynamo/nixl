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
/**
 * @file nixl.h (NVIDIA Inference Xfer Library)
 * @brief These are NIXL Core APIs for applications
 */
#ifndef NIXL_SRC_API_CPP_NIXL_H
#define NIXL_SRC_API_CPP_NIXL_H

#include "nixl_types.h"
#include "nixl_params.h"
#include "nixl_descriptors.h"
#include "nixl_notif.h"
#include <chrono>
#include <memory>
#include <span>

/**
 * @class nixlAgent
 * @brief nixlAgent forms the main transfer object class
 */
class nixlAgent {
    private:
        /** @var  data  The members in agent class wrapped into single nixlAgentData member. */
        const std::unique_ptr<nixlAgentData> data;

    public:
        /*** Initialization and Registering Methods ***/

        /**
         * @brief Constructor for nixlAgent which gets agent name and configurations.
         *
         * @param name A String name assigned to the Agent to initialize the class
         * @param cfg  Agent configuration of class type nixlAgentConfig
         */
        nixlAgent (const std::string &name,
                   const nixlAgentConfig &cfg);
        /**
         * @brief Destructor for nixlAgent object
         */
        ~nixlAgent ();

        /* It is unsafe to move nixlAgent object */
        nixlAgent(nixlAgent&&) noexcept = delete;
        nixlAgent &operator=(nixlAgent&&) noexcept = delete;

        /**
         * @brief  Discover the available supported plugins found in the plugin paths
         *
         * @param  plugins [out] Vector of available backend plugins
         * @return nixl_status_t Error code if call was not successful
         */
        nixl_status_t
        getAvailPlugins (std::vector<nixl_backend_t> &plugins);

        /**
         * @brief  Get the supported memory types, and init config parameters and their
         *         default values for a backend plugin.
         *
         * @param  type          Plugin backend type
         * @param  mems [out]    List of supported memory types for nixl by the plugin
         * @param  params [out]  List of init parameters and their values for the plugin
         * @return nixl_status_t Error code if call was not successful
         */
        nixl_status_t
        getPluginParams (const nixl_backend_t &type,
                         nixl_mem_list_t &mems,
                         nixl_b_params_t &params) const;
        /**
         * @brief  Get the backend parameters after instantiation. This will be a comprehensive
         *         list, for instance the default values used for parameters that were not
         *         specified during the instantiation.
         *
         * @param  backend       Backend type
         * @param  mems [out]    List of supported memory types for nixl by the backend
         * @param  params [out]  List of init parameters and their values for the backend
         * @return nixl_status_t Error code if call was not successful
         */
        nixl_status_t
        getBackendParams (const nixlBackendH* backend,
                          nixl_mem_list_t &mems,
                          nixl_b_params_t &params) const;

        /**
         * @brief  Get the capabilities of a created backend, such as whether it supports
         *         operations with other agents or notifications. Capabilities belong to the
         *         backend instance and can depend on its initialization parameters.
         *
         * @param  backend Backend handle returned by createBackend
         * @return Combination of nixl_backend_capability_t flags, or
         *         nixl_backend_capability_t::NONE if no backend handle is provided
         */
        [[nodiscard]] nixl_backend_capability_t
        getBackendCapabilities(const nixlBackendH *backend) const;

        /**
         * @brief  Instantiate a backend engine object based on the corresponding parameters
         *
         * @param  type          Backend type
         * @param  params        Backend specific parameters
         * @param  backend [out] Backend handle for NIXL
         * @return nixl_status_t Error code if call was not successful
         */
        nixl_status_t
        createBackend (const nixl_backend_t &type,
                       const nixl_b_params_t &params,
                       nixlBackendH* &backend);

        /**
         * @brief  Instantiate a backend engine object without some of its capabilities.
         *
         * @param  type          Backend type
         * @param  params        Backend specific parameters
         * @param  exclude_caps  Capabilities to remove from the backend
         * @param  backend [out] Backend handle for NIXL
         * @return nixl_status_t NIXL_ERR_NOT_SUPPORTED if the backend still reports an excluded
         *                       capability, NIXL_ERR_INVALID_PARAM if it has neither REMOTE nor
         *                       LOCAL left, or another error code if the call was not successful
         */
        nixl_status_t
        createBackend(const nixl_backend_t &type,
                      const nixl_b_params_t &params,
                      nixl_backend_capability_t exclude_caps,
                      nixlBackendH *&backend);
        /**
         * @brief  Register a memory/storage with NIXL. If a list of backends hints is provided
         *         (via extra_params), the registration is limited to the specified backends.
         *
         * @param  descs         Descriptor list of the buffers to be registered
         * @param  extra_params  Optional additional parameters used in registering memory
         * @return nixl_status_t Error code if call was not successful
         */
        nixl_status_t
        registerMem (const nixl_reg_dlist_t &descs,
                     const nixl_opt_args_t* extra_params = nullptr);

        /**
         * @brief  Deregister a memory/storage from NIXL. If a list of backends hints is provided
         *         (via extra_params), the deregistration is limited to the specified backends.
         *         Each descriptor in the list should match a descriptor used during registration.
         *         Prepped descriptor lists, memory views and transfer requests that use the
         *         deregistered memory become invalid: they can only be released afterwards and
         *         must be re-created. This also applies if the call fails. No transfer using
         *         the memory may be in progress.
         *
         * @param  descs         Descriptor list of the buffers to be deregistered
         * @param  extra_params  Optional additional parameters used in deregistering memory
         * @return nixl_status_t Error code if call was not successful
         */
        nixl_status_t
        deregisterMem (const nixl_reg_dlist_t &descs,
                       const nixl_opt_args_t* extra_params = nullptr);

        /**
         * @brief  Query information about memory/storage with NIXL.
         *         The backend should be specified via extra_params.
         *
         * @param  descs         Descriptor list of the buffers to be queried
         * @param  resp [out]    The output information for the queried descs
         * @param  extra_params  Additional parameters used in querying memory,
         *                       such as indicating the backend
         * @return nixl_status_t Error code if call was not successful
         */
        nixl_status_t
        queryMem(const nixl_reg_dlist_t &descs,
                 std::vector<nixl_query_resp_t> &resp,
                 const nixl_opt_args_t *extra_params) const;

        /**
         * @brief  Make connection proactively, instead of at the time of the first transfer
         *         towards the target agent. If a list of backends hints is provided
         *         (via extra_params), the connection is made for the specified backends.
         *
         * @param  remote_agent  Name of the remote agent
         * @return nixl_status_t Error code if call was not successful
         */
        nixl_status_t
        makeConnection (const std::string &remote_agent,
                        const nixl_opt_args_t* extra_params = nullptr);

        /*** Transfer Request Preparation ***/
        /**
         * @brief  Prepare a list of descriptors for a transfer request, so later elements
         *         from this list can be used to create a transfer request by index. It should
         *         be done on the initiator agent, and for both sides of an transfer.
         *         Considering loopback, there are 3 modes for agent_name:
         *           - For local descriptors, it is set to NIXL_INIT_AGENT,
         *             indicating that this is a local preparation to be used as local_side handle.
         *           - For remote descriptors: it is set to the remote name, indicating
         *             that this is remote side preparation to be used for remote_side handle.
         *           - For loopback descriptors, it is set to local agent's name, indicating that
         *             this is for a loopback (local) transfer to be used for remote_side handle
         *         If a list of backends hints is provided (via extra_params), the preparation
         *         is limited to the specified backends. The preparation succeeds if there exists
         *         at least one backend that can handle all elements in the descriptor list.
         *
         * @param  agent_name       Agent name as a string for preparing xfer handle
         * @param  descs            The descriptor list to be prepared for transfer requests
         * @param  dlist_hndl [out] The prepared descriptor list handle for this transfer request
         * @param  extra_params     Optional additional parameters used in preparing dlist handle
         * @return nixl_status_t    Error code if call was not successful
         */
        nixl_status_t
        prepXferDlist (const std::string &agent_name,
                       const nixl_xfer_dlist_t &descs,
                       nixlDlistH* &dlist_hndl,
                       const nixl_opt_args_t* extra_params = nullptr) const;
        /**
         * @brief  Prepare a local descriptor list for transfer requests.
         *
         * @param  descs            The descriptor list to be prepared for transfer requests
         * @param  dlist_hndl [out] The prepared descriptor list handle for this transfer request
         * @param  extra_params     Optional additional parameters used in preparing dlist handle
         * @return nixl_status_t    Error code if call was not successful
         */
        nixl_status_t
        prepXferDlist(const nixl_xfer_dlist_t &descs,
                      nixlDlistH *&dlist_hndl,
                      const nixl_opt_args_t *extra_params = nullptr) const;
        /**
         * @brief  Prepare a pre-compressed (strided) descriptor list for transfer requests.
         *
         *         This is a fast path equivalent of the nixl_xfer_dlist_t overload for callers
         *         that already know the regular (strided) layout of their memory (e.g. a KV
         *         cache). Each run is a (addr, len, devId, stride, count) tuple describing
         *         `count` blocks of `len` bytes spaced `stride` bytes apart, so NIXL skips the
         *         per-block expand+merge pass. The resulting handle indexes the flattened block
         *         space, matching what the expanded overload would produce.
         *         Each run must be covered by one registered memory region, including gaps:
         *         [addr, addr + (count - 1) * stride + len).
         *
         * @param  agent_name       Agent name as a string for preparing xfer handle
         * @param  descs            The strided descriptor list to be prepared for transfer requests
         * @param  dlist_hndl [out] The prepared descriptor list handle for this transfer request
         * @param  extra_params     Optional additional parameters used in preparing dlist handle
         * @return nixl_status_t    Error code if call was not successful
         */
        nixl_status_t
        prepXferDlist(const std::string &agent_name,
                      const nixl_stride_dlist_t &descs,
                      nixlDlistH *&dlist_hndl,
                      const nixl_opt_args_t *extra_params = nullptr) const;
        /**
         * @brief  Prepare a local pre-compressed (strided) descriptor list for transfer requests.
         *
         *         Each run must be covered by one registered memory region, including gaps:
         *         [addr, addr + (count - 1) * stride + len).
         *
         * @param  descs            The strided descriptor list to be prepared for transfer requests
         * @param  dlist_hndl [out] The prepared descriptor list handle for this transfer request
         * @param  extra_params     Optional additional parameters used in preparing dlist handle
         * @return nixl_status_t    Error code if call was not successful
         */
        nixl_status_t
        prepXferDlist(const nixl_stride_dlist_t &descs,
                      nixlDlistH *&dlist_hndl,
                      const nixl_opt_args_t *extra_params = nullptr) const;
        /**
         * @brief  Make a transfer request `req_handl` by selecting indices from already
         *         prepared descriptor list handles. NIXL automatically determines the backend
         *         that can perform the transfer. With no hints, NIXL skips backends that
         *         transform data. With hints in extra_params, NIXL selects from the specified
         *         backends. Optionally, a notification message can also be provided.
         *
         * @deprecated Use the overload taking nixlDlistH references and std::span indices.
         *
         * @param  operation        Operation for transfer (e.g., NIXL_WRITE)
         * @param  local_side       Local prepared descriptor list handle
         * @param  local_indices    Indices list to the local prepared descriptor list handle
         * @param  remote_side      Remote (or loopback) prepared descriptor list handle
         * @param  remote_indices   Indices list to the remote prepared descriptor list handle
         * @param  req_handle [out] Transfer request handle output
         * @param  extra_params     Optional additional parameters used in making a transfer request
         * @return nixl_status_t    Error code if call was not successful
         */
        nixl_status_t
        makeXferReq (const nixl_xfer_op_t &operation,
                     const nixlDlistH* local_side,
                     const std::vector<int> &local_indices,
                     const nixlDlistH* remote_side,
                     const std::vector<int> &remote_indices,
                     nixlXferReqH* &req_hndl,
                     const nixl_opt_args_t* extra_params = nullptr) const;

        /**
         * @overload
         * @brief Span-based overload of makeXferReq. Transforming backends require explicit hints.
         */
        nixl_status_t
        makeXferReq(nixl_xfer_op_t operation,
                    const nixlDlistH &local_side,
                    std::span<const int> local_indices,
                    const nixlDlistH &remote_side,
                    std::span<const int> remote_indices,
                    nixlXferReqH *&req_hndl,
                    const nixl_opt_args_t *extra_params = nullptr) const;

        /**
         * @brief  A combined API, to create a transfer request from two descriptor lists.
         *         NIXL will prepare each side and create a transfer handle `req_hndl`.
         *         The below set of operations are equivalent:
         *           1. A sequence of prepXferDlist & makeXferReq:
         *              prepXferDlist(NIXL_INIT_AGENT, local_desc, local_desc_hndl)
         *              prepXferDlist("Agent-remote/self", remote_desc, remote_desc_hndl)
         *              makeXferReq(NIXL_WRITE, local_desc_hndl, list of all local indices,
         *                          remote_desc_hndl, list of all remote_indices, req_hndl)
         *           2. A CreateXfer:
         *              createXferReq(NIXL_WRITE, local_desc, remote_desc,
         *                            "Agent-remote/self", req_hndl)
         *
         *         If there are common descriptors across different transfer requests, using
         *         createXfer will result in repeated computation, such as validity checks and
         *         pre-processing done in the preparation step. If a list of backends hints is
         *         provided (via extra_params), the selection is limited to the specified backends.
         *         Without hints, NIXL skips backends that transform data.
         *         Optionally, a notification message can also be provided through extra_params.
         *
         * @param  operation      Operation for transfer (e.g., NIXL_WRITE)
         * @param  local_descs    Local descriptor list
         * @param  remote_descs   Remote (or loopback) descriptor list
         * @param  remote_agent   Remote (or self) agent name for accessing the remote (local) data
         * @param  req_hndl [out] Transfer request handle output
         * @param  extra_params   Optional extra parameters used in creating a transfer request
         * @return nixl_status_t  Error code if call was not successful
         */
        nixl_status_t
        createXferReq (const nixl_xfer_op_t &operation,
                       const nixl_xfer_dlist_t &local_descs,
                       const nixl_xfer_dlist_t &remote_descs,
                       const std::string &remote_agent,
                       nixlXferReqH* &req_hndl,
                       const nixl_opt_args_t* extra_params = nullptr) const;

        /*** Operations on prepared Transfer Request ***/

        /**
         * @brief Estimate the cost (e.g., duration) of executing a transfer request.
         *
         * @param req_hndl     Transfer request handle
         * @param duration     [out] Estimated duration of the transfer
         * @param err_margin   [out] Estimated error margin of the transfer
         * @param method       [out] Method to compute the cost estimate
         * @param extra_params Optional extra parameters
         * @return nixl_status_t Error code if call was not successful
         */
        nixl_status_t
        estimateXferCost(const nixlXferReqH* req_hndl,
                         std::chrono::microseconds &duration,
                         std::chrono::microseconds &err_margin,
                         nixl_cost_t &method,
                         const nixl_opt_args_t* extra_params = nullptr) const;

        /**
         * @brief  Submit a transfer request `req_hndl` which initiates a transfer.
         *         After this, the transfer state can be checked asynchronously till completion.
         *         In case of small transfers that are completed within the call, return value
         *         will be NIXL_SUCCESS. Otherwise, the output status will be NIXL_IN_PROG until
         *         completion. Notification  message  can be preovided through the extra_params,
         *         and can be updated per re-post.
         *
         * @param  req_hndl      Transfer request handle obtained from makeXferReq/createXferReq
         * @param  extra_params  Optional extra parameters used in posting a transfer request
         * @return nixl_status_t NIXL_IN_PROG or error code if call was not successful
         */
        nixl_status_t
        postXferReq (nixlXferReqH* req_hndl,
                     const nixl_opt_args_t* extra_params = nullptr) const;

        /**
         * @brief  Check the status of transfer request `req_hndl`
         *
         * @param  req_hndl      Transfer request handle after postXferReq
         * @return nixl_status_t NIXL_IN_PROG or error code if call was not successful
         */
        nixl_status_t
        getXferStatus (nixlXferReqH* req_hndl) const;


        /**
         * @brief  Get the telemetry data associated with `req_hndl`.
         *
         * @param  req_hndl        Transfer request handle obtained from makeXferReq/createXferReq
         * @param  telemetry [out] Output telemetry information
         * @return nixl_status_t   Error code if call was not successful
         */
        nixl_status_t
        getXferTelemetry(const nixlXferReqH *req_hndl, nixl_xfer_telem_t &telemetry) const;

        /**
         * @brief  Get the trace identity of `req_hndl`, as its trace records carry it.
         *
         * @param  req_hndl      Transfer request handle obtained from makeXferReq/createXferReq
         * @param  info [out]    Output trace identity, set only on success
         * @return nixl_status_t NIXL_ERR_NOT_FOUND if the request has no trace identity
         *                       or its latest post was not recorded, or another error
         *                       code if call was not successful
         */
        nixl_status_t
        getXferTraceInfo(const nixlXferReqH *req_hndl, nixl_xfer_trace_info_t &info) const;

        /**
         * @brief  Query the backend associated with `req_hndl`. E.g., if for genNotif
         *         the same backend as a transfer is desired.
         *
         * @param  req_hndl      Transfer request handle obtained from makeXferReq/createXferReq
         * @param  backend [out] Output backend handle chosen for the transfer request
         * @return nixl_status_t Error code if call was not successful
         */
        nixl_status_t
        queryXferBackend (const nixlXferReqH* req_hndl,
                          nixlBackendH* &backend) const;

        /**
         * @brief  Ask the backend to cancel the in-flight request `req_hndl`. The transfer owns
         *         the buffers until getXferStatus() returns a terminal status. The return
         *         codes of getXferStatus() keep their meaning. Cancellation only makes
         *         NIXL_ERR_CANCELED more likely. If the backend cannot cancel, nothing
         *         happens and the transfer runs to completion.
         *
         * @param  req_hndl      Transfer request handle
         */
        void
        cancelXferReq(nixlXferReqH &req_hndl) const;

        /**
         * @brief  Release the transfer request `req_hndl`. If the transfer is active,
         *         return an error without canceling it.
         *
         * On NIXL_ERR_REPOST_ACTIVE, the caller retains ownership of the handle.
         * Keep the agents, transfer buffers, and memory registrations alive. For a
         * pending transfer, poll getXferStatus() and retry release after completion.
         * A transfer still reported in progress, including an in-flight notification,
         * cannot be released. Release never cancels an active transfer.
         * Release refusal can also indicate a backend failure; it does not
         * guarantee that retry will eventually succeed.
         * Failed-transfer recovery and teardown with outstanding handles are
         * backend-specific; do not treat agent destruction as a completion barrier.
         *
         * @param  req_hndl      Transfer request handle to be released
         * @return NIXL_SUCCESS if released, NIXL_ERR_REPOST_ACTIVE if the transfer
         *         is still active or the backend
         *         refused release. Only success invalidates the handle.
         */
        nixl_status_t
        releaseXferReq (nixlXferReqH* req_hndl) const;

        /**
         * @brief  Prepare a memory view handle for remote buffers.
         *
         * Prepare a memory view handle @a mvh for the remote memory buffers described by the
         * descriptor list @a dlist. The handle can be later used to perform a memory transfer
         * using @ref nixlPut, @ref nixlAtomicAdd. The preparation should be done on the initiator
         * agent. NIXL automatically determines the backend that can perform the preparation. If a
         * list of backends hints is provided (via extra_params), the selection is limited to the
         * specified backends.
         *
         * @param  dlist         [in]  Descriptor list for the remote buffers
         * @param  mvh           [out] Memory view handle for the remote buffers
         * @param  extra_params  [in]  Optional parameters
         * @return nixl_status_t Error code if call was not successful
         */
        nixl_status_t
        prepMemView(const nixl_remote_dlist_t &dlist,
                    nixlMemViewH &mvh,
                    const nixl_opt_args_t *extra_params = nullptr) const;

        /**
         * @brief  Prepare a memory view handle for local buffers.
         *
         * Prepare a memory view handle @a mvh for the local memory buffers described by the
         * descriptor list @a dlist. The handle can be later used to perform a memory transfer
         * using @ref nixlPut. The preparation should be done on the initiator agent. NIXL
         * automatically determines the backend that can perform the preparation. If a list of
         * backends hints is provided (via extra_params), the selection is limited to the specified
         * backends.
         *
         * @param  dlist         [in]  Descriptor list for the local buffers
         * @param  mvh           [out] Memory view handle for the local buffers
         * @param  extra_params  [in]  Optional parameters
         * @return nixl_status_t Error code if call was not successful
         */
        nixl_status_t
        prepMemView(const nixl_local_dlist_t &dlist,
                    nixlMemViewH &mvh,
                    const nixl_opt_args_t *extra_params = nullptr) const;

        /**
         * @brief  Release a memory view handle.
         *
         * @param  mvh           [in] Memory view handle to be released
         */
        void
        releaseMemView(nixlMemViewH mvh) const;

        /**
         * @brief  Release the prepared descriptor list handle `dlist_hndl`
         *
         * @param  dlist_hndl    Prepared descriptor list handle to be released
         * @return nixl_status_t Error code if call was not successful
         */
        nixl_status_t
        releasedDlistH (nixlDlistH* dlist_hndl) const;


        /*** Notification Handling ***/

        /**
         * @brief Intercept received notifications on backends supporting notification callbacks.
         *
         * Prefixes are byte strings matched at the start of the notification. Nonempty
         * prefixes cannot overlap. An empty prefix registers a default handler for messages
         * with no matching prefix. Registration fails while an overlapping prefix, or another
         * default, is registered; deregister it first to replace it.
         * A matching notification always goes to its callback. Messages that match no
         * registration remain available through getNotifs().
         * Registration is allowed before a backend is created and affects future backends.
         * Registration and deregistration wait for running callbacks of this agent.
         * The agent owns its registrations and drops any that remain when it is destroyed.
         * The same callback can be registered with several prefixes.
         * Callbacks run on the receiving backend's progress thread when it has one. Otherwise
         * they run inside the application's NIXL calls that drive progress, such as
         * getNotifs() or transfer status checks.
         * A callback must not call any NIXL agent function or wait for another thread that
         * does, because that can deadlock. It must hand off any non-trivial, blocking or slow
         * work to another thread, so that it does not stall the backend's progress. See
         * nixlNotifCallback.
         *
         * @param  prefix    Notification prefix, copied by the agent
         * @param  callback  Receives the matching notifications. The agent keeps a reference
         *                   until the registration is removed or the agent is destroyed
         * @return NIXL_ERR_INVALID_PARAM for an overlapping prefix, an existing default, or
         *         a null callback
         */
        [[nodiscard]] nixl_status_t
        registerNotifCallback(std::string_view prefix, std::shared_ptr<nixlNotifCallback> callback);

        /**
         * @brief Remove the registration with exactly this prefix after any running callbacks
         *        of this agent finish.
         *
         * @return NIXL_ERR_NOT_FOUND if no callback is registered with this prefix
         */
        [[nodiscard]] nixl_status_t
        deregisterNotifCallback(std::string_view prefix) noexcept;

        /**
         * @brief  Add entries to the input notifications list (can be non-empty), which is a map
         *         from agent name to a list of notification received from that agent. Elements
         *         are released within the agent after this call. Optionally, a list of backends
         *         can be mentioned in extra_params to only get those backends notifications.
         *
         * @param  notif_map     Input notifications list
         * @param  extra_params  Optional extra parameters used in getting notifications
         * @return nixl_status_t Error code if call was not successful
         */
        nixl_status_t
        getNotifs (nixl_notifs_t &notif_map,
                   const nixl_opt_args_t* extra_params = nullptr);

        /**
         * @brief  Generate a notification, not bound to a transfer, e.g., for control.
         *         Metadata of remote agent should be available before this call. The
         *         generated notification will be received alongside other notifications
         *         by getNotifs. Optionally, a backend can be specified for the notification
         *         through the extra_params.
         *
         * @param  remote_agent  Remote agent name as string
         * @param  msg           Notification message to be sent
         * @param  extra_params  Optional extra parameters used in generating a standalone notif
         * @return nixl_status_t Error code if call was not successful
         */
        nixl_status_t
        genNotif (const std::string &remote_agent,
                  const nixl_blob_t &msg,
                  const nixl_opt_args_t* extra_params = nullptr) const;

        /*** Metadata handling through side channel ***/
        /**
         * @brief  Get metadata blob for this agent, to be given to other agents.
         *
         * @param  str [out]     The serialized metadata blob
         * @return nixl_status_t Error code if call was not successful
         */
        nixl_status_t
        getLocalMD (nixl_blob_t &str) const;

        /**
         * @brief  Get partial metadata blob for this agent, to be given to other agents.
         *         If `descs` is empty, only backends' connection info is included in the metadata,
         *         regardless of the value of `extra_params->includeConnInfo` and `descs` memory type.
         *         If `descs` is non-empty, the metadata of the descriptors in the list are included,
         *         and if `extra_params->includeConnInfo` is true, the connection info of the
         *         backends supporting the memory type is also included.
         *         If `extra_params->backends` is non-empty, only the descriptors supported by the
         *         backends in the list and the backends' connection info are included in the metadata.
         *
         * @param  descs         [in]  Descriptor list to include in the metadata
         * @param  str           [out] The serialized metadata blob
         * @param  extra_params  [in]  Optional extra parameters used in getting partial metadata
         * @return nixl_status_t       Error code if call was not successful
         */
        nixl_status_t
        getLocalPartialMD(const nixl_reg_dlist_t &descs,
                          nixl_blob_t &str,
                          const nixl_opt_args_t* extra_params = nullptr) const;

        /**
         * @brief  Load other agent's metadata and unpack it internally. Now the local
         *         agent can initiate transfers towards the remote agent.
         *         If an existing peer's memory section is rejected, its prior registrations
         *         remain loaded. Connection information is processed separately. Explicitly
         *         invalidate the peer before loading an overlapping replacement.
         *
         * @param  remote_metadata  Serialized metadata blob to be loaded
         * @param  agent_name [out] Agent name extracted from the loaded metadata blob
         * @return nixl_status_t    Error code if call was not successful
         */
        nixl_status_t
        loadRemoteMD (const nixl_blob_t &remote_metadata,
                      std::string &agent_name);

        /**
         * @brief  Invalidate the remote agent metadata cached locally. This will
         *         disconnect from that agent if already connected, and no more
         *         transfers can be initiated towards that agent.
         *         Existing transfer handles remain valid for polling completion
         *         status and must still be released after reaching a terminal
         *         status (releaseXferReq() refuses in-progress handles).
         *
         * @param  remote_agent  Remote agent name to invalidate its metadata blob
         * @return nixl_status_t Error code if call was not successful
         */
        nixl_status_t
        invalidateRemoteMD (const std::string &remote_agent);

        /*** Metadata handling through direct channels (p2p socket and ETCD) ***/
        /**
         * @brief  Send your own agent metadata to a remote location.
         *
         * @param  extra_params  Only to optionally specify IP address and/or port.
         *                       If IP is specified, this will enable peer to peer sending of your metadata.
         *                       If IP unspecified, this will send your data to the metadata server.
         *                       Port can be specified or defaults to default_comm_port.
         *
         * @return nixl_status_t Error code if call was not successful
         */
        nixl_status_t
        sendLocalMD (const nixl_opt_args_t* extra_params = nullptr) const;

        /**
         * @brief  Send partial metadata blob for this agent to peer or central metadata server
         *         If `descs` is empty, only backends' connection info is included in the metadata,
         *         regardless of the value of `extra_params->includeConnInfo` and `descs` memory type.
         *         If `descs` is non-empty, the metadata of the descriptors in the list are included,
         *         and if `extra_params->includeConnInfo` is true, the connection info of the
         *         backends supporting the memory type is also included.
         *         If `extra_params->backends` is non-empty, only the descriptors supported by the
         *         backends in the list and the backends' connection info are included in the metadata.
         *         If 'extra_params->ip_addr' is set, the metadata will only be sent to a single peer, otherwise
         *         it will be sent to the central metadata server, if supported.
         *         If 'extra_params->port' can be set in addition to IP address, or will default to default_comm_port.
         *         The 'extra_params->metadataLabel' is required when sending to a central metadata server and
         *         ignored when sending to a peer.
         *
         * @param  descs         [in]  Descriptor list to include in the metadata
         * @param  str           [out] The serialized metadata blob
         * @param  extra_params  [in]  Optional extra parameters used in getting partial metadata
         * @return nixl_status_t       Error code if call was not successful
         */
        nixl_status_t
        sendLocalPartialMD(const nixl_reg_dlist_t &descs,
                           const nixl_opt_args_t* extra_params = nullptr) const;

        /**
         * @brief  Fetch other agent's metadata from a peer or central metadata server,
         *         then unpack it internally. When fetching from a peer, only the full metadata
         *         is supported. When fetching from a central metadata server, the metadataLabel
         *         can be specified to fetch partial metadata.
         *
         * @param  remote_name   Name of remote agent to fetch from ETCD or socket.
         * @param  extra_params  Only to optionally specify IP address and/or port.
         *                       If IP is specified, this will enable peer to peer fetching of metadata.
         *                       If IP is unspecified, this will fetch from the metadata server.
         *                       Port can be specified or defaults to default_comm_port.
         *                       If metadataLabel is specified, it will be used as the label of the metadata
         *                       to be fetched, which can be partial metadata. Otherwise, the default label
         *                       of the full metadata will be used for fetching.
         *
         * @return nixl_status_t    Error code if call was not successful
         */
        nixl_status_t
        fetchRemoteMD (const std::string remote_name,
                       const nixl_opt_args_t* extra_params = nullptr);

        /**
         * @brief  Invalidate your own memory in one/all remote agent(s).
         *
         * @param  extra_params  Only to optionally specify IP address and/or port.
         *                       If IP is specified, this will enable peer to peer invalidation of metadata.
         *                       If IP is unspecified, this will invalidate all agent's labels
         *                       from the metadata server.
         *                       Port can be specified or defaults to default_comm_port.
         *
         * @return nixl_status_t    Error code if call was not successful
         */
        nixl_status_t
        invalidateLocalMD (const nixl_opt_args_t* extra_params = nullptr) const;

        /**
         * @brief  Check if metadata is available for a remote agent.
         *         For partial metadata methods are used, the descriptor list in question
         *         can be specified; otherwise, empty `descs` can be passed.
         *
         * @param  str           Remote agent to check for
         * @return nixl_status_t Error code, NOT_FOUND if metadata not found
         */
        nixl_status_t
        checkRemoteMD (const std::string remote_name,
                       const nixl_xfer_dlist_t &descs) const;

};

#endif
