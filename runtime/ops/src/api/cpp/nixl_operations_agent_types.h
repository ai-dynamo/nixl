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
 * @file nixl_operations_agent_types.h
 * @brief Types of the nixlOperationsAgent API: the operation list and the operations agent's
 *        configuration.
 */
#ifndef NIXL_RUNTIME_OPS_SRC_API_CPP_NIXL_OPERATIONS_AGENT_TYPES_H
#define NIXL_RUNTIME_OPS_SRC_API_CPP_NIXL_OPERATIONS_AGENT_TYPES_H

#include "nixl_types.h"

#include <concepts>
#include <optional>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

class nixlAgent;
class nixlOperationsDlistH;
class nixlOperationsXferReqH;

namespace nixl::ops {

namespace compression {

    enum class mode_t {
        LOSSY,
        LOSSLESS,
    };

    enum class polarity_t {
        COMPRESS,
        DECOMPRESS,
    };

    template<mode_t Mode, polarity_t Polarity> struct op {
        static constexpr mode_t mode = Mode;
        static constexpr polarity_t polarity = Polarity;
    };

    using op_compress_lossy_t = op<mode_t::LOSSY, polarity_t::COMPRESS>;
    using op_decompress_lossy_t = op<mode_t::LOSSY, polarity_t::DECOMPRESS>;
    using op_compress_lossless_t = op<mode_t::LOSSLESS, polarity_t::COMPRESS>;
    using op_decompress_lossless_t = op<mode_t::LOSSLESS, polarity_t::DECOMPRESS>;

} // namespace compression

/**
 * @brief The transfer step of an operation list, executed by a transport backend.
 */
struct op_xfer_t { // NOLINT(readability-identifier-naming)
    /// Preserve selected descriptor pairs in a plain prepared transfer.
    /// Codec pipelines preserve logical descriptor boundaries for either value.
    bool skipDescMerge = false;
};

using op_t = std::variant<op_xfer_t,
                          compression::op_compress_lossy_t,
                          compression::op_decompress_lossy_t,
                          compression::op_compress_lossless_t,
                          compression::op_decompress_lossless_t>;

/**
 * @struct backendSpecificCfg
 * @brief  A codec handle and its parameters. Request creation rejects a backendSpecificCfg on
 *         op_xfer_t. A null handle looks up the predefined backend type for the operation
 *         by key in the configured map, independent of its iteration order. An explicit
 *         handle from that map overrides the default. Request creation checks supported_ops
 *         for either selection. A peer looks up the selected codec by type in its own map
 *         and uses the same parameters.
 */
struct backendSpecificCfg {
    nixlBackendH *handle = nullptr; ///< From nixlAgent::createBackend, or null
    nixl_b_params_t params; ///< Parameters for the selected codec
};

/**
 * @struct opElement
 * @brief  One operation of an operation list.
 */
struct opElement {
    op_t op;
    std::optional<backendSpecificCfg> backendCfg;

    opElement() = default;

    template<typename Op>
        requires(!std::same_as<std::remove_cvref_t<Op>, opElement> &&
                 std::constructible_from<op_t, std::remove_cvref_t<Op>>)
    opElement(Op &&operation, std::optional<backendSpecificCfg> cfg = std::nullopt) noexcept
        : op(std::forward<Op>(operation)),
          backendCfg(std::move(cfg)) {}
};

using op_element_list_t = std::vector<opElement>;

} // namespace nixl::ops

/**
 * @struct nixlOperationsOptArgs
 * @brief  Optional arguments of nixlOperationsAgent::createXferReq and makeXferReq.
 *
 * The local nixlAgent selects the transport for each data transfer it submits.
 */
struct nixlOperationsOptArgs {
    /**
     * @var ops Ordered transfer operations.
     *
     * The list contains exactly one nixl::ops::op_xfer_t. Steps before it run at the
     * source. Steps after it run at the destination.
     *
     * Supported lists:
     * - {nixl::ops::op_xfer_t}: plain transfer.
     * - {compress, nixl::ops::op_xfer_t, decompress}: compressed WRITE or READ.
     * - {compress, nixl::ops::op_xfer_t}: WRITE that stores the data compressed.
     * - {nixl::ops::op_xfer_t, decompress}: READ of data stored compressed.
     */
    nixl::ops::op_element_list_t ops = {nixl::ops::op_xfer_t{}};
    std::optional<nixl_blob_t> notif; ///< Application notification on whole-request completion
    nixl_blob_t customParam; ///< Opaque parameters for the local transport
    /**
     * @brief Select descriptor completion events. Zero requests scalar status only.
     *        With more than one descriptor pair, plain requests and symmetric
     *        compressed WRITEs reject NIXL_XFER_TRACK_ERRORS, alone or combined
     *        with success tracking.
     */
    nixl_xfer_track_flags_t trackFlags = 0;
};

/**
 * @brief A typedef for a nixlOperationsOptArgs.
 */
using nixl_operations_opt_args_t = nixlOperationsOptArgs;

/**
 * @struct nixlOperationsAgentConfig
 * @brief  Configuration of a nixlOperationsAgent.
 */
struct nixlOperationsAgentConfig {
    /**
     * @var agent nixlAgent that executes every operation. Required, and must outlive the
     *            operations agent.
     */
    nixlAgent *agent = nullptr;

    /**
     * @var useProgThread Progress in a dedicated thread. Otherwise, getXferStatus and getNotifs
     *                    drive progress.
     */
    bool useProgThread = false;

    /**
     * @var backends Codec type to local handle created on agent. The operations agent borrows
     *               these handles for its lifetime. A peer operation selects an entry by type.
     */
    std::unordered_map<nixl_backend_t, nixlBackendH *> backends;

    /// Capture aggregate telemetry for requests with a codec step.
    /// Plain requests use the core agent's telemetry setting.
    bool captureTelemetry = false;
};

#endif // NIXL_RUNTIME_OPS_SRC_API_CPP_NIXL_OPERATIONS_AGENT_TYPES_H
