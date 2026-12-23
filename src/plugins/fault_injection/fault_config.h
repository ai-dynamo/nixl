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

#ifndef NIXL_SRC_PLUGINS_FAULT_INJECTION_FAULT_CONFIG_H
#define NIXL_SRC_PLUGINS_FAULT_INJECTION_FAULT_CONFIG_H

#include "nixl_types.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace nixl::fault {

enum class backend_method_t {
    REGISTER_MEM,
    DEREGISTER_MEM,
    CONNECT,
    DISCONNECT,
    UNLOAD_MD,
    PREP_XFER,
    POST_XFER,
    CHECK_XFER,
    RELEASE_REQ_H,
    PREP_MEM_VIEW,
    GET_PUBLIC_DATA,
    GET_CONN_INFO,
    LOAD_REMOTE_CONN_INFO,
    LOAD_REMOTE_MD,
    LOAD_LOCAL_MD,
    GET_NOTIFS,
    GEN_NOTIF,
    QUERY_MEM,
    ESTIMATE_XFER_COST,
};

[[nodiscard]] constexpr bool
carriesOperation(backend_method_t method) {
    return method == backend_method_t::PREP_XFER || method == backend_method_t::POST_XFER ||
        method == backend_method_t::ESTIMATE_XFER_COST;
}

[[nodiscard]] bool
isErrorStatus(nixl_status_t status);

// Injected success is unsafe if core reads an output that the backend did not set.
[[nodiscard]] bool
writesOutputOnSuccess(backend_method_t method);

[[nodiscard]] std::string_view
methodName(backend_method_t method);

[[nodiscard]] std::string_view
statusName(nixl_status_t status);

[[nodiscard]] std::string_view
operationName(nixl_xfer_op_t operation);

// An omitted operation matches both directions.
struct faultRule {
    std::string id;
    backend_method_t method{};
    std::optional<nixl_xfer_op_t> operation;
    uint64_t injectOnOccurrence{};
    nixl_status_t status{};
};

class faultConfig {
public:
    // Invalid TOML or schema values cause std::invalid_argument.
    [[nodiscard]] static faultConfig
    parse(std::string_view text);

    // File access failures cause std::runtime_error. Parse errors include the file path.
    [[nodiscard]] static faultConfig
    load(const std::filesystem::path &path);

    [[nodiscard]] const std::string &
    getExperimentId() const {
        return experimentId_;
    }

    // The checksum covers the original TOML bytes, including whitespace.
    [[nodiscard]] const std::string &
    getDigest() const {
        return digest_;
    }

    [[nodiscard]] const std::filesystem::path &
    getRealPluginPath() const {
        return realPluginPath_;
    }

    [[nodiscard]] const std::vector<faultRule> &
    getRules() const {
        return rules_;
    }

private:
    faultConfig() = default;

    std::string experimentId_;
    std::string digest_;
    std::filesystem::path realPluginPath_;
    std::vector<faultRule> rules_;
};

} // namespace nixl::fault

#endif
