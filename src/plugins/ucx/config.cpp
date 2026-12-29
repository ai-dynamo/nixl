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
#include "config.h"

#include <algorithm>
#include <array>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

extern "C" {
#include <ucs/config/global_opts.h>
}

#include "common/configuration.h"
#include "common/hw_info.h"
#include "common/nixl_log.h"

namespace {

// ucp_config_read() appends "_UCX_" to the prefix, so UCX reads NIXL_UCX_<X>
// and falls back to UCX_<X>.
constexpr const char *ucx_env_prefix = "NIXL";

// Same precedence as UCX: the prefixed variable first, then the global one.
constexpr std::array<std::string_view, 2> ucx_env_var_prefixes = {"NIXL_UCX_", "UCX_"};

// Only the environment is checked: UCX does not read the NIXL config file.
[[nodiscard]] std::optional<std::pair<std::string, std::string>>
findUcxEnvVar(std::string_view key) {
    for (const auto prefix : ucx_env_var_prefixes) {
        auto name = std::string(prefix) + std::string(key);
        if (auto value = nixl::config::internal::getenvOptional(name)) {
            return std::make_pair(std::move(name), std::move(*value));
        }
    }
    return std::nullopt;
}

bool
tlsEnablesCudaSupport(std::string_view tls) {
    const bool deny_list = !tls.empty() && tls.front() == '^';
    if (deny_list) {
        tls.remove_prefix(1);
    }

    const std::string tokens = "," + std::string(tls) + ",";
    const bool has_cuda_support =
        std::ranges::any_of(std::array{",all,", ",cuda,", ",cuda_copy,", ",\\cuda_copy,"},
                            [&](auto token) { return tokens.find(token) != std::string::npos; });
    return deny_list ? !has_cuda_support : has_cuda_support;
}

} // namespace

namespace nixl::ucx {

void
config::modify(std::string_view key, std::string_view value) const {
    if (const auto env_var = findUcxEnvVar(key)) {
        NIXL_DEBUG << "UCX env var already set: " << env_var->first << "=" << env_var->second;
    } else {
        (void)modifyAlways(key, value);
    }
}

ucs_status_t
config::modifyAlways(std::string_view key, std::string_view value) const {
    std::string key_str(key);
    std::string value_str(value);
    const auto status = ucp_config_modify(config_.get(), key_str.c_str(), value_str.c_str());
    if (status != UCS_OK) {
        NIXL_DEBUG << "Failed to modify UCX config: " << key_str << "=" << value_str << ": "
                   << ucs_status_string(status);
    } else {
        NIXL_DEBUG << "Modified UCX config: " << key_str << "=" << value_str;
    }
    return status;
}

void
config::applyTransportOptions(std::string_view tls, std::string_view net_devices) const {
    for (const auto &[key, value] :
         {std::pair{"TLS", tls}, std::pair{"NET_DEVICES", net_devices}}) {
        if (value.empty()) {
            continue;
        }
        const auto status = modifyAlways(key, value);
        if (status != UCS_OK) {
            throw std::runtime_error("Invalid UCX config " + std::string(key) + "=" +
                                     std::string(value) + ": " + ucs_status_string(status));
        }
    }
    validateTlsCudaSupport(tls);
}

void
config::validateTlsCudaSupport(std::string_view tls_override) const {
    const auto tls = tls_override.empty() ?
        findUcxEnvVar("TLS") :
        std::make_optional(std::make_pair(std::string("ucx_tls"), std::string(tls_override)));
    if (nixl::hwInfo::instance().numNvidiaGpus == 0 || !tls || tlsEnablesCudaSupport(tls->second)) {
        return;
    }

    const std::string error = "Invalid " + tls->first + "=" + tls->second +
        " for NIXL UCX backend: NVIDIA GPU(s) are present, "
        "but this setting does not enable CUDA memory support. Add cuda_copy for "
        "basic GPU support, or cuda to also include NVLink support.";
    NIXL_ERROR << error;
    throw std::runtime_error(error);
}

ucp_config_t *
config::readUcpConfig() {
    static std::once_flag once;
    std::call_once(once, [] {
        if (nixl::hwInfo::instance().numEfaDevices == 0 &&
            !nixl::config::internal::getenvOptional("UCX_MODULES")) {
            const auto mod_status = ucs_global_opts_set_value("MODULES", "^efa");
            if (mod_status != UCS_OK) {
                NIXL_DEBUG << "Failed to set UCX MODULES=^efa: " << ucs_status_string(mod_status);
            } else {
                NIXL_DEBUG << "No EFA devices detected; set UCX MODULES=^efa";
            }
        }
    });

    ucp_config_t *config = nullptr;
    const auto status = ucp_config_read(ucx_env_prefix, nullptr, &config);
    if (status != UCS_OK) {
        throw std::runtime_error("Failed to create UCX config: " +
                                 std::string(ucs_status_string(status)));
    }
    return config;
}
} // namespace nixl::ucx
