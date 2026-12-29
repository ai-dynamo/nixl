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

#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <string>

#include "common.h"
#include "config.h"
#include "nixl.h"

namespace {

using ucp_config_ptr = std::unique_ptr<ucp_config_t, decltype(&ucp_config_release)>;

[[nodiscard]] ucp_config_ptr
readConfig(const char *env_prefix) {
    ucp_config_t *config = nullptr;
    EXPECT_EQ(ucp_config_read(env_prefix, nullptr, &config), UCS_OK);
    return {config, &ucp_config_release};
}

// ucp_config_t is opaque, so read the effective value back from its printout.
// ucp_config_print() names the fields UCX_<key> whatever the read prefix was.
[[nodiscard]] std::string
getConfigValue(const ucp_config_t *config, const std::string &key) {
    char *buf = nullptr;
    size_t size = 0;
    FILE *stream = open_memstream(&buf, &size);
    if (stream == nullptr) {
        ADD_FAILURE() << "open_memstream() failed";
        return {};
    }

    ucp_config_print(config, stream, nullptr, UCS_CONFIG_PRINT_CONFIG);
    fclose(stream);
    const std::unique_ptr<char, decltype(&free)> buf_holder(buf, &free);

    std::istringstream lines(std::string(buf, size));
    const std::string field = "UCX_" + key + "=";
    for (std::string line; std::getline(lines, line);) {
        if (line.rfind(field, 0) == 0) {
            return line.substr(field.size());
        }
    }

    ADD_FAILURE() << "UCX config field " << key << " not found";
    return {};
}

// UCX normalizes values when printing them, so compare against how UCX prints
// the same value instead of hardcoding its format.
[[nodiscard]] std::string
getPrintedValue(const std::string &key, const std::string &value) {
    const auto config = readConfig(nullptr);
    EXPECT_EQ(ucp_config_modify(config.get(), key.c_str(), value.c_str()), UCS_OK);
    return getConfigValue(config.get(), key);
}

} // namespace

class UcxConfigTest : public ::testing::Test {
protected:
    gtest::ScopedEnv env_;

    void
    SetUp() override {
        for (const auto *key : {"TLS", "NET_DEVICES", "MAX_RMA_RAILS", "RNDV_THRESH"}) {
            env_.unsetVar(std::string("UCX_") + key);
            env_.unsetVar(std::string("NIXL_UCX_") + key);
        }
        env_.unsetVar("NIXL_PLUGIN_UCX_ERROR_HANDLING_MODE");
    }
};

TEST_F(UcxConfigTest, PrefixedVarOverridesGlobalVar) {
    env_.addVar("UCX_MAX_RMA_RAILS", "3");
    env_.addVar("NIXL_UCX_MAX_RMA_RAILS", "4");

    const nixl::ucx::config config;
    EXPECT_EQ(getConfigValue(config.getUcpConfig(), "MAX_RMA_RAILS"),
              getPrintedValue("MAX_RMA_RAILS", "4"));
}

TEST_F(UcxConfigTest, GlobalVarAppliesWithoutPrefixedVar) {
    env_.addVar("UCX_MAX_RMA_RAILS", "3");

    const nixl::ucx::config config;
    EXPECT_EQ(getConfigValue(config.getUcpConfig(), "MAX_RMA_RAILS"),
              getPrintedValue("MAX_RMA_RAILS", "3"));
}

TEST_F(UcxConfigTest, DefaultAppliesWithoutEnvVar) {
    const nixl::ucx::config config;
    config.modify("RNDV_THRESH", "inf");
    EXPECT_EQ(getConfigValue(config.getUcpConfig(), "RNDV_THRESH"),
              getPrintedValue("RNDV_THRESH", "inf"));
}

TEST_F(UcxConfigTest, DefaultDoesNotOverrideEnvVar) {
    for (const auto *var : {"NIXL_UCX_RNDV_THRESH", "UCX_RNDV_THRESH"}) {
        SCOPED_TRACE(var);
        gtest::ScopedEnv env;
        env.addVar(var, "8k");

        const nixl::ucx::config config;
        config.modify("RNDV_THRESH", "inf");
        EXPECT_EQ(getConfigValue(config.getUcpConfig(), "RNDV_THRESH"),
                  getPrintedValue("RNDV_THRESH", "8k"));
    }
}

TEST_F(UcxConfigTest, PrefixedVarDoesNotAffectOtherContexts) {
    const auto default_tls = getConfigValue(readConfig("MPI").get(), "TLS");
    env_.addVar("NIXL_UCX_TLS", "tcp");

    const nixl::ucx::config config;
    EXPECT_EQ(getConfigValue(config.getUcpConfig(), "TLS"), getPrintedValue("TLS", "tcp"));
    EXPECT_EQ(getConfigValue(readConfig("MPI").get(), "TLS"), default_tls);
    EXPECT_EQ(getConfigValue(readConfig(nullptr).get(), "TLS"), default_tls);
}

TEST_F(UcxConfigTest, BackendTransportOptionsOverrideEnvironment) {
    env_.addVar("UCX_TLS", "nixl_nonexistent_transport");
    env_.addVar("NIXL_UCX_TLS", "nixl_nonexistent_transport");
    env_.addVar("UCX_NET_DEVICES", "nixl_nonexistent_device");
    env_.addVar("NIXL_UCX_NET_DEVICES", "nixl_nonexistent_device");

    nixlAgent agent("transport_override", nixlAgentConfig(true));
    nixlBackendH *backend = nullptr;
    const nixl_b_params_t params{{"ucx_tls", "tcp,cuda_copy"},
                                 {"ucx_net_devices", "all"},
                                 {"engine_config", "TLS=nixl_nonexistent_transport"},
                                 {"device_list", "nixl_nonexistent_device"}};
    EXPECT_EQ(agent.createBackend("UCX", params, backend), NIXL_SUCCESS);
    EXPECT_STREQ(std::getenv("UCX_TLS"), "nixl_nonexistent_transport");
    EXPECT_STREQ(std::getenv("NIXL_UCX_TLS"), "nixl_nonexistent_transport");
    EXPECT_STREQ(std::getenv("UCX_NET_DEVICES"), "nixl_nonexistent_device");
    EXPECT_STREQ(std::getenv("NIXL_UCX_NET_DEVICES"), "nixl_nonexistent_device");
}

TEST_F(UcxConfigTest, BackendRejectsUnavailableTransportOrDevice) {
    unsigned major, minor, release;
    ucp_get_version(&major, &minor, &release);
    if (UCP_VERSION(major, minor) < UCP_VERSION(1, 22)) {
        GTEST_SKIP() << "UCX before 1.22 accepts cuda_copy as the only usable transport";
    }

    const gtest::LogIgnoreGuard backend_failure("backend creation failed for 'UCX'");
    const gtest::LogIgnoreGuard engine_failure(
        "Failed to create engine: Failed to create UCX context");

    // Include cuda_copy so both cases reach UCX resource selection on NVIDIA hosts.
    for (const auto &params : {nixl_b_params_t{{"ucx_tls", "nixl_nonexistent_transport,cuda_copy"}},
                               nixl_b_params_t{{"ucx_tls", "tcp,cuda_copy"},
                                               {"ucx_net_devices", "nixl_nonexistent_device"}}}) {
        SCOPED_TRACE(params.at("ucx_tls"));
        nixlAgent agent("invalid_transport_config", nixlAgentConfig(true));
        nixlBackendH *backend = nullptr;
        EXPECT_EQ(agent.createBackend("UCX", params, backend), NIXL_ERR_BACKEND);
    }
    EXPECT_EQ(engine_failure.getIgnoredCount(), 2);
    EXPECT_EQ(backend_failure.getIgnoredCount(), 2);
}

TEST_F(UcxConfigTest, TransportOptionsPreserveListsAndIsolateConfigs) {
    for (const auto *prefix : {"UCX_", "NIXL_UCX_"}) {
        SCOPED_TRACE(prefix);
        gtest::ScopedEnv env;
        env.addVar(std::string(prefix) + "TLS", "self,cuda_copy");
        env.addVar(std::string(prefix) + "NET_DEVICES", "nixl_original_device");

        const nixl::ucx::config original;
        const nixl::ucx::config overridden;
        overridden.applyTransportOptions("tcp,cuda_copy", "eth0,eth1");
        const nixl::ucx::config later;
        later.applyTransportOptions("", "");

        EXPECT_EQ(getConfigValue(overridden.getUcpConfig(), "TLS"),
                  getPrintedValue("TLS", "tcp,cuda_copy"));
        EXPECT_EQ(getConfigValue(overridden.getUcpConfig(), "NET_DEVICES"),
                  getPrintedValue("NET_DEVICES", "eth0,eth1"));
        for (const auto *config : {&original, &later}) {
            EXPECT_EQ(getConfigValue(config->getUcpConfig(), "TLS"),
                      getPrintedValue("TLS", "self,cuda_copy"));
            EXPECT_EQ(getConfigValue(config->getUcpConfig(), "NET_DEVICES"),
                      getPrintedValue("NET_DEVICES", "nixl_original_device"));
        }
        EXPECT_STREQ(std::getenv((std::string(prefix) + "TLS").c_str()), "self,cuda_copy");
        EXPECT_STREQ(std::getenv((std::string(prefix) + "NET_DEVICES").c_str()),
                     "nixl_original_device");
    }
}

TEST_F(UcxConfigTest, AgentsWithDifferentTransportOptionsCoexist) {
    env_.addVar("NIXL_UCX_TLS", "self,cuda_copy");
    env_.addVar("NIXL_UCX_NET_DEVICES", "all");

    nixlAgent original("original_transport", nixlAgentConfig(true));
    nixlAgent overridden("overridden_transport", nixlAgentConfig(true));
    nixlAgent later("later_transport", nixlAgentConfig(true));
    nixlBackendH *backend = nullptr;

    // Older UCX self transports do not support peer failure handling.
    nixl_b_params_t params{{"ucx_error_handling_mode", "none"}};
    ASSERT_EQ(original.createBackend("UCX", params, backend), NIXL_SUCCESS);

    params["ucx_tls"] = "tcp,cuda_copy";
    params["ucx_net_devices"] = "all";
    ASSERT_EQ(overridden.createBackend("UCX", params, backend), NIXL_SUCCESS);

    params["ucx_tls"] = "";
    params["ucx_net_devices"] = "";
    ASSERT_EQ(later.createBackend("UCX", params, backend), NIXL_SUCCESS);
    EXPECT_STREQ(std::getenv("NIXL_UCX_TLS"), "self,cuda_copy");
    EXPECT_STREQ(std::getenv("NIXL_UCX_NET_DEVICES"), "all");
}

TEST_F(UcxConfigTest, BackendAdvertisesEmptyTransportDefaults) {
    nixlAgent agent("transport_defaults", nixlAgentConfig(true));
    nixl_mem_list_t mems;
    nixl_b_params_t params;
    ASSERT_EQ(agent.getPluginParams("UCX", mems, params), NIXL_SUCCESS);
    ASSERT_TRUE(params.contains("ucx_tls"));
    EXPECT_TRUE(params.at("ucx_tls").empty());
    ASSERT_TRUE(params.contains("ucx_net_devices"));
    EXPECT_TRUE(params.at("ucx_net_devices").empty());
}
