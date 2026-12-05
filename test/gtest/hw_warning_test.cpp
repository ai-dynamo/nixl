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
#include <cstdlib>
#include <dlfcn.h>
#include <string>
#include <utility>
#include <vector>

extern "C" {
#include <ucs/config/global_opts.h>
}

#include "absl/strings/str_join.h"
#include "common.h"
#include "nixl.h"
#include "ucx_utils.h"
#include "common/hw_info.h"

class HardwareWarningTest : public ::testing::Test {
protected:
    gtest::ScopedEnv envHelper_;
    unsigned ucpVersion_;

    void
    SetUp() override {
        if (std::getenv("NIXL_CI_NON_GPU") != nullptr) {
            // In the non-gpu CI, GPUs that are not available in the container may still be
            // present under sysfs, causing the hardware warning tests to fail.
            GTEST_SKIP() << "NIXL_CI_NON_GPU is set, skipping hardware warning tests";
        }

        unsigned major, minor, release;
        ucp_get_version(&major, &minor, &release);
        ucpVersion_ = UCP_VERSION(major, minor);
    }
};

class UcxTlsValidationTest : public ::testing::Test {
protected:
    void
    SetUp() override {
        if (std::getenv("NIXL_CI_NON_GPU") != nullptr ||
            nixl::hwInfo::instance().numNvidiaGpus == 0) {
            GTEST_SKIP() << "No available NVIDIA GPUs, skipping GPU UCX_TLS validation test";
        }
    }

    void
    expectCudaTlsValidationFailure(const std::string &tls) {
        expectCudaTlsValidationFailure("", tls, "UCX_TLS");
    }

    void
    expectCudaTlsValidationSuccess(const std::string &tls) {
        expectCudaTlsValidationSuccess("", tls);
    }

    // Empty TLS values leave the variable unset.
    void
    expectCudaTlsValidationFailure(const std::string &nixl_ucx_tls,
                                   const std::string &ucx_tls,
                                   const std::string &reported_var,
                                   const nixl_b_params_t &params = {}) {
        gtest::ScopedEnv env_helper;
        setTlsVars(env_helper, nixl_ucx_tls, ucx_tls);

        const gtest::LogIgnoreGuard lig_tls(
            "Invalid " + reported_var +
            "=.*Add cuda_copy for basic GPU support, or cuda to also include NVLink support");
        const gtest::LogIgnoreGuard lig_backend("backend creation failed for 'UCX'");

        nixlAgent agent("TlsTestAgent", nixlAgentConfig(true));
        nixlBackendH *backend = nullptr;
        EXPECT_EQ(agent.createBackend("UCX", params, backend), NIXL_ERR_BACKEND);
        EXPECT_GE(lig_tls.getIgnoredCount(), 1);
        EXPECT_EQ(lig_backend.getIgnoredCount(), 1);
    }

    void
    expectCudaTlsValidationSuccess(const std::string &nixl_ucx_tls,
                                   const std::string &ucx_tls,
                                   const nixl_b_params_t &params = {}) {
        gtest::ScopedEnv env_helper;
        setTlsVars(env_helper, nixl_ucx_tls, ucx_tls);

        nixlAgent agent("TlsTestAgent", nixlAgentConfig(true));
        nixlBackendH *backend = nullptr;
        EXPECT_EQ(agent.createBackend("UCX", params, backend), NIXL_SUCCESS);
    }

private:
    static void
    setTlsVars(gtest::ScopedEnv &env_helper,
               const std::string &nixl_ucx_tls,
               const std::string &ucx_tls) {
        for (const auto &[name, value] :
             {std::pair{"NIXL_UCX_TLS", nixl_ucx_tls}, std::pair{"UCX_TLS", ucx_tls}}) {
            if (value.empty()) {
                env_helper.unsetVar(name);
            } else {
                env_helper.addVar(name, value);
            }
        }
    }
};

/**
 * Test that a warning is logged when NVIDIA GPUs are present but UCX
 * CUDA support is not available.
 */
TEST_F(HardwareWarningTest, WarnWhenGpuPresentButCudaNotSupported) {
    const auto &hw_info = nixl::hwInfo::instance();
    if (hw_info.numNvidiaGpus == 0) {
        GTEST_SKIP() << "No NVIDIA GPUs detected, skipping test";
    }

    // Configure TLS directly so this test reaches the hardware warning path instead of the
    // UCX_TLS environment validation path.
    std::vector<std::string> devs;
    nixlUcxContext ctx(
        devs, false, 1, nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE, 0, "TLS=^cuda,rc_gda");

    const gtest::LogIgnoreGuard lig(
        "NVIDIA GPU\\(s\\) were detected, but UCX CUDA support was not found");
    ctx.warnAboutHardwareSupportMismatch();

    EXPECT_EQ(lig.getIgnoredCount(), 1);
}

/**
 * Test that a warning is logged when IB devices are present but UCX
 * RDMA support is not available.
 */
TEST_F(HardwareWarningTest, WarnWhenIbPresentButRdmaNotSupported) {
    if (ucpVersion_ < ucp_version_mem_type_rdma) {
        GTEST_SKIP() << "UCX version too old for RDMA memory type check, skipping test";
    }

    const auto &hw_info = nixl::hwInfo::instance();
    if (hw_info.numIbDevices == 0) {
        GTEST_SKIP() << "No IB devices detected, skipping test";
    }

    // Disable IB transport in UCX
    envHelper_.addVar("UCX_TLS", "^ib,rc_gda");

    std::vector<std::string> devs;
    nixlUcxContext ctx(devs, false, 1, nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE, 0);

    const gtest::LogIgnoreGuard lig(
        "IB device\\(s\\) were detected, but accelerated IB support was not found");
    ctx.warnAboutHardwareSupportMismatch();

    EXPECT_EQ(lig.getIgnoredCount(), 1);

    envHelper_.popVar();
}

/**
 * Test that no warnings are logged when UCX_TLS includes both ib and cuda.
 */
TEST_F(HardwareWarningTest, NoWarningWhenIbAndCudaSupported) {
    const auto &hw_info = nixl::hwInfo::instance();
    if (hw_info.numNvidiaGpus == 0 || hw_info.numIbDevices == 0) {
        GTEST_SKIP() << "No NVIDIA GPUs or IB devices detected, skipping test";
    }

    // Enable IB and CUDA transports in UCX
    envHelper_.addVar("UCX_TLS", "ib,cuda");

    std::vector<std::string> devs;
    nixlUcxContext ctx(devs, false, 1, nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE, 0);

    ctx.warnAboutHardwareSupportMismatch();

    envHelper_.popVar();
}

TEST_F(UcxTlsValidationTest, MissingCudaTlsFailsWhenCudaIsAvailable) {
    expectCudaTlsValidationFailure("sm,tcp");
}

TEST_F(UcxTlsValidationTest, CudaDenyListFailsWhenCudaIsAvailable) {
    expectCudaTlsValidationFailure("^cuda");
    expectCudaTlsValidationFailure("^tcp,cuda");
}

TEST_F(UcxTlsValidationTest, CudaCopyDenyListFailsWhenCudaIsAvailable) {
    expectCudaTlsValidationFailure("^cuda_copy");
    expectCudaTlsValidationFailure("^tcp,cuda_copy");
    expectCudaTlsValidationFailure("^\\cuda_copy");
    expectCudaTlsValidationFailure("^tcp,\\cuda_copy");
}

TEST_F(UcxTlsValidationTest, CudaIpcDenyListSucceedsWhenCudaIsAvailable) {
    expectCudaTlsValidationSuccess("^cuda_ipc");
}

TEST_F(UcxTlsValidationTest, AllTlsSucceedsWhenCudaIsAvailable) {
    expectCudaTlsValidationSuccess("all");
}

TEST_F(UcxTlsValidationTest, EscapedCudaCopyTlsSucceedsWhenCudaIsAvailable) {
    expectCudaTlsValidationSuccess("tcp,\\cuda_copy");
}

TEST_F(UcxTlsValidationTest, PrefixedTlsOnlyIsValidated) {
    expectCudaTlsValidationFailure("tcp", "", "NIXL_UCX_TLS");
    expectCudaTlsValidationSuccess("cuda_copy,tcp", "");
}

TEST_F(UcxTlsValidationTest, PrefixedTlsOverridesGlobalTls) {
    expectCudaTlsValidationFailure("tcp", "cuda_copy,tcp", "NIXL_UCX_TLS");
    expectCudaTlsValidationSuccess("cuda_copy,tcp", "tcp");
}

TEST_F(UcxTlsValidationTest, ExplicitTlsOverridesEnvironmentValidation) {
    expectCudaTlsValidationFailure("all", "all", "ucx_tls", {{"ucx_tls", "tcp"}});
    expectCudaTlsValidationSuccess("tcp", "tcp", {{"ucx_tls", "tcp,cuda_copy"}});
}

/**
 * Test that a warning is logged when EFA devices are present, the UCX
 * backend is created, and the LIBFABRIC backend is not created.
 */
TEST_F(HardwareWarningTest, EfaHardwareMismatchWarning) {
    const auto &hw_info = nixl::hwInfo::instance();
    if (hw_info.numEfaDevices == 0) {
        GTEST_SKIP() << "No EFA devices detected, skipping test";
    }

    envHelper_.addVar("NIXL_PLUGIN_DIR", std::string(BUILD_DIR) + "/src/plugins/ucx");
    nixlAgent agent("EfaTestAgent", nixlAgentConfig(true));

    nixlBackendH *backend;
    EXPECT_EQ(agent.createBackend("UCX", {}, backend), NIXL_SUCCESS);

    const gtest::LogIgnoreGuard lig_efa_warn(
        "Amazon EFA\\(s\\) were detected, but the UCX backend was configured");
    const gtest::LogIgnoreGuard lig_reg_fail("registerMem: registration failed");

    /* Call registerMem to trigger the warning check */
    const nixl_reg_dlist_t descs(DRAM_SEG);
    agent.registerMem(descs);

    EXPECT_EQ(lig_efa_warn.getIgnoredCount(), 1);

    /* Call registerMem again to ensure the warning is only logged once */
    agent.registerMem(descs);

    EXPECT_EQ(lig_efa_warn.getIgnoredCount(), 1);

    envHelper_.popVar();
}

/**
 * Test that no warning is logged when EFA devices are present and the
 * LIBFABRIC backend is among the created backends.
 */
TEST_F(HardwareWarningTest, EfaHardwareMismatchNoWarning) {
#ifndef HAVE_LIBFABRIC
    GTEST_SKIP() << "LIBFABRIC plugin not built";
#endif

    const auto &hw_info = nixl::hwInfo::instance();
    if (hw_info.numEfaDevices == 0) {
        GTEST_SKIP() << "No EFA devices detected, skipping test";
    }

    const std::vector<std::vector<std::string>> test_cases = {
        {"LIBFABRIC"},
        {"UCX", "LIBFABRIC"},
        {"LIBFABRIC", "UCX"},
    };

    for (size_t i = 0; i < test_cases.size(); ++i) {
        const auto &backends = test_cases[i];
        const auto backends_str = absl::StrJoin(backends, ", ");

        std::cout << "\n > Case " << i << ": backends=[" << backends_str << "]\n" << std::endl;

        nixlAgent agent("EfaTestAgent", nixlAgentConfig(true));

        for (const auto &name : backends) {
            nixlBackendH *backend;
            EXPECT_EQ(agent.createBackend(name, {}, backend), NIXL_SUCCESS);
        }

        const gtest::LogIgnoreGuard lig_reg_fail("registerMem: registration failed");

        const nixl_reg_dlist_t descs(DRAM_SEG);
        agent.registerMem(descs);
    }
}

TEST(UcxEfaModuleTest, DefaultUcxModulesMatchesEfaHardwarePresence) {
    if (std::getenv("UCX_MODULES") != nullptr) {
        GTEST_SKIP() << "UCX_MODULES is set in environment";
    }

    const std::vector<std::string> devs;
    const nixlUcxContext ctx(devs, false, 1, nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE, 0);

    char modules_buf[256] = {};
    ASSERT_EQ(ucs_global_opts_get_value("MODULES", modules_buf, sizeof(modules_buf)), UCS_OK);

    if (nixl::hwInfo::instance().numEfaDevices == 0) {
        EXPECT_STREQ(modules_buf, "^efa");
        void *handle = dlopen("libuct_ib_efa.so.0", RTLD_LAZY | RTLD_NOLOAD);
        EXPECT_EQ(handle, nullptr);
        if (handle != nullptr) {
            dlclose(handle);
        }
    } else {
        EXPECT_STRNE(modules_buf, "^efa");
        void *handle = dlopen("libuct_ib_efa.so.0", RTLD_LAZY | RTLD_NOLOAD);
        EXPECT_NE(handle, nullptr);
        if (handle != nullptr) {
            dlclose(handle);
        }
    }
}

TEST(UcxEfaModuleTest, RespectsExplicitUcxModulesEnv) {
    char orig_buf[256] = {};
    ASSERT_EQ(ucs_global_opts_get_value("MODULES", orig_buf, sizeof(orig_buf)), UCS_OK);

    gtest::ScopedEnv env_helper;
    env_helper.addVar("UCX_MODULES", "^cuda_ipc");
    ASSERT_EQ(ucs_global_opts_set_value("MODULES", "^cuda_ipc"), UCS_OK);

    const std::vector<std::string> devs;
    const nixlUcxContext ctx(devs, false, 1, nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE, 0);

    char modules_buf[256] = {};
    EXPECT_EQ(ucs_global_opts_get_value("MODULES", modules_buf, sizeof(modules_buf)), UCS_OK);
    EXPECT_STREQ(modules_buf, "^cuda_ipc");

    EXPECT_EQ(ucs_global_opts_set_value("MODULES", orig_buf), UCS_OK);
}
