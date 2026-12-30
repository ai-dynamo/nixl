// SPDX-FileCopyrightText: Copyright (c) 2025-2026 MTHREADS CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "test_support.h"
#include "musa/musa_engine.h"
#include "musa_runtime_api.h"
#include "ucx/ucx_thread_pool_engine.h"

#include <array>
#include <memory>
#include <string>

int
main(int argc, char **) {
    const auto create_musa = [](const nixlBackendInitParams &params, ucs_memory_type_t type) {
        return nixl::musa::createEngine(
            params, type, nixl::musa::DeviceValidator(nixl::musa::makeRuntime()));
    };
    for (int mode = 0; mode < 3; ++mode) {
        nixlBackendInitParams init{};
        nixl_b_params_t params{{"num_threads", mode == 2 ? "2" : "0"}};
        init.enableProgTh = mode == 1;
        init.pthrDelay = 100;
        init.localAgent = "policy-test-" + std::to_string(mode);
        init.customParams = &params;
        init.type = "MUSA_UCX";
        bool rejected = false;
        try {
            auto engine = create_musa(init, UCS_MEMORY_TYPE_LAST);
        }
        catch (const std::exception &error) {
            const std::string message = error.what();
            NIXL_TEST_CHECK(message.find("does not advertise required device memory type") !=
                            std::string::npos);
            rejected = true;
        }
        NIXL_TEST_CHECK(rejected);
        std::array<char, 4096> buffer{};
        nixlBlobDesc desc;
        desc.addr = reinterpret_cast<uintptr_t>(buffer.data());
        desc.len = buffer.size();
        desc.devId = 0;
        nixlBackendMD *metadata = nullptr;
        // HOST is always advertised, so the strict path can run on CPU-only CI.
        auto strict = create_musa(init, UCS_MEMORY_TYPE_HOST);
        NIXL_TEST_CHECK((dynamic_cast<nixlUcxThreadPoolEngine *>(strict.get()) != nullptr) ==
                        (mode == 2));
        NIXL_TEST_CHECK((dynamic_cast<nixlUcxThreadEngine *>(strict.get()) != nullptr) ==
                        (mode != 0));
        // The fake SDK reports device 1, but the descriptor claims device 0.
        NIXL_TEST_CHECK(strict->registerMem(desc, VRAM_SEG, metadata) == NIXL_ERR_INVALID_PARAM);
        NIXL_TEST_CHECK(metadata == nullptr);
        fake_status = musaErrorUnknown;
        NIXL_TEST_CHECK(strict->registerMem(desc, VRAM_SEG, metadata) == NIXL_ERR_BACKEND);
        NIXL_TEST_CHECK(metadata == nullptr);
        NIXL_TEST_CHECK(strict->registerMem(desc, DRAM_SEG, metadata) == NIXL_SUCCESS);
        nixlBlobDesc remote = desc;
        NIXL_TEST_CHECK(strict->getPublicData(metadata, remote.metaInfo) == NIXL_SUCCESS);
        NIXL_TEST_CHECK(!remote.metaInfo.empty());
        nixlBackendMD *remote_metadata = metadata;
        remote.addr = 0;
        NIXL_TEST_CHECK(strict->loadRemoteMD(remote, DRAM_SEG, "not-connected", remote_metadata) ==
                        NIXL_ERR_INVALID_PARAM);
        NIXL_TEST_CHECK(remote_metadata == nullptr);
        remote.addr = desc.addr;
        NIXL_TEST_CHECK(strict->loadRemoteMD(remote, DRAM_SEG, "not-connected", remote_metadata) ==
                        NIXL_ERR_NOT_FOUND);
        NIXL_TEST_CHECK(strict->deregisterMem(metadata) == NIXL_SUCCESS);
        metadata = nullptr;
        fake_status = musaSuccess;
        if (argc > 1) {
            continue;
        }
        init.type = "UCX";
        auto engine = nixlUcxEngine::create(init);
        NIXL_TEST_CHECK(!engine->getInitErr());
        NIXL_TEST_CHECK(engine->supportsLocal() && engine->supportsRemote() &&
                        engine->supportsNotif());
        NIXL_TEST_CHECK((dynamic_cast<nixlUcxThreadPoolEngine *>(engine.get()) != nullptr) ==
                        (mode == 2));
        NIXL_TEST_CHECK((dynamic_cast<nixlUcxThreadEngine *>(engine.get()) != nullptr) ==
                        (mode != 0));
        NIXL_TEST_CHECK(engine->registerMem(desc, DRAM_SEG, metadata) == NIXL_SUCCESS);
        NIXL_TEST_CHECK(metadata != nullptr);
        remote_metadata = metadata;
        desc.metaInfo = "not-a-real-rkey";
        NIXL_TEST_CHECK(engine->loadRemoteMD(desc, FILE_SEG, "not-connected", remote_metadata) ==
                        NIXL_ERR_NOT_FOUND);
        NIXL_TEST_CHECK(remote_metadata == nullptr);
        desc.metaInfo.clear();
        std::string connection;
        NIXL_TEST_CHECK(engine->getConnInfo(connection) == NIXL_SUCCESS);
        NIXL_TEST_CHECK(engine->loadRemoteConnInfo(init.localAgent, connection) == NIXL_SUCCESS);
        NIXL_TEST_CHECK(engine->loadRemoteMD(desc, DRAM_SEG, init.localAgent, remote_metadata) ==
                        NIXL_ERR_INVALID_PARAM);
        NIXL_TEST_CHECK(remote_metadata == nullptr); // Empty packed key must not reach UCP.
        NIXL_TEST_CHECK(engine->deregisterMem(metadata) == NIXL_SUCCESS);
    }
    nixlBackendInitParams proxy_init{};
    nixl_b_params_t proxy_params{{"device_proxy", "true"}};
    proxy_init.customParams = &proxy_params;
    proxy_init.localAgent = "policy-proxy-test";
    proxy_init.type = "MUSA_UCX";
    checkThrows([&] { (void)create_musa(proxy_init, UCS_MEMORY_TYPE_HOST); });
    std::cout << "real UCX factory modes and policy rejection passed\n";
}
