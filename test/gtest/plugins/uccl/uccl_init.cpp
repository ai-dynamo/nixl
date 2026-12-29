/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Ziming Wang. All rights reserved.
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

#include "common.h"
#include "nixl.h"
#include "plugin_manager.h"
#include <gtest/gtest.h>
#include <uccl_engine.h>
#include <stdexcept>

// Only this executable simulates a transport rejected by the UCCL build.
uccl_engine_t *
uccl_engine_create(int, bool) {
    return nullptr;
}

TEST(UcclInit, RejectedTransportFailsBeforeConnectionSetup) {
    const auto plugin = nixlPluginManager::getInstance().loadBackendPlugin("UCCL");
    if (!plugin) {
        throw std::runtime_error("Could not load the UCCL plugin");
    }
    nixl_b_params_t params{{"in_python", "0"}};
    nixlBackendInitParams init{};
    init.type = "UCCL";
    init.localAgent = "local";
    init.customParams = &params;
    auto *engine = plugin->createEngine(&init);
    if (engine) {
        const bool rejected = engine->getInitErr();
        plugin->destroyEngine(engine);
        if (!rejected) {
            throw std::runtime_error("UCCL accepted a null engine");
        }
    }

    const gtest::LogIgnoreGuard failed("createBackend: backend initialization error for 'UCCL'");
    nixlAgent agent("local", {});
    nixlBackendH *backend = nullptr;
    if (agent.createBackend("UCCL", params, backend) != NIXL_ERR_BACKEND || backend) {
        throw std::runtime_error("Rejected UCCL transport published a backend");
    }
}
