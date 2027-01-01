/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include <memory>
#include <stdexcept>
#include <string>

#include "ais_mt_engine.h"
#include "backend/backend_plugin.h"
#include "common/backend.h"

namespace {
[[nodiscard]] nixl_b_params_t
getAisBackendOptions() {
    return {{"mode", "mt"}, {"thread_count", std::to_string(defaultAisMtThreadCount())}};
}

// DRAM_SEG is not advertised until hipFile supports host buffers.
[[nodiscard]] nixl_mem_list_t
getAisBackendMems() {
    return {VRAM_SEG, FILE_SEG};
}

// "mode" selects the engine class, so nixlBackendPluginCreator builds the engine
// through this factory instead of a constructor. Batch support is coming soon;
// it will be selected with mode=batch.
struct aisEngineFactory {
    [[nodiscard]] static std::unique_ptr<nixlAisEngine>
    create(const nixlBackendInitParams &init_params) {
        const std::string mode =
            nixl::getBackendParamDefaulted(init_params.customParams, "mode", std::string("mt"));
        if (mode == "mt") {
            return std::make_unique<nixlAisMtEngine>(&init_params);
        }
        throw std::invalid_argument("AIS: invalid mode '" + mode + "'; expected 'mt'");
    }
};

using ais_plugin_t = nixlBackendPluginCreator<aisEngineFactory>;
} // namespace

#ifdef STATIC_PLUGIN_AIS
[[nodiscard]] nixlBackendPlugin *
createStaticAISPlugin() {
    return ais_plugin_t::create(
        NIXL_PLUGIN_API_VERSION, "AIS", "0.1.0", getAisBackendOptions(), getAisBackendMems());
}
#else
extern "C" [[nodiscard]] NIXL_PLUGIN_EXPORT nixlBackendPlugin *
nixl_plugin_init() {
    return ais_plugin_t::create(
        NIXL_PLUGIN_API_VERSION, "AIS", "0.1.0", getAisBackendOptions(), getAisBackendMems());
}

extern "C" NIXL_PLUGIN_EXPORT void
nixl_plugin_fini() {}
#endif
