// SPDX-FileCopyrightText: Copyright (c) 2025-2026 MTHREADS CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "musa_policy.h"
#include "../ucx/ucx_backend.h"
#include "backend/backend_plugin.h"
#include "common/nixl_log.h"

#include <exception>

namespace {
nixlBackendEngine *
createEngine(const nixlBackendInitParams *params) {
    if (!params) {
        return nullptr;
    }
    try {
        const auto type = nixl::musa::findMusaMemoryType(
            {ucs_memory_type_names, UCS_MEMORY_TYPE_LAST}, UCS_MEMORY_TYPE_HOST);
        if (!type) {
            NIXL_ERROR << "UCX provider has no MUSA memory type";
            return nullptr;
        }
        return nixlUcxEngine::create(*params,
                                     static_cast<ucs_memory_type_t>(*type),
                                     nixl::musa::makeDeviceValidator(nixl::musa::makeRuntime()))
            .release();
    }
    catch (const std::exception &error) {
        NIXL_ERROR << "MUSA_UCX engine creation failed: " << error.what();
        return nullptr;
    }
}

void
destroyEngine(nixlBackendEngine *engine) {
    delete engine;
}

const char *
getName() {
    return "MUSA_UCX";
}

const char *
getVersion() {
    return "0.1.0";
}

nixl_b_params_t
getOptions() {
    return {{"device_list", ""},
            {"num_threads", "0"},
            {"num_workers", "1"},
            {"ucx_error_handling_mode", "peer"}};
}

nixl_mem_list_t
getMems() {
    return {DRAM_SEG, VRAM_SEG};
}

nixlBackendPlugin plugin{NIXL_PLUGIN_API_VERSION,
                         createEngine,
                         destroyEngine,
                         getName,
                         getVersion,
                         getOptions,
                         getMems};
} // namespace

extern "C" NIXL_PLUGIN_EXPORT nixlBackendPlugin *
nixl_plugin_init() {
    return nixl::ucx::validateBinding() ? &plugin : nullptr;
}

extern "C" NIXL_PLUGIN_EXPORT void
nixl_plugin_fini() {}
