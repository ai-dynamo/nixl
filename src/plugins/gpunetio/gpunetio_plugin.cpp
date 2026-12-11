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

#include "backend/backend_plugin.h"
#include "gpunetio_backend.h"

// Plugin version information
static const char *PLUGIN_NAME = "GPUNETIO";
static const char *PLUGIN_VERSION = "0.2.0";

static nixlBackendEngine *
create_engine(const nixlBackendInitParams *init_params) {
    try {
        return new nixlDocaEngine(init_params);
    }
    catch (const std::exception &e) {
        return nullptr;
    }
}

static void
destroy_engine(nixlBackendEngine *engine) {
    delete engine;
}

// Function to get the plugin name
static const char *
get_plugin_name() {
    return PLUGIN_NAME;
}

// Function to get the plugin version
static const char *
get_plugin_version() {
    return PLUGIN_VERSION;
}

// Function to get backend options
static nixl_b_params_t
get_backend_options() {
    nixl_b_params_t params;
    params["network_devices"] = "";
    params["oob_interface"] = "";
    params["oob_port"] = "";
    params["gpu_devices"] = "";
    params["cuda_streams"] = "";
    params["gid_index"] = "";
    params["data_qp_count"] = "";
    params["lag_tx_policy"] = "default";
    params["progress_owners"] = "1";
    params["ordered_notifications"] = "0";
    params["strided_rows_per_wqe"] = "auto";
    params["write_stripe"] = "slots";
    params["write_stripe_min_bytes"] = "4194304";
    params["native_qp_count"] = std::to_string(nixl::gpunetio::defaultNativeQps);
    return params;
}

// Function to get supported backend mem types
static nixl_mem_list_t
get_backend_mems() {
    nixl_mem_list_t mems;
    mems.push_back(DRAM_SEG);
    mems.push_back(VRAM_SEG);
    return mems;
}

// Static plugin structure
static nixlBackendPlugin plugin = {NIXL_PLUGIN_API_VERSION,
                                   create_engine,
                                   destroy_engine,
                                   get_plugin_name,
                                   get_plugin_version,
                                   get_backend_options,
                                   get_backend_mems};

#ifdef STATIC_PLUGIN_GPUNETIO

nixlBackendPlugin *
createStaticDocaPlugin() {
    return &plugin; // Return the static plugin instance
}

#else

// Plugin initialization function
extern "C" NIXL_PLUGIN_EXPORT nixlBackendPlugin *
nixl_plugin_init() {
    return &plugin;
}

// Plugin cleanup function
extern "C" NIXL_PLUGIN_EXPORT void
nixl_plugin_fini() {
    // Cleanup any resources if needed
}
#endif
