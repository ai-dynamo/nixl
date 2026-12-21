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

#ifndef NIXL_SRC_PLUGINS_FAULT_INJECTION_PLUGIN_LOADER_H
#define NIXL_SRC_PLUGINS_FAULT_INJECTION_PLUGIN_LOADER_H

#include "engine_ptr.h"

#include <filesystem>
#include <memory>

namespace nixl::fault {

class pluginLoader {
    struct pluginState;

public:
    // The path must be absolute. Set deepbind to request RTLD_DEEPBIND.
    explicit pluginLoader(const std::filesystem::path &path, bool deepbind = false);

    pluginLoader(const pluginLoader &) = delete;
    pluginLoader &
    operator=(const pluginLoader &) = delete;
    pluginLoader(pluginLoader &&) = delete;
    pluginLoader &
    operator=(pluginLoader &&) = delete;

    // Keep the loader alive while you use these pointers.
    const char *
    getName() const;
    const char *
    getVersion() const;
    nixl_b_params_t
    getBackendOptions() const;
    nixl_mem_list_t
    getBackendMems() const;

    // Engines can outlive the loader if they keep their deleter.
    engine_ptr_t
    createEngine(const nixlBackendInitParams *params) const;

private:
    std::shared_ptr<pluginState> state_;
};

} // namespace nixl::fault

#endif
