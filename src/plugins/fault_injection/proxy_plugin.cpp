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

#include "fault_config.h"
#include "forwarding_engine.h"
#include "plugin_loader.h"
#include "backend/backend_plugin.h"
#include "common/configuration.h"
#include "common/nixl_log.h"

#include <atomic>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

// Match the UCX deep binding policy for the genuine library path.
bool
shouldDeepBind(const std::filesystem::path &real_plugin_path) {
    if (real_plugin_path.filename() != "libplugin_UCX.so") {
        return false;
    }
    constexpr auto setting = "NIXL_PLUGIN_UCX_DEEPBIND";
    try {
        return nixl::config::getValueDefaulted<bool>(setting, "NIXL_UCX_DEEPBIND", false);
    }
    catch (const std::exception &error) {
        NIXL_WARN << "Invalid " << setting << " value, enabling RTLD_DEEPBIND: " << error.what();
        return true;
    }
}

nixl::fault::faultConfig
readConfig() {
    const auto file = nixl::config::getValueOptional<std::string>("NIXL_FAULT_CONFIG_FILE");
    if (!file || file->empty()) {
        throw std::invalid_argument(
            "NIXL_FAULT_CONFIG_FILE must specify real_plugin_path configuration");
    }
    return nixl::fault::faultConfig::load(*file);
}

struct proxyState {
    explicit proxyState(nixl::fault::faultConfig config)
        : runtime(std::make_shared<nixl::fault::faultRuntime>(std::move(config))),
          loader(runtime->getConfig().getRealPluginPath(),
                 shouldDeepBind(runtime->getConfig().getRealPluginPath())) {}

    std::shared_ptr<nixl::fault::faultRuntime> runtime;
    nixl::fault::pluginLoader loader;
};

// Use the same default as core for a missing accessor.
constexpr const char *unknown_identity = "unknown";

// Serialize initialization and finalization with access to the shared state.
std::mutex state_mutex;
// Core can finalize the plugin after static destructors run.
std::shared_ptr<proxyState> *state = nullptr;
size_t initializations = 0;
// Core can read these strings after the last nixl_plugin_fini call.
std::atomic<const char *> plugin_name{unknown_identity};
std::atomic<const char *> plugin_version{unknown_identity};

// Keep the same identity across initializations. The caller must hold state_mutex.
const std::pair<std::string, std::string> &
retainIdentity(const nixl::fault::pluginLoader &loader) {
    const char *name = loader.getName();
    const char *version = loader.getVersion();
    static const std::pair<std::string, std::string> identity{name, version};
    if (identity.first != name || identity.second != version) {
        throw std::invalid_argument("Fault proxy cannot change backend name or version on "
                                    "re-initialization; start a new process");
    }
    return identity;
}

std::shared_ptr<proxyState>
tryGetState() {
    const std::lock_guard lock(state_mutex);
    return state ? *state : nullptr;
}

std::shared_ptr<proxyState>
getState() {
    auto owner = tryGetState();
    if (!owner) {
        throw std::runtime_error("Fault proxy is not initialized");
    }
    return owner;
}

// Core has no exception handler for plugin callbacks.
template<class T>
auto
callGuarded(const char *failure, T call) -> decltype(call()) {
    try {
        return call();
    }
    catch (const std::exception &error) {
        NIXL_ERROR << failure << ": " << error.what();
    }
    catch (...) {
        NIXL_ERROR << failure << ": unknown exception";
    }
    return {};
}

nixlBackendEngine *
createEngine(const nixlBackendInitParams *params) {
    return callGuarded("Cannot create fault proxy engine", [params]() -> nixlBackendEngine * {
        const auto owner = getState();
        // The constructor cannot detect a different backend if both engines use the same params.
        if (params && params->type != owner->loader.getName()) {
            throw std::invalid_argument("Fault proxy was discovered as '" + params->type +
                                        "' but real_plugin_path provides '" +
                                        owner->loader.getName() + "'");
        }
        // Skip rule evaluation when no rules exist.
        auto runtime = owner->runtime->getConfig().getRules().empty() ? nullptr : owner->runtime;
        return new nixl::fault::forwardingEngine(
            params, owner->loader.createEngine(params), std::move(runtime));
    });
}

nixl_b_params_t
backendOptions() {
    return callGuarded("Cannot read fault proxy backend options", [] {
        const auto owner = tryGetState();
        return owner ? owner->loader.getBackendOptions() : nixl_b_params_t{};
    });
}

nixl_mem_list_t
backendMems() {
    return callGuarded("Cannot read fault proxy backend memory types", [] {
        const auto owner = tryGetState();
        return owner ? owner->loader.getBackendMems() : nixl_mem_list_t{};
    });
}

nixlBackendPlugin plugin = {
    NIXL_PLUGIN_API_VERSION,
    createEngine,
    [](nixlBackendEngine *engine) { delete engine; },
    []() { return plugin_name.load(std::memory_order_acquire); },
    []() { return plugin_version.load(std::memory_order_acquire); },
    backendOptions,
    backendMems,
};

} // namespace

extern "C" NIXL_PLUGIN_EXPORT nixlBackendPlugin *
nixl_plugin_init() {
    return callGuarded("Cannot initialize fault proxy", []() -> nixlBackendPlugin * {
        const std::lock_guard lock(state_mutex);
        if (!state) {
            auto created = std::make_shared<proxyState>(readConfig());
            const auto &[name, version] = retainIdentity(created->loader);
            plugin_name.store(name.c_str(), std::memory_order_release);
            plugin_version.store(version.c_str(), std::memory_order_release);
            state = new std::shared_ptr<proxyState>(std::move(created));
            (*state)->runtime->logConfiguration();
        }
        ++initializations;
        return &plugin;
    });
}

extern "C" NIXL_PLUGIN_EXPORT void
nixl_plugin_fini() {
    const std::lock_guard lock(state_mutex);
    if (!initializations) {
        NIXL_WARN << "Fault proxy finalized more times than it was initialized; ignoring";
        return;
    }
    if (--initializations == 0) {
        // Keep the lock until teardown ends to prevent concurrent initialization.
        const std::shared_ptr<proxyState> previous = std::move(*state);
        delete std::exchange(state, nullptr);
        plugin_name.store(unknown_identity, std::memory_order_release);
        plugin_version.store(unknown_identity, std::memory_order_release);
    }
    // The last engine can finalize the genuine plugin later, outside the lock.
}
