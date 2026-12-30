// SPDX-FileCopyrightText: Copyright (c) 2026 MTHREADS CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "musa_engine.h"
#include "../ucx/ucx_thread_pool_engine.h"
#include "common/backend.h"
#include "common/nixl_log.h"
#include "device/proxy/proxy_config.h"

#include <stdexcept>
#include <utility>

namespace nixl::musa {
namespace {
    // Only local registrations need MUSA runtime checks. Remote metadata stays with UCX.
    template<typename Base> class Engine final : public Base {
    public:
        template<typename... Args>
        Engine(DeviceValidator validator, Args &&...args)
            : Base(std::forward<Args>(args)...),
              validator_(std::move(validator)) {}

        nixl_status_t
        registerMem(const nixlBlobDesc &mem, const nixl_mem_t &type, nixlBackendMD *&out) override {
            out = nullptr;
            try {
                const auto status = validator_.validate(mem, type);
                if (status != NIXL_SUCCESS) {
                    return status;
                }
            }
            catch (const std::exception &error) {
                NIXL_ERROR << "MUSA pointer validation failed: " << error.what();
                return NIXL_ERR_BACKEND;
            }
            return Base::registerMem(mem, type, out);
        }

    private:
        DeviceValidator validator_;
    };
} // namespace

std::unique_ptr<nixlUcxEngine>
createEngine(const nixlBackendInitParams &params,
             ucs_memory_type_t type,
             DeviceValidator validator) {
    nixl::proxyConfig proxy;
    if (nixl::parseProxyConfig(params, proxy) != NIXL_SUCCESS || proxy.enabled) {
        throw std::invalid_argument("MUSA_UCX does not support device proxy configuration");
    }
    const auto threads = nixl::getBackendParamDefaulted(params.customParams, "num_threads", 0u);
    if (threads > 0) {
        return std::make_unique<Engine<nixlUcxThreadPoolEngine>>(
            std::move(validator), params, threads, type);
    }
    if (params.enableProgTh) {
        return std::make_unique<Engine<nixlUcxThreadEngine>>(std::move(validator), params, 0, type);
    }
    return std::make_unique<Engine<nixlUcxEngine>>(
        std::move(validator), params, 0, nixl_backend_capability_t::NONE, type);
}
} // namespace nixl::musa
