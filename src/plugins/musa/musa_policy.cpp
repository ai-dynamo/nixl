// SPDX-FileCopyrightText: Copyright (c) 2025-2026 MTHREADS CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "musa_policy.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace nixl::musa {
std::optional<unsigned>
findMusaMemoryType(std::span<const char *const> names, unsigned host_type) noexcept {
    // UCX checks support in the context's 64-bit memory_types mask.
    for (unsigned i = 0; i < names.size() && i < std::numeric_limits<uint64_t>::digits; ++i) {
        if (i != host_type && names[i] && std::string_view(names[i]) == "musa") {
            return i;
        }
    }
    return std::nullopt;
}

DeviceValidator::DeviceValidator(std::shared_ptr<const Runtime> runtime)
    : runtime_(std::move(runtime)) {
    if (!runtime_) {
        throw std::invalid_argument("MUSA_UCX requires a runtime");
    }
    const int count = runtime_->deviceCount();
    if (count <= 0) {
        throw std::runtime_error("MUSA_UCX requires at least one visible MUSA device");
    }
    deviceCount_ = static_cast<uint64_t>(count);
}

nixl_status_t
DeviceValidator::validate(const nixlBlobDesc &desc, nixl_mem_t type) const {
    const auto status = nixl::ucx::validateMemoryDescriptor(desc, type);
    if (status != NIXL_SUCCESS || type != VRAM_SEG) {
        return status;
    }
    if (desc.devId >= deviceCount_) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const auto attributes = runtime_->pointerAttributes(desc.addr);
    if (!attributes || !attributes->device_memory || attributes->device < 0 ||
        static_cast<uint64_t>(attributes->device) != desc.devId) {
        return NIXL_ERR_INVALID_PARAM;
    }
    return NIXL_SUCCESS;
}
} // namespace nixl::musa
