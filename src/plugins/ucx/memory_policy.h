// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef NIXL_SRC_PLUGINS_UCX_MEMORY_POLICY_H
#define NIXL_SRC_PLUGINS_UCX_MEMORY_POLICY_H

#include <nixl_descriptors.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>

namespace nixl::ucx {

using DeviceValidator = std::function<nixl_status_t(const nixlBlobDesc &)>;

// Stock UCX accepts a zero-length DRAM_SEG. These checks apply only when an engine
// requires a specific device memory type.
[[nodiscard]] inline bool
validMemoryRange(uintptr_t address, size_t length) noexcept {
    return address != 0 && length != 0 && length <= std::numeric_limits<uintptr_t>::max() - address;
}

[[nodiscard]] inline nixl_status_t
validateMemoryDescriptor(const nixlBlobDesc &desc,
                         nixl_mem_t type,
                         const DeviceValidator &validate_device = {}) {
    if (type != DRAM_SEG && type != VRAM_SEG) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    if (!validMemoryRange(desc.addr, desc.len)) {
        return NIXL_ERR_INVALID_PARAM;
    }
    return type == VRAM_SEG && validate_device ? validate_device(desc) : NIXL_SUCCESS;
}

[[nodiscard]] inline bool
registeredMemoryTypeMatches(nixl_mem_t requested,
                            unsigned actual,
                            unsigned host_type,
                            unsigned device_type) noexcept {
    return (requested == DRAM_SEG && actual == host_type) ||
        (requested == VRAM_SEG && actual == device_type);
}

} // namespace nixl::ucx

#endif
