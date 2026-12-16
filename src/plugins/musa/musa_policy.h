// SPDX-FileCopyrightText: Copyright (c) 2025-2026 MTHREADS CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef NIXL_SRC_PLUGINS_MUSA_MUSA_POLICY_H
#define NIXL_SRC_PLUGINS_MUSA_MUSA_POLICY_H

#include "musa_runtime.h"
#include "../ucx/memory_policy.h"

#include <memory>
#include <span>

namespace nixl::musa {
[[nodiscard]] std::optional<unsigned>
findMusaMemoryType(std::span<const char *const> names, unsigned host_type) noexcept;

class DeviceValidator {
public:
    explicit DeviceValidator(std::shared_ptr<const Runtime> runtime);

    [[nodiscard]] nixl_status_t
    validate(const nixlBlobDesc &desc, nixl_mem_t type) const;

private:
    std::shared_ptr<const Runtime> runtime_;
    uint64_t deviceCount_;
};
} // namespace nixl::musa

#endif
