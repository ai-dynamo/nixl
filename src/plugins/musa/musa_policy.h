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

[[nodiscard]] nixl::ucx::DeviceValidator
makeDeviceValidator(std::shared_ptr<const Runtime> runtime);
} // namespace nixl::musa

#endif
