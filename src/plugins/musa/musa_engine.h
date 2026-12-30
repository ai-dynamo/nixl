// SPDX-FileCopyrightText: Copyright (c) 2026 MTHREADS CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef NIXL_SRC_PLUGINS_MUSA_MUSA_ENGINE_H
#define NIXL_SRC_PLUGINS_MUSA_MUSA_ENGINE_H

#include "musa_policy.h"
#include "../ucx/ucx_backend.h"

namespace nixl::musa {
[[nodiscard]] std::unique_ptr<nixlUcxEngine>
createEngine(const nixlBackendInitParams &params,
             ucs_memory_type_t type,
             DeviceValidator validator);
} // namespace nixl::musa

#endif
