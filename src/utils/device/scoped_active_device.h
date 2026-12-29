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
#ifndef NIXL_SRC_UTILS_DEVICE_SCOPED_ACTIVE_DEVICE_H
#define NIXL_SRC_UTILS_DEVICE_SCOPED_ACTIVE_DEVICE_H

#include <nixl_types.h>

#include "device/device_ops.h"

namespace nixl {

/**
 * @brief Selects a device on the calling thread for the lifetime of the object.
 *
 * The thread's device context, or the absence of one, is saved before the device is selected and
 * restored on destruction, also if the selection failed. If the context cannot be read, the device
 * is not selected, so the caller's context is never lost.
 *
 * @note Create and destroy the object on the same thread, and destroy nested objects in reverse
 *       order. The deviceOps must outlive it.
 */
class scopedActiveDevice {
public:
    scopedActiveDevice(deviceOps &ops, int device_id) noexcept;
    ~scopedActiveDevice();

    scopedActiveDevice(const scopedActiveDevice &) = delete;
    scopedActiveDevice &
    operator=(const scopedActiveDevice &) = delete;

    /** @brief Whether the device is selected; otherwise the error of the operation that failed. */
    [[nodiscard]] nixl_status_t
    status() const noexcept {
        return status_;
    }

private:
    deviceOps &ops_;
    thread_context_t saved_ = nullptr;
    bool restore_ = false;
    nixl_status_t status_;
};

} // namespace nixl

#endif // NIXL_SRC_UTILS_DEVICE_SCOPED_ACTIVE_DEVICE_H
