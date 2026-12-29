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
#include "device/scoped_active_device.h"

#include "common/nixl_log.h"

namespace nixl {

scopedActiveDevice::scopedActiveDevice(deviceOps &ops, int device_id) noexcept
    : ops_(ops),
      status_(ops.getThreadContext(saved_)) {
    if (status_ != NIXL_SUCCESS) {
        return;
    }
    // Set before selecting: a failed selection may still have changed the context.
    restore_ = true;
    status_ = ops_.setActiveDevice(device_id);
}

scopedActiveDevice::~scopedActiveDevice() {
    if (restore_ && ops_.setThreadContext(saved_) != NIXL_SUCCESS) {
        NIXL_WARN << "Failed to restore the calling thread's device context";
    }
}

} // namespace nixl
