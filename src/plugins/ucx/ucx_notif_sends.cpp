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
#include "ucx_notif_sends.h"

#include <iterator>

nixl::ucx::notifSends::~notifSends() {
    for (const entry &send : entries_) {
        send.callback->completed(NIXL_ERR_CANCELED);
    }
}

nixlBackendReqCallback *
nixl::ucx::notifSends::add(nixlBackendReqCallback *callback) {
    const std::lock_guard lock(mutex_);
    entry &send = entries_.emplace_back(*this, callback);
    send.self = std::prev(entries_.end());
    return &send;
}

void
nixl::ucx::notifSends::remove(nixlBackendReqCallback *send) {
    const std::lock_guard lock(mutex_);
    entries_.erase(static_cast<entry *>(send)->self);
}

bool
nixl::ucx::notifSends::empty() {
    const std::lock_guard lock(mutex_);
    return entries_.empty();
}

void
nixl::ucx::notifSends::entry::completed(nixl_status_t status) {
    // Removing this entry destroys it
    nixlBackendReqCallback *const user_callback = callback;
    owner.remove(this);
    user_callback->completed(status);
}
