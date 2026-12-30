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
#ifndef NIXL_RUNTIME_OPS_NOTIF_REGISTRATION_H
#define NIXL_RUNTIME_OPS_NOTIF_REGISTRATION_H

#include "nixl.h"
#include "nixl_notif.h"

#include <memory>
#include <string_view>
#include <utility>

namespace nixlOperations {

inline constexpr std::string_view operations_prefix = "_NIXLS_";

class operationsNotifRegistration {
public:
    explicit operationsNotifRegistration(nixlAgent &agent) : agent_(agent) {}

    ~operationsNotifRegistration() {
        reset();
    }

    operationsNotifRegistration(const operationsNotifRegistration &) = delete;
    operationsNotifRegistration &
    operator=(const operationsNotifRegistration &) = delete;

    [[nodiscard]] nixl_status_t
    attach(std::shared_ptr<nixlNotifCallback> callback) {
        const auto status = agent_.registerNotifCallback(operations_prefix, std::move(callback));
        if (status == NIXL_SUCCESS) {
            registered_ = true;
        }
        return status;
    }

    void
    reset() noexcept {
        if (std::exchange(registered_, false)) {
            // Deregistration waits for callbacks that are still accessing the owner.
            static_cast<void>(agent_.deregisterNotifCallback(operations_prefix));
        }
    }

private:
    nixlAgent &agent_;
    bool registered_ = false;
};

} // namespace nixlOperations

#endif
