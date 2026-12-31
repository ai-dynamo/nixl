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
#ifndef NIXL_SRC_PLUGINS_UCX_UCX_NOTIF_SENDS_H
#define NIXL_SRC_PLUGINS_UCX_UCX_NOTIF_SENDS_H

#include <list>
#include <mutex>

#include "backend/backend_aux.h"

namespace nixl::ucx {
// Callbacks of the monitored notifications in flight.
// UCX can destroy a worker without calling back for its pending sends.
// The destructor reports those, so it must run after the workers are gone.
class notifSends {
public:
    notifSends() = default;
    ~notifSends();

    notifSends(const notifSends &) = delete;
    notifSends &
    operator=(const notifSends &) = delete;

    // Returns the callback to pass to the send, which removes itself once called
    [[nodiscard]] nixlBackendReqCallback *
    add(nixlBackendReqCallback *callback);

    void
    remove(nixlBackendReqCallback *send);

    [[nodiscard]] bool
    empty();

private:
    struct entry final : public nixlBackendReqCallback {
        entry(notifSends &owner, nixlBackendReqCallback *callback)
            : owner(owner),
              callback(callback) {}

        void
        completed(nixl_status_t status) override;

        notifSends &owner;
        nixlBackendReqCallback *const callback;
        std::list<entry>::iterator self;
    };

    std::mutex mutex_;
    std::list<entry> entries_;
};
} // namespace nixl::ucx

#endif // NIXL_SRC_PLUGINS_UCX_UCX_NOTIF_SENDS_H
