/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "worker/nixl/nixl_mem_region.h"

#include <utility>

NixlMemRegion::NixlMemRegion(nixlAgent &agent,
                             nixlBackendH *backend,
                             nixl_mem_t seg_type,
                             std::vector<xferBenchIOV> iovs)
    : agent_(agent),
      seg_type_(seg_type),
      iovs_(std::move(iovs)) {
    if (backend) {
        cached_opt_args_.backends.push_back(backend);
    }
}

NixlMemRegion::~NixlMemRegion() {
    release();
}

NixlMemRegion::NixlMemRegion(NixlMemRegion &&o) noexcept
    : agent_(o.agent_),
      seg_type_(o.seg_type_),
      iovs_(std::move(o.iovs_)),
      cached_opt_args_(std::move(o.cached_opt_args_)) {
    // Empty iovs_ is the "nothing to release" sentinel; guarantee the
    // moved-from region won't deregister on destruction.
    o.iovs_.clear();
}

nixl_status_t
NixlMemRegion::registerBackend(nixlBackendH *backend, const nixl_reg_dlist_t &descs) {
    nixl_opt_args_t opts;
    opts.backends = {backend};
    cached_opt_args_.backends.push_back(backend);
    const auto status = agent_.registerMem(descs, &opts);
    if (status != NIXL_SUCCESS) {
        cached_opt_args_.backends.pop_back();
    }
    return status;
}

void
NixlMemRegion::release() {
    if (iovs_.empty()) {
        return;
    }
    const nixl_reg_dlist_t desc_list = iovListToNixlRegDlist(iovs_, seg_type_);
    CHECK_NIXL_ERROR(agent_.deregisterMem(desc_list, &cached_opt_args_), "deregisterMem failed");
    for (auto &iov : iovs_) {
        cleanupIov(seg_type_, iov);
    }
    iovs_.clear();
}
