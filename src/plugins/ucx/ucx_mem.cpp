/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Muyu Yang. All rights reserved.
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

#include "ucx_mem.h"

#include <stdexcept>

#include "common/nixl_log.h"
#include "serdes/serdes.h"

namespace nixl::ucx {

mem::mem(ucp_context_h context, const ucp_mem_map_params_t &params)
    : memh_(nullptr, std::bind_front(&unmap, context)) {
    ucp_mem_h memh;
    const auto map_status = ucp_mem_map(context, &params, &memh);
    if (map_status != UCS_OK) {
        throw std::runtime_error(std::string("failed to ucp_mem_map: ") +
                                 ucs_status_string(map_status));
    }
    // Own the mapping before key packing can fail.
    memh_.reset(memh);

    void *rkey_buf;
    std::size_t size;
    const ucs_status_t status = ucp_rkey_pack(context, memh, &rkey_buf, &size);
    if (status != UCS_OK) {
        throw std::runtime_error(std::string("failed to ucp_rkey_pack: ") +
                                 ucs_status_string(status));
    }
    const std::unique_ptr<void, decltype(&ucp_rkey_buffer_release)> packed(
        rkey_buf, &ucp_rkey_buffer_release);
    packedRkey_ = nixlSerDes::_bytesToString(packed.get(), size);
    if (packedRkey_.empty()) {
        throw std::runtime_error("ucp_rkey_pack returned an empty key");
    }
    NIXL_DEBUG << "registered " << params.length << " bytes at " << params.address << ", memh "
               << memh << ", packed rkey of " << size << " bytes";
}

void
mem::unmap(ucp_context_h context, ucp_mem_h memh) noexcept {
    const auto status = ucp_mem_unmap(context, memh);
    if (status != UCS_OK) {
        NIXL_WARN << "ucp_mem_unmap failed: " << ucs_status_string(status);
    }
}

} // namespace nixl::ucx
