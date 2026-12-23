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

#ifndef NIXL_SRC_PLUGINS_UCX_UCX_MEM_H
#define NIXL_SRC_PLUGINS_UCX_UCX_MEM_H

#include <functional>
#include <memory>
#include <optional>
#include <string>

extern "C" {
#include <ucp/api/ucp.h>
}

#include <nixl_types.h>

namespace nixl::ucx {

class mem {
public:
    mem(ucp_context_h context,
        const ucp_mem_map_params_t &params,
        nixl_mem_t type,
        std::optional<ucs_memory_type_t> required_device_type);

    [[nodiscard]] ucp_mem_h
    getMemh() const noexcept {
        return memh_.get();
    }

    [[nodiscard]] const std::string &
    getPackedRkey() const noexcept {
        return packedRkey_;
    }

private:
    static void
    unmap(ucp_context_h context, ucp_mem_h memh) noexcept;

    using unmap_t = decltype(std::bind_front(&unmap, ucp_context_h{}));

    std::unique_ptr<ucp_mem, unmap_t> memh_;
    std::string packedRkey_;
};

} // namespace nixl::ucx
#endif
