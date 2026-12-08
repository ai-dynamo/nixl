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
#ifndef NIXL_SRC_CORE_BACKEND_IDS_H
#define NIXL_SRC_CORE_BACKEND_IDS_H

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>

class nixlBackendEngine;

// Set of backends: bit N stands for the Nth created backend
using backend_mask_t = uint64_t;

// Maps backend engines to their bits in backend_mask_t and back
class nixlBackendIds {
public:
    [[nodiscard]] bool
    full() const noexcept {
        return size_ == engines_.size();
    }

    void
    add(nixlBackendEngine *engine) noexcept {
        engines_[size_++] = engine;
    }

    [[nodiscard]] backend_mask_t
    mask(const nixlBackendEngine *engine) const noexcept {
        const auto end = engines_.begin() + size_;
        const size_t id = std::find(engines_.begin(), end, engine) - engines_.begin();
        return (id < size_) ? (backend_mask_t{1} << id) : backend_mask_t{0};
    }

    // Removes the first backend from the mask and returns it
    [[nodiscard]] nixlBackendEngine *
    popFirstFrom(backend_mask_t &mask) const noexcept {
        nixlBackendEngine *engine = engines_[std::countr_zero(mask)];
        mask &= mask - 1;
        return engine;
    }

private:
    std::array<nixlBackendEngine *, std::numeric_limits<backend_mask_t>::digits> engines_{};
    size_t size_ = 0;
};

#endif
