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
#include "codec_options.h"

#include <charconv>
#include <optional>

namespace nixlOperations {
namespace {

    constexpr char alignment_key[] = "alignment_bytes";
    constexpr char granularity_key[] = "granularity_bytes";

    std::optional<size_t>
    parseBytes(std::string_view value) {
        size_t bytes = 0;
        const auto [ptr, error] = std::from_chars(value.data(), value.data() + value.size(), bytes);
        if (error != std::errc{} || ptr != value.data() + value.size() || bytes == 0) {
            return std::nullopt;
        }
        return bytes;
    }

} // namespace

bool
validCodecRequirements(const nixl_b_params_t &params) {
    if (!params.contains(alignment_key) || !params.contains(granularity_key)) {
        return false;
    }
    for (const auto &[key, value] : params) {
        const bool granularity = key == granularity_key || key.starts_with("granularity_bytes.");
        if (granularity || key == alignment_key || key.starts_with("alignment_bytes.")) {
            const auto bytes = parseBytes(value);
            if (!bytes || (granularity && *bytes > payload_slot_bytes)) {
                return false;
            }
        }
    }
    return true;
}

} // namespace nixlOperations
