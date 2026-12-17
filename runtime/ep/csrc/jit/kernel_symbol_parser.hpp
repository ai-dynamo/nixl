// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT AND Apache-2.0

#pragma once

#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

#include <absl/strings/str_split.h>

namespace nixl::runtime::ep::jit {

inline std::vector<std::string>
parse_kernel_symbols(const std::string &symbols) {
    const std::vector<std::string> illegal_names = {
        "vprintf", "__instantiate_kernel", "__internal", "__assertfail"};
    std::istringstream iss(symbols);
    std::vector<std::string> symbol_names;
    for (std::string line; std::getline(iss, line);) {
        const std::vector<absl::string_view> fields =
            absl::StrSplit(line, absl::ByAnyChar(" \t\r"), absl::SkipEmpty());
        if (fields.size() < 4 or (fields.front() != "STT_FUNC" and fields.front() != "FUNC") or
            fields[fields.size() - 2] == "U") {
            continue;
        }

        // CUDA 13.5 prints Type, Bind, Vis and Other separately and calls the entry flag ENTRY.
        const bool legacy = fields.front() == "STT_FUNC";
        const absl::string_view entry = legacy ? "STO_ENTRY" : "ENTRY";
        const auto has_entry = std::any_of(
            fields.begin() + (legacy ? 2 : 3), fields.end() - 1, [entry](auto column) {
                for (const auto attribute : absl::StrSplit(column, absl::ByAnyChar(",|"))) {
                    if (attribute == entry)
                        return true;
                }
                return false;
            });
        const auto symbol = fields.back();
        if (has_entry and std::none_of(illegal_names.begin(), illegal_names.end(),
            [symbol](const auto &name) { return symbol.find(name) != absl::string_view::npos; })) {
            symbol_names.emplace_back(symbol.data(), symbol.size());
        }
    }

    return symbol_names;
}

} // namespace nixl::runtime::ep::jit
