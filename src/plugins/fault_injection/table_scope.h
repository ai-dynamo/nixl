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

#ifndef NIXL_SRC_PLUGINS_FAULT_INJECTION_TABLE_SCOPE_H
#define NIXL_SRC_PLUGINS_FAULT_INJECTION_TABLE_SCOPE_H

#include <toml++/toml.hpp>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>

namespace nixl::fault {

// The caller must keep the TOML table alive for the lifetime of this scope.
class tableScope {
public:
    tableScope(const toml::table &table, std::string path);

    [[nodiscard]] tableScope
    child(const toml::table &table, std::string_view key) const;

    [[noreturn]] void
    rejectAndThrow(std::string_view key, std::string_view reason) const;

    void
    rejectUnknownKeysAndThrow(std::initializer_list<std::string_view> allowed) const;

    [[nodiscard]] bool
    contains(std::string_view key) const;

    // An absent key returns null. A value of the wrong type causes an exception.
    [[nodiscard]] const toml::array *
    optionalArray(std::string_view key) const;

    [[nodiscard]] std::string
    requiredString(std::string_view key) const;

    [[nodiscard]] int64_t
    requiredInteger(std::string_view key) const;

    [[nodiscard]] uint64_t
    positiveInteger(std::string_view key) const;

    template<typename valueType, size_t size>
    [[nodiscard]] valueType
    requiredSymbol(std::string_view key,
                   const std::pair<std::string_view, valueType> (&symbols)[size]) const;

private:
    [[nodiscard]] std::string
    qualify(std::string_view key) const;

    const toml::table &table_;
    std::string path_;
};

template<typename valueType, size_t size>
valueType
tableScope::requiredSymbol(std::string_view key,
                           const std::pair<std::string_view, valueType> (&symbols)[size]) const {
    const auto value = requiredString(key);
    for (const auto &[name, result] : symbols) {
        if (value == name) {
            return result;
        }
    }
    std::string accepted;
    for (const auto &[name, ignored] : symbols) {
        accepted += accepted.empty() ? "" : ", ";
        accepted += name;
    }
    rejectAndThrow(key, "unknown value '" + value + "'; expected one of: " + accepted);
}

} // namespace nixl::fault

#endif
