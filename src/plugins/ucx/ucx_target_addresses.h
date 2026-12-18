// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <charconv>
#include <string>
#include <string_view>
#include <vector>

namespace nixl::ucx {

// Worker zero comes first, followed by the dedicated target workers.
inline constexpr std::string_view targetPrefix = "NIXL-UCX-TARGETS-1:";

inline void
appendTarget(std::string &out, const std::string &address) {
    out += std::to_string(address.size());
    out += ':';
    out += address;
}

inline std::vector<std::string>
targetAddresses(std::string_view data) {
    if (!data.starts_with(targetPrefix)) {
        return data.empty() ? std::vector<std::string>{} :
                              std::vector<std::string>{std::string(data)};
    }
    data.remove_prefix(targetPrefix.size());
    std::vector<std::string> addresses;
    while (!data.empty()) {
        size_t size = 0;
        const auto end = data.data() + data.size();
        const auto [ptr, ec] = std::from_chars(data.data(), end, size);
        if (ec != std::errc{} || ptr == end || *ptr != ':' || size == 0) {
            return {};
        }
        data.remove_prefix(ptr + 1 - data.data());
        if (size > data.size()) {
            return {};
        }
        addresses.emplace_back(data.substr(0, size));
        data.remove_prefix(size);
    }
    if (addresses.size() < 2) {
        return {};
    }
    return addresses;
}

} // namespace nixl::ucx
