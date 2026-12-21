// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT AND Apache-2.0

#pragma once

#include <memory>
#include <unordered_map>

#include "kernel_runtime.hpp"

namespace nixl::runtime::ep::jit {

class KernelRuntimeCache {
public:
    KernelRuntimeCache() = default;

    std::shared_ptr<KernelRuntime> get(const std::string& key) const {
        const auto iterator = cache.find(key);
        return iterator == cache.end() ? nullptr : iterator->second;
    }

    void put(std::string key, std::shared_ptr<KernelRuntime> runtime) {
        cache.insert_or_assign(std::move(key), std::move(runtime));
    }

private:
    std::unordered_map<std::string, std::shared_ptr<KernelRuntime>> cache;
};

static auto kernel_runtime_cache = std::make_shared<KernelRuntimeCache>();

} // namespace nixl::runtime::ep::jit
