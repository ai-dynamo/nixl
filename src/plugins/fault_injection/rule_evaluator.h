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

#ifndef NIXL_SRC_PLUGINS_FAULT_INJECTION_RULE_EVALUATOR_H
#define NIXL_SRC_PLUGINS_FAULT_INJECTION_RULE_EVALUATOR_H

#include "fault_config.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace nixl::fault {

// Share one evaluator across engines so each rule fires once per plugin.
class ruleEvaluator {
public:
    explicit ruleEvaluator(const faultConfig &config);

    ruleEvaluator(const ruleEvaluator &) = delete;
    ruleEvaluator &
    operator=(const ruleEvaluator &) = delete;
    ruleEvaluator(ruleEvaluator &&) = delete;
    ruleEvaluator &
    operator=(ruleEvaluator &&) = delete;

    // The returned rule stays valid until the evaluator is destroyed.
    [[nodiscard]] const faultRule *
    evaluate(backend_method_t method, std::optional<nixl_xfer_op_t> operation);

private:
    struct ruleState {
        ruleState(faultRule definition, uint64_t count)
            : rule(std::move(definition)),
              remaining(count) {}

        // Only the constructor moves counters, before other threads can read them.
        ruleState(ruleState &&other) noexcept
            : rule(std::move(other.rule)),
              remaining(other.remaining.load(std::memory_order_relaxed)) {}

        faultRule rule;
        std::atomic<uint64_t> remaining;
    };

    std::vector<ruleState> rules_;
    std::vector<backend_method_t> serializedMethods_;
    std::mutex orderingMutex_;
};

} // namespace nixl::fault

#endif
