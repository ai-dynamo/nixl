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

#include "fault_runtime.h"
#include "rule_evaluator.h"

#include <absl/log/globals.h>

#include <gtest/gtest.h>

#include <atomic>
#include <barrier>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using nixl::fault::backend_method_t;
using nixl::fault::faultConfig;
using nixl::fault::ruleEvaluator;

namespace {

faultConfig
makeConfig(std::string_view rules = {}) {
    return faultConfig::parse(std::string(R"([fault_injection]
schema_version = 1
experiment_id = "evaluator-test"
real_plugin_path = "/not-installed/libplugin_UCX.so"
)") + std::string(rules));
}

TEST(ruleEvaluatorTest, ForwardsWithoutRules) {
    ruleEvaluator evaluator(makeConfig());
    EXPECT_EQ(evaluator.evaluate(backend_method_t::CONNECT, std::nullopt), nullptr);
    EXPECT_EQ(evaluator.evaluate(backend_method_t::POST_XFER, NIXL_WRITE), nullptr);
}

TEST(ruleEvaluatorTest, MispairedCallTerminatesRatherThanMatchingNothingQuietly) {
    ruleEvaluator evaluator(makeConfig());
    EXPECT_DEATH(static_cast<void>(evaluator.evaluate(backend_method_t::POST_XFER, std::nullopt)),
                 "carriesOperation");
}

TEST(ruleEvaluatorTest, CountsOnlyMatchingCallsAndFiresOnce) {
    ruleEvaluator evaluator(makeConfig(R"([[fault_injection.rules]]
id = "second-write"
method = "postXfer"
operation = "NIXL_WRITE"
inject_on_occurrence = 2
status = "NIXL_ERR_BACKEND"
)"));
    EXPECT_EQ(evaluator.evaluate(backend_method_t::CONNECT, std::nullopt), nullptr);
    EXPECT_EQ(evaluator.evaluate(backend_method_t::POST_XFER, NIXL_READ), nullptr);
    EXPECT_EQ(evaluator.evaluate(backend_method_t::POST_XFER, NIXL_WRITE), nullptr);
    const auto *rule = evaluator.evaluate(backend_method_t::POST_XFER, NIXL_WRITE);
    ASSERT_NE(rule, nullptr);
    EXPECT_EQ(rule->id, "second-write");
    EXPECT_EQ(rule->status, NIXL_ERR_BACKEND);
    EXPECT_EQ(evaluator.evaluate(backend_method_t::POST_XFER, NIXL_WRITE), nullptr);
}

TEST(ruleEvaluatorTest, CountsCallsMadeRatherThanCallsForwarded) {
    ruleEvaluator evaluator(makeConfig(R"([[fault_injection.rules]]
id = "first-write"
method = "postXfer"
operation = "NIXL_WRITE"
inject_on_occurrence = 1
status = "NIXL_ERR_BACKEND"
[[fault_injection.rules]]
id = "third-write"
method = "postXfer"
operation = "NIXL_WRITE"
inject_on_occurrence = 3
status = "NIXL_ERR_CANCELED"
)"));
    // Injected calls also count toward later rules.
    const auto *first = evaluator.evaluate(backend_method_t::POST_XFER, NIXL_WRITE);
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(first->id, "first-write");
    EXPECT_EQ(evaluator.evaluate(backend_method_t::POST_XFER, NIXL_WRITE), nullptr);
    const auto *third = evaluator.evaluate(backend_method_t::POST_XFER, NIXL_WRITE);
    ASSERT_NE(third, nullptr);
    EXPECT_EQ(third->id, "third-write");
}

TEST(ruleEvaluatorTest, AdvancesEveryMatchingRuleWithIndependentRuntimeCounters) {
    const auto config = makeConfig(R"([[fault_injection.rules]]
id = "first"
method = "connect"
inject_on_occurrence = 1
status = "NIXL_SUCCESS"
[[fault_injection.rules]]
id = "third"
method = "connect"
inject_on_occurrence = 3
status = "NIXL_ERR_REMOTE_DISCONNECT"
)");
    ruleEvaluator first(config), second(config);
    const auto *rule = first.evaluate(backend_method_t::CONNECT, std::nullopt);
    ASSERT_NE(rule, nullptr);
    EXPECT_EQ(rule->id, "first");
    EXPECT_EQ(rule->status, NIXL_SUCCESS);
    EXPECT_EQ(first.evaluate(backend_method_t::CONNECT, std::nullopt), nullptr);
    rule = first.evaluate(backend_method_t::CONNECT, std::nullopt);
    ASSERT_NE(rule, nullptr);
    EXPECT_EQ(rule->id, "third");
    EXPECT_EQ(first.evaluate(backend_method_t::CONNECT, std::nullopt), nullptr);
    rule = second.evaluate(backend_method_t::CONNECT, std::nullopt);
    ASSERT_NE(rule, nullptr);
    EXPECT_EQ(rule->id, "first");
}

TEST(ruleEvaluatorTest, WildcardAndSpecificRulesCountTheirOwnMatchingCalls) {
    const auto config = makeConfig(R"([[fault_injection.rules]]
id = "any-direction"
method = "prepXfer"
inject_on_occurrence = 1
status = "NIXL_ERR_CANCELED"
[[fault_injection.rules]]
id = "second-write"
method = "prepXfer"
operation = "NIXL_WRITE"
inject_on_occurrence = 2
status = "NIXL_ERR_BACKEND"
)");
    ruleEvaluator mixed(config), writes_only(config);
    const auto *rule = mixed.evaluate(backend_method_t::PREP_XFER, NIXL_READ);
    ASSERT_NE(rule, nullptr);
    EXPECT_EQ(rule->id, "any-direction");
    EXPECT_EQ(mixed.evaluate(backend_method_t::PREP_XFER, NIXL_WRITE), nullptr);
    rule = mixed.evaluate(backend_method_t::PREP_XFER, NIXL_WRITE);
    ASSERT_NE(rule, nullptr);
    EXPECT_EQ(rule->id, "second-write");
    rule = writes_only.evaluate(backend_method_t::PREP_XFER, NIXL_WRITE);
    ASSERT_NE(rule, nullptr);
    EXPECT_EQ(rule->id, "any-direction");
    rule = writes_only.evaluate(backend_method_t::PREP_XFER, NIXL_WRITE);
    ASSERT_NE(rule, nullptr);
    EXPECT_EQ(rule->id, "second-write");
}

TEST(ruleEvaluatorTest, ConcurrentMatchingCallsFireEachRuleExactlyOnce) {
    constexpr int thread_count = 8;
    constexpr int calls_per_method_per_thread = 32;
    ruleEvaluator evaluator(makeConfig(R"([[fault_injection.rules]]
id = "seventeenth-connect"
method = "connect"
inject_on_occurrence = 17
status = "NIXL_ERR_BACKEND"
[[fault_injection.rules]]
id = "thirty-first-disconnect"
method = "disconnect"
inject_on_occurrence = 31
status = "NIXL_ERR_REMOTE_DISCONNECT"
)"));
    std::atomic<unsigned> connections{0}, disconnections{0};
    std::barrier start(thread_count);
    std::vector<std::jthread> workers;
    workers.reserve(thread_count);
    for (int index = 0; index < thread_count; ++index) {
        workers.emplace_back([&] {
            start.arrive_and_wait();
            for (int call = 0; call < calls_per_method_per_thread; ++call) {
                if (evaluator.evaluate(backend_method_t::CONNECT, std::nullopt)) {
                    connections.fetch_add(1, std::memory_order_relaxed);
                }
                if (evaluator.evaluate(backend_method_t::DISCONNECT, std::nullopt)) {
                    disconnections.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto &worker : workers) {
        worker.join();
    }
    EXPECT_EQ(connections.load(), 1U);
    EXPECT_EQ(disconnections.load(), 1U);
    EXPECT_EQ(evaluator.evaluate(backend_method_t::CONNECT, std::nullopt), nullptr);
    EXPECT_EQ(evaluator.evaluate(backend_method_t::DISCONNECT, std::nullopt), nullptr);
}

TEST(ruleEvaluatorTest, ConcurrentRulesForSameMethodShareCallOrder) {
    // Start each race with fresh counters so all rules can still fire.
    constexpr int rule_count = 8;
    constexpr int thread_count = 4;
    constexpr int attempts = 400;

    std::string rules;
    for (int occurrence = 1; occurrence <= rule_count; ++occurrence) {
        rules += "[[fault_injection.rules]]\nid = \"rule-" + std::to_string(occurrence) +
            "\"\nmethod = \"connect\"\ninject_on_occurrence = " + std::to_string(occurrence) +
            "\nstatus = \"NIXL_ERR_BACKEND\"\n";
    }
    const faultConfig config = makeConfig(rules);

    // The barriers publish each new evaluator to the workers.
    std::optional<ruleEvaluator> evaluator;
    std::atomic<unsigned> selections{0};
    std::barrier ready(thread_count + 1);
    std::barrier finished(thread_count + 1);

    std::vector<std::jthread> workers;
    workers.reserve(thread_count);
    for (int index = 0; index < thread_count; ++index) {
        workers.emplace_back([&] {
            for (int attempt = 0; attempt < attempts; ++attempt) {
                ready.arrive_and_wait();
                for (int call = 0; call < rule_count; ++call) {
                    if (evaluator->evaluate(backend_method_t::CONNECT, std::nullopt)) {
                        selections.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                finished.arrive_and_wait();
            }
        });
    }

    // If one call claims two rules, the total will be short by one.
    unsigned attempts_short = 0;
    for (int attempt = 0; attempt < attempts; ++attempt) {
        evaluator.emplace(config);
        selections.store(0, std::memory_order_relaxed);
        ready.arrive_and_wait();
        finished.arrive_and_wait();
        if (selections.load(std::memory_order_relaxed) != rule_count) {
            ++attempts_short;
        }
    }
    EXPECT_EQ(attempts_short, 0U) << attempts_short << " of " << attempts
                                  << " concurrent runs lost a rule to counters that disagreed "
                                     "about call order";
}

TEST(faultRuntimeTest, LogsConfigurationAndInjectionWithStableIdentity) {
    nixl::fault::faultRuntime runtime(makeConfig(R"([[fault_injection.rules]]
id = 'quoted "rule"'
method = "postXfer"
inject_on_occurrence = 1
status = "NIXL_ERR_BACKEND"
)"));
    const auto previous_min = absl::MinLogLevel();
    const auto previous_stderr = absl::StderrThreshold();
    absl::SetMinLogLevel(absl::LogSeverityAtLeast::kInfo);
    absl::SetStderrThreshold(absl::LogSeverityAtLeast::kInfo);
    testing::internal::CaptureStderr();
    runtime.logConfiguration();
    const auto first = runtime.evaluate(backend_method_t::POST_XFER, NIXL_WRITE);
    const auto second = runtime.evaluate(backend_method_t::POST_XFER, NIXL_WRITE);
    const auto log = testing::internal::GetCapturedStderr();
    absl::SetMinLogLevel(previous_min);
    absl::SetStderrThreshold(previous_stderr);
    EXPECT_EQ(first, NIXL_ERR_BACKEND);
    EXPECT_FALSE(second);
    EXPECT_NE(log.find("event=nixl_fault_config"), std::string::npos);
    EXPECT_NE(log.find("event=nixl_fault_rule"), std::string::npos);
    const auto injection = log.find("event=nixl_fault_injection");
    ASSERT_NE(injection, std::string::npos);
    EXPECT_EQ(log.find("event=nixl_fault_injection", injection + 1), std::string::npos);
    EXPECT_NE(log.find("experiment_id=\"evaluator-test\"", injection), std::string::npos);
    EXPECT_NE(log.find("config_digest=" + runtime.getConfig().getDigest(), injection),
              std::string::npos);
    EXPECT_NE(log.find("rule_id=\"quoted \\\"rule\\\"\"", injection), std::string::npos);
    EXPECT_NE(log.find("method=postXfer operation=NIXL_WRITE occurrence=1 status=NIXL_ERR_BACKEND",
                       injection),
              std::string::npos);
    EXPECT_NE(makeConfig().getDigest(), runtime.getConfig().getDigest());
}

} // namespace
