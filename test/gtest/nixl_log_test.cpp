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

#include <utility>

#include <gtest/gtest.h>

#include "absl/log/globals.h"

#include "common.h"
#include "common/nixl_log.h"

namespace {

constexpr const char *probe_text = "log level probe";

TEST(nixlLogLevel, QueryMatchesMacros) {
    using level_t = nixl::log_level_t;
    using severity_t = absl::LogSeverityAtLeast;

    const std::pair<severity_t, int> settings[] = {{severity_t::kInfo, 2},
                                                   {severity_t::kInfo, 1},
                                                   {severity_t::kInfo, 0},
                                                   {severity_t::kWarning, 0},
                                                   {severity_t::kError, 0},
                                                   {severity_t::kFatal, 0}};
    const std::pair<level_t, void (*)()> probes[] = {
        {level_t::ERROR, [] { NIXL_ERROR << probe_text; }},
        {level_t::WARN, [] { NIXL_WARN << probe_text; }},
        {level_t::INFO, [] { NIXL_INFO << probe_text; }},
        {level_t::DEBUG, [] { NIXL_DEBUG << probe_text; }},
        {level_t::TRACE, [] { NIXL_TRACE << probe_text; }}};

    const gtest::LogIgnoreGuard lig(probe_text);
    const int saved_verbosity = absl::SetVLogLevel("*", 0);
    for (const auto &[min_severity, verbosity] : settings) {
        for (const auto &[level, log] : probes) {
            const gtest::LogMessageCounter counter{probe_text};
            absl::SetMinLogLevel(min_severity);
            absl::SetVLogLevel("*", verbosity);
            log();
            EXPECT_EQ(nixl::isLogLevelEnabled(level), counter.count() == 1)
                << "level " << static_cast<int>(level) << ", severity " << min_severity
                << ", verbosity " << verbosity;
        }
    }
    absl::SetVLogLevel("*", saved_verbosity);
}

} // namespace
