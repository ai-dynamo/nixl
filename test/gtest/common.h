/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#ifndef TEST_GTEST_COMMON_H
#define TEST_GTEST_COMMON_H

#include <atomic>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <cassert>
#include <cstdint>
#include <list>
#include <memory>
#include <stack>
#include <optional>
#include <mutex>
#include <regex>
#include <utility>
#include <vector>
#include <string>
#include <string_view>
#include <thread>
#include "gtest/gtest.h"
#include "absl/log/log_sink.h"
#include "absl/log/log_entry.h"

namespace gtest {

constexpr const char *
GetMockBackendName() {
    return "MOCK_BACKEND";
}

// Polls for a condition that can depend on scheduling, instead of assuming that
// it will be satisfied after a very short wait. The deadline only bounds a
// genuine hang; callers must assert the result.
template<typename Pred>
[[nodiscard]] bool
waitUntil(Pred &&pred, std::chrono::milliseconds timeout = std::chrono::seconds(5)) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!pred()) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

class Logger {
public:
    Logger(const std::string &title = "INFO");
    ~Logger();

    template<typename T> Logger &operator<<(const T &value)
    {
        std::cout << value;
        return *this;
    }
};

class ScopedEnv {
public:
    ~ScopedEnv();

    void
    addVar(const std::string &name, const std::string &value);
    /** @brief Remove a variable for the scope's lifetime, for tests that need
     *         it genuinely unset rather than set to an empty value. */
    void
    unsetVar(const std::string &name);
    void
    popVar();

private:
    class Variable {
    public:
        Variable(const std::string &name, const std::optional<std::string> &value);
        Variable(Variable &&other);
        ~Variable();

        Variable(const Variable &other) = delete;
        Variable &operator=(const Variable &other) = delete;

    private:
        std::optional<std::string> m_prev_value;
        std::string m_name;
    };

    std::stack<Variable> m_vars;
};

class PortAllocator {
public:
    static constexpr uint16_t MIN_PORT = 10500;
    static constexpr uint16_t MAX_PORT = 65535;

private:
    PortAllocator() = default;
    ~PortAllocator() = default;
    PortAllocator(const PortAllocator &other) = delete;
    void
    operator=(const PortAllocator &) = delete;

public:
    static uint16_t
    next_tcp_port();
    static PortAllocator &
    instance();

    void
    set_min_port(uint16_t min_port);
    void
    set_max_port(uint16_t max_port);

private:
    static bool
    is_port_available(uint16_t port);

    std::mutex _mutex;
    uint16_t _port = MIN_PORT;
    uint16_t _min_port = MIN_PORT;
    uint16_t _max_port = MAX_PORT;
};

using log_ignore_entry_t = std::pair<std::regex, size_t>;

class LogIgnoreGuard {
public:
    explicit LogIgnoreGuard(const std::regex &rx);
    explicit LogIgnoreGuard(const std::string &rx);

    ~LogIgnoreGuard();

    LogIgnoreGuard(LogIgnoreGuard &&) = delete;
    LogIgnoreGuard(const LogIgnoreGuard &) = delete;

    void
    operator=(LogIgnoreGuard &&) = delete;
    void
    operator=(const LogIgnoreGuard &) = delete;

    [[nodiscard]] size_t
    getIgnoredCount() const noexcept;

private:
    std::list<log_ignore_entry_t>::iterator iter_;
};

class LogProblemCounter : private absl::LogSink {
public:
    LogProblemCounter();
    ~LogProblemCounter();

    LogProblemCounter(LogProblemCounter &&) = delete;
    LogProblemCounter(const LogProblemCounter &) = delete;

    void
    operator=(LogProblemCounter &&) = delete;
    void
    operator=(const LogProblemCounter &) = delete;

    [[nodiscard]] static size_t
    getProblemCount() noexcept;

private:
    void
    Send(const absl::LogEntry &entry) override;
};

class LogMessageCounter : private absl::LogSink {
public:
    explicit LogMessageCounter(std::string_view needle);
    ~LogMessageCounter() override;

    LogMessageCounter(LogMessageCounter &&) = delete;
    LogMessageCounter(const LogMessageCounter &) = delete;

    void
    operator=(LogMessageCounter &&) = delete;
    void
    operator=(const LogMessageCounter &) = delete;

    [[nodiscard]] size_t
    count() const noexcept;

private:
    void
    Send(const absl::LogEntry &entry) override;

    const std::string needle_;
    const absl::LogSeverityAtLeast minLogLevel_;
    std::atomic<size_t> count_ = 0;
};

struct nixlTestParam {
    std::string backendName;
    bool progressThreadEnabled;
    unsigned numWorkers;
    unsigned numThreads;
    std::string engineConfig;
    bool sglEnabled = false;
    // Empty keeps the backend default ucx_error_handling_mode.
    std::string ucxErrHandlingMode;
};

using nixl_test_t = testing::TestWithParam<nixlTestParam>;

// A payload starts with its full index and the seed, then a byte pattern, so
// swapped buffers and stale writes both show up. size must be at least 8.
void
fillPayload(void *addr, size_t size, uint32_t index, uint32_t seed);

[[nodiscard]] bool
checkPayload(const void *addr, size_t size, uint32_t index, uint32_t seed);

} // namespace gtest

#define NIXL_INSTANTIATE_TEST(_test_name,               \
                              _test_case,               \
                              _backend,                 \
                              _progress_thread_enabled, \
                              _num_workers,             \
                              _num_threads,             \
                              _engine_config)           \
    INSTANTIATE_TEST_SUITE_P(                           \
        _test_name,                                     \
        _test_case,                                     \
        testing::ValuesIn(std::vector<nixlTestParam>(   \
            {{_backend, _progress_thread_enabled, _num_workers, _num_threads, _engine_config}})));

#define NIXL_INSTANTIATE_TEST_SGL(_test_name,                                    \
                                  _test_case,                                    \
                                  _backend,                                      \
                                  _progress_thread_enabled,                      \
                                  _num_workers,                                  \
                                  _num_threads,                                  \
                                  _engine_config)                                \
    INSTANTIATE_TEST_SUITE_P(                                                    \
        _test_name,                                                              \
        _test_case,                                                              \
        testing::ValuesIn(std::vector<nixlTestParam>({{_backend,                 \
                                                       _progress_thread_enabled, \
                                                       _num_workers,             \
                                                       _num_threads,             \
                                                       _engine_config,           \
                                                       true}})));

#define NIXL_INSTANTIATE_TEST_UCX_ERR_MODE(_test_name,                           \
                                           _test_case,                           \
                                           _backend,                             \
                                           _progress_thread_enabled,             \
                                           _num_workers,                         \
                                           _num_threads,                         \
                                           _err_handling_mode)                   \
    INSTANTIATE_TEST_SUITE_P(                                                    \
        _test_name,                                                              \
        _test_case,                                                              \
        testing::ValuesIn(std::vector<nixlTestParam>({{_backend,                 \
                                                       _progress_thread_enabled, \
                                                       _num_workers,             \
                                                       _num_threads,             \
                                                       "",                       \
                                                       false,                    \
                                                       _err_handling_mode}})));

#endif /* TEST_GTEST_COMMON_H */
