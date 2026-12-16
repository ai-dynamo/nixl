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

#include "common.h"
#include <cstdio>
#include <iostream>
#include <iomanip>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stack>
#include <optional>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <random>
#include "absl/log/globals.h"
#include "absl/log/log_sink_registry.h"

namespace gtest {

Logger::Logger(const std::string &title)
{
    std::cout << "[ " << std::setw(8) << title << " ] ";
}

Logger::~Logger()
{
    std::cout << std::endl;
}

void ScopedEnv::addVar(const std::string &name, const std::string &value)
{
    m_vars.emplace(name, value);
}

void
ScopedEnv::unsetVar(const std::string &name) {
    m_vars.emplace(name, std::nullopt);
}

void
ScopedEnv::popVar() {
    m_vars.pop();
}

// Pop in reverse order: destroying m_vars directly runs front first, which
// restores a variable set more than once to an intermediate value.
ScopedEnv::~ScopedEnv() {
    while (!m_vars.empty()) {
        m_vars.pop();
    }
}

ScopedEnv::Variable::Variable(const std::string &name, const std::optional<std::string> &value)
    : m_name(name) {
    const char* backup = getenv(name.c_str());

    if (backup != nullptr) {
        m_prev_value = backup;
    }

    if (value) {
        setenv(name.c_str(), value->c_str(), 1);
    } else {
        unsetenv(name.c_str());
    }
}

ScopedEnv::Variable::Variable(Variable &&other)
    : m_prev_value(std::move(other.m_prev_value)),
      m_name(std::move(other.m_name))
{
    // The moved-from object should be invalidated
    assert(other.m_name.empty());
}

ScopedEnv::Variable::~Variable()
{
    if (m_name.empty()) {
        return;
    }

    if (m_prev_value) {
        setenv(m_name.c_str(), m_prev_value->c_str(), 1);
    } else {
        unsetenv(m_name.c_str());
    }
}

PortAllocator &
PortAllocator::instance() {
    static PortAllocator _instance;
    return _instance;
}

void
PortAllocator::set_min_port(uint16_t min_port) {
    _min_port = min_port;
    _port = _min_port;
}

void
PortAllocator::set_max_port(uint16_t max_port) {
    _max_port = max_port;
}

bool
PortAllocator::is_port_available(uint16_t port) {
    struct sockaddr_in addr = {
        .sin_family = AF_INET, .sin_port = htons(port), .sin_addr = {.s_addr = INADDR_ANY}};

    const auto sock_fd = socket(AF_INET, SOCK_STREAM, 0);
    const auto ret = bind(sock_fd, (struct sockaddr *)&addr, sizeof(addr));
    close(sock_fd);
    return ret == 0;
}

uint16_t
PortAllocator::next_tcp_port() {
    PortAllocator &instance = PortAllocator::instance();
    std::lock_guard<std::mutex> lock(instance._mutex);
    const int port_range = instance._max_port - instance._min_port;

    for (int scanned = 0; scanned < port_range; scanned++) {
        if (is_port_available(instance._port)) {
            return instance._port++;
        }

        instance._port++;

        if (instance._port >= instance._max_port) {
            instance._port = instance._min_port;
        }
    }

    throw std::runtime_error("No port available in range: " + std::to_string(instance._min_port) +
                             " - " + std::to_string(instance._max_port));
}

namespace {
    std::mutex log_problem_mutex;
    size_t global_problem_count = 0;
    std::list<log_ignore_entry_t> log_problem_ignore;

} // namespace

LogIgnoreGuard::LogIgnoreGuard(const std::regex &rx) {
    const std::lock_guard lock(log_problem_mutex);
    log_problem_ignore.emplace_front(rx, 0);
    iter_ = log_problem_ignore.begin();
}

LogIgnoreGuard::LogIgnoreGuard(const std::string &rx)
    : LogIgnoreGuard(std::regex(rx, std::regex_constants::extended)) {}

LogIgnoreGuard::~LogIgnoreGuard() {
    const std::lock_guard lock(log_problem_mutex);
    log_problem_ignore.erase(iter_);
}

size_t
LogIgnoreGuard::getIgnoredCount() const noexcept {
    const std::lock_guard lock(log_problem_mutex);
    return iter_->second;
}

LogProblemCounter::LogProblemCounter() {
    absl::AddLogSink(static_cast<absl::LogSink *>(this));
}

LogProblemCounter::~LogProblemCounter() {
    absl::RemoveLogSink(static_cast<absl::LogSink *>(this));
}

size_t
LogProblemCounter::getProblemCount() noexcept {
    const std::lock_guard lock(log_problem_mutex);
    return global_problem_count;
}

void
LogProblemCounter::Send(const absl::LogEntry &entry) {
    if (entry.log_severity() == absl::LogSeverity::kInfo) {
        return;
    }

    bool matched = false;
    const std::string msg(entry.text_message());
    {
        const std::lock_guard lock(log_problem_mutex);
        for (auto &[rx, count] : log_problem_ignore) {
            if (std::regex_search(msg, rx)) {
                matched = true;
                ++count;
            }
        }

        if (matched) {
            return;
        }

        ++global_problem_count;
    }

    std::cerr << "ATTENTION: Unexpected NIXL warning or error detected!" << std::endl;
    std::cerr << "ATTENTION: Message is '" << msg << '\'' << std::endl;
}

LogMessageCounter::LogMessageCounter(std::string_view needle)
    : needle_(needle),
      minLogLevel_(absl::MinLogLevel()) {
    absl::SetMinLogLevel(absl::LogSeverityAtLeast::kInfo);
    absl::AddLogSink(static_cast<absl::LogSink *>(this));
}

LogMessageCounter::~LogMessageCounter() {
    absl::RemoveLogSink(static_cast<absl::LogSink *>(this));
    absl::SetMinLogLevel(minLogLevel_);
}

size_t
LogMessageCounter::count() const noexcept {
    return count_.load(std::memory_order_relaxed);
}

void
LogMessageCounter::Send(const absl::LogEntry &entry) {
    if (entry.text_message().find(needle_) != std::string_view::npos) {
        count_.fetch_add(1, std::memory_order_relaxed);
    }
}

static std::vector<uint8_t>
payloadBytes(size_t size, uint32_t index, uint32_t seed) {
    assert(size >= sizeof(index) + sizeof(seed));
    std::vector<uint8_t> bytes(size);
    for (size_t i = 0; i < size; ++i) {
        bytes[i] = static_cast<uint8_t>(seed + index + i);
    }
    std::memcpy(bytes.data(), &index, sizeof(index));
    std::memcpy(bytes.data() + sizeof(index), &seed, sizeof(seed));
    return bytes;
}

void
fillPayload(void *addr, size_t size, uint32_t index, uint32_t seed) {
    const auto bytes = payloadBytes(size, index, seed);
    std::memcpy(addr, bytes.data(), bytes.size());
}

bool
checkPayload(const void *addr, size_t size, uint32_t index, uint32_t seed) {
    const auto bytes = payloadBytes(size, index, seed);
    return std::memcmp(addr, bytes.data(), bytes.size()) == 0;
}

namespace {

class TapTestEventListener final : public testing::EmptyTestEventListener {
public:
    explicit TapTestEventListener(FILE *out) : out_(out) {}

    ~TapTestEventListener() override {
        if (out_ != nullptr) {
            std::fflush(out_);
            std::fclose(out_);
        }
    }

    void
    OnTestProgramStart(const testing::UnitTest &unit_test) override {
        std::fprintf(out_, "TAP version 13\n1..%d\n", unit_test.test_to_run_count());
        std::fflush(out_);
    }

    void
    OnTestPartResult(const testing::TestPartResult &result) override {
        if (!result.failed()) {
            return;
        }
        const char *file = result.file_name() ? result.file_name() : "<unknown>";
        std::fprintf(out_, "# %s:%d:\n", file, result.line_number());
        std::string_view summary = result.summary() ? result.summary() : "";
        while (!summary.empty()) {
            const size_t nl = summary.find('\n');
            const std::string_view line = summary.substr(0, nl);
            std::fprintf(out_, "# %.*s\n", static_cast<int>(line.size()), line.data());
            if (nl == std::string_view::npos) {
                break;
            }
            summary.remove_prefix(nl + 1);
        }
        std::fflush(out_);
    }

    void
    OnTestEnd(const testing::TestInfo &test_info) override {
        ++index_;
        const auto *res = test_info.result();
        if (res->Failed()) {
            std::fprintf(out_,
                         "not ok %d - %s.%s\n",
                         index_,
                         test_info.test_suite_name(),
                         test_info.name());
        } else if (res->Skipped()) {
            std::fprintf(out_,
                         "ok %d - %s.%s # SKIP\n",
                         index_,
                         test_info.test_suite_name(),
                         test_info.name());
        } else {
            std::fprintf(
                out_, "ok %d - %s.%s\n", index_, test_info.test_suite_name(), test_info.name());
        }
        std::fflush(out_);
    }

private:
    FILE *out_;
    int index_ = 0;
};

} // namespace

void
maybeEnableTapOutput(int &argc, char **argv) {
    bool enable_tap = false;
    int write_idx = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--tap") {
            enable_tap = true;
            continue;
        }
        argv[write_idx++] = argv[i];
    }
    argc = write_idx;
    if (!enable_tap) {
        return;
    }

    std::cout.flush();
    std::fflush(stdout);
    const int saved_stdout = dup(STDOUT_FILENO);
    if (saved_stdout < 0) {
        return;
    }
    FILE *tap_out = fdopen(saved_stdout, "w");
    if (tap_out == nullptr) {
        close(saved_stdout);
        return;
    }
    dup2(STDERR_FILENO, STDOUT_FILENO);

    auto &listeners = testing::UnitTest::GetInstance()->listeners();
    delete listeners.Release(listeners.default_result_printer());
    listeners.Append(new TapTestEventListener(tap_out));
}

} // namespace gtest
