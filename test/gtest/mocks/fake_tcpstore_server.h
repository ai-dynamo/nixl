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
/**
 * @file fake_tcpstore_server.h
 * @brief Lightweight in-process loopback fake c10d TCPStore server for unit tests.
 */
#ifndef NIXL_TEST_GTEST_MOCKS_FAKE_TCPSTORE_SERVER_H
#define NIXL_TEST_GTEST_MOCKS_FAKE_TCPSTORE_SERVER_H

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mocks {

/**
 * @class FakeTcpStoreServer
 * @brief In-process loopback server implementing the c10d TCPStore wire protocol subset
 *        used by nixlTcpStoreClientAsync (VALIDATE, PING, SET, GET, CHECK, WAIT, DELETE_KEY),
 *        plus fault-injection hooks for reconnect, timeout, and malformed-frame testing.
 */
class FakeTcpStoreServer {
public:
    /**
     * @brief Bind to 127.0.0.1 on an OS-assigned ephemeral port and start serving.
     * @throws std::runtime_error if pipe, socket, bind, or listen fails.
     */
    FakeTcpStoreServer() {
        int pipe_fds[2] = {-1, -1};
        if (::pipe(pipe_fds) != 0) {
            throw std::runtime_error("FakeTcpStoreServer: pipe() failed");
        }
        stopPipeReadFd_.reset(pipe_fds[0]);
        stopPipeWriteFd_.reset(pipe_fds[1]);
        setNonBlockingAndCloexec(stopPipeReadFd_.get());
        setNonBlockingAndCloexec(stopPipeWriteFd_.get());

        listenFd_.reset(::socket(AF_INET, SOCK_STREAM, 0));
        if (listenFd_.get() < 0) {
            throw std::runtime_error("FakeTcpStoreServer: socket() failed");
        }
        setNonBlockingAndCloexec(listenFd_.get());

        const int reuse = 1;
        ::setsockopt(listenFd_.get(), SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(0);
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

        if (::bind(listenFd_.get(), reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
            throw std::runtime_error("FakeTcpStoreServer: bind() failed");
        }

        socklen_t addr_len = sizeof(addr);
        if (::getsockname(listenFd_.get(), reinterpret_cast<sockaddr *>(&addr), &addr_len) != 0) {
            throw std::runtime_error("FakeTcpStoreServer: getsockname() failed");
        }
        port_ = ntohs(addr.sin_port);

        if (::listen(listenFd_.get(), 64) != 0) {
            throw std::runtime_error("FakeTcpStoreServer: listen() failed");
        }

        acceptThread_ = std::thread([this]() { acceptLoop(); });
    }

    ~FakeTcpStoreServer() {
        stop();
    }

    FakeTcpStoreServer(const FakeTcpStoreServer &) = delete;
    FakeTcpStoreServer &
    operator=(const FakeTcpStoreServer &) = delete;
    FakeTcpStoreServer(FakeTcpStoreServer &&) = delete;
    FakeTcpStoreServer &
    operator=(FakeTcpStoreServer &&) = delete;

    /**
     * @brief Return the ephemeral loopback port bound by this server.
     */
    [[nodiscard]] std::uint16_t
    port() const noexcept {
        return port_;
    }

    /**
     * @brief Return the "127.0.0.1:<port>" endpoint string suitable for NIXL_TCPSTORE_ENDPOINT.
     */
    [[nodiscard]] std::string
    endpoint() const {
        return "127.0.0.1:" + std::to_string(port_);
    }

    /**
     * @brief Return total number of client TCP connections accepted since startup.
     */
    [[nodiscard]] std::size_t
    acceptedConnectionCount() const noexcept {
        return acceptedConnections_.load(std::memory_order_acquire);
    }

    /**
     * @brief Forcefully shut down all currently active client sockets to simulate network
     *        drops while keeping the listening socket alive for reconnection tests.
     */
    void
    dropConnections() {
        {
            const std::lock_guard lock(stateMutex_);
            dropGeneration_++;
            for (const int fd : activeClientFds_) {
                ::shutdown(fd, SHUT_RDWR);
            }
        }
        storeCv_.notify_all();
    }

    /**
     * @brief Enable or disable malformed-response injection.
     *        When enabled: PING echoes an inverted nonce, CHECK reports READY so GET runs,
     *        GET sends an oversized length (> 1 GiB), DELETE_KEY sends a truncated frame and
     *        closes the socket, and WAIT sends an invalid status byte and closes the socket.
     */
    void
    setInjectMalformedResponse(bool enabled) noexcept {
        injectMalformedResponse_.store(enabled, std::memory_order_release);
    }

    /**
     * @brief Configure an artificial per-command processing delay for timeout tests.
     *        Interrupted immediately on dropConnections() or server destruction.
     */
    void
    setDelay(std::chrono::milliseconds delay) noexcept {
        delayMs_.store(std::max<std::int64_t>(0, delay.count()), std::memory_order_release);
    }

private:
    // c10d TCPStore wire constants matching src/core/nixl_tcpstore_client_async.cpp.
    static constexpr std::uint32_t validation_magic = 0x3C85F7CEu;
    static constexpr std::uint64_t max_blob_bytes = 1ULL << 30; // 1 GiB
    static constexpr std::uint64_t max_frame_bytes = 64ULL << 20; // 64 MiB safety cap
    static constexpr std::uint64_t max_keys_per_query = 10000;

    enum class query_type_t : std::uint8_t {
        VALIDATE = 0,
        SET = 1,
        GET = 3,
        CHECK = 5,
        WAIT = 6,
        DELETE_KEY = 8,
        PING = 13,
    };

    enum class check_response_t : std::uint8_t {
        READY = 0,
        NOT_READY = 1,
    };

    enum class wait_response_t : std::uint8_t {
        STOP_WAITING = 0,
    };

    class scopedFd {
    public:
        scopedFd() = default;

        explicit scopedFd(int fd) noexcept : fd_(fd) {}

        ~scopedFd() {
            reset(-1);
        }

        scopedFd(const scopedFd &) = delete;
        scopedFd &
        operator=(const scopedFd &) = delete;

        scopedFd(scopedFd &&other) noexcept : fd_(std::exchange(other.fd_, -1)) {}

        scopedFd &
        operator=(scopedFd &&other) noexcept {
            if (this != &other) {
                reset(std::exchange(other.fd_, -1));
            }
            return *this;
        }

        [[nodiscard]] int
        get() const noexcept {
            return fd_;
        }

        void
        reset(int new_fd = -1) noexcept {
            if (fd_ >= 0) {
                ::close(fd_);
            }
            fd_ = new_fd;
        }

    private:
        int fd_ = -1;
    };

    struct clientWorker {
        std::thread thread;
        std::atomic<bool> done{false};
    };

    static void
    setNonBlockingAndCloexec(int fd) noexcept {
        const int flags = ::fcntl(fd, F_GETFL, 0);
        if (flags >= 0) {
            ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        }
        const int fd_flags = ::fcntl(fd, F_GETFD, 0);
        if (fd_flags >= 0) {
            ::fcntl(fd, F_SETFD, fd_flags | FD_CLOEXEC);
        }
    }

    void
    stop() {
        bool expected = false;
        if (!stopRequested_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
            return;
        }

        {
            const std::lock_guard lock(stateMutex_);
            stop_.store(true, std::memory_order_release);
            for (const int fd : activeClientFds_) {
                ::shutdown(fd, SHUT_RDWR);
            }
        }

        const std::uint8_t wake = 1;
        if (stopPipeWriteFd_.get() >= 0) {
            const ssize_t written = ::write(stopPipeWriteFd_.get(), &wake, sizeof(wake));
            (void)written;
        }
        storeCv_.notify_all();

        if (acceptThread_.joinable()) {
            acceptThread_.join();
        }

        listenFd_.reset(-1);
        stopPipeReadFd_.reset(-1);
        stopPipeWriteFd_.reset(-1);
    }

    void
    reapFinishedWorkers(std::vector<std::unique_ptr<clientWorker>> &workers) {
        auto it = workers.begin();
        while (it != workers.end()) {
            if ((*it)->done.load(std::memory_order_acquire)) {
                if ((*it)->thread.joinable()) {
                    (*it)->thread.join();
                }
                it = workers.erase(it);
            } else {
                ++it;
            }
        }
    }

    void
    acceptLoop() {
        std::vector<std::unique_ptr<clientWorker>> workers;

        while (!stop_.load(std::memory_order_acquire)) {
            pollfd fds[2];
            fds[0].fd = listenFd_.get();
            fds[0].events = POLLIN;
            fds[0].revents = 0;
            fds[1].fd = stopPipeReadFd_.get();
            fds[1].events = POLLIN;
            fds[1].revents = 0;

            const int rc = ::poll(fds, 2, -1);
            if (rc < 0) {
                if (errno == EINTR) {
                    continue;
                }
                break;
            }
            if (stop_.load(std::memory_order_acquire) || (fds[1].revents & POLLIN) != 0) {
                break;
            }
            if ((fds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
                break;
            }
            if ((fds[0].revents & POLLIN) == 0) {
                continue;
            }

            const int raw_fd = ::accept(listenFd_.get(), nullptr, nullptr);
            if (raw_fd < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
                    continue;
                }
                break;
            }

            scopedFd client_fd(raw_fd);
            const int nodelay = 1;
            ::setsockopt(client_fd.get(), IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

            reapFinishedWorkers(workers);

            std::uint64_t conn_drop_gen = 0;
            {
                const std::lock_guard lock(stateMutex_);
                if (stop_.load(std::memory_order_acquire)) {
                    break;
                }
                conn_drop_gen = dropGeneration_;
                activeClientFds_.push_back(client_fd.get());
            }

            acceptedConnections_.fetch_add(1, std::memory_order_release);

            auto worker = std::make_unique<clientWorker>();
            clientWorker *worker_ptr = worker.get();
            worker->thread =
                std::thread([this, fd = std::move(client_fd), conn_drop_gen, worker_ptr]() mutable {
                    handleClient(std::move(fd), conn_drop_gen);
                    worker_ptr->done.store(true, std::memory_order_release);
                });
            workers.push_back(std::move(worker));
        }

        {
            const std::lock_guard lock(stateMutex_);
            stop_.store(true, std::memory_order_release);
            for (const int fd : activeClientFds_) {
                ::shutdown(fd, SHUT_RDWR);
            }
        }
        storeCv_.notify_all();

        for (auto &worker : workers) {
            if (worker->thread.joinable()) {
                worker->thread.join();
            }
        }
    }

    [[nodiscard]] bool
    waitSocket(int fd, short events) const {
        while (!stop_.load(std::memory_order_acquire)) {
            pollfd fds[2];
            fds[0].fd = fd;
            fds[0].events = events;
            fds[0].revents = 0;
            fds[1].fd = stopPipeReadFd_.get();
            fds[1].events = POLLIN;
            fds[1].revents = 0;

            const int rc = ::poll(fds, 2, -1);
            if (rc < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return false;
            }
            if (stop_.load(std::memory_order_acquire) || (fds[1].revents & POLLIN) != 0) {
                return false;
            }
            if ((fds[0].revents & (POLLERR | POLLNVAL)) != 0) {
                return false;
            }
            if ((fds[0].revents & events) != 0) {
                return true;
            }
            if ((fds[0].revents & POLLHUP) != 0) {
                return false;
            }
        }
        return false;
    }

    [[nodiscard]] bool
    readExact(int fd, void *buf, std::size_t len) const {
        auto *out = static_cast<std::uint8_t *>(buf);
        std::size_t offset = 0;
        while (offset < len) {
            if (!waitSocket(fd, POLLIN)) {
                return false;
            }
            const ssize_t n = ::recv(fd, out + offset, len - offset, 0);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return false;
            }
            if (n == 0) {
                return false;
            }
            offset += static_cast<std::size_t>(n);
        }
        return true;
    }

    [[nodiscard]] bool
    writeAll(int fd, const void *buf, std::size_t len) const {
        const auto *in = static_cast<const std::uint8_t *>(buf);
        std::size_t offset = 0;
        while (offset < len) {
            if (!waitSocket(fd, POLLOUT)) {
                return false;
            }
            const ssize_t n = ::send(fd, in + offset, len - offset, MSG_NOSIGNAL);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return false;
            }
            if (n == 0) {
                return false;
            }
            offset += static_cast<std::size_t>(n);
        }
        return true;
    }

    template<typename T>
    [[nodiscard]] bool
    readPod(int fd, T &value) const {
        return readExact(fd, &value, sizeof(T));
    }

    template<typename T>
    [[nodiscard]] bool
    writePod(int fd, const T &value) const {
        return writeAll(fd, &value, sizeof(T));
    }

    [[nodiscard]] bool
    readString(int fd, std::string &out) const {
        std::uint64_t len = 0;
        if (!readPod(fd, len) || len > max_frame_bytes) {
            return false;
        }
        out.resize(static_cast<std::size_t>(len));
        if (len == 0) {
            return true;
        }
        return readExact(fd, out.data(), out.size());
    }

    [[nodiscard]] bool
    readBytes(int fd, std::vector<std::uint8_t> &out) const {
        std::uint64_t len = 0;
        if (!readPod(fd, len) || len > max_frame_bytes) {
            return false;
        }
        out.resize(static_cast<std::size_t>(len));
        if (len == 0) {
            return true;
        }
        return readExact(fd, out.data(), out.size());
    }

    [[nodiscard]] bool
    readKeyList(int fd, std::vector<std::string> &keys) const {
        std::uint64_t count = 0;
        if (!readPod(fd, count) || count > max_keys_per_query) {
            return false;
        }
        keys.clear();
        keys.reserve(static_cast<std::size_t>(count));
        for (std::uint64_t i = 0; i < count; ++i) {
            std::string key;
            if (!readString(fd, key)) {
                return false;
            }
            keys.push_back(std::move(key));
        }
        return true;
    }

    [[nodiscard]] bool
    applyDelay(std::uint64_t conn_drop_gen) {
        const std::int64_t delay_ms = delayMs_.load(std::memory_order_acquire);
        if (delay_ms <= 0) {
            return !stop_.load(std::memory_order_acquire);
        }
        std::unique_lock lock(stateMutex_);
        storeCv_.wait_for(lock, std::chrono::milliseconds(delay_ms), [this, conn_drop_gen]() {
            return stop_.load(std::memory_order_acquire) || dropGeneration_ != conn_drop_gen;
        });
        return !stop_.load(std::memory_order_acquire) && dropGeneration_ == conn_drop_gen;
    }

    [[nodiscard]] bool
    allKeysPresentLocked(const std::vector<std::string> &keys) const {
        for (const auto &key : keys) {
            if (store_.find(key) == store_.end()) {
                return false;
            }
        }
        return true;
    }

    void
    unregisterClientFd(int fd) {
        const std::lock_guard lock(stateMutex_);
        auto it = std::find(activeClientFds_.begin(), activeClientFds_.end(), fd);
        if (it != activeClientFds_.end()) {
            activeClientFds_.erase(it);
        }
    }

    void
    handleClient(scopedFd client_fd, std::uint64_t conn_drop_gen) {
        const int fd = client_fd.get();
        while (processCommand(fd, conn_drop_gen)) {}
        unregisterClientFd(fd);
    }

    [[nodiscard]] bool
    processCommand(int fd, std::uint64_t conn_drop_gen) {
        std::uint8_t raw_cmd = 0;
        if (!readPod(fd, raw_cmd)) {
            return false;
        }

        switch (static_cast<query_type_t>(raw_cmd)) {
        case query_type_t::VALIDATE: {
            std::uint32_t magic = 0;
            if (!readPod(fd, magic)) {
                return false;
            }
            return magic == validation_magic;
        }
        case query_type_t::PING: {
            std::uint32_t nonce = 0;
            if (!readPod(fd, nonce) || !applyDelay(conn_drop_gen)) {
                return false;
            }
            if (injectMalformedResponse_.load(std::memory_order_acquire)) {
                nonce ^= 0xFFFFFFFFu;
            }
            return writePod(fd, nonce);
        }
        case query_type_t::SET: {
            std::string key;
            std::vector<std::uint8_t> value;
            if (!readString(fd, key) || !readBytes(fd, value) || !applyDelay(conn_drop_gen)) {
                return false;
            }
            {
                const std::lock_guard lock(stateMutex_);
                store_[std::move(key)] = std::move(value);
            }
            storeCv_.notify_all();
            return true;
        }
        case query_type_t::GET: {
            std::string key;
            if (!readString(fd, key) || !applyDelay(conn_drop_gen)) {
                return false;
            }
            if (injectMalformedResponse_.load(std::memory_order_acquire)) {
                const std::uint64_t oversized = max_blob_bytes + 1;
                return writePod(fd, oversized);
            }
            std::vector<std::uint8_t> value;
            {
                const std::lock_guard lock(stateMutex_);
                auto it = store_.find(key);
                if (it != store_.end()) {
                    value = it->second;
                }
            }
            const std::uint64_t len = value.size();
            if (!writePod(fd, len)) {
                return false;
            }
            if (len > 0 && !writeAll(fd, value.data(), value.size())) {
                return false;
            }
            return true;
        }
        case query_type_t::CHECK: {
            std::vector<std::string> keys;
            if (!readKeyList(fd, keys) || !applyDelay(conn_drop_gen)) {
                return false;
            }
            auto resp = check_response_t::NOT_READY;
            if (injectMalformedResponse_.load(std::memory_order_acquire)) {
                resp = check_response_t::READY;
            } else {
                const std::lock_guard lock(stateMutex_);
                if (allKeysPresentLocked(keys)) {
                    resp = check_response_t::READY;
                }
            }
            return writePod(fd, static_cast<std::uint8_t>(resp));
        }
        case query_type_t::WAIT: {
            std::vector<std::string> keys;
            if (!readKeyList(fd, keys) || !applyDelay(conn_drop_gen)) {
                return false;
            }
            {
                std::unique_lock lock(stateMutex_);
                storeCv_.wait(lock, [this, conn_drop_gen, &keys]() {
                    return stop_.load(std::memory_order_acquire) ||
                        dropGeneration_ != conn_drop_gen || allKeysPresentLocked(keys);
                });
                if (stop_.load(std::memory_order_acquire) || dropGeneration_ != conn_drop_gen) {
                    return false;
                }
            }
            if (injectMalformedResponse_.load(std::memory_order_acquire)) {
                const std::uint8_t invalid = 0xFFu;
                (void)writePod(fd, invalid);
                return false;
            }
            return writePod(fd, static_cast<std::uint8_t>(wait_response_t::STOP_WAITING));
        }
        case query_type_t::DELETE_KEY: {
            std::string key;
            if (!readString(fd, key) || !applyDelay(conn_drop_gen)) {
                return false;
            }
            if (injectMalformedResponse_.load(std::memory_order_acquire)) {
                const std::uint8_t truncated[2] = {0xDEu, 0xADu};
                (void)writeAll(fd, truncated, sizeof(truncated));
                return false;
            }
            std::int64_t deleted = 0;
            {
                const std::lock_guard lock(stateMutex_);
                deleted = static_cast<std::int64_t>(store_.erase(key));
            }
            return writePod(fd, deleted);
        }
        }

        return false;
    }

    scopedFd listenFd_;
    scopedFd stopPipeReadFd_;
    scopedFd stopPipeWriteFd_;
    std::uint16_t port_ = 0;

    std::atomic<bool> stopRequested_{false};
    std::atomic<bool> stop_{false};
    std::atomic<bool> injectMalformedResponse_{false};
    std::atomic<std::int64_t> delayMs_{0};
    std::atomic<std::size_t> acceptedConnections_{0};

    std::mutex stateMutex_;
    std::condition_variable storeCv_;
    std::uint64_t dropGeneration_ = 0;
    std::vector<int> activeClientFds_;
    std::unordered_map<std::string, std::vector<std::uint8_t>> store_;

    std::thread acceptThread_;
};

} // namespace mocks

#endif // NIXL_TEST_GTEST_MOCKS_FAKE_TCPSTORE_SERVER_H
