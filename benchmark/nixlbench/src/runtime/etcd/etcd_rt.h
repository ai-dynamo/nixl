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

#ifndef NIXL_BENCHMARK_NIXLBENCH_SRC_RUNTIME_ETCD_ETCD_RT_H
#define NIXL_BENCHMARK_NIXLBENCH_SRC_RUNTIME_ETCD_ETCD_RT_H

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <map>
#include <vector>
#include <thread>
#include "runtime/runtime.h"

// Forward declarations for etcd client
namespace etcd {
class SyncClient;
class KeepAlive;
class Watcher;
} // namespace etcd

enum xferBenchEtcdMsgType { XFER_BENCH_ETCD_MSG_TYPE_INT = 1, XFER_BENCH_ETCD_MSG_TYPE_CHAR = 2 };

/**
 * ETCD-based runtime for XFER benchmark coordination
 * Provides process coordination and data exchange using ETCD
 */
class xferBenchEtcdRT : public xferBenchRT {
private:
    // ETCD connection settings
    const std::string stored_etcd_endpoints;
    const std::string namespace_prefix;
    std::unique_ptr<etcd::SyncClient> client;

    // Lease-based peer liveness: each rank's key is attached to a lease that
    // auto-expires if the process dies (including SIGKILL). areAllPeersAlive()
    // checks whether all peer rank keys are still present in etcd.
    std::unique_ptr<etcd::KeepAlive> keepalive;

    // Prefix watch over namespace_prefix: any put or delete from any rank (our own operations
    // included) bumps watch_seq_ under watch_mutex_, which wakes the polling waits (see
    // waitWakeup()) within milliseconds instead of a full poll interval. The poll intervals
    // remain as fallback timeouts and the deadline budgets are unchanged; a failed or dead
    // watch degrades to plain timed polling.
    std::unique_ptr<etcd::Watcher> watcher_;
    mutable std::mutex watch_mutex_;
    mutable std::condition_variable watch_cv_;
    mutable uint64_t watch_seq_ = 0;
    // Epoch as of the previous wait's return, i.e. before the caller's most recent state
    // check, so a change that lands while the caller is checking its keys is still observed.
    mutable uint64_t wait_epoch_ = 0;

    int my_rank; // Rank information
    const int global_size;
    uint64_t barrier_gen;
    // How often barrier() polls for the other ranks. A rank leaves the barrier at its first
    // poll after the last rank arrives, so ranks leave up to one interval apart.
    const std::chrono::milliseconds barrier_poll;
    // How often a point-to-point message, its acknowledgment or a reduction is polled for
    const std::chrono::milliseconds msg_poll;
    std::atomic<int> *const terminate;

    bool
    error() const {
        return terminate != nullptr && *terminate;
    };

    // Sleeps one message poll interval; false once the runtime failed or the deadline passed
    bool
    waitMsgPoll(std::chrono::steady_clock::time_point deadline) const;

    // Wakes on any namespace change (etcd watch) or after one poll interval, whichever comes
    // first; false once the runtime failed or the deadline passed.
    bool
    waitWakeup(std::chrono::steady_clock::time_point deadline,
               std::chrono::milliseconds interval) const;

    std::string
    makeTypedKey(const std::string &operation,
                 int src,
                 int dst,
                 xferBenchEtcdMsgType type = XFER_BENCH_ETCD_MSG_TYPE_INT);

    std::string
    makeKey(std::string name, int rank = -1) const {
        std::string suffix;

        if (rank > -1) {
            suffix = "/" + std::to_string(rank);
        }

        return namespace_prefix + "/" + name + suffix;
    }

public:
    xferBenchEtcdRT(const std::string &benchmark_group,
                    const std::string &etcd_endpoints,
                    const int size,
                    std::atomic<int> *terminate = nullptr,
                    std::chrono::milliseconds barrier_poll = std::chrono::seconds(3),
                    std::chrono::milliseconds msg_poll = std::chrono::seconds(3));
    ~xferBenchEtcdRT();

    // Setup function to initialize connection and perform registration
    int
    setup();

    int
    getRank() const;
    int
    getSize() const;
    // Communication methods
    int
    sendInt(int *buffer, int dest_rank) override;
    int
    recvInt(int *buffer, int src_rank) override;
    int
    broadcastInt(int *buffer, size_t count, int root_rank) override;
    int
    sendChar(char *buffer, size_t count, int dest_rank) override;
    int
    recvChar(char *buffer, size_t count, int src_rank) override;

    int
    reduceSumDouble(double *local_value, double *global_value, int dest_rank) override;

    // Barrier synchronization
    int
    barrier(const std::string &barrier_id, bool finishing = false) override;

    // Check if all peer rank keys are still present in etcd
    bool
    areAllPeersAlive() override;

    // Check if the keepalive lease is still valid
    bool
    checkKeepAlive() override;

    // Cancel keepalive and remove namespace keys before a forced _Exit()
    void
    cleanupForExit() override;
};

#endif // NIXL_BENCHMARK_NIXLBENCH_SRC_RUNTIME_ETCD_ETCD_RT_H
