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

#ifndef NIXL_BENCHMARK_NIXLBENCH_SRC_WORKER_NIXL_NIXL_WORKER_H
#define NIXL_BENCHMARK_NIXLBENCH_SRC_WORKER_NIXL_NIXL_WORKER_H

#include "config.h"
#include <iostream>
#include <string>
#include <utility>
#include <variant>
#include <vector>
#include <optional>
#include <memory>
#include <span>
#include <unistd.h>
#include <functional>
#include <nixl.h>
#include <nixl_types.h>
#include "utils/utils.h"
#include "worker/worker.h"
#include <random>
#include "worker/nixl/nixl_mem_region.h"

// Use shared GusliDeviceConfig and parseGusliDeviceList declared in utils.h

class xferBenchNixlWorker: public xferBenchWorker {
    private:
        nixlAgent* agent;
        nixlBackendH* backend_engine;
        nixl_mem_t seg_type;
        std::vector<xferFileState> remote_fds;
        std::vector<NixlMemRegion> remote_regs_;
        std::vector<NixlMemRegion> local_regs_;
        // DOCA_MEMOS uses raw IOV lists (not NixlMemRegion) because the OBJ_SEG
        // cleanup path would call rmObj, which DOCA_MEMOS does not support.
        std::vector<std::vector<xferBenchIOV>> remote_iovs;
        std::vector<GusliDeviceConfig> gusli_devices;
        std::string remote_agent_name;
        std::optional<xferBenchIOV> completion_counter_iov;
        std::string wqs_run_prefix_;
        uint64_t next_wqs_object_ = 0;

    public:
        explicit xferBenchNixlWorker(const std::vector<std::string> &devices);
        ~xferBenchNixlWorker() override;

        // Memory management
        std::vector<std::vector<xferBenchIOV>> allocateMemory(int num_threads) override;
        void deallocateMemory(std::vector<std::vector<xferBenchIOV>> &iov_lists) override;

        // Communication and synchronization
        int exchangeMetadata() override;
        std::vector<std::vector<xferBenchIOV>>
        exchangeIOV(const std::vector<std::vector<xferBenchIOV>> &local_iov_lists,
                    size_t block_size) override;
        void
        poll(size_t block_size) override;
        int
        synchronizeStart();

        // Data operations
        std::variant<xferBenchStats, int>
        transfer(size_t block_size,
                 const std::vector<std::vector<xferBenchIOV>> &local_iov_lists,
                 const std::vector<std::vector<xferBenchIOV>> &remote_iov_lists) override;

        bool
        validateTransfer(bool is_initiator,
                         std::vector<std::vector<xferBenchIOV>> &local_iov_lists,
                         std::vector<std::vector<xferBenchIOV>> &remote_iov_lists) override;

        bool
        readRemoteForVerify(const xferBenchIOV &iov, void *dst, size_t len) override;

    private:
        nixl_status_t
        transferObjects(nixl_xfer_op_t operation,
                        const std::vector<xferBenchIOV> &local,
                        const std::vector<xferBenchIOV> &remote);
        std::optional<xferBenchIOV>
        initBasicDescDram(size_t buffer_size, int mem_dev_id);
        std::optional<xferBenchIOV>
        initBasicDescVram(size_t buffer_size, int mem_dev_id);
        std::optional<xferBenchIOV>
        initBasicDescFile(size_t buffer_size, xferFileState &fstate, int mem_dev_id);
        std::optional<xferBenchIOV>
        initBasicDescObj(size_t buffer_size, int mem_dev_id, std::string name);
        // Issue one NIXL_WRITE loopback from a TARGET-pattern DRAM buffer to every
        // remote_iov. Used to pre-populate object-storage backends before a READ benchmark.
        bool
        seedObjectsLoopback(const std::vector<xferBenchIOV> &remote_iovs, size_t len);
        // Register local_buf as DRAM_SEG, issue op against the OBJ_SEG remote_iovs (each
        // paired with local_buf) through the bench's own agent, poll the request to a
        // terminal state, then release the request and deregister. A signal stops further
        // status reporting but the poll continues draining until the backend is done
        // with local_buf.
        bool
        objLoopback(const std::vector<xferBenchIOV> &remote_iovs,
                    void *local_buf,
                    size_t len,
                    nixl_xfer_op_t op);
        std::optional<xferBenchIOV>
        initBasicDescBlk(size_t buffer_size, int mem_dev_id, size_t dev_offset);
        bool
        ensureFileHasConsistencyData(const GusliDeviceConfig &device, size_t size);
        uint64_t
        getFileOffset(size_t current_offset, size_t max_offset_in_blocks, size_t block_size);
        void
        releaseMemView(nixlMemViewH &mvh);
        nixlMemViewH
        prepareGPULocalView(std::span<const std::vector<xferBenchIOV>> local_iov_lists);
        nixlMemViewH
        prepareGPURemoteView(std::span<const std::vector<xferBenchIOV>> remote_iov_lists);
        std::optional<xferBenchIOV>
        initCompletionCounterVram();
        bool
        waitForDeviceCompletionCounter(const xferBenchIOV &counter_iov,
                                       uint64_t expected_value,
                                       const char *phase,
                                       const std::function<void()> &checkLiveness);

        std::mt19937_64 default_rng_;
};

#endif // NIXL_BENCHMARK_NIXLBENCH_SRC_WORKER_NIXL_NIXL_WORKER_H
