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

#include "config.h"
#include <iostream>
#include <nixl.h>
#include <sys/time.h>
#include "utils/utils.h"
#include "utils/memos_buffer.h"
#if HAVE_RAW_CLI
#include "utils/raw_cli.h"
#endif
#include "utils/scope_guard.h"
#include "worker/nixl/nixl_worker.h"
#if HAVE_NVSHMEM && HAVE_CUDA
#include "worker/nvshmem/nvshmem_worker.h"
#endif
#include <unistd.h>
#include <memory>
#include <csignal>
#include <filesystem>
#include <fstream>

static std::pair<size_t, size_t>
getStrideScheme(xferBenchWorker &worker, int num_threads) {
    int initiator_device, target_device;
    size_t buffer_size, count, stride;

    initiator_device = xferBenchConfig::num_initiator_dev;
    target_device = xferBenchConfig::num_target_dev;

    // Default value
    count = 1;
    buffer_size = xferBenchConfig::total_buffer_size / (initiator_device * num_threads);

    // TODO: add macro for schemes
    // Maybe, we can squeze ONE_TO_MANY and MANY_TO_ONE into TP scheme
    if (XFERBENCH_SCHEME_ONE_TO_MANY == xferBenchConfig::scheme) {
        if (worker.isInitiator()) {
            count = target_device;
        }
    } else if (XFERBENCH_SCHEME_MANY_TO_ONE == xferBenchConfig::scheme) {
        if (worker.isTarget()) {
            count = initiator_device;
        }
    } else if (XFERBENCH_SCHEME_TP == xferBenchConfig::scheme) {
        if (worker.isInitiator()) {
            if (initiator_device < target_device) {
                count = target_device / initiator_device;
            }
        } else if (worker.isTarget()) {
            if (target_device < initiator_device) {
                count = initiator_device / target_device;
            }
        }
    }
    stride = buffer_size / count;

    // For hugepages: ensure stride is a multiple of 2MB so addresses stay 2MB-aligned
    // This ensures dev_offset = (i * stride) % iov.len is always a multiple of 2MB
    if (xferBenchConfig::use_hugepages) {
        stride = ROUND_UP(stride, HUGEPAGE_SIZE);
    }

    return std::make_pair(count, stride);
}

static std::vector<std::vector<xferBenchIOV>>
createTransferDescLists(xferBenchWorker &worker,
                        std::vector<std::vector<xferBenchIOV>> &iov_lists,
                        size_t block_size,
                        size_t batch_size,
                        int num_threads) {
    auto [count, stride] = getStrideScheme(worker, num_threads);
    std::vector<std::vector<xferBenchIOV>> xfer_lists;

    for (const auto &iov_list : iov_lists) {
        std::vector<xferBenchIOV> xfer_list;

        for (const auto &iov : iov_list) {
            for (size_t i = 0; i < count; i++) {
                size_t dev_offset =
                    xferBenchConfig::memos_reuse_local ? 0 : ((i * stride) % iov.len);

                for (size_t j = 0; j < batch_size; j++) {
                    size_t block_offset;
                    if (xferBenchConfig::memos_reuse_local) {
                        // Reuse is validated as single-device SG/pairwise only.
                        if (count != 1) {
                            throw std::invalid_argument("MEMOS reuse requires one local region");
                        }
                        block_offset =
                            nixlbench::memosLocalBufferOffset(j,
                                                              block_size,
                                                              xferBenchConfig::max_batch_size,
                                                              xferBenchConfig::pipeline_depth,
                                                              iov.len);
                    } else {
                        block_offset = ((j * block_size) % iov.len);
                    }
                    if (block_offset + block_size > iov.len) {
                        // Prevent memory overflow when iov.len is not divisible by block_size
                        block_offset = 0;
                    }
                    xfer_list.push_back(xferBenchIOV((iov.addr + dev_offset) + block_offset,
                                                     block_size,
                                                     iov.devId,
                                                     iov.metaInfo));
                }
            }
        }

        xfer_lists.push_back(xfer_list);
    }

    return xfer_lists;
}

static int
processBatchSizes(xferBenchWorker &worker,
                  std::vector<std::vector<xferBenchIOV>> &iov_lists,
                  size_t block_size,
                  int num_threads,
                  xferBenchStatsWriter &stats_writer) {
    for (size_t batch_size = xferBenchConfig::start_batch_size;
         !worker.signaled() && batch_size <= xferBenchConfig::max_batch_size;
         batch_size *= 2) {
        const int descriptor_depth = xferBenchConfig::worker_type == XFERBENCH_WORKER_NIXL ?
            xferBenchConfig::iterationPlan(block_size).descriptor_depth :
            xferBenchConfig::pipeline_depth;
        size_t effective_batch = xferBenchConfig::memos_keys_per_thread != 0 ?
            xferBenchConfig::memos_keys_per_thread :
            batch_size * descriptor_depth;
        auto local_trans_lists =
            createTransferDescLists(worker, iov_lists, block_size, effective_batch, num_threads);

        if (worker.isTarget() && xferBenchConfig::isStorageBackend()) {
            std::cerr << "storage backend should be always an initiator" << std::endl;
            return EXIT_FAILURE;
        }

        for (int repeat = 0; !worker.signaled() && repeat < xferBenchConfig::batch_repeat;
             ++repeat) {
            if (worker.isTarget()) {
                worker.exchangeIOV(local_trans_lists, block_size);
                worker.poll(block_size);

                if (!worker.validateTransfer(false, local_trans_lists, local_trans_lists)) {
                    return EXIT_FAILURE;
                }
            } else if (worker.isInitiator()) {
                std::vector<std::vector<xferBenchIOV>> remote_trans_lists(
                    worker.exchangeIOV(local_trans_lists, block_size));

                auto result = worker.transfer(block_size, local_trans_lists, remote_trans_lists);
                if (std::holds_alternative<int>(result)) {
                    return 1;
                }

                if (!worker.validateTransfer(true, local_trans_lists, remote_trans_lists)) {
                    return EXIT_FAILURE;
                }

                if (!stats_writer.write(
                        block_size, batch_size, std::get<xferBenchStats>(std::move(result)))) {
                    return EXIT_FAILURE;
                }
            }
        }
    }

    return 0;
}

namespace {
[[nodiscard]] std::unique_ptr<xferBenchWorker>
createWorker() {
    if (xferBenchConfig::worker_type == XFERBENCH_WORKER_NIXL) {
        std::vector<std::string> devices = xferBenchConfig::parseDeviceList();
        if (devices.empty()) {
            std::cerr << "Failed to parse device list" << std::endl;
            return nullptr;
        }
        return std::make_unique<xferBenchNixlWorker>(devices);
    } else if (xferBenchConfig::worker_type == XFERBENCH_WORKER_NVSHMEM) {
#if HAVE_NVSHMEM && HAVE_CUDA
        return std::make_unique<xferBenchNvshmemWorker>();
#else
        std::cerr << "NVSHMEM worker requested but NVSHMEM or CUDA is not available" << std::endl;
        return nullptr;
#endif
    } else {
        std::cerr << "Unsupported worker type: " << xferBenchConfig::worker_type << std::endl;
        return nullptr;
    }
}

[[nodiscard]] bool
writesResultFile(xferBenchWorker &worker) {
    return !xferBenchConfig::results_dir.empty() && worker.isInitiator() &&
        (!IS_PAIRWISE_AND_SG() || worker.isMasterRank());
}
} // namespace

static int
runBenchmark() {
    int ret = 0;
    int num_workers = xferBenchConfig::workerNum();

    // Create the appropriate worker based on worker configuration
    std::unique_ptr<xferBenchWorker> worker_ptr = createWorker();
    if (!worker_ptr) {
        return EXIT_FAILURE;
    }

    std::signal(SIGINT, worker_ptr->signalHandler);
    std::signal(SIGTERM, worker_ptr->signalHandler);

    std::ofstream results_file;
    if (writesResultFile(*worker_ptr)) {
        const auto path = std::filesystem::path{xferBenchConfig::results_dir} /
            ("stats-" + std::to_string(worker_ptr->getRT().getRank()) + ".jsonl");
        results_file.open(path);
        if (!results_file) {
            std::cerr << "Failed to open the result file " << path << std::endl;
            return EXIT_FAILURE;
        }
    }

    // Ensure all processes are ready before exchanging metadata
    ret = worker_ptr->synchronizeStart();
    if (0 != ret) {
        std::cerr << "Failed to synchronize all processes" << std::endl;
        return EXIT_FAILURE;
    }

    std::vector<std::vector<xferBenchIOV>> iov_lists = worker_ptr->allocateMemory(num_workers);
    // MEMOS assigns a key pool to each worker. Other modes can allocate
    // additional lists, including the host READ list in mixed Device API mode.
    if (iov_lists.empty() ||
        (xferBenchConfig::backend == XFERBENCH_BACKEND_DOCA_MEMOS &&
         iov_lists.size() != static_cast<size_t>(num_workers))) {
        std::cerr << "Failed to initialize worker buffer partitions: got " << iov_lists.size()
                  << " lists for " << num_workers << " workers" << std::endl;
        return EXIT_FAILURE;
    }
    auto mem_guard = make_scope_guard([&] { worker_ptr->deallocateMemory(iov_lists); });

    ret = worker_ptr->exchangeMetadata();
    if (0 != ret) {
        return EXIT_FAILURE;
    }

    if (worker_ptr->isInitiator() && worker_ptr->isMasterRank()) {
        if (!xferBenchConfig::plugin_parameters) {
            xferBenchConfig::printConfig();
        }
        xferBenchUtils::printStatsHeader();
    }

    std::vector<xferBenchStatsWriter::Sink> sinks = {
        {std::cout, xferBenchStatsWriter::Format::TABLE}};
    if (results_file.is_open()) {
        sinks.push_back({results_file, xferBenchStatsWriter::Format::JSON_LINES});
    }
    xferBenchStatsWriter stats_writer{worker_ptr->getRT(), std::move(sinks)};
    for (size_t block_size = xferBenchConfig::start_block_size;
         !worker_ptr->signaled() && block_size <= xferBenchConfig::max_block_size;
         block_size *= 2) {
        ret = processBatchSizes(*worker_ptr, iov_lists, block_size, num_workers, stats_writer);
        if (0 != ret) {
            return EXIT_FAILURE;
        }
    }

    ret = worker_ptr->synchronize(true); // Make sure environment is not used anymore
    if (0 != ret) {
        return EXIT_FAILURE;
    }

    return worker_ptr->signaled() ? EXIT_FAILURE : EXIT_SUCCESS;
}

int
main(int argc, char *argv[]) {
#if HAVE_RAW_CLI
    if (nixlbench::isRawCommand(argc, argv)) {
        const auto result = nixlbench::prepareRawCommand(argc, argv, std::cout, std::cerr);
        if (result.status != EXIT_SUCCESS || !result.execute) {
            return result.status;
        }
        return runBenchmark();
    }
#endif

    // Preserve the flags-only interface by routing every non-raw invocation directly to gflags.
    if (xferBenchConfig::parseConfig(argc, argv) != EXIT_SUCCESS) {
        return EXIT_FAILURE;
    }
    return runBenchmark();
}
