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

#include "worker/nixl/nixl_worker.h"
#include "worker/nixl/nixl_transfer_cleanup.h"
#include <algorithm>
#include <cassert>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
/* CUDA/HIP: include only via headers that load toml++ before HIP (see utils.h).
 * Early hip_runtime.h breaks toml++ on GCC + ROCm (__noinline__ macro). */
#include <fcntl.h>
#include <filesystem>
#include "utils/memos_manifest.h"
#include <iomanip>
#include "kernels/nixlbench_device_launch.cuh"
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include "utils/neuron.h"
#include "utils/memos_key.h"
#include "utils/memos_pipeline.h"
#include "utils/scope_guard.h"
#include "utils/utils.h"
#include <unistd.h>
#include <utility>
#include <sys/time.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <thread>
#include <utils/serdes/serdes.h>
#include <omp.h>

// MAP_HUGE_2MB may not be defined on all systems, define it if needed
#ifndef MAP_HUGE_2MB
#define MAP_HUGE_2MB (21 << 26) // 2MB hugepage size encoding
#endif

static nixl_mem_t
resolveVramSegment() {
#if HAVE_CUDA || HAVE_ROCM
    return VRAM_SEG;
#else
    if (neuronCoreCount() > 0) return VRAM_SEG;
    std::cerr << "VRAM not supported without CUDA, ROCm or Neuron" << std::endl;
    std::exit(EXIT_FAILURE);
#endif
}

#define GET_SEG_TYPE(is_initiator)                                                          \
    ({                                                                                      \
        std::string _seg_type_str = ((is_initiator) ? xferBenchConfig::initiator_seg_type : \
                                                      xferBenchConfig::target_seg_type);    \
        nixl_mem_t _seg_type;                                                               \
        if (0 == _seg_type_str.compare("DRAM")) {                                           \
            _seg_type = DRAM_SEG;                                                           \
        } else if (0 == _seg_type_str.compare("VRAM")) {                                    \
            _seg_type = resolveVramSegment();                                               \
        } else {                                                                            \
            std::cerr << "Invalid segment type: " << _seg_type_str << std::endl;            \
            exit(EXIT_FAILURE);                                                             \
        }                                                                                   \
        _seg_type;                                                                          \
    })

constexpr uint64_t kUnwrittenDeviceDurationNs = std::numeric_limits<uint64_t>::max();

static size_t
deviceCounterBytes() {
    return static_cast<size_t>(xferBenchConfig::device_channel_num) *
        sizeof(nixlbenchDeviceCounters);
}

// Reuse parser from utils

// Generate GUSLI config file from device configurations
static std::string
generateGusliConfigFile(const std::vector<GusliDeviceConfig> &devices) {
    std::stringstream config;
    config << "# Config file\nversion=1\n";

    for (const auto &dev : devices) {
        // Format: "id type access_mode direct_io path security_flags"
        // Example: "11 F W D ./store0.bin sec=0x3"
        config << dev.device_id << " " << dev.device_type << " "
               << "W D " // Write mode, Direct I/O
               << dev.device_path << " " << dev.security_flags << "\n";
    }

    std::cout << "GUSLI Device Config: " << config.str() << std::endl;

    return config.str();
}

static uint64_t
getRandomSeed() {
    if (xferBenchConfig::randomize_location_mode_seed != 0) {
        return xferBenchConfig::randomize_location_mode_seed;
    }

    std::random_device rd;
    const uint64_t seed = (static_cast<uint64_t>(rd()) << 32) |
        rd(); // assuming rd() returns 32 bits, combine two calls for a 64-bit
    xferBenchConfig::randomize_location_mode_seed =
        seed; // Store the generated seed back to config for reproducibility
    return seed;
}

#if HAVE_CUDA
/*
 * Backends such as UCX can only use CUDA IPC with a VRAM peer when the DRAM
 * process has an active CUDA context, which it would otherwise never create.
 */
static void
initCudaContext() {
    int num_devices = 0;

    if ((cudaGetDeviceCount(&num_devices) != cudaSuccess) || (num_devices == 0)) {
        (void)cudaGetLastError();
        return;
    }

    CHECK_CUDA_ERROR(cudaFree(nullptr), "Failed to create CUDA context");
}
#endif
static nixl_b_params_t
memosBackendParameters() {
    nixl_b_params_t backend_params;
    // Set DOCA_MEMOS backend parameters
    backend_params["device_name"] = xferBenchConfig::doca_memos_device_name;
    backend_params["num_tasks"] = std::to_string(xferBenchConfig::doca_memos_num_tasks);
    if (!xferBenchConfig::doca_memos_nguid.empty()) {
        backend_params["nguid"] = xferBenchConfig::doca_memos_nguid;
    }

    if (xferBenchConfig::plugin_parameters) {
        for (const auto &[key, value] : *xferBenchConfig::plugin_parameters) {
            backend_params[key] = value;
        }
    }
    return backend_params;
}

xferBenchNixlWorker::xferBenchNixlWorker(const std::vector<std::string> &devices)
    : xferBenchWorker(),
      default_rng_(getRandomSeed()) {
    seg_type = GET_SEG_TYPE(isInitiator());
    if (xferBenchConfig::agent_per_thread) {
        return;
    }

#if HAVE_CUDA
    if ((xferBenchConfig::initiator_seg_type == "VRAM") ||
        (xferBenchConfig::target_seg_type == "VRAM")) {
        initCudaContext();
    }
#endif

    int rank;
    std::string backend_name;
    nixl_b_params_t backend_params;
    bool enable_pt = xferBenchConfig::enable_pt;
    nixl_thread_sync_t sync_mode = xferBenchConfig::num_threads > 1 ?
        nixl_thread_sync_t::NIXL_THREAD_SYNC_RW :
        nixl_thread_sync_t::NIXL_THREAD_SYNC_DEFAULT;
    char hostname[256];
    nixl_mem_list_t mems;
    std::vector<nixl_backend_t> plugins;

    rank = rt->getRank();

    nixlAgentConfig dev_meta;
    dev_meta.useProgThread = enable_pt;
    dev_meta.syncMode = sync_mode;

    agent = new nixlAgent(name, dev_meta);

    agent->getAvailPlugins(plugins);

    backend_name = xferBenchConfig::backend;
    if (xferBenchConfig::backend_mems.empty()) {
        std::cerr << "NIXLBench backend '" << backend_name
                  << "' is not available or reports no supported memory types" << std::endl;
        exit(EXIT_FAILURE);
    }

    agent->getPluginParams(backend_name, mems, backend_params);

    const bool device_proxy = xferBenchConfig::use_device_api &&
        xferBenchConfig::device_mode == XFERBENCH_DEVICE_MODE_PROXY;
    if (device_proxy) {
        // Pairwise: each process talks to exactly one remote agent.
        backend_params["device_proxy"] = "true";
        backend_params["proxy_channel_count"] = std::to_string(xferBenchConfig::device_channel_num);
        backend_params["proxy_max_peers"] = "1";
        if (xferBenchConfig::device_proxy_threads > 0) {
            backend_params["proxy_thread_count"] =
                std::to_string(xferBenchConfig::device_proxy_threads);
        }
    }
    if (xferBenchConfig::use_device_api) {
        std::cout << "Device API mode: configuring " << xferBenchConfig::device_channel_num
                  << (device_proxy ? " CPU proxy" : " " + xferBenchConfig::backend + " device")
                  << " channels for " << xferBenchConfig::deviceGroupNum() << " execution groups"
                  << std::endl;
    }

    if (0 == xferBenchConfig::backend.compare(XFERBENCH_BACKEND_UCX)) {
        if (device_proxy) {
            // UCX host atomics need err-mode none.
            backend_params["ucx_error_handling_mode"] = "none";
            backend_params["engine_config"] = "FENCE_MODE=ep_based";
        } else {
            backend_params["num_threads"] = std::to_string(xferBenchConfig::progress_threads);
            if (xferBenchConfig::use_device_api) {
                backend_params["ucx_num_device_channels"] =
                    std::to_string(xferBenchConfig::device_channel_num);
            } else {
                backend_params["device_api"] = "none";
            }
        }

        // No need to set device_list if all is specified
        // fallback to backend preference
        if (devices[0] != "all" && devices.size() >= 1) {
            if (isInitiator()) {
                backend_params["device_list"] = devices[rank];
            } else {
                backend_params["device_list"] = devices[rank - xferBenchConfig::num_initiator_dev];
            }
        }

        if (gethostname(hostname, 256)) {
            std::cerr << "Failed to get hostname" << std::endl;
            exit(EXIT_FAILURE);
        }

        if (!device_proxy) {
            backend_params["num_workers"] = std::to_string(xferBenchConfig::num_threads + 1);
        }

        std::cout << "Init nixl worker, dev "
                  << (("all" == devices[0]) ? "all" : backend_params["device_list"]) << " rank "
                  << rank << ", type " << name << ", hostname " << hostname << std::endl;
    } else if (0 == xferBenchConfig::backend.compare(XFERBENCH_BACKEND_LIBFABRIC)) {
        backend_params["num_threads"] = std::to_string(xferBenchConfig::progress_threads);

        if (gethostname(hostname, 256)) {
            std::cerr << "Failed to get hostname" << std::endl;
            exit(EXIT_FAILURE);
        }

        // We need to make sure the Neuron runtime is initialized before initializing libfabric,
        // otherwise the FI_HMEM_NEURON backend will not be created. This issue has been fixed
        // upstream: https://github.com/ofiwg/libfabric/pull/11804
        int nc_count = neuronCoreCount();

        std::cout << "Init nixl worker, dev " << (("all" == devices[0]) ? "all" : devices[rank])
                  << " rank " << rank << ", type " << name << ", hostname " << hostname
                  << ", nc_count " << nc_count << ", post threads "
                  << xferBenchConfig::progress_threads << std::endl;
    } else if (0 == xferBenchConfig::backend.compare(XFERBENCH_BACKEND_GDS)) {
        // Using default param values for GDS backend
        std::cout << "GDS backend" << std::endl;
        backend_params["batch_pool_size"] = std::to_string(xferBenchConfig::gds_batch_pool_size);
        backend_params["batch_limit"] = std::to_string(xferBenchConfig::gds_batch_limit);
        std::cout << "GDS batch pool size: " << xferBenchConfig::gds_batch_pool_size << std::endl;
        std::cout << "GDS batch limit: " << xferBenchConfig::gds_batch_limit << std::endl;
    } else if (0 == xferBenchConfig::backend.compare(XFERBENCH_BACKEND_GDS_MT)) {
        std::cout << "GDS_MT backend" << std::endl;
        backend_params["thread_count"] = std::to_string(xferBenchConfig::gds_mt_num_threads);
        std::cout << "GDS MT Num threads: " << xferBenchConfig::gds_mt_num_threads << std::endl;
    } else if (0 == xferBenchConfig::backend.compare(XFERBENCH_BACKEND_AIS)) {
        std::cout << "AIS backend" << std::endl;
        backend_params["thread_count"] = std::to_string(xferBenchConfig::gds_mt_num_threads);
        std::cout << "AIS thread_count: " << xferBenchConfig::gds_mt_num_threads << std::endl;
    } else if (0 == xferBenchConfig::backend.compare(XFERBENCH_BACKEND_POSIX)) {
        if (!xferBenchConfig::plugin_parameters) {
            // Preserve the existing flags-only POSIX parameter assembly.
            if (xferBenchConfig::posix_api_type == XFERBENCH_POSIX_API_AIO) {
                backend_params["use_aio"] = "true";
            } else if (xferBenchConfig::posix_api_type == XFERBENCH_POSIX_API_URING) {
                backend_params["use_uring"] = "true";
            } else if (xferBenchConfig::posix_api_type == XFERBENCH_POSIX_API_POSIXAIO) {
                backend_params["use_posix_aio"] = "true";
            }
            std::cout << "POSIX backend with API type: " << xferBenchConfig::posix_api_type
                      << std::endl;
            backend_params["ios_pool_size"] = std::to_string(xferBenchConfig::posix_ios_pool_size);
            backend_params["kernel_queue_size"] =
                std::to_string(xferBenchConfig::posix_kernel_queue_size);
        } else {
            std::cout << "POSIX backend with plugin parameters from raw CLI" << std::endl;
        }
    } else if (0 == xferBenchConfig::backend.compare(XFERBENCH_BACKEND_GPUNETIO)) {
        std::cout << "GPUNETIO backend, network device " << devices[0] << " GPU device "
                  << xferBenchConfig::gpunetio_device_list << " OOB interface "
                  << xferBenchConfig::gpunetio_oob_list << " GID index "
                  << xferBenchConfig::gpunetio_gid_index << " OOB port "
                  << (xferBenchConfig::gpunetio_oob_port.empty() ?
                          "6544" :
                          xferBenchConfig::gpunetio_oob_port)
                  << std::endl;
        backend_params["network_devices"] = devices[0];
        backend_params["gpu_devices"] = xferBenchConfig::gpunetio_device_list;
        backend_params["oob_interface"] = xferBenchConfig::gpunetio_oob_list;
        backend_params["gid_index"] = xferBenchConfig::gpunetio_gid_index;
        backend_params["data_qp_count"] = std::to_string(xferBenchConfig::gpunetio_data_qp_count);
        backend_params["write_stripe"] = xferBenchConfig::gpunetio_write_stripe;
        if (xferBenchConfig::gpunetio_write_stripe_min_bytes != 4194304) {
            backend_params["write_stripe_min_bytes"] =
                std::to_string(xferBenchConfig::gpunetio_write_stripe_min_bytes);
        }
        backend_params["oob_port"] = xferBenchConfig::gpunetio_oob_port;
        if (xferBenchConfig::use_device_api) {
            // Device GET uses its own QPs, one per device channel.
            backend_params["native_qp_count"] = std::to_string(xferBenchConfig::device_channel_num);
        }
    } else if (0 == xferBenchConfig::backend.compare(XFERBENCH_BACKEND_MOONCAKE)) {
        std::cout << "Mooncake backend" << std::endl;
    } else if (0 == xferBenchConfig::backend.compare(XFERBENCH_BACKEND_HF3FS)) {
        // Using default param values for HF3FS backend
        std::cout << "HF3FS backend iopool_size " << xferBenchConfig::hf3fs_iopool_size
                  << std::endl;
        backend_params["iopool_size"] = std::to_string(xferBenchConfig::hf3fs_iopool_size);
    } else if (0 == xferBenchConfig::backend.compare(XFERBENCH_BACKEND_OBJ)) {
        // Using default param values for OBJ backend
        backend_params["access_key"] = xferBenchConfig::obj_access_key;
        backend_params["secret_key"] = xferBenchConfig::obj_secret_key;
        backend_params["session_token"] = xferBenchConfig::obj_session_token;
        backend_params["bucket"] = xferBenchConfig::obj_bucket_name;
        backend_params["scheme"] = xferBenchConfig::obj_scheme;
        backend_params["region"] = xferBenchConfig::obj_region;
        backend_params["use_virtual_addressing"] =
            xferBenchConfig::obj_use_virtual_addressing ? "true" : "false";
        backend_params["req_checksum"] = xferBenchConfig::obj_req_checksum;

        if (xferBenchConfig::obj_ca_bundle != "") {
            backend_params["ca_bundle"] = xferBenchConfig::obj_ca_bundle;
        }

        if (xferBenchConfig::obj_endpoint_override != "") {
            backend_params["endpoint_override"] = xferBenchConfig::obj_endpoint_override;
        }

        if (xferBenchConfig::obj_crt_min_limit > 0) {
            // Warn if both CRT and accelerated options are set - CRT takes precedence
            if (xferBenchConfig::obj_accelerated_enable) {
                std::cerr << "Warning: Both obj_crt_min_limit and obj_accelerated_enable are set. "
                          << "CRT client will be used (takes precedence over accelerated)."
                          << std::endl;
            }
            backend_params["crtMinLimit"] = std::to_string(xferBenchConfig::obj_crt_min_limit);
            std::cout << "OBJ backend with S3 CRT client enabled for objects >= "
                      << xferBenchConfig::obj_crt_min_limit << " bytes" << std::endl;
        } else if (xferBenchConfig::obj_accelerated_enable) {
            backend_params["accelerated"] = "true";
            std::cout << "OBJ backend with S3 Accelerated client enabled";
            if (!xferBenchConfig::obj_accelerated_type.empty()) {
                backend_params["type"] = xferBenchConfig::obj_accelerated_type;
                std::cout << " (type: " << xferBenchConfig::obj_accelerated_type << ")";
            }
            std::cout << std::endl;
        } else {
            std::cout << "OBJ backend with standard S3 enabled" << std::endl;
        }
    } else if (xferBenchConfig::backend == XFERBENCH_BACKEND_WQS) {
        backend_params["unix_path"] = xferBenchConfig::wqs_unix_path;
        backend_params["staging_pool_bytes"] =
            std::to_string(xferBenchConfig::wqs_staging_pool_bytes);
        backend_params["max_inflight"] = std::to_string(xferBenchConfig::wqs_max_inflight);
        backend_params["max_batch_entries"] =
            std::to_string(xferBenchConfig::wqs_max_batch_entries);
        backend_params["payload_bytes"] = std::to_string(xferBenchConfig::wqs_payload_bytes);
        backend_params["use_hugepages"] = xferBenchConfig::use_hugepages ? "true" : "false";
        backend_params["key_prefix"] = xferBenchConfig::wqs_key_prefix;
        struct timeval tv;
        gettimeofday(&tv, nullptr);
        wqs_run_prefix_ = "nixlbench/" + name + "/" + std::to_string(getpid()) + "/" +
            std::to_string(tv.tv_sec * 1000000ULL + tv.tv_usec) + "/";
    } else if (0 == xferBenchConfig::backend.compare(XFERBENCH_BACKEND_REDIS)) {
        // getPluginParams() pre-fills the plugin's advertised defaults, which take
        // precedence over REDIS_* env vars in fromBackendParams. Clear them so
        // REDIS_HOST, REDIS_PORT, etc. are honoured.
        for (const char *k : {"host", "port", "username", "password", "db", "pool_size"}) {
            backend_params.erase(k);
        }
        std::cout << "REDIS backend configured (using REDIS_* environment variables or defaults)"
                  << std::endl;
    } else if (0 == xferBenchConfig::backend.compare(XFERBENCH_BACKEND_GUSLI)) {
        // GUSLI backend requires direct I/O - enable it automatically
        if (!xferBenchConfig::storage_enable_direct) {
            std::cout
                << "GUSLI backend: Automatically enabling storage_enable_direct for direct I/O"
                << std::endl;
            xferBenchConfig::storage_enable_direct = true;
        }

        // Parse and configure GUSLI devices from general device_list parameter
        int expected_num_devices =
            isInitiator() ? xferBenchConfig::num_initiator_dev : xferBenchConfig::num_target_dev;
        gusli_devices = parseGusliDeviceList(xferBenchConfig::device_list,
                                             xferBenchConfig::gusli_device_security,
                                             xferBenchConfig::gusli_device_byte_offsets,
                                             expected_num_devices);

        // Set GUSLI backend parameters
        backend_params["client_name"] = xferBenchConfig::gusli_client_name;
        backend_params["max_num_simultaneous_requests"] =
            std::to_string(xferBenchConfig::gusli_max_simultaneous_requests);

        // Generate config file if not explicitly provided
        if (xferBenchConfig::gusli_config_file.empty()) {
            backend_params["config_file"] = generateGusliConfigFile(gusli_devices);
        } else {
            backend_params["config_file"] = xferBenchConfig::gusli_config_file;
        }

        backend_params["try_use_uring"] = xferBenchConfig::gusli_try_use_uring ? "true" : "false";

        std::cout << "GUSLI backend initialized:" << std::endl;
        std::cout << "  Client name: " << xferBenchConfig::gusli_client_name << std::endl;
        std::cout << "  Max simultaneous requests: "
                  << xferBenchConfig::gusli_max_simultaneous_requests << std::endl;
        std::cout << "  Try use uring: "
                  << (xferBenchConfig::gusli_try_use_uring ? "true" : "false") << std::endl;
        std::cout << "  Direct I/O: Enabled (required)" << std::endl;
        std::cout << "  Configured devices: " << gusli_devices.size() << std::endl;
        for (const auto &dev : gusli_devices) {
            std::cout << "    Device " << dev.device_id << " [" << dev.device_type
                      << "]: " << dev.device_path << " (" << dev.security_flags << ")"
                      << ", offset = " << dev.dev_offset << std::endl;
        }
    } else if (0 == xferBenchConfig::backend.compare(XFERBENCH_BACKEND_DOCA_MEMOS)) {
        // Set DOCA_MEMOS backend parameters
        backend_params["device_name"] = xferBenchConfig::doca_memos_device_name;
        backend_params["num_tasks"] = std::to_string(xferBenchConfig::doca_memos_num_tasks);
        if (!xferBenchConfig::doca_memos_nguid.empty()) {
            backend_params["nguid"] = xferBenchConfig::doca_memos_nguid;
        }

        std::cout << "DOCA_MEMOS backend initialized:" << std::endl;
        std::cout << "  Device: " << xferBenchConfig::doca_memos_device_name << std::endl;
        std::cout << "  Num tasks: " << xferBenchConfig::doca_memos_num_tasks << std::endl;
        if (!xferBenchConfig::doca_memos_nguid.empty()) {
            std::cout << "  Namespace GUID: " << xferBenchConfig::doca_memos_nguid << std::endl;
        }
    } else if (0 == xferBenchConfig::backend.compare(XFERBENCH_BACKEND_UCCL)) {
        std::cout << "UCCL backend" << std::endl;
        backend_params["in_python"] = "0";
    } else if (0 == xferBenchConfig::backend.compare(XFERBENCH_BACKEND_AZURE_BLOB)) {
        // Using default param values for AZURE_BLOB backend
        backend_params["account_url"] = xferBenchConfig::azure_blob_account_url;
        backend_params["container_name"] = xferBenchConfig::azure_blob_container_name;
        backend_params["connection_string"] = xferBenchConfig::azure_blob_connection_string;
        std::cout << "AZURE_BLOB backend" << std::endl;
    } else if (0 == xferBenchConfig::backend.compare(XFERBENCH_BACKEND_INFINIA)) {
        // INFINIA backend - configuration via RED_* environment variables or NIXL_CONFIG_FILE
        std::cout << "INFINIA backend (plugin will use RED_* environment variables, "
                     "NIXL_CONFIG_FILE, or defaults)"
                  << std::endl;
    } else if (0 == xferBenchConfig::backend.compare(XFERBENCH_BACKEND_DAOS)) {
        backend_params["pool"] = xferBenchConfig::daos_pool;
        backend_params["container"] = xferBenchConfig::daos_container;
        backend_params["chunk_size"] = std::to_string(xferBenchConfig::daos_chunk_size);
        backend_params["oclass_id"] = std::to_string(xferBenchConfig::daos_oclass_id);
        backend_params["num_event_queues"] = std::to_string(xferBenchConfig::daos_num_event_queues);
        backend_params["max_inflight_per_queue"] =
            std::to_string(xferBenchConfig::daos_max_inflight_per_queue);
        backend_params["submission_batch_size"] =
            std::to_string(xferBenchConfig::daos_submission_batch_size);
        backend_params["completion_batch_size"] =
            std::to_string(xferBenchConfig::daos_completion_batch_size);
        if (!xferBenchConfig::daos_system.empty()) {
            backend_params["system"] = xferBenchConfig::daos_system;
        }
        if (!xferBenchConfig::daos_object_class.empty()) {
            backend_params["object_class"] = xferBenchConfig::daos_object_class;
        }
        if (!xferBenchConfig::daos_object_class_hint.empty()) {
            backend_params["object_class_hint"] = xferBenchConfig::daos_object_class_hint;
        }
        if (!xferBenchConfig::daos_progress_cpu_affinity.empty()) {
            backend_params["progress_cpu_affinity"] = xferBenchConfig::daos_progress_cpu_affinity;
        }
        std::cout << "DAOS backend: pool=" << xferBenchConfig::daos_pool
                  << ", container=" << xferBenchConfig::daos_container
                  << ", event queues=" << xferBenchConfig::daos_num_event_queues << std::endl;
    } else {
        std::cerr << "Unsupported NIXLBench backend: " << xferBenchConfig::backend << std::endl;
        exit(EXIT_FAILURE);
    }

    if (xferBenchConfig::plugin_parameters) {
        for (const auto &[name, value] : *xferBenchConfig::plugin_parameters) {
            backend_params[name] = value;
        }
    }

#ifdef NIXLBENCH_DEVICE_API
    if (xferBenchConfig::use_device_api &&
        0 == xferBenchConfig::backend.compare(XFERBENCH_BACKEND_GPUNETIO)) {
        // Before the backend starts its progress kernel, which would block a lazy load of the GET
        // kernel on the backend's GPU: the first one in the final gpu_devices, or GPU 0.
        const auto found = backend_params.find("gpu_devices");
        const std::string gpus = found == backend_params.end() ? "" : found->second;
        const int gpu = gpus.empty() || gpus == "all" ? 0 : std::atoi(gpus.c_str());
        int current_gpu = 0;
        CHECK_CUDA_ERROR(cudaGetDevice(&current_gpu), "Failed to get the CUDA device");
        CHECK_CUDA_ERROR(cudaSetDevice(gpu), "Failed to set the GPUNETIO device");
        CHECK_NIXL_ERROR(nixlbenchLoadDeviceKernels(), "Failed to load the device kernels");
        CHECK_CUDA_ERROR(cudaSetDevice(current_gpu), "Failed to restore the CUDA device");
    }
#endif

    CHECK_NIXL_ERROR(agent->createBackend(backend_name, backend_params, backend_engine),
                     "createBackend failed!");

    // Refresh the cached mem list from the instantiated engine. Plugins like LIBFABRIC
    // only report VRAM_SEG after runtime feature detection (e.g. CUDA HMEM), so the
    // post-instantiation list can be a strict superset of the plugin-reported one.
    {
        nixl_mem_list_t engine_mems;
        nixl_b_params_t engine_params;
        if (agent->getBackendParams(backend_engine, engine_mems, engine_params) == NIXL_SUCCESS &&
            !engine_mems.empty()) {
            xferBenchConfig::backend_mems = engine_mems;
        }
    }
}

xferBenchNixlWorker::~xferBenchNixlWorker() {
    thread_contexts_.clear();
    remote_regs_.clear();
    remote_fds.clear();
    local_regs_.clear();

    delete rt;
    rt = nullptr;

    if (agent) {
        delete agent;
        agent = nullptr;
    }
}

// Convert nixl_xfer_dlist_t to vector of xferBenchIOV
static std::vector<xferBenchIOV>
nixlXferDlistToIOVList(const nixl_xfer_dlist_t &dlist) {
    std::vector<xferBenchIOV> iov_list;
    for (const auto &desc : dlist) {
        iov_list.emplace_back(desc.addr, desc.len, desc.devId);
    }
    return iov_list;
}

// Convert vector of xferBenchIOV to nixl_xfer_dlist_t
static void
iovListToNixlXferDlist(const std::vector<xferBenchIOV> &iov_list, nixl_xfer_dlist_t &dlist) {
    nixlBasicDesc desc;
    for (const auto &iov : iov_list) {
        desc.addr = iov.addr;
        desc.len = iov.len;
        desc.devId = iov.devId;
        dlist.addDesc(desc);
    }
}

namespace {

// RAII wrapper for an xfer-memory buffer. The factory make() selects heap or
// hugepages based on xferBenchConfig::use_hugepages; subclass destructors
// handle the matching deallocation. Code paths that store the raw address in
// xferBenchIOV use release() to hand off ownership and adopt() to take it
// back at cleanup time.
class nixlAlloc {
public:
    static std::unique_ptr<nixlAlloc>
    make(size_t size);
    static std::unique_ptr<nixlAlloc>
    adopt(void *addr, size_t size);

    virtual ~nixlAlloc() = default;

    nixlAlloc(const nixlAlloc &) = delete;
    nixlAlloc &
    operator=(const nixlAlloc &) = delete;

    void *
    addr() const noexcept {
        return addr_;
    }

    size_t
    size() const noexcept {
        return size_;
    }

    void *
    release() noexcept {
        void *p = addr_;
        addr_ = nullptr;
        return p;
    }

protected:
    nixlAlloc(void *addr, size_t size) : addr_(addr), size_(size) {}

    void *addr_;
    size_t size_;
};

class nixlHeapAlloc final : public nixlAlloc {
public:
    nixlHeapAlloc(void *addr, size_t size) : nixlAlloc(addr, size) {}

    ~nixlHeapAlloc() override {
        if (addr_) {
            free(addr_);
        }
    }
};

class nixlHugepagesAlloc final : public nixlAlloc {
public:
    nixlHugepagesAlloc(void *addr, size_t size) : nixlAlloc(addr, size) {}

    ~nixlHugepagesAlloc() override {
        if (!addr_) {
            return;
        }
        const size_t aligned = ROUND_UP(size_, HUGEPAGE_SIZE);
        if (munmap(addr_, aligned) != 0) {
            std::cerr << "Warning: Failed to unmap hugepage memory: " << strerror(errno)
                      << std::endl;
        }
    }
};

static std::unique_ptr<nixlAlloc>
makeHugepagesAlloc(size_t size) {
    const size_t aligned = ROUND_UP(size, HUGEPAGE_SIZE);
    void *addr = mmap(nullptr,
                      aligned,
                      PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB | MAP_POPULATE,
                      -1,
                      0);
    if (addr == MAP_FAILED) {
        std::cerr << "Error: Hugepage allocation failed (" << strerror(errno) << ")" << std::endl;
        std::cerr << "Hugepages may not be available. Check /proc/sys/vm/nr_hugepages and "
                  << "ensure sufficient hugepages are configured, or run without "
                  << "--use_hugepages" << std::endl;
        return nullptr;
    }

    assert(reinterpret_cast<uintptr_t>(addr) % HUGEPAGE_SIZE == 0);

    std::cout << "Allocated hugepage buffer: addr=0x" << std::hex
              << reinterpret_cast<uintptr_t>(addr) << std::dec << ", requested_size=" << size
              << ", allocated_size=" << aligned << std::endl;

    return std::make_unique<nixlHugepagesAlloc>(addr, size);
}

static std::unique_ptr<nixlAlloc>
makeHeapAlloc(size_t size) {
    void *addr = nullptr;
    int rc = posix_memalign(&addr, xferBenchConfig::page_size, size);
    if (rc != 0 || !addr) {
        std::cerr << "Failed to allocate " << size << " bytes of page-aligned DRAM memory"
                  << std::endl;
        return nullptr;
    }
    memset(addr, 0, size);
    return std::make_unique<nixlHeapAlloc>(addr, size);
}

std::unique_ptr<nixlAlloc>
nixlAlloc::make(size_t size) {
    if (size == 0) {
        std::cerr << "Invalid buffer size" << std::endl;
        return nullptr;
    }
    if (xferBenchConfig::page_size == 0) {
        std::cerr << "Error: Invalid page size returned by sysconf" << std::endl;
        return nullptr;
    }

    if (xferBenchConfig::use_hugepages) {
        return makeHugepagesAlloc(size);
    }
    return makeHeapAlloc(size);
}

std::unique_ptr<nixlAlloc>
nixlAlloc::adopt(void *addr, size_t size) {
    if (xferBenchConfig::use_hugepages) {
        return std::make_unique<nixlHugepagesAlloc>(addr, size);
    }
    return std::make_unique<nixlHeapAlloc>(addr, size);
}

} // namespace

uint64_t
xferBenchNixlWorker::getFileOffset(size_t current_offset,
                                   size_t max_offset_in_blocks,
                                   size_t block_size) {
    // For randomize location mode being byte aligned, it generates a random offset below the max
    // offset. For randomize location mode being block aligned, we don't change the offset here, we
    // adjust the order of the iov, that way it works for object iovs as well.
    if (xferBenchConfig::randomize_location_mode ==
        XFERBENCH_RANDOMIZE_LOCATION_MODE_BYTE_ALIGNED) {
        assert(max_offset_in_blocks > 0);
        return default_rng_() % (max_offset_in_blocks * block_size);
    } else {
        // For block aligned, we can just increment the offset sequentially
        return current_offset + block_size;
    }
}

std::optional<xferBenchIOV>
xferBenchNixlWorker::initBasicDescDram(size_t buffer_size, int mem_dev_id) {
    auto alloc = nixlAlloc::make(buffer_size);
    if (!alloc) {
        std::cerr << "Failed to allocate " << buffer_size << " bytes of DRAM memory" << std::endl;
        return std::nullopt;
    }

    // Ownership of the underlying buffer is handed off to the iov; the matching
    // cleanupBasicDescDram() reclaims it via nixlAlloc::adopt().
    // TODO: Does device id need to be set for DRAM?
    return std::optional<xferBenchIOV>(
        std::in_place, reinterpret_cast<uintptr_t>(alloc->release()), buffer_size, mem_dev_id);
}

static std::optional<xferBenchIOV>
getVramDescNeuron(int devid, size_t buffer_size, uint8_t memset_value) {
    void *addr;
    CHECK_NEURON_ERROR(neuronMalloc(&addr, buffer_size, devid), "Failed to allocate nrt tensor");
    CHECK_NEURON_ERROR(neuronMemset(addr, memset_value, buffer_size),
                       "Failed to set device memory");

    return std::optional<xferBenchIOV>(std::in_place, (uintptr_t)addr, buffer_size, devid);
}

static void
cleanupVramNeuron(xferBenchIOV &iov) {
    CHECK_NEURON_ERROR(neuronFree((void *)iov.addr), "Failed to free nrt tensor");
}

#if HAVE_CUDA
static std::optional<xferBenchIOV>
getVramDescCuda(int devid, size_t buffer_size, uint8_t memset_value) {
    void *addr;
    CHECK_CUDA_ERROR(cudaMalloc(&addr, buffer_size), "Failed to allocate CUDA buffer");
    CHECK_CUDA_ERROR(cudaMemset(addr, memset_value, buffer_size), "Failed to set device memory");
    // cudaMemset() of device memory is asynchronous with respect to the host: wait for it, so
    // that a NIC or a drive that accesses this buffer directly does not race with the fill.
    CHECK_CUDA_ERROR(cudaStreamSynchronize(0), "Failed to synchronize stream 0");

    return std::optional<xferBenchIOV>(std::in_place, (uintptr_t)addr, buffer_size, devid);
}

static std::optional<xferBenchIOV>
getVramDescCudaVmm(int devid, size_t buffer_size, uint8_t memset_value) {
#if HAVE_CUDA_FABRIC
    CUdeviceptr addr = 0;
    CUmemAllocationProp prop = {};
    CUmemAccessDesc access = {};

    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
#if HAVE_CUDA_LOCALITY_DOMAIN
    if (xferBenchConfig::use_localized >= 0) {
        // Locality-domain allocations cannot also request GPUDirect RDMA
        // capability. Match UCX perftest's cuda-localized allocator.
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;
        prop.location.localized.deviceId = static_cast<unsigned char>(devid);
        prop.location.localized.localityDomainId =
            static_cast<unsigned char>(xferBenchConfig::use_localized);
        // NIXLBench uses this allocation across nodes, so it must remain
        // exportable through CUDA fabric even though it is not GDR-capable.
        prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;
        prop.allocFlags.gpuDirectRDMACapable = 0;
        std::cout << "VMM allocation: GPU " << devid << ", locality domain "
                  << xferBenchConfig::use_localized << std::endl;
    } else
#endif
    {
        prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;
        prop.allocFlags.gpuDirectRDMACapable = xferBenchConfig::vmm_gdr_capable ? 1 : 0;
        prop.location.id = devid;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        std::cout << "VMM allocation: GPU " << devid << ", non-localized, gpuDirectRDMACapable="
                  << static_cast<int>(prop.allocFlags.gpuDirectRDMACapable) << std::endl;
    }

    // Get the allocation granularity
    size_t granularity = 0;
    CHECK_CUDA_DRIVER_ERROR(
        cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
        "Failed to get allocation granularity");
    std::cout << "Granularity: " << granularity << std::endl;

    size_t padded_size = ROUND_UP(buffer_size, granularity);
    CUmemGenericAllocationHandle handle;
    CHECK_CUDA_DRIVER_ERROR(cuMemCreate(&handle, padded_size, &prop, 0),
                            "Failed to create allocation");

    // Reserve the memory address
    CHECK_CUDA_DRIVER_ERROR(cuMemAddressReserve(&addr, padded_size, granularity, 0, 0),
                            "Failed to reserve address");

    // Map the memory
    CHECK_CUDA_DRIVER_ERROR(cuMemMap(addr, padded_size, 0, handle, 0), "Failed to map memory");

    std::cout << "Address: " << std::hex << std::showbase << addr << " Buffer size: " << std::dec
              << buffer_size << " Padded size: " << std::dec << padded_size << std::endl;

    // Set the memory access rights
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = devid;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CHECK_CUDA_DRIVER_ERROR(cuMemSetAccess(addr, buffer_size, &access, 1), "Failed to set access");

    // Set memory content based on role
    CHECK_CUDA_DRIVER_ERROR(cuMemsetD8(addr, memset_value, buffer_size),
                            "Failed to set VMM device memory");
    // cuMemsetD8() is asynchronous as well: wait for the fill, as getVramDescCuda() does.
    CHECK_CUDA_DRIVER_ERROR(cuCtxSynchronize(), "Failed to synchronize the current context");

    return std::optional<xferBenchIOV>(
        std::in_place, (uintptr_t)addr, buffer_size, devid, padded_size, handle);

#else
    std::cerr << "CUDA_FABRIC is not supported" << std::endl;
    return std::nullopt;
#endif /* HAVE_CUDA_FABRIC */
}

static void
cleanupVramCuda(xferBenchIOV &iov) {
    CHECK_CUDA_ERROR(cudaSetDevice(iov.devId), "Failed to set device");
    if (xferBenchConfig::enable_vmm) {
        CHECK_CUDA_DRIVER_ERROR(cuMemUnmap(iov.addr, iov.len), "Failed to unmap memory");
        CHECK_CUDA_DRIVER_ERROR(cuMemRelease(iov.handle), "Failed to release memory");
        CHECK_CUDA_DRIVER_ERROR(cuMemAddressFree(iov.addr, iov.padded_size),
                                "Failed to free reserved address");
    } else {
        CHECK_CUDA_ERROR(cudaFreeAsync((void *)iov.addr, 0), "Failed to deallocate CUDA buffer");
        CHECK_CUDA_ERROR(cudaStreamSynchronize(0), "Failed to synchronize stream 0");
    }
}

#endif /* HAVE_CUDA */

#if HAVE_ROCM
static std::optional<xferBenchIOV>
getVramDescRocm(int devid, size_t buffer_size, uint8_t memset_value) {
    void *addr;
    CHECK_HIP_ERROR(hipMalloc(&addr, buffer_size), "Failed to allocate ROCm buffer");
    CHECK_HIP_ERROR(hipMemset(addr, memset_value, buffer_size), "Failed to set device memory");
    // hipMemset() of device memory is asynchronous with respect to the host: wait for it, so
    // that a NIC or a drive that accesses this buffer directly does not race with the fill.
    CHECK_HIP_ERROR(hipStreamSynchronize(nullptr), "Failed to synchronize the default stream");
    return std::optional<xferBenchIOV>(std::in_place, (uintptr_t)addr, buffer_size, devid);
}

static void
cleanupVramRocm(xferBenchIOV &iov) {
    CHECK_HIP_ERROR(hipSetDevice(iov.devId), "Failed to set device");
    CHECK_HIP_ERROR(hipFree((void *)iov.addr), "Failed to deallocate ROCm buffer");
}
#endif /* HAVE_ROCM */

static std::optional<xferBenchIOV>
getVramDesc(int devid, size_t buffer_size, bool isInit) {
    uint8_t memset_value =
        isInit ? XFERBENCH_INITIATOR_BUFFER_ELEMENT : XFERBENCH_TARGET_BUFFER_ELEMENT;

    if (neuronCoreCount() > 0) {
        return getVramDescNeuron(devid, buffer_size, memset_value);
    }

#if HAVE_CUDA
    CHECK_CUDA_ERROR(cudaSetDevice(devid), "Failed to set device");
    if (xferBenchConfig::enable_vmm) {
        return getVramDescCudaVmm(devid, buffer_size, memset_value);
    } else {
        return getVramDescCuda(devid, buffer_size, memset_value);
    }
#elif HAVE_ROCM
    CHECK_HIP_ERROR(hipSetDevice(devid), "Failed to set device");
    return getVramDescRocm(devid, buffer_size, memset_value);
#else
    std::cerr << "VRAM not supported without CUDA, ROCm or Neuron" << std::endl;
    return std::nullopt;
#endif
}

/** Allocate @a nbytes of VRAM on @a devid with all bytes set to zero. */
static std::optional<xferBenchIOV>
allocVramValueZero(int devid, size_t nbytes) {
#ifdef NIXLBENCH_DEVICE_API
    if (neuronCoreCount() > 0) {
        return getVramDescNeuron(devid, nbytes, 0);
    }
    CHECK_CUDA_ERROR(cudaSetDevice(devid), "Failed to set device");
    if (xferBenchConfig::enable_vmm) {
        return getVramDescCudaVmm(devid, nbytes, 0);
    }
    return getVramDescCuda(devid, nbytes, 0);
#else
    (void)devid;
    (void)nbytes;
    std::cerr << "NIXL Device API support is not enabled in this build" << std::endl;
    return std::nullopt;
#endif
}

std::optional<xferBenchIOV>
xferBenchNixlWorker::initCompletionCounterVram() {
    int counter_dev = rt->getRank() - xferBenchConfig::num_initiator_dev; // pairwise SG only
    return allocVramValueZero(counter_dev, deviceCounterBytes());
}

std::optional<xferBenchIOV>
xferBenchNixlWorker::initBasicDescVram(size_t buffer_size, int mem_dev_id) {
    if (IS_PAIRWISE_AND_SG()) {
        int devid = rt->getRank();

        if (isTarget()) {
            devid -= xferBenchConfig::num_initiator_dev;
        }

        if (devid != mem_dev_id) {
            return std::nullopt;
        }
    }

    return getVramDesc(mem_dev_id, buffer_size, isInitiator());
}

// Helper to open a single file with appropriate flags
static std::optional<xferFileState>
openFileWithFlags(const std::string &file_name, int flags) {
    uint64_t file_size = 0;
    if (XFERBENCH_OP_READ == xferBenchConfig::op_type) {
        struct stat st;
        if (::stat(file_name.c_str(), &st) == 0) {
            std::cout << "File " << file_name << " exists, size: " << st.st_size << std::endl;
            file_size = st.st_size;
        } else {
            std::cout << "File " << file_name << " does not exist, will be created." << std::endl;
        }
    }

    int fd = open(file_name.c_str(), flags, 0744);
    if (fd < 0) {
        std::cerr << "Failed to open file: " << file_name << " with error: " << strerror(errno)
                  << std::endl;
        return std::nullopt;
    }

    return xferFileState{fd, file_size, 0};
}

// Create file descriptors from explicit filenames or auto-generate
static std::vector<xferFileState>
createFileFds(std::string name, int num_files, const std::vector<std::string> &filenames = {}) {
    std::vector<xferFileState> fds;
    int flags = O_RDWR | O_CREAT | O_LARGEFILE;

    if (!xferBenchConfig::isStorageBackend()) {
        std::cerr << "Unknown storage backend: " << xferBenchConfig::backend << std::endl;
        exit(EXIT_FAILURE);
    }

    if (xferBenchConfig::storage_enable_direct) {
        flags |= O_DIRECT;
    }

    // Use provided filenames if available
    if (!filenames.empty()) {
        if (filenames.size() != static_cast<size_t>(num_files)) {
            std::cerr << "Error: Number of filenames (" << filenames.size()
                      << ") doesn't match num_files (" << num_files << ")" << std::endl;
            exit(EXIT_FAILURE);
        }

        for (const auto &file_name : filenames) {
            std::cout << "Opening file: " << file_name << std::endl;
            auto fstate = openFileWithFlags(file_name, flags);
            if (!fstate) {
                return {};
            }
            fds.push_back(std::move(*fstate));
        }
        return fds;
    }

    // Auto-generate filenames (backward compatibility)
    const std::string file_path = xferBenchConfig::filepath != "" ?
        xferBenchConfig::filepath :
        std::filesystem::current_path().string();
    std::string file_backend = xferBenchConfig::backend;
    std::transform(file_backend.begin(), file_backend.end(), file_backend.begin(), ::tolower);
    const std::string file_name_prefix = "/nixlbench_" + file_backend + "_test_file_";

    for (int i = 0; i < num_files; i++) {
        std::string file_name = file_path + file_name_prefix + name + "_" + std::to_string(i);
        std::cout << "Creating file: " << file_name << std::endl;

        auto fstate = openFileWithFlags(file_name, flags);
        if (!fstate) {
            return {};
        }
        fds.push_back(std::move(*fstate));
    }
    return fds;
}

std::optional<xferBenchIOV>
xferBenchNixlWorker::initBasicDescFile(size_t buffer_size, xferFileState &fstate, int mem_dev_id) {
    int fd = fstate.fd;
    uint64_t start_offset = fstate.offset;
    uint64_t end_offset = fstate.offset + buffer_size;
    auto ret = std::optional<xferBenchIOV>(std::in_place, fstate.offset, buffer_size, fd);

    fstate.offset = end_offset;

    // If in READ mode, only write if the region is not already present in the file
    if (XFERBENCH_OP_READ == xferBenchConfig::op_type && end_offset <= fstate.file_size) {
        return ret;
    }

    // Fill up with data
    auto alloc = nixlAlloc::make(buffer_size);
    if (!alloc) {
        std::cerr << "Failed to allocate " << buffer_size << " bytes of memory" << std::endl;
        return std::nullopt;
    }
    void *buf = alloc->addr();

    // File is always initialized with XFERBENCH_TARGET_BUFFER_ELEMENT
    memset(buf, XFERBENCH_TARGET_BUFFER_ELEMENT, buffer_size);

    size_t offset = start_offset;
    char *write_ptr = static_cast<char *>(buf);
    size_t remaining = buffer_size;
    while (remaining > 0) {
        ssize_t rc = pwrite(fd, write_ptr, remaining, offset);
        if (rc < 0) {
            std::cerr << "Failed to write to file: " << fd << " with error: " << strerror(errno)
                      << std::endl;
            return std::nullopt;
        }

        remaining -= rc;
        offset += rc;
        write_ptr += rc;
    }

    if (end_offset > fstate.file_size) {
        fstate.file_size = end_offset;
    }

    return ret;
}

std::optional<xferBenchIOV>
xferBenchNixlWorker::initBasicDescObj(size_t buffer_size, int mem_dev_id, std::string name) {
    return std::optional<xferBenchIOV>(std::in_place, 0, buffer_size, mem_dev_id, name);
}

static void
cleanupBasicDescDram(xferBenchIOV &iov) {
    // Reclaim ownership of the buffer handed out by initBasicDescDram(); the
    // returned wrapper goes out of scope here and frees the buffer.
    nixlAlloc::adopt(reinterpret_cast<void *>(iov.addr), iov.len);
}

static void
cleanupBasicDescVram(xferBenchIOV &iov) {
    if (neuronCoreCount() > 0) {
        cleanupVramNeuron(iov);
        return;
    }

#if HAVE_CUDA
    cleanupVramCuda(iov);
#elif HAVE_ROCM
    cleanupVramRocm(iov);
#else
    std::cerr << "VRAM not supported without CUDA, ROCm or Neuron" << std::endl;
#endif
}

static void
cleanupBasicDescObj(xferBenchIOV &iov) {
    if (!xferBenchUtils::rmObj(iov.metaInfo)) {
        std::cerr << "Failed to remove object: " << iov.metaInfo << std::endl;
        exit(EXIT_FAILURE);
    }
}

// FILE fds are owned by xferFileState and BLK descriptors own nothing, so both
// fall through to the no-op default.
void
cleanupIov(nixl_mem_t seg_type, xferBenchIOV &iov) {
    switch (seg_type) {
    case DRAM_SEG:
        cleanupBasicDescDram(iov);
        break;
    case VRAM_SEG:
        cleanupBasicDescVram(iov);
        break;
    case OBJ_SEG:
        cleanupBasicDescObj(iov);
        break;
    default:
        break;
    }
}

std::optional<xferBenchIOV>
xferBenchNixlWorker::initBasicDescBlk(size_t buffer_size, int mem_dev_id, size_t dev_offset) {
    // The dev_offset represents the LBA (Logical Block Address) offset in the block device

    // Create IOV with LBA offset as address, buffer size, and device ID
    // The device ID corresponds to the block device UUID (e.g., 11 for local file, 14 for
    // /dev/zero)
    return std::optional<xferBenchIOV>(std::in_place, dev_offset, buffer_size, mem_dev_id);
}

bool
xferBenchNixlWorker::ensureFileHasConsistencyData(const GusliDeviceConfig &device, size_t size) {
    int flags = O_RDWR | O_CREAT | O_LARGEFILE;
    if (xferBenchConfig::storage_enable_direct) {
        flags |= O_DIRECT;
    }

    int fd = open(device.device_path.c_str(), flags, 0744);
    if (fd < 0) {
        std::cerr << "Failed to open GUSLI file: " << device.device_path << ": " << strerror(errno)
                  << std::endl;
        return false;
    }

    // Sample one page at the offset GUSLI will read from
    bool needs_write = true;
    if (auto check_alloc = nixlAlloc::make(xferBenchConfig::page_size)) {
        void *check_buf = check_alloc->addr();
        ssize_t rd = pread(fd, check_buf, xferBenchConfig::page_size, device.dev_offset);
        if (rd == (ssize_t)xferBenchConfig::page_size) {
            needs_write = false;
            uint8_t *bytes = static_cast<uint8_t *>(check_buf);
            for (ssize_t i = 0; i < rd; i++) {
                if (bytes[i] != XFERBENCH_TARGET_BUFFER_ELEMENT) {
                    needs_write = true;
                    break;
                }
            }
        }
    }

    if (needs_write) {
        std::cout << "Warning: GUSLI file '" << device.device_path << "' at offset "
                  << device.dev_offset << " does not contain expected pattern (0x" << std::hex
                  << (int)XFERBENCH_TARGET_BUFFER_ELEMENT << std::dec << "). Overwriting."
                  << std::endl;

        auto alloc = nixlAlloc::make(size);
        if (!alloc) {
            close(fd);
            return false;
        }
        void *buf = alloc->addr();
        memset(buf, XFERBENCH_TARGET_BUFFER_ELEMENT, size);

        size_t remaining = size;
        size_t offset = device.dev_offset;
        char *write_ptr = static_cast<char *>(buf);
        while (remaining > 0) {
            ssize_t rc = pwrite(fd, write_ptr, remaining, offset);
            if (rc < 0) {
                std::cerr << "Failed to write to " << device.device_path << " at offset " << offset
                          << ": " << strerror(errno) << std::endl;
                close(fd);
                return false;
            }
            remaining -= rc;
            offset += rc;
            write_ptr += rc;
        }
    } else {
        std::cout << "GUSLI file '" << device.device_path << "' at offset " << device.dev_offset
                  << " already contains expected pattern (0x" << std::hex
                  << (int)XFERBENCH_TARGET_BUFFER_ELEMENT << std::dec
                  << "). Skipping initialization." << std::endl;
    }

    close(fd);
    return true;
}

std::vector<std::vector<xferBenchIOV>>
xferBenchNixlWorker::allocateThreadMemory(int num_threads) {
    std::vector<std::vector<xferBenchIOV>> lists;
    try {
        auto status = nixlbench::createMemosContexts(
            num_threads, name, memosBackendParameters(), thread_contexts_);
        if (status != NIXL_SUCCESS) {
            std::cerr << "DOCA_MEMOS: worker context initialization failed: "
                      << nixlEnumStrings::statusStr(status) << std::endl;
            return {};
        }
        const size_t buffer_size = xferBenchConfig::total_buffer_size / num_threads;
        const size_t keys = xferBenchConfig::memos_keys_per_thread;
        std::random_device entropy;
        nixlbench::MemosKeyManifest key_manifest;
        for (int tid = 0; tid < num_threads; ++tid) {
            auto &context = *thread_contexts_[tid];
            std::shared_ptr<nixlAlloc> allocation = nixlAlloc::make(buffer_size);
            if (!allocation) {
                thread_contexts_.clear();
                remote_iovs.clear();
                return {};
            }
            const xferBenchIOV iov(reinterpret_cast<uintptr_t>(allocation->addr()), buffer_size, 0);
            std::vector<xferBenchIOV> local{iov};
            // Keep the original allocation owner; cleanup must not allocate a wrapper.
            status = context.registerMemory(iovListToNixlRegDlist(local, DRAM_SEG),
                                            std::move(allocation));
            if (status != NIXL_SUCCESS) {
                throw std::runtime_error("local worker registration failed");
            }
            std::vector<xferBenchIOV> remote;
            remote.reserve(keys);
            for (size_t key = 0; key < keys; ++key) {
                const auto object_key = nixlbench::makeMemosKey(entropy);
                key_manifest.append(object_key);
                const auto descriptor =
                    initBasicDescObj(buffer_size, static_cast<int>(tid * keys + key), object_key);
                if (!descriptor) {
                    throw std::runtime_error("remote worker descriptor initialization failed");
                }
                remote.push_back(*descriptor);
            }
            status = context.registerMemory(iovListToNixlRegDlist(remote, OBJ_SEG));
            if (status != NIXL_SUCCESS) {
                throw std::runtime_error("remote worker registration failed");
            }
            lists.push_back(std::move(local));
            remote_iovs.push_back(std::move(remote));
        }
        key_manifest.publish();
        std::cout << "DOCA_MEMOS_KEY_MANIFEST=" << key_manifest.path() << std::endl;
        std::cout << "DOCA_MEMOS: Registered " << keys * num_threads << " keys across "
                  << num_threads << " threads (random128 metaInfo=hex32; per-thread contexts)"
                  << std::endl;
    }
    catch (const std::exception &error) {
        std::cerr << "DOCA_MEMOS: " << error.what() << std::endl;
        thread_contexts_.clear();
        remote_iovs.clear();
        return {};
    }
    return lists;
}

/** Allocate and register memory descriptors for each thread. */
std::vector<std::vector<xferBenchIOV>>
xferBenchNixlWorker::allocateMemory(int num_threads) {
    if (num_threads < 1) {
        std::cerr << "Invalid worker count for buffer allocation" << std::endl;
        return {};
    }
    if (xferBenchConfig::agent_per_thread) {
        return allocateThreadMemory(num_threads);
    }
    std::vector<std::vector<xferBenchIOV>> iov_lists;
    size_t i, buffer_size, num_devices = 0;
    nixl_opt_args_t opt_args;

    if (isInitiator()) {
        num_devices = xferBenchConfig::num_initiator_dev;
    } else if (isTarget()) {
        num_devices = xferBenchConfig::num_target_dev;
    }
    if (num_devices == 0) {
        std::cerr << "No devices available for buffer allocation" << std::endl;
        return {};
    }
    buffer_size = xferBenchConfig::total_buffer_size / (num_devices * num_threads);

    if (xferBenchConfig::storage_enable_direct) {
        if (xferBenchConfig::page_size == 0) {
            std::cerr << "Error: Invalid page size returned by sysconf" << std::endl;
            exit(EXIT_FAILURE);
        }
        buffer_size =
            ((buffer_size + xferBenchConfig::page_size - 1) / xferBenchConfig::page_size) *
            xferBenchConfig::page_size;
    }

    opt_args.backends.push_back(backend_engine);

    // REDIS stays an independent backend (putRedis seeding), but remote values
    // use OBJ_SEG addressing semantics. Handle it before isObjStorageBackend()
    // so REDIS does not enter the S3/Azure putObj registration path.
    if (xferBenchConfig::backend == XFERBENCH_BACKEND_WQS) {
        std::cout << "WQS objects will be registered for each block size and batch" << std::endl;
    } else if (xferBenchConfig::backend == XFERBENCH_BACKEND_REDIS) {
        struct timeval tv;
        gettimeofday(&tv, nullptr);
        uint64_t timestamp = tv.tv_sec * 1000000ULL + tv.tv_usec;

        for (int list_idx = 0; list_idx < num_threads; list_idx++) {
            std::vector<xferBenchIOV> iov_list;
            for (i = 0; i < num_devices; i++) {
                std::string unique_name = "nixlbench_redis" + std::to_string(list_idx) + "_" +
                    std::to_string(i) + "_" + std::to_string(timestamp);

                if (xferBenchConfig::op_type == XFERBENCH_OP_READ) {
                    const size_t seed_size = xferBenchConfig::max_block_size;
                    if (!xferBenchUtils::putRedis(seed_size, unique_name)) {
                        std::cerr << "Failed to seed Redis key: " << unique_name << std::endl;
                        exit(EXIT_FAILURE);
                    }
                }

                xferBenchIOV redis_desc(0, buffer_size, i, unique_name);
                std::cout << "Creating Redis key: " << unique_name << std::endl;
                iov_list.push_back(redis_desc);
            }
            nixl_reg_dlist_t desc_list = iovListToNixlRegDlist(iov_list, OBJ_SEG);
            CHECK_NIXL_ERROR(agent->registerMem(desc_list, &opt_args), "registerMem failed");
            remote_regs_.emplace_back(*agent, backend_engine, OBJ_SEG, std::move(iov_list));
        }
    } else if (xferBenchConfig::backend == XFERBENCH_BACKEND_DOCA_MEMOS) {
        // Independent OS entropy keeps keys distinct across clients and runs,
        // even when all clients specify the same location-randomization seed.
        // Generate only at registration; prepopulation and reads reuse these IOVs.
        std::random_device key_entropy;
        const size_t keys_per_thread = xferBenchConfig::memos_keys_per_thread != 0 ?
            xferBenchConfig::memos_keys_per_thread :
            xferBenchConfig::max_batch_size;
        size_t total_keys = 0;
        for (int list_idx = 0; list_idx < num_threads; list_idx++) {
            std::vector<xferBenchIOV> iov_list;
            for (i = 0; i < num_devices; i++) {
                for (size_t b = 0; b < keys_per_thread; b++) {
                    int dev_id = static_cast<int>(list_idx * num_devices * keys_per_thread +
                                                  i * keys_per_thread + b);
                    auto basic_desc =
                        initBasicDescObj(buffer_size, dev_id, nixlbench::makeMemosKey(key_entropy));
                    if (basic_desc) {
                        iov_list.push_back(basic_desc.value());
                    }
                }
            }
            nixl_reg_dlist_t desc_list = iovListToNixlRegDlist(iov_list, OBJ_SEG);
            CHECK_NIXL_ERROR(agent->registerMem(desc_list, &opt_args), "registerMem failed");
            total_keys += iov_list.size();
            remote_iovs.push_back(iov_list);
        }
        std::cout << "DOCA_MEMOS: Registered " << total_keys << " keys across " << num_threads
                  << " threads x " << num_devices << " devices x " << keys_per_thread
                  << " keys/device" << std::endl;
    } else if (xferBenchConfig::isObjStorageBackend()) {
        buffer_size = xferBenchConfig::max_block_size;

        struct timeval tv;
        gettimeofday(&tv, nullptr);
        uint64_t timestamp = tv.tv_sec * 1000000ULL + tv.tv_usec;
        auto obj_name = [timestamp](int list_idx, int dev) {
            return "nixlbench_obj" + std::to_string(list_idx) + "_" + std::to_string(dev) + "_" +
                std::to_string(timestamp);
        };

        std::cout << "Using " << num_threads * num_devices << " objects of " << buffer_size
                  << " bytes" << std::endl;

        // A READ first needs its objects created. Each put is a network round
        // trip, so they are issued concurrently.
        if (xferBenchConfig::op_type == XFERBENCH_OP_READ) {
            constexpr int max_concurrent_puts = 16;
            const int num_objs = num_threads * num_devices;
            std::vector<char> obj_ok(num_objs, 0);
#pragma omp parallel for num_threads(std::min(num_objs, max_concurrent_puts))
            for (int n = 0; n < num_objs; n++) {
                const std::string name = obj_name(n / num_devices, n % num_devices);
                if (xferBenchUtils::putObj(buffer_size, name)) {
                    obj_ok[n] = 1;
                } else {
#pragma omp critical
                    std::cerr << "Failed to put object: " << name << std::endl;
                }
            }

            if (std::find(obj_ok.begin(), obj_ok.end(), 0) != obj_ok.end()) {
                for (int n = 0; n < num_objs; n++) {
                    if (obj_ok[n]) {
                        xferBenchUtils::rmObj(obj_name(n / num_devices, n % num_devices));
                    }
                }
                std::cerr << "Failed to create the objects of the READ run" << std::endl;
                exit(EXIT_FAILURE);
            }
        }

        for (int list_idx = 0; list_idx < num_threads; list_idx++) {
            std::vector<xferBenchIOV> iov_list;
            for (i = 0; i < num_devices; i++) {
                int obj_dev_id = list_idx * num_devices + i;
                std::string unique_name = obj_name(list_idx, i);
                auto basic_desc = initBasicDescObj(buffer_size, obj_dev_id, unique_name);
                if (basic_desc) {
                    if (xferBenchUtils::debugEnabled()) {
                        std::cout << "Creating obj: " << unique_name << std::endl;
                    }
                    iov_list.push_back(basic_desc.value());
                }
            }
            nixl_reg_dlist_t desc_list = iovListToNixlRegDlist(iov_list, OBJ_SEG);
            CHECK_NIXL_ERROR(agent->registerMem(desc_list, &opt_args), "registerMem failed");
            remote_regs_.emplace_back(*agent, backend_engine, OBJ_SEG, std::move(iov_list));
        }
    } else if (XFERBENCH_BACKEND_GUSLI == xferBenchConfig::backend) {
        // GUSLI backend uses block device descriptors
        if (gusli_devices.empty()) {
            std::cerr << "No GUSLI devices configured" << std::endl;
            exit(EXIT_FAILURE);
        }

        if (xferBenchConfig::op_type == XFERBENCH_OP_READ) {
            for (auto &device : gusli_devices) {
                if (device.device_type == 'F' &&
                    !ensureFileHasConsistencyData(device, buffer_size)) {
                    exit(EXIT_FAILURE);
                }
            }
        }

        for (int list_idx = 0; list_idx < num_threads; list_idx++) {
            std::vector<xferBenchIOV> iov_list;
            for (i = 0; i < num_devices; i++) {
                std::optional<xferBenchIOV> basic_desc;
                // Use device IDs from parsed configuration (num_devices == gusli_devices.size())
                basic_desc = initBasicDescBlk(
                    buffer_size, gusli_devices[i].device_id, gusli_devices[i].dev_offset);
                if (basic_desc) {
                    iov_list.push_back(basic_desc.value());
                }
            }
            nixl_reg_dlist_t desc_list = iovListToNixlRegDlist(iov_list, BLK_SEG);
            CHECK_NIXL_ERROR(agent->registerMem(desc_list, &opt_args), "registerMem failed");
            remote_regs_.emplace_back(*agent, backend_engine, BLK_SEG, std::move(iov_list));
        }
    } else if (xferBenchConfig::isStorageBackend()) {
        int num_buffers = num_threads * num_devices;
        int num_files = xferBenchConfig::num_files;
        int remainder_buffers = num_buffers % num_files;

        if (num_files > num_buffers) {
            std::cerr << "Error: number of buffers (" << num_buffers
                      << ") needs to be bigger or equal to the number of files (" << num_files
                      << "). Try adjusting num_files." << std::endl;
            exit(EXIT_FAILURE);
        }

        if (remainder_buffers != 0) {
            std::cerr << "Error: number of buffers (" << num_buffers
                      << ") needs to be divisible by the number of files (" << num_files
                      << "). Try adjusting num_files." << std::endl;
            exit(EXIT_FAILURE);
        }

        std::vector<std::string> filenames;
        if (!xferBenchConfig::filenames.empty()) {
            std::string filename;
            std::stringstream ss(xferBenchConfig::filenames);
            while (std::getline(ss, filename, ',')) {
                filenames.push_back(filename);
            }
        }
        remote_fds = createFileFds(getName(), num_files, filenames);
        if (remote_fds.empty()) {
            std::cerr << "Failed to create " << xferBenchConfig::backend << " file" << std::endl;
            exit(EXIT_FAILURE);
        }

        int file_idx = 0;
        for (int list_idx = 0; list_idx < num_threads; list_idx++) {
            std::vector<xferBenchIOV> iov_list;
            for (i = 0; i < num_devices; i++) {
                std::optional<xferBenchIOV> basic_desc;
                basic_desc = initBasicDescFile(buffer_size, remote_fds[file_idx], i);
                if (basic_desc) {
                    iov_list.push_back(basic_desc.value());
                }
                file_idx += 1;
                if (file_idx >= num_files) {
                    file_idx = 0;
                }
            }
            nixl_reg_dlist_t desc_list = iovListToNixlRegDlist(iov_list, FILE_SEG);
            CHECK_NIXL_ERROR(agent->registerMem(desc_list, &opt_args), "registerMem failed");
            remote_regs_.emplace_back(*agent, backend_engine, FILE_SEG, std::move(iov_list));
        }
    }

    // --device_api_mixed adds a list, sized like a group's, for the host READs.
    const int num_lists = num_threads + (xferBenchConfig::device_api_mixed ? 1 : 0);
    for (int list_idx = 0; list_idx < num_lists; list_idx++) {
        std::vector<xferBenchIOV> iov_list;
        for (i = 0; i < num_devices; i++) {
            std::optional<xferBenchIOV> basic_desc;

            switch (seg_type) {
            case DRAM_SEG: {
                // For GUSLI backend, use device ID from parsed configuration
                int mem_dev_id = (XFERBENCH_BACKEND_GUSLI == xferBenchConfig::backend &&
                                  !gusli_devices.empty()) ?
                    gusli_devices[i].device_id :
                    i;
                basic_desc = initBasicDescDram(buffer_size, mem_dev_id);
                break;
            }
            case VRAM_SEG:
                basic_desc = initBasicDescVram(buffer_size, i);
                break;
            default:
                std::cerr << "Unsupported mem type: " << seg_type << std::endl;
                exit(EXIT_FAILURE);
            }

            if (basic_desc) {
                if (!remote_regs_.empty() &&
                    xferBenchConfig::backend != XFERBENCH_BACKEND_DOCA_MEMOS) {
                    basic_desc.value().metaInfo = remote_regs_[list_idx].iovs()[i].metaInfo;
                }
                iov_list.push_back(basic_desc.value());
            }
        }

        nixl_reg_dlist_t desc_list = iovListToNixlRegDlist(iov_list, seg_type);
        CHECK_NIXL_ERROR(agent->registerMem(desc_list, &opt_args), "registerMem failed");

        local_regs_.emplace_back(*agent, backend_engine, seg_type, iov_list);

        /*
         * Workaround for a GUSLI registration bug which resets memory to 0, this initialization
         * is only needed when validating data. It was moved from the initBasicDescDram function to
         * here to avoid memsetting the memory again.
         */
        if (seg_type == DRAM_SEG && xferBenchConfig::check_consistency) {
            for (auto &iov : local_regs_.back().iovs()) {
                if (isInitiator()) {
                    memset((void *)iov.addr, XFERBENCH_INITIATOR_BUFFER_ELEMENT, iov.len);
                } else if (isTarget()) {
                    memset((void *)iov.addr, XFERBENCH_TARGET_BUFFER_ELEMENT, iov.len);
                }
            }
        }

        iov_lists.push_back(std::move(iov_list));
    }

    if (xferBenchConfig::use_device_api && isTarget()) {
        completion_counter_iov = initCompletionCounterVram();
        if (!completion_counter_iov.has_value()) {
            std::cerr << "NIXL: failed to allocate completion counter for Device API" << std::endl;
            std::exit(EXIT_FAILURE);
        }
        std::vector<xferBenchIOV> cc_list{completion_counter_iov.value()};
        nixl_reg_dlist_t cc_desc = iovListToNixlRegDlist(cc_list, VRAM_SEG);
        CHECK_NIXL_ERROR(agent->registerMem(cc_desc, &opt_args),
                         "registerMem failed for completion counter");
    }

    return iov_lists;
}

void
xferBenchNixlWorker::deallocateMemory(std::vector<std::vector<xferBenchIOV>> &iov_lists) {
    if (xferBenchConfig::agent_per_thread) {
        thread_contexts_.clear();
        remote_iovs.clear();
        iov_lists.clear();
        return;
    }
    if (xferBenchConfig::isObjStorageBackend()) {
        size_t num_objs = 0;
        for (const auto &region : remote_regs_) {
            num_objs += region.iovs().size();
        }
        if (xferBenchConfig::backend == XFERBENCH_BACKEND_WQS) {
            std::cout << "Releasing " << num_objs
                      << " WQS registrations; objects remain for storage eviction" << std::endl;
        } else {
            std::cout << "Removing " << num_objs << " objects" << std::endl;
        }
    }
    // Ordering: deregister remote regions before local ones
    // (remote registrations may reference local buffers).

    // DOCA_MEMOS remote IOVs are stored separately from NixlMemRegion because
    // the generic OBJ_SEG cleanup path calls rmObj, which DOCA_MEMOS doesn't support.
    if (!remote_iovs.empty()) {
        nixl_opt_args_t opt_args;
        opt_args.backends.push_back(backend_engine);
        for (auto &iov_list : remote_iovs) {
            nixl_reg_dlist_t desc_list = iovListToNixlRegDlist(iov_list, OBJ_SEG);
            CHECK_NIXL_ERROR(agent->deregisterMem(desc_list, &opt_args), "deregisterMem failed");
        }
        remote_iovs.clear();
    }

    // NixlMemRegion::release() handles deregisterMem + per-IOV cleanup for all
    // other backends. xferFileState RAII closes backing fds after deregistrations.
    remote_regs_.clear();
    remote_fds.clear();

    if (completion_counter_iov.has_value()) {
        if (isTarget()) {
            std::vector<xferBenchIOV> cc_list{completion_counter_iov.value()};
            nixl_reg_dlist_t cc_desc = iovListToNixlRegDlist(cc_list, VRAM_SEG);
            nixl_opt_args_t opt_args;
            opt_args.backends.push_back(backend_engine);
            CHECK_NIXL_ERROR(agent->deregisterMem(cc_desc, &opt_args),
                             "deregisterMem failed for completion counter");
            cleanupBasicDescVram(completion_counter_iov.value());
        }
        completion_counter_iov.reset();
    }

    local_regs_.clear();
    iov_lists.clear();
}

int
xferBenchNixlWorker::exchangeMetadata() {
    int meta_sz, ret = 0;

    // Skip metadata exchange for storage backends or when ETCD is not available
    if (xferBenchConfig::isStorageBackend()) {
        return 0;
    }

    if (isTarget()) {
        std::string local_metadata;
        const char *buffer;
        int destrank;

        agent->getLocalMD(local_metadata);

        buffer = local_metadata.data();
        meta_sz = local_metadata.size();

        if (IS_PAIRWISE_AND_SG()) {
            destrank = rt->getRank() - xferBenchConfig::num_target_dev;
            // XXX: Fix up the rank, depends on processes distributed on hosts
            // assumes placement is adjacent ranks to same node
        } else {
            destrank = 0;
        }
        rt->sendInt(&meta_sz, destrank);
        rt->sendChar((char *)buffer, meta_sz, destrank);
    } else if (isInitiator()) {
        int srcrank;

        if (IS_PAIRWISE_AND_SG()) {
            srcrank = rt->getRank() + xferBenchConfig::num_initiator_dev;
            // XXX: Fix up the rank, depends on processes distributed on hosts
            // assumes placement is adjacent ranks to same node
        } else {
            srcrank = 1;
        }

        ret = rt->recvInt(&meta_sz, srcrank);
        if (ret < 0) {
            std::cerr << "NIXL: failed to receive metadata size" << std::endl;
            return ret;
        }

        std::string remote_metadata(meta_sz, '\0');
        ret = rt->recvChar(remote_metadata.data(), meta_sz, srcrank);
        if (ret < 0) {
            std::cerr << "NIXL: failed to receive metadata" << std::endl;
            return ret;
        }

        nixl_status_t status = agent->loadRemoteMD(remote_metadata, remote_agent_name);
        if (status != NIXL_SUCCESS) {
            std::cerr << "NIXL: loadRemoteMD failed: " << nixlEnumStrings::statusStr(status)
                      << std::endl;
            return -1;
        }
    }

    return ret;
}

/**
 * Build remote transfer IOV lists for storage backends, or exchange them with the peer.
 *
 * @param local_iovs Per-thread local transfer IOV lists, including batched descriptors.
 * @param block_size Transfer block size in bytes for storage backends.
 * @return Remote IOV lists for storage backends or the initiator; empty on peer targets.
 */
std::vector<std::vector<xferBenchIOV>>
xferBenchNixlWorker::exchangeIOV(const std::vector<std::vector<xferBenchIOV>> &local_iovs,
                                 size_t block_size) {
    std::vector<std::vector<xferBenchIOV>> res;
    int desc_str_sz;

    if (xferBenchConfig::backend == XFERBENCH_BACKEND_WQS) {
        remote_regs_.clear();
        nixl_opt_args_t options;
        options.backends.push_back(backend_engine);
        for (const auto &local : local_iovs) {
            std::vector<xferBenchIOV> objects;
            objects.reserve(local.size());
            for (const auto &iov : local) {
                if (next_wqs_object_ > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
                    std::cerr << "WQS benchmark object IDs exhausted" << std::endl;
                    std::exit(EXIT_FAILURE);
                }
                const int id = static_cast<int>(next_wqs_object_++);
                objects.emplace_back(0, iov.len, id, wqs_run_prefix_ + std::to_string(id));
            }
            const auto descriptors = iovListToNixlRegDlist(objects, OBJ_SEG);
            CHECK_NIXL_ERROR(agent->registerMem(descriptors, &options), "register WQS objects");
            remote_regs_.emplace_back(*agent, backend_engine, OBJ_SEG, objects);
            if (xferBenchConfig::op_type == XFERBENCH_OP_READ) {
                for (const auto &iov : local) {
                    std::memset(reinterpret_cast<void *>(iov.addr),
                                XFERBENCH_TARGET_BUFFER_ELEMENT,
                                iov.len);
                }
                CHECK_NIXL_ERROR(transferObjects(NIXL_WRITE, local, objects),
                                 "seed WQS READ objects");
                for (const auto &iov : local) {
                    std::memset(reinterpret_cast<void *>(iov.addr),
                                XFERBENCH_INITIATOR_BUFFER_ELEMENT,
                                iov.len);
                }
            }
            if (xferBenchConfig::randomize_location_mode ==
                XFERBENCH_RANDOMIZE_LOCATION_MODE_BLOCK_ALIGNED) {
                std::shuffle(objects.begin(), objects.end(), default_rng_);
            }
            res.push_back(std::move(objects));
        }
        if (xferBenchConfig::reregister_mem) {
            // Per-iteration registration must own the object IDs without a base registration.
            remote_regs_.clear();
        }
        return res;
    }

    if (xferBenchConfig::isStorageBackend()) {
        size_t fd_idx = 0;
        uint64_t file_offset = 0;
        for (size_t list_idx = 0; list_idx < local_iovs.size(); list_idx++) {
            const auto &iov_list = local_iovs[list_idx];
            std::vector<xferBenchIOV> remote_iov_list;
            size_t num_devices = iov_list.size();

            if (XFERBENCH_BACKEND_DOCA_MEMOS == xferBenchConfig::backend) {
                // allocateMemory() registers max_batch_size keys per device. The local
                // list is device-major too, so each device's descriptors cycle through
                // that device's keys. Smaller batches use a prefix of them.
                const auto &keys = remote_iovs[list_idx];
                const size_t keys_per_dev = xferBenchConfig::max_batch_size;
                const size_t num_devs = keys.size() / keys_per_dev;
                if (num_devs == 0 || iov_list.size() % num_devs != 0) {
                    std::cerr << "DOCA_MEMOS: local IOV count " << iov_list.size()
                              << " does not split across " << num_devs << " devices" << std::endl;
                    std::exit(EXIT_FAILURE);
                }
                const size_t local_per_dev = iov_list.size() / num_devs;
                for (size_t idx = 0; idx < iov_list.size(); idx++) {
                    const size_t dev = idx / local_per_dev;
                    const size_t slot = (idx % local_per_dev) % keys_per_dev;
                    xferBenchIOV remote_iov(keys[dev * keys_per_dev + slot]);
                    remote_iov.len = iov_list[idx].len;
                    remote_iov_list.push_back(remote_iov);
                }
                res.push_back(remote_iov_list);
                continue;
            }

            for (size_t devidx = 0; devidx < num_devices; devidx++) {
                const auto &iov = iov_list[devidx];
                if (XFERBENCH_BACKEND_REDIS == xferBenchConfig::backend) {
                    xferBenchIOV redis_remote(iov);
                    redis_remote.addr = 0;
                    redis_remote.len = block_size;
                    remote_iov_list.push_back(redis_remote);
                } else if (xferBenchConfig::isObjStorageBackend()) {
                    std::optional<xferBenchIOV> basic_desc;
                    int obj_dev_id = list_idx * xferBenchConfig::num_initiator_dev + iov.devId;
                    basic_desc = initBasicDescObj(iov.len, obj_dev_id, iov.metaInfo);
                    if (basic_desc) {
                        remote_iov_list.push_back(basic_desc.value());
                    }
                } else if (XFERBENCH_BACKEND_GUSLI == xferBenchConfig::backend) {
                    xferBenchIOV iov_remote(iov);
                    iov_remote.addr = gusli_devices[devidx].dev_offset + file_offset;
                    iov_remote.len = block_size;
                    iov_remote.devId = iov.devId;
                    remote_iov_list.push_back(iov_remote);
                } else {
                    xferBenchIOV iov_remote(iov);
                    iov_remote.addr = file_offset;
                    iov_remote.len = block_size;
                    iov_remote.devId = remote_fds[fd_idx].fd;
                    remote_iov_list.push_back(iov_remote);
                    fd_idx++;
                    if (fd_idx >= remote_fds.size()) {
                        const std::size_t max_offset_in_blocks =
                            (local_iovs.size() * iov_list.size() / remote_fds.size()) - 1;
                        file_offset = getFileOffset(file_offset, max_offset_in_blocks, block_size);
                        fd_idx = 0;
                    }
                }
            }

            if (xferBenchConfig::randomize_location_mode ==
                XFERBENCH_RANDOMIZE_LOCATION_MODE_BLOCK_ALIGNED) {
                std::shuffle(remote_iov_list.begin(), remote_iov_list.end(), default_rng_);
            }

            res.push_back(remote_iov_list);
            if (XFERBENCH_BACKEND_GUSLI == xferBenchConfig::backend) {
                const size_t max_offset_in_blocks = local_iovs.size() - 1;
                file_offset = getFileOffset(file_offset, max_offset_in_blocks, block_size);
            }
        }
    } else {
        for (const auto &local_iov : local_iovs) {
            nixlSerDes ser_des;
            nixl_xfer_dlist_t local_desc(seg_type);

            iovListToNixlXferDlist(local_iov, local_desc);

            if (isTarget()) {
                int destrank;
                if (IS_PAIRWISE_AND_SG()) {
                    destrank = rt->getRank() - xferBenchConfig::num_target_dev;
                    // XXX: Fix up the rank, depends on processes distributed on hosts
                    // assumes placement is adjacent ranks to same node
                } else {
                    destrank = 0;
                }

                local_desc.serialize(&ser_des);
                std::string desc_str = ser_des.exportStr();
                desc_str_sz = desc_str.size();
                rt->sendInt(&desc_str_sz, destrank);
                rt->sendChar(desc_str.data(), desc_str.size(), destrank);
            } else if (isInitiator()) {
                int srcrank;
                if (IS_PAIRWISE_AND_SG()) {
                    srcrank = rt->getRank() + xferBenchConfig::num_initiator_dev;
                    // XXX: Fix up the rank, depends on processes distributed on hosts
                    // assumes placement is adjacent ranks to same node
                } else {
                    srcrank = 1;
                }

                if (rt->recvInt(&desc_str_sz, srcrank) != 0) {
                    std::cerr << "NIXL: failed to receive metadata size" << std::endl;
                    std::exit(EXIT_FAILURE);
                }

                std::string desc_str;
                desc_str.resize(desc_str_sz, '\0');
                if (rt->recvChar(desc_str.data(), desc_str.size(), srcrank) != 0) {
                    std::cerr << "NIXL: failed to receive metadata" << std::endl;
                    std::exit(EXIT_FAILURE);
                }

                ser_des.importStr(desc_str);

                nixl_xfer_dlist_t remote_desc(&ser_des);
                res.emplace_back(nixlXferDlistToIOVList(remote_desc));
            }
        }
    }

    if (xferBenchConfig::use_device_api) {
        if (isTarget() && completion_counter_iov.has_value()) {
            nixlSerDes cc_ser;
            nixl_xfer_dlist_t cc_dlist(seg_type);
            nixlBasicDesc cc_basic;
            const xferBenchIOV &cc = completion_counter_iov.value();
            cc_basic.addr = cc.addr;
            cc_basic.len = cc.len;
            cc_basic.devId = cc.devId;
            cc_dlist.addDesc(cc_basic);
            cc_dlist.serialize(&cc_ser);
            std::string cc_export = cc_ser.exportStr();
            int destrank;
            if (IS_PAIRWISE_AND_SG()) {
                destrank = rt->getRank() - xferBenchConfig::num_target_dev;
            } else {
                destrank = 0;
            }
            desc_str_sz = static_cast<int>(cc_export.size());
            rt->sendInt(&desc_str_sz, destrank);
            rt->sendChar(cc_export.data(), cc_export.size(), destrank);
        } else if (isInitiator()) {
            nixlSerDes cc_ser;
            int srcrank;
            if (IS_PAIRWISE_AND_SG()) {
                srcrank = rt->getRank() + xferBenchConfig::num_initiator_dev;
            } else {
                srcrank = 1;
            }
            completion_counter_iov.reset();
            if (rt->recvInt(&desc_str_sz, srcrank) != 0) {
                std::cerr << "NIXL: failed to receive completion counter descriptor size"
                          << std::endl;
                std::exit(EXIT_FAILURE);
            }
            std::string cc_str;
            cc_str.resize(static_cast<size_t>(desc_str_sz), '\0');
            if (rt->recvChar(cc_str.data(), cc_str.size(), srcrank) != 0) {
                std::cerr << "NIXL: failed to receive completion counter descriptor" << std::endl;
                std::exit(EXIT_FAILURE);
            }
            cc_ser.importStr(cc_str);
            nixl_xfer_dlist_t remote_cc(&cc_ser);
            std::vector<xferBenchIOV> cc_iovs = nixlXferDlistToIOVList(remote_cc);
            if (cc_iovs.size() != 1) {
                std::cerr << "NIXL: expected 1 completion counter descriptor, got "
                          << cc_iovs.size() << std::endl;
                std::exit(EXIT_FAILURE);
            }
            completion_counter_iov = cc_iovs[0];
            if (completion_counter_iov->len != deviceCounterBytes()) {
                std::cerr << "NIXL: completion counter descriptor size mismatch: received "
                          << completion_counter_iov->len << " bytes, expected "
                          << deviceCounterBytes() << " bytes for "
                          << xferBenchConfig::device_channel_num << " channels" << std::endl;
                std::exit(EXIT_FAILURE);
            }
        }
    }

    // Ensure all processes have completed the exchange with a barrier/sync
    synchronize();
    return res;
}

nixl_status_t
xferBenchNixlWorker::transferObjects(nixl_xfer_op_t operation,
                                     const std::vector<xferBenchIOV> &local,
                                     const std::vector<xferBenchIOV> &remote) {
    nixl_xfer_dlist_t local_desc(DRAM_SEG), remote_desc(OBJ_SEG);
    iovListToNixlXferDlist(local, local_desc);
    iovListToNixlXferDlist(remote, remote_desc);
    nixl_opt_args_t options;
    options.backends.push_back(backend_engine);
    nixlXferReqH *request = nullptr;
    auto status = agent->createXferReq(operation, local_desc, remote_desc, name, request, &options);
    if (status != NIXL_SUCCESS) {
        return status;
    }
    status = agent->postXferReq(request, &options);
    while (status == NIXL_IN_PROG && !signaled()) {
        std::this_thread::yield();
        status = agent->getXferStatus(request);
    }
    const auto released = agent->releaseXferReq(request);
    if (status == NIXL_IN_PROG) {
        return NIXL_ERR_CANCELED;
    }
    return status == NIXL_SUCCESS ? released : status;
}

bool
xferBenchNixlWorker::validateTransfer(bool is_initiator,
                                      std::vector<std::vector<xferBenchIOV>> &local,
                                      std::vector<std::vector<xferBenchIOV>> &remote) {
    if (xferBenchConfig::backend != XFERBENCH_BACKEND_WQS || !xferBenchConfig::check_consistency ||
        !is_initiator || xferBenchConfig::op_type != XFERBENCH_OP_WRITE) {
        return xferBenchWorker::validateTransfer(is_initiator, local, remote);
    }
    for (size_t i = 0; i < local.size(); ++i) {
        std::optional<NixlMemRegion> registration;
        if (xferBenchConfig::reregister_mem) {
            nixl_opt_args_t options;
            options.backends.push_back(backend_engine);
            const auto descriptors = iovListToNixlRegDlist(remote[i], OBJ_SEG);
            if (agent->registerMem(descriptors, &options) != NIXL_SUCCESS) {
                return false;
            }
            registration.emplace(*agent, backend_engine, OBJ_SEG, remote[i]);
        }
        for (const auto &iov : local[i]) {
            std::memset(reinterpret_cast<void *>(iov.addr), 0, iov.len);
        }
        if (transferObjects(NIXL_READ, local[i], remote[i]) != NIXL_SUCCESS) {
            return false;
        }
        for (const auto &iov : local[i]) {
            const auto *bytes = reinterpret_cast<const uint8_t *>(iov.addr);
            if (!std::all_of(bytes, bytes + iov.len, [](uint8_t value) {
                    return value == XFERBENCH_INITIATOR_BUFFER_ELEMENT;
                })) {
                std::cerr << "WQS write consistency check failed" << std::endl;
                return false;
            }
        }
    }
    return true;
}

// Helper to prepare transfer descriptors based on backend type
static void
prepareTransferDescriptors(nixl_xfer_dlist_t &local_desc,
                           nixl_xfer_dlist_t &remote_desc,
                           const std::vector<xferBenchIOV> &local_iov,
                           const std::vector<xferBenchIOV> &remote_iov) {
    // Pick the remote descriptor mem type from the storage taxonomy of the active backend.
    if (xferBenchConfig::isObjStorageBackend()) {
        remote_desc = nixl_xfer_dlist_t(OBJ_SEG);
    } else if (xferBenchConfig::isBlkStorageBackend()) {
        remote_desc = nixl_xfer_dlist_t(BLK_SEG);
    } else if (xferBenchConfig::isStorageBackend()) {
        remote_desc = nixl_xfer_dlist_t(FILE_SEG);
    }

    iovListToNixlXferDlist(local_iov, local_desc);
    iovListToNixlXferDlist(remote_iov, remote_desc);
}

static nixl_mem_t
getRemoteSegType() {
    if (xferBenchConfig::isObjStorageBackend()) {
        return OBJ_SEG;
    } else if (xferBenchConfig::isBlkStorageBackend()) {
        return BLK_SEG;
    } else if (xferBenchConfig::isStorageBackend()) {
        return FILE_SEG;
    }
    return GET_SEG_TYPE(false);
}

// Register local and remote memory with the agent.
static nixl_status_t
registerIterationMem(nixlAgent *agent,
                     const std::vector<xferBenchIOV> &local_iov,
                     const std::vector<xferBenchIOV> &remote_iov,
                     nixlBackendH *backend_engine) {
    nixl_opt_args_t reg_args;
    reg_args.backends.push_back(backend_engine);

    nixl_reg_dlist_t local_reg = iovListToNixlRegDlist(local_iov, GET_SEG_TYPE(true));
    nixl_status_t rc = agent->registerMem(local_reg, &reg_args);
    if (rc != NIXL_SUCCESS) {
        return rc;
    }

    if (xferBenchConfig::isStorageBackend()) {
        nixl_reg_dlist_t remote_reg = iovListToNixlRegDlist(remote_iov, getRemoteSegType());
        rc = agent->registerMem(remote_reg, &reg_args);
        if (rc != NIXL_SUCCESS) {
            return rc;
        }
    }

    return NIXL_SUCCESS;
}

// Deregister local and remote memory from the agent.
static nixl_status_t
deregisterIterationMem(nixlAgent *agent,
                       const std::vector<xferBenchIOV> &local_iov,
                       const std::vector<xferBenchIOV> &remote_iov,
                       nixlBackendH *backend_engine) {
    nixl_opt_args_t reg_args;
    reg_args.backends.push_back(backend_engine);

    nixl_reg_dlist_t local_reg = iovListToNixlRegDlist(local_iov, GET_SEG_TYPE(true));
    nixl_status_t rc = agent->deregisterMem(local_reg, &reg_args);
    if (rc != NIXL_SUCCESS) {
        return rc;
    }

    if (xferBenchConfig::isStorageBackend()) {
        nixl_reg_dlist_t remote_reg = iovListToNixlRegDlist(remote_iov, getRemoteSegType());
        rc = agent->deregisterMem(remote_reg, &reg_args);
        if (rc != NIXL_SUCCESS) {
            return rc;
        }
    }

    return NIXL_SUCCESS;
}

// Per-slot state for execTransferLoop. A slot owns its slice of the IOV
// vector for the lifetime of the run; req/registered track the current
// nixlXferReqH and registration state so the prepare/post/recycle helpers
// can be called idempotently.
struct slotState {
    std::vector<xferBenchIOV> local_iov;
    std::vector<xferBenchIOV> remote_iov;
    nixlXferReqH *req = nullptr;
    bool in_flight = false;
    bool registered = false;
    nixlTime::us_t post_ts = 0;
    nixlDlistH *prep_local_dlist = nullptr;
    nixlDlistH *prep_remote_dlist = nullptr;
    std::vector<int> indices;
};

// Register memory (if --reregister_mem) and create the XferReq for a slot
// that doesn't already have one. Records the wall-clock time as
// prepare_duration.
static nixl_status_t
prepareSlot(nixlAgent *agent,
            nixlBackendH *backend_engine,
            const nixl_xfer_op_t op,
            const std::string &target,
            nixl_opt_args_t &params,
            xferBenchStats &thread_stats,
            slotState &slot) {
    const bool reregister = xferBenchConfig::reregister_mem;
    const nixlTime::us_t prep_start = nixlTime::getUs();

    if (reregister && !slot.registered) {
        nixl_status_t rc =
            registerIterationMem(agent, slot.local_iov, slot.remote_iov, backend_engine);
        if (rc != NIXL_SUCCESS) {
            return rc;
        }
        slot.registered = true;
    }

    if (!slot.req) {
        nixl_status_t rc;
        if (xferBenchConfig::prepared_xfer) {
            if (!slot.prep_local_dlist) {
                nixl_xfer_dlist_t ld(GET_SEG_TYPE(true));
                nixl_xfer_dlist_t rd(GET_SEG_TYPE(false));
                prepareTransferDescriptors(ld, rd, slot.local_iov, slot.remote_iov);
                rc = agent->prepXferDlist(NIXL_INIT_AGENT, ld, slot.prep_local_dlist, &params);
                if (rc != NIXL_SUCCESS) {
                    return rc;
                }
                rc = agent->prepXferDlist(target, rd, slot.prep_remote_dlist, &params);
                if (rc != NIXL_SUCCESS) {
                    return rc;
                }
                slot.indices.resize(ld.descCount());
                std::iota(slot.indices.begin(), slot.indices.end(), 0);
            }
            rc = agent->makeXferReq(op,
                                    *slot.prep_local_dlist,
                                    slot.indices,
                                    *slot.prep_remote_dlist,
                                    slot.indices,
                                    slot.req,
                                    &params);
        } else {
            nixl_xfer_dlist_t ld(GET_SEG_TYPE(true));
            nixl_xfer_dlist_t rd(GET_SEG_TYPE(false));
            prepareTransferDescriptors(ld, rd, slot.local_iov, slot.remote_iov);
            rc = agent->createXferReq(op, ld, rd, target, slot.req, &params);
        }
        if (rc != NIXL_SUCCESS) {
            return rc;
        }
    }

    thread_stats.prepare_duration.add(nixlTime::getUs() - prep_start);
    return NIXL_SUCCESS;
}

// Post the slot's request and record post_duration. Marks the slot
// in-flight; the caller drives completion via getXferStatus.
static nixl_status_t
postSlot(nixlAgent *agent,
         xferBenchStats &thread_stats,
         slotState &slot,
         bool collect = true,
         uint64_t collect_before_us = 0,
         size_t sample_limit = 0) {
    const nixlTime::us_t post_start = nixlTime::getUs();
    nixl_status_t rc = agent->postXferReq(slot.req);
    if (rc != NIXL_SUCCESS && rc != NIXL_IN_PROG) {
        return rc;
    }
    slot.post_ts = nixlTime::getUs();
    if (collect && (collect_before_us == 0 || slot.post_ts < collect_before_us)) {
        if (collect_before_us != 0) {
            ++thread_stats.duration.post_eligible_batches;
        }
        if (sample_limit == 0 || thread_stats.post_duration.count() < sample_limit) {
            thread_stats.post_duration.add(slot.post_ts - post_start);
        }
    }
    slot.in_flight = true;
    return NIXL_SUCCESS;
}

// Reuse the same release deadline across all requests in a cleanup pass.
static constexpr auto cleanup_drain_timeout = std::chrono::seconds(10);

static void
releaseSlotHandles(nixlAgent *agent,
                   slotState &slot,
                   std::chrono::steady_clock::time_point deadline) {
    if (!nixlbench::releaseTransferHandles(
            *agent, slot.req, slot.prep_local_dlist, slot.prep_remote_dlist, deadline)) {
        // Returning would let the caller deregister or free buffers still owned by the backend.
        std::cerr << "Could not release a transfer request or its descriptors; "
                  << "exiting before buffer teardown" << std::endl;
        std::_Exit(EXIT_FAILURE);
    }
    slot.in_flight = false;
}

// Tear down the request and (if --reregister_mem) the registration so the
// next prepareSlot exercises the full lifecycle.
static nixl_status_t
recycleSlot(nixlAgent *agent, nixlBackendH *backend_engine, slotState &slot) {
    releaseSlotHandles(agent, slot, std::chrono::steady_clock::now() + cleanup_drain_timeout);
    slot.indices.clear();
    if (xferBenchConfig::reregister_mem && slot.registered) {
        nixl_status_t rc =
            deregisterIterationMem(agent, slot.local_iov, slot.remote_iov, backend_engine);
        slot.registered = false;
        if (rc != NIXL_SUCCESS) {
            return rc;
        }
    }
    return NIXL_SUCCESS;
}

static void
cleanupSlots(nixlAgent *agent,
             nixlBackendH *backend_engine,
             std::vector<slotState> &slots,
             const std::atomic<int> *terminate_ptr) {
    const auto deadline = std::chrono::steady_clock::now() + cleanup_drain_timeout;
    if (xferBenchConfig::backend == XFERBENCH_BACKEND_DOCA_MEMOS && terminate_ptr &&
        terminate_ptr->load()) {
        nixlbench::cancelActiveMemosSlots(*agent, slots);
    }
    for (auto &slot : slots) {
        releaseSlotHandles(agent, slot, deadline);
        if (xferBenchConfig::reregister_mem && slot.registered) {
            deregisterIterationMem(agent, slot.local_iov, slot.remote_iov, backend_engine);
            slot.registered = false;
        }
    }
}

// Cycle through the configured key banks with the usual transfer timing and stop flag.
struct DurationControl {
    uint64_t start_us = 0;
    uint64_t warmup_us = 0;
    uint64_t duration_us = 0;
    std::atomic<bool> preparation_failed{false};
};

static int
execMemosKeyPoolLoop(nixlAgent *agent,
                     nixlBackendH *backend_engine,
                     const nixl_xfer_op_t op,
                     const std::string &target,
                     nixl_opt_args_t &params,
                     const int num_iter,
                     const int descriptor_depth,
                     xferBenchStats &thread_stats,
                     const std::vector<xferBenchIOV> &local_iov,
                     const std::vector<xferBenchIOV> &remote_iov,
                     const std::atomic<int> *terminate_ptr,
                     DurationControl *duration,
                     bool setup_ready) {
    const size_t batch = xferBenchConfig::max_batch_size;
    const size_t keys = xferBenchConfig::memos_keys_per_thread;
    bool prepared = setup_ready && local_iov.size() == keys && remote_iov.size() == keys;
    if (setup_ready && !prepared) {
        std::cerr << "DOCA_MEMOS: key-pool descriptor count mismatch" << std::endl;
    }

    // Prepare one request per disjoint batch of keys. Working-set size and
    // the number of batches in flight are configured independently.
    std::vector<slotState> banks;
    auto cleanup =
        make_scope_guard([&] { cleanupSlots(agent, backend_engine, banks, terminate_ptr); });
    std::optional<nixlbench::MemosDurationWorkspace> workspace;
    try {
        prepared = prepared && !(terminate_ptr && terminate_ptr->load());
        banks.resize(prepared ? keys / batch : 0);
        for (size_t bank = 0; prepared && bank < banks.size(); ++bank) {
            if (terminate_ptr && terminate_ptr->load()) {
                prepared = false;
                break;
            }
            auto &slot = banks[bank];
            const size_t offset = bank * batch;
            slot.local_iov.assign(local_iov.begin() + offset, local_iov.begin() + offset + batch);
            slot.remote_iov.assign(remote_iov.begin() + offset,
                                   remote_iov.begin() + offset + batch);
            const auto rc =
                prepareSlot(agent, backend_engine, op, target, params, thread_stats, slot);
            if (rc != NIXL_SUCCESS) {
                prepared = false;
                break;
            }
        }
        if (terminate_ptr && terminate_ptr->load()) {
            prepared = false;
        }
        if (duration != nullptr && prepared) {
            workspace.emplace(banks.size(), xferBenchConfig::pipeline_depth);
        }
    }
    catch (const std::exception &error) {
        std::cerr << "MEMOS worker preparation failed: " << error.what() << std::endl;
        prepared = false;
    }
    if (duration != nullptr) {
        if (!prepared) {
            duration->preparation_failed.store(true);
        }
        // Every worker participates even if its preparation failed, so no
        // peer can wait forever at the common-start barrier.
#pragma omp barrier
#pragma omp single
        { duration->start_us = nixlbench::steadyTimeUs(); }
        if (duration->preparation_failed.load()) {
            return -1;
        }
        thread_stats.clear(); // Request preparation is outside the measurement window.
        const uint64_t begin = duration->start_us + duration->warmup_us;
        const uint64_t end = begin + duration->duration_us;
        const bool success = nixlbench::runMemosDurationPipeline(
            banks.size(),
            xferBenchConfig::pipeline_depth,
            xferBenchConfig::memos_reuse_local,
            duration->start_us,
            duration->warmup_us,
            duration->duration_us,
            [&](size_t bank) {
                // The cutoff applies to this dispatch check. Descheduling
                // before postSlot can delay the post into the drain period.
                const uint64_t dispatch = nixlbench::steadyTimeUs();
                if (dispatch >= end) {
                    return nixlbench::MemosPostResult{nixlbench::MemosPostStatus::skipped,
                                                      dispatch};
                }
                const auto status = postSlot(agent,
                                             thread_stats,
                                             banks[bank],
                                             dispatch >= begin,
                                             end,
                                             xferBenchConfig::duration_latency_samples);
                return nixlbench::MemosPostResult{status == NIXL_SUCCESS ?
                                                      nixlbench::MemosPostStatus::posted :
                                                      nixlbench::MemosPostStatus::error,
                                                  dispatch};
            },
            [&](size_t bank) {
                const auto rc = agent->getXferStatus(banks[bank].req);
                if (rc == NIXL_IN_PROG) {
                    return nixlbench::MemosBatchStatus::pending;
                }
                return rc == NIXL_SUCCESS ? nixlbench::MemosBatchStatus::complete :
                                            nixlbench::MemosBatchStatus::error;
            },
            [&](size_t bank, bool latency_sample, uint64_t completion_us) {
                if (latency_sample &&
                    thread_stats.transfer_duration.count() <
                        static_cast<size_t>(xferBenchConfig::duration_latency_samples)) {
                    thread_stats.transfer_duration.add(completion_us - banks[bank].post_ts);
                }
                banks[bank].in_flight = false;
            },
            [] { return nixlbench::steadyTimeUs(); },
            [&] { return terminate_ptr && terminate_ptr->load(); },
            thread_stats.duration,
            &*workspace);
        thread_stats.duration.latency_samples = thread_stats.transfer_duration.count();
        thread_stats.duration.post_samples = thread_stats.post_duration.count();
        return success ? 0 : -1;
    }
    if (!prepared) {
        return -1;
    }
    if (xferBenchConfig::pipeline_depth > 1) {
        const bool success = nixlbench::runMemosPipeline(
            banks.size(),
            xferBenchConfig::pipeline_depth,
            num_iter,
            [&](size_t bank) { return postSlot(agent, thread_stats, banks[bank]) == NIXL_SUCCESS; },
            [&](size_t bank) {
                auto &slot = banks[bank];
                const auto rc = agent->getXferStatus(slot.req);
                if (rc == NIXL_IN_PROG) {
                    return nixlbench::MemosBatchStatus::pending;
                }
                if (rc != NIXL_SUCCESS) {
                    return nixlbench::MemosBatchStatus::error;
                }
                thread_stats.transfer_duration.add(nixlTime::getUs() - slot.post_ts);
                slot.in_flight = false;
                return nixlbench::MemosBatchStatus::complete;
            },
            [&] { return terminate_ptr && terminate_ptr->load(); },
            xferBenchConfig::memos_reuse_local);
        return success ? 0 : -1;
    }
    for (int iteration = 0; iteration < num_iter; ++iteration) {
        if (terminate_ptr && terminate_ptr->load()) {
            return -1;
        }
        auto &slot = banks[static_cast<size_t>(iteration) % banks.size()];
        auto rc = postSlot(agent, thread_stats, slot);
        if (rc != NIXL_SUCCESS) {
            return -1;
        }
        do {
            if (terminate_ptr && terminate_ptr->load()) {
                return -1;
            }
            rc = agent->getXferStatus(slot.req);
        } while (rc == NIXL_IN_PROG);
        if (rc != NIXL_SUCCESS) {
            return -1;
        }
        thread_stats.transfer_duration.add(nixlTime::getUs() - slot.post_ts);
        slot.in_flight = false;
    }
    return 0;
}

// Run num_iter transfers using a sliding window of pipeline_depth in-flight
// requests. Depth=1 collapses to the original "one create, N posts, one
// release" baseline (the previous execTransferIterations); --recreate_xfer
// tears down and rebuilds the request between iterations, --reregister_mem
// adds the matching registerMem/deregisterMem cycle.
static int
execTransferLoop(nixlAgent *agent,
                 nixlBackendH *backend_engine,
                 const nixl_xfer_op_t op,
                 const std::string &target,
                 nixl_opt_args_t &params,
                 const int num_iter,
                 const int descriptor_depth,
                 xferBenchStats &thread_stats,
                 const std::vector<xferBenchIOV> &local_iov,
                 const std::vector<xferBenchIOV> &remote_iov,
                 const std::atomic<int> *terminate_ptr = nullptr) {
    const int depth = std::min(descriptor_depth, num_iter);
    if (depth < descriptor_depth && num_iter > 1 && omp_get_thread_num() == 0) {
        std::cout << "Warning: capping descriptor_depth from " << descriptor_depth << " to "
                  << depth << " (phase num_iter=" << num_iter << ")" << std::endl;
    }
    const bool recreate = xferBenchConfig::recreate_xfer;

    if (local_iov.size() % descriptor_depth != 0) {
        std::cerr << "Error: descriptor count (" << local_iov.size()
                  << ") is not evenly divisible by descriptor depth (" << descriptor_depth << ")"
                  << std::endl;
        return -1;
    }
    // Capping concurrency must preserve each request's original descriptor group.
    const size_t entries_per_slot = local_iov.size() / descriptor_depth;

    std::vector<slotState> slots(depth);
    for (int s = 0; s < depth; s++) {
        auto lb = local_iov.begin() + s * entries_per_slot;
        auto rb = remote_iov.begin() + s * entries_per_slot;
        slots[s].local_iov.assign(lb, lb + entries_per_slot);
        slots[s].remote_iov.assign(rb, rb + entries_per_slot);
    }

    int issued = 0;
    int completed = 0;

    for (int s = 0; s < depth; s++) {
        if (terminate_ptr && terminate_ptr->load()) [[unlikely]] {
            cleanupSlots(agent, backend_engine, slots, terminate_ptr);
            return -1;
        }
        nixl_status_t rc =
            prepareSlot(agent, backend_engine, op, target, params, thread_stats, slots[s]);
        if (rc != NIXL_SUCCESS) [[unlikely]] {
            std::cerr << "prepareSlot failed for slot " << s << ": "
                      << nixlEnumStrings::statusStr(rc) << std::endl;
            cleanupSlots(agent, backend_engine, slots, terminate_ptr);
            return -1;
        }
        rc = postSlot(agent, thread_stats, slots[s]);
        if (rc != NIXL_SUCCESS) [[unlikely]] {
            std::cerr << "postSlot failed for slot " << s << ": " << nixlEnumStrings::statusStr(rc)
                      << std::endl;
            cleanupSlots(agent, backend_engine, slots, terminate_ptr);
            return -1;
        }
        issued++;
    }

    while (completed < num_iter) {
        if (terminate_ptr && terminate_ptr->load()) [[unlikely]] {
            cleanupSlots(agent, backend_engine, slots, terminate_ptr);
            return -1;
        }
        for (int s = 0; s < depth; s++) {
            if (!slots[s].in_flight) {
                continue;
            }

            nixl_status_t rc = agent->getXferStatus(slots[s].req);
            if (rc == NIXL_IN_PROG) {
                continue;
            }

            if (rc != NIXL_SUCCESS) [[unlikely]] {
                std::cerr << "Transfer failed on slot " << s << ": "
                          << nixlEnumStrings::statusStr(rc) << std::endl;
                cleanupSlots(agent, backend_engine, slots, terminate_ptr);
                return -1;
            }

            completed++;
            thread_stats.transfer_duration.add(nixlTime::getUs() - slots[s].post_ts);
            slots[s].in_flight = false;

            if (issued >= num_iter) {
                continue;
            }

            if (terminate_ptr && terminate_ptr->load()) [[unlikely]] {
                cleanupSlots(agent, backend_engine, slots, terminate_ptr);
                return -1;
            }

            if (recreate) {
                rc = recycleSlot(agent, backend_engine, slots[s]);
                if (rc != NIXL_SUCCESS) [[unlikely]] {
                    std::cerr << "recycleSlot failed for slot " << s << ": "
                              << nixlEnumStrings::statusStr(rc) << std::endl;
                    cleanupSlots(agent, backend_engine, slots, terminate_ptr);
                    return -1;
                }
                rc = prepareSlot(agent, backend_engine, op, target, params, thread_stats, slots[s]);
                if (rc != NIXL_SUCCESS) [[unlikely]] {
                    std::cerr << "prepareSlot failed on resubmit for slot " << s << ": "
                              << nixlEnumStrings::statusStr(rc) << std::endl;
                    cleanupSlots(agent, backend_engine, slots, terminate_ptr);
                    return -1;
                }
            }

            rc = postSlot(agent, thread_stats, slots[s]);
            if (rc != NIXL_SUCCESS) [[unlikely]] {
                std::cerr << "postSlot failed on resubmit for slot " << s << ": "
                          << nixlEnumStrings::statusStr(rc) << std::endl;
                cleanupSlots(agent, backend_engine, slots, terminate_ptr);
                return -1;
            }
            issued++;
        }
    }

    cleanupSlots(agent, backend_engine, slots, terminate_ptr);
    return 0;
}

static int
execTransfer(
    nixlAgent *agent,
    nixlBackendH *backend_engine,
    const std::vector<std::vector<xferBenchIOV>> &local_iovs,
    const std::vector<std::vector<xferBenchIOV>> &remote_iovs,
    const nixl_xfer_op_t op,
    const int num_iter,
    const int num_threads,
    const int descriptor_depth,
    xferBenchStats &stats,
    std::atomic<int> *terminate_ptr = nullptr,
    bool duration_mode = false,
    const std::vector<std::unique_ptr<nixlbench::MemosWorkerContext>> *contexts = nullptr) {
    if (xferBenchConfig::backend == XFERBENCH_BACKEND_DOCA_MEMOS &&
        (num_threads <= 0 || local_iovs.size() != static_cast<size_t>(num_threads) ||
         remote_iovs.size() != static_cast<size_t>(num_threads))) {
        std::cerr << "MEMOS per-worker descriptor lists do not match the requested worker count"
                  << std::endl;
        return -1;
    }
    const bool per_thread = contexts && !contexts->empty();
    if (per_thread && contexts->size() != static_cast<size_t>(num_threads)) {
        return -1;
    }
    std::vector<nixl_opt_args_t> context_options(per_thread ? num_threads : 0);
    for (int tid = 0; per_thread && tid < num_threads; ++tid) {
        context_options[tid].backends.push_back((*contexts)[tid]->backend());
    }
    int ret = 0;
    stats.clear();
    DurationControl duration;
    duration.warmup_us = static_cast<uint64_t>(xferBenchConfig::warmup_seconds) * 1000000;
    duration.duration_us = static_cast<uint64_t>(xferBenchConfig::duration_seconds) * 1000000;

    xferBenchTimer total_timer;
#pragma omp parallel num_threads(num_threads)
    {
        xferBenchStats thread_stats;
        const int tid = omp_get_thread_num();
        const bool team_matches = xferBenchConfig::backend != XFERBENCH_BACKEND_DOCA_MEMOS ||
            omp_get_num_threads() == num_threads;
        if (!team_matches && tid == 0) {
            std::cerr << "MEMOS did not obtain the requested worker count" << std::endl;
        }
        const auto &local_iov = local_iovs[tid];
        const auto &remote_iov = remote_iovs[tid];

        // Setup transfer parameters
        nixl_opt_args_t shared_params;
        auto &params = per_thread ? context_options[tid] : shared_params;
        auto *worker_agent = per_thread ? (*contexts)[tid]->agent() : agent;
        auto *worker_backend = per_thread ? (*contexts)[tid]->backend() : backend_engine;
        std::string target;
        bool setup_ready = true;
        try {
            if (duration_mode) {
                thread_stats.post_duration.preallocate(xferBenchConfig::duration_latency_samples);
                thread_stats.transfer_duration.preallocate(
                    xferBenchConfig::duration_latency_samples);
            } else {
                thread_stats.reserve(num_iter);
            }
            target = per_thread ? (*contexts)[tid]->name() :
                                  (xferBenchConfig::isStorageBackend() ? "initiator" : "target");
            if (!xferBenchConfig::isStorageBackend()) {
                params.notif = "0xBEEF";
            }
        }
        catch (const std::exception &error) {
            std::cerr << "MEMOS worker setup failed: " << error.what() << std::endl;
            setup_ready = false;
            duration.preparation_failed.store(true);
        }

        int result = -1;
        if (team_matches && (setup_ready || duration_mode)) {
            if (xferBenchConfig::memos_keys_per_thread != 0) {
                result = execMemosKeyPoolLoop(worker_agent,
                                              worker_backend,
                                              op,
                                              target,
                                              params,
                                              num_iter,
                                              descriptor_depth,
                                              thread_stats,
                                              local_iov,
                                              remote_iov,
                                              terminate_ptr,
                                              duration_mode ? &duration : nullptr,
                                              setup_ready);
            } else {
                result = execTransferLoop(worker_agent,
                                          worker_backend,
                                          op,
                                          target,
                                          params,
                                          num_iter,
                                          descriptor_depth,
                                          thread_stats,
                                          local_iov,
                                          remote_iov,
                                          terminate_ptr);
            }
        }

        // Stop the other threads instead of letting each report the same fault.
        if (result != 0 && terminate_ptr) [[unlikely]] {
            terminate_ptr->store(1);
        }

#pragma omp critical
        {
            if (result != 0) {
                ret = result;
            }
            stats.add(thread_stats);
        }
    }

    const nixlTime::us_t total_duration = total_timer.lap();
    stats.total_duration.add(duration_mode ? duration.duration_us : total_duration);
    if (duration_mode && !nixlbench::validDurationStats(stats.duration, num_threads)) {
        std::cerr << "Duration window/counter/worker accounting is invalid" << std::endl;
        return -1;
    }
    return ret;
}

// Runs per_group_iter iterations of the full region list on every kernel group
static int
execDeviceTransfer(nixlMemViewH local_mvh,
                   nixlMemViewH remote_mvh,
                   const int per_group_iter,
                   const int block_threads,
                   size_t num_regions,
                   size_t region_size,
                   const bool collect_iteration_stats,
                   xferBenchStats &stats,
                   const std::atomic<int> *terminate_ptr = nullptr) {
#ifdef NIXLBENCH_DEVICE_API
    stats.clear();
    if (per_group_iter < 1) {
        std::cerr << "NIXL Device API requires at least one transfer iteration per group"
                  << std::endl;
        return -1;
    }
    if (__builtin_expect(terminate_ptr && terminate_ptr->load(), 0)) {
        return -1;
    }

    const size_t num_groups = static_cast<size_t>(xferBenchConfig::deviceGroupNum());
    const size_t sample_count = static_cast<size_t>(per_group_iter) * num_groups;
    const size_t duration_bytes = sample_count * sizeof(uint64_t);
    uint64_t *device_post_duration_ns = nullptr;
    uint64_t *device_xfer_duration_ns = nullptr;
    auto duration_buffer_guard =
        make_scope_guard([&device_post_duration_ns, &device_xfer_duration_ns] {
            // Stream-ordered like cleanupVramCuda(): cudaFree() would wait for the progress
            // kernel a GPUNETIO backend keeps resident on the device.
            auto free_buffer = [](uint64_t *buffer) {
                if (buffer == nullptr) {
                    return;
                }
                const cudaError_t error = cudaFreeAsync(buffer, 0);
                if (error != cudaSuccess) {
                    std::cerr << "Failed to free Device API duration buffer: "
                              << cudaGetErrorString(error) << std::endl;
                }
            };
            free_buffer(device_post_duration_ns);
            free_buffer(device_xfer_duration_ns);
            const cudaError_t error = cudaStreamSynchronize(0);
            if (error != cudaSuccess) {
                std::cerr << "Failed to free Device API duration buffers: "
                          << cudaGetErrorString(error) << std::endl;
            }
        });
    // Stream-ordered on stream 0, which also runs the kernel: CUDA documents that cudaMalloc can
    // synchronize with the progress kernel a GPUNETIO backend keeps resident.
    CHECK_CUDA_ERROR(cudaMallocAsync(&device_post_duration_ns, duration_bytes, 0),
                     "Failed to allocate Device API post duration buffer");
    CHECK_CUDA_ERROR(cudaMallocAsync(&device_xfer_duration_ns, duration_bytes, 0),
                     "Failed to allocate Device API transfer duration buffer");
    CHECK_CUDA_ERROR(cudaMemsetAsync(device_post_duration_ns, 0xFF, duration_bytes, 0),
                     "Failed to initialize Device API post duration buffer");
    CHECK_CUDA_ERROR(cudaMemsetAsync(device_xfer_duration_ns, 0xFF, duration_bytes, 0),
                     "Failed to initialize Device API transfer duration buffer");
    CHECK_CUDA_ERROR(cudaStreamSynchronize(0),
                     "Failed to synchronize Device API duration buffer initialization");

    nixlbenchDeviceXferParams params;
    params.localMvh = local_mvh;
    params.remoteMvh = remote_mvh;
    params.numRegions = num_regions;
    // prepareGPURemoteView() flattens num_groups lists of num_regions descriptors and appends the
    // counter buffer, so the counter sits right after the last data descriptor.
    params.counterIndex = num_regions * num_groups;
    params.regionSize = region_size;
    params.numIterations = static_cast<uint64_t>(per_group_iter);
    params.channelNum = static_cast<unsigned>(xferBenchConfig::device_channel_num);
    params.postDurationNs = device_post_duration_ns;
    params.xferDurationNs = device_xfer_duration_ns;
    params.read = xferBenchConfig::op_type == XFERBENCH_OP_READ;
    xferBenchTimer total_timer;
    nixl_status_t st = nixlbenchLaunchDevicePut(params, static_cast<unsigned>(block_threads));
    const nixlTime::us_t total_duration = total_timer.lap();
    stats.total_duration.add(total_duration);
    if (__builtin_expect(st != NIXL_SUCCESS, 0)) {
        std::cerr << "nixlbenchLaunchDevicePut failed: " << nixlEnumStrings::statusStr(st)
                  << std::endl;
        return -1;
    }
    if (__builtin_expect(terminate_ptr && terminate_ptr->load(), 0)) {
        return -1;
    }
    if (collect_iteration_stats) {
        std::vector<uint64_t> post_duration_ns(sample_count);
        std::vector<uint64_t> xfer_duration_ns(sample_count);
        CHECK_CUDA_ERROR(cudaMemcpy(post_duration_ns.data(),
                                    device_post_duration_ns,
                                    duration_bytes,
                                    cudaMemcpyDeviceToHost),
                         "Failed to copy Device API post duration samples");
        CHECK_CUDA_ERROR(cudaMemcpy(xfer_duration_ns.data(),
                                    device_xfer_duration_ns,
                                    duration_bytes,
                                    cudaMemcpyDeviceToHost),
                         "Failed to copy Device API transfer duration samples");
        stats.post_duration.reserve(sample_count);
        stats.transfer_duration.reserve(sample_count);
        for (size_t iter = 0; iter < static_cast<size_t>(per_group_iter); ++iter) {
            for (size_t group_id = 0; group_id < num_groups; ++group_id) {
                const size_t sample_idx = iter * num_groups + group_id;
                if (post_duration_ns[sample_idx] == kUnwrittenDeviceDurationNs ||
                    xfer_duration_ns[sample_idx] == kUnwrittenDeviceDurationNs) {
                    std::cerr << "NIXL Device API produced an incomplete duration sample"
                              << std::endl;
                    return -1;
                }
                stats.post_duration.add(static_cast<double>(post_duration_ns[sample_idx]) / 1000.0);
                stats.transfer_duration.add(static_cast<double>(xfer_duration_ns[sample_idx]) /
                                            1000.0);
            }
        }
    }
    return 0;
#else
    (void)local_mvh;
    (void)remote_mvh;
    (void)per_group_iter;
    (void)block_threads;
    (void)num_regions;
    (void)region_size;
    (void)collect_iteration_stats;
    (void)stats;
    (void)terminate_ptr;
    std::cerr << "NIXL Device API support is not enabled in this build" << std::endl;
    return -1;
#endif
}

bool
xferBenchNixlWorker::waitForDeviceCompletionCounter(const xferBenchIOV &counter_iov,
                                                    uint64_t expected_value,
                                                    const char *phase,
                                                    const std::function<void()> &checkLiveness) {
#ifdef NIXLBENCH_DEVICE_API
    if (expected_value == 0) {
        return true;
    }
    const uint64_t channel_num = xferBenchConfig::device_channel_num;
    const uint64_t expected_per_channel = expected_value / channel_num;
    CHECK_CUDA_ERROR(cudaSetDevice(counter_iov.devId), "Failed to set completion counter device");
    std::vector<nixlbenchDeviceCounters> counters(static_cast<size_t>(channel_num));
    while (!signaled()) {
        CHECK_CUDA_ERROR(cudaMemcpy(counters.data(),
                                    reinterpret_cast<const void *>(counter_iov.addr),
                                    deviceCounterBytes(),
                                    cudaMemcpyDeviceToHost),
                         "Failed to read completion counters from VRAM");
        bool all_done = true;
        for (size_t channel = 0; channel < counters.size(); ++channel) {
            const auto &counter = counters[channel];
            if ((counter.error > 0) || (counter.done > expected_per_channel)) {
                std::cerr << "NIXL Device API: " << phase << " failed on channel " << channel
                          << ": done=" << counter.done << " expected=" << expected_per_channel
                          << " error=" << counter.error << std::endl;
                terminate.store(1);
                return false;
            }
            all_done &= counter.done == expected_per_channel;
        }
        if (all_done) {
            return true;
        }
        checkLiveness();
        if (signaled()) {
            std::cerr << "NIXL Device API: " << phase
                      << " wait interrupted by signal/liveness failure" << std::endl;
            return false;
        }
        std::this_thread::yield();
    }
    return false;
#else
    (void)counter_iov;
    (void)expected_value;
    (void)phase;
    (void)checkLiveness;
    std::cerr << "NIXL Device API support is not enabled in this build" << std::endl;
    return false;
#endif
}

static void
resetDeviceCounters(const xferBenchIOV &counter_iov) {
#ifdef NIXLBENCH_DEVICE_API
    CHECK_CUDA_ERROR(cudaSetDevice(counter_iov.devId), "Failed to set completion counter device");
    CHECK_CUDA_ERROR(
        cudaMemset(reinterpret_cast<void *>(counter_iov.addr), 0, deviceCounterBytes()),
        "Failed to reset completion counters in VRAM");
    CHECK_CUDA_ERROR(cudaStreamSynchronize(0), "Failed to synchronize completion counter reset");
#else
    (void)counter_iov;
    std::cerr << "NIXL Device API support is not enabled in this build" << std::endl;
#endif
}

// The table row of a --device_api_mixed run reports the device GET; this line reports the host
// READs that ran next to it.
static void
printMixedHostStats(const std::vector<xferBenchIOV> &host_iov,
                    int num_iter,
                    const xferBenchStats &stats) {
    size_t bytes = 0;
    for (const auto &iov : host_iov) {
        bytes += iov.len;
    }
    bytes *= static_cast<size_t>(num_iter);
    const double duration_us = stats.total_duration.avg();
    const double gb_per_sec =
        duration_us > 0 ? static_cast<double>(bytes) / (duration_us * 1e3) : 0;
    std::cout << std::fixed << std::setprecision(6) << "Host READs next to device GET: " << bytes
              << " B, " << gb_per_sec << " GB/Sec, avg transfer " << std::setprecision(1)
              << stats.transfer_duration.avg() << " us" << std::endl;
}

// Execute queryMem iterations across threads, measuring latency
static int
execQuery(nixlAgent *agent,
          nixlBackendH *backend,
          const std::vector<std::vector<xferBenchIOV>> &remote_iovs,
          const int num_iter,
          const int num_threads,
          xferBenchStats &stats,
          const std::atomic<int> *terminate_ptr = nullptr) {
    int ret = 0;
    stats.clear();

    xferBenchTimer total_timer;
#pragma omp parallel num_threads(num_threads)
    {
        xferBenchStats thread_stats;
        thread_stats.reserve(num_iter);
        xferBenchTimer timer;
        const int tid = omp_get_thread_num();
        const auto &remote_iov = remote_iovs[tid];

        nixl_opt_args_t opt_args;
        opt_args.backends.push_back(backend);

        thread_stats.prepare_duration.add(timer.lap());

        for (int i = 0; i < num_iter; ++i) {
            if (__builtin_expect(terminate_ptr && terminate_ptr->load(), 0)) {
                break;
            }

            nixl_reg_dlist_t desc_list = iovListToNixlRegDlist(remote_iov, getRemoteSegType());

            std::vector<nixl_query_resp_t> resp;
            nixl_status_t rc = agent->queryMem(desc_list, resp, &opt_args);
            // queryMem is synchronous so the full latency lands in
            // transfer_duration; prepare_/post_duration stay zero.
            thread_stats.transfer_duration.add(timer.lap());

            if (__builtin_expect(rc != NIXL_SUCCESS, 0)) {
                std::cerr << "queryMem failed: " << nixlEnumStrings::statusStr(rc) << std::endl;
#pragma omp atomic write
                ret = -1;
                break;
            }
        }

#pragma omp critical
        { stats.add(thread_stats); }
    }

    const nixlTime::us_t total_duration = total_timer.lap();
    stats.total_duration.add(total_duration);
    return ret;
}

std::variant<xferBenchStats, int>
xferBenchNixlWorker::transfer(size_t block_size,
                              const std::vector<std::vector<xferBenchIOV>> &local_iovs,
                              const std::vector<std::vector<xferBenchIOV>> &remote_iovs) {
    if (xferBenchConfig::duration_seconds > 0 && rt->getSize() != 1) {
        std::cerr << "Duration mode currently requires a single process" << std::endl;
        return std::variant<xferBenchStats, int>(-1);
    }
    const auto plan = xferBenchConfig::iterationPlan(block_size);
    const int num_iter = plan.num_iter;
    const int skip = plan.warmup_iter;
    xferBenchStats stats;
    int ret = 0;

    const int workers = xferBenchConfig::workerNum();
    std::cout << "NIXL ownership: mode="
              << (xferBenchConfig::agent_per_thread ? "per-thread" : "shared")
              << " workers=" << workers
              << " agents=" << (xferBenchConfig::agent_per_thread ? workers : 1)
              << " backends=" << (xferBenchConfig::agent_per_thread ? workers : 1) << std::endl;

    // QUERY op_type: benchmark queryMem instead of read/write transfers
    if (xferBenchConfig::op_type == XFERBENCH_OP_QUERY) {
        if (!xferBenchConfig::isStorageBackend()) {
            std::cerr << "QUERY requires a storage backend, got " << xferBenchConfig::backend
                      << std::endl;
            return std::variant<xferBenchStats, int>(-1);
        }

        // Write every remote descriptor once in one slot so queryMem measures hits.
        xferBenchStats prepop_stats;
        std::cout << "Pre-populating with " << block_size << " byte values before QUERY test..."
                  << std::endl;
        ret = execTransfer(agent,
                           backend_engine,
                           local_iovs,
                           remote_iovs,
                           NIXL_WRITE,
                           1,
                           xferBenchConfig::num_threads,
                           1,
                           prepop_stats,
                           &terminate,
                           false,
                           &thread_contexts_);
        if (ret < 0) {
            std::cerr << "Failed to pre-populate for QUERY (block_size=" << block_size << ")"
                      << std::endl;
            return std::variant<xferBenchStats, int>(ret);
        }

        if (skip > 0) {
            ret = execQuery(agent,
                            backend_engine,
                            remote_iovs,
                            skip,
                            xferBenchConfig::num_threads,
                            stats,
                            &terminate);
            if (ret < 0) {
                return std::variant<xferBenchStats, int>(ret);
            }
        }

        synchronize();
        stats.clear();

        ret = execQuery(agent,
                        backend_engine,
                        remote_iovs,
                        num_iter,
                        xferBenchConfig::num_threads,
                        stats,
                        &terminate);
        if (ret < 0) {
            return std::variant<xferBenchStats, int>(ret);
        }

        synchronize();
        return std::variant<xferBenchStats, int>(stats);
    }

    nixl_xfer_op_t xfer_op = XFERBENCH_OP_READ == xferBenchConfig::op_type ? NIXL_READ : NIXL_WRITE;

    if (!rt->checkKeepAlive()) { // also refreshes the lease internally.
        std::cerr << "nixlbench: keepalive failed before transfer — aborting" << std::endl;
        return std::variant<xferBenchStats, int>(-1);
    }

    // For DOCA_MEMOS READ: pre-populate keys by writing them first with the correct block_size.
    // DOCA_MEMOS stores exact key-value pairs; a retrieve fails with IO_FAILED if the stored
    // value length doesn't match the read buffer length. This mirrors fio's approach of
    // running a write job before the read job. Run each descriptor slot once to cover all keys
    // while preserving the measured transfer's request grouping.
    if (xferBenchConfig::backend == XFERBENCH_BACKEND_DOCA_MEMOS &&
        xferBenchConfig::op_type == XFERBENCH_OP_READ) {
        xferBenchStats prepop_stats;
        std::cout << "DOCA_MEMOS: Pre-populating keys with " << block_size
                  << " byte values before READ test..." << std::endl;

        ret = execTransfer(agent,
                           backend_engine,
                           local_iovs,
                           remote_iovs,
                           NIXL_WRITE,
                           xferBenchConfig::memos_keys_per_thread != 0 ?
                               static_cast<int>(xferBenchConfig::memos_keys_per_thread /
                                                xferBenchConfig::max_batch_size) :
                               plan.descriptor_depth,
                           xferBenchConfig::num_threads,
                           plan.descriptor_depth,
                           prepop_stats,
                           &terminate,
                           false,
                           &thread_contexts_);
        if (ret < 0) {
            std::cerr << "DOCA_MEMOS: Failed to pre-populate keys for READ (block_size="
                      << block_size << ")" << std::endl;
            return std::variant<xferBenchStats, int>(ret);
        }
        std::cout << "DOCA_MEMOS: Key pre-population complete" << std::endl;

        // Verify pre-population by retrieving each object
        std::cout << "DOCA_MEMOS: Verifying pre-populated keys..." << std::endl;
        xferBenchStats verify_stats;
        ret = execTransfer(agent,
                           backend_engine,
                           local_iovs,
                           remote_iovs,
                           NIXL_READ,
                           xferBenchConfig::memos_keys_per_thread != 0 ?
                               static_cast<int>(xferBenchConfig::memos_keys_per_thread /
                                                xferBenchConfig::max_batch_size) :
                               plan.descriptor_depth,
                           xferBenchConfig::num_threads,
                           plan.descriptor_depth,
                           verify_stats,
                           &terminate,
                           false,
                           &thread_contexts_);
        if (ret < 0) {
            std::cerr << "DOCA_MEMOS: Verification failed - retrieve operations failed after "
                         "pre-population (block_size="
                      << block_size << ")" << std::endl;
            return std::variant<xferBenchStats, int>(ret);
        }
        std::cout << "DOCA_MEMOS: Verification complete - all keys verified successfully"
                  << std::endl;
    }

    nixlMemViewH local_mvh = nullptr;
    nixlMemViewH remote_mvh = nullptr;
    auto gpu_view_guard = make_scope_guard([this, &local_mvh, &remote_mvh] {
        releaseMemView(remote_mvh);
        releaseMemView(local_mvh);
    });

    // Regions owned by a single execution group. The memory views flatten one IOV list per group
    // in order, so group g owns indices [g * num_regions, (g + 1) * num_regions). With
    // --device_api_mixed, the host READs own the list after the groups' lists.
    size_t num_regions = 0;
    if (xferBenchConfig::use_device_api) {
        const size_t num_groups = static_cast<size_t>(xferBenchConfig::deviceGroupNum());
        const size_t num_lists = num_groups + (xferBenchConfig::device_api_mixed ? 1 : 0);
        if (local_iovs.size() != num_lists || remote_iovs.size() != num_lists) {
            std::cerr << "NIXL Device API requires one local and one remote IOV list per group "
                      << (xferBenchConfig::device_api_mixed ? "plus one for the host READs " : "")
                      << "(" << num_lists << "): local=" << local_iovs.size()
                      << ", remote=" << remote_iovs.size() << std::endl;
            return std::variant<xferBenchStats, int>(-1);
        }
        const size_t local_regions = local_iovs.front().size();
        const size_t remote_regions = remote_iovs.front().size();
        if (__builtin_expect(local_regions != remote_regions, 0)) {
            std::cerr << "NIXL Device API requires equal local/remote region counts: "
                      << "local=" << local_regions << ", remote=" << remote_regions << std::endl;
            return std::variant<xferBenchStats, int>(-1);
        }
        num_regions = remote_regions;
        local_mvh = prepareGPULocalView(std::span(local_iovs).first(num_groups));
        remote_mvh = prepareGPURemoteView(std::span(remote_iovs).first(num_groups));
    }

    // Runs the device kernel. With --device_api_mixed, host READs of the last list run on a CPU
    // thread at the same time, through the same backend, and notify the target.
    auto exec_device = [&](int iterations, bool measured) {
        const bool collect_iteration_stats = measured && isMasterRank();
        if (!xferBenchConfig::device_api_mixed) {
            return execDeviceTransfer(local_mvh,
                                      remote_mvh,
                                      iterations,
                                      xferBenchConfig::block_threads,
                                      num_regions,
                                      block_size,
                                      collect_iteration_stats,
                                      stats,
                                      &terminate);
        }
        const std::vector<std::vector<xferBenchIOV>> host_local{local_iovs.back()};
        const std::vector<std::vector<xferBenchIOV>> host_remote{remote_iovs.back()};
        xferBenchStats host_stats;
        int host_ret = 0;
        std::jthread host_thread([&] {
            host_ret = execTransfer(agent,
                                    backend_engine,
                                    host_local,
                                    host_remote,
                                    xfer_op,
                                    iterations,
                                    1,
                                    plan.descriptor_depth,
                                    host_stats,
                                    &terminate);
        });
        const int device_ret = execDeviceTransfer(local_mvh,
                                                  remote_mvh,
                                                  iterations,
                                                  xferBenchConfig::block_threads,
                                                  num_regions,
                                                  block_size,
                                                  collect_iteration_stats,
                                                  stats,
                                                  &terminate);
        if (device_ret < 0) {
            terminate.store(1); // Stop the host READs too.
        }
        host_thread.join();
        if (device_ret < 0) {
            return device_ret;
        }
        if (host_ret < 0) {
            std::cerr << "Host READs next to device GET failed" << std::endl;
            return host_ret;
        }
        if (collect_iteration_stats) {
            printMixedHostStats(host_local.front(), iterations, host_stats);
        }
        return 0;
    };

    if (xferBenchConfig::duration_seconds > 0) {
        // Prepopulation/verification above remain complete iteration-based passes.
        // Timed warmup and measurement share the same prepared pipeline below.
        synchronize();
        ret = execTransfer(agent,
                           backend_engine,
                           local_iovs,
                           remote_iovs,
                           xfer_op,
                           num_iter,
                           xferBenchConfig::num_threads,
                           plan.descriptor_depth,
                           stats,
                           &terminate,
                           true,
                           &thread_contexts_);
        synchronize();
        return ret < 0 ? std::variant<xferBenchStats, int>(ret) :
                         std::variant<xferBenchStats, int>(stats);
    }
    if (skip > 0) {
        if (xferBenchConfig::use_device_api) {
            ret = exec_device(skip, false);
        } else {
            ret = execTransfer(agent,
                               backend_engine,
                               local_iovs,
                               remote_iovs,
                               xfer_op,
                               skip,
                               xferBenchConfig::num_threads,
                               plan.descriptor_depth,
                               stats,
                               &terminate,
                               false,
                               &thread_contexts_);
        }
        if (ret < 0) {
            return std::variant<xferBenchStats, int>(ret);
        }
    }

    // Synchronize to ensure all processes have completed the warmup (iter and polling)
    synchronize();

    if (xferBenchConfig::use_device_api) {
        ret = exec_device(num_iter, true);
    } else {
        ret = execTransfer(agent,
                           backend_engine,
                           local_iovs,
                           remote_iovs,
                           xfer_op,
                           num_iter,
                           xferBenchConfig::num_threads,
                           plan.descriptor_depth,
                           stats,
                           &terminate,
                           false,
                           &thread_contexts_);
    }
    if (ret < 0) {
        return std::variant<xferBenchStats, int>(ret);
    }

    synchronize();
    return std::variant<xferBenchStats, int>(stats);
}

void
xferBenchNixlWorker::poll(size_t block_size) {
    nixl_notifs_t notifs;
    nixl_status_t status;
    const auto plan = xferBenchConfig::iterationPlan(block_size);
    // With --device_api_mixed, only the host READs notify, and they run one execution group's
    // share of the iterations.
    const uint64_t workers = xferBenchConfig::device_api_mixed ? 1 : xferBenchConfig::workerNum();
    const uint64_t warmup_iter = static_cast<uint64_t>(plan.warmup_iter) * workers;
    const uint64_t total_iter = (static_cast<uint64_t>(plan.warmup_iter) + plan.num_iter) * workers;

    // Periodically check if all peers are still alive via etcd lease keys.
    // Fires at most once every liveness_check_interval to avoid
    // saturating etcd with get() calls during tight polling loops.
    using namespace std::chrono_literals;
    constexpr auto liveness_check_interval = 5s;
    auto last_liveness_check = std::chrono::steady_clock::time_point::min(); // never done before.
    auto checkLiveness = [&]() {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_liveness_check >= liveness_check_interval) {
            last_liveness_check = now;
            if (rt && !rt->areAllPeersAlive()) {
                std::cerr << "nixlbench: peer liveness check failed — aborting poll" << std::endl;
                terminate.store(1);
            }
        }
    };

    const bool device_get =
        xferBenchConfig::use_device_api && xferBenchConfig::op_type == XFERBENCH_OP_READ;
    if (device_get && !xferBenchConfig::device_api_mixed) {
        // Device GET is one-sided: meet the initiator's warmup and transfer barriers.
        synchronize();
        synchronize();
        return;
    }

    // Device GET does not signal the counter; mixed runs wait for the host READ notifications.
    const bool use_device_completion_counter =
        xferBenchConfig::use_device_api && !device_get && completion_counter_iov.has_value();
    if (use_device_completion_counter) {
        const xferBenchIOV &counter_iov = completion_counter_iov.value();
        if (!waitForDeviceCompletionCounter(counter_iov, warmup_iter, "warmup", checkLiveness)) {
            return;
        }
        synchronize();
        if (!waitForDeviceCompletionCounter(counter_iov, total_iter, "transfer", checkLiveness)) {
            return;
        }
        synchronize();
        resetDeviceCounters(counter_iov);
        return;
    }

    /* Ensure warmup is done*/
    do {
        status = agent->getNotifs(notifs);
        checkLiveness();
    } while (!signaled() && status == NIXL_SUCCESS && warmup_iter != notifs["initiator"].size());
    synchronize();

    /* Polling for actual iterations*/
    do {
        status = agent->getNotifs(notifs);
        checkLiveness();
    } while (!signaled() && status == NIXL_SUCCESS && total_iter != notifs["initiator"].size());
    synchronize();
}

int
xferBenchNixlWorker::synchronizeStart() {
    if (IS_PAIRWISE_AND_SG()) {
        std::cout << "Waiting for all processes to start... (expecting " << rt->getSize()
                  << " total: " << xferBenchConfig::num_initiator_dev << " initiators and "
                  << xferBenchConfig::num_target_dev << " targets)" << std::endl;
    } else {
        std::cout << "Waiting for all processes to start... (expecting " << rt->getSize()
                  << " total)" << std::endl;
    }

    if (rt) {
        int ret = rt->barrier("start_barrier");
        if (ret != 0) {
            std::cerr << "Failed to synchronize at start barrier" << std::endl;
            return -1;
        }
        std::cout << "All processes are ready to proceed" << std::endl;
        return 0;
    }
    return -1;
}

nixlMemViewH
xferBenchNixlWorker::prepareGPULocalView(
    std::span<const std::vector<xferBenchIOV>> local_iov_lists) {
    nixl_xfer_dlist_t local_list(VRAM_SEG);
    for (const auto &local_iov_list : local_iov_lists) {
        for (const auto &iov : local_iov_list) {
            const nixlBasicDesc localDesc{iov.addr, iov.len, static_cast<uint64_t>(iov.devId)};
            local_list.addDesc(localDesc);
        }
    }
    nixlMemViewH local_mvh = nullptr;
    CHECK_NIXL_ERROR(agent->prepMemView(local_list, local_mvh), "prepMemView on local view failed");
    return local_mvh;
}

nixlMemViewH
xferBenchNixlWorker::prepareGPURemoteView(
    std::span<const std::vector<xferBenchIOV>> remote_iov_lists) {
    if (remote_agent_name.empty()) {
        std::cerr << "NIXL Device API: remote_agent_name is empty; "
                  << "exchangeMetadata must be called before prepareGPURemoteView" << std::endl;
        std::exit(EXIT_FAILURE);
    }
    nixl_remote_dlist_t remote_list(VRAM_SEG);
    for (const auto &remote_iov_list : remote_iov_lists) {
        for (const auto &iov : remote_iov_list) {
            const nixlRemoteDesc remoteDesc{
                iov.addr, iov.len, static_cast<uint64_t>(iov.devId), remote_agent_name};
            remote_list.addDesc(remoteDesc);
        }
    }
    const nixlRemoteDesc remoteDesc{completion_counter_iov.value().addr,
                                    completion_counter_iov.value().len,
                                    static_cast<uint64_t>(completion_counter_iov.value().devId),
                                    remote_agent_name};
    remote_list.addDesc(remoteDesc);
    nixlMemViewH remote_mvh = nullptr;
    CHECK_NIXL_ERROR(agent->prepMemView(remote_list, remote_mvh),
                     "prepMemView on remote view failed");
    return remote_mvh;
}

void
xferBenchNixlWorker::releaseMemView(nixlMemViewH &mvh) {
    if (mvh != nullptr) {
        agent->releaseMemView(mvh);
        mvh = nullptr;
    }
}
