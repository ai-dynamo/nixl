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

#ifndef NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_UTILS_H
#define NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_UTILS_H

#include "config.h"
#include <chrono>
#include <cstdint>
#include <functional>
#include <iostream>
#include <string>
#include <string_view>
#include <variant>
#include <vector>
#include <optional>
#include <nixl_types.h>
#include <toml++/toml.hpp>
#include <utils/common/nixl_time.h>
#include "runtime/runtime.h"

#if HAVE_CUDA
#include <cuda.h>
#include <cuda_runtime.h>

#define CHECK_CUDA_ERROR(result, message)                                       \
    do {                                                                        \
        const auto _r = (result);                                               \
        if (_r != cudaSuccess) {                                                \
            std::cerr << "CUDA: " << message << " (Error code: " << _r << " - " \
                      << cudaGetErrorString(_r) << ")" << std::endl;            \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

#define CHECK_CUDA_DRIVER_ERROR(result, message)                                       \
    do {                                                                               \
        const auto _r = (result);                                                      \
        if (_r != CUDA_SUCCESS) {                                                      \
            const char *error_str;                                                     \
            cuGetErrorString(_r, &error_str);                                          \
            std::cerr << "CUDA Driver: " << message << " (Error code: " << _r << " - " \
                      << error_str << ")" << std::endl;                                \
            exit(EXIT_FAILURE);                                                        \
        }                                                                              \
    } while (0)

#elif HAVE_ROCM
#include <hip/hip_runtime.h>

#define CHECK_HIP_ERROR(result, message)                                       \
    do {                                                                       \
        const auto _r = (result);                                              \
        if (_r != hipSuccess) {                                                \
            std::cerr << "HIP: " << message << " (Error code: " << _r << " - " \
                      << hipGetErrorString(_r) << ")" << std::endl;            \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

#endif

// TODO: This is true for CX-7, need support for other CX cards and NVLink
#define MAXBW 50.0 // 400 Gbps or 50 GB/sec
#define LARGE_BLOCK_SIZE (1LL * (1 << 20))
#define HUGEPAGE_SIZE (2 * 1024 * 1024)
#define ROUND_UP(value, granularity) \
    ((((value) + (granularity) - 1) / (granularity)) * (granularity))

#define XFERBENCH_INITIATOR_BUFFER_ELEMENT 0xbb
#define XFERBENCH_TARGET_BUFFER_ELEMENT 0xaa

// CUDA warp size, to derive Device API group number from block_threads
#define XFERBENCH_DEVICE_WARP_SIZE 32

// Device API execution modes
#define XFERBENCH_DEVICE_MODE_DIRECT "direct"
#define XFERBENCH_DEVICE_MODE_PROXY "proxy"

// Runtime types
#define XFERBENCH_RT_ETCD "ETCD"
#define XFERBENCH_RT_ASIO "ASIO"

// Backend types
#define XFERBENCH_BACKEND_UCX "UCX"
#define XFERBENCH_BACKEND_LIBFABRIC "LIBFABRIC"
#define XFERBENCH_BACKEND_GDS "GDS"
#define XFERBENCH_BACKEND_GDS_MT "GDS_MT"
#define XFERBENCH_BACKEND_AIS "AIS"
#define XFERBENCH_BACKEND_POSIX "POSIX"
#define XFERBENCH_BACKEND_GPUNETIO "GPUNETIO"
#define XFERBENCH_BACKEND_MOONCAKE "MOONCAKE"
#define XFERBENCH_BACKEND_HF3FS "HF3FS"
#define XFERBENCH_BACKEND_OBJ "OBJ"
#define XFERBENCH_BACKEND_REDIS "REDIS"
#define XFERBENCH_BACKEND_WQS "WQS"
#define XFERBENCH_BACKEND_GUSLI "GUSLI"
#define XFERBENCH_BACKEND_UCCL "UCCL"
#define XFERBENCH_BACKEND_AZURE_BLOB "AZURE_BLOB"
#define XFERBENCH_BACKEND_INFINIA "INFINIA"
#define XFERBENCH_BACKEND_DOCA_MEMOS "DOCA_MEMOS"
#define XFERBENCH_BACKEND_DAOS "DAOS"
#define XFERBENCH_BACKEND_TCPXO "TCPXO"

// POSIX API types
#define XFERBENCH_POSIX_API_AIO "AIO"
#define XFERBENCH_POSIX_API_URING "URING"
#define XFERBENCH_POSIX_API_POSIXAIO "POSIXAIO"

// OBJ S3 scheme types
#define XFERBENCH_OBJ_SCHEME_HTTP "http"
#define XFERBENCH_OBJ_SCHEME_HTTPS "https"

// OBJ S3 region types
#define XFERBENCH_OBJ_REGION_EU_CENTRAL_1 "eu-central-1"

// OBJ S3 bucket names
#define XFERBENCH_OBJ_BUCKET_NAME_DEFAULT ""

// OBJ S3 required checksum types
#define XFERBENCH_OBJ_REQ_CHECKSUM_SUPPORTED "supported"
#define XFERBENCH_OBJ_REQ_CHECKSUM_REQUIRED "required"

// Scheme types for transfer patterns
#define XFERBENCH_SCHEME_PAIRWISE "pairwise"
#define XFERBENCH_SCHEME_ONE_TO_MANY "onetomany"
#define XFERBENCH_SCHEME_MANY_TO_ONE "manytoone"
#define XFERBENCH_SCHEME_TP "tp"

// Operation types
#define XFERBENCH_OP_READ "READ"
#define XFERBENCH_OP_WRITE "WRITE"
#define XFERBENCH_OP_QUERY "QUERY"

// Mode types
#define XFERBENCH_MODE_SG "SG"
#define XFERBENCH_MODE_MG "MG"

// Segment types
#define XFERBENCH_SEG_TYPE_DRAM "DRAM"
#define XFERBENCH_SEG_TYPE_VRAM "VRAM"
#define XFERBENCH_SEG_TYPE_BLK "BLK"

// Worker types
#define XFERBENCH_WORKER_NIXL "nixl"
#define XFERBENCH_WORKER_NVSHMEM "nvshmem"

// Randomization location modes
#define XFERBENCH_RANDOMIZE_LOCATION_MODE_NONE "none"
#define XFERBENCH_RANDOMIZE_LOCATION_MODE_BLOCK_ALIGNED "blockaligned"
#define XFERBENCH_RANDOMIZE_LOCATION_MODE_BYTE_ALIGNED "bytealigned"

#define IS_PAIRWISE_AND_SG()                                 \
    (XFERBENCH_SCHEME_PAIRWISE == xferBenchConfig::scheme && \
     XFERBENCH_MODE_SG == xferBenchConfig::mode)
#define IS_PAIRWISE_AND_MG()                                 \
    (XFERBENCH_SCHEME_PAIRWISE == xferBenchConfig::scheme && \
     XFERBENCH_MODE_MG == xferBenchConfig::mode)
#define IS_MANY_TO_ONE_AND_MG()                                 \
    (XFERBENCH_SCHEME_MANY_TO_ONE == xferBenchConfig::scheme && \
     XFERBENCH_MODE_MG == xferBenchConfig::mode)

struct xferBenchIterationPlan {
    int warmup_iter;
    int num_iter;
    int descriptor_depth;
};

class xferBenchConfig {
public:
    static std::string runtime_type;
    static std::string worker_type;
    static std::string backend;
    static std::string initiator_seg_type;
    static std::string target_seg_type;
    static std::string scheme;
    static std::string mode;
    static std::string op_type;
    static bool check_consistency;
    static size_t total_buffer_size;
    static bool recreate_xfer;
    static int num_initiator_dev;
    static int num_target_dev;
    static size_t start_block_size;
    static size_t max_block_size;
    static size_t start_batch_size;
    static size_t max_batch_size;
    static int batch_repeat;
    static int num_iter;
    static int large_blk_iter_ftr;
    static int warmup_iter;
    static int num_threads;
    static bool enable_pt;
    static size_t progress_threads;
    static std::string device_list;
    static std::string etcd_endpoints;
    static int etcd_barrier_poll_ms;
    static int etcd_msg_poll_ms;
    static std::string asio_address; // IPv4
    static uint16_t asio_port;
    static uint32_t asio_recv_timeout_s; // Seconds
    static std::string randomize_location_mode;
    static uint64_t randomize_location_mode_seed;
    static std::string benchmark_group;
    static std::string results_dir;
    static std::string filepath;
    static std::string filenames;
    static bool enable_vmm;
    static bool vmm_gdr_capable;
    static int use_localized;
    static bool use_hugepages;
    static int num_files;
    static std::string posix_api_type;
    static int posix_ios_pool_size;
    static int posix_kernel_queue_size;
    static bool storage_enable_direct;
    static bool reregister_mem;
    static bool prepared_xfer;
    static bool skip_desc_merge;
    static int pipeline_depth;
    static size_t memos_keys_per_thread;
    static bool memos_reuse_local;
    static int gds_batch_pool_size;
    static int gds_batch_limit;
    static int gds_mt_num_threads;
    static std::string gpunetio_device_list;
    static std::string gpunetio_oob_list;
    static std::string gpunetio_gid_index;
    static std::string gpunetio_oob_port;
    static int gpunetio_data_qp_count;
    static std::string gpunetio_write_stripe;
    static uint64_t gpunetio_write_stripe_min_bytes;
    static long page_size;
    static std::string obj_access_key;
    static std::string obj_secret_key;
    static std::string obj_session_token;
    static std::string obj_bucket_name;
    static std::string obj_scheme;
    static std::string obj_region;
    static bool obj_use_virtual_addressing;
    static std::string obj_endpoint_override;
    static std::string obj_req_checksum;
    static std::string obj_ca_bundle;
    static size_t obj_crt_min_limit;
    static bool obj_accelerated_enable;
    static std::string obj_accelerated_type;
    static std::string wqs_unix_path;
    static uint64_t wqs_staging_pool_bytes;
    static uint64_t wqs_max_inflight;
    static uint64_t wqs_max_batch_entries;
    static uint64_t wqs_payload_bytes;
    static std::string wqs_key_prefix;
    static std::string azure_blob_account_url;
    static std::string azure_blob_container_name;
    static std::string azure_blob_connection_string;
    static std::string daos_pool;
    static std::string daos_container;
    static std::string daos_system;
    static std::string daos_mount_path;
    static std::string daos_object_class;
    static std::string daos_object_class_hint;
    static std::string daos_progress_cpu_affinity;
    static uint64_t daos_chunk_size;
    static uint64_t daos_oclass_id;
    static uint64_t daos_num_event_queues;
    static uint64_t daos_max_inflight_per_queue;
    static uint64_t daos_submission_batch_size;
    static uint64_t daos_completion_batch_size;
    static int hf3fs_iopool_size;
    static std::string gusli_client_name;
    static int gusli_max_simultaneous_requests;
    static std::string gusli_config_file;
    static std::string gusli_device_byte_offsets;
    static std::string gusli_device_security;
    static bool gusli_try_use_uring;
    // Opaque plugin parameters are populated only by the raw CLI path.
    static std::optional<nixl_b_params_t> plugin_parameters;
    static bool use_device_api;
    static int block_threads;
    static int device_channel_num;
    static std::string device_mode;
    static uint32_t device_proxy_threads;
    static bool device_api_mixed;

    /* Number of independent groups Device API kernel runs with. */
    static int
    deviceGroupNum();

    /* Parallel workers split iterations across both CPU and Device API. */
    static int
    workerNum();
    static std::string doca_memos_device_name;
    static int doca_memos_num_tasks;
    static std::string doca_memos_nguid;

    /* Per-worker iterations and descriptor slots needed by either execution phase. */
    static xferBenchIterationPlan
    iterationPlan(size_t block_size);
    // Cached set of memory segment types reported by the selected backend.
    // Populated pre-instantiation in loadParams via getPluginParams, then refreshed
    // post-instantiation by the worker via getBackendParams (so LIBFABRIC's runtime-added
    // VRAM_SEG is picked up). The storage/object/block predicates derive from this list.
    static nixl_mem_list_t backend_mems;

    static int
    parseConfig(int argc, char *argv[]);
    static void
    printConfig();
    static void
    printOption(const std::string &desc, const std::string &value);
    static void
    printSeparator(const char sep = '-');
    static std::vector<std::string>
    parseDeviceList();
    // Storage taxonomy predicates. All three derive from backend_mems and are safe to
    // call before the backend is instantiated (using plugin-reported mems) and after
    // (using engine-reported mems). They return false when backend_mems is empty,
    // which covers the nvshmem worker case.
    static bool
    isStorageBackend();
    static bool
    isObjStorageBackend();
    static bool
    isBlkStorageBackend();

protected:
    static int
    loadParams(void);
};

// Shared GUSLI device config used by utils and nixl_worker
struct GusliDeviceConfig {
    int device_id;
    char device_type; // 'F' for file, 'K' for kernel device, 'N' for networked server
    std::string device_path;
    std::string security_flags;
    size_t dev_offset;
};

// Parser for GUSLI device list: "id:type:path,id:type:path,..." and byte-based device offset list
// security_list: comma-separated security flags; num_devices: expected device count (validation)
std::vector<GusliDeviceConfig>
parseGusliDeviceList(const std::string &device_list,
                     const std::string &security_list,
                     const std::string &dev_offset_list,
                     int num_devices);

// Timer class for measuring durations at high resolution
class xferBenchTimer {
public:
    xferBenchTimer();

    // Return the elapsed time in microseconds
    nixlTime::us_t
    lap();

private:
    nixlTime::us_t start_;
};

// Stats class for measuring arbitrary numeric metrics with multiple samples
class xferMetricStats {
public:
    double
    min() const;
    double
    max() const;
    double
    avg() const;
    double
    p90();
    double
    p95();
    double
    p99();

    void
    add(double value);
    void
    add(const xferMetricStats &other);
    void
    reserve(size_t n);
    void
    clear();

private:
    double
    nearestRank(size_t pct);

    std::vector<double> samples;
};

// Stats class for measuring benchmark metrics
struct xferBenchStats {
    xferMetricStats total_duration;
    xferMetricStats prepare_duration;
    xferMetricStats post_duration;
    xferMetricStats transfer_duration;

    void
    clear();
    void
    add(const xferBenchStats &other);
    void
    reserve(size_t n);
};

// Generic IOV descriptor class independent of NIXL
class xferBenchIOV {
public:
    uintptr_t addr;
    size_t len;
    int devId;
    size_t padded_size;
    unsigned long long handle;
    std::string metaInfo;

    xferBenchIOV(uintptr_t a, size_t l, int d)
        : addr(a),
          len(l),
          devId(d),
          padded_size(len),
          handle(0) {}

    xferBenchIOV(uintptr_t a, size_t l, int d, size_t p, unsigned long long h)
        : addr(a),
          len(l),
          devId(d),
          padded_size(p),
          handle(h) {}

    xferBenchIOV(uintptr_t a, size_t l, int d, std::string m)
        : addr(a),
          len(l),
          devId(d),
          padded_size(len),
          handle(0),
          metaInfo(m) {}
};

class xferBenchUtils {
private:
    static xferBenchRT *rt;
    static std::string dev_to_use;
    static int
    createFile(size_t buffer_size, const std::string &filename);
    static void
    cleanupFile(const int fd, const std::string &filename);
    static bool
    putObjAzure(size_t buffer_size, const std::string &name);
    static bool
    getObjAzure(const std::string &name);
    static bool
    rmObjAzure(const std::string &name);
    static std::string
    buildCommonAzCliBlobParams(const std::string &blob_name);

public:
    static bool
    debugEnabled(); // Whether NIXLBENCH_LOG_LEVEL is DEBUG or TRACE
    static void
    setRT(xferBenchRT *rt);
    static void
    setDevToUse(std::string dev);
    static std::string
    getDevToUse();
    static std::string
    buildAwsCredentials();
    static bool
    putObj(size_t buffer_size, const std::string &name);
    static bool
    putRedis(size_t buffer_size, const std::string &key);
    static bool
    getObj(const std::string &name);
    static bool
    rmObj(const std::string &name);
    static bool
    putObjS3(size_t buffer_size, const std::string &name);
    static bool
    getObjS3(const std::string &name);
    static bool
    rmObjS3(const std::string &name);
    static bool
    putObjDaos(size_t buffer_size, const std::string &name);
    static bool
    getObjDaos(const std::string &name);
    static bool
    rmObjDaos(const std::string &name);

    static bool
    checkConsistency(std::vector<std::vector<xferBenchIOV>> &desc_lists);
    static bool
    validateTransfer(bool is_initiator,
                     std::vector<std::vector<xferBenchIOV>> &local_lists,
                     std::vector<std::vector<xferBenchIOV>> &remote_lists);
    static void
    printStatsHeader();
};

enum class xferBenchStatsFormat { TABLE, JSON_LINES };

class xferBenchStatsWriter {
public:
    struct Sink {
        std::reference_wrapper<std::ostream> out;
        xferBenchStatsFormat format;
    };

    xferBenchStatsWriter(xferBenchRT &rt, std::vector<Sink> sinks);

    // Calculate the metrics and reduce the bandwidth. On a rank that prints rows, write the row to
    // each sink. Return false if the reduction or a sink fails.
    [[nodiscard]] bool
    write(size_t block_size, size_t batch_size, xferBenchStats stats);

private:
    void
    writeTableRow(std::ostream &out,
                  double latency,
                  double bandwidth,
                  std::optional<double> aggregate_bandwidth,
                  xferBenchStats &stats) const;
    void
    writeJsonLine(std::ostream &out,
                  double latency,
                  double bandwidth,
                  std::optional<double> aggregate_bandwidth,
                  xferBenchStats &stats) const;

    xferBenchRT &rt_;
    std::vector<Sink> sinks_;

    struct {
        size_t block_size = 0;
        size_t batch_size = 0;
        size_t repeat = 0;
    } last_row_;
};

#endif
