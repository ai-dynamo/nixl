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

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <sstream>
#include <sys/time.h>
#include <unistd.h>
#include <utility>
#include <iomanip>
#include <omp.h>
#include <set>

/* CUDA/HIP are pulled in via utils.h *after* toml++. Including hip/hip_runtime.h
 * here first would load ROCm host_defines.h, which defines an empty __noinline__
 * macro on GCC and breaks toml++ (TOML_HAS_ATTR(__noinline__)). */
#include <fcntl.h>
#include <filesystem>
#include <gflags/gflags.h>
#include <nixl.h>

#include "runtime/etcd/etcd_rt.h"
#include "utils/neuron.h"
#include "utils/utils.h"
#include "utils/memos_key_pool.h"

#if HAVE_NUMA
#include <numa.h>
#endif

namespace {

std::string
shellQuote(const std::string &value) {
    std::string quoted = "'";
    for (char c : value) {
        if (c == '\'') {
            quoted += "'\\''";
        } else {
            quoted += c;
        }
    }
    quoted += "'";
    return quoted;
}

std::string
buildRedisCliPrefix() {
    std::string prefix;
    const char *password = getenv("REDIS_PASSWORD");
    if (password && password[0] != '\0') {
        prefix += "REDISCLI_AUTH=" + shellQuote(password) + " ";
    }

    prefix += "redis-cli";
    const char *host = getenv("REDIS_HOST");
    if (host && host[0] != '\0') {
        prefix += " -h " + shellQuote(host);
    }
    const char *port = getenv("REDIS_PORT");
    if (port && port[0] != '\0') {
        prefix += " -p " + shellQuote(port);
    }
    return prefix;
}

bool
runRedisCli(const std::string &cmd, const std::string &operation) {
    std::cout << operation << std::endl;
    int result = system(cmd.c_str());
    if (result != 0) {
        std::cerr << "Failed to " << operation << " (exit code: " << result << ")" << std::endl;
        return false;
    }
    return true;
}

bool
getRedisBench(size_t buffer_size, const std::string &key, void *buffer) {
    if (buffer_size > 0 && !buffer) {
        std::cerr << "Invalid Redis GET output buffer for key: " << key << std::endl;
        return false;
    }

    const std::string filename = "/tmp/" + key + ".get";
    const std::string cmd =
        buildRedisCliPrefix() + " --raw GET " + shellQuote(key) + " > " + shellQuote(filename);
    if (!runRedisCli(cmd, "Getting Redis key: " + key)) {
        unlink(filename.c_str());
        return false;
    }

    int fd = open(filename.c_str(), O_RDONLY);
    if (fd < 0) {
        std::cerr << "Failed to open Redis GET output: " << filename
                  << " with error: " << strerror(errno) << std::endl;
        unlink(filename.c_str());
        return false;
    }

    ssize_t rc = pread(fd, buffer, buffer_size, 0);
    close(fd);
    unlink(filename.c_str());
    if (rc < 0 || static_cast<size_t>(rc) != buffer_size) {
        std::cerr << "Redis GET size mismatch for key " << key << ": expected " << buffer_size
                  << " bytes, got " << (rc < 0 ? 0 : rc) << " bytes" << std::endl;
        return false;
    }
    return true;
}

} // namespace

// Define command line parameters
#define NB_ARG_STRING(param_name, def_val, help_text) DEFINE_string(param_name, def_val, help_text)
#define NB_ARG_BOOL(param_name, def_val, help_text) DEFINE_bool(param_name, def_val, help_text)
#define NB_ARG_UINT32(param_name, def_val, help_text) DEFINE_uint32(param_name, def_val, help_text)
#define NB_ARG_UINT64(param_name, def_val, help_text) DEFINE_uint64(param_name, def_val, help_text)
#define NB_ARG_INT32(param_name, def_val, help_text) DEFINE_int32(param_name, def_val, help_text)

/**********
 * xferBench Config
 **********/
NB_ARG_STRING(config_file, "", "Config file to load parameters from");

NB_ARG_STRING(
    benchmark_group,
    "default",
    "Name of benchmark group. Use different names to run multiple benchmarks in parallel");
NB_ARG_STRING(runtime_type,
              XFERBENCH_RT_ETCD,
              "Runtime type to use for communication [ETCD, ASIO]");
NB_ARG_STRING(worker_type, XFERBENCH_WORKER_NIXL, "Type of worker [nixl, nvshmem]");
NB_ARG_STRING(backend,
              XFERBENCH_BACKEND_UCX,
              "Name of NIXL backend [UCX, GDS, GDS_MT, AIS, POSIX, GPUNETIO, MOONCAKE, HF3FS, OBJ, "
              "REDIS, WQS, GUSLI, AZURE_BLOB, DOCA_MEMOS, DAOS] (only used with nixl worker)");
NB_ARG_STRING(initiator_seg_type,
              XFERBENCH_SEG_TYPE_DRAM,
              "Type of memory segment for initiator [DRAM, VRAM]. Note: the backend must support "
              "the chosen type. Defaults to DRAM.");
NB_ARG_STRING(target_seg_type,
              XFERBENCH_SEG_TYPE_DRAM,
              "Type of memory segment for target [DRAM, VRAM]. Note: Storage backends determine "
              "remote type automatically.");
NB_ARG_STRING(scheme, XFERBENCH_SCHEME_PAIRWISE, "Scheme: pairwise, manytoone, onetomany, tp");
NB_ARG_STRING(mode, XFERBENCH_MODE_SG, "MODE: SG (Single GPU per proc), MG (Multi GPU per proc)");
NB_ARG_STRING(op_type, XFERBENCH_OP_WRITE, "Op type: READ, WRITE, QUERY");
NB_ARG_BOOL(check_consistency, false, "Enable Consistency Check");
NB_ARG_UINT64(total_buffer_size,
              8LL * 1024 * (1 << 20),
              "Total buffer size across device for each process");
NB_ARG_UINT64(start_block_size, 4 * (1 << 10), "Max size of block");
NB_ARG_UINT64(max_block_size, 64 * (1 << 20), "Max size of block");
NB_ARG_UINT64(start_batch_size, 1, "Starting size of batch");
NB_ARG_UINT64(max_batch_size, 1, "Max size of batch");
NB_ARG_INT32(batch_repeat, 1, "Repeat each batch size this many times");
NB_ARG_INT32(num_iter, 1000, "Max iterations");
NB_ARG_BOOL(recreate_xfer,
            false,
            "Recreate xfer each iteration (default: false for all backends, true for GUSLI)");
NB_ARG_BOOL(reregister_mem, false, "Register and deregister memory on every iteration");
NB_ARG_BOOL(prepared_xfer,
            false,
            "Use prepared transfer API (prepare+make), incompatible with reregister_mem");
NB_ARG_BOOL(skip_desc_merge,
            false,
            "Do not merge contiguous descriptors of a prepared transfer (needs prepared_xfer)");
NB_ARG_INT32(pipeline_depth, 1, "Number of transfer requests in flight simultaneously");
NB_ARG_INT32(large_blk_iter_ftr,
             16,
             "factor to reduce test iteration when testing large block size(>1MB)");
NB_ARG_INT32(warmup_iter, 100, "Number of warmup iterations before timing");
NB_ARG_INT32(warmup_seconds, 0, "Continuous timed warmup before duration measurement");
NB_ARG_INT32(duration_seconds, 0, "Steady-state measurement seconds; 0 retains iteration mode");
NB_ARG_INT32(duration_latency_samples,
             65536,
             "Maximum post/transfer latency samples per worker in duration mode");
NB_ARG_INT32(num_threads,
             1,
             "Number of threads used by benchmark."
             " Num_iter must be greater or equal than num_threads and equally divisible by"
             " num_threads.");
NB_ARG_INT32(num_initiator_dev, 1, "Number of device in initiator process");
NB_ARG_INT32(num_target_dev, 1, "Number of device in target process");
NB_ARG_BOOL(enable_pt, false, "Enable Progress Thread (only used with nixl worker)");
NB_ARG_UINT64(progress_threads, 0, "Number of progress threads");
NB_ARG_BOOL(enable_vmm, false, "Enable VMM memory allocation for VRAM buffers");
NB_ARG_BOOL(vmm_gdr_capable, true, "Set gpuDirectRDMACapable for non-localized VMM allocations");
NB_ARG_INT32(use_localized,
             -1,
             "VMM locality domain: -1 disables programmatic localization, while 0 or 1 selects "
             "one locality domain (requires enable_vmm)");
NB_ARG_BOOL(use_hugepages, false, "Allocate data buffers using hugepages (2MB pages)");
NB_ARG_INT32(numa_node, -1, "Bind host memory to this NUMA node (default: -1, unbound)");
NB_ARG_INT32(numa_cpu_node,
             -1,
             "Bind CPUs to this NUMA node (default: -1, same as --numa_node; unbound if that "
             "node has no CPUs)");

// Storage backend (GDS, GDS_MT, AIS, POSIX, HF3FS, OBJ, DAOS) options
NB_ARG_STRING(filepath, "", "Directory where storage backends create their benchmark files");
NB_ARG_STRING(filenames, "", "Comma-separated filenames for storage operations");
NB_ARG_INT32(num_files, 1, "Number of files used by benchmark");
NB_ARG_BOOL(storage_enable_direct, false, "Enable direct I/O for storage operations");

// GDS options - only used when backend is GDS
NB_ARG_INT32(gds_batch_pool_size,
             32,
             "Batch pool size for GDS operations (only used with GDS backend)");
NB_ARG_INT32(gds_batch_limit, 128, "Batch limit for GDS operations (only used with GDS backend)");
NB_ARG_INT32(gds_mt_num_threads,
             1,
             "Number of Taskflow worker threads for GDS_MT and AIS backends");

// TODO: We should take rank wise device list as input to extend support
// <rank>:<device_list>, ...
// For example- 0:mlx5_0,mlx5_1,mlx5_2,1:mlx5_3,mlx5_4, ...
NB_ARG_STRING(device_list,
              "all",
              "Comma-separated device name to use for communication (only used with nixl worker)");
NB_ARG_STRING(etcd_endpoints,
              "",
              "ETCD server endpoints for communication (optional for storage backends)");
NB_ARG_INT32(etcd_barrier_poll_ms,
             3000,
             "Interval in ms at which the ETCD runtime polls a barrier. A rank leaves a barrier "
             "at its first poll after the last rank arrives, so ranks leave up to one interval "
             "apart. Smaller values (e.g. 10) narrow that spread but increase load on the etcd "
             "server while ranks wait. At most 3000, so a termination signal is seen within 3 s. "
             "The barrier timeout does not depend on it.");
NB_ARG_INT32(etcd_msg_poll_ms,
             3000,
             "Interval in ms at which the ETCD runtime polls for a point-to-point message and "
             "its acknowledgment, which setup exchanges several times. Smaller values shorten "
             "setup but increase load on the etcd server while ranks wait. At most 3000, so a "
             "termination signal is seen within 3 s. The message timeout does not depend on it.");

NB_ARG_STRING(asio_address,
              "127.0.0.1",
              "Address for direct socket communication for 2 instances with ASIO runtime");

// Should be UINT16 but that's not available
NB_ARG_UINT32(asio_port,
              12345,
              "Port for direct socket communication for 2 instances with ASIO runtime");

NB_ARG_STRING(randomize_location_mode,
              "none",
              "Mode to randomize read/write location [none, blockaligned, bytealigned]");

NB_ARG_UINT64(randomize_location_mode_seed,
              0,
              "Seed used for randomization, set this for reproducible randomization");

namespace {
bool
validateAsioPort(const char *flagname, std::uint32_t value) {
    if (value <= 65535) {
        return true;
    }
    std::cerr << "Invalid value for --" << flagname << ": " << value << " (must be <= 65535)"
              << std::endl;
    return false;
}
} // namespace

DEFINE_validator(asio_port, &validateAsioPort);

NB_ARG_UINT32(asio_recv_timeout_s,
              15,
              "Seconds to wait for each message from the other instance with ASIO runtime; "
              "connecting to it has a separate, fixed limit");

namespace {
bool
validateAsioRecvTimeout(const char *flagname, std::uint32_t value) {
    if (value > 0) {
        return true;
    }
    std::cerr << "Invalid value for --" << flagname << ": " << value << " (must be > 0)"
              << std::endl;
    return false;
}
} // namespace

DEFINE_validator(asio_recv_timeout_s, &validateAsioRecvTimeout);

// POSIX options - only used when backend is POSIX
NB_ARG_STRING(
    posix_api_type,
    XFERBENCH_POSIX_API_AIO,
    "API type for POSIX operations [AIO, URING, POSIXAIO] (only used with POSIX backend)");
NB_ARG_INT32(posix_ios_pool_size, 65536, "IO pool size for POSIX operations (default: 65536)");
NB_ARG_INT32(posix_kernel_queue_size, 256, "Kernel queue size for AIO and URING (default: 256)");

// DOCA GPUNetIO options - only used when backend is DOCA GPUNetIO
NB_ARG_STRING(
    gpunetio_device_list,
    "0",
    "Comma-separated GPU CUDA device id to use for communication (only used with nixl worker)");
// DOCA GPUNetIO options - only used when backend is DOCA GPUNetIO
NB_ARG_STRING(
    gpunetio_oob_list,
    "",
    "Comma-separated OOB network interface name for control path (only used with nixl worker)");
NB_ARG_STRING(gpunetio_gid_index,
              "0",
              "RoCE GID table index for GPUNetIO (only used with nixl worker; default: 0)");
NB_ARG_STRING(gpunetio_oob_port,
              "",
              "OOB TCP port for GPUNetIO (only used with nixl worker; default: 6544)");
NB_ARG_INT32(gpunetio_data_qp_count, 1, "GPUNetIO WRITE QPs per peer [1,4]; default: 1");
NB_ARG_STRING(gpunetio_write_stripe, "slots", "GPUNetIO WRITE distribution: slots or bytes");
NB_ARG_UINT64(gpunetio_write_stripe_min_bytes, 4194304, "Minimum WRITE stripe size in bytes");

// OBJ options - only used when backend is OBJ
NB_ARG_STRING(obj_access_key, "", "Access key for S3 backend");
NB_ARG_STRING(obj_secret_key, "", "Secret key for S3 backend");
NB_ARG_STRING(obj_session_token, "", "Session token for S3 backend");
NB_ARG_STRING(obj_bucket_name, XFERBENCH_OBJ_BUCKET_NAME_DEFAULT, "Bucket name for S3 backend");
NB_ARG_STRING(obj_scheme, XFERBENCH_OBJ_SCHEME_HTTP, "HTTP scheme for S3 backend [http, https]");
NB_ARG_STRING(obj_region, XFERBENCH_OBJ_REGION_EU_CENTRAL_1, "Region for S3 backend");
NB_ARG_BOOL(obj_use_virtual_addressing, false, "Use virtual addressing for S3 backend");
NB_ARG_STRING(obj_endpoint_override, "", "Endpoint override for S3 backend");
NB_ARG_STRING(obj_req_checksum,
              XFERBENCH_OBJ_REQ_CHECKSUM_SUPPORTED,
              "Required checksum for S3 backend [supported, required]");
NB_ARG_STRING(obj_ca_bundle, "", "Path to CA bundle for S3 backend");
NB_ARG_UINT64(obj_crt_min_limit,
              0,
              "Minimum object size (bytes) to use S3 CRT client for high-performance transfers. "
              "0 means CRT client is disabled");
NB_ARG_BOOL(obj_accelerated_enable,
            false,
            "Enable S3 Accelerated client for GPU-direct transfers (requires cuobjclient "
            "library)");
NB_ARG_STRING(obj_accelerated_type,
              "",
              "S3 Accelerated client vendor type to use. "
              "Only used when obj_accelerated_enable=true");

NB_ARG_STRING(wqs_unix_path, "/var/run/wds/wqs", "Local wqsd Unix socket path");
NB_ARG_UINT64(wqs_staging_pool_bytes, 1073741824, "WQS staging pool size in bytes");
NB_ARG_UINT64(wqs_max_inflight, 64, "Maximum outstanding WQS transfers");
NB_ARG_UINT64(wqs_max_batch_entries, 64, "Maximum objects per WQS data call");
NB_ARG_UINT64(wqs_payload_bytes, 8192, "WQS request/response metadata limit in bytes");
NB_ARG_STRING(wqs_key_prefix, "", "Prefix prepended to WQS benchmark object keys");

// AZURE BLOB options - only used when backend is AZURE_BLOB
NB_ARG_STRING(azure_blob_account_url, "", "Account URL for Azure Blob backend");
NB_ARG_STRING(azure_blob_container_name, "", "Container name for Azure Blob backend");
NB_ARG_STRING(azure_blob_connection_string,
              "",
              "Connection string for Azure Blob backend (alternative to connect to Azurite for "
              "local testing)");

// DAOS options - data transfers use libdfs directly. The dfuse path is used only by
// NIXLBench to seed READ tests, validate WRITE tests, and remove benchmark objects.
NB_ARG_STRING(daos_pool, "", "DAOS pool label or UUID");
NB_ARG_STRING(daos_container, "", "DAOS POSIX container label or UUID");
NB_ARG_STRING(daos_system, "", "Optional DAOS system name");
NB_ARG_STRING(daos_mount_path, "", "dfuse mount of the DAOS container for benchmark setup");
NB_ARG_STRING(daos_object_class, "", "DAOS object class for newly created files");
NB_ARG_STRING(daos_object_class_hint, "", "DAOS DFS object-class hint");
NB_ARG_STRING(daos_progress_cpu_affinity, "", "Comma-separated DAOS progress-thread CPUs");
NB_ARG_UINT64(daos_chunk_size, 0, "DAOS DFS chunk size for newly created files");
NB_ARG_UINT64(daos_oclass_id, 0, "Numeric DAOS object-class ID");
NB_ARG_UINT64(daos_num_event_queues, 1, "Number of DAOS event queues");
NB_ARG_UINT64(daos_max_inflight_per_queue, 1024, "Maximum in-flight DAOS I/O per event queue");
NB_ARG_UINT64(daos_submission_batch_size, 32, "DAOS submission batch size");
NB_ARG_UINT64(daos_completion_batch_size, 128, "DAOS completion batch size");

// HF3FS options - only used when backend is HF3FS
NB_ARG_INT32(hf3fs_iopool_size, 64, "Size of io memory pool");

// GUSLI options - only used when backend is GUSLI
NB_ARG_STRING(gusli_client_name, "NIXLBench", "Client name for GUSLI backend");
NB_ARG_INT32(gusli_max_simultaneous_requests,
             32,
             "Maximum number of simultaneous requests for GUSLI backend");
NB_ARG_STRING(
    gusli_config_file,
    "",
    "Configuration file content for GUSLI backend (if empty, auto-generated from device_list)");
NB_ARG_STRING(gusli_device_byte_offsets,
              "",
              "Comma-separated list of byte offsets per device for GUSLI operations "
              "If empty or fewer than devices, uses 1MB as default.");
NB_ARG_STRING(gusli_device_security,
              "",
              "Comma-separated list of security flags per device (e.g. 'sec=0x3,sec=0x71'). "
              "If empty or fewer than devices, uses 'sec=0x3' as default. "
              "For GUSLI backend, use device_list in format 'id:type:path' where type is F (file) "
              "or K (kernel device).");
NB_ARG_BOOL(gusli_try_use_uring,
            false,
            "Try to use io_uring engine in GUSLI backend (default: false)");

// UCX GPU Device API options
NB_ARG_BOOL(use_device_api,
            false,
            "Use the NIXL GPU Device API for GPU-kernel-initiated transfers: PUT (WRITE) "
            "with UCX, GET (READ) with GPUNETIO. When enabled, --num_threads is repurposed "
            "as the CUDA kernel block size (num_threads <= 32 -> THREAD level; > 32 -> WARP "
            "level, must be a multiple of 32), and the internal CPU thread count is forced to 1.");
NB_ARG_INT32(device_channel_num,
             1,
             "Number of logical Device API channels, default to 1. "
             "0 means one channel per execution group. "
             "Only used when --use_device_api is enabled.");
NB_ARG_STRING(device_mode,
              XFERBENCH_DEVICE_MODE_DIRECT,
              "Device API execution mode: direct (UCX GPU-initiated) or proxy (CPU proxy). "
              "Only used when --use_device_api is enabled.");
NB_ARG_UINT32(device_proxy_threads,
              0,
              "Number of CPU proxy threads draining the device channels, 0 for one per channel. "
              "Only used with --device_mode=proxy.");
NB_ARG_BOOL(device_api_mixed,
            false,
            "While the device GET kernel runs, also post host READs with notifications through "
            "the same backend, from a CPU thread and on their own buffers. Needs "
            "--use_device_api and backend GPUNETIO.");
// DOCA_MEMOS options - only used when backend is DOCA_MEMOS
NB_ARG_STRING(doca_memos_device_name, "/dev/nvme0n1", "DOCA_MEMOS device name");
NB_ARG_INT32(doca_memos_num_tasks, 8192, "DOCA_MEMOS number of tasks");
NB_ARG_STRING(doca_memos_nguid, "", "DOCA_MEMOS namespace GUID (32 hex chars, optional)");
NB_ARG_UINT64(memos_keys_per_thread, 0, "DOCA_MEMOS keys per thread (0 uses the batch size)");
NB_ARG_BOOL(memos_reuse_local, false, "Reuse DOCA_MEMOS local buffers across key banks");

#undef NB_ARG_INT32
#undef NB_ARG_UINT32
#undef NB_ARG_UINT64
#undef NB_ARG_BOOL
#undef NB_ARG_STRING

std::string xferBenchConfig::runtime_type = "";
std::string xferBenchConfig::worker_type = "";
std::string xferBenchConfig::backend = "";
std::string xferBenchConfig::initiator_seg_type = "";
std::string xferBenchConfig::target_seg_type = "";
std::string xferBenchConfig::scheme = "";
std::string xferBenchConfig::mode = "";
std::string xferBenchConfig::op_type = "";
bool xferBenchConfig::check_consistency = false;
size_t xferBenchConfig::total_buffer_size = 0;
bool xferBenchConfig::recreate_xfer = false;
int xferBenchConfig::num_initiator_dev = 0;
int xferBenchConfig::num_target_dev = 0;
size_t xferBenchConfig::start_block_size = 0;
size_t xferBenchConfig::max_block_size = 0;
size_t xferBenchConfig::start_batch_size = 0;
size_t xferBenchConfig::max_batch_size = 0;
int xferBenchConfig::batch_repeat = 1;
int xferBenchConfig::num_iter = 0;
int xferBenchConfig::large_blk_iter_ftr = 16;
int xferBenchConfig::warmup_iter = 0;
int xferBenchConfig::warmup_seconds = 0;
int xferBenchConfig::duration_seconds = 0;
int xferBenchConfig::duration_latency_samples = 65536;
int xferBenchConfig::num_threads = 0;
bool xferBenchConfig::enable_pt = false;
size_t xferBenchConfig::progress_threads = 0;
bool xferBenchConfig::enable_vmm = false;
bool xferBenchConfig::vmm_gdr_capable = true;
int xferBenchConfig::use_localized = -1;
bool xferBenchConfig::use_hugepages = false;
int xferBenchConfig::numa_node = -1;
int xferBenchConfig::numa_cpu_node = -1;
std::string xferBenchConfig::device_list = "";
std::string xferBenchConfig::etcd_endpoints = "";
int xferBenchConfig::etcd_barrier_poll_ms = 3000;
int xferBenchConfig::etcd_msg_poll_ms = 3000;
std::string xferBenchConfig::asio_address = "127.0.0.1";
std::uint16_t xferBenchConfig::asio_port = 12345;
std::uint32_t xferBenchConfig::asio_recv_timeout_s = 15;
std::string xferBenchConfig::randomize_location_mode = "none";
uint64_t xferBenchConfig::randomize_location_mode_seed = 0;
std::string xferBenchConfig::benchmark_group = "default";
int xferBenchConfig::gds_batch_pool_size = 0;
int xferBenchConfig::gds_batch_limit = 0;
int xferBenchConfig::gds_mt_num_threads = 0;
std::string xferBenchConfig::gpunetio_device_list = "";
std::string xferBenchConfig::gpunetio_oob_list = "";
std::string xferBenchConfig::gpunetio_gid_index = "0";
std::string xferBenchConfig::gpunetio_oob_port = "";
int xferBenchConfig::gpunetio_data_qp_count = 1;
std::string xferBenchConfig::gpunetio_write_stripe = "slots";
uint64_t xferBenchConfig::gpunetio_write_stripe_min_bytes = 4194304;
std::vector<std::string> devices = {};
int xferBenchConfig::num_files = 0;
std::string xferBenchConfig::posix_api_type = "";
int xferBenchConfig::posix_ios_pool_size = 0;
int xferBenchConfig::posix_kernel_queue_size = 0;
std::string xferBenchConfig::filepath = "";
std::string xferBenchConfig::filenames = "";
bool xferBenchConfig::storage_enable_direct = false;
bool xferBenchConfig::reregister_mem = false;
bool xferBenchConfig::prepared_xfer = false;
bool xferBenchConfig::skip_desc_merge = false;
int xferBenchConfig::pipeline_depth = 1;
size_t xferBenchConfig::memos_keys_per_thread = 0;
bool xferBenchConfig::memos_reuse_local = false;
long xferBenchConfig::page_size = sysconf(_SC_PAGESIZE);
std::string xferBenchConfig::obj_access_key = "";
std::string xferBenchConfig::obj_secret_key = "";
std::string xferBenchConfig::obj_session_token = "";
std::string xferBenchConfig::obj_bucket_name = "";
std::string xferBenchConfig::obj_scheme = "";
std::string xferBenchConfig::obj_region = "";
bool xferBenchConfig::obj_use_virtual_addressing = false;
std::string xferBenchConfig::obj_endpoint_override = "";
std::string xferBenchConfig::obj_req_checksum = "";
std::string xferBenchConfig::obj_ca_bundle = "";
size_t xferBenchConfig::obj_crt_min_limit = 0;
bool xferBenchConfig::obj_accelerated_enable = false;
std::string xferBenchConfig::obj_accelerated_type = "";
std::string xferBenchConfig::wqs_unix_path = "";
uint64_t xferBenchConfig::wqs_staging_pool_bytes = 0;
uint64_t xferBenchConfig::wqs_max_inflight = 0;
uint64_t xferBenchConfig::wqs_max_batch_entries = 0;
uint64_t xferBenchConfig::wqs_payload_bytes = 0;
std::string xferBenchConfig::wqs_key_prefix = "";
std::string xferBenchConfig::azure_blob_account_url = "";
std::string xferBenchConfig::azure_blob_container_name = "";
std::string xferBenchConfig::azure_blob_connection_string = "";
std::string xferBenchConfig::daos_pool = "";
std::string xferBenchConfig::daos_container = "";
std::string xferBenchConfig::daos_system = "";
std::string xferBenchConfig::daos_mount_path = "";
std::string xferBenchConfig::daos_object_class = "";
std::string xferBenchConfig::daos_object_class_hint = "";
std::string xferBenchConfig::daos_progress_cpu_affinity = "";
uint64_t xferBenchConfig::daos_chunk_size = 0;
uint64_t xferBenchConfig::daos_oclass_id = 0;
uint64_t xferBenchConfig::daos_num_event_queues = 1;
uint64_t xferBenchConfig::daos_max_inflight_per_queue = 1024;
uint64_t xferBenchConfig::daos_submission_batch_size = 32;
uint64_t xferBenchConfig::daos_completion_batch_size = 128;
int xferBenchConfig::hf3fs_iopool_size = 0;
std::string xferBenchConfig::gusli_client_name = "";
int xferBenchConfig::gusli_max_simultaneous_requests = 0;
std::string xferBenchConfig::gusli_config_file = "";
std::string xferBenchConfig::gusli_device_byte_offsets = "";
std::string xferBenchConfig::gusli_device_security = "";
bool xferBenchConfig::gusli_try_use_uring = false;
std::optional<nixl_b_params_t> xferBenchConfig::plugin_parameters = std::nullopt;
bool xferBenchConfig::use_device_api = false;
int xferBenchConfig::block_threads = 1;
int xferBenchConfig::device_channel_num = 0;
std::string xferBenchConfig::device_mode = XFERBENCH_DEVICE_MODE_DIRECT;
uint32_t xferBenchConfig::device_proxy_threads = 0;
bool xferBenchConfig::device_api_mixed = false;

static bool
validateDeviceAPIConfig() {
    auto reject = [](const char *reason) {
        std::cerr << "Invalid configuration for NIXL Device API: " << reason << std::endl;
        return false;
    };
#ifdef NIXLBENCH_DEVICE_API
    const bool proxy = xferBenchConfig::device_mode == XFERBENCH_DEVICE_MODE_PROXY;
    if (!proxy && xferBenchConfig::device_mode != XFERBENCH_DEVICE_MODE_DIRECT) {
        return reject("device_mode must be direct or proxy");
    }
    // GPUNETIO runs device GET directly on its device GET QPs, with no progress thread.
    const bool gpunetio = xferBenchConfig::backend == XFERBENCH_BACKEND_GPUNETIO;
#ifndef HAVE_UCX_GPU_DEVICE_API
    if (!proxy && !gpunetio) {
        return reject("device_mode=direct needs UCX GPU Device API support, which is not enabled "
                      "in this build; set -Ducx_path=<path> with UCX GPU device headers available");
    }
#endif
#ifndef NIXLBENCH_GPUNETIO_DEVICE_API
    if (gpunetio) {
        return reject("backend GPUNETIO needs the GPUNETIO device API, which is not enabled in "
                      "this build; build NIXL with -Dgpunetio_device_api=enabled and DOCA 3.5+");
    }
#endif
    if (xferBenchConfig::worker_type != XFERBENCH_WORKER_NIXL) {
        return reject("worker_type must be nixl");
    }
    if (gpunetio) {
        if (proxy) {
            return reject("backend GPUNETIO supports only device_mode=direct");
        }
        if (xferBenchConfig::op_type != XFERBENCH_OP_READ) {
            return reject("backend GPUNETIO supports only op_type READ");
        }
    } else if (xferBenchConfig::backend != XFERBENCH_BACKEND_UCX) {
        return reject("backend must be UCX or GPUNETIO");
    } else if (xferBenchConfig::op_type != XFERBENCH_OP_WRITE) {
        return reject("op_type must be WRITE with backend UCX");
    } else if (xferBenchConfig::device_api_mixed) {
        return reject("device_api_mixed needs backend GPUNETIO");
    }
    if (xferBenchConfig::initiator_seg_type != XFERBENCH_SEG_TYPE_VRAM ||
        xferBenchConfig::target_seg_type != XFERBENCH_SEG_TYPE_VRAM) {
        return reject("initiator_seg_type and target_seg_type must be VRAM");
    }
    if (proxy) {
        if (xferBenchConfig::progress_threads != 0) {
            return reject("--progress_threads is not supported with device_mode=proxy");
        }
        if (xferBenchConfig::enable_pt) {
            std::cout << "WARNING: Disabling --enable_pt; device_mode=proxy runs its own "
                      << "progress threads" << std::endl;
            xferBenchConfig::enable_pt = false;
        }
    } else if (!gpunetio && !xferBenchConfig::enable_pt) {
        return reject("--enable_pt must be set");
    }
    if (xferBenchConfig::mode != XFERBENCH_MODE_SG) {
        return reject("mode must be SG");
    }
    if (xferBenchConfig::scheme != XFERBENCH_SCHEME_PAIRWISE) {
        return reject("scheme must be pairwise");
    }
    if (xferBenchConfig::pipeline_depth != 1) {
        return reject("pipeline_depth must be 1");
    }
    if (!proxy && !gpunetio &&
        (std::getenv("NIXL_UCX_RC_GDA_NUM_CHANNELS") != nullptr ||
         std::getenv("UCX_RC_GDA_NUM_CHANNELS") != nullptr)) {
        return reject("NIXL_UCX_RC_GDA_NUM_CHANNELS and UCX_RC_GDA_NUM_CHANNELS must not be set; "
                      "use --device_channel_num to configure Device API channels");
    }
    return true;
#else
    return reject("NIXL Device API support is not enabled in this build");
#endif
}

static bool
setupDeviceAPIConfig() {
    const int num_threads = xferBenchConfig::num_threads;

    if ((num_threads < 1) || (num_threads > 1024)) {
        std::cerr << "Invalid value for --num_threads: " << num_threads
                  << ". Device API requires a GPU kernel block thread count in [1, 1024]"
                  << std::endl;
        return false;
    }
    if ((num_threads > XFERBENCH_DEVICE_WARP_SIZE) &&
        (num_threads % XFERBENCH_DEVICE_WARP_SIZE != 0)) {
        std::cerr << "Invalid value for --num_threads: " << num_threads
                  << ". Device API requires block_threads > 32 must be a multiple of 32"
                  << std::endl;
        return false;
    }
    if (xferBenchConfig::device_channel_num < 0) {
        std::cerr << "Invalid value for --device_channel_num: "
                  << xferBenchConfig::device_channel_num
                  << ". Device API channel number must be >= 0" << std::endl;
        return false;
    }

    xferBenchConfig::block_threads = num_threads;
    const int group_num = xferBenchConfig::deviceGroupNum();

    if (xferBenchConfig::device_channel_num == 0) {
        xferBenchConfig::device_channel_num = group_num;
    } else if (xferBenchConfig::device_channel_num > group_num) {
        std::cout << "WARNING: Adjusting --device_channel_num from "
                  << xferBenchConfig::device_channel_num << " to Device API group number "
                  << group_num << std::endl;
        xferBenchConfig::device_channel_num = group_num;
    }
    if ((group_num % xferBenchConfig::device_channel_num) != 0) {
        std::cerr << "Invalid value for --device_channel_num: "
                  << xferBenchConfig::device_channel_num
                  << ". nixlbench requires Device API group number " << group_num
                  << " to be a multiple of the channel number" << std::endl;
        return false;
    }
    if (xferBenchConfig::num_iter < group_num) {
        std::cerr << "Invalid value for --num_iter: " << xferBenchConfig::num_iter
                  << " , must not be smaller than Device API group number: " << group_num
                  << std::endl;
        return false;
    }

    xferBenchConfig::num_threads = 1;
    std::cout << "Device API mode: kernel block_threads = " << xferBenchConfig::block_threads
              << ", group_num = " << group_num
              << ", channel_num = " << xferBenchConfig::device_channel_num
              << ", num_threads forced to 1" << std::endl;
    return true;
}

nixl_mem_list_t xferBenchConfig::backend_mems = {};

namespace {
// Discover the memory segment types supported by the configured backend plugin.
// Uses a transient nixlAgent to call getPluginParams; the plugin manager is a
// singleton so this is cheap and does not affect the real agent created later
// by the worker.
nixl_mem_list_t
discoverPluginMems(const std::string &backend) {
    nixl_mem_list_t mems;
    if (backend.empty()) {
        return mems;
    }
    nixlAgent discovery_agent("nixlbench_discovery_" + std::to_string(::getpid()),
                              nixlAgentConfig());
    nixl_b_params_t params;
    if (discovery_agent.getPluginParams(backend, mems, params) != NIXL_SUCCESS) {
        mems.clear();
    }
    return mems;
}

[[nodiscard]] bool
isValidStorageInitiatorSeg(const std::string &backend,
                           const std::string &seg_type_str,
                           const nixl_mem_list_t &backend_mems) {
    nixl_mem_t seg_type; // Should only be DRAM or VRAM
    if (seg_type_str.compare(XFERBENCH_SEG_TYPE_DRAM) == 0) {
        seg_type = DRAM_SEG;
    } else if (seg_type_str.compare(XFERBENCH_SEG_TYPE_VRAM) == 0) {
        seg_type = VRAM_SEG;
    } else {
        std::cerr << "Unknown --initiator_seg_type=" << seg_type_str << std::endl;
        return false;
    }
    if (std::find(backend_mems.begin(), backend_mems.end(), seg_type) == backend_mems.end()) {
        std::cerr << backend << " does not support --initiator_seg_type=" << seg_type_str;
        if (backend == XFERBENCH_BACKEND_AIS) {
            std::cerr << "; use --initiator_seg_type=VRAM";
        }
        std::cerr << std::endl;
        return false;
    }
    return true;
}

} // namespace

std::string xferBenchConfig::doca_memos_device_name = "/dev/nvme0n1";
int xferBenchConfig::doca_memos_num_tasks = 8192;
std::string xferBenchConfig::doca_memos_nguid = "";

int
xferBenchConfig::parseConfig(int argc, char *argv[]) {
    plugin_parameters.reset();
    std::string usage("NIXL Benchmark.  Sample usage:\n\n");
    usage += std::string(argv[0]) + " [flags]";
    gflags::SetUsageMessage(usage);

    // Check for the flags that are disabled in favor of --config_file
    std::set<std::string_view> disabledFlags = {"flagfile", "fromenv", "tryfromenv"};
    for (int i = 1; i < argc; i++) {
        std::string_view arg(argv[i]);
        for (const auto &disabledFlag : disabledFlags) {
            if (arg.find(disabledFlag) != std::string_view::npos) {
                std::cerr << "--" << disabledFlag
                          << " is disabled for nixlbench. Use --config_file instead." << std::endl;
                gflags::ShowUsageWithFlags(argv[0]);
                return -1;
            }
        }
    }

    gflags::ParseCommandLineFlags(&argc, &argv, true);

    return loadParams();
}

int
xferBenchConfig::loadParams(void) {
    std::unique_ptr<toml::table> tbl;

    if (!FLAGS_config_file.empty()) {
        try {
            tbl = std::make_unique<toml::table>(toml::parse_file(FLAGS_config_file));
        }
        catch (const toml::parse_error &err) {
            std::cerr << "Failed to load config file: " << FLAGS_config_file << ": " << err.what()
                      << std::endl;
            return -1;
        }
    }

    // NB_ARG() provides a parameter value, giving priority to explicitly passed
    // parameters over those specified in the config_file or set as defaults.
#define NB_ARG(name)                                                                        \
    ({                                                                                      \
        auto retval = FLAGS_##name;                                                         \
        if (tbl != nullptr && gflags::GetCommandLineFlagInfoOrDie(#name).is_default) {      \
            /* config_file exists and the parameter is not specified explicitly -> */       \
            /*/ try to read the value from config_file first */                             \
            try {                                                                           \
                retval = tbl->at_path(#name).value<decltype(name)>().value();               \
            }                                                                               \
            catch (const std::exception &) {                                                \
                /* the parameter is not in the config_file -> fall back to default value */ \
            }                                                                               \
        }                                                                                   \
        retval;                                                                             \
    })

    benchmark_group = NB_ARG(benchmark_group);
    runtime_type = NB_ARG(runtime_type);
    worker_type = NB_ARG(worker_type);

    // Only load NIXL-specific configurations if using NIXL worker
    if (worker_type == XFERBENCH_WORKER_NIXL) {
        backend = NB_ARG(backend);
        // Discover supported memory types so the storage/object/block predicates work
        // before the real agent is created (the worker later refreshes from the engine).
        backend_mems = discoverPluginMems(backend);
        enable_pt = NB_ARG(enable_pt);
        progress_threads = NB_ARG(progress_threads);
        device_list = NB_ARG(device_list);
        enable_vmm = NB_ARG(enable_vmm);
        vmm_gdr_capable = NB_ARG(vmm_gdr_capable);
        use_localized = NB_ARG(use_localized);

        if (use_localized < -1 || use_localized > 1) {
            std::cerr << "--use_localized must be -1, 0, or 1" << std::endl;
            return -1;
        }

        if (use_localized >= 0 && !enable_vmm) {
            std::cerr << "--use_localized requires --enable_vmm" << std::endl;
            return -1;
        }

        if (use_localized >= 0) {
#if !HAVE_CUDA_LOCALITY_DOMAIN
            std::cerr << "Localized VMM allocation is not supported by this CUDA version"
                      << std::endl;
            return -1;
#endif
        }

        if (enable_vmm) {
#if HAVE_ROCM
            std::cerr << "VMM is not supported with ROCm" << std::endl;
            return -1;
#elif HAVE_CUDA && !HAVE_CUDA_FABRIC
            std::cerr << "VMM is not supported in CUDA version " << CUDA_VERSION << std::endl;
            return -1;
#endif
        }
        // Load GDS-specific configurations if backend is GDS
        if (backend == XFERBENCH_BACKEND_GDS) {
            gds_batch_pool_size = NB_ARG(gds_batch_pool_size);
            gds_batch_limit = NB_ARG(gds_batch_limit);
        }

        if (backend == XFERBENCH_BACKEND_GDS_MT || backend == XFERBENCH_BACKEND_AIS) {
            gds_mt_num_threads = NB_ARG(gds_mt_num_threads);
        }

        // Load POSIX-specific configurations if backend is POSIX
        if (backend == XFERBENCH_BACKEND_POSIX) {
            posix_api_type = NB_ARG(posix_api_type);

            // Validate POSIX API type
            if (posix_api_type != XFERBENCH_POSIX_API_AIO &&
                posix_api_type != XFERBENCH_POSIX_API_URING &&
                posix_api_type != XFERBENCH_POSIX_API_POSIXAIO) {
                std::cerr << "Invalid POSIX API type: " << posix_api_type
                          << ". Must be one of [AIO, URING, POSIXAIO]" << std::endl;
                return -1;
            }
            posix_ios_pool_size = NB_ARG(posix_ios_pool_size);
            posix_kernel_queue_size = NB_ARG(posix_kernel_queue_size);
        }

        // Load DOCA-specific configurations if backend is DOCA
        if (backend == XFERBENCH_BACKEND_GPUNETIO) {
            gpunetio_device_list = NB_ARG(gpunetio_device_list);
            gpunetio_oob_list = NB_ARG(gpunetio_oob_list);
            gpunetio_gid_index = NB_ARG(gpunetio_gid_index);
            gpunetio_oob_port = NB_ARG(gpunetio_oob_port);
            gpunetio_data_qp_count = NB_ARG(gpunetio_data_qp_count);
            gpunetio_write_stripe = NB_ARG(gpunetio_write_stripe);
            gpunetio_write_stripe_min_bytes = NB_ARG(gpunetio_write_stripe_min_bytes);
        }

        // Load HD3FS-specific configurations if backend is HD3FS
        if (backend == XFERBENCH_BACKEND_HF3FS) {
            hf3fs_iopool_size = NB_ARG(hf3fs_iopool_size);
        }

        // Load GUSLI-specific configurations if backend is GUSLI
        if (backend == XFERBENCH_BACKEND_GUSLI) {
            gusli_client_name = NB_ARG(gusli_client_name);
            gusli_max_simultaneous_requests = NB_ARG(gusli_max_simultaneous_requests);
            gusli_config_file = NB_ARG(gusli_config_file);
            gusli_device_byte_offsets = NB_ARG(gusli_device_byte_offsets);
            gusli_device_security = NB_ARG(gusli_device_security);
            gusli_try_use_uring = NB_ARG(gusli_try_use_uring);
        }

        // Load DOCA_MEMOS-specific configurations if backend is DOCA_MEMOS
        if (backend == XFERBENCH_BACKEND_DOCA_MEMOS) {
            doca_memos_device_name = NB_ARG(doca_memos_device_name);
            doca_memos_num_tasks = NB_ARG(doca_memos_num_tasks);
            doca_memos_nguid = NB_ARG(doca_memos_nguid);

            // The generic consistency check reads written data back through the
            // S3/Azure object helpers, which DOCA_MEMOS does not implement. The
            // plugin verifies retrieved data internally on READ instead.
            if (NB_ARG(check_consistency)) {
                std::cerr << "DOCA_MEMOS backend does not support --check_consistency" << std::endl;
                return -1;
            }
        }

        // Load OBJ-specific configurations if backend is OBJ
        if (backend == XFERBENCH_BACKEND_OBJ) {
            obj_access_key = NB_ARG(obj_access_key);
            obj_secret_key = NB_ARG(obj_secret_key);
            obj_session_token = NB_ARG(obj_session_token);
            obj_bucket_name = NB_ARG(obj_bucket_name);
            obj_scheme = NB_ARG(obj_scheme);
            obj_region = NB_ARG(obj_region);
            obj_use_virtual_addressing = NB_ARG(obj_use_virtual_addressing);
            obj_endpoint_override = NB_ARG(obj_endpoint_override);
            obj_req_checksum = NB_ARG(obj_req_checksum);
            obj_ca_bundle = NB_ARG(obj_ca_bundle);
            obj_crt_min_limit = NB_ARG(obj_crt_min_limit);
            obj_accelerated_enable = NB_ARG(obj_accelerated_enable);
            obj_accelerated_type = NB_ARG(obj_accelerated_type);

            // Validate OBJ S3 scheme
            if (obj_scheme != XFERBENCH_OBJ_SCHEME_HTTP &&
                obj_scheme != XFERBENCH_OBJ_SCHEME_HTTPS) {
                std::cerr << "Invalid OBJ S3 scheme: " << obj_scheme
                          << ". Must be one of [http, https]" << std::endl;
                return -1;
            }
            // Validate OBJ S3 required checksum
            if (obj_req_checksum != XFERBENCH_OBJ_REQ_CHECKSUM_SUPPORTED &&
                obj_req_checksum != XFERBENCH_OBJ_REQ_CHECKSUM_REQUIRED) {
                std::cerr << "Invalid OBJ S3 required checksum: " << obj_req_checksum
                          << ". Must be one of [supported, required]" << std::endl;
                return -1;
            }
        }

        if (backend == XFERBENCH_BACKEND_WQS) {
            wqs_unix_path = NB_ARG(wqs_unix_path);
            wqs_staging_pool_bytes = NB_ARG(wqs_staging_pool_bytes);
            wqs_max_inflight = NB_ARG(wqs_max_inflight);
            wqs_max_batch_entries = NB_ARG(wqs_max_batch_entries);
            wqs_payload_bytes = NB_ARG(wqs_payload_bytes);
            wqs_key_prefix = NB_ARG(wqs_key_prefix);
        }

        // Load AZURE_BLOB-specific configurations if backend is AZURE_BLOB
        if (backend == XFERBENCH_BACKEND_AZURE_BLOB) {
            azure_blob_account_url = NB_ARG(azure_blob_account_url);
            azure_blob_container_name = NB_ARG(azure_blob_container_name);
            azure_blob_connection_string = NB_ARG(azure_blob_connection_string);
        }
        if (backend == XFERBENCH_BACKEND_DAOS) {
            daos_pool = NB_ARG(daos_pool);
            daos_container = NB_ARG(daos_container);
            daos_system = NB_ARG(daos_system);
            daos_mount_path = NB_ARG(daos_mount_path);
            daos_object_class = NB_ARG(daos_object_class);
            daos_object_class_hint = NB_ARG(daos_object_class_hint);
            daos_progress_cpu_affinity = NB_ARG(daos_progress_cpu_affinity);
            daos_chunk_size = NB_ARG(daos_chunk_size);
            daos_oclass_id = NB_ARG(daos_oclass_id);
            daos_num_event_queues = NB_ARG(daos_num_event_queues);
            daos_max_inflight_per_queue = NB_ARG(daos_max_inflight_per_queue);
            daos_submission_batch_size = NB_ARG(daos_submission_batch_size);
            daos_completion_batch_size = NB_ARG(daos_completion_batch_size);

            if (daos_pool.empty() || daos_container.empty()) {
                std::cerr << "DAOS requires --daos_pool and --daos_container" << std::endl;
                return -1;
            }
        }
    }

    initiator_seg_type = NB_ARG(initiator_seg_type);
    if (isStorageBackend() &&
        !isValidStorageInitiatorSeg(backend, initiator_seg_type, backend_mems)) {
        // isValidStorageInitiatorSeg will report the error message.
        return -1;
    }
    target_seg_type = NB_ARG(target_seg_type);
    if (use_localized >= 0 && initiator_seg_type != XFERBENCH_SEG_TYPE_VRAM &&
        target_seg_type != XFERBENCH_SEG_TYPE_VRAM) {
        std::cerr << "--use_localized requires at least one VRAM segment" << std::endl;
        return -1;
    }
    scheme = NB_ARG(scheme);
    mode = NB_ARG(mode);
    op_type = NB_ARG(op_type);
    if (op_type != XFERBENCH_OP_READ && op_type != XFERBENCH_OP_WRITE &&
        op_type != XFERBENCH_OP_QUERY) {
        std::cerr << "Invalid op type: " << op_type << ". Must be one of [READ, WRITE, QUERY]"
                  << std::endl;
        return -1;
    }
    if (op_type == XFERBENCH_OP_QUERY && worker_type != XFERBENCH_WORKER_NIXL) {
        std::cerr << "QUERY requires --worker_type nixl" << std::endl;
        return -1;
    }
    check_consistency = NB_ARG(check_consistency);
    if (backend == XFERBENCH_BACKEND_DAOS && daos_mount_path.empty() &&
        (op_type == XFERBENCH_OP_READ || check_consistency)) {
        std::cerr << "DAOS READ and consistency checks require --daos_mount_path" << std::endl;
        return -1;
    }
    total_buffer_size = NB_ARG(total_buffer_size);
    num_initiator_dev = NB_ARG(num_initiator_dev);
    num_target_dev = NB_ARG(num_target_dev);
    // In pairwise SG mode, only the device of the rank gets a VRAM buffer, and a
    // storage backend runs one initiator process.
    if (IS_PAIRWISE_AND_SG() && isStorageBackend() &&
        initiator_seg_type == XFERBENCH_SEG_TYPE_VRAM && num_initiator_dev > 1) {
        if (device_list != "all") {
            std::cerr << "Only one initiator device transfers in pairwise SG mode with a "
                      << "storage backend. Use --num_initiator_dev=1 with a single-entry "
                      << "--device_list." << std::endl;
            return -1;
        }
        std::cout << "WARNING: Only one initiator device transfers in pairwise SG mode with a "
                  << "storage backend. Setting num_initiator_dev to 1." << std::endl;
        num_initiator_dev = 1;
    }
    start_block_size = NB_ARG(start_block_size);
    max_block_size = NB_ARG(max_block_size);
    start_batch_size = NB_ARG(start_batch_size);
    max_batch_size = NB_ARG(max_batch_size);
    batch_repeat = NB_ARG(batch_repeat);
    if (batch_repeat < 1) {
        std::cerr << "batch_repeat must be >= 1" << std::endl;
        return -1;
    }
    warmup_seconds = NB_ARG(warmup_seconds);
    duration_seconds = NB_ARG(duration_seconds);
    duration_latency_samples = NB_ARG(duration_latency_samples);
    num_iter = NB_ARG(num_iter);
    if (duration_seconds == 0 && num_iter < 1) {
        std::cerr << "num_iter must be >= 1" << std::endl;
        return -1;
    }
    large_blk_iter_ftr = NB_ARG(large_blk_iter_ftr);
    warmup_iter = NB_ARG(warmup_iter);
    num_threads = NB_ARG(num_threads);
    if (num_threads < 1) {
        std::cerr << "num_threads must be >= 1" << std::endl;
        return -1;
    }
    pipeline_depth = NB_ARG(pipeline_depth);
    if (pipeline_depth < 1) {
        std::cerr << "pipeline_depth must be >= 1" << std::endl;
        return -1;
    }
    // execQuery() issues the whole batch_size * pipeline_depth descriptor list
    // as one synchronous queryMem() call, while the stats count batch_size.
    if (op_type == XFERBENCH_OP_QUERY && pipeline_depth != 1) {
        std::cerr << "QUERY requires pipeline_depth=1" << std::endl;
        return -1;
    }
    use_device_api = NB_ARG(use_device_api);
    device_channel_num = NB_ARG(device_channel_num);
    device_mode = NB_ARG(device_mode);
    device_proxy_threads = NB_ARG(device_proxy_threads);
    device_api_mixed = NB_ARG(device_api_mixed);
    if (device_api_mixed && !use_device_api) {
        std::cerr << "--device_api_mixed needs --use_device_api" << std::endl;
        return -1;
    }
    if (use_device_api && (!validateDeviceAPIConfig() || !setupDeviceAPIConfig())) {
        return -1;
    }
    etcd_endpoints = NB_ARG(etcd_endpoints);
    etcd_barrier_poll_ms = NB_ARG(etcd_barrier_poll_ms);
    // barrier() sees a termination signal only at its next poll
    if (etcd_barrier_poll_ms < 1 || etcd_barrier_poll_ms > 3000) {
        std::cerr << "etcd_barrier_poll_ms must be between 1 and 3000" << std::endl;
        return -1;
    }
    etcd_msg_poll_ms = NB_ARG(etcd_msg_poll_ms);
    if (etcd_msg_poll_ms < 1 || etcd_msg_poll_ms > 3000) {
        std::cerr << "etcd_msg_poll_ms must be between 1 and 3000" << std::endl;
        return -1;
    }
    asio_address = NB_ARG(asio_address);
    asio_port = NB_ARG(asio_port);
    asio_recv_timeout_s = NB_ARG(asio_recv_timeout_s);
    // The flag's validator does not see a value that comes from the config file.
    if (!validateAsioRecvTimeout("asio_recv_timeout_s", asio_recv_timeout_s)) {
        return -1;
    }
    randomize_location_mode = NB_ARG(randomize_location_mode);
    randomize_location_mode_seed = NB_ARG(randomize_location_mode_seed);
    filepath = NB_ARG(filepath);
    if (!filepath.empty()) {
        std::error_code ec;
        if (!std::filesystem::is_directory(filepath, ec)) {
            std::cerr << "Invalid filepath: " << filepath << " is not an existing directory"
                      << std::endl;
            return -1;
        }
    }
    filenames = NB_ARG(filenames);
    num_files = NB_ARG(num_files);
    posix_api_type = NB_ARG(posix_api_type);
    storage_enable_direct = NB_ARG(storage_enable_direct);
    recreate_xfer = NB_ARG(recreate_xfer);
    reregister_mem = NB_ARG(reregister_mem);
    prepared_xfer = NB_ARG(prepared_xfer);
    skip_desc_merge = NB_ARG(skip_desc_merge);
    use_hugepages = NB_ARG(use_hugepages);
    numa_node = NB_ARG(numa_node);
    numa_cpu_node = NB_ARG(numa_cpu_node);
    if (numa_node < -1 || numa_cpu_node < -1) {
        std::cerr << "--numa_node and --numa_cpu_node must be -1 or a NUMA node number"
                  << std::endl;
        return -1;
    }
    if (use_hugepages && (total_buffer_size % HUGEPAGE_SIZE) != 0) {
        size_t hugepage_aligned_size = ROUND_UP(total_buffer_size, HUGEPAGE_SIZE);
        std::cout << "Rounding total_buffer_size from " << total_buffer_size << " to "
                  << hugepage_aligned_size << " for 2MB hugepage alignment." << std::endl;
        total_buffer_size = hugepage_aligned_size;
    }
    if (!recreate_xfer && XFERBENCH_BACKEND_GUSLI == backend) {
        std::cout << "GUSLI backend requires per-iteration request creation due to library bug."
                  << " Setting recreate_xfer to true." << std::endl;
        recreate_xfer = true;
    }
    if (!recreate_xfer && reregister_mem) {
        std::cout << "reregister_mem requires per-iteration request creation."
                  << " Setting recreate_xfer to true." << std::endl;
        recreate_xfer = true;
    }
    if (prepared_xfer && reregister_mem) {
        std::cerr << "prepared_xfer is incompatible with reregister_mem: the prepared "
                     "descriptor list handles pin the registration."
                  << std::endl;
        return -1;
    }
    if (skip_desc_merge && !prepared_xfer) {
        std::cerr << "skip_desc_merge requires prepared_xfer: only makeXferReq merges descriptors."
                  << std::endl;
        return -1;
    }

    if (backend == XFERBENCH_BACKEND_WQS &&
        (initiator_seg_type != XFERBENCH_SEG_TYPE_DRAM ||
         randomize_location_mode == XFERBENCH_RANDOMIZE_LOCATION_MODE_BYTE_ALIGNED)) {
        std::cerr << "WQS requires DRAM initiator buffers and whole-object transfers" << std::endl;
        return -1;
    }

    // Validate randomization mode
    if (isStorageBackend()) {
        if (randomize_location_mode != XFERBENCH_RANDOMIZE_LOCATION_MODE_NONE &&
            randomize_location_mode != XFERBENCH_RANDOMIZE_LOCATION_MODE_BLOCK_ALIGNED &&
            randomize_location_mode != XFERBENCH_RANDOMIZE_LOCATION_MODE_BYTE_ALIGNED) {
            std::cerr << "Invalid randomize_location_mode: " << randomize_location_mode
                      << " valid modes are " << XFERBENCH_RANDOMIZE_LOCATION_MODE_NONE << ", "
                      << XFERBENCH_RANDOMIZE_LOCATION_MODE_BLOCK_ALIGNED << ", "
                      << XFERBENCH_RANDOMIZE_LOCATION_MODE_BYTE_ALIGNED << std::endl;
            return -1;
        }
        if (randomize_location_mode == XFERBENCH_RANDOMIZE_LOCATION_MODE_BYTE_ALIGNED) {
            bool should_exit = false;
            if (storage_enable_direct) {
                should_exit = true;
                std::cerr
                    << "Byte-aligned randomization violates direct storage access rules due to "
                       "non-block-aligned copy offsets."
                    << std::endl;
            }
            if (check_consistency) {
                should_exit = true;
                std::cerr << "Byte-aligned randomization violates consistency check rules due to "
                             "non-block-aligned copy offsets."
                          << std::endl;
            }
            if (should_exit) {
                return -1;
            }
        }
    } else {
        if (randomize_location_mode != XFERBENCH_RANDOMIZE_LOCATION_MODE_NONE) {
            std::cerr << "Randomization of read/write location is only supported for storage "
                         "backends. Ignoring randomize_location_mode."
                      << std::endl;
        }
    }

    // Validate runtime configuration
    if (!isStorageBackend()) {
        if (runtime_type == XFERBENCH_RT_ETCD) {
            if (etcd_endpoints.empty()) {
                // For non-storage backends, set default ETCD endpoint
                etcd_endpoints = "http://localhost:2379";
                std::cout << "Using default ETCD endpoint for non-storage backend: "
                          << etcd_endpoints << std::endl;
            }
        } else if (runtime_type == XFERBENCH_RT_ASIO) {
            std::cout << "Using address " << asio_address << " port " << asio_port
                      << " for ASIO runtime" << std::endl;
        }
    }

    try {
        nixlbench::validateDurationSeconds(warmup_seconds, duration_seconds);
        if (duration_seconds > 0) {
            nixlbench::validateDurationSampleLimit(duration_latency_samples);
        }
        const auto keys_per_thread = NB_ARG(memos_keys_per_thread);
        if (keys_per_thread > nixlbench::max_memos_keys_per_thread) {
            throw std::invalid_argument("--memos_keys_per_thread must be in [0, 1000000]");
        }
        memos_keys_per_thread = static_cast<size_t>(keys_per_thread);
        memos_reuse_local = NB_ARG(memos_reuse_local);
        if (memos_reuse_local && memos_keys_per_thread == 0) {
            throw std::invalid_argument("local buffer reuse requires a MEMOS key pool");
        }
        if (duration_seconds > 0 && (memos_keys_per_thread == 0 || use_device_api)) {
            throw std::invalid_argument("duration mode requires the host MEMOS key-pool path");
        }
        if (memos_keys_per_thread != 0) {
            if (worker_type != XFERBENCH_WORKER_NIXL || backend != XFERBENCH_BACKEND_DOCA_MEMOS ||
                (op_type != XFERBENCH_OP_READ && op_type != XFERBENCH_OP_WRITE) ||
                initiator_seg_type != XFERBENCH_SEG_TYPE_DRAM || num_initiator_dev != 1 ||
                num_target_dev != 1 || mode != XFERBENCH_MODE_SG ||
                scheme != XFERBENCH_SCHEME_PAIRWISE || start_batch_size != max_batch_size ||
                recreate_xfer || reregister_mem ||
                randomize_location_mode != XFERBENCH_RANDOMIZE_LOCATION_MODE_NONE) {
                throw std::invalid_argument(
                    "requires NIXL/DOCA_MEMOS READ or WRITE, DRAM, one device per side, "
                    "SG/pairwise, fixed batch size, no request recreation, "
                    "memory reregistration or location randomization");
            }
            if (memos_reuse_local && start_block_size == 0) {
                throw std::invalid_argument(
                    "local buffer reuse requires a nonzero start block size");
            }
            nixlbench::validateMemosKeyPoolSize(memos_keys_per_thread,
                                                max_batch_size,
                                                max_block_size,
                                                total_buffer_size,
                                                num_threads > 0 ? num_threads : 0,
                                                pipeline_depth,
                                                memos_reuse_local);
            std::cout << "DOCA_MEMOS: " << memos_keys_per_thread << " distinct keys per thread, "
                      << max_batch_size << " keys per transfer, local buffer reuse "
                      << (memos_reuse_local ? "enabled" : "disabled") << std::endl;
        }
    }
    catch (const std::invalid_argument &error) {
        std::cerr << "Invalid MEMOS key-pool configuration: " << error.what() << std::endl;
        return -1;
    }

    // Validate backend-specific configurations
    if (backend == XFERBENCH_BACKEND_INFINIA && check_consistency) {
        std::cerr << "Error: Consistency check is not supported for INFINIA backend" << std::endl;
        std::cerr << "       The INFINIA backend uses native object storage operations that do not"
                  << std::endl;
        std::cerr
            << "       support the file-based consistency verification used by other backends."
            << std::endl;
        std::cerr << "Hint: Remove --check_consistency flag when using --backend INFINIA"
                  << std::endl;
        return -1;
    }

    if (worker_type == XFERBENCH_WORKER_NVSHMEM) {
        if (!((XFERBENCH_SEG_TYPE_VRAM == initiator_seg_type) &&
              (XFERBENCH_SEG_TYPE_VRAM == target_seg_type) && (1 == num_threads) &&
              (1 == num_initiator_dev) && (1 == num_target_dev) &&
              (XFERBENCH_SCHEME_PAIRWISE == scheme))) {
            std::cerr << "Unsupported configuration for NVSHMEM worker" << std::endl;
            std::cerr << "Supported configuration: " << std::endl;
            std::cerr << std::string(20, '*') << std::endl;
            std::cerr << "initiator_seg_type = VRAM" << std::endl;
            std::cerr << "target_seg_type = VRAM" << std::endl;
            std::cerr << "num_threads = 1" << std::endl;
            std::cerr << "num_initiator_dev = 1" << std::endl;
            std::cerr << "num_target_dev = 1" << std::endl;
            std::cerr << "scheme = pairwise" << std::endl;
            std::cerr << std::string(20, '*') << std::endl;
            return -1;
        }
    }

    if ((max_block_size * max_batch_size) > (total_buffer_size / num_initiator_dev)) {
        std::cerr
            << "Incorrect buffer size configuration for Initiator"
            << "(max_block_size * max_batch_size) is > (total_buffer_size / num_initiator_dev)"
            << std::endl;
        return -1;
    }
    if ((max_block_size * max_batch_size) > (total_buffer_size / num_target_dev)) {
        std::cerr
            << "Incorrect buffer size configuration for Target"
            << "(max_block_size * max_batch_size) is > (total_buffer_size / num_initiator_dev)"
            << std::endl;
        return -1;
    }
    const int workers = workerNum();
    const char *worker_kind = use_device_api ? "groups" : "threads";

    if ((max_block_size * max_batch_size) > (total_buffer_size / workers)) {
        std::cerr << "Incorrect buffer size configuration "
                  << "(max_block_size * max_batch_size) "
                  << "(" << (max_block_size * max_batch_size) << ")"
                  << " is > (total_buffer_size / " << workers << " " << worker_kind << ") ("
                  << (total_buffer_size / workers) << ")" << std::endl;
        return -1;
    }

    if (large_blk_iter_ftr <= 0) {
        std::cerr << "iter_factor must be greater than 0" << std::endl;
        return -1;
    }

    int partition = 0;
    if (duration_seconds == 0) {
        partition = (workers * large_blk_iter_ftr);
        if (num_iter % partition) {
            num_iter += partition - (num_iter % partition);
            std::cout << "WARNING: Adjusting num_iter to " << num_iter
                      << " to allow equal distribution to " << workers << " " << worker_kind
                      << std::endl;
        }
        if (warmup_iter % partition) {
            warmup_iter += partition - (warmup_iter % partition);
            std::cout << "WARNING: Adjusting warmup_iter to " << warmup_iter
                      << " to allow equal distribution to " << workers << " " << worker_kind
                      << std::endl;
        }
    }
    partition = (num_initiator_dev * workers);
    if (total_buffer_size % partition) {
        std::cerr << "Total_buffer_size must be divisible by the product of " << workers << " "
                  << worker_kind << " and num_initiator_dev"
                  << ", next such value is "
                  << total_buffer_size + partition - (total_buffer_size % partition) << std::endl;
        return -1;
    }
    partition = (num_target_dev * workers);
    if (total_buffer_size % partition) {
        std::cerr << "Total_buffer_size must be divisible by the product of " << workers << " "
                  << worker_kind << " and num_target_dev"
                  << ", next such value is "
                  << total_buffer_size + partition - (total_buffer_size % partition) << std::endl;
        return -1;
    }

    return 0;
#undef NB_ARG
}

void
xferBenchConfig::printOption(const std::string &desc, const std::string &value) {
    std::cout << std::left << std::setw(60) << desc << ": " << value << std::endl;
}

void
xferBenchConfig::printSeparator(const char sep) {
    std::cout << std::string(160, sep) << std::endl;
}

int
xferBenchConfig::applyNumaBinding() {
    if (numa_node < 0 && numa_cpu_node < 0) {
        return 0;
    }
#if HAVE_NUMA
    if (numa_available() < 0) {
        std::cerr << "NUMA is not available on this system" << std::endl;
        return -1;
    }
    for (int node : {numa_node, numa_cpu_node}) {
        if (node > numa_max_node()) {
            std::cerr << "NUMA node " << node << " does not exist (max node is " << numa_max_node()
                      << ")" << std::endl;
            return -1;
        }
    }

    if (numa_node >= 0) {
        struct bitmask *allowed = numa_get_mems_allowed();
        const bool allowed_ok = numa_bitmask_isbitset(allowed, numa_node);
        numa_free_nodemask(allowed);
        if (!allowed_ok) {
            std::cerr << "--numa_node: node " << numa_node
                      << " is not in this process's allowed memory nodes (see "
                         "Mems_allowed_list in /proc/self/status)"
                      << std::endl;
            return -1;
        }
        // Strict bind, like numactl --membind. numa_set_membind returns void, so
        // read the policy back
        struct bitmask *nodes = numa_allocate_nodemask();
        numa_bitmask_setbit(nodes, numa_node);
        numa_set_membind(nodes);
        struct bitmask *bound = numa_get_membind();
        const bool bound_ok = numa_bitmask_equal(bound, nodes);
        numa_free_nodemask(bound);
        numa_free_nodemask(nodes);
        if (!bound_ok) {
            std::cerr << "--numa_node: binding memory to node " << numa_node << " failed"
                      << std::endl;
            return -1;
        }
    }

    const int cpu_node = numa_cpu_node >= 0 ? numa_cpu_node : numa_node;
    struct bitmask *cpus = numa_allocate_cpumask();
    const int cpus_rc = numa_node_to_cpus(cpu_node, cpus);
    const bool has_cpus = numa_bitmask_weight(cpus) > 0;
    numa_free_cpumask(cpus);
    if (cpus_rc != 0) {
        std::cerr << "Reading the CPUs of NUMA node " << cpu_node << " failed: " << strerror(errno)
                  << std::endl;
        return -1;
    }
    if (!has_cpus) {
        // A node without CPUs can hold memory but cannot run threads
        if (numa_cpu_node >= 0) {
            std::cerr << "--numa_cpu_node: node " << cpu_node << " has no CPUs" << std::endl;
            return -1;
        }
        std::cout << "--numa_node: node " << cpu_node
                  << " has no CPUs, binding memory only (use --numa_cpu_node to place CPUs)"
                  << std::endl;
        return 0;
    }
    if (numa_run_on_node(cpu_node) != 0) {
        std::cerr << "Binding CPUs to NUMA node " << cpu_node << " failed: " << strerror(errno)
                  << std::endl;
        return -1;
    }
    return 0;
#else
    std::cerr << "--numa_node and --numa_cpu_node require nixlbench built with libnuma"
              << std::endl;
    return -1;
#endif
}

void
xferBenchConfig::printConfig() {
    printSeparator('*');
    std::cout << "NIXLBench Configuration" << std::endl;
    printSeparator('*');
    printOption("Runtime (--runtime_type=[ETCD,ASIO])", runtime_type);
    if (runtime_type == XFERBENCH_RT_ETCD) {
        if (etcd_endpoints.empty()) {
            printOption("ETCD Endpoint ", "disabled (storage backend)");
        } else {
            printOption("ETCD Endpoint ", etcd_endpoints);
            printOption("ETCD barrier poll interval (--etcd_barrier_poll_ms=N)",
                        std::to_string(etcd_barrier_poll_ms));
            printOption("ETCD message poll interval (--etcd_msg_poll_ms=N)",
                        std::to_string(etcd_msg_poll_ms));
        }
    } else if (runtime_type == XFERBENCH_RT_ASIO) {
        printOption("ASIO Address (--asio_address) ", asio_address);
        printOption("ASIO Port (--asio_port) ", std::to_string(asio_port));
        printOption("ASIO Receive timeout (--asio_recv_timeout_s) ",
                    std::to_string(asio_recv_timeout_s) + " s");
    }
    printOption("Worker type (--worker_type=[nixl,nvshmem])", worker_type);
    if (worker_type == XFERBENCH_WORKER_NIXL) {
        printOption(
            "Backend "
            "(--backend=[UCX,GDS,GDS_MT,AIS,POSIX,MOONCAKE,HF3FS,OBJ,REDIS,WQS,GUSLI,AZURE_BLOB,"
            "DOCA_MEMOS,DAOS])",
            backend);
        if (backend == XFERBENCH_BACKEND_DOCA_MEMOS) {
            printOption("Keys per thread (--memos_keys_per_thread)",
                        std::to_string(memos_keys_per_thread == 0 ? max_batch_size :
                                                                    memos_keys_per_thread));
            printOption("Reuse local buffers (--memos_reuse_local)",
                        memos_reuse_local ? "true" : "false");
        }
        printOption("Enable pt (--enable_pt=[0,1])", std::to_string(enable_pt));
        printOption("Progress threads (--progress_threads=N)", std::to_string(progress_threads));
        printOption("Device list (--device_list=dev1,dev2,...)", device_list);
        printOption("Enable VMM (--enable_vmm=[0,1])", std::to_string(enable_vmm));
        printOption("VMM GPUDirect RDMA capable (--vmm_gdr_capable=[0,1])",
                    std::to_string(vmm_gdr_capable));
        printOption("VMM locality domain (--use_localized=[-1,0,1])",
                    std::to_string(use_localized));
        printOption("Recreate xfer each iteration (--recreate_xfer=[0,1])",
                    std::to_string(recreate_xfer));
        printOption("Re-register memory each iteration (--reregister_mem=[0,1])",
                    std::to_string(reregister_mem));
        printOption("Prepared xfer (prep+make) (--prepared_xfer=[0,1])",
                    std::to_string(prepared_xfer));
        printOption("Skip descriptor merge (--skip_desc_merge=[0,1])",
                    std::to_string(skip_desc_merge));
        printOption("Pipeline depth (--pipeline_depth=N)", std::to_string(pipeline_depth));
        printOption("Warmup seconds (--warmup_seconds=N)", std::to_string(warmup_seconds));
        printOption("Duration seconds (--duration_seconds=N)", std::to_string(duration_seconds));
        printOption("Duration latency sample limit (--duration_latency_samples=N)",
                    std::to_string(duration_latency_samples));
        printOption("Use hugepages (--use_hugepages=[0,1])", std::to_string(use_hugepages));
        printOption("NUMA node (--numa_node=N, -1=unbound)", std::to_string(numa_node));
        printOption("NUMA CPU node (--numa_cpu_node=N, -1=same as --numa_node)",
                    std::to_string(numa_cpu_node));

        // Print GDS options if backend is GDS
        if (backend == XFERBENCH_BACKEND_GDS) {
            printOption("GDS batch pool size (--gds_batch_pool_size=N)",
                        std::to_string(gds_batch_pool_size));
            printOption("GDS batch limit (--gds_batch_limit=N)", std::to_string(gds_batch_limit));
        }

        if (backend == XFERBENCH_BACKEND_GDS_MT || backend == XFERBENCH_BACKEND_AIS) {
            printOption("GDS_MT / AIS thread pool (--gds_mt_num_threads=N)",
                        std::to_string(gds_mt_num_threads));
        }

        // Print POSIX options if backend is POSIX
        if (backend == XFERBENCH_BACKEND_POSIX) {
            printOption("POSIX API type (--posix_api_type=[AIO,URING,POSIXAIO])", posix_api_type);
            printOption("POSIX IO pool size (--posix_ios_pool_size=N)",
                        std::to_string(posix_ios_pool_size));
            printOption("POSIX kernel queue size (--posix_kernel_queue_size=N)",
                        std::to_string(posix_kernel_queue_size));
        }

        // Print OBJ options if backend is OBJ
        if (backend == XFERBENCH_BACKEND_OBJ) {
            printOption("OBJ S3 access key (--obj_access_key=key)", obj_access_key);
            printOption("OBJ S3 secret key (--obj_secret_key=key)", obj_secret_key);
            printOption("OBJ S3 session token (--obj_session_token=token)", obj_session_token);
            printOption("OBJ S3 bucket name (--obj_bucket_name=nixlbench-bucket)", obj_bucket_name);
            printOption("OBJ S3 scheme (--obj_scheme=[http, https])", obj_scheme);
            printOption("OBJ S3 region (--obj_region=region)", obj_region);
            printOption("OBJ S3 use virtual addressing (--obj_use_virtual_addressing=[0,1])",
                        std::to_string(obj_use_virtual_addressing));
            printOption("OBJ S3 endpoint override (--obj_endpoint_override=endpoint)",
                        obj_endpoint_override);
            printOption("OBJ S3 required checksum (--obj_req_checksum=[supported, required])",
                        obj_req_checksum);
            printOption("OBJ S3 CA bundle (--obj_ca_bundle=cert-path)", obj_ca_bundle);
            printOption("OBJ S3 CRT min limit (--obj_crt_min_limit=N bytes)",
                        obj_crt_min_limit > 0 ?
                            std::to_string(obj_crt_min_limit) + " (CRT enabled)" :
                            "0 (CRT disabled)");
            printOption("OBJ S3 Accelerated enable (--obj_accelerated_enable=[true|false])",
                        obj_accelerated_enable ? "true (Accelerated enabled)" :
                                                 "false (Accelerated disabled)");
            printOption("OBJ S3 Accelerated type (--obj_accelerated_type=type)",
                        obj_accelerated_type.empty() ? "(default)" : obj_accelerated_type);
        }

        if (backend == XFERBENCH_BACKEND_AZURE_BLOB) {
            printOption("Azure Blob Storage account URL (--azure_blob_account_url=url)",
                        azure_blob_account_url);
            printOption("Azure Blob Storage container name (--azure_blob_container_name=name)",
                        azure_blob_container_name);
            printOption("Azure Blob Storage connection string "
                        "(--azure_blob_connection_string=connection-string)",
                        azure_blob_connection_string);
        }

        if (backend == XFERBENCH_BACKEND_DAOS) {
            printOption("DAOS pool (--daos_pool=label-or-uuid)", daos_pool);
            printOption("DAOS container (--daos_container=label-or-uuid)", daos_container);
            printOption("DAOS system (--daos_system=name)", daos_system);
            printOption("DAOS dfuse mount (--daos_mount_path=path)", daos_mount_path);
            printOption("DAOS object class (--daos_object_class=name)", daos_object_class);
            printOption("DAOS object-class hint (--daos_object_class_hint=hint)",
                        daos_object_class_hint);
            printOption("DAOS progress CPU affinity (--daos_progress_cpu_affinity=list)",
                        daos_progress_cpu_affinity);
            printOption("DAOS chunk size (--daos_chunk_size=N)", std::to_string(daos_chunk_size));
            printOption("DAOS numeric object class (--daos_oclass_id=N)",
                        std::to_string(daos_oclass_id));
            printOption("DAOS event queues (--daos_num_event_queues=N)",
                        std::to_string(daos_num_event_queues));
            printOption("DAOS maximum in-flight per queue (--daos_max_inflight_per_queue=N)",
                        std::to_string(daos_max_inflight_per_queue));
            printOption("DAOS submission batch size (--daos_submission_batch_size=N)",
                        std::to_string(daos_submission_batch_size));
            printOption("DAOS completion batch size (--daos_completion_batch_size=N)",
                        std::to_string(daos_completion_batch_size));
        }

        if (xferBenchConfig::isStorageBackend()) {
            printOption("filepath (--filepath=path)", filepath);
            printOption("filenames (--filenames=filename1,filename2,...)", filenames);
            printOption("Number of files (--num_files=N)", std::to_string(num_files));
            printOption("Storage enable direct (--storage_enable_direct=[0,1])",
                        std::to_string(storage_enable_direct));
            printOption("Randomize location mode (--randomize_location_mode=[none, blockaligned, "
                        "bytealigned])",
                        randomize_location_mode);
            if (randomize_location_mode != XFERBENCH_RANDOMIZE_LOCATION_MODE_NONE) {
                printOption("Randomize location mode seed (--randomize_location_mode_seed=N)",
                            std::to_string(randomize_location_mode_seed));
            }
        }

        // Print DOCA GPUNetIO options if backend is DOCA GPUNetIO
        if (backend == XFERBENCH_BACKEND_GPUNETIO) {
            printOption("GPU CUDA Device id list (--device_list=dev1,dev2,...)",
                        gpunetio_device_list);
            printOption("OOB network interface name for control path (--gpunetio_oob_list=IFACE)",
                        gpunetio_oob_list);
            printOption("RoCE GID table index (--gpunetio_gid_index=N)", gpunetio_gid_index);
            printOption("WRITE QPs per peer (--gpunetio_data_qp_count=N)",
                        std::to_string(gpunetio_data_qp_count));
            printOption("WRITE distribution (--gpunetio_write_stripe=slots|bytes)",
                        gpunetio_write_stripe);
            printOption("Minimum WRITE stripe bytes (--gpunetio_write_stripe_min_bytes=N)",
                        std::to_string(gpunetio_write_stripe_min_bytes));
            printOption("OOB TCP port (--gpunetio_oob_port=N)",
                        gpunetio_oob_port.empty() ? "6544" : gpunetio_oob_port);
        }
    }
    printOption("Initiator seg type (--initiator_seg_type=[DRAM,VRAM])", initiator_seg_type);
    printOption("Target seg type (--target_seg_type=[DRAM,VRAM])", target_seg_type);
    printOption("Scheme (--scheme=[pairwise,manytoone,onetomany,tp])", scheme);
    printOption("Mode (--mode=[SG,MG])", mode);
    printOption("Op type (--op_type=[READ,WRITE,QUERY])", op_type);
    printOption("Check consistency (--check_consistency=[0,1])", std::to_string(check_consistency));
    printOption("Total buffer size (--total_buffer_size=N)", std::to_string(total_buffer_size));
    printOption("Num initiator dev (--num_initiator_dev=N)", std::to_string(num_initiator_dev));
    printOption("Num target dev (--num_target_dev=N)", std::to_string(num_target_dev));
    printOption("Start block size (--start_block_size=N)", std::to_string(start_block_size));
    printOption("Max block size (--max_block_size=N)", std::to_string(max_block_size));
    printOption("Start batch size (--start_batch_size=N)", std::to_string(start_batch_size));
    printOption("Max batch size (--max_batch_size=N)", std::to_string(max_batch_size));
    printOption("Batch repeat (--batch_repeat=N)", std::to_string(batch_repeat));
    printOption("Num iter (--num_iter=N)", std::to_string(num_iter));
    printOption("Warmup iter (--warmup_iter=N)", std::to_string(warmup_iter));
    printOption("Large block iter factor (--large_blk_iter_ftr=N)",
                std::to_string(large_blk_iter_ftr));
    printOption("Num threads (--num_threads=N)", std::to_string(num_threads));
    printOption("Use Device API (--use_device_api=[0,1])", std::to_string(use_device_api));
    if (use_device_api) {
        printOption("Device API Kernel block threads (--num_threads=N)",
                    std::to_string(block_threads));
        printOption("Device API channels (--device_channel_num=N)",
                    std::to_string(device_channel_num));
        printOption("Device API mode (--device_mode=[direct,proxy])", device_mode);
        if (device_mode == XFERBENCH_DEVICE_MODE_PROXY) {
            printOption("Device API proxy threads (--device_proxy_threads=N)",
                        std::to_string(device_proxy_threads));
        }
        printOption("Device API with host READs (--device_api_mixed=[0,1])",
                    std::to_string(device_api_mixed));
    }
    printSeparator('-');
    std::cout << std::endl;
}

std::vector<std::string>
xferBenchConfig::parseDeviceList() {
    std::vector<std::string> devices;
    std::string dev;
    std::stringstream ss(xferBenchConfig::device_list);

    // TODO: Add support for other schemes
    if (xferBenchConfig::scheme == XFERBENCH_SCHEME_PAIRWISE &&
        xferBenchConfig::device_list != "all") {
        while (std::getline(ss, dev, ',')) {
            devices.push_back(dev);
        }

        if ((int)devices.size() != xferBenchConfig::num_initiator_dev ||
            (int)devices.size() != xferBenchConfig::num_target_dev) {
            std::cerr << "Incorrect device list " << xferBenchConfig::device_list
                      << " provided for pairwise scheme " << devices.size() << "# devices"
                      << std::endl;
            return {};
        }
    } else {
        devices.push_back("all");
    }

    return devices;
}

int
xferBenchConfig::deviceGroupNum() {
    return xferBenchConfig::block_threads <= XFERBENCH_DEVICE_WARP_SIZE ?
        xferBenchConfig::block_threads :
        xferBenchConfig::block_threads / XFERBENCH_DEVICE_WARP_SIZE;
}

int
xferBenchConfig::workerNum() {
    return xferBenchConfig::use_device_api ? xferBenchConfig::deviceGroupNum() :
                                             xferBenchConfig::num_threads;
}

xferBenchIterationPlan
xferBenchConfig::iterationPlan(size_t block_size) {
    const int workers = workerNum();
    int warmup = warmup_iter / workers;
    int iterations = num_iter / workers;
    if (block_size > LARGE_BLOCK_SIZE) {
        warmup /= large_blk_iter_ftr;
        iterations /= large_blk_iter_ftr;
    }
    return {warmup, iterations, std::min(pipeline_depth, std::max(warmup, iterations))};
}

bool
xferBenchConfig::isStorageBackend() {
    return std::any_of(backend_mems.begin(), backend_mems.end(), [](nixl_mem_t m) {
        return m == FILE_SEG || m == BLK_SEG || m == OBJ_SEG;
    });
}

bool
xferBenchConfig::isObjStorageBackend() {
    return std::any_of(
        backend_mems.begin(), backend_mems.end(), [](nixl_mem_t m) { return m == OBJ_SEG; });
}

bool
xferBenchConfig::isBlkStorageBackend() {
    return std::any_of(
        backend_mems.begin(), backend_mems.end(), [](nixl_mem_t m) { return m == BLK_SEG; });
}

/**********
 * xferBench Utils
 **********/
xferBenchRT *xferBenchUtils::rt = nullptr;
std::string xferBenchUtils::dev_to_use = "";

void
xferBenchUtils::setRT(xferBenchRT *rt) {
    xferBenchUtils::rt = rt;
}

void
xferBenchUtils::setDevToUse(std::string dev) {
    dev_to_use = dev;
}

std::string
xferBenchUtils::getDevToUse() {
    return dev_to_use;
}

static void
copyVramToHost(void *host_addr, const void *device_addr, size_t len) {
    if (neuronCoreCount() > 0) {
        CHECK_NEURON_ERROR(
            neuronMemcpy(host_addr, (void *)device_addr, len, neuronMemcpyDeviceToHost),
            "nrt_tensor_read failed");
        return;
    }
#if HAVE_CUDA
    CHECK_CUDA_ERROR(cudaMemcpy(host_addr, (void *)device_addr, len, cudaMemcpyDeviceToHost),
                     "cudaMemcpy failed");
#elif HAVE_ROCM
    CHECK_HIP_ERROR(hipMemcpy(host_addr, (void *)device_addr, len, hipMemcpyDeviceToHost),
                    "hipMemcpy failed");
#else
    std::cerr << "VRAM not supported without CUDA, ROCm or Neuron" << std::endl;
    exit(EXIT_FAILURE);
#endif
}

/**
 * Check that every byte of the @a data read back for @a iov is @a value.
 * Report iov @a list : @a index as failed, and where and by how much it differs, if not.
 */
static bool
allBytesAre(const xferBenchIOV &iov, int list, int index, const void *data, uint8_t value) {
    const uint8_t *bytes = static_cast<const uint8_t *>(data);
    size_t first = 0, last = 0, count = 0;

    for (size_t i = 0; i < iov.len; ++i) {
        if (bytes[i] != value) {
            if (count++ == 0) {
                first = i;
            }
            last = i;
        }
    }
    if (count == 0) {
        return true;
    }

    std::cerr << "Consistency check failed for iov " << list << ":" << index << std::endl;
    std::cerr << "  iov addr 0x" << std::hex << iov.addr << std::dec << " len " << iov.len << ": "
              << count << " bytes differ, first at offset " << first << " (expected 0x" << std::hex
              << (int)value << ", got 0x" << (int)bytes[first] << std::dec << "), last at offset "
              << last << std::endl;
    return false;
}

// Implement GUSLI device parser (declared in utils.h) so it can be reused by both utils and worker
std::vector<GusliDeviceConfig>
parseGusliDeviceList(const std::string &device_list,
                     const std::string &security_list,
                     const std::string &dev_offset_list,
                     int num_devices) {
    std::vector<GusliDeviceConfig> devices;

    // Parse security flags
    std::vector<std::string> security_flags;
    if (!security_list.empty()) {
        std::stringstream sec_ss(security_list);
        std::string sec_flag;
        while (std::getline(sec_ss, sec_flag, ',')) {
            security_flags.push_back(sec_flag);
        }
    }

    std::vector<size_t> dev_offsets;
    if (!dev_offset_list.empty()) {
        std::stringstream dev_ss(dev_offset_list);
        std::string offset;
        while (std::getline(dev_ss, offset, ',')) {
            dev_offsets.push_back(std::stoull(offset));
        }
    }

    // For GUSLI, device_list cannot be "all" - must specify devices explicitly
    if (device_list.empty() || device_list == "all") {
        std::cerr << "Error: GUSLI backend requires explicit device_list in format 'id:type:path'"
                  << std::endl;
        std::cerr << "Example: --device_list='11:F:./store0.bin,14:K:/dev/zero,20:N:t192.168.1.100'"
                  << std::endl;
        std::cerr << "  id: Device identifier (numeric)" << std::endl;
        std::cerr << "  type: F (file), K (kernel block device), or N (networked server)"
                  << std::endl;
        std::cerr << "  path: Device path or server address (for N type, prefix with 't' for TCP "
                     "or 'u' for UDP)"
                  << std::endl;
        exit(EXIT_FAILURE);
    }

    std::stringstream ss(device_list);
    std::string device_spec;
    size_t device_count = 0;

    while (std::getline(ss, device_spec, ',')) {
        std::stringstream dev_ss(device_spec);
        std::string id_str, type_str, path;
        if (std::getline(dev_ss, id_str, ':') && std::getline(dev_ss, type_str, ':') &&
            std::getline(dev_ss, path)) {
            int device_id = std::stoi(id_str);
            char device_type = type_str[0];
            if (device_type != 'F' && device_type != 'K' && device_type != 'N') {
                std::cerr << "Invalid GUSLI device type: " << device_type
                          << ". Must be 'F' (file), 'K' (kernel device), or 'N' (networked server)"
                          << std::endl;
                exit(EXIT_FAILURE);
            }
            std::string sec_flag =
                (device_count < security_flags.size()) ? security_flags[device_count] : "sec=0x3";
            size_t offset =
                (device_count < dev_offsets.size()) ? dev_offsets[device_count] : 1048576;
            devices.push_back({device_id, device_type, path, sec_flag, offset});
            device_count++;
        } else {
            std::cerr << "Invalid GUSLI device specification: " << device_spec
                      << ". Expected format: 'id:type:path'" << std::endl;
            exit(EXIT_FAILURE);
        }
    }

    if (!security_flags.empty() && security_flags.size() != devices.size()) {
        std::cerr << "Warning: Number of security flags (" << security_flags.size()
                  << ") doesn't match number of devices (" << devices.size()
                  << "). Using 'sec=0x3' for missing entries." << std::endl;
    }

    if (!dev_offsets.empty() && dev_offsets.size() != devices.size()) {
        std::cerr << "Warning: Number of device offsets (" << dev_offsets.size()
                  << ") doesn't match number of devices (" << devices.size()
                  << "). Using 'offset=1048576' for missing entries." << std::endl;
    }

    if (num_devices > 0 && devices.size() != static_cast<size_t>(num_devices)) {
        std::cerr << "Error: Number of devices in device_list (" << devices.size()
                  << ") must match num_devices (" << num_devices << ")" << std::endl;
        exit(EXIT_FAILURE);
    }

    return devices;
}

bool
xferBenchUtils::checkConsistency(std::vector<std::vector<xferBenchIOV>> &iov_lists) {
    int i = 0, j = 0;
    static bool gusli_devmap_init = false;
    static std::vector<GusliDeviceConfig> gusli_devs;
    if (!gusli_devmap_init && xferBenchConfig::backend == XFERBENCH_BACKEND_GUSLI) {
        gusli_devs = parseGusliDeviceList(xferBenchConfig::device_list,
                                          xferBenchConfig::gusli_device_security,
                                          xferBenchConfig::gusli_device_byte_offsets,
                                          xferBenchConfig::num_initiator_dev);
        gusli_devmap_init = true;
    }
    bool pass_check_consistency = true;
    for (const auto &iov_list : iov_lists) {
        for (const auto &iov : iov_list) {
            void *addr = NULL;
            size_t len;
            uint8_t check_val = 0x00;
            bool rc = false;
            bool is_allocated = false;

            len = iov.len;

            if (xferBenchConfig::isStorageBackend()) {
                if (xferBenchConfig::op_type == XFERBENCH_OP_READ) {
                    if (xferBenchConfig::initiator_seg_type == XFERBENCH_SEG_TYPE_VRAM) {
                        if (posix_memalign(&addr, xferBenchConfig::page_size, len) != 0) {
                            std::cerr << "Failed to allocate aligned buffer of size: " << len
                                      << std::endl;
                            exit(EXIT_FAILURE);
                        }
                        is_allocated = true;
                        copyVramToHost(addr, (void *)iov.addr, len);
                    } else {
                        addr = (void *)iov.addr;
                    }
                } else if (xferBenchConfig::op_type == XFERBENCH_OP_WRITE) {
                    if (posix_memalign(&addr, xferBenchConfig::page_size, len) != 0) {
                        std::cerr << "Failed to allocate aligned buffer of size: " << len
                                  << std::endl;
                        exit(EXIT_FAILURE);
                    }
                    is_allocated = true;
                    if (xferBenchConfig::backend == XFERBENCH_BACKEND_REDIS) {
                        if (!getRedisBench(len, iov.metaInfo, addr)) {
                            std::cerr << "Failed to get Redis key: " << iov.metaInfo << std::endl;
                            exit(EXIT_FAILURE);
                        }
                    } else if (xferBenchConfig::isObjStorageBackend()) {
                        if (!xferBenchUtils::getObj(iov.metaInfo)) {
                            std::cerr << "Failed to get object: " << iov.metaInfo << std::endl;
                            exit(EXIT_FAILURE);
                        }
                        int fd = open(iov.metaInfo.c_str(), O_RDONLY);
                        if (fd < 0) {
                            std::cerr << "Failed to open downloaded file: " << iov.metaInfo
                                      << " with error: " << strerror(errno) << std::endl;
                            exit(EXIT_FAILURE);
                        }
                        ssize_t rc = pread(fd, addr, len, 0);
                        if (rc < 0) {
                            std::cerr << "Failed to read from file: " << iov.metaInfo
                                      << " with error: " << strerror(errno) << std::endl;
                        }
                        close(fd);
                        unlink(iov.metaInfo.c_str());
                    } else if (xferBenchConfig::backend == XFERBENCH_BACKEND_GUSLI) {
                        // Map device id -> path via device_list and read from the bdev at LBA
                        // offset
                        auto it = std::find_if(
                            gusli_devs.begin(), gusli_devs.end(), [&](const GusliDeviceConfig &m) {
                                return m.device_id == iov.devId;
                            });
                        if (it == gusli_devs.end()) {
                            std::cerr << "Failed to locate GUSLI device id " << iov.devId
                                      << " in device_list. Cannot validate." << std::endl;
                            exit(EXIT_FAILURE);
                        }
                        if (it->device_type != 'F' && it->device_type != 'K') {
                            std::cerr << "GUSLI device type '" << it->device_type
                                      << "' not supported for consistency validation" << std::endl;
                            exit(EXIT_FAILURE);
                        }
                        int oflags = O_RDONLY;
                        if (xferBenchConfig::storage_enable_direct) {
                            oflags |= O_DIRECT;
                        }
                        int fd = open(it->device_path.c_str(), oflags);
                        if (fd < 0) {
                            std::cerr << "Failed to open GUSLI device path: " << it->device_path
                                      << " with error: " << strerror(errno) << std::endl;
                            exit(EXIT_FAILURE);
                        }
                        ssize_t rc = pread(fd, addr, len, iov.addr);
                        if (rc < 0) {
                            std::cerr << "Failed to read from GUSLI device: " << it->device_path
                                      << " with error: " << strerror(errno) << std::endl;
                            close(fd);
                            exit(EXIT_FAILURE);
                        }
                        close(fd);
                    } else {
                        ssize_t rc = pread(iov.devId, addr, len, iov.addr);
                        if (rc < 0) {
                            std::cerr << "Failed to read from device: " << iov.devId
                                      << " with error: " << strerror(errno) << std::endl;
                            exit(EXIT_FAILURE);
                        }
                    }
                }
            } else {
                // This will be called on target process in case of write and
                // on initiator process in case of read
                if ((xferBenchConfig::op_type == XFERBENCH_OP_WRITE &&
                     xferBenchConfig::target_seg_type == XFERBENCH_SEG_TYPE_VRAM) ||
                    (xferBenchConfig::op_type == XFERBENCH_OP_READ &&
                     xferBenchConfig::initiator_seg_type == XFERBENCH_SEG_TYPE_VRAM)) {
                    addr = calloc(1, len);
                    is_allocated = true;
                    copyVramToHost(addr, (void *)iov.addr, len);
                } else if ((xferBenchConfig::op_type == XFERBENCH_OP_WRITE &&
                            xferBenchConfig::target_seg_type == XFERBENCH_SEG_TYPE_DRAM) ||
                           (xferBenchConfig::op_type == XFERBENCH_OP_READ &&
                            xferBenchConfig::initiator_seg_type == XFERBENCH_SEG_TYPE_DRAM)) {
                    addr = (void *)iov.addr;
                }
            }

            if ("WRITE" == xferBenchConfig::op_type) {
                check_val = XFERBENCH_INITIATOR_BUFFER_ELEMENT;
            } else if ("READ" == xferBenchConfig::op_type) {
                check_val = XFERBENCH_TARGET_BUFFER_ELEMENT;
            }
            rc = allBytesAre(iov, i, j, addr, check_val);
            if (true != rc) {
                pass_check_consistency = false;
            }
            // Free the addr only if is allocated here
            if (is_allocated) {
                free(addr);
            }
            j++;
        }
        i++;
    }
    if (!pass_check_consistency) {
        std::cerr << "Consistency check failed" << std::endl;
    }
    return pass_check_consistency;
}

bool
xferBenchUtils::validateTransfer(bool is_initiator,
                                 std::vector<std::vector<xferBenchIOV>> &local_lists,
                                 std::vector<std::vector<xferBenchIOV>> &remote_lists) {
    if (!xferBenchConfig::check_consistency) {
        return true;
    }

    if (is_initiator) {
        if (xferBenchConfig::op_type == XFERBENCH_OP_READ) {
            return checkConsistency(local_lists);
        } else if (xferBenchConfig::op_type == XFERBENCH_OP_WRITE) {
            if (xferBenchConfig::isStorageBackend()) {
                return checkConsistency(remote_lists);
            }
        }
    } else {
        // Target
        if (xferBenchConfig::op_type == XFERBENCH_OP_WRITE) {
            return checkConsistency(local_lists);
        }
    }

    return true;
}

void
xferBenchUtils::printStatsHeader() {
    if (IS_PAIRWISE_AND_SG() && rt->getSize() > 2) {
        // clang-format off
        std::cout << std::left
                  << std::setw(20) << "Block Size (B)"
                  << std::setw(15) << "Batch Size"
                  << std::setw(15) << "B/W (GB/Sec)"
                  << std::setw(25) << "Aggregate B/W (GB/Sec)"
                  << std::setw(20) << "Network Util (%)"
                  << std::setw(15) << "Avg Lat. (us)"
                  << std::setw(15) << "Avg Prep (us)"
                  << std::setw(15) << "P99 Prep (us)"
                  << std::setw(15) << "Avg Post (us)"
                  << std::setw(15) << "P99 Post (us)"
                  << std::setw(15) << "Avg Tx (us)"
                  << std::setw(15) << "P99 Tx (us)"
                  << std::endl;
        // clang-format on
    } else {
        // clang-format off
        std::cout << std::left
                  << std::setw(20) << "Block Size (B)"
                  << std::setw(15) << "Batch Size"
                  << std::setw(15) << "B/W (GB/Sec)"
                  << std::setw(15) << "Avg Lat. (us)"
                  << std::setw(15) << "Avg Prep (us)"
                  << std::setw(15) << "P99 Prep (us)"
                  << std::setw(15) << "Avg Post (us)"
                  << std::setw(15) << "P99 Post (us)"
                  << std::setw(15) << "Avg Tx (us)"
                  << std::setw(15) << "P99 Tx (us)"
                  << std::endl;
        // clang-format on
    }
    xferBenchConfig::printSeparator('-');
}

void
xferBenchUtils::printStats(bool is_target,
                           size_t block_size,
                           size_t batch_size,
                           xferBenchStats stats) {
    size_t total_data_transferred = 0;
    double avg_latency = 0, throughput_gb = 0;
    double totalbw = 0;

    // Targets don't participate in reduction - they have no throughput to contribute
    if (is_target && IS_PAIRWISE_AND_SG() && rt->getSize() > 2) {
        return;
    }

    const bool duration_mode = xferBenchConfig::duration_seconds > 0 ||
        stats.duration.window_end_us != 0 || !stats.duration.valid;
    double total_duration = stats.total_duration.avg();
    if (!duration_mode) {
        int total_iter = xferBenchConfig::num_iter;
        int per_thread_iter = total_iter / xferBenchConfig::workerNum();

        if (block_size > LARGE_BLOCK_SIZE) {
            total_iter /= xferBenchConfig::large_blk_iter_ftr;
            per_thread_iter /= xferBenchConfig::large_blk_iter_ftr;
        }

        total_data_transferred = ((block_size * batch_size) * total_iter); // In Bytes
        avg_latency = (total_duration / (per_thread_iter * batch_size)); // In microsec
        if (IS_PAIRWISE_AND_MG() || IS_MANY_TO_ONE_AND_MG() ||
            (IS_PAIRWISE_AND_SG() && xferBenchConfig::num_initiator_dev > 1 &&
             rt->getSize() == 1)) {
            total_data_transferred *= xferBenchConfig::num_initiator_dev; // In Bytes
            avg_latency /= xferBenchConfig::num_initiator_dev; // In microsec
        }
    }

    if (duration_mode) {
        if (!nixlbench::validDurationStats(stats.duration, xferBenchConfig::num_threads) ||
            stats.duration.latency_samples != stats.transfer_duration.count() ||
            stats.duration.post_samples != stats.post_duration.count() ||
            stats.duration.window_end_us - stats.duration.window_start_us !=
                static_cast<uint64_t>(xferBenchConfig::duration_seconds) * 1000000 ||
            stats.duration.window_start_us <
                static_cast<uint64_t>(xferBenchConfig::warmup_seconds) * 1000000) {
            throw std::invalid_argument("invalid duration-mode measurement counters/window");
        }
        total_data_transferred =
            nixlbench::completedBytes(stats.duration.measured_batches, batch_size, block_size);
        total_duration = stats.duration.window_end_us - stats.duration.window_start_us;
        // Native Avg Lat remains amortized wall time per worker/I/O, not device latency.
        avg_latency = total_duration * xferBenchConfig::num_threads /
            (stats.duration.measured_batches * batch_size);
        std::cout << "STEADY_STATE warmup_seconds=" << xferBenchConfig::warmup_seconds
                  << " workers=" << stats.duration.workers
                  << " workers_with_completions=" << stats.duration.workers_with_completions
                  << " workers_with_warmup=" << stats.duration.workers_with_warmup
                  << " measurement_seconds=" << xferBenchConfig::duration_seconds
                  << " warmup_start_us="
                  << stats.duration.window_start_us -
                static_cast<uint64_t>(xferBenchConfig::warmup_seconds) * 1000000
                  << " window_start_us=" << stats.duration.window_start_us
                  << " window_end_us=" << stats.duration.window_end_us
                  << " measured_batches=" << stats.duration.measured_batches
                  << " measured_ios=" << stats.duration.measured_batches * batch_size
                  << " measured_bytes=" << total_data_transferred
                  << " warmup_batches=" << stats.duration.warmup_batches
                  << " drain_batches=" << stats.duration.drain_batches
                  << " drain_us=" << stats.duration.drainUs()
                  << " issued_batches=" << stats.duration.issued_batches
                  << " completed_batches=" << stats.duration.completed_batches
                  << " latency_batches=" << stats.duration.latency_batches
                  << " latency_samples=" << stats.duration.latency_samples
                  << " post_samples=" << stats.duration.post_samples
                  << " post_eligible_batches=" << stats.duration.post_eligible_batches
                  << " latency_sample_limit=" << xferBenchConfig::duration_latency_samples
                  << " latency_samples_truncated="
                  << (stats.duration.latency_samples < stats.duration.latency_batches ||
                              stats.duration.post_samples < stats.duration.post_eligible_batches ?
                          1 :
                          0)
                  << " transfer_samples_truncated="
                  << (stats.duration.latency_samples < stats.duration.latency_batches ? 1 : 0)
                  << " post_samples_truncated="
                  << (stats.duration.post_samples < stats.duration.post_eligible_batches ? 1 : 0)
                  << " sum_worker_peak_batches=" << stats.duration.peak_batches << std::endl;
    }
    throughput_gb = (((double)total_data_transferred / (1000 * 1000 * 1000)) /
                     (total_duration / 1e6)); // In GB/Sec

    if (IS_PAIRWISE_AND_SG() && rt->getSize() > 2) {
        rt->reduceSumDouble(&throughput_gb, &totalbw, 0);
    } else {
        totalbw = throughput_gb;
    }

    if (IS_PAIRWISE_AND_SG() && rt->getRank() != 0) {
        return;
    }

    auto metricText = [](double value, bool available) {
        if (!available) {
            return std::string("n/a");
        }
        std::ostringstream text;
        text << std::fixed << std::setprecision(1) << value;
        return text.str();
    };
    const bool post_available = !duration_mode || stats.post_duration.count() != 0;
    const bool transfer_available = !duration_mode || stats.transfer_duration.count() != 0;
    const auto prepare_avg = metricText(stats.prepare_duration.avg(), !duration_mode);
    const auto prepare_p99 = metricText(stats.prepare_duration.p99(), !duration_mode);
    const auto post_avg = metricText(stats.post_duration.avg(), post_available);
    const auto post_p99 = metricText(stats.post_duration.p99(), post_available);
    const auto transfer_avg = metricText(stats.transfer_duration.avg(), transfer_available);
    const auto transfer_p99 = metricText(stats.transfer_duration.p99(), transfer_available);

    // Tabulate print with fixed width for each string
    if (IS_PAIRWISE_AND_SG() && rt->getSize() > 2) {
        // clang-format off
        std::cout << std::left << std::fixed << std::setprecision(6)
                  << std::setw(20) << block_size
                  << std::setw(15) << batch_size
                  << std::setw(15) << throughput_gb
                  << std::setw(25) << totalbw
                  << std::setw(20) << (totalbw / (rt->getSize() / 2 * MAXBW)) * 100
                  << std::setprecision(1)
                  << std::setw(15) << avg_latency
                  << std::setw(15) << prepare_avg
                  << std::setw(15) << prepare_p99
                  << std::setw(15) << post_avg
                  << std::setw(15) << post_p99
                  << std::setw(15) << transfer_avg
                  << std::setw(15) << transfer_p99
                  << std::endl;
        // clang-format on
    } else {
        // clang-format off
        std::cout << std::left << std::fixed << std::setprecision(6)
                  << std::setw(20) << block_size
                  << std::setw(15) << batch_size
                  << std::setw(15) << throughput_gb
                  << std::setprecision(1)
                  << std::setw(15) << avg_latency
                  << std::setw(15) << prepare_avg
                  << std::setw(15) << prepare_p99
                  << std::setw(15) << post_avg
                  << std::setw(15) << post_p99
                  << std::setw(15) << transfer_avg
                  << std::setw(15) << transfer_p99
                  << std::endl;
        // clang-format on
    }
}

bool
xferBenchUtils::debugEnabled() {
    static const bool enabled = [] {
        const char *env = std::getenv("NIXLBENCH_LOG_LEVEL");
        if (env == nullptr) {
            return false;
        }
        std::string level(env);
        std::transform(level.begin(), level.end(), level.begin(), [](unsigned char c) {
            return static_cast<char>(std::toupper(c));
        });
        return level == "DEBUG" || level == "TRACE";
    }();
    return enabled;
}

std::string
xferBenchUtils::buildAwsCredentials() {
    std::string env_setup = "";

    if (!xferBenchConfig::obj_access_key.empty()) {
        env_setup += "AWS_ACCESS_KEY_ID=" + xferBenchConfig::obj_access_key + " ";
    }
    if (!xferBenchConfig::obj_secret_key.empty()) {
        env_setup += "AWS_SECRET_ACCESS_KEY=" + xferBenchConfig::obj_secret_key + " ";
    }
    if (!xferBenchConfig::obj_session_token.empty()) {
        env_setup += "AWS_SESSION_TOKEN=" + xferBenchConfig::obj_session_token + " ";
    }
    if (!xferBenchConfig::obj_region.empty()) {
        env_setup += "AWS_DEFAULT_REGION=" + xferBenchConfig::obj_region + " ";
    }

    return env_setup;
}

bool
xferBenchUtils::putRedis(size_t buffer_size, const std::string &key) {
    if (buffer_size == 0) {
        std::cerr << "Invalid Redis seed size: 0" << std::endl;
        return false;
    }

    const std::string filename = "/tmp/" + key;
    int fd = createFile(buffer_size, filename);
    if (fd < 0) {
        return false;
    }

    const std::string cmd =
        buildRedisCliPrefix() + " -x SET " + shellQuote(key) + " < " + shellQuote(filename);
    bool ok = runRedisCli(cmd, "Seeding Redis key for READ: " + key);
    cleanupFile(fd, filename);
    return ok;
}

bool
xferBenchUtils::putObj(size_t buffer_size, const std::string &name) {
    if (xferBenchConfig::backend == XFERBENCH_BACKEND_INFINIA) {
        // INFINIA backends don't need external CLI put
        return true;
    }
    if (xferBenchConfig::backend == XFERBENCH_BACKEND_OBJ) {
        return putObjS3(buffer_size, name);
    } else if (xferBenchConfig::backend == XFERBENCH_BACKEND_AZURE_BLOB) {
        return putObjAzure(buffer_size, name);
    } else if (xferBenchConfig::backend == XFERBENCH_BACKEND_DAOS) {
        return putObjDaos(buffer_size, name);
    } else {
        std::cerr << "Error: putObj called with unsupported object storage backend: "
                  << xferBenchConfig::backend << std::endl;
        return false;
    }
}

bool
xferBenchUtils::getObj(const std::string &name) {
    if (xferBenchConfig::backend == XFERBENCH_BACKEND_INFINIA) {
        // INFINIA backends don't need external CLI get
        return true;
    }
    if (xferBenchConfig::backend == XFERBENCH_BACKEND_OBJ) {
        return getObjS3(name);
    } else if (xferBenchConfig::backend == XFERBENCH_BACKEND_AZURE_BLOB) {
        return getObjAzure(name);
    } else if (xferBenchConfig::backend == XFERBENCH_BACKEND_DAOS) {
        return getObjDaos(name);
    } else {
        std::cerr << "Error: getObj called with unsupported object storage backend: "
                  << xferBenchConfig::backend << std::endl;
        return false;
    }
}

bool
xferBenchUtils::rmObj(const std::string &name) {
    if (xferBenchConfig::backend == XFERBENCH_BACKEND_INFINIA) {
        return true;
    }
    // REDIS uses OBJ_SEG for remote addressing, but cleanup is not S3/Azure CLI-based.
    // Bench keys are ephemeral; skip explicit delete (same as prior DRAM_SEG teardown).
    if (xferBenchConfig::backend == XFERBENCH_BACKEND_REDIS) {
        return true;
    }
    // WQS exposes no NIXL delete operation; benchmark keys remain for storage eviction.
    if (xferBenchConfig::backend == XFERBENCH_BACKEND_WQS) {
        return true;
    }
    if (xferBenchConfig::backend == XFERBENCH_BACKEND_OBJ) {
        return rmObjS3(name);
    } else if (xferBenchConfig::backend == XFERBENCH_BACKEND_AZURE_BLOB) {
        return rmObjAzure(name);
    } else if (xferBenchConfig::backend == XFERBENCH_BACKEND_DAOS) {
        return rmObjDaos(name);
    } else {
        std::cerr << "Error: rmObj called with unsupported object storage backend: "
                  << xferBenchConfig::backend << std::endl;
        return false;
    }
}

bool
xferBenchUtils::putObjS3(size_t buffer_size, const std::string &name) {
    std::string filename = "/tmp/" + name;
    int fd = createFile(buffer_size, filename);
    if (fd < 0) {
        return false;
    }

    std::string bucket_name = xferBenchConfig::obj_bucket_name;
    if (bucket_name.empty()) {
        std::cerr << "Error: Invalid bucket name for S3 object put" << std::endl;
        close(fd);
        unlink(filename.c_str());
        return false;
    }
    std::string aws_cmd = "aws s3 cp " + filename + " s3://" + bucket_name;
    if (!xferBenchConfig::obj_endpoint_override.empty()) {
        aws_cmd +=
            " --checksum-algorithm SHA256 --endpoint-url " + xferBenchConfig::obj_endpoint_override;
    }

    if (!debugEnabled()) {
        aws_cmd += " --only-show-errors";
    }
    std::string full_cmd = buildAwsCredentials() + aws_cmd;
    if (debugEnabled()) {
        std::cout << "Putting S3 object: " << name << " in bucket: " << bucket_name
                  << " (size: " << buffer_size << " bytes)" << std::endl;
    }

    int result = system(full_cmd.c_str());
    if (result != 0) {
        std::cerr << "Failed to put S3 object " << name << " in bucket " << bucket_name
                  << " (exit code: " << result << ")" << std::endl;
        cleanupFile(fd, filename);
        return false;
    }

    cleanupFile(fd, filename);
    return true;
}

bool
xferBenchUtils::getObjS3(const std::string &name) {
    std::string bucket_name = xferBenchConfig::obj_bucket_name;
    if (bucket_name.empty()) {
        std::cerr << "Error: Invalid bucket name for S3 object get" << std::endl;
        return false;
    }
    std::string aws_cmd = "aws s3 cp s3://" + bucket_name + "/" + name + " " + name;
    if (!xferBenchConfig::obj_endpoint_override.empty()) {
        aws_cmd += " --endpoint-url " + xferBenchConfig::obj_endpoint_override;
    }

    if (!debugEnabled()) {
        aws_cmd += " --only-show-errors";
    }
    std::string full_cmd = buildAwsCredentials() + aws_cmd;
    if (debugEnabled()) {
        std::cout << "Getting S3 object: " << name << " from bucket: " << bucket_name << std::endl;
    }

    int result = system(full_cmd.c_str());
    if (result != 0) {
        std::cerr << "Failed to get S3 object " << name << " from bucket " << bucket_name
                  << " (exit code: " << result << ")" << std::endl;
        return false;
    }

    return true;
}

bool
xferBenchUtils::rmObjS3(const std::string &name) {
    std::string bucket_name = xferBenchConfig::obj_bucket_name;
    if (bucket_name.empty()) {
        std::cerr << "Error: Invalid bucket name for S3 object get" << std::endl;
        return false;
    }

    std::string aws_cmd = "aws s3 rm s3://" + bucket_name + "/" + name;
    if (!xferBenchConfig::obj_endpoint_override.empty()) {
        aws_cmd += " --endpoint-url " + xferBenchConfig::obj_endpoint_override;
    }

    if (!debugEnabled()) {
        aws_cmd += " --only-show-errors";
    }
    std::string full_cmd = buildAwsCredentials() + aws_cmd;
    if (debugEnabled()) {
        std::cout << "Removing S3 object: " << name << " from bucket: " << bucket_name << std::endl;
    }

    int result = system(full_cmd.c_str());
    if (result != 0) {
        std::cerr << "Warning: Failed to remove S3 object " << name << " from bucket "
                  << bucket_name << " (exit code: " << result << ")" << std::endl;
        return false;
    }
    return true;
}

static bool
getDaosObjectPath(const std::string &name, std::filesystem::path &path) {
    if (xferBenchConfig::daos_mount_path.empty()) {
        std::cerr << "DAOS object setup requires --daos_mount_path" << std::endl;
        return false;
    }

    std::filesystem::path object_name(name);
    if (name.empty() || object_name.is_absolute() || object_name.has_parent_path()) {
        std::cerr << "Invalid DAOS benchmark object name: " << name << std::endl;
        return false;
    }

    path = std::filesystem::path(xferBenchConfig::daos_mount_path) / object_name;
    return true;
}

bool
xferBenchUtils::putObjDaos(size_t buffer_size, const std::string &name) {
    std::filesystem::path path;
    if (!getDaosObjectPath(name, path)) {
        return false;
    }

    int fd = createFile(buffer_size, path.string());
    if (fd < 0) {
        return false;
    }
    close(fd);
    return true;
}

bool
xferBenchUtils::getObjDaos(const std::string &name) {
    std::filesystem::path path;
    if (!getDaosObjectPath(name, path)) {
        return false;
    }

    int source_fd = open(path.c_str(), O_RDONLY);
    if (source_fd < 0) {
        std::cerr << "Failed to open DAOS object " << path << ": " << strerror(errno) << std::endl;
        return false;
    }
    int destination_fd = open(name.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (destination_fd < 0) {
        std::cerr << "Failed to create local validation file " << name << ": " << strerror(errno)
                  << std::endl;
        close(source_fd);
        return false;
    }

    std::vector<char> buffer(1 << 20);
    bool success = true;
    while (success) {
        ssize_t bytes_read = read(source_fd, buffer.data(), buffer.size());
        if (bytes_read == 0) {
            break;
        }
        if (bytes_read < 0) {
            if (errno == EINTR) {
                continue;
            }
            std::cerr << "Failed to read DAOS object " << path << ": " << strerror(errno)
                      << std::endl;
            success = false;
            break;
        }

        ssize_t offset = 0;
        while (offset < bytes_read) {
            ssize_t bytes_written =
                write(destination_fd, buffer.data() + offset, bytes_read - offset);
            if (bytes_written < 0 && errno == EINTR) {
                continue;
            }
            if (bytes_written <= 0) {
                std::cerr << "Failed to write local validation file " << name << ": "
                          << strerror(errno) << std::endl;
                success = false;
                break;
            }
            offset += bytes_written;
        }
    }

    close(destination_fd);
    close(source_fd);
    if (!success) {
        unlink(name.c_str());
    }
    return success;
}

bool
xferBenchUtils::rmObjDaos(const std::string &name) {
    if (xferBenchConfig::daos_mount_path.empty()) {
        std::cerr << "Warning: --daos_mount_path is not set; leaving DAOS object " << name
                  << " in place" << std::endl;
        return true;
    }

    std::filesystem::path path;
    if (!getDaosObjectPath(name, path)) {
        return false;
    }
    if (unlink(path.c_str()) != 0 && errno != ENOENT) {
        std::cerr << "Failed to remove DAOS object " << path << ": " << strerror(errno)
                  << std::endl;
        return false;
    }
    return true;
}

int
xferBenchUtils::createFile(size_t buffer_size, const std::string &filename) {
    int fd = open(filename.c_str(), O_RDWR | O_CREAT, 0744);
    if (fd < 0) {
        std::cerr << "Failed to open file: " << filename << " with error: " << strerror(errno)
                  << std::endl;
        return -1;
    }
    // Create buffer filled with XFERBENCH_TARGET_BUFFER_ELEMENT
    void *buf = (void *)malloc(buffer_size);
    if (!buf) {
        std::cerr << "Failed to allocate " << buffer_size << " bytes of memory" << std::endl;
        close(fd);
        return -1;
    }
    memset(buf, XFERBENCH_TARGET_BUFFER_ELEMENT, buffer_size);
    int rc = pwrite(fd, buf, buffer_size, 0);
    if (rc < 0) {
        std::cerr << "Failed to write to file: " << fd << " with error: " << strerror(errno)
                  << std::endl;
        free(buf);
        close(fd);
        return -1;
    }
    free(buf);
    return fd;
}

void
xferBenchUtils::cleanupFile(const int fd, const std::string &filename) {
    close(fd);
    unlink(filename.c_str());
}

bool
xferBenchUtils::putObjAzure(size_t buffer_size, const std::string &name) {
    std::string filename = "/tmp/" + name;
    int fd = createFile(buffer_size, filename);
    if (fd < 0) {
        return false;
    }

    std::string az_cli_params = buildCommonAzCliBlobParams(name);
    if (az_cli_params.empty()) {
        return false;
    }
    std::string full_cmd = "az storage blob upload " + az_cli_params + " -f " + filename;
    std::cout << "Putting Azure blob: " << name << std::endl;

    int result = system(full_cmd.c_str());
    if (result != 0) {
        std::cerr << "Warning: Failed to put Azure blob " << name << " (exit code: " << result
                  << ")" << std::endl;
        cleanupFile(fd, filename);
        return false;
    }

    cleanupFile(fd, filename);
    return true;
}

bool
xferBenchUtils::getObjAzure(const std::string &name) {
    std::string az_cli_params = buildCommonAzCliBlobParams(name);
    if (az_cli_params.empty()) {
        return false;
    }
    std::string full_cmd = "az storage blob download " + az_cli_params + " -f " + name;
    std::cout << "Getting Azure blob: " << name << std::endl;

    int result = system(full_cmd.c_str());
    if (result != 0) {
        std::cerr << "Warning: Failed to get Azure blob " << name << " (exit code: " << result
                  << ")" << std::endl;
        return false;
    }
    return true;
}

bool
xferBenchUtils::rmObjAzure(const std::string &name) {
    std::string az_cli_params = buildCommonAzCliBlobParams(name);
    if (az_cli_params.empty()) {
        return false;
    }
    std::string full_cmd = "az storage blob delete " + az_cli_params;
    std::cout << "Removing Azure blob: " << name << std::endl;

    int result = system(full_cmd.c_str());
    if (result != 0) {
        std::cerr << "Warning: Failed to remove Azure blob " << name << " (exit code: " << result
                  << ")" << std::endl;
        return false;
    }
    return true;
}

std::string
xferBenchUtils::buildCommonAzCliBlobParams(const std::string &blob_name) {
    std::string account_url = xferBenchConfig::azure_blob_account_url;
    std::string connection_string = xferBenchConfig::azure_blob_connection_string;

    std::string container_name = xferBenchConfig::azure_blob_container_name;
    if (container_name.empty()) {
        std::cerr << "Error: Invalid Azure Storage container name" << std::endl;
        return "";
    }

    if (!connection_string.empty()) {
        return "--connection-string '" + connection_string + "' --container-name " +
            container_name + " --name " + blob_name + " --output none";
    } else if (!account_url.empty()) {
        return "--blob-url " + account_url + "/" + container_name + "/" + blob_name +
            " --auth-mode login  --output none";
    } else {
        std::cerr << "Error: Either Azure Storage account URL or connection string must be provided"
                  << std::endl;
        return "";
    }
}

/*
 * xferMetricStats
 */

double
xferMetricStats::min() const {
    if (samples.empty()) {
        return 0;
    }
    return *std::min_element(samples.begin(), samples.end());
}

double
xferMetricStats::max() const {
    if (samples.empty()) {
        return 0;
    }
    return *std::max_element(samples.begin(), samples.end());
}

double
xferMetricStats::avg() const {
    if (samples.empty()) {
        return 0;
    }
    return std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
}

// Nearest-rank percentile: the sorted sample at index ceil(pct * n / 100) - 1, in integer math so
// that e.g. p90 of 10 samples is the 9th, not the max (same definition as kvbench).
double
xferMetricStats::nearestRank(size_t pct) {
    if (samples.empty()) {
        return 0;
    }
    std::sort(samples.begin(), samples.end());
    const size_t n = samples.size();
    const size_t rank = (pct * n + 99) / 100;
    return samples[std::min(std::max<size_t>(rank, 1), n) - 1];
}

double
xferMetricStats::p90() {
    return nearestRank(90);
}

double
xferMetricStats::p95() {
    return nearestRank(95);
}

double
xferMetricStats::p99() {
    return nearestRank(99);
}

void
xferMetricStats::add(double value) {
    samples.push_back(value);
}

void
xferMetricStats::add(const xferMetricStats &other) {
    samples.insert(samples.end(), other.samples.begin(), other.samples.end());
}

void
xferMetricStats::reserve(size_t n) {
    samples.reserve(n);
}

void
xferMetricStats::preallocate(size_t n) {
    samples.resize(n);
    // Volatile stores ensure that allocation and first-touch faults cannot be
    // optimized into the timed phase. One store per 4 KiB plus the last entry covers 4 KiB and
    // larger pages.
    volatile double *data = samples.data();
    for (size_t i = 0; i < n; i += 4096 / sizeof(double)) {
        data[i] = 0;
    }
    if (n != 0) {
        data[n - 1] = 0; // Also touch the final page of an unaligned allocation.
    }
    samples.clear();
}

size_t
xferMetricStats::count() const {
    return samples.size();
}

void
xferMetricStats::clear() {
    samples.clear();
}

/*
 * xferBenchStats
 */

void
xferBenchStats::clear() {
    duration = {};
    total_duration.clear();
    prepare_duration.clear();
    post_duration.clear();
    transfer_duration.clear();
}

void
xferBenchStats::add(const xferBenchStats &other) {
    duration.add(other.duration);
    total_duration.add(other.total_duration);
    prepare_duration.add(other.prepare_duration);
    post_duration.add(other.post_duration);
    transfer_duration.add(other.transfer_duration);
}

void
xferBenchStats::reserve(size_t n) {
    total_duration.reserve(n);
    prepare_duration.reserve(n);
    post_duration.reserve(n);
    transfer_duration.reserve(n);
}

/*
 * xferBenchTimer
 */

xferBenchTimer::xferBenchTimer() : start_(nixlTime::getUs()) {}

nixlTime::us_t
xferBenchTimer::lap() {
    nixlTime::us_t now = nixlTime::getUs();
    nixlTime::us_t duration = now - start_;
    start_ = now;
    return duration;
}
