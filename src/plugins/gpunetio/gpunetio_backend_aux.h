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

#ifndef GPUNETIO_BACKEND_AUX_H
#define GPUNETIO_BACKEND_AUX_H

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstring>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <system_error>
#include <thread>
#include <vector>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <sys/ioctl.h>
#include <net/if.h>

#include <infiniband/verbs.h>
#include <infiniband/mlx5dv.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <doca_ctx.h>
#include <doca_dev.h>
#include <doca_error.h>
#include <doca_log.h>
#include <doca_verbs.h>
#include <doca_version.h>
#include <doca_verbs_bridge.h>
#include <doca_rdma_bridge.h>
#include <doca_gpunetio.h>
#include <doca_gpunetio_verbs_def.h>

#include "verbs/verbs.h"
#include "backend/backend_engine.h"
#include "nixl.h"

// Local includes
#include "common/nixl_time.h"
#include "gpunetio_oob_endpoint.h"

namespace nixl::gpunetio {

inline constexpr uint32_t maxNativeQps = 32;

#ifdef NIXL_GPUNETIO_DEVICE_API_HOST
inline constexpr uint32_t defaultNativeQps = 1;
#else
inline constexpr uint32_t defaultNativeQps = 0;
#endif

/** Device GET QPs per peer; 0 creates none and disables device GET. */
inline uint32_t
parseNativeQps(std::string_view value) {
    if (value.empty()) {
        return defaultNativeQps;
    }
    uint32_t count = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), count);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size() ||
        count > maxNativeQps) {
        throw std::invalid_argument("native_qp_count must be an integer in [0, 32]");
    }
    return count;
}

inline bool
parseNativeChannel(std::string_view value, uint32_t count, uint32_t &channel) {
    channel = 0;
    if (value.empty()) {
        return count != 0;
    }
    constexpr std::string_view prefix = "native_channel=";
    if (value.substr(0, prefix.size()) != prefix) {
        return false;
    }
    value.remove_prefix(prefix.size());
    const auto result = std::from_chars(value.data(), value.data() + value.size(), channel);
    return result.ec == std::errc{} && result.ptr == value.data() + value.size() && channel < count;
}

struct readRange {
    uintptr_t localAddr;
    uintptr_t remoteAddr;
    size_t size;
    uint32_t localKey;
    uint32_t remoteKey;
};

/** Merge only adjacent same-key ranges whose combined READ fits the SDK length limit. */
inline bool
canCoalesceRead(const readRange &previous, const readRange &next, size_t max_read_size) {
    return previous.size <= max_read_size && next.size <= max_read_size - previous.size &&
        previous.localAddr <= std::numeric_limits<uintptr_t>::max() - previous.size &&
        previous.remoteAddr <= std::numeric_limits<uintptr_t>::max() - previous.size &&
        previous.localAddr + previous.size == next.localAddr &&
        previous.remoteAddr + previous.size == next.remoteAddr &&
        previous.localKey == next.localKey && previous.remoteKey == next.remoteKey;
}

inline bool
canPairWrite(uintptr_t address,
             size_t length,
             uint32_t key,
             uintptr_t next_address,
             size_t next_length,
             uint32_t next_key,
             size_t remaining,
             size_t max_length) {
    // The final descriptor may carry an arrival marker; never fold it into a pair.
    return remaining > 2 && length != 0 && next_length != 0 && key == next_key &&
        next_address >= address && next_address - address == length &&
        next_length <= std::numeric_limits<uintptr_t>::max() - next_address &&
        next_length <= max_length && length <= max_length - next_length;
}

struct stridedWritePlan {
    uint32_t rows;
    uint32_t itemSize;
    uint32_t localStride;
    uint32_t remoteStride;
};

inline constexpr std::string_view stridedWriteParamPrefix = "gpunetio_strided_write_v1=";

inline std::optional<stridedWritePlan>
parseStridedWritePlan(std::string_view text) {
    if (!text.starts_with(stridedWriteParamPrefix)) {
        return std::nullopt;
    }
    text.remove_prefix(stridedWriteParamPrefix.size());
    std::array<uint32_t, 4> values{};
    for (size_t i = 0; i < values.size(); ++i) {
        const size_t comma = text.find(',');
        const auto part = text.substr(0, comma);
        const auto result = std::from_chars(part.data(), part.data() + part.size(), values[i]);
        if (part.empty() || result.ec != std::errc{} || result.ptr != part.data() + part.size() ||
            values[i] == 0 || (i + 1 < values.size()) != (comma != std::string_view::npos)) {
            throw std::invalid_argument("Invalid GPUNETIO strided WRITE geometry");
        }
        if (comma != std::string_view::npos) {
            text.remove_prefix(comma + 1);
        }
    }
    return stridedWritePlan{values[0], values[1], values[2], values[3]};
}

inline bool
stridedSpanCovered(uintptr_t address,
                   size_t rows,
                   size_t itemSize,
                   size_t rowStrideBytes,
                   uintptr_t mrAddress,
                   size_t mrSize) {
    const auto max = std::numeric_limits<size_t>::max();
    if (rows == 0 || itemSize == 0 || rowStrideBytes < itemSize || address < mrAddress ||
        rows - 1 > (max - itemSize) / rowStrideBytes) {
        return false;
    }
    const size_t span = (rows - 1) * rowStrideBytes + itemSize;
    const size_t offset = address - mrAddress;
    return span <= std::numeric_limits<uintptr_t>::max() - address && offset <= mrSize &&
        span <= mrSize - offset;
}

/** WQEs for one descriptor: a WQE carries at most the SDK transfer limit, and at least one. */
inline uint64_t
descriptorWqeCount(size_t length) {
    constexpr size_t max_length = DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE;
    return length <= max_length ? 1 : length / max_length + (length % max_length != 0 ? 1 : 0);
}

} // namespace nixl::gpunetio

constexpr uint32_t RDMA_SEND_QUEUE_SIZE = 2048;
constexpr uint32_t RDMA_RECV_QUEUE_SIZE = (RDMA_SEND_QUEUE_SIZE * 2);
constexpr uint32_t DOCA_POST_STREAM_NUM = 4;
constexpr uint32_t DOCA_XFER_REQ_SIZE = 512;
constexpr uint32_t DOCA_XFER_REQ_MAX = 32;
constexpr uint32_t DOCA_XFER_REQ_MASK = (DOCA_XFER_REQ_MAX - 1);
constexpr uint32_t DOCA_STRIDED_WRITE_RUNS = 16;
// A compact WRITE with contiguous remote rows gathers up to this many rows into one WQE: 14 data
// segments plus the control and remote-address segments fill four 64-byte WQE basic blocks.
constexpr uint32_t DOCA_STRIDED_MAX_ROWS_PER_WQE = 14;
// Without one CQE per slot (GPUNETIO kernels built below SM90) a compact WQE must fit one 64-byte
// BB so its CQE ordinal matches its BB index: two rows.
constexpr uint32_t DOCA_STRIDED_ONE_BB_ROWS_PER_WQE = 2;

namespace nixl::gpunetio {

struct compactRowsOption {
    uint32_t rows = DOCA_STRIDED_ONE_BB_ROWS_PER_WQE;
    bool useDefault = true;
};

inline compactRowsOption
parseCompactRows(std::string_view value) {
    if (value.empty()) {
        return {};
    }
    if (value == "auto") {
        return {0, false};
    }
    uint32_t rows = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), rows);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || rows == 0 ||
        rows > DOCA_STRIDED_MAX_ROWS_PER_WQE) {
        throw std::invalid_argument("strided_rows_per_wqe must be auto or an integer in [1, 14]");
    }
    return {rows, false};
}

// Zero reports an unsupported device or an unsupported explicit request.
constexpr uint32_t
compactSendSges(uint32_t requested_rows, uint32_t device_max_sges) {
    if (device_max_sges < DOCA_STRIDED_ONE_BB_ROWS_PER_WQE ||
        requested_rows > DOCA_STRIDED_MAX_ROWS_PER_WQE ||
        (requested_rows != 0 && requested_rows > device_max_sges)) {
        return 0;
    }
    const uint32_t rows = requested_rows == 0 ?
        std::min(DOCA_STRIDED_MAX_ROWS_PER_WQE, device_max_sges) :
        requested_rows;
    return std::max(DOCA_STRIDED_ONE_BB_ROWS_PER_WQE, rows);
}

// Device SGE capacity screens the default; QP creation validates maximum WQE bytes.
constexpr uint32_t
resolveCompactSendSges(compactRowsOption option, bool sparse, uint32_t device_max_sges) {
    uint32_t rows = DOCA_STRIDED_ONE_BB_ROWS_PER_WQE;
    if (sparse) {
        rows = option.useDefault ?
            (device_max_sges >= DOCA_STRIDED_MAX_ROWS_PER_WQE ? DOCA_STRIDED_MAX_ROWS_PER_WQE :
                                                                DOCA_STRIDED_ONE_BB_ROWS_PER_WQE) :
            option.rows;
    }
    return compactSendSges(rows, device_max_sges);
}

constexpr bool
canRetryDefaultCompactQp(bool use_default,
                         bool first_peer,
                         uint32_t sges,
                         doca_error_t status,
                         bool rollback_complete) {
    return use_default && first_peer && sges == DOCA_STRIDED_MAX_ROWS_PER_WQE &&
        status == DOCA_ERROR_INVALID_VALUE && rollback_complete;
}

constexpr uint32_t
sendWqeBbs(uint32_t send_sges) {
    return (2 + send_sges + 3) / 4;
}

// DOCA aligns each maximum-size WQE to 64 bytes, then rounds the whole SQ
// allocation to a power of two. A power-of-two BB budget stays fixed for 1–4 BB WQEs.
constexpr uint32_t
sendWrCapacity(uint32_t sq_bbs, uint32_t send_sges) {
    return send_sges == 0 ? 0 : sq_bbs / sendWqeBbs(send_sges);
}

} // namespace nixl::gpunetio

// A slot reserves at most 511 payload WQEs, a tail and an ordered SEND.
static_assert(uint64_t{DOCA_XFER_REQ_SIZE - 1} * ((2 + DOCA_STRIDED_MAX_ROWS_PER_WQE + 3) / 4) +
                  2 <=
              RDMA_SEND_QUEUE_SIZE);
constexpr uint32_t DOCA_ENG_MAX_CONN = 20;
constexpr uint32_t VERBS_TEST_HOP_LIMIT = 255;

#define MAX(a, b) (((a) > (b)) ? (a) : (b))
#define DOCA_RDMA_SERVER_ADDR_LEN \
    (MAX(MAX(DOCA_DEVINFO_IPV4_ADDR_SIZE, DOCA_DEVINFO_IPV6_ADDR_SIZE), DOCA_GID_BYTE_LENGTH))
// Pre-fill the whole recv queue with notif once
constexpr uint32_t DOCA_MAX_NOTIF_INFLIGHT = RDMA_RECV_QUEUE_SIZE;
constexpr uint32_t DOCA_MAX_NOTIF_MESSAGE_SIZE = 8192;
constexpr time_t DOCA_OOB_SOCKET_TIMEOUT_SEC = 10;
constexpr uint32_t DOCA_NOTIF_NULL = 0xFFFFFFFF;

#ifndef ACCESS_ONCE
#define ACCESS_ONCE(x) (*(volatile uint8_t *)&(x))
#endif

struct docaSlotDesc {
    uintptr_t lbuf[DOCA_XFER_REQ_SIZE];
    uintptr_t rbuf[DOCA_XFER_REQ_SIZE];
    size_t size[DOCA_XFER_REQ_SIZE];
    uint32_t lkey[DOCA_XFER_REQ_SIZE];
    uint32_t rkey[DOCA_XFER_REQ_SIZE];
    uint16_t num;
    uint32_t conn_idx;
    uint32_t has_notif_msg_idx;
    uint32_t msg_sz;
    // Ordinary slots signal every WQE; compact slots with sparseCqes signal only the last data WQE
    // and the ordered notification SEND. dataCqe and notifCqe number those CQEs in the order the SQ
    // produces them; dataEnd and notifEnd are the SQ indexes just past each WQE, up to which the SQ
    // is free once its CQE arrives.
    uint64_t dataCqe;
    uint64_t dataEnd;
    // SQ indexes of the slot's first and last data WQEs, in 64-byte basic blocks. A failed sparse
    // slot makes the NIC emit an error or flush CQE for every later WQE, including ones without
    // CQ_UPDATE; the progress kernel drains that range through dataLast (and the ordered SEND at
    // dataEnd) before another slot is polled. Ordinary dense slots keep one CQE per WQE and do not
    // drain.
    uint64_t dataStart;
    uint64_t dataLast;
    uint64_t notifCqe;
    uint64_t notifEnd;
    bool orderedNotif;
    bool dataFailed;
    uintptr_t lbuf_notif;
    uint32_t lkey_notif;
    nixl_xfer_op_t backendOp; /* Needed only in case of GPU device transfer */
    doca_gpu_dev_verbs_qp *qp_data;
    doca_gpu_dev_verbs_qp *qp_notif;
    struct docaQpProgress *qp_progress;
    uint32_t wait_completion_mask;
    uint32_t posting_ctas_done;
    uint8_t has_two_sge;
    // Set only for compact WRITE slots gathering more than DOCA_STRIDED_ONE_BB_ROWS_PER_WQE rows.
    uint8_t sparseCqes;
    // Keep optional fields last so one-SGE requests need not publish them.
    uintptr_t lbuf2[DOCA_XFER_REQ_SIZE];
    size_t size2[DOCA_XFER_REQ_SIZE];
    uint32_t lkey2[DOCA_XFER_REQ_SIZE];
    uint8_t num_sge[DOCA_XFER_REQ_SIZE];
};

struct docaStripedWriteLaunch {
    uint32_t count;
    uint32_t positions[DOCA_XFER_REQ_MAX];
    uint32_t owners[DOCA_XFER_REQ_MAX];
};

struct docaStridedWriteRun {
    uintptr_t localAddress;
    uintptr_t remoteAddress;
    uint32_t localKey;
    uint32_t remoteKey;
};

struct docaStridedWriteLaunch {
    docaStridedWriteRun runs[DOCA_STRIDED_WRITE_RUNS];
    uint32_t count;
    uint32_t rows;
    uint32_t itemSize;
    // Rows gathered into one WQE; above 1 only when the remote rows are contiguous.
    uint32_t rowsPerWqe;
    // One CQE per slot is used when rowsPerWqe exceeds DOCA_STRIDED_ONE_BB_ROWS_PER_WQE.
    uint8_t sparseCqes;
    size_t localStrideBytes;
    size_t remoteStrideBytes;
    uintptr_t tailLocal;
    uintptr_t tailRemote;
    uint32_t tailLocalKey;
    uint32_t tailRemoteKey;
    uint32_t tailSize;
};

enum docaSlotState : uint32_t {
    DOCA_XFER_STATE_PREPARED = 1,
    DOCA_XFER_STATE_COMPLETE,
    DOCA_XFER_STATE_ERROR,
};

struct docaQpProgress {
    // Keep SQ credit checking and posting ordered while waits remain cancellable.
    int data_producer_lock;
    uint32_t owner;
    // CQE numbers handed out so far, under data_producer_lock: only signaled WQEs produce a CQE.
    uint64_t cqeReserved;
    // SQ index, in 64-byte WQE basic blocks, up to which every WQE has completed.
    uint64_t sqDone;
};

struct docaHostState {
    uint32_t failed;
    uint32_t slot[DOCA_XFER_REQ_MAX];
    // Set by kernel_progress's warmup: 1 if the device code supports one CQE per slot (SM90+).
    uint32_t sparseCqes;
};

static_assert(DOCA_XFER_REQ_MAX > 0 && DOCA_XFER_REQ_MAX <= 32 &&
                  (DOCA_XFER_REQ_MAX & (DOCA_XFER_REQ_MAX - 1)) == 0,
              "GPUNETIO progress requires a power-of-two ring with at most 32 slots");

struct docaGpuState {
    // Host requests EXIT at teardown; either side can latch ABORT on failure.
    uint32_t control;
    uint32_t inflight;
    // Posting publishes a slot only to its assigned owner; retirement clears it before host DONE.
    uint32_t ownerActive[4];
    uint32_t ownerCount; // Immutable after host initialization; one keeps the main fast path.
    // Only the host writes it: nonzero makes the progress kernel return between iterations, and a
    // relaunch resumes from the state kept in GPU memory.
    uint32_t pause;
};

constexpr uint32_t DOCA_GPU_EXIT = 1U;
constexpr uint32_t DOCA_GPU_ABORT = 2U;

struct nixlDocaNotif {
    uint32_t elems_num;
    uint32_t elems_size;
    uint8_t *send_addr = nullptr;
    std::unique_ptr<nixl::doca::verbs::mr> send_mr;
    uint8_t *recv_addr = nullptr;
    std::atomic<uint32_t> recv_pi;
    std::unique_ptr<nixl::doca::verbs::mr> recv_mr;
    // Send buffers not owned by a prepared request or by a genNotif() in progress.
    std::mutex send_lock;
    std::vector<uint32_t> send_free;

    /** Own a send buffer until releaseSendSlot(); false when every buffer is owned. */
    bool
    acquireSendSlot(uint32_t &slot) {
        std::lock_guard<std::mutex> lock(send_lock);
        if (send_free.empty()) {
            return false;
        }
        slot = send_free.back();
        send_free.pop_back();
        return true;
    }

    void
    releaseSendSlot(uint32_t slot) {
        std::lock_guard<std::mutex> lock(send_lock);
        send_free.push_back(slot);
    }
};

struct docaNotif {
    doca_gpu_dev_verbs_qp *qp_gpu;
    uint32_t msg_lkey;
    uintptr_t msg_buf;
    size_t msg_size;
    uint32_t msg_num;
    docaQpProgress *qpProgress; // Shared SQ reservation protection in ordered mode.
    uint32_t consumed; // Low32 CPU-consumed receive count; independent of the CQ cursor.
};

class nixlDocaConnection : public nixlBackendConnMD {
private:
    std::string remoteAgent;
    volatile bool connected;

public:
    friend class nixlDocaEngine;
};

// A private metadata has to implement get, and has all the metadata
class nixlDocaPrivateMetadata : public nixlBackendMD {
private:
    std::shared_ptr<nixl::doca::verbs::mr> mr;
    uint32_t devId = 0;
    bool peerGpu = false; // VRAM owned by a GPU other than the engine's
    nixl_blob_t remoteMrStr;

public:
    nixlDocaPrivateMetadata() : nixlBackendMD(true) {}

    ~nixlDocaPrivateMetadata() {}

    std::string
    get() const {
        return remoteMrStr;
    }

    friend class nixlDocaEngine;
};

// A public metadata has to implement put, and only has the remote metadata
class nixlDocaPublicMetadata : public nixlBackendMD {

public:
    std::unique_ptr<nixl::doca::verbs::mr> mr;
    nixlDocaConnection conn;

    nixlDocaPublicMetadata() : nixlBackendMD(false) {}

    ~nixlDocaPublicMetadata() {}
};

struct nixlDocaRdmaQp {
    std::unique_ptr<nixl::doca::verbs::qp> qp_data;
    uint32_t qpn_data;
    uint32_t rqpn_data;

    std::unique_ptr<nixl::doca::verbs::qp> qp_notif;
    uint32_t qpn_notif;
    uint32_t rqpn_notif;
    uint8_t lagTxPort = 0;
    doca_verbs_gid remote_gid{};
    uint32_t remote_lid = 0;
    bool dataProgrammed = false;
    bool notifProgrammed = false;
    std::vector<std::unique_ptr<nixl::doca::verbs::qp>> qp_write;
    std::vector<uint32_t> qpn_write;
    std::vector<uint32_t> rqpn_write;
    std::vector<bool> writeProgrammed;
    // Device GET channels. Only device kernels post on them, never the host progress kernels:
    // device completion checks every CQE of its QP in FIFO order.
    std::vector<std::unique_ptr<nixl::doca::verbs::qp>> qp_native;
    std::vector<uint32_t> qpn_native;
    std::vector<uint32_t> rqpn_native;
    std::vector<bool> nativeProgrammed;

    bool
    closeDataQps() {
        bool closed = qp_data == nullptr || qp_data->close();
        for (auto &qp : qp_write) {
            closed = qp->close() && closed;
        }
        for (auto &qp : qp_native) {
            closed = qp->close() && closed;
        }
        return closed;
    }
    struct docaQpProgress *progress_gpu = nullptr;
};

struct nixlDocaEngine;

void
nixlDocaEngineCheckCudaError(cudaError_t result, const char *message);
void
nixlDocaEngineCheckCuError(CUresult result, const char *message);
int
oob_connection_client_setup(const char *server_ip,
                            int *oob_sock_fd,
                            uint16_t server_port = GPUNETIO_DEFAULT_OOB_PORT);
int
setOobSocketTimeouts(int oob_sock_fd);
void
oob_connection_client_close(int oob_sock_fd);
void
oob_connection_server_close(int oob_sock_fd);
doca_verbs_context *
open_ib_device(char *name);
doca_error_t
create_verbs_ah_attr(doca_verbs_context *verbs_context,
                     uint32_t gid_index,
                     enum doca_verbs_addr_type addr_type,
                     doca_verbs_ah_attr **verbs_ah_attr);
doca_error_t
connect_verbs_qp(nixlDocaEngine *eng,
                 doca_verbs_qp *qp,
                 uint32_t rqpn,
                 const doca_verbs_gid &remote_gid,
                 uint32_t remote_lid,
                 uint8_t lag_tx_port = 0);
void *
threadProgressFunc(void *arg);
int
netif_get_addr(const char *if_name,
               sa_family_t af,
               struct sockaddr *saddr,
               struct sockaddr *netmask);
doca_error_t
doca_kernel_write(cudaStream_t stream,
                  doca_gpu_dev_verbs_qp *qp_gpu,
                  struct docaSlotDesc *xferReqRing,
                  struct docaGpuState *gpu_state,
                  docaHostState *host_state,
                  uint32_t pos,
                  uint32_t progress_owners);
doca_error_t
doca_kernel_write_striped(cudaStream_t stream,
                          struct docaSlotDesc *xferReqRing,
                          struct docaGpuState *gpu_state,
                          docaHostState *host_state,
                          docaStripedWriteLaunch launch,
                          uint32_t qp_count,
                          uint32_t progress_owners);
doca_error_t
doca_kernel_write_strided(cudaStream_t stream,
                          struct docaSlotDesc *requests,
                          struct docaGpuState *gpu_state,
                          struct docaHostState *host_state,
                          uint32_t pos,
                          docaStridedWriteLaunch launch,
                          uint32_t progress_owners);
doca_error_t
doca_kernel_read(cudaStream_t stream,
                 doca_gpu_dev_verbs_qp *qp_gpu,
                 struct docaSlotDesc *xferReqRing,
                 struct docaGpuState *gpu_state,
                 docaHostState *host_state,
                 uint32_t pos,
                 bool wait_for_completion,
                 uint32_t progress_owners);
doca_error_t
doca_kernel_progress(cudaStream_t stream,
                     struct docaSlotDesc *xfer_req_ring,
                     struct docaGpuState *gpu_state,
                     struct docaNotif *notif_fill,
                     struct docaNotif *notif_progress,
                     struct docaNotif *notif_send_gpu,
                     docaHostState *host_state,
                     uint32_t progress_owners);

#endif /* GPUNETIO_BACKEND_AUX_H */
