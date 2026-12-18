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

#include "gpunetio_backend.h"
#include "gpunetio_cuda_device_guard.h"
#include "gpunetio_completion_status.h"
#include "serdes/serdes.h"
#include <algorithm>
#include <arpa/inet.h>
#include <bit>
#include <cassert>
#include <charconv>
#include <chrono>
#include <cstring>
#include <cerrno>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <unistd.h>
#include <utility>
#include "common/nixl_log.h"
#include <absl/strings/str_split.h>

const char info_delimiter = '-';

namespace {
doca_log_backend *
initializeDocaLogging() {
    static std::mutex mutex;
    static bool standard_ready = false;
    static doca_log_backend *sdk = nullptr;
    static bool level_ready = false;
    std::lock_guard lock(mutex);
    if (!standard_ready) {
        const auto rc = doca_log_backend_create_standard();
        if (rc != DOCA_SUCCESS) {
            throw std::runtime_error(std::string("DOCA standard logger: ") +
                                     doca_error_get_descr(rc));
        }
        standard_ready = true;
    }
    if (!sdk) {
        const auto rc = doca_log_backend_create_with_file_sdk(stderr, &sdk);
        if (rc != DOCA_SUCCESS) {
            throw std::runtime_error(std::string("DOCA SDK logger: ") + doca_error_get_descr(rc));
        }
    }
    if (!level_ready) {
        const auto rc = doca_log_backend_set_sdk_level(sdk, DOCA_LOG_LEVEL_ERROR);
        if (rc != DOCA_SUCCESS) {
            throw std::runtime_error(std::string("DOCA SDK logger level: ") +
                                     doca_error_get_descr(rc));
        }
        level_ready = true;
    }
    return sdk;
}

template<typename unsignedType>
inline bool
parseUnsigned(std::string_view field, unsignedType &value) {
    if (field.empty()) {
        return false;
    }
    const auto result = std::from_chars(field.data(), field.data() + field.size(), value);
    return result.ec == std::errc{} && result.ptr == field.data() + field.size();
}

/** Parse the existing decimal rkey-address-size metadata without unchecked indexing. */
inline bool
parseRemoteMetadata(std::string_view input, uint32_t &rkey, uintptr_t &addr, size_t &size) {
    const size_t first = input.find(info_delimiter);
    if (first == std::string_view::npos) {
        return false;
    }
    const size_t second = input.find(info_delimiter, first + 1);
    if (second == std::string_view::npos) {
        return false;
    }
    uint32_t parsed_rkey;
    uintptr_t parsed_addr;
    size_t parsed_size;
    if (!parseUnsigned(input.substr(0, first), parsed_rkey) ||
        !parseUnsigned(input.substr(first + 1, second - first - 1), parsed_addr) ||
        !parseUnsigned(input.substr(second + 1), parsed_size)) {
        return false;
    }
    rkey = parsed_rkey;
    addr = parsed_addr;
    size = parsed_size;
    return true;
}

/** Decode a notification within its slot; neither header nor payload needs a trailing NUL. */
inline bool
parseNotification(std::string_view slot,
                  std::string_view start_tag,
                  std::string_view end_tag,
                  std::string_view &payload) {
    if (!slot.starts_with(start_tag)) {
        return false;
    }
    const size_t end = slot.find(end_tag, start_tag.size());
    if (end == std::string_view::npos) {
        return false;
    }
    size_t payload_size;
    if (!parseUnsigned(slot.substr(start_tag.size(), end - start_tag.size()), payload_size)) {
        return false;
    }
    const size_t offset = end + end_tag.size();
    if (payload_size > slot.size() - offset) {
        return false;
    }
    payload = slot.substr(offset, payload_size);
    return true;
}

int
parseGidIndex(const std::string &value) {
    if (value.empty()) {
        return 0;
    }

    size_t parsed_chars = 0;
    int parsed_value = 0;
    try {
        parsed_value = std::stoi(value, &parsed_chars);
    }
    catch (const std::exception &) {
        throw std::invalid_argument("gid_index must be an integer in the range [0, 255]");
    }

    if (parsed_chars != value.size() || parsed_value < 0 || parsed_value > 255) {
        throw std::invalid_argument("gid_index must be an integer in the range [0, 255]");
    }

    return parsed_value;
}

uint32_t
parseCudaStreams(std::string_view value) {
    if (value.empty()) {
        return DOCA_POST_STREAM_NUM;
    }
    uint32_t count = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), count);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || count < 1 ||
        count > DOCA_POST_STREAM_NUM) {
        throw std::invalid_argument("cuda_streams must be an integer in [1, " +
                                    std::to_string(DOCA_POST_STREAM_NUM) + "]");
    }
    return count;
}

bool
sendAll(int fd, const void *buffer, size_t size) {
    const auto *cursor = static_cast<const uint8_t *>(buffer);
    while (size > 0) {
        const ssize_t sent = send(fd, cursor, size, MSG_NOSIGNAL);
        if (sent < 0 && errno == EINTR) {
            continue;
        }
        if (sent <= 0) {
            return false;
        }
        cursor += sent;
        size -= static_cast<size_t>(sent);
    }
    return true;
}

bool
recvAll(int fd, void *buffer, size_t size) {
    auto *cursor = static_cast<uint8_t *>(buffer);
    while (size > 0) {
        const ssize_t received = recv(fd, cursor, size, 0);
        if (received < 0 && errno == EINTR) {
            continue;
        }
        if (received <= 0) {
            return false;
        }
        cursor += received;
        size -= static_cast<size_t>(received);
    }
    return true;
}

void
rollbackOobDevice(doca_dev *device,
                  doca_verbs_pd *protection_domain,
                  doca_verbs_context *context) noexcept {
    // Discovery runs before GPU/AH allocation; retain dependents if a close fails.
    doca_error_t result = doca_dev_close(device);
    if (result != DOCA_SUCCESS) {
        NIXL_ERROR << "Failed to close DOCA device after OOB discovery failure: "
                   << doca_error_get_descr(result);
        return;
    }
    result = doca_verbs_pd_destroy(protection_domain);
    if (result != DOCA_SUCCESS) {
        NIXL_ERROR << "Failed to destroy DOCA PD after OOB discovery failure: "
                   << doca_error_get_descr(result);
        return;
    }
    result = doca_verbs_context_destroy(context);
    if (result != DOCA_SUCCESS) {
        NIXL_ERROR << "Failed to destroy DOCA context after OOB discovery failure: "
                   << doca_error_get_descr(result);
    }
}

constexpr uint32_t data_qp_protocol_magic = 0x4e585150;
constexpr uint32_t data_qp_protocol_version = 2;

uint32_t
parseDataQpCount(const std::string &value, const char *name) {
    if (value.empty()) {
        return 1;
    }
    uint32_t count;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), count);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || count < 1 ||
        count > 4) {
        throw std::invalid_argument(std::string(name) + " must be an integer in [1, 4]");
    }
    return count;
}

/**
 * QPNs a peer sends for its data QP set: the shared READ/WRITE QP, the striped WRITE QPs
 * (data_qp_count > 1 only) and the device GET QPs (native_qp_count).
 */
uint32_t
dataQpnCount(uint32_t write_count, uint32_t native_count) {
    return 1 + (write_count > 1 ? write_count : 0) + native_count;
}

// A set of one QP keeps the legacy format: the bare data QPN. A larger set sends the header
// {magic, version, data_qp_count, QPN count} and then all its QPNs. The QPN count is
// data_qp_count + 1 without device GET QPs, as peers that predate them send and check.
bool
sendDataQps(int fd, const nixlDocaRdmaQp &peer, uint32_t write_count, uint32_t native_count) {
    const uint32_t qpn_count = dataQpnCount(write_count, native_count);
    if (qpn_count > 1) {
        const uint32_t header[]{
            data_qp_protocol_magic, data_qp_protocol_version, write_count, qpn_count};
        if (!sendAll(fd, header, sizeof(header))) {
            return false;
        }
    }
    return sendAll(fd, &peer.qpn_data, sizeof(peer.qpn_data)) &&
        (write_count == 1 || sendAll(fd, peer.qpn_write.data(), write_count * sizeof(uint32_t))) &&
        (native_count == 0 || sendAll(fd, peer.qpn_native.data(), native_count * sizeof(uint32_t)));
}

void
logDataQpMismatch(uint32_t write_count, uint32_t native_count, const std::string &peer) {
    NIXL_ERROR << "GPUNETIO data QP set differs from the peer's: local data_qp_count="
               << write_count << " native_qp_count=" << native_count << ", peer " << peer
               << "; both peers must use the same data_qp_count and native_qp_count";
}

nixl_status_t
recvDataQps(int fd,
            uint32_t write_count,
            uint32_t native_count,
            uint32_t &data_qpn,
            std::vector<uint32_t> &write_qpns,
            std::vector<uint32_t> &native_qpns) {
    const uint32_t qpn_count = dataQpnCount(write_count, native_count);
    if (qpn_count > 1) {
        uint32_t header[4]{};
        if (!recvAll(fd, header, sizeof(header))) {
            return NIXL_ERR_BACKEND;
        }
        if (header[0] != data_qp_protocol_magic) {
            logDataQpMismatch(write_count, native_count, "data_qp_count=1 native_qp_count=0");
            return NIXL_ERR_INVALID_PARAM;
        }
        if (header[1] != data_qp_protocol_version) {
            NIXL_ERROR << "GPUNETIO peer uses data QP protocol version " << header[1]
                       << ", local version " << data_qp_protocol_version;
            return NIXL_ERR_INVALID_PARAM;
        }
        if (header[2] != write_count || header[3] != qpn_count) {
            const uint32_t peer_write_qpns = header[2] > 1 ? header[2] : 0;
            const std::string peer_native_qpns = header[3] > peer_write_qpns ?
                std::to_string(header[3] - 1 - peer_write_qpns) :
                "invalid";
            logDataQpMismatch(write_count,
                              native_count,
                              "data_qp_count=" + std::to_string(header[2]) +
                                  " native_qp_count=" + peer_native_qpns);
            return NIXL_ERR_INVALID_PARAM;
        }
    }
    write_qpns.resize(write_count > 1 ? write_count : 0);
    native_qpns.resize(native_count);
    if (!recvAll(fd, &data_qpn, sizeof(data_qpn))) {
        return NIXL_ERR_BACKEND;
    }
    if (data_qpn == data_qp_protocol_magic) {
        logDataQpMismatch(write_count, native_count, "data_qp_count > 1 or native_qp_count > 0");
        return NIXL_ERR_INVALID_PARAM;
    }
    return recvAll(fd, write_qpns.data(), write_qpns.size() * sizeof(uint32_t)) &&
            recvAll(fd, native_qpns.data(), native_qpns.size() * sizeof(uint32_t)) ?
        NIXL_SUCCESS :
        NIXL_ERR_BACKEND;
}

// Engines whose progress kernel runs in this process. The lock also orders kernel launches
// against teardowns: a teardown pauses only the kernels registered here.
struct progressRegistry {
    std::mutex lock;
    std::vector<nixlDocaEngine *> engines;
};

progressRegistry &
registry() {
    // Never destroyed: engines can be destroyed during static destruction.
    static auto *instance = new progressRegistry;
    return *instance;
}

// How long a teardown waits for the other engines' gates and launched transfers before it gives
// up and keeps its resources.
constexpr auto holdPostsTimeout = std::chrono::seconds(10);

// Calls fn when the scope ends.
template<typename Fn> class scopeExit {
public:
    explicit scopeExit(Fn fn) : fn_(std::move(fn)) {}

    ~scopeExit() {
        fn_();
    }

    scopeExit(const scopeExit &) = delete;
    scopeExit &
    operator=(const scopeExit &) = delete;

private:
    Fn fn_;
};

} // namespace

/****************************************
 * Constructor/Destructor
 *****************************************/

nixlDocaEngine::nixlDocaEngine(const nixlBackendInitParams *init_params)
    : nixlBackendEngine(init_params,
                        nixl_backend_capability_t::REMOTE | nixl_backend_capability_t::NOTIF) {
    std::vector<std::string> ndevs, tmp_gdevs; /* Empty vector */
    doca_error_t result;
    nixl_b_params_t *custom_params = init_params->customParams;
    int ret;
    union ibv_gid rgid;

    for (auto &reserved : xferReqReserved_) {
        reserved.store(false, std::memory_order_relaxed);
    }

    sdk_log = initializeDocaLogging();

    NIXL_INFO << "DOCA network devices ";
    // Temporary: will extend to more GPUs in a dedicated PR
    if (custom_params->count("network_devices") > 1) {
        throw std::invalid_argument("Only 1 network device is allowed");
    }

    if (custom_params->count("network_devices") == 0 || (*custom_params)["network_devices"] == "" ||
        (*custom_params)["network_devices"] == "all") {
        ndevs.push_back("mlx5_0");
        NIXL_INFO << "Using default network device mlx5_0";
    } else {
        ndevs = absl::StrSplit((*custom_params)["network_devices"], " ");
        NIXL_INFO << "Using network devices" << ndevs[0];
    }
    NIXL_INFO << std::endl;

    if (custom_params->count("oob_interface") > 0) {
        NIXL_INFO << "DOCA network devices ";
        // Temporary: will extend to more GPUs in a dedicated PR
        if (custom_params->count("oob_interface") > 1) {
            throw std::invalid_argument("Only 1 oob interface is allowed");
        }

        oobdev = absl::StrSplit((*custom_params)["oob_interface"], " ");
        NIXL_INFO << "Using oob interface" << oobdev[0];
        NIXL_INFO << std::endl;
    }

    NIXL_INFO << "DOCA GPU devices: ";
    // Temporary: will extend to more GPUs in a dedicated PR
    if (custom_params->count("gpu_devices") > 1) {
        throw std::invalid_argument("Only 1 GPU device is allowed");
    }

    if (custom_params->count("gpu_devices") == 0 || (*custom_params)["gpu_devices"] == "" ||
        (*custom_params)["gpu_devices"] == "all") {
        gdevs.push_back(std::pair((uint32_t)0, nullptr));
        NIXL_INFO << "Using default CUDA device ID 0";
    } else {
        tmp_gdevs = absl::StrSplit((*custom_params)["gpu_devices"], " ");
        for (auto &cuda_id : tmp_gdevs) {
            gdevs.push_back(std::pair((uint32_t)std::stoi(cuda_id), nullptr));
            NIXL_INFO << "cuda_id " << cuda_id;
        }
    }
    NIXL_INFO << std::endl;

    nstreams = static_cast<int>(parseCudaStreams((*custom_params)["cuda_streams"]));

    NIXL_INFO << "CUDA streams used for pool mode: " << nstreams;

    local_port = parseGpunetioOobPort((*custom_params)["oob_port"]);
    const auto stripe = custom_params->find("write_stripe");
    if (stripe != custom_params->end() && !stripe->second.empty()) {
        if (stripe->second != "slots" && stripe->second != "bytes") {
            throw std::invalid_argument("write_stripe must be slots or bytes");
        }
        writeStripeBytes_ = stripe->second == "bytes";
    }
    const auto min_bytes = custom_params->find("write_stripe_min_bytes");
    if (min_bytes != custom_params->end() && !min_bytes->second.empty() &&
        (!parseUnsigned(min_bytes->second, writeStripeMinBytes_) || writeStripeMinBytes_ == 0)) {
        throw std::invalid_argument("write_stripe_min_bytes must be a positive integer");
    }
    dataQpCount_ = parseDataQpCount((*custom_params)["data_qp_count"], "data_qp_count");
    progressOwnerCount_ = parseDataQpCount((*custom_params)["progress_owners"], "progress_owners");
    const std::string &ordered = (*custom_params)["ordered_notifications"];
    if (!ordered.empty() && ordered != "0" && ordered != "1") {
        throw std::invalid_argument("ordered_notifications must be 0 or 1");
    }
    orderedNotifications_ = ordered == "1";
    const auto rows_option =
        nixl::gpunetio::parseCompactRows((*custom_params)["strided_rows_per_wqe"]);
    stridedRowsPerWqe_ = rows_option.rows;
    stridedRowsDefault_ = rows_option.useDefault;
    const std::string &lag_policy = (*custom_params)["lag_tx_policy"];
    if (!lag_policy.empty() && lag_policy != "default" && lag_policy != "spread") {
        throw std::invalid_argument("lag_tx_policy must be default or spread");
    }
    const bool spread_lag = lag_policy == "spread";
#if DOCA_VERSION_MAJOR < 3 ||   \
    (DOCA_VERSION_MAJOR == 3 && \
     (DOCA_VERSION_MINOR < 6 || (DOCA_VERSION_MINOR == 6 && DOCA_VERSION_PATCH < 1007)))
    if (spread_lag) {
        throw std::invalid_argument("lag_tx_policy=spread requires DOCA 3.6.1007 or newer");
    }
#endif
    if (orderedNotifications_ && dataQpCount_ > 1) {
        throw std::invalid_argument("ordered_notifications requires data_qp_count=1");
    }
    if (dataQpCount_ > 1 &&
        (nstreams < static_cast<int>(dataQpCount_) ||
         nstreams > static_cast<int>(DOCA_POST_STREAM_NUM))) {
        throw std::invalid_argument("striped WRITE requires data_qp_count <= cuda_streams <= 4");
    }
    nativeQpCount_ = nixl::gpunetio::parseNativeQps((*custom_params)["native_qp_count"]);
#ifndef NIXL_GPUNETIO_DEVICE_API_HOST
    if (nativeQpCount_ > 0) {
        throw std::invalid_argument(
            "native_qp_count > 0 needs NIXL built with -Dgpunetio_device_api=enabled");
    }
#endif
    NIXL_INFO << "WRITE data QPs per peer: " << dataQpCount_;
    NIXL_INFO << "Device GET QPs per peer: " << nativeQpCount_;
    NIXL_INFO << "OOB listen port: " << local_port;

    // Reject an unusable explicit interface before acquiring RDMA/GPU resources.
    const bool explicit_oob = !oobdev.empty() && !oobdev[0].empty();
    if (explicit_oob) {
        if (netif_get_addr(oobdev[0].c_str(), AF_INET, &oob_saddr, &oob_netmask) != 0) {
            throw std::invalid_argument("Failed to find an active IPv4 address for oob_interface " +
                                        oobdev[0]);
        }
        const auto *address = reinterpret_cast<const sockaddr_in *>(&oob_saddr);
        memcpy(ipv4_addr, &address->sin_addr.s_addr, sizeof(ipv4_addr));
    }

    /* Open DOCA device */
    verbs_context = open_ib_device((char *)(ndevs[0].c_str()));
    if (verbs_context == nullptr) {
        throw std::invalid_argument("Failed to open DOCA device");
    }

    // Todo: fix any leak if error in constructor
    result = doca_verbs_pd_create(verbs_context, &verbs_pd);
    if (result != DOCA_SUCCESS) {
        NIXL_ERROR << "Failed to create doca verbs pd: %s", doca_error_get_descr(result);
        throw std::invalid_argument("Failed to create doca verbs pd");
    }

    pd = doca_verbs_bridge_verbs_pd_get_ibv_pd(verbs_pd);
    if (pd == NULL) {
        throw std::invalid_argument("Failed to get ibv_pd");
    }

    result = doca_rdma_bridge_open_dev_from_pd(pd, &ddev);
    if (result != DOCA_SUCCESS) {
        NIXL_ERROR << "Failed to create doca verbs pd: %s", doca_error_get_descr(result);
        throw std::invalid_argument("Failed to create doca verbs pd");
    }

#if DOCA_VERSION_MAJOR > 3 ||   \
    (DOCA_VERSION_MAJOR == 3 && \
     (DOCA_VERSION_MINOR > 6 || (DOCA_VERSION_MINOR == 6 && DOCA_VERSION_PATCH >= 1007)))
    if (spread_lag) {
        doca_verbs_device_attr *attrs = nullptr;
        result = doca_verbs_query_device(verbs_context, &attrs);
        if (result == DOCA_SUCCESS) {
            if (doca_verbs_device_attr_get_is_lag_tx_port_affinity_supported(attrs) &&
                doca_verbs_device_attr_get_is_init2_lag_tx_port_affinity_supported(attrs)) {
                lagPortCount_ = doca_verbs_device_attr_get_num_lag_ports(attrs);
            }
            doca_verbs_device_attr_free(attrs);
        }
        if (result != DOCA_SUCCESS || lagPortCount_ < 2) {
            rollbackOobDevice(ddev, verbs_pd, verbs_context);
            throw std::invalid_argument(
                "lag_tx_policy=spread requires supported INIT2 affinity and multiple LAG ports");
        }
    }
#endif

    // Query the device once during backend setup. QP creation remains the final
    // validation of the device's maximum send-WQE size.
    doca_verbs_device_attr *sge_attrs = nullptr;
    result = doca_verbs_query_device(verbs_context, &sge_attrs);
    if (result != DOCA_SUCCESS) {
        rollbackOobDevice(ddev, verbs_pd, verbs_context);
        throw std::invalid_argument("Failed to query device SGE capacity");
    }
    const uint32_t max_sges = doca_verbs_device_attr_get_max_sge(sge_attrs);
    doca_verbs_device_attr_free(sge_attrs);
    if (max_sges < DOCA_STRIDED_ONE_BB_ROWS_PER_WQE) {
        rollbackOobDevice(ddev, verbs_pd, verbs_context);
        throw std::invalid_argument("Device SGE capacity is below the required two segments");
    }

    if (!explicit_oob) {
        result = doca_devinfo_get_ipv4_addr(
            doca_dev_as_devinfo(ddev), ipv4_addr, DOCA_DEVINFO_IPV4_ADDR_SIZE);
        if (result != DOCA_SUCCESS) {
            rollbackOobDevice(ddev, verbs_pd, verbs_context);
            throw std::invalid_argument(
                "Failed to determine the GPUNETIO IPv4 address; set oob_interface explicitly");
        }
    }

    ret = ibv_query_port(pd->context, 1, &port_attr);
    if (ret) {
        throw std::invalid_argument("Failed to query ibv port attributes");
    }

    gid_index = parseGidIndex((*custom_params)["gid_index"]);

    ret = ibv_query_gid(pd->context, 1, gid_index, &rgid);
    if (ret) {
        NIXL_ERROR << "Failed to query ibv gid attributes";
        throw std::invalid_argument("Failed to query ibv gid attributes");
    }
    memcpy(gid.raw, rgid.raw, DOCA_GID_BYTE_LENGTH);

    if (port_attr.link_layer == IBV_LINK_LAYER_INFINIBAND) {
        result = create_verbs_ah_attr(
            verbs_context, gid_index, DOCA_VERBS_ADDR_TYPE_IB_NO_GRH, &verbs_ah_attr);
        if (result != DOCA_SUCCESS) {
            throw std::invalid_argument("Failed to create doca verbs ah attributes");
        }

        lid = port_attr.lid;
    } else {
        result = create_verbs_ah_attr(
            verbs_context, gid_index, DOCA_VERBS_ADDR_TYPE_IPv4, &verbs_ah_attr);
        if (result != DOCA_SUCCESS) {
            throw std::invalid_argument("Failed to create doca verbs ah attributes");
        }
    }

    int cuda_id;
    char pciBusId[DOCA_DEVINFO_IBDEV_NAME_SIZE];
    for (auto &item : gdevs) {
        nixlDocaEngineCheckCudaError(
            cudaDeviceGetPCIBusId(pciBusId, DOCA_DEVINFO_IBDEV_NAME_SIZE, item.first),
            "cudaDeviceGetPCIBusId");

        nixlDocaEngineCheckCudaError(cudaDeviceGetByPCIBusId(&cuda_id, pciBusId),
                                     "cudaDeviceGetByPCIBusId");

        /* Initialize default CUDA context implicitly via CUDA RT API */
        cudaSetDevice(cuda_id);
        cudaFree(0);

        result = doca_gpu_create(pciBusId, &item.second);
        if (result != DOCA_SUCCESS) {
            NIXL_ERROR << "Failed to create DOCA GPU device " << doca_error_get_descr(result);
        }
    }

    // Set up device GET channels before the host transfer state: a failure here can still
    // release what was acquired so far, while the resident progress kernel, once launched,
    // only stops in the destructor.
    if (nativeQpCount_ > 0) {
        try {
            initializeNativeState();
        }
        catch (...) {
            nativeState_.reset();
            if (gdevs[0].second && doca_gpu_destroy(gdevs[0].second) != DOCA_SUCCESS) {
                throw;
            }
            if (verbs_ah_attr && doca_verbs_ah_attr_destroy(verbs_ah_attr) != DOCA_SUCCESS) {
                throw;
            }
            rollbackOobDevice(ddev, verbs_pd, verbs_context);
            throw;
        }
    }

    // DOCA_GPU_MEM_TYPE_GPU_CPU == GDRCopy
    result = doca_gpu_mem_alloc(gdevs[0].second,
                                sizeof(struct docaSlotDesc) * DOCA_XFER_REQ_MAX,
                                4096,
                                DOCA_GPU_MEM_TYPE_GPU_CPU,
                                (void **)&xferReqRingGpu,
                                (void **)&xferReqRingCpu);
    if (result != DOCA_SUCCESS || xferReqRingGpu == nullptr || xferReqRingCpu == nullptr) {
        NIXL_ERROR << "Function doca_gpu_mem_alloc with DOCA_GPU_MEM_TYPE_GPU_CPU returned "
                   << doca_error_get_descr(result);
        NIXL_ERROR << "Allocating memory with DOCA_GPU_MEM_TYPE_CPU_GPU";
        result = doca_gpu_mem_alloc(gdevs[0].second,
                                    sizeof(struct docaSlotDesc) * DOCA_XFER_REQ_MAX,
                                    4096,
                                    DOCA_GPU_MEM_TYPE_CPU_GPU,
                                    (void **)&xferReqRingGpu,
                                    (void **)&xferReqRingCpu);
        if (result != DOCA_SUCCESS || xferReqRingGpu == nullptr || xferReqRingCpu == nullptr) {
            NIXL_ERROR << "Function doca_gpu_mem_alloc with DOCA_GPU_MEM_TYPE_CPU_GPU returned "
                       << doca_error_get_descr(result);
            throw std::invalid_argument("Can't allocate memory");
        }
    }

    nixlDocaEngineCheckCudaError(
        cudaMemset(xferReqRingGpu, 0, sizeof(struct docaSlotDesc) * DOCA_XFER_REQ_MAX),
        "Failed to memset GPU memory");

    nixlDocaEngineCheckCudaError(cudaStreamCreateWithFlags(&wait_stream, cudaStreamNonBlocking),
                                 "Failed to create CUDA stream");
    for (int i = 0; i < nstreams; i++) {
        nixlDocaEngineCheckCudaError(
            cudaStreamCreateWithFlags(&post_stream[i], cudaStreamNonBlocking),
            "Failed to create CUDA stream");
    }
    xferStream = 0;

    result = doca_gpu_mem_alloc(gdevs[0].second,
                                sizeof(struct docaGpuState),
                                4096,
                                DOCA_GPU_MEM_TYPE_GPU_CPU,
                                (void **)&gpu_state_gpu,
                                (void **)&gpu_state_cpu);
    if (result != DOCA_SUCCESS || gpu_state_gpu == nullptr || gpu_state_cpu == nullptr) {
        result = doca_gpu_mem_alloc(gdevs[0].second,
                                    sizeof(struct docaGpuState),
                                    4096,
                                    DOCA_GPU_MEM_TYPE_CPU_GPU,
                                    (void **)&gpu_state_gpu,
                                    (void **)&gpu_state_cpu);
    }
    if (result != DOCA_SUCCESS || gpu_state_gpu == nullptr || gpu_state_cpu == nullptr) {
        throw std::runtime_error("Failed to allocate GPUNETIO progress state");
    }

    memset(gpu_state_cpu, 0, sizeof(struct docaGpuState));
    gpu_state_cpu->ownerCount = progressOwnerCount_;
    result = doca_gpu_mem_alloc(gdevs[0].second,
                                sizeof(docaHostState),
                                4096,
                                DOCA_GPU_MEM_TYPE_CPU_GPU,
                                (void **)&host_state_gpu_,
                                (void **)&host_state_cpu_);
    if (result != DOCA_SUCCESS || host_state_gpu_ == nullptr || host_state_cpu_ == nullptr) {
        throw std::runtime_error("Failed to allocate GPUNETIO host completion state");
    }
    memset(host_state_cpu_, 0, sizeof(docaHostState));
    std::atomic_thread_fence(std::memory_order_seq_cst);

    result = doca_gpu_mem_alloc(gdevs[0].second,
                                sizeof(struct docaNotif),
                                4096,
                                DOCA_GPU_MEM_TYPE_CPU_GPU,
                                (void **)&notif_fill_gpu,
                                (void **)&notif_fill_cpu);
    if (result != DOCA_SUCCESS || notif_fill_gpu == nullptr || notif_fill_cpu == nullptr) {
        NIXL_ERROR << "Function doca_gpu_mem_alloc return " << doca_error_get_descr(result);
    }

    result = doca_gpu_mem_alloc(gdevs[0].second,
                                sizeof(struct docaNotif),
                                4096,
                                DOCA_GPU_MEM_TYPE_CPU_GPU,
                                (void **)&notif_progress_gpu,
                                (void **)&notif_progress_cpu);
    if (result != DOCA_SUCCESS || notif_progress_gpu == nullptr || notif_progress_cpu == nullptr) {
        NIXL_ERROR << "Function doca_gpu_mem_alloc return " << doca_error_get_descr(result);
    }

    memset(notif_progress_cpu, 0, sizeof(struct docaNotif));

    result = doca_gpu_mem_alloc(gdevs[0].second,
                                sizeof(struct docaNotif),
                                4096,
                                DOCA_GPU_MEM_TYPE_CPU_GPU,
                                (void **)&notif_send_gpu,
                                (void **)&notif_send_cpu);
    if (result != DOCA_SUCCESS || notif_send_gpu == nullptr || notif_send_cpu == nullptr) {
        NIXL_ERROR << "Function doca_gpu_mem_alloc return " << doca_error_get_descr(result);
    }

    memset(notif_send_cpu, 0, sizeof(struct docaNotif));

    // We may need a GPU warmup with relevant DOCA engine kernels
    doca_kernel_write(0, nullptr, nullptr, nullptr, nullptr, 0);
    if (dataQpCount_ > 1) {
        doca_kernel_write_striped(0, nullptr, nullptr, nullptr, {}, dataQpCount_);
    }
    doca_kernel_read(0, nullptr, nullptr, nullptr, nullptr, 0, false);
    doca_kernel_write_strided(0, nullptr, nullptr, nullptr, 0, {});
    nixlDocaEngineCheckCudaError(cudaStreamSynchronize(0), "stream synchronize");

    // Warmup
    doca_kernel_progress(wait_stream,
                         nullptr,
                         nullptr,
                         notif_fill_gpu,
                         notif_progress_gpu,
                         notif_send_gpu,
                         host_state_gpu_,
                         progressOwnerCount_);
    nixlDocaEngineCheckCudaError(cudaStreamSynchronize(wait_stream), "stream synchronize");
    // The warmup reported whether the device code signals one CQE per slot. Built below SM90,
    // DOCA's CQ poll needs a CQE for every WQE, so compact WRITEs then keep to one BB.
    sparseCqes_ = host_state_cpu_->sparseCqes != 0;
    NIXL_INFO << "GPUNETIO warmup sparseCqes=" << (sparseCqes_ ? 1 : 0) << std::endl;
    if (!sparseCqes_) {
        NIXL_INFO
            << "GPUNETIO kernels are built for an architecture below SM90: every WQE asks for "
               "a CQE and compact WRITEs gather at most "
            << DOCA_STRIDED_ONE_BB_ROWS_PER_WQE << " rows";
        if (stridedRowsPerWqe_ > DOCA_STRIDED_ONE_BB_ROWS_PER_WQE) {
            NIXL_WARN << "strided_rows_per_wqe " << stridedRowsPerWqe_
                      << " needs GPUNETIO kernels built for SM90 or newer; using "
                      << DOCA_STRIDED_ONE_BB_ROWS_PER_WQE;
        }
    }

    // Dense completion mode emits at most two data segments per WQE. Preserve
    // that existing clamp before validating the device and configuring its QPs.
    compactSendMaxSges_ =
        nixl::gpunetio::resolveCompactSendSges(rows_option, sparseCqes_, max_sges);
    if (compactSendMaxSges_ == 0) {
        NIXL_ERROR << "strided_rows_per_wqe exceeds device SGE capacity";
        // Finish construction so the owning agent can release allocated resources.
        initErr = true;
        return;
    }
    if (rows_option.useDefault || stridedRowsPerWqe_ == 0) {
        stridedRowsPerWqe_ = compactSendMaxSges_;
    }

    xferRingPos = 0;

    // Launch and register together: another engine's teardown pauses only registered kernels.
    // On failure, initErr makes the agent destroy this engine, which frees what it allocated.
    std::lock_guard<std::mutex> registry_lock(registry().lock);
    if (!launchProgress()) {
        initErr = true;
        return;
    }
    if (progressThreadStart() != NIXL_SUCCESS) {
        // Stop the kernel: left running unregistered, it would block every other teardown.
        *reinterpret_cast<volatile uint32_t *>(&gpu_state_cpu->control) =
            DOCA_GPU_EXIT | DOCA_GPU_ABORT;
        cudaStreamSynchronize(wait_stream);
        NIXL_ERROR << "Failed to start GPUNETIO connection thread";
        initErr = true;
        return;
    }
    registry().engines.push_back(this);
}

nixl_mem_list_t
nixlDocaEngine::getSupportedMems() const {
    return {DRAM_SEG, VRAM_SEG};
}

nixlDocaEngine::~nixlDocaEngine() {
    doca_error_t result;

    NIXL_DEBUG << "Before progressThreadStop ";
    progressThreadStop();

    // Held to the end: no other engine launches or pauses a progress kernel meanwhile.
    std::lock_guard<std::mutex> registry_lock(registry().lock);
    std::erase(registry().engines, this);

    *reinterpret_cast<volatile uint32_t *>(&gpu_state_cpu->control) =
        DOCA_GPU_EXIT | DOCA_GPU_ABORT;
    nixl::doca::cudaDeviceGuard cuda_device(gdevs[0].first);
    if (cuda_device.status() != cudaSuccess) {
        NIXL_ERROR << "Cannot select GPUNETIO engine device; retaining device resources";
        // Host progress is joined; do not destroy device-owned objects in another context.
        nativeState_.release();
        retainedQp_.release();
        return;
    }
    NIXL_DEBUG << "Before cudaStreamSynchronize ";
    nixlDocaEngineCheckCudaError(cudaStreamSynchronize(wait_stream), "stream synchronize");
    nixlDocaEngineCheckCudaError(cudaStreamDestroy(wait_stream), "stream destroy");

    for (int i = 0; i < nstreams; i++) {
        NIXL_DEBUG << "Before cudaStreamSynchronize post_stream " << i;
        nixlDocaEngineCheckCudaError(cudaStreamSynchronize(post_stream[i]), "stream synchronize");
        nixlDocaEngineCheckCudaError(cudaStreamDestroy(post_stream[i]), "stream destroy");
    }

    // Closing QPs and freeing memory below wait for every kernel in the process: pause the other
    // engines' progress kernels until this destructor returns. Every engine finishes its posted
    // work before any kernel pauses, since a transfer's notification can need the receiving
    // engine's kernel to repost a receive buffer.
    auto &engines = registry().engines;
    const auto deadline = std::chrono::steady_clock::now() + holdPostsTimeout;
    for (size_t held = 0; held < engines.size(); ++held) {
        if (!engines[held]->holdPosts(deadline)) {
            // A transfer or notification stuck elsewhere (for example on a peer that stopped
            // consuming notifications) would hang this teardown: keep this engine's resources.
            NIXL_ERROR << "Other GPUNETIO backends' transfers did not finish; retaining dependent "
                          "resources";
            for (size_t i = 0; i < held; ++i) {
                engines[i]->releasePosts();
            }
            nativeState_.release();
            retainedQp_.release();
            return;
        }
    }
    size_t paused = 0;
    while (paused < engines.size() && engines[paused]->pauseProgress()) {
        ++paused;
    }
    if (paused < engines.size()) {
        // That kernel may still run and use what this teardown frees: keep this engine's
        // resources, and do not relaunch that kernel next to one that may still run.
        NIXL_ERROR << "A GPUNETIO progress kernel did not confirm its pause; retaining dependent "
                      "resources";
        for (size_t i = 0; i < engines.size(); ++i) {
            if (i < paused) {
                engines[i]->resumeProgress();
            } else {
                if (i == paused) {
                    engines[i]->markFailed();
                }
                engines[i]->releasePosts();
            }
        }
        nativeState_.release();
        retainedQp_.release();
        return;
    }
    const scopeExit resume_others([] {
        for (auto *engine : registry().engines) {
            engine->resumeProgress();
        }
    });

    // Busy or failed device GET channels can still use their QPs, views and registrations.
    if (nativeState_ && !nativeState_->lanesIdle()) {
        NIXL_ERROR << "Device GET channels not idle or snapshot failed; retaining dependent "
                      "resources";
        nativeState_.release();
        retainedQp_.release();
        return;
    }

    bool qps_closed = true;
    bool retained_closed = true;
    for (auto &qp : qpMap) {
        const bool data_closed = qp.second->closeDataQps();
        const bool notif_closed = qp.second->qp_notif->close();
        qps_closed = data_closed && notif_closed && qps_closed;
    }
    if (retainedQp_ != nullptr) {
        const bool data_closed = retainedQp_->closeDataQps();
        const bool notif_closed =
            retainedQp_->qp_notif == nullptr || retainedQp_->qp_notif->close();
        retained_closed = data_closed && notif_closed;
        qps_closed = retained_closed && qps_closed;
    }
    if (!qps_closed || qpRollbackFailed_) {
        NIXL_ERROR << "GPUNETIO QP teardown failed; retaining dependent resources";
        if (!retained_closed) {
            retainedQp_.release();
        }
        nativeState_.release();
        return;
    }

    for (auto &qp : qpMap) {
        doca_gpu_mem_free(gdevs[0].second, qp.second->progress_gpu);
        delete qp.second;
    }
    qpMap.clear();
    retainedQp_.reset();

    NIXL_DEBUG << "Before nixlDocaDestroyNotif ";
    for (auto notif : notifMap) {
        nixlDocaDestroyNotif(gdevs[0].second, notif.second);
    }
    notifMap.clear();
    nativeState_.reset();

    doca_gpu_mem_free(gdevs[0].second, xferReqRingGpu);
    doca_gpu_mem_free(gdevs[0].second, gpu_state_gpu);
    doca_gpu_mem_free(gdevs[0].second, host_state_gpu_);
    doca_gpu_mem_free(gdevs[0].second, notif_fill_gpu);
    doca_gpu_mem_free(gdevs[0].second, notif_progress_gpu);
    doca_gpu_mem_free(gdevs[0].second, notif_send_gpu);

    result = doca_gpu_destroy(gdevs[0].second);
    if (result != DOCA_SUCCESS) {
        NIXL_ERROR << "Failed to close DOCA GPU device " << doca_error_get_descr(result);
    }
    gdevs[0].second = nullptr;

    result = doca_verbs_ah_attr_destroy(verbs_ah_attr);
    if (result != DOCA_SUCCESS) {
        NIXL_ERROR << "Failed to destroy DOCA verbs AH " << doca_error_get_descr(result);
    }
    verbs_ah_attr = nullptr;

    result = doca_dev_close(ddev);
    if (result != DOCA_SUCCESS) {
        NIXL_ERROR << "Failed to close DOCA device " << doca_error_get_descr(result);
    }
    ddev = nullptr;

    result = doca_verbs_pd_destroy(verbs_pd);
    if (result != DOCA_SUCCESS) {
        NIXL_ERROR << "Failed to destroy DOCA verbs PD " << doca_error_get_descr(result);
    }
    verbs_pd = nullptr;
    pd = nullptr;

    result = doca_verbs_context_destroy(verbs_context);
    if (result != DOCA_SUCCESS) {
        NIXL_ERROR << "Failed to destroy DOCA verbs context " << doca_error_get_descr(result);
    }
    verbs_context = nullptr;
}

/****************************************
 * DOCA request management
 *****************************************/

nixl_status_t
nixlDocaEngine::nixlDocaInitNotif(const std::string &remote_agent, doca_dev *dev, doca_gpu *gpu) {
    const nixl_status_t completion_status =
        nixl::gpunetio::completionStatus(&host_state_cpu_->failed);
    if (completion_status != NIXL_SUCCESS) {
        return completion_status;
    }

    std::lock_guard<std::mutex> lock(notifLock);
    // Same peer can be server or client
    if (notifMap.find(remote_agent) != notifMap.end()) {
        NIXL_INFO << "nixlDocaInitNotif already found " << remote_agent << std::endl;
        return NIXL_SUCCESS;
    }

    doca_gpu_dev_verbs_qp *notif_qp_gpu;
    {
        std::lock_guard<std::mutex> qp_lock(qpLock);
        auto qp = qpMap.find(remote_agent);
        if (qp == qpMap.end()) {
            return NIXL_ERR_INVALID_PARAM;
        }
        notif_qp_gpu = qp->second->qp_notif->get_qp_gpu_dev();
    }

    auto notif = std::make_unique<nixlDocaNotif>();

    notif->elems_num = DOCA_MAX_NOTIF_INFLIGHT;
    notif->elems_size = DOCA_MAX_NOTIF_MESSAGE_SIZE;
    notif->send_addr = (uint8_t *)calloc(notif->elems_size * notif->elems_num, sizeof(uint8_t));
    if (notif->send_addr == nullptr) {
        NIXL_ERROR << "Can't alloc memory for send notif";
        return NIXL_ERR_BACKEND;
    }
    memset(notif->send_addr, 0, notif->elems_size * notif->elems_num);

    try {
        notif->send_mr = std::make_unique<nixl::doca::verbs::mr>(
            gpu, (void *)notif->send_addr, notif->elems_num, notif->elems_size, pd, false);
    }
    catch (const std::exception &e) {
        NIXL_ERROR << e.what();
        free(notif->send_addr);
        return NIXL_ERR_BACKEND;
    }

    notif->recv_addr = (uint8_t *)calloc(notif->elems_size * notif->elems_num, sizeof(uint8_t));
    if (notif->recv_addr == nullptr) {
        NIXL_ERROR << "Can't alloc memory for send notif";
        notif->send_mr.reset();
        free(notif->send_addr);
        return NIXL_ERR_BACKEND;
    }
    memset(notif->recv_addr, 0, notif->elems_size * notif->elems_num);

    try {
        notif->recv_mr = std::make_unique<nixl::doca::verbs::mr>(
            gpu, (void *)notif->recv_addr, notif->elems_num, notif->elems_size, pd, false);
    }
    catch (const std::exception &e) {
        NIXL_ERROR << e.what();
        notif->send_mr.reset();
        free(notif->send_addr);
        free(notif->recv_addr);
        return NIXL_ERR_BACKEND;
    }

    notif->send_free.reserve(notif->elems_num);
    for (uint32_t slot = notif->elems_num; slot > 0; --slot) {
        notif->send_free.push_back(slot - 1);
    }
    notif->recv_pi = 0;

    // Ensure notif list is not added twice for the same peer
    const auto [notif_it, inserted] = notifMap.emplace(remote_agent, notif.get());
    if (!inserted) {
        return NIXL_SUCCESS;
    }
    notif.release();
    auto *notif_ptr = notif_it->second;
    ((volatile struct docaNotif *)notif_fill_cpu)->msg_buf = (uintptr_t)notif_ptr->recv_addr;
    ((volatile struct docaNotif *)notif_fill_cpu)->msg_lkey = notif_ptr->recv_mr->get_lkey();
    ((volatile struct docaNotif *)notif_fill_cpu)->msg_size = notif_ptr->elems_size;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    ((volatile struct docaNotif *)notif_fill_cpu)->qp_gpu = notif_qp_gpu;
    while (((volatile struct docaNotif *)notif_fill_cpu)->qp_gpu != nullptr) {
        const nixl_status_t wait_status =
            nixl::gpunetio::completionStatus(&host_state_cpu_->failed);
        if (wait_status != NIXL_SUCCESS) {
            return wait_status;
        }
    }

    NIXL_INFO << "nixlDocaInitNotif added new qp for " << remote_agent << std::endl;

    return NIXL_SUCCESS;
}

nixl_status_t
nixlDocaEngine::nixlDocaDestroyNotif(doca_gpu *gpu, struct nixlDocaNotif *notif) {
    if (notif == nullptr) {
        return NIXL_SUCCESS;
    }

    notif->send_mr.reset();
    notif->recv_mr.reset();
    free(notif->send_addr);
    free(notif->recv_addr);
    delete notif;

    return NIXL_SUCCESS;
}

// For now just connection setup, not used for xfers to be a complete progThread, so supportsProgTh
// is false
nixl_status_t
nixlDocaEngine::progressThreadStart() {
    struct sockaddr_in server_addr = {0};
    int enable = 1;
    int result;
    noSyncIters = 32;

    pthrStop = (volatile uint32_t *)calloc(1, sizeof(uint32_t));
    *pthrStop = 0;
    /* Create socket */

    oob_sock_server = socket(AF_INET, SOCK_STREAM, 0);
    if (oob_sock_server < 0) {
        NIXL_ERROR << "Error while creating socket " << oob_sock_server;
        free((void *)pthrStop);
        pthrStop = nullptr;
        return NIXL_ERR_NOT_SUPPORTED;
    }
    NIXL_INFO << "DOCA Server socket created successfully";

    if (setsockopt(oob_sock_server, SOL_SOCKET, SO_REUSEADDR, &enable, sizeof(enable))) {
        NIXL_ERROR << "Error setting socket options";
        close(oob_sock_server);
        free((void *)pthrStop);
        pthrStop = nullptr;
        return NIXL_ERR_NOT_SUPPORTED;
    }

    if (oobdev.size() > 0 && oobdev[0] != "") {
        struct sockaddr_in *addr_in = (struct sockaddr_in *)&oob_saddr;
        /* Bind to the set port and IP: */
        addr_in->sin_port = htons(local_port);
        if (bind(oob_sock_server, (struct sockaddr *)addr_in, sizeof(struct sockaddr_in)) < 0) {
            NIXL_ERROR << "Couldn't bind to the port " << local_port;
            close(oob_sock_server);
            free((void *)pthrStop);
            pthrStop = nullptr;
            return NIXL_ERR_NOT_SUPPORTED;
        }
    } else {
        /* Set port and IP: */
        server_addr.sin_family = AF_INET;
        server_addr.sin_port = htons(local_port);
        server_addr.sin_addr.s_addr = INADDR_ANY; /* listen on any interface */

        /* Bind to the set port and IP: */
        if (bind(oob_sock_server, (struct sockaddr *)&server_addr, sizeof(server_addr)) < 0) {
            NIXL_ERROR << "Couldn't bind to the port " << local_port;
            close(oob_sock_server);
            free((void *)pthrStop);
            pthrStop = nullptr;
            return NIXL_ERR_NOT_SUPPORTED;
        }
    }

    NIXL_INFO << "Done with binding";

    /* Listen for clients: */
    if (listen(oob_sock_server, SOMAXCONN) < 0) {
        NIXL_ERROR << "Error while listening";
        close(oob_sock_server);
        free((void *)pthrStop);
        pthrStop = nullptr;
        return NIXL_ERR_NOT_SUPPORTED;
    }
    NIXL_INFO << "Listening for incoming connections";

    // Start the thread
    // TODO [Relaxed mem] mem barrier to ensure pthr_x updates are complete
    // new (&pthr) std::thread(&nixlDocaEngine::threadProgressFunc, this);

    cuCtxGetCurrent(&main_cuda_ctx);

    result = pthread_create(&server_thread_id, nullptr, threadProgressFunc, (void *)this);
    if (result != 0) {
        NIXL_ERROR << "Failed to create threadProgressFunc thread";
        close(oob_sock_server);
        free((void *)pthrStop);
        pthrStop = nullptr;
        return NIXL_ERR_BACKEND;
    }
    serverThreadStarted = true;

    return NIXL_SUCCESS;
}

void
nixlDocaEngine::progressThreadStop() {
    if (!serverThreadStarted) {
        return;
    }

    ACCESS_ONCE(*pthrStop) = 1;
    std::atomic_thread_fence(std::memory_order_seq_cst);

    const int active_socket = activeOobSocket.exchange(-1);
    if (active_socket >= 0) {
        shutdown(active_socket, SHUT_RDWR);
    }
    shutdown(oob_sock_server, SHUT_RDWR);
    pthread_join(server_thread_id, nullptr);
    serverThreadStarted = false;
    close(oob_sock_server);
    free((void *)pthrStop);
    pthrStop = nullptr;
}

bool
nixlDocaEngine::launchProgress() {
    nixl::doca::cudaDeviceGuard cuda_device(gdevs[0].first);
    if (cuda_device.status() != cudaSuccess ||
        doca_kernel_progress(wait_stream,
                             xferReqRingGpu,
                             gpu_state_gpu,
                             notif_fill_gpu,
                             notif_progress_gpu,
                             notif_send_gpu,
                             host_state_gpu_,
                             progressOwnerCount_) != DOCA_SUCCESS) {
        NIXL_ERROR << "Failed to launch the GPUNETIO progress kernel";
        markFailed();
        return false;
    }
    return true;
}

bool
nixlDocaEngine::holdPosts(std::chrono::steady_clock::time_point deadline) {
    // No new posts or notifications until releasePosts() or resumeProgress(). A genNotif() keeps
    // the gate until its SEND completes, so taking it is bounded by the deadline too.
    if (!postGate_.try_lock_until(deadline)) {
        return false;
    }
    nixl::doca::cudaDeviceGuard cuda_device(gdevs[0].first);
    // A post kernel can wait for this progress kernel to retire CQEs, so let every launched
    // transfer finish first.
    for (uint32_t pending = launchedSlots_.load(std::memory_order_acquire); pending != 0;
         pending = launchedSlots_.load(std::memory_order_acquire)) {
        for (uint32_t bits = pending; bits != 0; bits &= bits - 1) {
            const auto pos = static_cast<uint32_t>(std::countr_zero(bits));
            const uint32_t state = std::atomic_ref<uint32_t>(host_state_cpu_->slot[pos])
                                       .load(std::memory_order_acquire);
            if (state == DOCA_XFER_STATE_COMPLETE || state == DOCA_XFER_STATE_ERROR) {
                launchedSlots_.fetch_and(~(1U << pos), std::memory_order_acq_rel);
            }
        }
        // A progress kernel that already ended on a CUDA error retires nothing.
        if (cudaStreamQuery(wait_stream) != cudaErrorNotReady) {
            NIXL_ERROR << "GPUNETIO progress kernel is not running; not waiting for posted work";
            return true;
        }
        if (std::chrono::steady_clock::now() > deadline) {
            postGate_.unlock();
            return false;
        }
        std::this_thread::yield();
    }
    return true;
}

void
nixlDocaEngine::releasePosts() {
    postGate_.unlock();
}

bool
nixlDocaEngine::pauseProgress() {
    nixl::doca::cudaDeviceGuard cuda_device(gdevs[0].first);
    *reinterpret_cast<volatile uint32_t *>(&gpu_state_cpu->pause) = 1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const cudaError_t result = cudaStreamSynchronize(wait_stream);
    if (result != cudaSuccess) {
        NIXL_ERROR << "Failed to pause the GPUNETIO progress kernel: "
                   << cudaGetErrorString(result);
        return false;
    }
    return true;
}

void
nixlDocaEngine::resumeProgress() {
    *reinterpret_cast<volatile uint32_t *>(&gpu_state_cpu->pause) = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    launchProgress();
    postGate_.unlock();
}

uint32_t
nixlDocaEngine::getGpuCudaId() {
    return gdevs[0].first;
}

nixl_status_t
nixlDocaEngine::addRdmaQp(const std::string &remote_agent) {
    doca_error_t result;
    std::lock_guard<std::mutex> lock(qpLock);

    NIXL_DEBUG << "addRdmaQp for " << remote_agent << std::endl;

    // if client or server already created this QP, no need to re-create
    if (qpMap.find(remote_agent) != qpMap.end()) {
        return NIXL_IN_PROG;
    }
    if (retainedQp_ != nullptr || qpRollbackFailed_) {
        return NIXL_ERR_BACKEND;
    }

    NIXL_DEBUG << "DOCA addRdmaQp for remote " << remote_agent << std::endl;

    nixl::doca::cudaDeviceGuard cuda_device(gdevs[0].first);
    if (cuda_device.status() != cudaSuccess) {
        NIXL_ERROR << "Failed to select CUDA device " << gdevs[0].first
                   << " for QP setup: " << cudaGetErrorString(cuda_device.status());
        return NIXL_ERR_BACKEND;
    }

    auto rdma_qp = std::make_unique<nixlDocaRdmaQp>();
    if (lagPortCount_ != 0) {
        rdma_qp->lagTxPort = 1 + qpMap.size() % lagPortCount_;
    }
    auto close_or_retain = [&]() {
        const bool data_closed = rdma_qp->closeDataQps();
        const bool notif_closed = rdma_qp->qp_notif == nullptr || rdma_qp->qp_notif->close();
        if (!data_closed || !notif_closed) {
            retainedQp_ = std::move(rdma_qp);
        }
    };
    auto create_qp = [&](bool compact_owner) {
        auto create = [&](uint32_t sges) {
            return std::make_unique<nixl::doca::verbs::qp>(
                gdevs[0].second,
                ddev,
                verbs_context,
                verbs_pd,
                RDMA_SEND_QUEUE_SIZE,
                RDMA_RECV_QUEUE_SIZE,
                DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB,
                sges);
        };
        const uint32_t sges = compact_owner ? compactSendMaxSges_ : 2;
        try {
            return create(sges);
        }
        catch (const nixl::doca::verbs::qp_create_error &error) {
            // The constructor propagates qp_create_error only after full rollback;
            // teardown failures propagate as teardown_error and bypass this handler.
            if (!compact_owner ||
                !nixl::gpunetio::canRetryDefaultCompactQp(
                    stridedRowsDefault_, qpMap.empty(), sges, error.status(), true)) {
                throw;
            }
            NIXL_INFO << error.what() << "; retrying the default compact QP with two SGEs";
            std::unique_ptr<nixl::doca::verbs::qp> fallback;
            try {
                fallback = create(DOCA_STRIDED_ONE_BB_ROWS_PER_WQE);
            }
            catch (...) {
                // Preserve both errors even when INFO logging is disabled. The
                // outer handler retains the retry's original error and cleanup state.
                NIXL_ERROR << "Default compact QP creation before retry: " << error.what();
                throw;
            }
            // qpLock also protects prepare's width snapshot. No peer has been
            // published, and all later peers use this fixed effective width.
            compactSendMaxSges_ = DOCA_STRIDED_ONE_BB_ROWS_PER_WQE;
            stridedRowsPerWqe_ = DOCA_STRIDED_ONE_BB_ROWS_PER_WQE;
            return fallback;
        }
    };
    try {
        rdma_qp->qp_data = create_qp(!orderedNotifications_ && dataQpCount_ == 1);
        if (dataQpCount_ > 1) {
            for (uint32_t index = 0; index < dataQpCount_; ++index) {
                auto qp = std::make_unique<nixl::doca::verbs::qp>(
                    gdevs[0].second,
                    ddev,
                    verbs_context,
                    verbs_pd,
                    RDMA_SEND_QUEUE_SIZE,
                    RDMA_RECV_QUEUE_SIZE,
                    DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB);
                rdma_qp->qpn_write.push_back(doca_verbs_qp_get_qpn(qp->get_qp()));
                rdma_qp->qp_write.push_back(std::move(qp));
            }
            rdma_qp->writeProgrammed.resize(dataQpCount_, false);
        }
        for (uint32_t index = 0; index < nativeQpCount_; ++index) {
            auto qp =
                std::make_unique<nixl::doca::verbs::qp>(gdevs[0].second,
                                                        ddev,
                                                        verbs_context,
                                                        verbs_pd,
                                                        RDMA_SEND_QUEUE_SIZE,
                                                        RDMA_RECV_QUEUE_SIZE,
                                                        DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB);
            rdma_qp->qpn_native.push_back(doca_verbs_qp_get_qpn(qp->get_qp()));
            rdma_qp->qp_native.push_back(std::move(qp));
        }
        rdma_qp->nativeProgrammed.resize(nativeQpCount_, false);
    }
    catch (const nixl::doca::verbs::teardown_error &e) {
        NIXL_ERROR << e.what();
        qpRollbackFailed_ = true;
        retainedQp_ = std::move(rdma_qp);
        return NIXL_ERR_BACKEND;
    }
    catch (const std::exception &e) {
        NIXL_ERROR << e.what();
        if (!rdma_qp->closeDataQps()) {
            retainedQp_ = std::move(rdma_qp);
        }
        return NIXL_ERR_BACKEND;
    }

    rdma_qp->qpn_data = doca_verbs_qp_get_qpn(rdma_qp->qp_data->get_qp());

    /* NOTIF QP */
    try {
        rdma_qp->qp_notif = create_qp(orderedNotifications_);
    }
    catch (const nixl::doca::verbs::teardown_error &e) {
        NIXL_ERROR << e.what();
        qpRollbackFailed_ = true;
        retainedQp_ = std::move(rdma_qp);
        return NIXL_ERR_BACKEND;
    }
    catch (const std::exception &e) {
        NIXL_ERROR << e.what();
        close_or_retain();
        return NIXL_ERR_BACKEND;
    }

    rdma_qp->qpn_notif = doca_verbs_qp_get_qpn(rdma_qp->qp_notif->get_qp());

    const size_t progress_bytes =
        sizeof(docaQpProgress) * (dataQpCount_ > 1 ? dataQpCount_ + 1 : 1);
    result = doca_gpu_mem_alloc(gdevs[0].second,
                                progress_bytes,
                                4096,
                                DOCA_GPU_MEM_TYPE_GPU,
                                (void **)&rdma_qp->progress_gpu,
                                nullptr);
    if (result != DOCA_SUCCESS || rdma_qp->progress_gpu == nullptr) {
        NIXL_ERROR << "Failed to allocate QP progress state " << doca_error_get_descr(result);
        close_or_retain();
        return NIXL_ERR_BACKEND;
    }

    cudaStream_t init_stream = nullptr;
    cudaError_t cuda_result = cudaStreamCreateWithFlags(&init_stream, cudaStreamNonBlocking);
    std::vector<docaQpProgress> states(progress_bytes / sizeof(docaQpProgress));
    for (auto &state : states) {
        state.owner = static_cast<uint32_t>(qpMap.size() % progressOwnerCount_);
    }
    if (cuda_result == cudaSuccess) {
        cuda_result = cudaMemcpyAsync(rdma_qp->progress_gpu,
                                      states.data(),
                                      progress_bytes,
                                      cudaMemcpyHostToDevice,
                                      init_stream);
    }
    if (cuda_result == cudaSuccess) {
        cuda_result = cudaStreamSynchronize(init_stream);
    }
    if (cuda_result == cudaSuccess) {
        cuda_result = cudaStreamDestroy(init_stream);
        init_stream = nullptr;
    }
    if (init_stream != nullptr) {
        cudaStreamDestroy(init_stream);
    }
    if (cuda_result != cudaSuccess) {
        NIXL_ERROR << "Failed to initialize QP progress state " << cudaGetErrorString(cuda_result);
        doca_gpu_mem_free(gdevs[0].second, rdma_qp->progress_gpu);
        rdma_qp->progress_gpu = nullptr;
        close_or_retain();
        return NIXL_ERR_BACKEND;
    }

    [[maybe_unused]] const bool inserted = qpMap.emplace(remote_agent, rdma_qp.get()).second;
    assert(inserted);
    rdma_qp.release();

    NIXL_DEBUG << "DOCA addRdmaQp new QP added for " << remote_agent << " progress owner "
               << states.front().owner;

    return NIXL_SUCCESS;
}

nixl_status_t
nixlDocaEngine::connectClientRdmaQp(int oob_sock_client, const std::string &remote_agent) {
    doca_error_t result;
    struct nixlDocaRdmaQp *rdma_qp;
    uint32_t lack = 0, rack = 1;
    uint32_t remote_qpn_data = 0, remote_qpn_notif = 0, remote_lid = 0;
    std::vector<uint32_t> remote_write_qpns;
    std::vector<uint32_t> remote_native_qpns;
    doca_verbs_gid remote_gid{};

    {
        std::lock_guard<std::mutex> lock(qpLock);
        auto qp = qpMap.find(remote_agent);
        if (qp == qpMap.end()) {
            return NIXL_ERR_INVALID_PARAM;
        }
        rdma_qp = qp->second;
    }

    NIXL_DEBUG << "connectClientRdmaQp: Send to server data qp connection details";
    // Data QP
    if (!sendDataQps(oob_sock_client, *rdma_qp, dataQpCount_, nativeQpCount_)) {
        NIXL_ERROR << "Failed to send connection details";
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return NIXL_ERR_BACKEND;
    }

    // Notif QP
    if (!sendAll(oob_sock_client, &rdma_qp->qpn_notif, sizeof(uint32_t))) {
        NIXL_ERROR << "Failed to send connection details";
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return NIXL_ERR_BACKEND;
    }

    if (!sendAll(oob_sock_client, &gid.raw, sizeof(gid.raw))) {
        NIXL_ERROR << "Failed to send local GID raw address";
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return NIXL_ERR_BACKEND;
    }

    if (!sendAll(oob_sock_client, &lid, sizeof(uint32_t))) {
        NIXL_ERROR << "Failed to send LID address";
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return NIXL_ERR_BACKEND;
    }

    // Data QP
    NIXL_DEBUG << "connectClientRdmaQp: Receive client remote data qp connection details";
    const auto data_qp_status = recvDataQps(oob_sock_client,
                                            dataQpCount_,
                                            nativeQpCount_,
                                            remote_qpn_data,
                                            remote_write_qpns,
                                            remote_native_qpns);
    if (data_qp_status != NIXL_SUCCESS) {
        NIXL_ERROR << "Failed to receive remote connection details";
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return data_qp_status;
    }

    // Notif QP
    NIXL_INFO << "Receive remote notif qp connection details";
    if (!recvAll(oob_sock_client, &remote_qpn_notif, sizeof(uint32_t))) {
        NIXL_ERROR << "Failed to receive remote connection details";
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return NIXL_ERR_BACKEND;
    }

    if (!recvAll(oob_sock_client, &remote_gid.raw, sizeof(gid.raw))) {
        NIXL_ERROR << "Failed to receive remote GID raw address";
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return NIXL_ERR_BACKEND;
    }

    if (!recvAll(oob_sock_client, &remote_lid, sizeof(uint32_t))) {
        NIXL_ERROR << "Failed to receive remote GID address";
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return NIXL_ERR_BACKEND;
    }

    // Avoid duplicating RDMA connection to the same QP by client/server threads
    NIXL_DEBUG << "connectClientRdmaQp: before lock";
    // std::lock_guard<std::mutex> lock(connectLock);
    std::unique_lock<std::mutex> lock(connectLock);
    if (rdma_qp->dataProgrammed || rdma_qp->notifProgrammed) {
        if (rdma_qp->rqpn_data != remote_qpn_data || rdma_qp->rqpn_write != remote_write_qpns ||
            rdma_qp->rqpn_native != remote_native_qpns || rdma_qp->rqpn_notif != remote_qpn_notif ||
            rdma_qp->remote_lid != remote_lid ||
            memcmp(rdma_qp->remote_gid.raw, remote_gid.raw, sizeof(remote_gid.raw)) != 0) {
            NIXL_ERROR << "Remote QP route changed during retry";
            return NIXL_ERR_BACKEND;
        }
    } else {
        rdma_qp->rqpn_data = remote_qpn_data;
        rdma_qp->rqpn_write = remote_write_qpns;
        rdma_qp->rqpn_native = remote_native_qpns;
        rdma_qp->rqpn_notif = remote_qpn_notif;
        rdma_qp->remote_gid = remote_gid;
        rdma_qp->remote_lid = remote_lid;
    }
    if (connMap.find(remote_agent) != connMap.end()) {
        NIXL_INFO << "QP for " << remote_agent << " already connected" << std::endl;
        goto sync;
    }

    /* Connect local rdma to the remote rdma */
    NIXL_DEBUG << "Connect DOCA RDMA to remote RDMA -- data";
    if (!rdma_qp->dataProgrammed) {
        result = connect_verbs_qp(this,
                                  rdma_qp->qp_data->get_qp(),
                                  remote_qpn_data,
                                  remote_gid,
                                  remote_lid,
                                  rdma_qp->lagTxPort);
        if (result != DOCA_SUCCESS) {
            NIXL_ERROR << "Function connect_verbs_qp data failed " << doca_error_get_descr(result);
            return NIXL_ERR_BACKEND;
        }
        rdma_qp->dataProgrammed = true;
    }

    for (size_t index = 0; index < rdma_qp->qp_write.size(); ++index) {
        if (!rdma_qp->writeProgrammed[index]) {
            const uint8_t write_port =
                lagPortCount_ == 0 ? 0 : 1 + (rdma_qp->lagTxPort - 1 + index) % lagPortCount_;
            result = connect_verbs_qp(this,
                                      rdma_qp->qp_write[index]->get_qp(),
                                      remote_write_qpns[index],
                                      remote_gid,
                                      remote_lid,
                                      write_port);
            if (result != DOCA_SUCCESS) {
                NIXL_ERROR << "Failed to connect striped WRITE QP " << index;
                return NIXL_ERR_BACKEND;
            }
            rdma_qp->writeProgrammed[index] = true;
        }
    }

    for (size_t index = 0; index < rdma_qp->qp_native.size(); ++index) {
        if (!rdma_qp->nativeProgrammed[index]) {
            result = connect_verbs_qp(this,
                                      rdma_qp->qp_native[index]->get_qp(),
                                      remote_native_qpns[index],
                                      remote_gid,
                                      remote_lid);
            if (result != DOCA_SUCCESS) {
                NIXL_ERROR << "Failed to connect device GET QP " << index;
                return NIXL_ERR_BACKEND;
            }
            rdma_qp->nativeProgrammed[index] = true;
        }
    }

    /* Connect local rdma to the remote rdma */
    NIXL_DEBUG << "Connect DOCA RDMA to remote RDMA -- notif";
    if (!rdma_qp->notifProgrammed) {
        result = connect_verbs_qp(this,
                                  rdma_qp->qp_notif->get_qp(),
                                  remote_qpn_notif,
                                  remote_gid,
                                  remote_lid,
                                  rdma_qp->lagTxPort);
        if (result != DOCA_SUCCESS) {
            NIXL_ERROR << "Function connect_verbs_qp notif failed " << doca_error_get_descr(result);
            return NIXL_ERR_BACKEND;
        }
        rdma_qp->notifProgrammed = true;
    }

    // QP programming is complete even if the final ACK exchange later fails.
    // A retry must skip another QP state transition and repeat only the handshake.
    connMap[remote_agent] = 1;

sync:
    lock.unlock();
    NIXL_DEBUG << "Client recv lack";
    if (!recvAll(oob_sock_client, &lack, sizeof(uint32_t))) {
        NIXL_ERROR << "Failed to receive remote ACK connection";
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return NIXL_ERR_BACKEND;
    }

    NIXL_DEBUG << "Client received lack " << lack;
    if (lack != 1) {
        NIXL_ERROR << "Wrong remote ACK connection value " << lack;
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return NIXL_ERR_BACKEND;
    }

    NIXL_DEBUG << "Client sending rack" << rack;
    if (!sendAll(oob_sock_client, &rack, sizeof(uint32_t))) {
        NIXL_ERROR << "Failed to send connection details";
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return NIXL_ERR_BACKEND;
    }

    return NIXL_SUCCESS;
}

nixl_status_t
nixlDocaEngine::recvRemoteAgentName(int oob_sock_client, std::string &remote_agent) {
    size_t msg_size;

    // Msg
    if (!recvAll(oob_sock_client, &msg_size, sizeof(size_t))) {
        NIXL_ERROR << "Failed to recv msg details";
        return NIXL_ERR_BACKEND;
    }

    if (!isValidGpunetioAgentNameSize(msg_size)) {
        NIXL_ERROR << "recvRemoteAgentName received invalid msg size " << msg_size;
        return NIXL_ERR_BACKEND;
    }

    remote_agent.resize(msg_size);

    if (!recvAll(oob_sock_client, remote_agent.data(), msg_size)) {
        NIXL_ERROR << "Failed to recv msg details";
        return NIXL_ERR_BACKEND;
    }

    return NIXL_SUCCESS;
}

nixl_status_t
nixlDocaEngine::sendLocalAgentName(int oob_sock_client) {
    size_t agent_size = localAgent.size();

    if (!isValidGpunetioAgentNameSize(agent_size)) {
        NIXL_ERROR << "sendLocalAgentName has invalid msg size " << agent_size;
        return NIXL_ERR_INVALID_PARAM;
    }

    if (!sendAll(oob_sock_client, &agent_size, sizeof(size_t))) {
        NIXL_ERROR << "Failed to send connection details";
        return NIXL_ERR_BACKEND;
    }

    if (!sendAll(oob_sock_client, localAgent.c_str(), localAgent.size())) {
        NIXL_ERROR << "Failed to send connection details";
        return NIXL_ERR_BACKEND;
    }

    NIXL_INFO << " sendLocalAgentName localAgent " << localAgent << std::endl;

    return NIXL_SUCCESS;
}

nixl_status_t
nixlDocaEngine::connectServerRdmaQp(int oob_sock_client, const std::string &remote_agent) {
    doca_error_t result;
    struct nixlDocaRdmaQp *rdma_qp;
    uint32_t lack = 0, rack = 1;
    uint32_t remote_qpn_data = 0, remote_qpn_notif = 0, remote_lid = 0;
    std::vector<uint32_t> remote_write_qpns;
    std::vector<uint32_t> remote_native_qpns;
    doca_verbs_gid remote_gid{};

    {
        std::lock_guard<std::mutex> lock(qpLock);
        auto qp = qpMap.find(remote_agent);
        if (qp == qpMap.end()) {
            return NIXL_ERR_INVALID_PARAM;
        }
        rdma_qp = qp->second;
    }

    NIXL_DEBUG << "DOCA connectServerRdmaQp for agent " << remote_agent.c_str();

    // Data QP
    NIXL_DEBUG << "Server Receive client remote data qp connection details";
    const auto data_qp_status = recvDataQps(oob_sock_client,
                                            dataQpCount_,
                                            nativeQpCount_,
                                            remote_qpn_data,
                                            remote_write_qpns,
                                            remote_native_qpns);
    if (data_qp_status != NIXL_SUCCESS) {
        if (data_qp_status == NIXL_ERR_INVALID_PARAM &&
            dataQpnCount(dataQpCount_, nativeQpCount_) > 1) {
            // Let the peer diagnose the QP set mismatch from our header, not EOF.
            sendDataQps(oob_sock_client, *rdma_qp, dataQpCount_, nativeQpCount_);
        }
        NIXL_ERROR << "Failed to receive remote connection details";
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return data_qp_status;
    }

    // Notif QP
    NIXL_DEBUG << "Server Receive remote notif qp connection details";
    if (!recvAll(oob_sock_client, &remote_qpn_notif, sizeof(uint32_t))) {
        NIXL_ERROR << "Failed to receive remote connection details";
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return NIXL_ERR_BACKEND;
    }

    if (!recvAll(oob_sock_client, &remote_gid.raw, sizeof(gid.raw))) {
        NIXL_ERROR << "Failed to receive remote GID raw address";
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return NIXL_ERR_BACKEND;
    }

    if (!recvAll(oob_sock_client, &remote_lid, sizeof(uint32_t))) {
        NIXL_ERROR << "Failed to receive remote GID address";
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return NIXL_ERR_BACKEND;
    }

    // Data QP
    NIXL_DEBUG << "Server Send remote notif qp connection details";
    if (!sendDataQps(oob_sock_client, *rdma_qp, dataQpCount_, nativeQpCount_)) {
        NIXL_ERROR << "Failed to send connection details";
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return NIXL_ERR_BACKEND;
    }

    // Notif QP
    NIXL_DEBUG << "Server Send remote notif qp connection details";
    if (!sendAll(oob_sock_client, &rdma_qp->qpn_notif, sizeof(uint32_t))) {
        NIXL_ERROR << "Failed to send connection details";
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return NIXL_ERR_BACKEND;
    }

    if (!sendAll(oob_sock_client, &gid.raw, sizeof(gid.raw))) {
        NIXL_ERROR << "Failed to send local GID raw address";
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return NIXL_ERR_BACKEND;
    }

    NIXL_DEBUG << "Server Send remote notif qp connection details 4";
    if (!sendAll(oob_sock_client, &lid, sizeof(uint32_t))) {
        NIXL_ERROR << "Failed to send local GID address";
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return NIXL_ERR_BACKEND;
    }

    // Avoid duplicating RDMA connection to the same QP by client/server threads
    NIXL_DEBUG << "connectServerRdmaQp: before lock";
    // std::lock_guard<std::mutex> lock(connectLock);
    std::unique_lock<std::mutex> lock(connectLock);
    if (rdma_qp->dataProgrammed || rdma_qp->notifProgrammed) {
        if (rdma_qp->rqpn_data != remote_qpn_data || rdma_qp->rqpn_write != remote_write_qpns ||
            rdma_qp->rqpn_native != remote_native_qpns || rdma_qp->rqpn_notif != remote_qpn_notif ||
            rdma_qp->remote_lid != remote_lid ||
            memcmp(rdma_qp->remote_gid.raw, remote_gid.raw, sizeof(remote_gid.raw)) != 0) {
            NIXL_ERROR << "Remote QP route changed during retry";
            return NIXL_ERR_BACKEND;
        }
    } else {
        rdma_qp->rqpn_data = remote_qpn_data;
        rdma_qp->rqpn_write = remote_write_qpns;
        rdma_qp->rqpn_native = remote_native_qpns;
        rdma_qp->rqpn_notif = remote_qpn_notif;
        rdma_qp->remote_gid = remote_gid;
        rdma_qp->remote_lid = remote_lid;
    }
    if (connMap.find(remote_agent) != connMap.end()) {
        NIXL_DEBUG << "QP for " << remote_agent << " already connected";
        goto sync;
    }

    /* Connect local rdma to the remote rdma */
    NIXL_DEBUG << "Connect DOCA RDMA to remote RDMA -- data";
    if (!rdma_qp->dataProgrammed) {
        result = connect_verbs_qp(this,
                                  rdma_qp->qp_data->get_qp(),
                                  remote_qpn_data,
                                  remote_gid,
                                  remote_lid,
                                  rdma_qp->lagTxPort);
        if (result != DOCA_SUCCESS) {
            NIXL_ERROR << "Function connect_verbs_qp data failed " << doca_error_get_descr(result);
            return NIXL_ERR_BACKEND;
        }
        rdma_qp->dataProgrammed = true;
    }

    for (size_t index = 0; index < rdma_qp->qp_write.size(); ++index) {
        if (!rdma_qp->writeProgrammed[index]) {
            const uint8_t write_port =
                lagPortCount_ == 0 ? 0 : 1 + (rdma_qp->lagTxPort - 1 + index) % lagPortCount_;
            result = connect_verbs_qp(this,
                                      rdma_qp->qp_write[index]->get_qp(),
                                      remote_write_qpns[index],
                                      remote_gid,
                                      remote_lid,
                                      write_port);
            if (result != DOCA_SUCCESS) {
                NIXL_ERROR << "Failed to connect striped WRITE QP " << index;
                return NIXL_ERR_BACKEND;
            }
            rdma_qp->writeProgrammed[index] = true;
        }
    }

    for (size_t index = 0; index < rdma_qp->qp_native.size(); ++index) {
        if (!rdma_qp->nativeProgrammed[index]) {
            result = connect_verbs_qp(this,
                                      rdma_qp->qp_native[index]->get_qp(),
                                      remote_native_qpns[index],
                                      remote_gid,
                                      remote_lid);
            if (result != DOCA_SUCCESS) {
                NIXL_ERROR << "Failed to connect device GET QP " << index;
                return NIXL_ERR_BACKEND;
            }
            rdma_qp->nativeProgrammed[index] = true;
        }
    }

    /* Connect local rdma to the remote rdma */
    NIXL_DEBUG << "Connect DOCA RDMA to remote RDMA -- notif";
    if (!rdma_qp->notifProgrammed) {
        result = connect_verbs_qp(this,
                                  rdma_qp->qp_notif->get_qp(),
                                  remote_qpn_notif,
                                  remote_gid,
                                  remote_lid,
                                  rdma_qp->lagTxPort);
        if (result != DOCA_SUCCESS) {
            NIXL_ERROR << "Function connect_verbs_qp notif failed " << doca_error_get_descr(result);
            return NIXL_ERR_BACKEND;
        }
        rdma_qp->notifProgrammed = true;
    }

    // QP programming is complete even if the final ACK exchange later fails.
    // A retry must skip another QP state transition and repeat only the handshake.
    connMap[remote_agent] = 1;

sync:
    lock.unlock();

    NIXL_DEBUG << "Server send rack " << rack;
    if (!sendAll(oob_sock_client, &rack, sizeof(uint32_t))) {
        NIXL_ERROR << "Failed to send connection details";
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return NIXL_ERR_BACKEND;
    }

    NIXL_DEBUG << "Server recv lack";
    if (!recvAll(oob_sock_client, &lack, sizeof(uint32_t))) {
        NIXL_ERROR << "Failed to receive remote ACK connection";
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return NIXL_ERR_BACKEND;
    }

    NIXL_DEBUG << "Server received lack " << lack;
    if (lack != 1) {
        NIXL_ERROR << "Wrong remote ACK connection value " << lack;
        result = DOCA_ERROR_CONNECTION_ABORTED;
        return NIXL_ERR_BACKEND;
    }

    return NIXL_SUCCESS;
}

/****************************************
 * Connection management
 *****************************************/

nixl_status_t
nixlDocaEngine::getConnInfo(std::string &str) const {
    std::stringstream ss;
    ss << (int)ipv4_addr[0] << "." << (int)ipv4_addr[1] << "." << (int)ipv4_addr[2] << "."
       << (int)ipv4_addr[3];
    str = formatGpunetioOobEndpoint(ss.str(), local_port);
    return NIXL_SUCCESS;
}

nixl_status_t
nixlDocaEngine::connect(const std::string &remote_agent) {
    // Already connected to remote QP at loadRemoteConnInfo time
    // TODO: Connect part should be moved here from loadRemoteConnInfo
    return NIXL_SUCCESS;
}

nixl_status_t
nixlDocaEngine::disconnect(const std::string &remote_agent) {
    // Disconnection should be handled here
    return NIXL_SUCCESS;
}

nixl_status_t
nixlDocaEngine::loadRemoteConnInfo(const std::string &remote_agent,
                                   const std::string &remote_conn_info) {

    int oob_sock_client;

    GpunetioOobEndpoint endpoint;
    try {
        endpoint = parseGpunetioOobEndpoint(remote_conn_info);
    }
    catch (const std::invalid_argument &error) {
        NIXL_ERROR << error.what();
        return NIXL_ERR_INVALID_PARAM;
    }

    // TODO: Connect part should be moved into connect() method
    nixlDocaConnection conn;
    conn.remoteAgent = remote_agent;
    conn.connected = false;
    {
        std::lock_guard<std::mutex> lock(remoteConnLock);
        if (!remoteConnMap.emplace(remote_agent, conn).second) {
            return NIXL_ERR_INVALID_PARAM;
        }
    }
    auto clear_pending = [&]() {
        std::lock_guard<std::mutex> lock(remoteConnLock);
        auto pending = remoteConnMap.find(remote_agent);
        if (pending != remoteConnMap.end() && !pending->second.connected) {
            remoteConnMap.erase(pending);
        }
    };

    int ret = oob_connection_client_setup(endpoint.ipv4.c_str(), &oob_sock_client, endpoint.port);
    if (ret < 0) {
        NIXL_ERROR << "Can't connect to server " << ret;
        clear_pending();
        return NIXL_ERR_BACKEND;
    }

    NIXL_INFO << "loadRemoteConnInfo calling addRdmaQp for " << remote_agent.c_str();
    nixl_status_t status = sendLocalAgentName(oob_sock_client);
    if (status == NIXL_SUCCESS) {
        status = addRdmaQp(remote_agent);
    }
    if (status == NIXL_IN_PROG) {
        status = NIXL_SUCCESS;
    }
    if (status == NIXL_SUCCESS) {
        status = nixlDocaInitNotif(remote_agent, ddev, gdevs[0].second);
    }
    if (status == NIXL_SUCCESS) {
        status = connectClientRdmaQp(oob_sock_client, remote_agent);
    }
    if (status != NIXL_SUCCESS) {
        close(oob_sock_client);
        clear_pending();
        return status;
    }

    conn.connected = true;
    {
        std::lock_guard<std::mutex> lock(remoteConnLock);
        remoteConnMap[remote_agent] = conn;
        NIXL_INFO << "remoteConnMap connected remote agent " << remote_agent << std::endl;
    }

    NIXL_INFO << "DOCA loadRemoteConnInfo connected agent " << remote_agent;

    close(oob_sock_client);

    return NIXL_SUCCESS;
}

/****************************************
 * Memory management
 *****************************************/
nixl_status_t
nixlDocaEngine::registerMem(const nixlBlobDesc &mem,
                            const nixl_mem_t &nixl_mem,
                            nixlBackendMD *&out) {
    auto priv = std::make_unique<nixlDocaPrivateMetadata>();
    std::stringstream ss;

    auto it = std::find_if(gdevs.begin(), gdevs.end(), [&mem](std::pair<uint32_t, doca_gpu *> &x) {
        return x.first == mem.devId;
    });

    // A DRAM devId does not name a GPU; only VRAM must belong to a visible device.
    if (nixl_mem == VRAM_SEG && it == gdevs.end()) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess ||
            mem.devId >= static_cast<uint64_t>(device_count)) {
            NIXL_ERROR << "Can't register memory for unknown device " << mem.devId;
            return NIXL_ERR_INVALID_PARAM;
        }
    }

    // A foreign payload GPU has no engine-owned DOCA handle; use its PeerDirect MR.
    doca_gpu *memory_gpu = it == gdevs.end() ? nullptr : it->second;
    nixl::doca::cudaDeviceGuard memory_device(
        nixl_mem == VRAM_SEG ? static_cast<uint32_t>(mem.devId) : gdevs[0].first);
    if (memory_device.status() != cudaSuccess) {
        return NIXL_ERR_BACKEND;
    }
    try {
        priv->mr =
            std::make_unique<nixl::doca::verbs::mr>(memory_gpu,
                                                    (void *)mem.addr,
                                                    1,
                                                    (size_t)mem.len,
                                                    pd,
                                                    nixl_mem == VRAM_SEG && memory_gpu != nullptr);
    }
    catch (const std::exception &e) {
        NIXL_ERROR << e.what();
        return NIXL_ERR_BACKEND;
    }

    priv->devId = static_cast<uint32_t>(mem.devId);
    priv->peerGpu = nixl_mem == VRAM_SEG && it == gdevs.end();
    ss << (uint32_t)priv->mr->get_rkey() << info_delimiter << ((uintptr_t)priv->mr->get_addr())
       << info_delimiter << ((size_t)priv->mr->get_tot_size());
    priv->remoteMrStr = ss.str();

    out = priv.release();

    return NIXL_SUCCESS;
}

nixl_status_t
nixlDocaEngine::deregisterMem(nixlBackendMD *meta) {
    nixlDocaPrivateMetadata *priv = (nixlDocaPrivateMetadata *)meta;

    delete priv;

    return NIXL_SUCCESS;
}

nixl_status_t
nixlDocaEngine::getPublicData(const nixlBackendMD *meta, std::string &str) const {
    const nixlDocaPrivateMetadata *priv = (nixlDocaPrivateMetadata *)meta;
    str = priv->remoteMrStr;
    return NIXL_SUCCESS;
}

nixl_status_t
nixlDocaEngine::loadRemoteMD(const nixlBlobDesc &input,
                             const nixl_mem_t &nixl_mem,
                             const std::string &remote_agent,
                             nixlBackendMD *&output) {
    // TODO: connection setup should move to connect
    nixlDocaConnection conn;
    auto md = std::make_unique<nixlDocaPublicMetadata>();
    {
        std::lock_guard<std::mutex> lock(remoteConnLock);
        auto search = remoteConnMap.find(remote_agent);
        if (search == remoteConnMap.end()) {
            return NIXL_ERR_NOT_FOUND;
        }
        conn = search->second;
    }

    // directly copy underlying conn struct
    md->conn = conn;

    uint32_t rkey;
    uintptr_t addr;
    size_t tot_size;
    if (!parseRemoteMetadata(input.metaInfo, rkey, addr, tot_size)) {
        NIXL_ERROR << "Malformed remote metadata from " << remote_agent;
        return NIXL_ERR_INVALID_PARAM;
    }

    // Empty mmap, filled with imported data
    try {
        md->mr = std::make_unique<nixl::doca::verbs::mr>((void *)addr, tot_size, rkey);
    }
    catch (const std::exception &e) {
        NIXL_ERROR << e.what();
        return NIXL_ERR_BACKEND;
    }

    output = md.release();

    return NIXL_SUCCESS;
}

nixl_status_t
nixlDocaEngine::unloadMD(nixlBackendMD *input) {
    delete static_cast<nixlDocaPublicMetadata *>(input);
    return NIXL_SUCCESS;
}

/****************************************
 * Data movement
 *****************************************/
template<bool Strided>
nixl_status_t
nixlDocaEngine::prepXferImpl(const nixl_xfer_op_t &operation,
                             const nixl_meta_dlist_t &local,
                             const nixl_meta_dlist_t &remote,
                             const std::string &remote_agent,
                             nixlBackendReqH *&handle,
                             const nixl_opt_b_args_t *opt_args,
                             const nixl::gpunetio::stridedWritePlan *strided_plan) const {
    uint32_t pos;
    nixlDocaBckndReq *treq;
    nixlDocaPrivateMetadata *lmd;
    nixlDocaPublicMetadata *rmd;
    const uint32_t lcnt = (uint32_t)local.descCount();
    const uint32_t rcnt = (uint32_t)remote.descCount();
    uint32_t stream_id = DOCA_POST_STREAM_NUM;
    struct nixlDocaRdmaQp *rdma_qp;
    uintptr_t notif_addr;


    if (operation != NIXL_READ && operation != NIXL_WRITE) {
        return NIXL_ERR_INVALID_PARAM;
    }
    if (lcnt != rcnt || lcnt == 0) {
        return NIXL_ERR_INVALID_PARAM;
    }
    // Descriptors above the SDK transfer limit are split over several WQEs. The ring must hold
    // the WQEs of the request even if no descriptor is merged or paired.
    constexpr uint64_t max_wqes = uint64_t{DOCA_XFER_REQ_SIZE} * DOCA_XFER_REQ_MAX;
    uint64_t wqe_count = 0;
    const bool byte_striping = operation == NIXL_WRITE && dataQpCount_ > 1 && writeStripeBytes_;
    size_t write_bytes = 0;
    for (uint32_t idx = 0; idx < lcnt; idx++) {
        if (local[idx].len != remote[idx].len) {
            return NIXL_ERR_INVALID_PARAM;
        }
        wqe_count += nixl::gpunetio::descriptorWqeCount(local[idx].len);
        if (wqe_count > max_wqes) {
            return NIXL_ERR_INVALID_PARAM;
        }
        if (byte_striping) {
            write_bytes += local[idx].len;
        }
    }

    const uint32_t qps_used = byte_striping ?
        static_cast<uint32_t>(std::max<size_t>(
            1, std::min<size_t>(write_bytes / writeStripeMinBytes_, dataQpCount_))) :
        1;
    uint32_t owner = 0;
    auto owner_budget = [&](uint32_t qp) {
        return write_bytes / qps_used + (qp < write_bytes % qps_used);
    };
    size_t owner_remaining = owner_budget(0);

    if (operation == NIXL_WRITE && dataQpCount_ > 1 && opt_args != nullptr &&
        !opt_args->customParam.empty()) {
        return NIXL_ERR_NOT_SUPPORTED;
    }

    // Hold the existing QP lookup lock through compact-width selection and the
    // original validation sequence, so first-peer fallback cannot race preparation.
    std::unique_lock<std::mutex> qp_lock(qpLock, std::defer_lock);
    uint32_t compact_rows = DOCA_STRIDED_ONE_BB_ROWS_PER_WQE;
    if constexpr (Strided) {
        qp_lock.lock();
        compact_rows = stridedRowsPerWqe_;
    }
    uint32_t strided_group = 1;
    uint32_t strided_runs_per_entry = 0;
    size_t local_stride_bytes = 0;
    size_t remote_stride_bytes = 0;
    if constexpr (Strided) {
        const auto &plan = *strided_plan;
        const auto max = std::numeric_limits<size_t>::max();
        if (opt_args->customParam.size() == sizeof(cudaStream_t) || operation != NIXL_WRITE ||
            lcnt < 2 || plan.itemSize > max / plan.rows || plan.itemSize > max / plan.localStride ||
            plan.itemSize > max / plan.remoteStride ||
            plan.itemSize > DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE || local[lcnt - 1].len == 0 ||
            local[lcnt - 1].len > DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE) {
            return NIXL_ERR_INVALID_PARAM;
        }
        local_stride_bytes = size_t(plan.itemSize) * plan.localStride;
        remote_stride_bytes = size_t(plan.itemSize) * plan.remoteStride;
        if (plan.remoteStride == 1) {
            // Contiguous remote rows: one WRITE gathers several, by default as many as a WQE
            // holds (one BB without one CQE per slot). The NIC cuts each WRITE into MTU-size
            // packets, so larger WRITEs keep packets full and take fewer WQEs and ACKs.
            const uint32_t most =
                sparseCqes_ ? DOCA_STRIDED_MAX_ROWS_PER_WQE : DOCA_STRIDED_ONE_BB_ROWS_PER_WQE;
            const uint32_t wanted = std::min(compact_rows != 0 ? compact_rows : most, most);
            strided_group = static_cast<uint32_t>(std::max<uint64_t>(
                1,
                std::min<uint64_t>(wanted, DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE / plan.itemSize)));
        }
        const uint64_t per_run = (uint64_t(plan.rows) + strided_group - 1) / strided_group;
        if (per_run >= DOCA_XFER_REQ_SIZE) {
            return NIXL_ERR_NOT_SUPPORTED;
        }
        strided_runs_per_entry =
            std::min<uint32_t>(DOCA_STRIDED_WRITE_RUNS, (DOCA_XFER_REQ_SIZE - 1) / per_run);
        if ((lcnt - 1 + strided_runs_per_entry - 1) / strided_runs_per_entry > DOCA_XFER_REQ_MAX) {
            return NIXL_ERR_NOT_SUPPORTED;
        }
        for (uint32_t idx = 0; idx + 1 < lcnt; ++idx) {
            lmd = static_cast<nixlDocaPrivateMetadata *>(local[idx].metadataP);
            rmd = static_cast<nixlDocaPublicMetadata *>(remote[idx].metadataP);
            if (local[idx].len != size_t(plan.rows) * plan.itemSize ||
                !nixl::gpunetio::stridedSpanCovered(local[idx].addr,
                                                    plan.rows,
                                                    plan.itemSize,
                                                    local_stride_bytes,
                                                    uintptr_t(lmd->mr->get_addr()),
                                                    lmd->mr->get_tot_size()) ||
                !nixl::gpunetio::stridedSpanCovered(remote[idx].addr,
                                                    plan.rows,
                                                    plan.itemSize,
                                                    remote_stride_bytes,
                                                    uintptr_t(rmd->mr->get_addr()),
                                                    rmd->mr->get_tot_size())) {
                return NIXL_ERR_INVALID_PARAM;
            }
        }
    }

    for (uint32_t idx = 0; idx < lcnt; idx++) {
        lmd = (nixlDocaPrivateMetadata *)local[idx].metadataP;
        if (lmd->peerGpu && !Strided && opt_args && !opt_args->customParam.empty()) {
            NIXL_ERROR << "Attached CUDA streams are not supported for peer-GPU payloads";
            return NIXL_ERR_NOT_SUPPORTED;
        }
    }

    {
        if (!qp_lock.owns_lock()) {
            qp_lock.lock();
        }
        auto search = qpMap.find(remote_agent);
        if (search == qpMap.end()) {
            NIXL_ERROR << "Can't find remote_agent " << remote_agent;
            return NIXL_ERR_INVALID_PARAM;
        }
        rdma_qp = search->second;
    }
    qp_lock.unlock();

    treq = new nixlDocaBckndReq;
    auto abandon_request = [&]() {
        for (uint32_t reserved_pos : treq->positions) {
            xferReqReserved_[reserved_pos].store(false, std::memory_order_release);
        }
        delete treq;
    };

    if (Strided || opt_args == nullptr || opt_args->customParam.empty()) {
        stream_id = xferStream.fetch_add(1) % static_cast<uint32_t>(nstreams);
        treq->stream = post_stream[stream_id];
    } else {
        if (opt_args->customParam.size() != sizeof(cudaStream_t)) {
            abandon_request();
            return NIXL_ERR_INVALID_PARAM;
        }
        std::memcpy(&treq->stream, opt_args->customParam.data(), sizeof(treq->stream));
        treq->attachedStream = true;
    }

    auto reserve_position = [&]() -> bool {
        for (uint32_t attempt = 0; attempt < DOCA_XFER_REQ_MAX; ++attempt) {
            const uint32_t candidate = xferRingPos.fetch_add(1) & DOCA_XFER_REQ_MASK;
            bool expected = false;
            if (xferReqReserved_[candidate].compare_exchange_strong(
                    expected, true, std::memory_order_acq_rel)) {
                pos = candidate;
                treq->positions.push_back(candidate);
                return true;
            }
        }
        NIXL_ERROR << "GPUNETIO transfer ring exhausted";
        return false;
    };

    treq->qpData = orderedNotifications_ ? rdma_qp->qp_notif->get_qp_gpu_dev() :
                                           rdma_qp->qp_data->get_qp_gpu_dev();
    const size_t request_count = Strided ?
        (lcnt - 1 + strided_runs_per_entry - 1) / strided_runs_per_entry :
        (byte_striping ? DOCA_XFER_REQ_MAX :
                         (wqe_count + DOCA_XFER_REQ_SIZE - 1) / DOCA_XFER_REQ_SIZE);
    treq->positions.reserve(request_count);
    if constexpr (Strided) {
        treq->stridedLaunches.reserve(request_count);
    }
    if (!reserve_position()) {
        abandon_request();
        return NIXL_ERR_BACKEND;
    }

    uint32_t desc_offset = 0;
    if constexpr (Strided) {
        const auto &plan = *strided_plan;
        while (desc_offset + 1 < lcnt) {
            docaStridedWriteLaunch launch{};
            launch.rows = plan.rows;
            launch.itemSize = plan.itemSize;
            launch.rowsPerWqe = strided_group;
            launch.localStrideBytes = local_stride_bytes;
            launch.remoteStrideBytes = remote_stride_bytes;
            while (desc_offset + 1 < lcnt && launch.count < strided_runs_per_entry) {
                const uint32_t idx = desc_offset++;
                lmd = static_cast<nixlDocaPrivateMetadata *>(local[idx].metadataP);
                rmd = static_cast<nixlDocaPublicMetadata *>(remote[idx].metadataP);
                launch.runs[launch.count++] = {
                    local[idx].addr, remote[idx].addr, lmd->mr->get_lkey(), rmd->mr->get_rkey()};
            }
            if (desc_offset + 1 == lcnt) {
                lmd = static_cast<nixlDocaPrivateMetadata *>(local[desc_offset].metadataP);
                rmd = static_cast<nixlDocaPublicMetadata *>(remote[desc_offset].metadataP);
                launch.tailLocal = local[desc_offset].addr;
                launch.tailRemote = remote[desc_offset].addr;
                launch.tailLocalKey = lmd->mr->get_lkey();
                launch.tailRemoteKey = rmd->mr->get_rkey();
                launch.tailSize = local[desc_offset].len;
            }

            docaSlotDesc staged{};
            staged.num = launch.count * ((plan.rows + strided_group - 1) / strided_group) +
                (launch.tailSize != 0);
            staged.has_notif_msg_idx = DOCA_NOTIF_NULL;
            staged.orderedNotif = orderedNotifications_;
            staged.qp_data = treq->qpData;
            staged.qp_notif = rdma_qp->qp_notif->get_qp_gpu_dev();
            staged.qp_progress = rdma_qp->progress_gpu;
            constexpr size_t control_offset = offsetof(docaSlotDesc, num);
            constexpr size_t control_size = offsetof(docaSlotDesc, lbuf2) - control_offset;
            std::memcpy(reinterpret_cast<char *>(&xferReqRingCpu[pos]) + control_offset,
                        reinterpret_cast<const char *>(&staged) + control_offset,
                        control_size);
            treq->stridedLaunches.push_back(launch);

            if (desc_offset + 1 < lcnt && !reserve_position()) {
                abandon_request();
                return NIXL_ERR_BACKEND;
            }
        }
    } else {
        // Bytes of local[desc_offset] already staged in earlier WQEs, possibly in an earlier slot.
        size_t split_offset = 0;
        do {
            if (byte_striping) {
                treq->qpOwners.push_back(owner);
            }
            docaSlotDesc staged_req{};
            staged_req.has_notif_msg_idx = DOCA_NOTIF_NULL;

            uint32_t chunk_desc_count = 0;
            size_t chunk_bytes = 0;
            while (desc_offset < lcnt && staged_req.num < DOCA_XFER_REQ_SIZE &&
                   (operation == NIXL_READ || chunk_desc_count < DOCA_XFER_REQ_SIZE)) {
                const uint32_t desc_idx = desc_offset;

                if (byte_striping && staged_req.num > 0 && chunk_bytes >= owner_remaining) {
                    break;
                }

                lmd = (nixlDocaPrivateMetadata *)local[desc_idx].metadataP;
                rmd = (nixlDocaPublicMetadata *)remote[desc_idx].metadataP;

                bool mergeable = false;
                if (operation == NIXL_READ && staged_req.num > 0) {
                    const uint32_t prev = staged_req.num - 1;
                    const nixl::gpunetio::readRange previous{staged_req.lbuf[prev],
                                                             staged_req.rbuf[prev],
                                                             staged_req.size[prev],
                                                             staged_req.lkey[prev],
                                                             staged_req.rkey[prev]};
                    const nixl::gpunetio::readRange next{local[desc_idx].addr,
                                                         remote[desc_idx].addr,
                                                         local[desc_idx].len,
                                                         lmd->mr->get_lkey(),
                                                         rmd->mr->get_rkey()};
                    constexpr size_t max_read_size =
                        std::min<size_t>(8ULL * 1024 * 1024, DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE);
                    mergeable = nixl::gpunetio::canCoalesceRead(previous, next, max_read_size);
                    if (mergeable) {
                        staged_req.size[prev] += local[desc_idx].len;
                    }
                }

                // After the input boundary, consume only extensions of the current READ run.
                if (chunk_desc_count >= DOCA_XFER_REQ_SIZE && !mergeable) {
                    break;
                }
                ++chunk_desc_count;
                if (mergeable) {
                    ++desc_offset;
                    continue;
                }

                const size_t remaining = local[desc_idx].len - split_offset;
                const size_t wqe_size = byte_striping ?
                    std::min({remaining,
                              owner_remaining - chunk_bytes,
                              size_t(DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE)}) :
                    std::min<size_t>(remaining, DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE);
                const size_t piece_offset = split_offset;
                const uint32_t idx = staged_req.num;
                staged_req.lbuf[idx] = local[desc_idx].addr + split_offset;
                staged_req.lkey[idx] = lmd->mr->get_lkey();
                staged_req.rbuf[idx] = remote[desc_idx].addr + split_offset;
                staged_req.rkey[idx] = rmd->mr->get_rkey();
                staged_req.size[idx] = wqe_size;
                staged_req.num_sge[idx] = 1;
                staged_req.num++;
                chunk_bytes += wqe_size;
                if (wqe_size < remaining) {
                    split_offset += wqe_size;
                    continue;
                }
                split_offset = 0;
                ++desc_offset;

                if (operation == NIXL_WRITE && lcnt - desc_idx > 2 &&
                    (!byte_striping || local[desc_offset].len <= owner_remaining - chunk_bytes)) {
                    auto *next_lmd =
                        static_cast<nixlDocaPrivateMetadata *>(local[desc_offset].metadataP);
                    auto *next_rmd =
                        static_cast<nixlDocaPublicMetadata *>(remote[desc_offset].metadataP);
                    if (nixl::gpunetio::canPairWrite(remote[desc_idx].addr + piece_offset,
                                                     wqe_size,
                                                     staged_req.rkey[idx],
                                                     remote[desc_offset].addr,
                                                     remote[desc_offset].len,
                                                     next_rmd->mr->get_rkey(),
                                                     lcnt - desc_idx,
                                                     DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE)) {
                        staged_req.lbuf2[idx] = local[desc_offset].addr;
                        staged_req.lkey2[idx] = next_lmd->mr->get_lkey();
                        staged_req.size2[idx] = local[desc_offset].len;
                        staged_req.num_sge[idx] = 2;
                        staged_req.has_two_sge = 1;
                        chunk_bytes += local[desc_offset].len;
                        ++desc_offset;
                    }
                }
            }

            staged_req.orderedNotif = orderedNotifications_;
            staged_req.qp_data = treq->qpData;
            staged_req.qp_notif = rdma_qp->qp_notif->get_qp_gpu_dev();
            staged_req.qp_progress = rdma_qp->progress_gpu;
            const size_t publish_size =
                staged_req.has_two_sge ? sizeof(staged_req) : offsetof(docaSlotDesc, lbuf2);
            memcpy(&xferReqRingCpu[pos], &staged_req, publish_size);

            if (byte_striping) {
                owner_remaining -= chunk_bytes;
                if (owner_remaining == 0 && owner + 1 < qps_used) {
                    ++owner;
                    owner_remaining = owner_budget(owner);
                }
            }
            if (desc_offset < lcnt && !reserve_position()) {
                abandon_request();
                return NIXL_ERR_BACKEND;
            }
        } while (desc_offset < lcnt);
    }

    const uint32_t final_pos = treq->positions.back();

    if (opt_args && opt_args->hasNotif) {
        struct nixlDocaNotif *notif;

        {
            std::lock_guard<std::mutex> lock(notifLock);
            auto search = notifMap.find(remote_agent);
            if (search == notifMap.end()) {
                NIXL_ERROR << "Can't find notif for remote_agent " << remote_agent;
                abandon_request();
                return NIXL_ERR_INVALID_PARAM;
            }
            notif = search->second;
        }

        // Check notifMsg size
        std::string newMsg = msg_tag_start + std::to_string(opt_args->notifMsg.size()) +
            msg_tag_end + opt_args->notifMsg;
        if (newMsg.size() + 1 > notif->elems_size) {
            abandon_request();
            return NIXL_ERR_INVALID_PARAM;
        }

        uint32_t slot = 0;
        if (!notif->acquireSendSlot(slot)) {
            NIXL_ERROR << "All notification buffers for " << remote_agent << " are in use";
            abandon_request();
            return NIXL_ERR_BACKEND;
        }
        // The request owns the buffer until it is released, so every repost sends this message.
        treq->notif = notif;
        treq->notifSlot = slot;
        notif_addr = (uintptr_t)(notif->send_addr + size_t{slot} * notif->elems_size);

        auto &final_request = xferReqRingCpu[final_pos];
        final_request.has_notif_msg_idx = slot;
        final_request.msg_sz = newMsg.size() + 1;
        final_request.lbuf_notif = notif_addr;
        final_request.lkey_notif = notif->send_mr->get_lkey();

        memcpy((void *)notif_addr, newMsg.c_str(), newMsg.size() + 1);

        NIXL_INFO << "DOCA prepXfer with notif to " << remote_agent << " at " << slot << " msg "
                  << newMsg << " to " << remote_agent;

    } else {
        xferReqRingCpu[final_pos].has_notif_msg_idx = DOCA_NOTIF_NULL;
    }

    NIXL_INFO << "DOCA REQUEST with " << treq->positions.size() << " ring positions, first "
              << treq->positions.front() << ", last " << final_pos << ", stream " << stream_id
              << std::endl;

    treq->backendHandleGpu = 0;

    handle = treq;

    return NIXL_SUCCESS;
}

nixl_status_t
nixlDocaEngine::prepXfer(const nixl_xfer_op_t &operation,
                         const nixl_meta_dlist_t &local,
                         const nixl_meta_dlist_t &remote,
                         const std::string &remote_agent,
                         nixlBackendReqH *&handle,
                         const nixl_opt_b_args_t *opt_args) const {
    std::optional<nixl::gpunetio::stridedWritePlan> strided_plan;
    try {
        if (opt_args != nullptr) {
            strided_plan = nixl::gpunetio::parseStridedWritePlan(opt_args->customParam);
        }
    }
    catch (const std::invalid_argument &) {
        return NIXL_ERR_INVALID_PARAM;
    }

    if (strided_plan) {
        return prepXferImpl<true>(
            operation, local, remote, remote_agent, handle, opt_args, &*strided_plan);
    }
    return prepXferImpl<false>(operation, local, remote, remote_agent, handle, opt_args, nullptr);
}

nixl_status_t
nixlDocaEngine::postXfer(const nixl_xfer_op_t &operation,
                         const nixl_meta_dlist_t &local,
                         const nixl_meta_dlist_t &remote,
                         const std::string &remote_agent,
                         nixlBackendReqH *&handle,
                         const nixl_opt_b_args_t *opt_args) const {
    nixl::doca::cudaDeviceGuard cuda_device(gdevs[0].first);
    if (cuda_device.status() != cudaSuccess) {
        return NIXL_ERR_BACKEND;
    }
    const nixl_status_t completion_status =
        nixl::gpunetio::completionStatus(&host_state_cpu_->failed);
    if (completion_status != NIXL_SUCCESS) {
        return completion_status;
    }
    nixlDocaBckndReq *treq = (nixlDocaBckndReq *)handle;

    if (operation != NIXL_READ && operation != NIXL_WRITE) {
        return NIXL_ERR_INVALID_PARAM;
    }

    if (treq->postStatus != NIXL_SUCCESS) {
        return treq->postStatus;
    }

    // Another engine's teardown pauses this engine only between posts, after their slots finish.
    std::shared_lock<std::shared_timed_mutex> post_gate(postGate_);
    uint32_t request_slots = 0;
    for (uint32_t idx : treq->positions) {
        std::atomic_ref<uint32_t>(host_state_cpu_->slot[idx])
            .store(DOCA_XFER_STATE_PREPARED, std::memory_order_release);
        request_slots |= 1U << idx;
    }
    // NIXL rejects reposting a request in progress, so earlier launches on these slots finished.
    // Drop their bits: a launch that fails below must not leave a PREPARED slot marked launched.
    launchedSlots_.fetch_and(~request_slots, std::memory_order_relaxed);

    treq->postedCount = 0;
    treq->postStatus = NIXL_SUCCESS;
    treq->completionState.store(nixlDocaBckndReq::completion_state::IN_PROGRESS,
                                std::memory_order_release);
    if (operation == NIXL_WRITE && dataQpCount_ > 1) {
        return postStripedWrite(treq, remote_agent);
    }
    size_t ordinal = 0;
    for (uint32_t idx : treq->positions) {
        const doca_error_t result = !treq->stridedLaunches.empty() ?
            doca_kernel_write_strided(treq->stream,
                                      xferReqRingGpu,
                                      gpu_state_gpu,
                                      host_state_gpu_,
                                      idx,
                                      treq->stridedLaunches[ordinal]) :
            operation == NIXL_READ ?
            doca_kernel_read(treq->stream,
                             treq->qpData,
                             xferReqRingGpu,
                             gpu_state_gpu,
                             host_state_gpu_,
                             idx,
                             treq->attachedStream) :
            doca_kernel_write(
                treq->stream, treq->qpData, xferReqRingGpu, gpu_state_gpu, host_state_gpu_, idx);
        if (result != DOCA_SUCCESS) {
            treq->postStatus = NIXL_ERR_BACKEND;
            break;
        }
        launchedSlots_.fetch_or(1U << idx, std::memory_order_release);
        ++treq->postedCount;
        ++ordinal;
    }

    // A later launch can fail while earlier chunks still own GPU/NIC work.
    // Keep the frontend handle in progress until checkXfer has drained them.
    return treq->postedCount == 0 ? treq->postStatus : NIXL_IN_PROG;
}

nixl_status_t
nixlDocaEngine::postStripedWrite(nixlDocaBckndReq *request, const std::string &remote_agent) const {
    nixl::doca::cudaDeviceGuard cuda_device(gdevs[0].first);
    if (cuda_device.status() != cudaSuccess) {
        return NIXL_ERR_BACKEND;
    }
    std::lock_guard<std::mutex> post_lock(postLock_);
    nixlDocaRdmaQp *peer;
    {
        std::lock_guard<std::mutex> qp_lock(qpLock);
        auto found = qpMap.find(remote_agent);
        if (found == qpMap.end()) {
            return NIXL_ERR_INVALID_PARAM;
        }
        peer = found->second;
    }
    if (request->positions.empty() || request->positions.size() > DOCA_XFER_REQ_MAX ||
        peer->qp_write.size() != dataQpCount_) {
        request->postStatus = NIXL_ERR_BACKEND;
        markFailed();
        return request->postStatus;
    }

    // Publish all dependencies before any kernel can consume the final chunk.
    docaStripedWriteLaunch launch{};
    launch.count = static_cast<uint32_t>(request->positions.size());
    for (size_t ordinal = 0; ordinal < request->positions.size(); ++ordinal) {
        launch.positions[ordinal] = request->positions[ordinal];
        const uint32_t owner =
            request->qpOwners.empty() ? ordinal % dataQpCount_ : request->qpOwners[ordinal];
        launch.owners[ordinal] = owner;
        auto &entry = xferReqRingCpu[request->positions[ordinal]];
        entry.qp_data = peer->qp_write[owner]->get_qp_gpu_dev();
        entry.qp_progress = peer->progress_gpu + 1 + owner;
        entry.wait_completion_mask = 0;
    }
    auto &last = xferReqRingCpu[request->positions.back()];
    last.posting_ctas_done = 0;
    // Build the mask locally: |= on the slot would read it back through the GPU mapping.
    uint32_t wait_completion_mask = 0;
    for (size_t ordinal = 0; ordinal + 1 < request->positions.size(); ++ordinal) {
        wait_completion_mask |= 1U << request->positions[ordinal];
    }
    last.wait_completion_mask = wait_completion_mask;
    std::atomic_thread_fence(std::memory_order_release);

    const auto result = doca_kernel_write_striped(
        post_stream[0], xferReqRingGpu, gpu_state_gpu, host_state_gpu_, launch, dataQpCount_);
    if (result != DOCA_SUCCESS) {
        request->postStatus = NIXL_ERR_BACKEND;
        markFailed();
        return request->postStatus;
    }
    // A successful launch owns every chunk, even if a later GPU failure aborts it.
    request->postedCount = request->positions.size();
    for (uint32_t pos : request->positions) {
        launchedSlots_.fetch_or(1U << pos, std::memory_order_release);
    }
    return NIXL_IN_PROG;
}

nixl_status_t
nixlDocaEngine::checkXfer(nixlBackendReqH *handle) const {
    nixlDocaBckndReq *treq = (nixlDocaBckndReq *)handle;
    auto state = treq->completionState.load(std::memory_order_acquire);
    if (state == nixlDocaBckndReq::completion_state::COMPLETE) {
        return treq->postStatus;
    }
    if (state == nixlDocaBckndReq::completion_state::COMPLETING) {
        treq->completionState.wait(state, std::memory_order_acquire);
        return treq->postStatus;
    }

    bool request_error = false;
    for (size_t i = 0; i < treq->postedCount; ++i) {
        const uint32_t idx = treq->positions[i];
        auto &completion = host_state_cpu_->slot[idx];
        const uint32_t req_state =
            std::atomic_ref<uint32_t>(completion).load(std::memory_order_acquire);
        if (req_state != DOCA_XFER_STATE_COMPLETE && req_state != DOCA_XFER_STATE_ERROR) {
            return NIXL_IN_PROG;
        }
        if (req_state == DOCA_XFER_STATE_ERROR) {
            request_error = true;
        }
    }

    if (request_error || treq->postStatus != NIXL_SUCCESS ||
        nixl::gpunetio::completionStatus(&host_state_cpu_->failed) != NIXL_SUCCESS) {
        treq->postStatus = NIXL_ERR_BACKEND;
        return NIXL_ERR_BACKEND;
    }

    retireRequest(treq);
    return NIXL_SUCCESS;
}

void
nixlDocaEngine::markFailed() const {
    *reinterpret_cast<volatile uint32_t *>(&gpu_state_cpu->control) = DOCA_GPU_ABORT;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    std::atomic_ref<uint32_t>(host_state_cpu_->failed).store(1, std::memory_order_release);
}

void
nixlDocaEngine::retireRequest(nixlDocaBckndReq *request) const {
    auto state = request->completionState.load(std::memory_order_acquire);
    if (state == nixlDocaBckndReq::completion_state::COMPLETE) {
        return;
    }
    if (state == nixlDocaBckndReq::completion_state::COMPLETING) {
        request->completionState.wait(state, std::memory_order_acquire);
        return;
    }

    auto expected = nixlDocaBckndReq::completion_state::IN_PROGRESS;
    if (request->completionState.compare_exchange_strong(
            expected, nixlDocaBckndReq::completion_state::COMPLETING, std::memory_order_acq_rel)) {
        for (size_t i = 0; i < request->postedCount; ++i) {
            const uint32_t idx = request->positions[i];
            NIXL_INFO << "DOCA retireRequest pos " << idx << " COMPLETED!";
        }
        request->completionState.store(nixlDocaBckndReq::completion_state::COMPLETE,
                                       std::memory_order_release);
        request->completionState.notify_all();
    } else if (expected == nixlDocaBckndReq::completion_state::COMPLETING) {
        request->completionState.wait(expected, std::memory_order_acquire);
    }
}

nixl_status_t
nixlDocaEngine::releaseReqH(nixlBackendReqH *handle) const {
    auto *treq = static_cast<nixlDocaBckndReq *>(handle);
    if (dataQpCount_ > 1 && treq->postedCount > 0 &&
        nixl::gpunetio::completionStatus(&host_state_cpu_->failed) != NIXL_SUCCESS) {
        nixl::doca::cudaDeviceGuard cuda_device(gdevs[0].first);
        if (cuda_device.status() != cudaSuccess) {
            return NIXL_ERR_BACKEND;
        }
        for (int stream = 0; stream < nstreams; ++stream) {
            if (cudaStreamSynchronize(post_stream[stream]) != cudaSuccess) {
                return NIXL_ERR_BACKEND;
            }
        }
    }
    if (treq->postedCount == 0) {
        for (uint32_t idx : treq->positions) {
            xferReqReserved_[idx].store(false, std::memory_order_release);
        }
        delete treq;
        return NIXL_SUCCESS;
    }

    if (treq->completionState.load(std::memory_order_acquire) !=
        nixlDocaBckndReq::completion_state::COMPLETE) {
        nixl_status_t status = checkXfer(handle);
        if (status == NIXL_IN_PROG) {
            return NIXL_ERR_BACKEND;
        }
    }

    for (uint32_t idx : treq->positions) {
        xferReqReserved_[idx].store(false, std::memory_order_release);
    }
    delete treq;
    return NIXL_SUCCESS;
}

nixl_status_t
nixlDocaEngine::getNotifs(notif_list_t &notif_list) {
    const nixl_status_t completion_status =
        nixl::gpunetio::completionStatus(&host_state_cpu_->failed);
    if (completion_status != NIXL_SUCCESS) {
        return completion_status;
    }
    uint32_t recv_idx;
    uint32_t num_msg = 0;
    char *addr;

    // Lock required to prevent inconsistency if another notifyQp (new peer) is added
    // while getNotifs is running
    std::lock_guard<std::mutex> lock(notifLock);
    for (auto &notif : notifMap) {
        const nixl_status_t preflight_status =
            nixl::gpunetio::completionStatus(&host_state_cpu_->failed);
        if (preflight_status != NIXL_SUCCESS) {
            return preflight_status;
        }
        doca_gpu_dev_verbs_qp *notif_qp_gpu;
        {
            std::lock_guard<std::mutex> qp_lock(qpLock);
            auto qp = qpMap.find(notif.first);
            if (qp == qpMap.end()) {
                return NIXL_ERR_BACKEND;
            }
            notif_qp_gpu = qp->second->qp_notif->get_qp_gpu_dev();
        }
        notif_progress_cpu->consumed = notif.second->recv_pi.load();
        std::atomic_ref<doca_gpu_dev_verbs_qp *>(notif_progress_cpu->qp_gpu)
            .store(notif_qp_gpu, std::memory_order_release);
        while (std::atomic_ref<doca_gpu_dev_verbs_qp *>(notif_progress_cpu->qp_gpu)
                   .load(std::memory_order_acquire) != nullptr) {
            const nixl_status_t wait_status =
                nixl::gpunetio::completionStatus(&host_state_cpu_->failed);
            if (wait_status != NIXL_SUCCESS) {
                return wait_status;
            }
        }
        const nixl_status_t progress_status =
            nixl::gpunetio::completionStatus(&host_state_cpu_->failed);
        if (progress_status != NIXL_SUCCESS) {
            return progress_status;
        }
        num_msg = ((volatile struct docaNotif *)notif_progress_cpu)->msg_num;
        while (num_msg > 0) {
            recv_idx = notif.second->recv_pi.load() & (DOCA_MAX_NOTIF_INFLIGHT - 1);
            addr = (char *)(notif.second->recv_addr + (recv_idx * notif.second->elems_size));
            std::string_view payload;
            const bool valid = parseNotification(std::string_view(addr, notif.second->elems_size),
                                                 msg_tag_start,
                                                 msg_tag_end,
                                                 payload);
            if (valid) {
                notif_list.emplace_back(notif.first, std::string(payload));
            }
            // Consume malformed messages too, rather than repeatedly parsing the same slot.
            memset(addr, 0, msg_tag_start.size());
            notif.second->recv_pi.fetch_add(1);
            num_msg--;
            if (!valid) {
                NIXL_ERROR << "Malformed notification from " << notif.first;
                return NIXL_ERR_BACKEND;
            }
        }
    }

    return NIXL_SUCCESS;
}

nixl_status_t
nixlDocaEngine::genNotif(const std::string &remote_agent, const std::string &msg) const {
    const nixl_status_t completion_status =
        nixl::gpunetio::completionStatus(&host_state_cpu_->failed);
    if (completion_status != NIXL_SUCCESS) {
        return completion_status;
    }
    struct nixlDocaNotif *notif;
    uint32_t slot = 0;
    uintptr_t msg_buf;

    {
        std::lock_guard<std::mutex> lock(notifLock);
        auto searchNotif = notifMap.find(remote_agent);
        if (searchNotif == notifMap.end()) {
            NIXL_ERROR << "genNotif: can't find notif for remote_agent " << remote_agent
                       << std::endl;
            return NIXL_ERR_INVALID_PARAM;
        }
        notif = searchNotif->second;
    }

    // 16B is uint16_t msg size
    if (msg.size() > DOCA_MAX_NOTIF_MESSAGE_SIZE - msg_tag_start.size() - msg_tag_end.size() - 16) {
        NIXL_ERROR << "Can't send notif as message size " << msg.size() << " is bigger than max "
                   << (DOCA_MAX_NOTIF_MESSAGE_SIZE - msg_tag_start.size() - msg_tag_end.size() -
                       16);
        return NIXL_ERR_INVALID_PARAM;
    }

    doca_gpu_dev_verbs_qp *notif_qp_gpu;
    docaQpProgress *notif_progress = nullptr;
    {
        std::lock_guard<std::mutex> lock(qpLock);
        auto searchQp = qpMap.find(remote_agent);
        if (searchQp == qpMap.end()) {
            NIXL_ERROR << "Can't find QP for remote_agent " << remote_agent;
            return NIXL_ERR_INVALID_PARAM;
        }
        notif_qp_gpu = searchQp->second->qp_notif->get_qp_gpu_dev();
        if (orderedNotifications_) {
            notif_progress = searchQp->second->progress_gpu;
        }
    }

    std::string newMsg = msg_tag_start + std::to_string((int)msg.size()) + msg_tag_end + msg;
    if (!notif->acquireSendSlot(slot)) {
        NIXL_ERROR << "genNotif: all notification buffers for " << remote_agent << " are in use";
        return NIXL_ERR_BACKEND;
    }
    msg_buf = (uintptr_t)notif->send_addr + (size_t{slot} * notif->elems_size);
    memcpy((void *)msg_buf, newMsg.c_str(), newMsg.size());

    NIXL_DEBUG << "genNotif to " << remote_agent << " msg size " << std::to_string((int)msg.size())
               << " msg " << newMsg << " at " << slot << " msg_buf " << msg_buf << "\n";

    // Hand-off and SEND complete before another engine's teardown pauses the progress kernel.
    std::shared_lock<std::shared_timed_mutex> post_gate(postGate_);
    std::lock_guard<std::mutex> lock(notifSendLock);
    nixl::doca::cudaDeviceGuard cuda_device(gdevs[0].first);
    notif_send_cpu->qpProgress = notif_progress;
    ((volatile struct docaNotif *)notif_send_cpu)->msg_buf = msg_buf;
    ((volatile struct docaNotif *)notif_send_cpu)->msg_lkey = notif->send_mr->get_lkey();
    ((volatile struct docaNotif *)notif_send_cpu)->msg_size = newMsg.size();
    std::atomic_thread_fence(std::memory_order_seq_cst);
    ((volatile struct docaNotif *)notif_send_cpu)->qp_gpu = notif_qp_gpu;
    while (((volatile struct docaNotif *)notif_send_cpu)->qp_gpu != nullptr) {
        const nixl_status_t wait_status =
            nixl::gpunetio::completionStatus(&host_state_cpu_->failed);
        if (wait_status != NIXL_SUCCESS) {
            // The SEND may still read the buffer, so it stays owned.
            return wait_status;
        }
        // A progress kernel ended by a CUDA error never completes the SEND; the buffer stays owned.
        if (cudaStreamQuery(wait_stream) != cudaErrorNotReady) {
            NIXL_ERROR << "GPUNETIO progress kernel is not running; notification not sent";
            markFailed();
            return NIXL_ERR_BACKEND;
        }
    }
    notif->releaseSendSlot(slot);

    return nixl::gpunetio::completionStatus(&host_state_cpu_->failed);
}
