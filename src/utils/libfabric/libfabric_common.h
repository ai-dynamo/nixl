/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 Amazon.com, Inc. and affiliates.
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
#ifndef NIXL_SRC_UTILS_LIBFABRIC_LIBFABRIC_COMMON_H
#define NIXL_SRC_UTILS_LIBFABRIC_LIBFABRIC_COMMON_H

#include <vector>
#include <string>
#include <unordered_set>
#include <unordered_map>
#include <cstring>
#include <cassert>

#include "nixl.h"

#include <rdma/fabric.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_endpoint.h>
#include <rdma/fi_ext.h>
#include <rdma/fi_cm.h>
#include <rdma/fi_rma.h>


// Libfabric configuration constants
// Sockets provider requires short timeout to maintain software progress during fi_cq_sread().
// Long timeouts block in poll(), preventing message processing. EFA uses hardware completions.
#define NIXL_LIBFABRIC_CQ_SREAD_TIMEOUT_MS 10
#define NIXL_LIBFABRIC_DEFAULT_STRIPING_THRESHOLD (128 * 1024) // 128KB
#define LF_EP_NAME_MAX_LEN 56
#define NIXL_LIBFABRC_DEFAULT_POST_QUEUE_SIZE (32 * 1024) // 32K MPSC entries

// Number of consecutive WRITE descriptors batched onto one rail with FI_MORE before flushing.
#define NIXL_LIBFABRIC_FI_MORE_BATCH_SIZE 16

// Request pool configuration constants
#define NIXL_LIBFABRIC_CONTROL_REQUESTS_PER_RAIL 4096 // SEND/RECV operations (for notifications)
#define NIXL_LIBFABRIC_DATA_REQUESTS_PER_RAIL 1024 // WRITE/READ operations
#define NIXL_LIBFABRIC_SEND_RECV_BUFFER_SIZE 8192 // For SEND/RECV notifications
#define NIXL_LIBFABRIC_RECV_POOL_SIZE 1024 // Number of recv requests to pre-post per rail

// Retry configuration constants
#define NIXL_LIBFABRIC_LOG_INTERVAL_ATTEMPTS 100 // Log every N attempts to avoid spam

// Handshake timeout (seconds) for waiting on peer's inbound handshake
#define NIXL_LIBFABRIC_HANDSHAKE_TIMEOUT_S 60

// Handshake SerDes tag names
constexpr const char *NIXL_HANDSHAKE_TAG_VER = "ver";
// Sent by protocol-version-1 peers in place of "ver"; only read to recognise such a peer.
constexpr const char *NIXL_HANDSHAKE_TAG_V1_IDX = "idx";
constexpr const char *NIXL_HANDSHAKE_TAG_NAME = "name";
// Only present on providers that stamp the sender index into imm_data
constexpr const char *NIXL_HANDSHAKE_TAG_PEER_IDX = "peer_idx";
constexpr const char *NIXL_HANDSHAKE_TAG_HAS_CONN = "has_conn";
constexpr const char *NIXL_HANDSHAKE_TAG_CONN = "conn";

// Wire-protocol version of the libfabric plugin, exchanged in the handshake. Bump it on any
// incompatible imm_data or control-message change. 1: 8-bit agent index in imm_data (sends
// "idx", no "ver"). 2: senders are resolved from the completion's source address.
#define NIXL_LIBFABRIC_PROTO_VERSION 2u

// The immediate data associated with an RDMA operation is 32 bits and is divided as follows:
// | 4-bit MSG TYPE flag | 8-bit RESERVED | 16-bit XFER_ID | 4-bit RESERVED |
// RESERVED held the 8-bit peer agent index in protocol version 1, must be zero on providers
// that report a source address. Providers that do not report the sender's index put it here.
// The 4-bit RESERVED held a write sequence id that no receiver read; it must now be zero, and
// receivers ignore it because earlier protocol version 2 senders still set it.

// Optimized bit field constants (compile-time computed)
#define NIXL_MSG_TYPE_BITS 4
#define NIXL_IMM_RESERVED_BITS 8
#define NIXL_XFER_ID_BITS 16

// Pre-computed shift amounts for better performance
#define NIXL_MSG_TYPE_SHIFT 0
#define NIXL_IMM_RESERVED_SHIFT 4
#define NIXL_XFER_ID_SHIFT 12

// Pre-computed masks (compile-time constants)
#define NIXL_MSG_TYPE_MASK 0xFU // 0x0000000F (4 bits)
#define NIXL_IMM_RESERVED_MASK 0xFFU // 0x000000FF (8 bits)
#define NIXL_XFER_ID_MASK 0xFFFFU // 0x0000FFFF (16 bits)

// Message type constants
#define NIXL_LIBFABRIC_MSG_XFER_ERROR 1
#define NIXL_LIBFABRIC_MSG_NOTIFICTION 2
#define NIXL_LIBFABRIC_MSG_TRANSFER 4
// Peer-id handshake message. Sent when a connection is set up, and as a reply
// to a peer's fresh handshake. Carries protocol version, sender name, and
// optionally connection info. See libfabric_handshake.cpp for wire-format details.
#define NIXL_LIBFABRIC_MSG_HANDSHAKE 8

// Single-operation immediate data extraction (no intermediate shifts)
#define NIXL_GET_MSG_TYPE_FROM_IMM(data) ((data) & NIXL_MSG_TYPE_MASK)
#define NIXL_GET_IMM_RESERVED(data) (((data) >> NIXL_IMM_RESERVED_SHIFT) & NIXL_IMM_RESERVED_MASK)
#define NIXL_GET_XFER_ID_FROM_IMM(data) (((data) >> NIXL_XFER_ID_SHIFT) & NIXL_XFER_ID_MASK)

// "No index assigned": sent in the handshake when the index does not fit, and stamped by a
// sender that has none, so the target drops the write. Senders that do not stamp send zero.
constexpr uint8_t NIXL_IMM_PEER_IDX_UNKNOWN = static_cast<uint8_t>(NIXL_IMM_RESERVED_MASK);

// Highest peer index that fits in the RESERVED field, one below the sentinel.
constexpr uint8_t NIXL_IMM_PEER_IDX_MAX = NIXL_IMM_PEER_IDX_UNKNOWN - 1U;

// Single-operation immediate data creation (minimal bit operations)
#define NIXL_MAKE_IMM_DATA(msg_type, xfer_id)      \
    (((uint64_t)(msg_type) & NIXL_MSG_TYPE_MASK) | \
     (((uint64_t)(xfer_id) & NIXL_XFER_ID_MASK) << NIXL_XFER_ID_SHIFT))

// As NIXL_MAKE_IMM_DATA, with the sender's index in the RESERVED field. Only senders on a
// provider that needs it use this; everyone else keeps RESERVED zero via NIXL_MAKE_IMM_DATA.
#define NIXL_MAKE_IMM_DATA_WITH_PEER(msg_type, xfer_id, peer_idx) \
    (NIXL_MAKE_IMM_DATA(msg_type, xfer_id) |                      \
     (((uint64_t)(peer_idx) & NIXL_IMM_RESERVED_MASK) << NIXL_IMM_RESERVED_SHIFT))

#define NIXL_LIBFABRIC_CQ_BATCH_SIZE 16

// Giga (decimal) constant
constexpr inline uint64_t NIXL_LIBFABRIC_GIGA = 1000ull * 1000ull * 1000ull;

/**
 * @brief Notification header for all fragments (10 bytes)
 *
 * This is present in every fragment and contains only the essential
 * fields needed for fragment identification and reassembly.
 */
struct BinaryNotificationHeader {
    uint16_t notif_xfer_id; // Transfer ID for matching notifications
    uint16_t notif_seq_id; // Fragment index (0, 1, 2...)
    uint16_t notif_seq_len; // Total number of fragments
    uint32_t payload_length; // Message bytes of this fragment
} __attribute__((packed));

/**
 * @brief Payload of a NIXL_LIBFABRIC_MSG_XFER_ERROR control message (4 bytes)
 *
 * The transfer this refers to is identified by the xfer_id embedded in the immediate data, so the
 * payload only carries how many of the transfer's writes actually completed. The initiator's count
 * is authoritative: the target lowers its expected completion count to final_completions so that it
 * waits for exactly the writes that will arrive, and no longer waits for the ones that failed.
 */
struct XferErrorPayload {
    uint32_t final_completions; // Writes that completed on the initiator and will reach the target
} __attribute__((packed));

/**
 * @brief Metadata for fragment 0 only (10 bytes)
 *
 * This contains metadata that is constant across all fragments,
 * so we only send it once in the first fragment.
 */
struct BinaryNotificationMetadata {
    uint32_t total_payload_length; // Total message bytes across all fragments
    uint32_t expected_completions; // Expected RDMA write completions
    uint16_t agent_name_length; // Actual length of agent_name
} __attribute__((packed));

/**
 * @brief Binary notification with variable-length encoding and fragmentation support
 *
 * The notification payload consists of agent_name + message, which is treated as a single
 * combined payload that can be fragmented across multiple network messages.
 *
 * Fragment 0 layout: [Header:10B] [Metadata:10B] [combined_payload_chunk:variable]
 * Fragment 1+ layout: [Header:10B] [combined_payload_chunk:variable]
 *
 * After reassembly, use metadata.agent_name_length to split the combined payload:
 *   - agent_name = combined_payload.substr(0, agent_name_length)
 *   - message = combined_payload.substr(agent_name_length)
 *
 * @note The __attribute__((packed)) ensures consistent byte layout across platforms,
 *       preventing padding-related data corruption during network serialization.
 */
class BinaryNotification {
private:
    BinaryNotificationHeader header_;
    BinaryNotificationMetadata metadata_; // Only valid for seq_id=0
    std::string payload_; // Chunk of (agent_name + message) combined payload

public:
    /** @brief Maximum fragment size for control messages */
    static constexpr size_t MAX_FRAGMENT_SIZE = NIXL_LIBFABRIC_SEND_RECV_BUFFER_SIZE;

    /** @brief Constructor */
    BinaryNotification() {
        memset(&header_, 0, sizeof(header_));
        memset(&metadata_, 0, sizeof(metadata_));
    }

    /** @brief Set header fields */
    void
    setHeader(const BinaryNotificationHeader &header) {
        header_ = header;
    }

    /**
     * @brief Set metadata (only valid for fragment 0)
     * @param total_payload_length Total length of combined payload across all fragments
     * @param expected_completions Expected RDMA write completions
     * @param agent_name_length Length of agent_name within combined payload
     * @pre header_.notif_seq_id must be 0
     */
    void
    setMetadata(uint32_t total_payload_length,
                uint32_t expected_completions,
                uint16_t agent_name_length) {
        assert(header_.notif_seq_id == 0 && "setMetadata() can only be called for fragment 0");
        metadata_.total_payload_length = total_payload_length;
        metadata_.expected_completions = expected_completions;
        metadata_.agent_name_length = agent_name_length;
    }

    /**
     * @brief Set payload chunk for this fragment using move semantics
     * @param payload Chunk of (agent_name + message) combined payload (passed by value for move)
     * @note Also updates header_.payload_length to match the chunk size
     */
    void
    setPayload(std::string payload) {
        payload_ = std::move(payload);
        header_.payload_length = static_cast<uint32_t>(payload_.length());
    }

    /** @brief Get header (valid for all fragments) */
    const BinaryNotificationHeader &
    getHeader() const {
        return header_;
    }

    /**
     * @brief Get metadata (only valid for fragment 0)
     * @return Reference to metadata
     * @pre header_.notif_seq_id must be 0
     */
    const BinaryNotificationMetadata &
    getMetadata() const {
        assert(header_.notif_seq_id == 0 && "getMetadata() can only be called for fragment 0");
        return metadata_;
    }

    /** @brief Get payload chunk for this fragment */
    const std::string &
    getPayload() const {
        return payload_;
    }

    /** @brief Serialize to buffer for transmission */
    size_t
    serialize(void *buffer) const {
        char *ptr = static_cast<char *>(buffer);
        size_t offset = 0;

        // Write header (always present)
        memcpy(ptr + offset, &header_, sizeof(header_));
        offset += sizeof(header_);

        if (header_.notif_seq_id == 0) {
            // Fragment 0: write metadata
            memcpy(ptr + offset, &metadata_, sizeof(metadata_));
            offset += sizeof(metadata_);
        }

        // Write payload chunk (single memcpy)
        memcpy(ptr + offset, payload_.data(), payload_.size());
        offset += payload_.size();

        return offset;
    }

    /** @brief Deserialize from buffer */
    static void
    deserialize(const void *buffer, size_t size, BinaryNotification &notif_out) {
        const char *ptr = static_cast<const char *>(buffer);
        size_t offset = 0;

        // Read header
        memcpy(&notif_out.header_, ptr + offset, sizeof(notif_out.header_));
        offset += sizeof(notif_out.header_);

        if (notif_out.header_.notif_seq_id == 0) {
            // Fragment 0: read metadata
            memcpy(&notif_out.metadata_, ptr + offset, sizeof(notif_out.metadata_));
            offset += sizeof(notif_out.metadata_);
        }

        // Read payload chunk
        size_t remaining = size - offset;
        notif_out.payload_.assign(ptr + offset, remaining);
    }
};

// helper type for hashing integer pair
template<typename T, typename U = T> struct pair_hash {
    inline size_t
    operator()(const std::pair<T, U> &int_pair) const {
        return std::hash<T>()(int_pair.first) ^ std::hash<U>()(int_pair.second);
    }
};

// Global XFER_ID management
namespace LibfabricUtils {
// Get next unique XFER_ID
uint16_t
getNextXferId();
} // namespace LibfabricUtils

// Utility functions
namespace LibfabricUtils {
// Device discovery with fallback to sockets
std::pair<std::string, std::vector<std::string>>
getAvailableNetworkDevices();
// String utilities
std::string
hexdump(const void *data, size_t size);

/** @brief Converts rail id vector to string. */
extern std::string
railIdsToString(const std::vector<size_t> &rail_ids);

/** @brief Retrieves the maximum NUMA node id. */
extern bool
getMaxNumaNode(int &node_id);

/** @brief Retrieves the number of configured NUMA nodes. */
extern bool
getNumConfiguredNumaNodes(int &node_count);

/** @brief The first libfabric API version whose EFA provider bounds GDRCopy copies out of device
 * memory by message size and copies larger messages with cudaMemcpy (ofiwg/libfabric#13074). */
inline constexpr uint32_t efa_gdrcopy_from_hmem_bound_version = FI_VERSION(2, 8);

/**
 * @brief Decides whether a libfabric API version's EFA provider bounds GDRCopy copies out of
 * device memory.
 * @note GDRCopy reads device memory through uncached PCIe reads, which are fast for small
 * messages and slow in bulk. From efa_gdrcopy_from_hmem_bound_version on, the EFA provider copies
 * larger messages with cudaMemcpy instead. fi_version() carries no revision, so a backport to an
 * earlier release is not detected.
 * @param version The libfabric API version, as fi_version() returns it.
 * @return True if the version bounds GDRCopy copies out of device memory.
 */
[[nodiscard]] inline bool
efaBoundsGdrcopyFromHmem(uint32_t version) {
    return FI_VERSION_GE(version, efa_gdrcopy_from_hmem_bound_version);
}
} // namespace LibfabricUtils

// Configuration helper functions
namespace LibfabricUtils {
/**
 * @brief Loads string from custom plugin parameters.
 * @note Can override from env var with name NIXL_LIBFABRIC_<upper-case key>.
 * @param custom_param The backend parameters.
 * @param key The key name.
 * @param[out] value The resulting value (valid only if call succeeds).
 * @return Result status.
 */
extern nixl_status_t
getCustomStringParam(const nixl_b_params_t &custom_params,
                     const std::string &key,
                     std::string &value);

/**
 * @brief Loads integer from custom plugin parameters.
 * @note Can override from env var with name NIXL_LIBFABRIC_<upper-case key>.
 * @param custom_param The backend parameters.
 * @param key The key name.
 * @param[out] value The resulting value (valid only if call succeeds).
 * @return Result status.
 */
extern nixl_status_t
getCustomIntParam(const nixl_b_params_t &custom_params, const std::string &key, size_t &value);
} // namespace LibfabricUtils

// CUDA context workaround temporary API for exposing to progress thread
namespace LibfabricUtils {

/**
 * @brief Mediator class for abstracting engine internals, while allowing consumers (e.g. progress
 * thread) to have access to the API without having an engine pointer.
 */
class nixlLibfaricCudaCtxMediator {
public:
    virtual ~nixlLibfaricCudaCtxMediator() {}

    virtual nixl_status_t
    cudaSetCtx(bool &use_cuda_addr_wa) = 0;

protected:
    nixlLibfaricCudaCtxMediator() {}
};

extern void
setCudaCtxMediator(std::unique_ptr<nixlLibfaricCudaCtxMediator> &&mediator);

extern void
clearCudaCtxMediator();

extern nixl_status_t
cudaSetCtx(bool &use_cuda_addr_wa);

// Changes whenever the engine changes what cudaSetCtx() applies: the CUDA address workaround
// turning off, or its context being set. The engine bumps it under its context lock, after the
// change and before the registration that made it returns. Reading it takes no lock.
uint64_t
cudaCtxGeneration();

void
bumpCudaCtxGeneration();
} // namespace LibfabricUtils

#endif // NIXL_SRC_UTILS_LIBFABRIC_LIBFABRIC_COMMON_H
