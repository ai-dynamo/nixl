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
#ifndef _NIXL_TYPES_H
#define _NIXL_TYPES_H
#include <vector>
#include <deque>
#include <string>
#include <string_view>
#include <unordered_map>
#include <optional>
#include <variant>
#include <chrono>
#include <cstdint>


/*** Forward declarations ***/
class nixlSerDes;
class nixlDlistH;
class nixlBackendH;
class nixlXferReqH;
class nixlAgentData;
class nixlCompletionMonitor;

/*** NIXL memory type, operation and status enums ***/

/**
 * @enum   nixl_mem_t
 * @brief  An enumeration of segment types for NIXL
 *         FILE_SEG must be last
 */
enum nixl_mem_t { DRAM_SEG, VRAM_SEG, BLK_SEG, OBJ_SEG, FILE_SEG };

/**
 * @enum   nixl_xfer_op_t
 * @brief  An enumeration of different transfer types for NIXL
 */
enum nixl_xfer_op_t { NIXL_READ, NIXL_WRITE };

/**
 * @enum   nixl_status_t
 * @brief  An enumeration of status values and error codes for NIXL
 */
enum nixl_status_t {
    NIXL_IN_PROG = 1,
    NIXL_SUCCESS = 0,
    NIXL_ERR_NOT_POSTED = -1,
    NIXL_ERR_INVALID_PARAM = -2,
    NIXL_ERR_BACKEND = -3,
    NIXL_ERR_NOT_FOUND = -4,
    NIXL_ERR_MISMATCH = -5,
    NIXL_ERR_NOT_ALLOWED = -6,
    NIXL_ERR_REPOST_ACTIVE = -7,
    NIXL_ERR_UNKNOWN = -8,
    NIXL_ERR_NOT_SUPPORTED = -9,
    NIXL_ERR_REMOTE_DISCONNECT = -10,
    NIXL_ERR_CANCELED = -11,
    NIXL_ERR_NO_TELEMETRY = -12,
    /** In progress on the per-entry events path. Kept negative so (status < 0) implies need to
       check. */
    NIXL_IN_PROG_WITH_ERR = -13
};

/** @brief Portable single-bit mask: NIXL_BIT(0) == 1, NIXL_BIT(1) == 2, … */
#define NIXL_BIT(n) (1u << (n))

/**
 * @brief Per-entry tracking flags (set of properties). Empty (0) = track only summarized status.
 *        Chosen at createXferReq/makeXferReq. Extensible for future modes.
 */
enum nixl_xfer_track_flag_t : uint32_t {
    NIXL_XFER_TRACK_ERRORS = NIXL_BIT(0),
    NIXL_XFER_TRACK_SUCCESSES = NIXL_BIT(1),
};

using nixl_xfer_track_flags_t = uint32_t;

/** Optional payload for successful compression events requested with NIXL_XFER_TRACK_SUCCESSES. */
struct xferEntryEventDataCompression {
    size_t compressedSize; /**< Number of output bytes produced for this descriptor. */
};

using nixl_xfer_entry_event_data_t = std::variant<std::monostate, xferEntryEventDataCompression>;

/**
 * @struct nixl_xfer_entry_event_t
 * @brief One (index, status) event from checkXferEvents. Events are appended over time;
 *        user compares event list length to previous call to see new completions.
 */
struct nixl_xfer_entry_event_t {
    size_t index; /**< Zero-based position of the descriptor in the submitted transfer. */
    nixl_status_t status; /**< NIXL_SUCCESS or an error code; never NIXL_IN_PROG (entries are only
                             appended once complete). */
    nixl_xfer_entry_event_data_t data{}; /**< Optional result supplied by the backend. */
};

// Appending to the deque grows the list without relocating earlier entries.
using nixl_xfer_entry_events_t = std::deque<nixl_xfer_entry_event_t>;

/**
 * @enum nixl_thread_sync_t
 * @brief An enumeration of supported synchronization modes for NIXL
 */
enum class nixl_thread_sync_t {
    NIXL_THREAD_SYNC_NONE,
    NIXL_THREAD_SYNC_STRICT,
    NIXL_THREAD_SYNC_RW,
    NIXL_THREAD_SYNC_DEFAULT = NIXL_THREAD_SYNC_NONE,
};

/**
 * @enum  nixl_backend_capability_t
 * @brief Bit flags for what a backend supports. Backends pass a combination of them, with |,
 *        to the nixlBackendEngine constructor, and nixlAgent::getBackendCapabilities()
 *        reports them for a created backend.
 */
enum class nixl_backend_capability_t : uint64_t {
    NONE = 0, ///< No capabilities
    REMOTE = 1ULL << 0, ///< Transfers with other agents, requires NOTIF
    LOCAL = 1ULL << 1, ///< Transfers within the same agent
    NOTIF = 1ULL << 2, ///< Transfer notifications, getNotifs() and genNotif()
    TRACE_CONTEXT = 1ULL << 3, ///< Carries the trace context to the peer, in-tree plugins only
    XFER_CANCEL = 1ULL << 4, ///< Implements cancelXfer()
    TRANSFORM = 1ULL << 5, ///< Changes the data representation and requires explicit selection
    NOTIF_CALLBACK = 1ULL << 6, ///< Passes received notifications to deliverNotif(), requires NOTIF
    COMPLETION = 1ULL << 7, ///< Calls nixl_opt_b_args_t::callback when a posted request completes
    PREP_RAW_DESCS = 1ULL << 8, ///< prepXfer() works on raw descriptors, see nixlXferDescs
};

/**
 * @brief  Combine capability flags.
 */
[[nodiscard]] constexpr nixl_backend_capability_t
operator|(nixl_backend_capability_t a, nixl_backend_capability_t b) noexcept {
    return static_cast<nixl_backend_capability_t>(static_cast<uint64_t>(a) |
                                                  static_cast<uint64_t>(b));
}

/**
 * @brief  Keep only the capability flags set in both operands, for example to test for one:
 *         (capabilities & nixl_backend_capability_t::NOTIF) != nixl_backend_capability_t::NONE
 */
[[nodiscard]] constexpr nixl_backend_capability_t
operator&(nixl_backend_capability_t a, nixl_backend_capability_t b) noexcept {
    return static_cast<nixl_backend_capability_t>(static_cast<uint64_t>(a) &
                                                  static_cast<uint64_t>(b));
}

/**
 * @namespace nixlEnumStrings
 * @brief     This namespace to get string representation
 *            of different enums
 */
namespace nixlEnumStrings {
std::string
memTypeStr(const nixl_mem_t &mem);
std::string
xferOpStr(const nixl_xfer_op_t &op);
std::string
statusStr(const nixl_status_t &status);

/**
 * @brief  Get the name of a single capability flag, without the type prefix, such as "REMOTE".
 *
 * @param  cap  One capability flag, or NONE
 * @return The flag's name, or "UNKNOWN" for a combination of flags or an unknown value
 */
[[nodiscard]] constexpr std::string_view
backendCapabilityStr(const nixl_backend_capability_t cap) noexcept {
    switch (cap) {
    case nixl_backend_capability_t::NONE:
        return "NONE";
    case nixl_backend_capability_t::REMOTE:
        return "REMOTE";
    case nixl_backend_capability_t::LOCAL:
        return "LOCAL";
    case nixl_backend_capability_t::NOTIF:
        return "NOTIF";
    case nixl_backend_capability_t::TRACE_CONTEXT:
        return "TRACE_CONTEXT";
    case nixl_backend_capability_t::XFER_CANCEL:
        return "XFER_CANCEL";
    case nixl_backend_capability_t::TRANSFORM:
        return "TRANSFORM";
    case nixl_backend_capability_t::NOTIF_CALLBACK:
        return "NOTIF_CALLBACK";
    case nixl_backend_capability_t::COMPLETION:
        return "COMPLETION";
    case nixl_backend_capability_t::PREP_RAW_DESCS:
        return "PREP_RAW_DESCS";
    }
    return "UNKNOWN";
}
} // namespace nixlEnumStrings

/*** NIXL typedefs and defines used in the API ***/

/**
 * @brief A typedef for a std::string to identify nixl backends
 */
using nixl_backend_t = std::string;

/**
 * @brief A typedef for a std::string to identify nixl telemetry plugins
 */
using nixl_telemetry_plugin_t = std::string;

/**
 * @brief A typedef for a std::string as nixl blob
 *        std::string supports \0 natively, so it can be looked as a void* of data,
 *        with specified length. Giving it a new name to be clear in the API and
 *        preventing users to think it's a string and call c_str().
 */
using nixl_blob_t = std::string;

/**
 * @brief A typedef for a std::vector<nixl_mem_t> to create nixl_mem_list_t objects.
 */
using nixl_mem_list_t = std::vector<nixl_mem_t>;

/**
 * @brief A typedef for a  std::unordered_map<std::string, std::string>
 *        to hold nixl_b_params_t .
 */
using nixl_b_params_t = std::unordered_map<std::string, std::string>;

/**
 * @brief A typedef for a  std::unordered_map<std::string, std::vector<nixl_blob_t>>
 *        to hold nixl_notifs_t (nixl notifications)
 */
using nixl_notifs_t = std::unordered_map<std::string, std::vector<nixl_blob_t>>;

/**
 * @brief A constant to define the default communication port.
 */
inline constexpr uint16_t default_comm_port = 8888;

/**
 * @brief A constant to define the default metadata label for ETCD server key.
 *        Appended to the agent's key prefix to form the full key for metadata.
 */
extern const std::string default_metadata_label;

/**
 * @brief A constant to define the default partial metadata label for ETCD server key.
 *        Appended to the agent's key prefix to form the full key for partial metadata.
 */
extern const std::string default_partial_metadata_label;


/**
 * @enum nixl_cost_t
 * @brief An enumeration of cost types for transfer cost estimation.
 */
enum class nixl_cost_t {
    ANALYTICAL_BACKEND = 0, // Analytical backend cost estimate
};

/**
 * @brief A typedef for std::optional<nixl_b_params_t> for querying memory results
 *        Validity of a nixl_query_resp_t can be checked by has_value() method,
 *        and if true, the dictionary can be accessed by value() method.
 */
using nixl_query_resp_t = std::optional<nixl_b_params_t>;

/**
 * @struct nixlXferCompletion
 * @brief A completed transfer request and its status
 */
struct nixlXferCompletion {
    nixlXferReqH *req;
    nixl_status_t status;
};

/**
 * @class nixlXferCallback
 * @brief Receiver of transfer completions. completed() is called when a posted transfer
 *        request may have completed. The call can come from a backend thread: it must
 *        not block and must not call the agent or the backend.
 */
class nixlXferCallback {
public:
    virtual ~nixlXferCallback() = default;

    /**
     * @param  completion    The request, and NIXL_SUCCESS or the error code that the backend
     *                       saw. The status returned by getXferStatus remains the reference.
     */
    virtual void
    completed(const nixlXferCompletion &completion) = 0;
};

/**
 * @struct nixlTraceParams
 * @brief The application's trace for a request, a post or a notification.
 */
struct nixlTraceParams {
    /**
     * @var context The trace context of the application's span, as a W3C
     *      `traceparent` or NIXL's 26-byte trace context record.
     */
    nixl_blob_t context;

    /**
     * @var baggage The application's W3C `baggage`, up to 8192 bytes of printable
     *      ASCII, recorded with its trace.
     */
    nixl_blob_t baggage;
};

/**
 * @struct nixlAgentOptionalArgs
 * @brief A structure for optional argument that can be provided to relevant agent methods.
 *        The ABI tag is part of the symbol name of every function that takes this structure.
 *        Change it whenever the layout changes, so that an application built with another
 *        layout fails to load instead of passing a structure of a different size.
 */
struct [[gnu::abi_tag("v3")]] nixlAgentOptionalArgs {
    /**
     * @var backends vector to specify a list of backend handles, to limit the list
     *      of backends to be considered. Used in registerMem / deregisterMem
     *      makeConnection / prepXferDlist / makeXferReq / createXferReq / GetNotifs / GenNotif
     */
    std::vector<nixlBackendH *> backends;

    /**
     * @var notif Optional notification message used in createXferReq / makeXferReq / postXferReq.
     *            If set, notification is enabled even for empty-string messages.
     *            This is the preferred field for new API users.
     */
    std::optional<nixl_blob_t> notif;

    /**
     * @var notifMsg Legacy notification payload kept for backward compatibility.
     *               Deprecated in favor of @ref notif.
     */
    nixl_blob_t notifMsg;

    /**
     * @var hasNotif Legacy notification flag kept for backward compatibility.
     *      Deprecated in favor of @ref notif.
     */
    bool hasNotif = false;

    /**
     * @var skipDescMerge Skip merging consecutive descriptors in makeXferReq.
     */
    bool skipDescMerge = false;

    /**
     * @var trackFlags Per-entry tracking for this transfer (createXferReq/makeXferReq).
     *      Empty (0): getXferStatus(req, events) returns NIXL_ERR_INVALID_PARAM.
     *      NIXL_XFER_TRACK_ERRORS and/or NIXL_XFER_TRACK_SUCCESSES: append-only event list.
     *      Unknown bits are rejected when the request is created.
     */
    nixl_xfer_track_flags_t trackFlags = 0;

    /**
     * @var includeConnInfo legacy flag to include connection information in partial metadata.
     *                      Deprecated, but still supported for backward compatibility.
     */
    bool includeConnInfo = false;

    /**
     * @var ipAddr Numeric IPv4 or IPv6 address of a remote peer for metadata transfer.
     *             IPv6 addresses must be unbracketed, e.g. "::1" or "fe80::1%eth0".
     *             A zone suffix selects an interface on the calling host by name or index.
     *             Used by sendLocalMD, fetchRemoteMD, invalidateLocalMD and sendLocalPartialMD.
     */
    std::string ipAddr;

    /**
     * @var port Used to specify the port of a remote peer, ipAddr must also be set
     *                      used in sendLocalMD, fetchRemoteMD, invalidateLocalMD,
     * sendLocalPartialMD.
     */
    int port = default_comm_port;

    /**
     * @var metadataLabel Used to specify the label of the metadata to be sent/fetched
     *                    when working with ETCD metadata server. The label will be appended to the
     *                    agent's key prefix, and the full key will be used to store/fetch
     *                    the metadata key-value pair from the server.
     *                    Used in fetchRemoteMD, sendLocalPartialMD.
     *                    Note that sendLocalMD always uses default_metadata_label and ignores this
     * parameter. Note that invalidateLocalMD invalidates all labels and ignores this parameter.
     */
    std::string metadataLabel;

    /**
     * @brief Backend-specific binary parameter, including embedded NUL bytes.
     *      makeXferReq and createXferReq forward this value to the backend's prepXfer.
     *      Each postXferReq call forwards the value supplied for that call to the
     *      backend's postXfer. Empty values and omitted extra_params forward an
     *      empty blob at that stage. The backend defines the format, supported
     *      stages, and any state retained in its prepared request.
     */
    nixl_blob_t customParam;

    /**
     * @var trace The application's trace context and baggage for this call.
     */
    nixlTraceParams trace;

    /**
     * @var monitor Completion monitor to attach the transfer posted by postXferReq to.
     *              It must be constructed with the posting agent and stay alive until
     *              the transfer request is released.
     */
    nixlCompletionMonitor *monitor = nullptr;
};

/**
 * @brief A typedef for a nixlAgentOptionalArgs
 *        for providing extra optional arguments
 */
using nixl_opt_args_t = nixlAgentOptionalArgs;

/**
 * @brief An alias for a nixlMemViewH
 *        Represents a memory view handle
 */
using nixlMemViewH = void *;

/**
 * @brief A typedefs for a point in time
 */
using chrono_point_t = std::chrono::steady_clock::time_point;

/**
 * @brief A typedefs for a period of time in microseconds
 */
using chrono_period_us_t = std::chrono::microseconds;

/**
 * @struct nixlXferTelemetry
 * @brief A structure for telemetry output from agent API
 */
struct nixlXferTelemetry {
    /**
     * @var startTime Time that the transfer was posted
     */
    chrono_point_t startTime;

    /**
     * @var postDuration Time it took to do the post operation
     */
    chrono_period_us_t postDuration;

    /**
     * @var xferDuration Time it took to complete the transfer
     *      if checkXferReq is called late, that might impact this result
     */
    chrono_period_us_t xferDuration;

    /**
     * @var totalBytes Amount of bytes transferred in the request
     */
    size_t totalBytes;

    /**
     * @var descCount Number of descriptors in the transfer request.
     *      If any merging of descriptors were performed, it will be reflected here.
     */
    size_t descCount;
};

/**
 * @brief A typedef for a nixlXferTelemetry
 *        for telemetry output.
 */
using nixl_xfer_telem_t = nixlXferTelemetry;

/**
 * @struct nixlXferTraceInfo
 * @brief A structure for the trace identity of a transfer request from agent API
 */
struct nixlXferTraceInfo {
    /**
     * @var requestId Request id, recorded as nixl.xfer_request_id and as the NVTX payload
     */
    std::uint64_t requestId;

    /**
     * @var execution Execution number of the latest accepted post, recorded as
     *      nixl.xfer_execution; 0 before any post
     */
    std::uint64_t execution;

    /**
     * @var traceparent W3C traceparent of the latest accepted post's trace context,
     *      or of the request's before any post
     */
    std::string traceparent;
};

/**
 * @brief A typedef for a nixlXferTraceInfo
 *        for trace identity output.
 */
using nixl_xfer_trace_info_t = nixlXferTraceInfo;

/**
 * @brief A define for an empty string, that indicates the descriptor list is being
 *        prepared for the local agent as an initiator in prepXferDlist method.
 */
#define NIXL_INIT_AGENT ""

/**
 * @brief A constant for an invalid agent name.
 */
extern const std::string nixl_null_agent;

#endif
