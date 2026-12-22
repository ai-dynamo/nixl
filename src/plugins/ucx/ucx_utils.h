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
#ifndef NIXL_SRC_UTILS_UCX_UCX_UTILS_H
#define NIXL_SRC_UTILS_UCX_UCX_UTILS_H

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <type_traits>
#include <vector>

extern "C" {
#include <ucp/api/ucp.h>
}

#include <nixl_types.h>

#include "rkey.h"
#include "ucx_enums.h"
#include "memory_policy.h"

enum class nixl_ucx_vram_memtype_hint_t {
    AUTO,
    NONE,
    CUDA,
    CUDA_MANAGED,
    ROCM,
    ZE_DEVICE,
};

inline constexpr std::string_view nixl_ucx_err_handling_param_name = "ucx_error_handling_mode";
inline constexpr ucp_err_handling_mode_t nixl_ucx_default_err_handling_mode =
    UCP_ERR_HANDLING_MODE_PEER;
inline constexpr std::string_view nixl_ucx_vram_memtype_hint_param_name = "ucx_vram_memtype_hint";
inline constexpr std::string_view nixl_ucx_num_device_channels_param_name =
    "ucx_num_device_channels";
inline constexpr unsigned nixl_ucx_default_num_device_channels = 4;
inline constexpr std::string_view nixl_ucx_device_api_param_name = "device_api";

namespace nixl::ucx {
[[nodiscard]] bool
validateBinding();
}

// The API `ucp_context_query(ctx, &attr)` sets `UCS_MEMORY_TYPE_RDMA` in `attr.memory_types`
// field only from UCX 1.22
inline constexpr unsigned ucp_version_mem_type_rdma = UCP_VERSION(1, 22);

using nixlUcxReq = void *;

namespace nixl::ucx {
// Final status of an AM send, in progress until the send completes
struct amSendStatus {
    explicit amSendStatus(nixl_status_t initial) noexcept : status(initial) {}

    std::atomic<nixl_status_t> status;
    std::atomic<ucs_status_t> failure = UCS_OK;
    std::atomic<std::uint8_t> unfinished = 2;
};

[[nodiscard]] nixl_status_t
amSendResult(ucs_status_t status);

struct sendCallback {
    ucp_send_nbx_callback_t function = nullptr;
    void *data = nullptr;
};
} // namespace nixl::ucx

class nixlBackendReqCallback;
class nixlUcxMem;

class nixlUcxEp {
private:
    ucp_ep_h eph_{nullptr};
    std::atomic<nixl::ucx::ep_state_t> state_{nixl::ucx::ep_state_t::CONNECTED};
    std::atomic<ucs_status_t> failure_{UCS_OK};
    const uint32_t closeFlags_;

    nixl_status_t
    disconnect();

    [[nodiscard]] nixl_status_t
    refused(nixl_status_t status, ucs_status_t *failure) const noexcept;

    static void
    sendAmCallback(void *request, ucs_status_t status, void *user_data);

    template<nixl_xfer_op_t Op>
    [[nodiscard]] nixl_status_t
    post(const void *buffer,
         size_t count,
         uint64_t raddr,
         ucp_rkey_h rkey,
         const ucp_request_param_t &param,
         nixlUcxReq &req,
         ucs_status_t *failure);

public:
    void
    err_cb(ucp_ep_h ucp_ep, ucs_status_t status);

    [[nodiscard]] nixl_status_t
    checkTxState() const noexcept {
        return nixl::ucx::toNixlStatus(state_);
    }

    nixlUcxEp(ucp_worker_h worker, void *addr, ucp_err_handling_mode_t err_handling_mode);
    ~nixlUcxEp();
    nixlUcxEp(const nixlUcxEp &) = delete;
    nixlUcxEp &
    operator=(const nixlUcxEp &) = delete;

    /**
     * @brief Send an active message that owns its payload
     * @param payload Data released once the send completes
     * @param send_status If not null, receives the final status of an in-progress send
     * @param callback If not null, called with the final status of an in-progress send.
     *                 It is not called if the send completes or fails at once.
     * @param failure If not null, receives UCX's status when the send is refused or fails
     *                at once.
     *
     * Only the UCX callback of an in-progress send releases it: the request and the payload.
     * With @p send_status, the caller and that callback each decrement its `unfinished`: the
     * caller once this returns NIXL_IN_PROG, the callback once the send completes. The callback,
     * if last, calls @p callback and sets @p send_status last; the caller, if last, completes
     * the send as one that completes at once.
     */
    nixl_status_t
    sendAm(nixl::ucx::am_cb_op_t msg_id,
           std::string &&payload,
           uint32_t flags,
           std::shared_ptr<nixl::ucx::amSendStatus> send_status = nullptr,
           nixlBackendReqCallback *callback = nullptr,
           ucs_status_t *failure = nullptr) const;

    /* Data access */
    [[nodiscard]] nixl_status_t
    read(uint64_t raddr,
         const nixl::ucx::rkey &rkey,
         void *laddr,
         nixlUcxMem &mem,
         size_t size,
         nixlUcxReq &req,
         ucs_status_t *failure = nullptr,
         const nixl::ucx::sendCallback &callback = {});
    [[nodiscard]] nixl_status_t
    write(void *laddr,
          const nixlUcxMem &mem,
          uint64_t raddr,
          const nixl::ucx::rkey &rkey,
          size_t size,
          nixlUcxReq &req,
          ucs_status_t *failure = nullptr,
          const nixl::ucx::sendCallback &callback = {});
    [[nodiscard]] nixl_status_t
    atomicAdd(uint64_t value, uint64_t raddr, const nixl::ucx::rkey &rkey, nixlUcxReq &req) const;
    nixl_status_t
    estimateCost(size_t size,
                 std::chrono::microseconds &duration,
                 std::chrono::microseconds &err_margin,
                 nixl_cost_t &method);
    nixl_status_t
    flushEp(nixlUcxReq &req,
            ucp_send_nbx_callback_t cb = nullptr,
            void *user_data = nullptr) const noexcept;

    [[nodiscard]] ucs_status_ptr_t
    flushNbx(ucp_send_nbx_callback_t cb, void *user_data, void *request) const noexcept;

#ifdef HAVE_UCX_SGL_API
    /* Scatter-gather list (SGL) operations */
    [[nodiscard]] nixl_status_t
    readSgl(const ucp_dt_local_sgl_t &local,
            const ucp_dt_remote_sgl_t &remote,
            size_t count,
            nixlUcxReq &req,
            ucs_status_t *failure = nullptr,
            const nixl::ucx::sendCallback &callback = {});
    [[nodiscard]] nixl_status_t
    writeSgl(const ucp_dt_local_sgl_t &local,
             const ucp_dt_remote_sgl_t &remote,
             size_t count,
             nixlUcxReq &req,
             ucs_status_t *failure = nullptr,
             const nixl::ucx::sendCallback &callback = {});
#endif

    [[nodiscard]] ucp_ep_h
    getEp() const noexcept {
        return eph_;
    }
};

class nixlUcxMem {
private:
    void *base = nullptr;
    size_t size = 0;
    ucp_mem_h memh = nullptr;

public:
    [[nodiscard]] ucp_mem_h
    getMemh() const noexcept {
        return memh;
    }

    [[nodiscard]] void *
    getBase() const noexcept {
        return base;
    }

    [[nodiscard]] size_t
    getSize() const noexcept {
        return size;
    }

    friend class nixlUcxWorker;
    friend class nixlUcxContext;
    friend class nixlUcxEp;
};

class nixlUcxContext {
private:
    /* Local UCX stuff */
    std::unique_ptr<ucp_context, void (*)(ucp_context_h)> ctx{nullptr, &ucp_cleanup};
    std::optional<ucs_memory_type_t> requiredDeviceMemoryType_;
    const nixl::ucx::mt_mode_t mtType_;
    const unsigned ucpVersion_;
    const std::string name_;
    const nixl_ucx_vram_memtype_hint_t vramMemTypeHintPolicy_;
    uint64_t supportedMemoryTypesMask_{0};
    ucs_memory_type_t vramMemTypeHint_{UCS_MEMORY_TYPE_UNKNOWN};

    void
    resolveMemoryTypeConfig();

    [[nodiscard]] bool
    supportsMemoryType(ucs_memory_type_t mem_type) const;

public:
    nixlUcxContext(
        const std::vector<std::string> &devs,
        bool prog_thread,
        unsigned long num_workers,
        nixl_thread_sync_t sync_mode,
        size_t num_device_channels,
        const std::string &engine_conf = "",
        const std::string &name = "",
        nixl_ucx_vram_memtype_hint_t vram_mem_type_hint_policy = nixl_ucx_vram_memtype_hint_t::AUTO,
        ucp_err_handling_mode_t err_handling_mode = UCP_ERR_HANDLING_MODE_PEER,
        bool device_api = true,
        std::optional<ucs_memory_type_t> required_device_type = std::nullopt);
    nixlUcxContext(nixlUcxContext &&) = delete;
    nixlUcxContext(const nixlUcxContext &) = delete;

    void
    operator=(nixlUcxContext &&) = delete;
    void
    operator=(const nixlUcxContext &) = delete;

    [[nodiscard]] const std::string &
    getName() const noexcept {
        return name_;
    }

    /* Memory management */
    int
    memReg(void *addr, size_t size, nixlUcxMem &mem, nixl_mem_t nixl_mem_type);
    [[nodiscard]] std::string
    packRkey(nixlUcxMem &mem);
    void
    memDereg(nixlUcxMem &mem);

    void
    warnAboutHardwareSupportMismatch() const;

    friend class nixlUcxWorker;
};

std::ostream &
operator<<(std::ostream &os, const nixlUcxContext &ctx);

[[nodiscard]] bool
nixlUcxMtLevelIsSupported(const nixl::ucx::mt_mode_t) noexcept;

class nixlUcxBackendReqH;
class nixlUcxWorker;

namespace nixl::ucx {
enum class flush_state_t : std::uint8_t {
    IDLE,
    IN_FLIGHT,
    COMPLETING,
    SIGNALING,
    DONE,
    DETACHED,
    RETRYING,
    ABANDONED,
};
} // namespace nixl::ucx

struct nixlUcxFlushRequest {
    nixlUcxFlushRequest(nixlUcxWorker &owning_worker, std::size_t request_size)
        : worker(owning_worker),
          memory(std::make_unique<std::byte[]>(request_size)),
          requestSize(request_size) {}

    [[nodiscard]] void *
    request() noexcept {
        return memory.get() + requestSize;
    }

    nixlUcxWorker &worker;
    nixlUcxFlushRequest *nextInPool = nullptr;
    nixlUcxBackendReqH *owner = nullptr;
    const nixlUcxEp *ep = nullptr;
    void (*retry)(nixlUcxFlushRequest &) noexcept = nullptr;
    std::mutex posting;
    std::atomic<nixl::ucx::flush_state_t> state = nixl::ucx::flush_state_t::IDLE;
    const std::unique_ptr<std::byte[]> memory;
    const std::size_t requestSize;
};

class nixlUcxWorker {
public:
    explicit nixlUcxWorker(
        const nixlUcxContext &,
        ucp_err_handling_mode_t ucp_err_handling_mode = nixl_ucx_default_err_handling_mode,
        size_t id = 0);

    virtual ~nixlUcxWorker() = default;

    nixlUcxWorker(nixlUcxWorker &&) = delete;
    nixlUcxWorker(const nixlUcxWorker &) = delete;
    void
    operator=(nixlUcxWorker &&) = delete;
    void
    operator=(const nixlUcxWorker &) = delete;

    /* Connection */
    [[nodiscard]] std::string
    epAddr();
    [[nodiscard]] std::unique_ptr<nixlUcxEp>
    connect(void *addr);

    /* Active message handling */
    int
    regAmCallback(nixl::ucx::am_cb_op_t msg_id, ucp_am_recv_callback_t cb, void *arg);

    /* Data access */
    unsigned
    progress();

    void
    progressLoop();

    [[nodiscard]] nixl_status_t
    test(nixlUcxReq req);

    void
    reqRelease(nixlUcxReq req);
    void
    reqCancel(nixlUcxReq req);

    [[nodiscard]] nixlUcxFlushRequest *
    acquireFlushRequest(nixlUcxBackendReqH *owner);
    void
    releaseFlushRequest(nixlUcxFlushRequest *request) noexcept;

    void
    deferFlush() noexcept {
        flushRetryPending_.exchange(true, std::memory_order_release);
    }

    [[nodiscard]] bool
    flushDeferred() const noexcept {
        return flushRetryPending_.load(std::memory_order_acquire);
    }

    [[nodiscard]] nixl_status_t
    arm() const noexcept;

    [[nodiscard]] int
    getEfd() const;

    /* GPU signal management */
    void
    prepGpuSignal(const nixlUcxMem &mem, void *signal) const;

    [[nodiscard]] ucp_worker_h
    get() const noexcept {
        return worker.get();
    }

    [[nodiscard]] size_t
    getId() const noexcept {
        return id_;
    }

    [[nodiscard]] const std::string &
    getName() const noexcept {
        return name_;
    }

private:
    [[nodiscard]] ucp_worker *
    createUcpWorker(const nixlUcxContext &) const;

    void
    retryFlushes() noexcept;

    const std::string name_;
    std::mutex flushRequestsMutex_;
    std::vector<std::unique_ptr<nixlUcxFlushRequest>> flushRequests_;
    std::vector<nixlUcxFlushRequest *> freeFlushRequests_;
    std::atomic<nixlUcxFlushRequest *> flushRequestsHead_ = nullptr;
    std::mutex flushRetryMutex_;
    std::atomic<bool> flushRetryPending_ = false;
    const std::unique_ptr<ucp_worker, void (*)(ucp_worker *)> worker;
    const std::size_t requestSize_;
    const ucp_err_handling_mode_t err_handling_mode_;
    const size_t id_;
};

std::ostream &
operator<<(std::ostream &os, const nixlUcxWorker &worker);

[[nodiscard]] nixl_b_params_t
get_ucx_backend_common_options();

/**
 * @brief Whether the mode is failover; false when UCX lacks failover
 */
[[nodiscard]] bool
isFailoverErrHandlingMode(ucp_err_handling_mode_t mode) noexcept;

/**
 * @brief Error-handling mode from the NIXL_PLUGIN_UCX_ERROR_HANDLING_MODE config option
 *
 * Returns @a mode when the option is not set or invalid.
 */
[[nodiscard]] ucp_err_handling_mode_t
ucx_err_mode(ucp_err_handling_mode_t mode = nixl_ucx_default_err_handling_mode);

[[nodiscard]] std::string_view
ucx_err_mode_to_string(ucp_err_handling_mode_t t);

[[nodiscard]] ucp_err_handling_mode_t
ucx_err_mode_from_string(std::string_view s);

[[nodiscard]] std::string_view
ucx_vram_memtype_hint_to_string(nixl_ucx_vram_memtype_hint_t t);

[[nodiscard]] nixl_ucx_vram_memtype_hint_t
ucx_vram_memtype_hint_from_string(std::string_view s);

#endif
