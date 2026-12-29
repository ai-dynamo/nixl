/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef NIXL_SRC_API_DEVICE_GPU_IMPL_GPUNETIO_DEVICE_GPUNETIO_CUH
#define NIXL_SRC_API_DEVICE_GPU_IMPL_GPUNETIO_DEVICE_GPUNETIO_CUH

#include <gpu/device_types.cuh>
#include <gpu/impl/level_utils.cuh>
#include <gpu/impl/gpunetio/device_gpunetio_compat.cuh>
#include <cstdint>
#include <cuda/atomic>

namespace nixl::gpu::impl::gpunetio {

static_assert(sizeof(GpunetioStatusPayload) <= xfer_status_payload_size);

template<typename T> using device_atomic_ref = cuda::atomic_ref<T, cuda::thread_scope_device>;

template<typename T>
__device__ inline device_atomic_ref<T>
deviceAtomic(T &value) {
    return device_atomic_ref<T>(value);
}

__device__ inline GpunetioStatusPayload *
statusPayload(xferStatusH *status) {
    return reinterpret_cast<GpunetioStatusPayload *>(status->storage);
}

__device__ inline bool
rangeIsValid(uint64_t base, uint64_t length, size_t offset, size_t bytes, uint64_t *address) {
    if (offset > length || bytes > length - offset) {
        return false;
    }
    const uint64_t offset64 = static_cast<uint64_t>(offset);
    const uint64_t bytes64 = static_cast<uint64_t>(bytes);
    if (static_cast<size_t>(offset64) != offset || static_cast<size_t>(bytes64) != bytes) {
        return false;
    }
    if (base > ~uint64_t{0} - offset64) {
        return false;
    }
    *address = base + offset64;
    return *address <= ~uint64_t{0} - bytes64;
}

__device__ inline bool
validView(const GpunetioDeviceView &view, uint32_t role) {
    return view.abi_version == gpunetio_device_view_abi_version && view.role == role &&
        view.context_cookie && view.channels && view.elems;
}

// Copies the fields of a view that standard operations use. They all lie in the first
// gpunetio_device_view_min_size bytes, which a backend of any ABI since 3 allocates, so
// validView() rejects another ABI's view without a read past its end.
__device__ inline GpunetioDeviceView
standardView(const GpunetioDeviceView &view) {
    GpunetioDeviceView copy{};
    copy.abi_version = view.abi_version;
    copy.role = view.role;
    copy.count = view.count;
    copy.context_cookie = view.context_cookie;
    copy.execution_gpu = view.execution_gpu;
    copy.channel_count = view.channel_count;
    copy.elems = view.elems;
    copy.channels = view.channels;
    return copy;
}

#if NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE

// Every SQ/CQ access below happens while the caller owns the lane (phase SCALAR),
// and a readSession only touches the QP while it owns the lane (phase POSTING).
// The lane's device-scope acquire/release orders the SDK's plain index updates
// between owners, so the SDK needs no atomics or QP lock of its own here. Taking
// the lane needs only acquire ordering: unlockLane's release store publishes.
inline constexpr auto owned_qp_mode = DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE;

// PUT publishes its source stores at GPU scope. Everything the NIC reads for a PUT is in
// the memory of the backend's GPU: local views must be VRAM of that GPU, and the SQ and
// its doorbell record are allocated there too, so a store only has to reach GPU scope
// before the doorbell. The submissions below already release at that scope
// (DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU) before the doorbell or the BlueFlame copy.
// A PUT source in host memory would need system scope.
inline constexpr auto putReleaseScope = cuda::thread_scope_device;

__device__ inline void
failLane(GpunetioDeviceLane *lane) {
    deviceAtomic(lane->failed).store(1, cuda::memory_order_relaxed);
    deviceAtomic(lane->phase).store(gpunetio_lane_phase_failed, cuda::memory_order_release);
}

__device__ inline void
unlockLane(GpunetioDeviceLane *lane, bool tail_published = true) {
    const uint32_t phase = lane->failed ?
        gpunetio_lane_phase_failed :
        (lane->next_retire == lane->active_ticket ? gpunetio_lane_phase_idle :
         (tail_published ? gpunetio_lane_phase_posted :
                           gpunetio_lane_phase_posted_unpublished));
    deviceAtomic(lane->phase).store(phase, cuda::memory_order_release);
}

// The lane's doorbell mode is a template argument: callers read lane->blue_flame once,
// before taking the lane, and the regular-doorbell path compiles without BlueFlame code.
template<bool blue_flame>
__device__ inline void
publish(GpunetioDeviceLane *lane, doca_gpu_dev_verbs_qp *qp) {
    // BlueFlame PUTs are always published inline, never deferred.
    if (!blue_flame && lane->active_ticket != lane->next_retire) {
        doca_gpu_dev_verbs_submit<owned_qp_mode,
                                  DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU,
                                  DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB>(qp,
                                                                             lane->active_ticket);
    }
}

// The scalar owner checks every CQE. Polling only the target would skip earlier errors.
template<bool blue_flame>
__device__ inline nixl_status_t
progress(GpunetioDeviceLane *lane, doca_gpu_dev_verbs_qp *qp, uint64_t target) {
    uint64_t next = lane->next_retire;
    nixl_status_t result = NIXL_SUCCESS;
    while (next < target) {
        // On success the SDK has issued its NIC acquire fence and advanced cqe_ci.
        int rc = compat::pollOne<owned_qp_mode>(qp, next);
        if (blue_flame && rc == EBUSY) {
            // Amortize lane acquisition for BlueFlame latency. Keep status
            // queries bounded so other producers can acquire the lane.
            constexpr int maxPolls = 64;
#pragma unroll 1
            for (int i = 1; i < maxPolls && rc == EBUSY; ++i) {
                rc = compat::pollOne<owned_qp_mode>(qp, next);
            }
        }
        if (rc == EBUSY) {
            result = NIXL_IN_PROG;
            break;
        }
        if (rc != 0) {
            result = NIXL_ERR_BACKEND;
            break;
        }
        ++next;
    }
    if (next != lane->next_retire) {
        // Publish the checked prefix to pollers in other CTAs once per call.
        doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
        deviceAtomic(lane->next_retire).store(next, cuda::memory_order_release);
    }
    if (result == NIXL_ERR_BACKEND) {
        failLane(lane); // After the successful prefix is visible.
    }
    return result;
}

enum class operation { get, put };

template<operation op, bool append_dump, bool blue_flame>
__device__ inline nixl_status_t
submitLockedImpl(GpunetioDeviceLane *lane,
                 doca_gpu_dev_verbs_qp *qp,
                 uint32_t capacity,
                 uint64_t local_address,
                 uint32_t local_key,
                 uint64_t remote_address,
                 uint32_t remote_key,
                 size_t bytes,
                 uint64_t flags,
                 xferStatusH *status) {
    static_assert(op == operation::get || op == operation::put,
                  "Unsupported native data operation");
    static_assert(!append_dump || op == operation::get, "DUMP is only valid for GET");
    if constexpr (blue_flame) {
        if (!compat::hasBlueFlame || op == operation::get || (flags & nixl::gpu::flags::defer) ||
            bytes > DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE) {
            // A BlueFlame QP carries one 64 B WQEBB per notification. Reject shapes that
            // would need the regular doorbell before reserving a slot or mutating status.
            return NIXL_ERR_NOT_SUPPORTED;
        }
    }
    const uint64_t chunks = 1 + (bytes - 1) / DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE;
    constexpr uint64_t consistency_wqes = append_dump ? 1 : 0;
    if (chunks + consistency_wqes > ~uint64_t{0} - lane->active_ticket) {
        return NIXL_ERR_BACKEND;
    }
    if (lane->generation == ~uint64_t{0}) {
        return NIXL_ERR_BACKEND;
    }
    ++lane->generation;
    uint64_t ticket = 0;
    size_t offset = 0;
    do {
        // Retire before reserve: the SDK availability wait does not propagate CQ errors.
        if (lane->active_ticket - lane->next_retire >= capacity - 1) {
            // A full queue may hold deferred WQEs; nothing is added while waiting.
            publish<blue_flame>(lane, qp);
            do {
                // Retire every completed CQE, not just one, before checking capacity again.
                if (progress<blue_flame>(lane, qp, lane->active_ticket) == NIXL_ERR_BACKEND) {
                    return NIXL_ERR_BACKEND;
                }
            } while (lane->active_ticket - lane->next_retire >= capacity - 1);
        }
        const size_t remaining = bytes - offset;
        const size_t chunk = remaining < DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE ?
            remaining :
            DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE;
        // The capacity check above retired this slot's previous WQE, which is what the SDK's
        // availability check would poll the CQ for.
        ticket = doca_gpu_dev_verbs_reserve_wq_slots<owned_qp_mode>(
            qp, 1, DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_SKIP_AVAILABILITY_CHECK);
        auto *wqe = doca_gpu_dev_verbs_get_wqe_ptr(qp, ticket);
        // Signal each transfer; completion is checked in FIFO order.
        constexpr auto ctrl = DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE;
        if constexpr (op == operation::get) {
            doca_gpu_dev_verbs_wqe_prepare_read(qp,
                                                wqe,
                                                ticket,
                                                ctrl,
                                                remote_address + offset,
                                                remote_key,
                                                local_address + offset,
                                                local_key,
                                                chunk);
        } else if constexpr (op == operation::put) {
            auto prepare = [&](doca_gpu_dev_verbs_wqe *dst) {
                doca_gpu_dev_verbs_wqe_prepare_write(qp,
                                                     dst,
                                                     ticket,
                                                     DOCA_GPUNETIO_MLX5_OPCODE_RDMA_WRITE,
                                                     ctrl,
                                                     0,
                                                     remote_address + offset,
                                                     remote_key,
                                                     local_address + offset,
                                                     local_key,
                                                     chunk);
            };
            prepare(wqe);
            if constexpr (blue_flame) {
                // The QP lock is per lane, but shared storage is per CTA. Only
                // linear thread zero may stage a WQE, even across engines.
                const bool stage = threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0;
                // cp.async.bulk reads the staged WQE and needs only a 16 B aligned source.
                __shared__ __align__(16) doca_gpu_dev_verbs_wqe staged;
                if (stage) {
                    prepare(&staged);
                }
                doca_gpu_dev_verbs_mark_wqes_ready<owned_qp_mode>(qp, ticket, ticket);
                lane->active_ticket = ticket + 1;
                // Both submissions release this thread's payload and SQ stores at GPU scope
                // before the BlueFlame copy or the doorbell (see putReleaseScope).
                if (stage) {
                    doca_gpu_dev_verbs_submit_bf<owned_qp_mode, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU>(
                        qp, ticket + 1, &staged);
                } else {
                    doca_gpu_dev_verbs_submit_db<owned_qp_mode, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU>(
                        qp, ticket + 1);
                }
                break;
            }
        }
        doca_gpu_dev_verbs_mark_wqes_ready<owned_qp_mode>(qp, ticket, ticket);
        lane->active_ticket = ticket + 1;
        offset += chunk;
    } while (offset < bytes);
    if constexpr (append_dump) {
        // DUMP reads and discards one local byte; the GET destination stays registered
        // until this final CQE completes. Check READ and DUMP errors in the same FIFO.
        if (lane->active_ticket - lane->next_retire >= capacity - 1) {
            publish<blue_flame>(lane, qp);
            do {
                if (progress<blue_flame>(lane, qp, lane->active_ticket) == NIXL_ERR_BACKEND) {
                    return NIXL_ERR_BACKEND;
                }
            } while (lane->active_ticket - lane->next_retire >= capacity - 1);
        }
        ticket = doca_gpu_dev_verbs_reserve_wq_slots<owned_qp_mode>(
            qp, 1, DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_SKIP_AVAILABILITY_CHECK);
        doca_gpu_dev_verbs_wqe_prepare_dump(qp,
                                            doca_gpu_dev_verbs_get_wqe_ptr(qp, ticket),
                                            ticket,
                                            DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE,
                                            local_address,
                                            local_key,
                                            1);
        doca_gpu_dev_verbs_mark_wqes_ready<owned_qp_mode>(qp, ticket, ticket);
        lane->active_ticket = ticket + 1;
    }
    if (!(flags & nixl::gpu::flags::defer)) {
        publish<blue_flame>(lane, qp);
    }
    if (status) {
        auto *payload = statusPayload(status);
        *payload = {lane, ticket, NIXL_IN_PROG, 1};
        status->mode = exec_mode_t::GPUNETIO_DIRECT;
    }
    return NIXL_IN_PROG;
}

template<operation op, bool blue_flame>
__device__ inline nixl_status_t
submitLocked(GpunetioDeviceLane *lane,
             doca_gpu_dev_verbs_qp *qp,
             uint64_t local_address,
             uint32_t local_key,
             uint64_t remote_address,
             uint32_t remote_key,
             size_t bytes,
             uint64_t flags,
             xferStatusH *status) {
    // A bound lane keeps its QP, and a rebind writes a fresh lane, so the QP is checked
    // only until a GET or PUT on a need_mcst=false QP stores its capacity.
    uint32_t capacity = lane->capacity;
    if (lane->failed || !qp || (!capacity && !compat::usesGpuSmDoorbell(qp))) {
        failLane(lane);
        return NIXL_ERR_BACKEND;
    }
    if (!capacity) {
        auto *cq = doca_gpu_dev_verbs_qp_get_cq_sq(qp);
        capacity = cq ? min(uint32_t(qp->sq_wqe_num), cq->cqe_num) : 0;
        if (capacity < 2) {
            return NIXL_ERR_BACKEND;
        }
        if (compat::needsDump(qp)) {
            // Leave capacity uncached: older ABI-3 consumers must still check MCST.
            constexpr bool append_dump = op == operation::get;
            return submitLockedImpl<op, append_dump, blue_flame>(lane,
                                                                 qp,
                                                                 capacity,
                                                                 local_address,
                                                                 local_key,
                                                                 remote_address,
                                                                 remote_key,
                                                                 bytes,
                                                                 flags,
                                                                 status);
        }
        lane->capacity = capacity;
    }
    return submitLockedImpl<op, false, blue_flame>(lane,
                                                   qp,
                                                   capacity,
                                                   local_address,
                                                   local_key,
                                                   remote_address,
                                                   remote_key,
                                                   bytes,
                                                   flags,
                                                   status);
}

template<operation op, level_t level>
__device__ inline nixl_status_t
submit(const memViewElem &local,
       const memViewElem &remote,
       size_t bytes,
       unsigned channel,
       uint64_t flags,
       xferStatusH *status) {
    if (flags & ~nixl::gpu::flags::defer) {
        return NIXL_ERR_INVALID_PARAM;
    }
    // Validation reads the views, then their elements and the lane. None of it is in L1 after
    // the previous call's acquire, so each level's loads are issued together, before any of
    // its checks: two L2 round trips instead of one per dependent field.
    const auto *r = static_cast<const GpunetioDeviceView *>(remote.mvh);
    const auto *l = static_cast<const GpunetioDeviceView *>(local.mvh);
    GpunetioDeviceView rv{}, lv{};
    if (r) {
        rv = standardView(*r);
    }
    if (l) {
        lv = standardView(*l);
    }
    if (status) {
        if (status->mode != exec_mode_t{} && status->mode != exec_mode_t::GPUNETIO_DIRECT) {
            return NIXL_ERR_INVALID_PARAM;
        }
        // A request retired by another poller, or on a failed channel, is final even if its
        // handle was never polled; only a still-outstanding request blocks reuse. Like
        // pollStatus, this reads old->lane: the engine that accepted it must still exist.
        const auto *old = statusPayload(status);
        if (status->mode == exec_mode_t::GPUNETIO_DIRECT && old->initialized &&
            old->cached_status == NIXL_IN_PROG && old->lane &&
            old->ticket >= deviceAtomic(old->lane->next_retire).load(cuda::memory_order_acquire) &&
            deviceAtomic(old->lane->phase).load(cuda::memory_order_acquire) !=
                gpunetio_lane_phase_failed) {
            return NIXL_ERR_REPOST_ACTIVE;
        }
    }
    if (!r || !l || !bytes || !validView(rv, gpunetio_device_view_role_remote) ||
        !validView(lv, gpunetio_device_view_role_local) || remote.index >= rv.count ||
        local.index >= lv.count || lv.context_cookie != rv.context_cookie ||
        lv.execution_gpu != rv.execution_gpu || lv.channels != rv.channels ||
        channel >= rv.channel_count) {
        return NIXL_ERR_INVALID_PARAM;
    }
    auto *lane = rv.channels + channel;
    // The host sets the QP and the doorbell mode when it binds the lane: read both once,
    // before taking the lane, so the locked path does not wait for them.
    auto *const qp = lane->qp;
    const bool blue_flame = lane->blue_flame;
    const GpunetioViewElem re = rv.elems[remote.index];
    const GpunetioViewElem le = lv.elems[local.index];
    // A THREAD producer needs no fence of its own: the SDK's GPU-scope release before the
    // doorbell covers its source stores, and a deferred PUT reaches a later publisher through
    // the lane's release/acquire (see putReleaseScope).
    auto phase = deviceAtomic(lane->phase);
    // The first load is issued with the element loads, before their checks.
    uint32_t previous = phase.load(cuda::memory_order_acquire);
    uint64_t ra, la;
    if (!re.valid || re.peer_slot != gpunetio_remote_peer_slot ||
        !rangeIsValid(re.base, re.length, remote.offset, bytes, &ra) || !le.valid ||
        le.peer_slot != gpunetio_local_peer_slot ||
        !rangeIsValid(le.base, le.length, local.offset, bytes, &la)) {
        return NIXL_ERR_INVALID_PARAM;
    }
    // Retry without sleeping: a nanosleep backoff measured slower
    // with 128 THREAD callers sharing one channel.
    for (;; previous = phase.load(cuda::memory_order_acquire)) {
        if (previous == gpunetio_lane_phase_failed) {
            return NIXL_ERR_BACKEND;
        }
        if (previous == gpunetio_lane_phase_posting) {
            return NIXL_ERR_NOT_ALLOWED; // A readSession owns the lane until finish().
        }
        if ((previous == gpunetio_lane_phase_idle || previous == gpunetio_lane_phase_posted ||
             previous == gpunetio_lane_phase_posted_unpublished) &&
            phase.compare_exchange_weak(previous,
                                        gpunetio_lane_phase_scalar,
                                        cuda::memory_order_acquire,
                                        cuda::memory_order_acquire)) {
            // Unlock inside this branch before leaving the loop: same-warp callers may contend.
            const auto result = blue_flame ?
                submitLocked<op, true>(lane, qp, la, le.key, ra, re.key, bytes, flags, status) :
                submitLocked<op, false>(lane, qp, la, le.key, ra, re.key, bytes, flags, status);
            const bool published = blue_flame || !(flags & nixl::gpu::flags::defer);
            unlockLane(lane,
                       result == NIXL_IN_PROG ? published :
                                                previous == gpunetio_lane_phase_posted);
            return result;
        }
    }
}

__device__ inline nixl_status_t
pollStatus(xferStatusH &status) {
    auto *payload = statusPayload(&status);
    if (!payload->initialized || !payload->lane) {
        return NIXL_ERR_INVALID_PARAM;
    }
    if (payload->cached_status != NIXL_IN_PROG) {
        return static_cast<nixl_status_t>(payload->cached_status);
    }
    auto *lane = payload->lane;
    // Bound-lane constants, read before the acquires below (see submit).
    auto *const qp = lane->qp;
    const bool blue_flame = lane->blue_flame;
    if (payload->ticket < deviceAtomic(lane->next_retire).load(cuda::memory_order_acquire)) {
        payload->cached_status = NIXL_SUCCESS;
        return NIXL_SUCCESS;
    }
    auto phase = deviceAtomic(lane->phase);
    // Only a POSTED lane has requests to retire: exchange it directly. A failed exchange
    // returns the phase, with the same acquire as a load.
    uint32_t previous = phase.load(cuda::memory_order_acquire);
    bool need_publish = false;
    for (;;) {
        if (previous == gpunetio_lane_phase_failed) {
            // Acquiring FAILED also acquires the successfully checked prefix before the error.
            const auto result =
                payload->ticket < deviceAtomic(lane->next_retire).load(cuda::memory_order_acquire) ?
                NIXL_SUCCESS :
                NIXL_ERR_BACKEND;
            payload->cached_status = result;
            return result;
        }
        if (previous != gpunetio_lane_phase_posted &&
            previous != gpunetio_lane_phase_posted_unpublished) {
            return NIXL_IN_PROG;
        }
        need_publish = previous == gpunetio_lane_phase_posted_unpublished;
        if (phase.compare_exchange_weak(previous,
                                        gpunetio_lane_phase_scalar,
                                        cuda::memory_order_acquire,
                                        cuda::memory_order_acquire)) {
            break;
        }
    }
    // Retire every completed CQE, not only this request's, so other pollers resolve
    // on the lock-free fast path. A failure after this request keeps its success.
    if (blue_flame) {
        publish<true>(lane, qp);
    } else if (need_publish) {
        publish<false>(lane, qp);
    }
    // Stay on the lane for a bounded spin so short waits do not pay a lane
    // acquire/release per CQ poll, while other producers still get a turn.
    constexpr int maxSpins = 64;
#pragma unroll 1
    for (int spin = 0; spin < maxSpins; ++spin) {
        if (blue_flame) {
            progress<true>(lane, qp, lane->active_ticket);
        } else {
            progress<false>(lane, qp, lane->active_ticket);
        }
        if (payload->ticket < lane->next_retire || lane->failed) {
            break;
        }
    }
    nixl_status_t result = NIXL_IN_PROG;
    if (payload->ticket < lane->next_retire) {
        result = NIXL_SUCCESS;
    } else if (lane->failed) {
        result = NIXL_ERR_BACKEND;
    }
    payload->cached_status = result;
    unlockLane(lane, true);
    return result;
}

#endif

template<level_t level>
__device__ nixl_status_t
getXferStatus(xferStatusH &status) {
#if NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE
    if constexpr (level != level_t::GRID) {
        nixl_status_t result = NIXL_IN_PROG;
        if (isLeader<level>()) {
            result = pollStatus(status);
        }
        result = broadcastStatus<level>(result);
        if constexpr (level == level_t::WARP) {
            sync<level>();
        }
        return result;
    }
#endif
    return NIXL_ERR_NOT_SUPPORTED;
}

template<level_t level>
__device__ nixl_status_t
get(const memViewElem &dst,
    const memViewElem &src,
    size_t bytes,
    unsigned channel,
    uint64_t flags,
    xferStatusH *status) {
#if NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE
    if constexpr (level != level_t::GRID) {
        sync<level>();
        nixl_status_t result = NIXL_IN_PROG;
        if (isLeader<level>()) {
            result = submit<operation::get, level>(dst, src, bytes, channel, flags, status);
        }
        result = broadcastStatus<level>(result);
        if constexpr (level == level_t::WARP) {
            sync<level>();
        }
        return result;
    }
#endif
    return NIXL_ERR_NOT_SUPPORTED;
}

template<level_t level>
__device__ nixl_status_t
put(const memViewElem &src,
    const memViewElem &dst,
    size_t bytes,
    unsigned channel,
    uint64_t flags,
    xferStatusH *status) {
#if NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE
    if constexpr (level != level_t::GRID) {
        // Each collective producer releases its stores before the leader posts.
        // A THREAD producer is covered by the doorbell path (see putReleaseScope).
        if constexpr (level != level_t::THREAD) {
            cuda::atomic_thread_fence(cuda::memory_order_release, putReleaseScope);
        }
        sync<level>();
        nixl_status_t result = NIXL_IN_PROG;
        if (isLeader<level>()) {
            result = submit<operation::put, level>(src, dst, bytes, channel, flags, status);
        }
        result = broadcastStatus<level>(result);
        if constexpr (level == level_t::WARP) {
            sync<level>();
        }
        return result;
    }
#endif
    return NIXL_ERR_NOT_SUPPORTED;
}

__device__ inline void *
getPtr(void *, size_t) {
    return nullptr;
}

} // namespace nixl::gpu::impl::gpunetio
#endif
