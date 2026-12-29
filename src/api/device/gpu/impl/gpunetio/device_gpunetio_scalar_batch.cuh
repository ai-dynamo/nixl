/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef NIXL_SRC_API_DEVICE_GPU_IMPL_GPUNETIO_DEVICE_GPUNETIO_SCALAR_BATCH_CUH
#define NIXL_SRC_API_DEVICE_GPU_IMPL_GPUNETIO_DEVICE_GPUNETIO_SCALAR_BATCH_CUH

#include <gpu/device_types.cuh>
#include <gpu/impl/gpunetio/device_gpunetio.cuh>
#include <cstdint>
#include <type_traits>

namespace nixl::gpu {

/**
 * Batch publication policy for putBatch().
 *
 * A manual or auto batch that has unpublished puts holds the channel lane until a publish
 * (auto threshold/queue pressure) or flushBatch() releases it. The batch owner must then
 * flush before another producer uses that channel and before polling any status from the
 * batch; publish from the same producer that posted the batch. A batch is single-producer.
 */
struct PutBatchState {
    // 0: publish every put, 1: publish only on flushBatch() or queue pressure,
    // 2: publish every threshold puts and on flushBatch() or queue pressure.
    uint32_t mode = 0;
    uint32_t threshold = 16;
    uint32_t pending = 0;
    uint64_t doorbells = 0;
    // Set internally on the first accepted put; a batch belongs to one channel lane.
    void *lane = nullptr;
    // Resolved view/element cache for repeated puts from the same immutable views.
    // Cleared automatically when a call names a different view handle or element.
    const void *local_view = nullptr;
    const void *remote_view = nullptr;
    const void *local_elems = nullptr;
    const void *remote_elems = nullptr;
    uint64_t local_count = 0;
    uint64_t remote_count = 0;
    uint64_t context_cookie = 0;
    uint32_t channel_count = 0;
    void *channels = nullptr;
    uint64_t local_index = ~uint64_t{0};
    uint64_t local_base = 0;
    uint64_t local_length = 0;
    uint32_t local_key = 0;
    uint64_t remote_index = ~uint64_t{0};
    uint64_t remote_base = 0;
    uint64_t remote_length = 0;
    uint32_t remote_key = 0;
    // Bound lane state, filled after the first accepted put on this batch.
    void *qp = nullptr;
    uint32_t capacity = 0;
    uint32_t phase_hint = 0;
    uint32_t lane_held = 0;
};

inline constexpr uint32_t put_batch_immediate = 0;
inline constexpr uint32_t put_batch_manual = 1;
inline constexpr uint32_t put_batch_auto = 2;

template<typename T, exec_mode_t mode = exec_mode_t::DYNAMIC>
__device__ nixl_status_t
putScalar(T value,
          const memViewElem &dst,
          uint32_t active_mask = 0xffffffffu,
          unsigned channel_id = 0,
          uint64_t flags = 0,
          xferStatusH *xfer_status = nullptr);

/**
 * Queue one RDMA WRITE into a lane-owned batch. Manual/auto pending puts keep the lane held
 * until publish/flushBatch(); immediate publishes each put and releases the lane.
 */
template<exec_mode_t mode = exec_mode_t::DYNAMIC>
__device__ nixl_status_t
putBatch(const memViewElem &src,
         const memViewElem &dst,
         size_t bytes,
         unsigned channel_id,
         PutBatchState &batch,
         uint64_t flags = 0,
         xferStatusH *xfer_status = nullptr);

/** Publish pending puts and release a lane held by @p batch. */
template<exec_mode_t mode = exec_mode_t::DYNAMIC>
__device__ nixl_status_t
flushBatch(const memViewElem &remote, unsigned channel_id, PutBatchState &batch);

} // namespace nixl::gpu

#if NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE

namespace nixl::gpu {

namespace scalar_batch_detail {

    using namespace nixl::gpu::impl::gpunetio;

    __device__ inline nixl_status_t
    checkMode(exec_mode_t view_mode, exec_mode_t requested) {
        if (requested != exec_mode_t::DYNAMIC) {
            if (requested != exec_mode_t::GPUNETIO_DIRECT) {
                return NIXL_ERR_NOT_SUPPORTED;
            }
            if (view_mode != exec_mode_t::GPUNETIO_DIRECT) {
                return NIXL_ERR_INVALID_PARAM;
            }
            return NIXL_SUCCESS;
        }
        return view_mode == exec_mode_t::GPUNETIO_DIRECT ? NIXL_SUCCESS : NIXL_ERR_NOT_SUPPORTED;
    }

    template<exec_mode_t mode>
    __device__ inline nixl_status_t
    unwrapView(const memViewElem &elem, uint32_t role, const GpunetioDeviceView **view) {
        if (!elem.mvh) {
            return NIXL_ERR_INVALID_PARAM;
        }
        const auto *wrapper = static_cast<const memViewWrapper *>(elem.mvh);
        const auto mode_rc = checkMode(wrapper->execution_mode, mode);
        if (mode_rc != NIXL_SUCCESS) {
            return mode_rc;
        }
        if (!wrapper->backend_memview) {
            return NIXL_ERR_INVALID_PARAM;
        }
        const auto *raw = static_cast<const GpunetioDeviceView *>(wrapper->backend_memview);
        GpunetioDeviceView copy = standardView(*raw);
        if (!validView(copy, role) || elem.index >= copy.count) {
            return NIXL_ERR_INVALID_PARAM;
        }
        *view = raw;
        return NIXL_SUCCESS;
    }

    __device__ inline nixl_status_t
    resolveElem(const GpunetioDeviceView *view,
                const memViewElem &elem,
                uint32_t role,
                size_t bytes,
                uint64_t *address,
                uint32_t *key) {
        const GpunetioDeviceView copy = standardView(*view);
        const GpunetioViewElem el = copy.elems[elem.index];
        const uint32_t expected_slot = role == gpunetio_device_view_role_local ?
            gpunetio_local_peer_slot :
            gpunetio_remote_peer_slot;
        if (!el.valid || el.peer_slot != expected_slot ||
            !rangeIsValid(el.base, el.length, elem.offset, bytes, address)) {
            return NIXL_ERR_INVALID_PARAM;
        }
        *key = el.key;
        return NIXL_SUCCESS;
    }

    template<exec_mode_t mode>
    __device__ inline nixl_status_t
    checkStatus(xferStatusH *status) {
        if (!status) {
            return NIXL_SUCCESS;
        }
        if (status->mode != exec_mode_t{} && status->mode != exec_mode_t::GPUNETIO_DIRECT) {
            return NIXL_ERR_INVALID_PARAM;
        }
        const auto *old = statusPayload(status);
        if (status->mode == exec_mode_t::GPUNETIO_DIRECT && old->initialized &&
            old->cached_status == NIXL_IN_PROG && old->lane &&
            old->ticket >= deviceAtomic(old->lane->next_retire).load(cuda::memory_order_acquire) &&
            deviceAtomic(old->lane->phase).load(cuda::memory_order_acquire) !=
                gpunetio_lane_phase_failed) {
            return NIXL_ERR_REPOST_ACTIVE;
        }
        (void)mode;
        return NIXL_SUCCESS;
    }

    __device__ inline void
    storeStatus(xferStatusH *status, GpunetioDeviceLane *lane, uint64_t ticket) {
        if (status) {
            auto *payload = statusPayload(status);
            *payload = {lane, ticket, NIXL_IN_PROG, 1};
            status->mode = exec_mode_t::GPUNETIO_DIRECT;
        }
    }

    __device__ inline nixl_status_t
    acquireLane(GpunetioDeviceLane *lane,
                doca_gpu_dev_verbs_qp **qp_out,
                uint32_t *capacity_out,
                doca_gpu_dev_verbs_qp *cached_qp = nullptr,
                uint32_t cached_capacity = 0,
                uint32_t expected_hint = gpunetio_lane_phase_posted) {
        auto phase = deviceAtomic(lane->phase);
        uint32_t previous = expected_hint;
        for (;;) {
            if (previous == gpunetio_lane_phase_failed) {
                return NIXL_ERR_BACKEND;
            }
            if (previous == gpunetio_lane_phase_posting) {
                return NIXL_ERR_NOT_ALLOWED;
            }
            if ((previous == gpunetio_lane_phase_idle ||
                 previous == gpunetio_lane_phase_posted ||
                 previous == gpunetio_lane_phase_posted_unpublished) &&
                phase.compare_exchange_weak(previous,
                                            gpunetio_lane_phase_scalar,
                                            cuda::memory_order_acquire,
                                            cuda::memory_order_acquire)) {
                break;
            }
            if (previous == gpunetio_lane_phase_scalar) {
                previous = phase.load(cuda::memory_order_acquire);
            }
        }
        if (cached_qp) {
            *qp_out = cached_qp;
            *capacity_out = cached_capacity;
            return NIXL_SUCCESS;
        }
        if (lane->failed) {
            unlockLane(lane);
            return NIXL_ERR_BACKEND;
        }
        auto *qp = lane->qp;
        if (!qp || (!lane->capacity && !compat::usesGpuSmDoorbell(qp))) {
            failLane(lane);
            return NIXL_ERR_BACKEND;
        }
        uint32_t capacity = lane->capacity;
        if (!capacity) {
            auto *cq = doca_gpu_dev_verbs_qp_get_cq_sq(qp);
            capacity = cq ? min(uint32_t(qp->sq_wqe_num), uint32_t(cq->cqe_num)) : 0;
            if (capacity < 2) {
                unlockLane(lane);
                return NIXL_ERR_BACKEND;
            }
            if (!compat::needsDump(qp)) {
                lane->capacity = capacity;
            }
        }
        *qp_out = qp;
        *capacity_out = capacity;
        return NIXL_SUCCESS;
    }

    __device__ inline void
    publishLocked(GpunetioDeviceLane *lane, doca_gpu_dev_verbs_qp *qp) {
        if (lane->active_ticket != lane->next_retire) {
            doca_gpu_dev_verbs_submit<owned_qp_mode,
                                      DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU,
                                      DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB>(
                qp, lane->active_ticket);
        }
    }

    __device__ inline nixl_status_t
    makeRoomLocked(GpunetioDeviceLane *lane,
                   doca_gpu_dev_verbs_qp *qp,
                   uint32_t capacity,
                   uint32_t need,
                   uint64_t *doorbells) {
        if (need >= capacity) {
            return NIXL_ERR_INVALID_PARAM;
        }
        bool published = false;
        while (lane->active_ticket - lane->next_retire + need > uint64_t(capacity) - 1) {
            if (!published && lane->active_ticket != lane->next_retire) {
                publishLocked(lane, qp);
                published = true;
                if (doorbells) {
                    ++*doorbells;
                }
            }
            if (progress<false>(lane, qp, lane->active_ticket) == NIXL_ERR_BACKEND) {
                return NIXL_ERR_BACKEND;
            }
        }
        return NIXL_SUCCESS;
    }

    __device__ inline void
    prepareInlineHeader(doca_gpu_dev_verbs_qp *qp,
                        doca_gpu_dev_verbs_wqe *wqe,
                        uint64_t ticket,
                        uint64_t raddr,
                        uint32_t rkey,
                        uint32_t bytes) {
        doca_gpu_dev_verbs_prepare_inl_rdma_write_wqe_header(qp,
                                                             wqe,
                                                             static_cast<uint16_t>(ticket),
                                                             DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE,
                                                             raddr,
                                                             rkey,
                                                             bytes);
        auto *seg = reinterpret_cast<struct mlx5_wqe_inl_data_seg *>(
            reinterpret_cast<uintptr_t>(wqe) + sizeof(struct doca_gpu_dev_verbs_wqe_ctrl_seg) +
            sizeof(struct mlx5_wqe_raddr_seg));
        seg->byte_count = doca_gpu_dev_verbs_bswap32(bytes | MLX5_INLINE_SEG);
    }

    template<typename T>
    __device__ inline void
    storeInlineValue(uintptr_t address, const T &value) {
        if constexpr (sizeof(T) == 4) {
            uint32_t bits;
            __builtin_memcpy(&bits, &value, sizeof(bits));
            *reinterpret_cast<uint32_t *>(address) = bits;
        } else if constexpr (sizeof(T) == 8) {
            uint32_t bits[2];
            __builtin_memcpy(bits, &value, sizeof(bits));
            auto *dst = reinterpret_cast<uint32_t *>(address);
            dst[0] = bits[0];
            dst[1] = bits[1];
        } else {
            const auto *src = reinterpret_cast<const unsigned char *>(&value);
            auto *dst = reinterpret_cast<unsigned char *>(address);
            for (uint32_t i = 0; i < sizeof(T); ++i) {
                dst[i] = src[i];
            }
        }
    }

    inline constexpr uint32_t inlineDataOffset = 32 + 4;

    template<typename T, exec_mode_t mode>
    __device__ inline nixl_status_t
    putScalarImpl(T value,
                  const memViewElem &dst,
                  uint32_t active_mask,
                  unsigned channel_id,
                  uint64_t flags,
                  xferStatusH *status) {
        static_assert(std::is_trivially_copyable_v<T>,
                      "putScalar requires a trivially copyable value");
        static_assert(sizeof(T) <= DOCA_GPUNETIO_VERBS_MAX_INLINE_SIZE,
                      "putScalar value must fit in one inline WQE");
        constexpr uint32_t full = 0xffffffffu;
        constexpr uint32_t elem = sizeof(T);
        constexpr uint32_t vpw = DOCA_GPUNETIO_VERBS_MAX_INLINE_SIZE / elem;
        static_assert(vpw > 0, "scalar does not fit inline");

        if (flags & ~nixl::gpu::flags::defer) {
            return NIXL_ERR_INVALID_PARAM;
        }
        if (!active_mask) {
            return NIXL_ERR_INVALID_PARAM;
        }
        const uint32_t lane = threadIdx.x & 31u;
        const bool active = ((active_mask >> lane) & 1u) != 0;
        const uint32_t ref_lane = __ffs(active_mask) - 1;
        const uint32_t total = __popc(active_mask);

        nixl_status_t status_rc = NIXL_SUCCESS;
        if (lane == 0) {
            status_rc = checkStatus<mode>(status);
        }
        status_rc = static_cast<nixl_status_t>(__shfl_sync(full, static_cast<int>(status_rc), 0));
        if (status_rc != NIXL_SUCCESS) {
            return status_rc;
        }

        uint64_t raddr = 0;
        uint32_t rkey = 0;
        const GpunetioDeviceView *rview = nullptr;
        bool ok = true;
        if (active) {
            ok = unwrapView<mode>(dst, gpunetio_device_view_role_remote, &rview) == NIXL_SUCCESS;
            if (ok) {
                ok = resolveElem(
                         rview, dst, gpunetio_device_view_role_remote, elem, &raddr, &rkey) ==
                    NIXL_SUCCESS;
            }
        }
        if (!__all_sync(full, !active || ok)) {
            return NIXL_ERR_INVALID_PARAM;
        }
        const unsigned long long rview_bits = __shfl_sync(
            full, static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(rview)), ref_lane);
        if (!__all_sync(full,
                        !active ||
                            static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(rview)) ==
                                rview_bits)) {
            return NIXL_ERR_NOT_SUPPORTED;
        }
        rview = reinterpret_cast<const GpunetioDeviceView *>(rview_bits);
        const GpunetioDeviceView rv = standardView(*rview);
        if (channel_id >= rv.channel_count) {
            return NIXL_ERR_INVALID_PARAM;
        }
        auto *lane_ptr = rv.channels + channel_id;
        const bool blue_flame = lane_ptr->blue_flame != 0;
        if (blue_flame && (!compat::hasBlueFlame || (flags & nixl::gpu::flags::defer))) {
            return NIXL_ERR_NOT_SUPPORTED;
        }

        const uint32_t rank = active ? __popc(active_mask & ((1u << lane) - 1u)) : 0u;
        uint64_t candidate = 0;
        bool underflow = false;
        if (active) {
            const uint64_t offset = uint64_t(rank) * elem;
            if (raddr < offset) {
                underflow = true;
            } else {
                candidate = raddr - offset;
            }
        }
        const uint64_t ref_candidate = __shfl_sync(full, candidate, ref_lane);
        const uint32_t ref_key = __shfl_sync(full, rkey, ref_lane);
        const bool can_merge =
            __all_sync(full,
                       !active || (!underflow && candidate == ref_candidate && rkey == ref_key)) &&
            !underflow;
        if (blue_flame && (!can_merge || total > vpw)) {
            return NIXL_ERR_NOT_SUPPORTED;
        }

        const uint32_t num_wqes = can_merge ? (total + vpw - 1) / vpw : total;
        const uint32_t my_wqe = can_merge ? rank / vpw : rank;

        nixl_status_t rc = NIXL_SUCCESS;
        doca_gpu_dev_verbs_qp *qp = nullptr;
        uint32_t capacity = 0;
        uint64_t base = 0;
        bool locked = false;
        bool stage = false;
        __shared__ __align__(16) doca_gpu_dev_verbs_wqe staged;

        if (lane == 0) {
            rc = acquireLane(lane_ptr, &qp, &capacity);
            locked = rc == NIXL_SUCCESS;
            if (rc == NIXL_SUCCESS && blue_flame) {
                if (lane_ptr->active_ticket != lane_ptr->next_retire) {
                    rc = NIXL_ERR_NOT_ALLOWED;
                } else if (lane_ptr->generation == ~uint64_t{0}) {
                    rc = NIXL_ERR_BACKEND;
                } else {
                    rc = makeRoomLocked(lane_ptr, qp, capacity, 1, nullptr);
                }
            } else if (rc == NIXL_SUCCESS) {
                if (lane_ptr->generation == ~uint64_t{0} ||
                    lane_ptr->active_ticket > ~uint64_t{0} - num_wqes) {
                    rc = NIXL_ERR_BACKEND;
                } else {
                    rc = makeRoomLocked(lane_ptr, qp, capacity, num_wqes, nullptr);
                }
            }
            if (rc == NIXL_SUCCESS) {
                base = doca_gpu_dev_verbs_reserve_wq_slots<owned_qp_mode>(
                    qp, num_wqes, DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_SKIP_AVAILABILITY_CHECK);
                stage = threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0;
            }
            if (rc != NIXL_SUCCESS && locked) {
                unlockLane(lane_ptr);
                locked = false;
            }
        }
        rc = static_cast<nixl_status_t>(__shfl_sync(full, static_cast<int>(rc), 0));
        const unsigned long long qp_bits =
            __shfl_sync(full, static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(qp)), 0);
        base = __shfl_sync(full, static_cast<unsigned long long>(base), 0);
        stage = __shfl_sync(full, stage ? 1 : 0, 0) != 0;
        if (rc != NIXL_SUCCESS) {
            return rc;
        }
        qp = reinterpret_cast<doca_gpu_dev_verbs_qp *>(qp_bits);

        if (lane < num_wqes) {
            auto *zero_wqe = reinterpret_cast<uint64_t *>(
                doca_gpu_dev_verbs_get_wqe_ptr(qp, static_cast<uint16_t>(base + lane)));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                zero_wqe[i] = 0;
            }
        }
        if (blue_flame && stage && lane < 8) {
            reinterpret_cast<uint64_t *>(&staged)[lane] = 0;
        }
        __syncwarp();
        if (active) {
            const uint64_t ticket = base + my_wqe;
            auto *wqe = doca_gpu_dev_verbs_get_wqe_ptr(qp, static_cast<uint16_t>(ticket));
            if (can_merge) {
                const uint32_t in_wqe = rank % vpw;
                const uint32_t wqe_rank = my_wqe * vpw;
                const uint32_t remaining = total - wqe_rank;
                const uint32_t group = remaining < vpw ? remaining : vpw;
                if (in_wqe == 0) {
                    prepareInlineHeader(qp, wqe, ticket, raddr, rkey, group * elem);
                }
                storeInlineValue(
                    reinterpret_cast<uintptr_t>(wqe) + inlineDataOffset + in_wqe * elem, value);
            } else {
                prepareInlineHeader(qp, wqe, ticket, raddr, rkey, elem);
                storeInlineValue(reinterpret_cast<uintptr_t>(wqe) + inlineDataOffset, value);
            }
        }
        __syncwarp();
        if (blue_flame && stage) {
            if (lane < 8) {
                auto *group_wqe = doca_gpu_dev_verbs_get_wqe_ptr(qp, static_cast<uint16_t>(base));
                reinterpret_cast<uint64_t *>(&staged)[lane] =
                    reinterpret_cast<uint64_t *>(group_wqe)[lane];
            }
            __syncwarp();
        }

        if (lane == 0) {
            doca_gpu_dev_verbs_fence_release<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU>();
            doca_gpu_dev_verbs_mark_wqes_ready<owned_qp_mode>(qp, base, base + num_wqes - 1);
            lane_ptr->active_ticket = base + num_wqes;
            ++lane_ptr->generation;
            if (blue_flame) {
                if (stage) {
                    doca_gpu_dev_verbs_submit_bf<owned_qp_mode, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU>(
                        qp, base + 1, &staged);
                } else {
                    doca_gpu_dev_verbs_submit_db<owned_qp_mode, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU>(
                        qp, base + 1);
                }
            } else if (!(flags & nixl::gpu::flags::defer)) {
                publishLocked(lane_ptr, qp);
            }
            storeStatus(status, lane_ptr, base + num_wqes - 1);
            unlockLane(lane_ptr, blue_flame || !(flags & nixl::gpu::flags::defer));
        }
        __syncwarp();
        return NIXL_IN_PROG;
    }

    template<exec_mode_t mode>
    __device__ inline nixl_status_t
    resolveBatchElem(const memViewElem &elem,
                     uint32_t role,
                     size_t bytes,
                     uint64_t count,
                     const GpunetioViewElem *elems,
                     uint64_t *cached_index,
                     uint64_t *cached_base,
                     uint64_t *cached_length,
                     uint32_t *cached_key,
                     uint64_t *address,
                     uint32_t *key) {
        if (elem.index >= count) {
            return NIXL_ERR_INVALID_PARAM;
        }
        if (elem.index != *cached_index) {
            const GpunetioViewElem el = elems[elem.index];
            const uint32_t expected_slot = role == gpunetio_device_view_role_local ?
                gpunetio_local_peer_slot :
                gpunetio_remote_peer_slot;
            if (!el.valid || el.peer_slot != expected_slot) {
                return NIXL_ERR_INVALID_PARAM;
            }
            *cached_index = elem.index;
            *cached_base = el.base;
            *cached_length = el.length;
            *cached_key = el.key;
        }
        if (!rangeIsValid(*cached_base, *cached_length, elem.offset, bytes, address)) {
            return NIXL_ERR_INVALID_PARAM;
        }
        *key = *cached_key;
        return NIXL_SUCCESS;
    }

    template<exec_mode_t mode>
    __device__ inline nixl_status_t
    resolveViews(const memViewElem &src,
                 const memViewElem &dst,
                 size_t bytes,
                 unsigned channel_id,
                 PutBatchState &batch,
                 uint64_t *laddr,
                 uint32_t *lkey,
                 uint64_t *raddr,
                 uint32_t *rkey,
                 GpunetioDeviceLane **lane_out) {
        const bool cache_hit = batch.local_view != nullptr &&
            batch.local_view == src.mvh && batch.remote_view == dst.mvh;
        if (!cache_hit) {
            const auto *lview = static_cast<const GpunetioDeviceView *>(nullptr);
            const auto *rview = static_cast<const GpunetioDeviceView *>(nullptr);
            nixl_status_t rc = unwrapView<mode>(src, gpunetio_device_view_role_local, &lview);
            if (rc != NIXL_SUCCESS) {
                return rc;
            }
            rc = unwrapView<mode>(dst, gpunetio_device_view_role_remote, &rview);
            if (rc != NIXL_SUCCESS) {
                return rc;
            }
            const GpunetioDeviceView lv = standardView(*lview);
            const GpunetioDeviceView rv = standardView(*rview);
            if (lv.context_cookie != rv.context_cookie || lv.execution_gpu != rv.execution_gpu ||
                lv.channels != rv.channels || channel_id >= rv.channel_count) {
                return NIXL_ERR_INVALID_PARAM;
            }
            batch.local_view = src.mvh;
            batch.remote_view = dst.mvh;
            batch.local_elems = lv.elems;
            batch.remote_elems = rv.elems;
            batch.local_count = lv.count;
            batch.remote_count = rv.count;
            batch.context_cookie = lv.context_cookie;
            batch.channel_count = rv.channel_count;
            batch.channels = rv.channels;
            batch.local_index = ~uint64_t{0};
            batch.remote_index = ~uint64_t{0};
        }
        if (channel_id >= batch.channel_count) {
            return NIXL_ERR_INVALID_PARAM;
        }
        nixl_status_t rc = resolveBatchElem<mode>(src,
                                                  gpunetio_device_view_role_local,
                                                  bytes,
                                                  batch.local_count,
                                                  static_cast<const GpunetioViewElem *>(
                                                      batch.local_elems),
                                                  &batch.local_index,
                                                  &batch.local_base,
                                                  &batch.local_length,
                                                  &batch.local_key,
                                                  laddr,
                                                  lkey);
        if (rc != NIXL_SUCCESS) {
            return rc;
        }
        rc = resolveBatchElem<mode>(dst,
                                    gpunetio_device_view_role_remote,
                                    bytes,
                                    batch.remote_count,
                                    static_cast<const GpunetioViewElem *>(batch.remote_elems),
                                    &batch.remote_index,
                                    &batch.remote_base,
                                    &batch.remote_length,
                                    &batch.remote_key,
                                    raddr,
                                    rkey);
        if (rc != NIXL_SUCCESS) {
            return rc;
        }
        *lane_out = static_cast<GpunetioDeviceLane *>(batch.channels) + channel_id;
        return NIXL_SUCCESS;
    }

    template<exec_mode_t mode>
    __device__ inline nixl_status_t
    putBatchImpl(const memViewElem &src,
                 const memViewElem &dst,
                 size_t bytes,
                 unsigned channel_id,
                 PutBatchState &batch,
                 uint64_t flags,
                 xferStatusH *status) {
        if (flags != 0 || !bytes || bytes > DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE ||
            batch.mode > put_batch_auto || (batch.mode == put_batch_auto && batch.threshold == 0)) {
            return NIXL_ERR_INVALID_PARAM;
        }
        nixl_status_t rc = checkStatus<mode>(status);
        if (rc != NIXL_SUCCESS) {
            return rc;
        }
        uint64_t laddr = 0;
        uint64_t raddr = 0;
        uint32_t lkey = 0;
        uint32_t rkey = 0;
        GpunetioDeviceLane *lane = nullptr;
        rc = resolveViews<mode>(src, dst, bytes, channel_id, batch, &laddr, &lkey, &raddr, &rkey, &lane);
        if (rc != NIXL_SUCCESS) {
            return rc;
        }
        if (batch.lane && batch.lane != lane) {
            return NIXL_ERR_INVALID_PARAM;
        }
        if (!batch.qp && lane->blue_flame) {
            return NIXL_ERR_NOT_SUPPORTED;
        }
        doca_gpu_dev_verbs_qp *qp = nullptr;
        uint32_t capacity = 0;
        if (!batch.lane_held) {
            rc = acquireLane(lane,
                             &qp,
                             &capacity,
                             static_cast<doca_gpu_dev_verbs_qp *>(batch.qp),
                             batch.capacity,
                             batch.phase_hint);
            if (rc != NIXL_SUCCESS) {
                return rc;
            }
            batch.qp = qp;
            batch.capacity = capacity;
        } else {
            qp = static_cast<doca_gpu_dev_verbs_qp *>(batch.qp);
            capacity = batch.capacity;
        }
        if (lane->generation == ~uint64_t{0} || lane->active_ticket == ~uint64_t{0}) {
            unlockLane(lane);
            batch.lane_held = 0;
            return NIXL_ERR_BACKEND;
        }
        if (lane->active_ticket - lane->next_retire + 1 > uint64_t(capacity) - 1) {
            const bool had_pending = batch.pending != 0;
            rc = makeRoomLocked(lane, qp, capacity, 1, &batch.doorbells);
            if (had_pending) {
                batch.pending = 0;
            }
            if (rc != NIXL_SUCCESS) {
                unlockLane(lane);
                batch.lane_held = 0;
                return rc;
            }
        }
        const uint64_t ticket = doca_gpu_dev_verbs_reserve_wq_slots<owned_qp_mode>(
            qp, 1, DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_SKIP_AVAILABILITY_CHECK);
        auto *wqe = doca_gpu_dev_verbs_get_wqe_ptr(qp, static_cast<uint16_t>(ticket));
        {
            auto *words = reinterpret_cast<uint64_t *>(wqe);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                words[i] = 0;
            }
        }
        doca_gpu_dev_verbs_wqe_prepare_write(qp,
                                             wqe,
                                             static_cast<uint16_t>(ticket),
                                             DOCA_GPUNETIO_MLX5_OPCODE_RDMA_WRITE,
                                             DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE,
                                             0,
                                             raddr,
                                             rkey,
                                             laddr,
                                             lkey,
                                             bytes);
        doca_gpu_dev_verbs_mark_wqes_ready<owned_qp_mode>(qp, ticket, ticket);
        lane->active_ticket = ticket + 1;
        ++lane->generation;
        bool tail_published = false;
        if (batch.mode == put_batch_immediate) {
            publishLocked(lane, qp);
            ++batch.doorbells;
            tail_published = true;
        } else {
            ++batch.pending;
            if (batch.mode == put_batch_auto && batch.pending >= batch.threshold) {
                publishLocked(lane, qp);
                ++batch.doorbells;
                batch.pending = 0;
                tail_published = true;
            }
        }
        if (!batch.lane) {
            batch.lane = lane;
        }
        const bool keep_held = batch.mode != put_batch_immediate && !tail_published;
        storeStatus(status, lane, ticket);
        if (keep_held) {
            batch.lane_held = 1;
            batch.phase_hint = gpunetio_lane_phase_scalar;
        } else {
            batch.lane_held = 0;
            unlockLane(lane, tail_published);
            batch.phase_hint = lane->failed ?
                gpunetio_lane_phase_failed :
                (lane->next_retire == lane->active_ticket ? gpunetio_lane_phase_idle :
                 (tail_published ? gpunetio_lane_phase_posted :
                                   gpunetio_lane_phase_posted_unpublished));
        }
        return NIXL_IN_PROG;
    }

    template<exec_mode_t mode>
    __device__ inline nixl_status_t
    flushBatchImpl(const memViewElem &remote, unsigned channel_id, PutBatchState &batch) {
        const auto *rview = static_cast<const GpunetioDeviceView *>(nullptr);
        nixl_status_t rc = unwrapView<mode>(remote, gpunetio_device_view_role_remote, &rview);
        if (rc != NIXL_SUCCESS) {
            return rc;
        }
        const GpunetioDeviceView rv = standardView(*rview);
        if (channel_id >= rv.channel_count) {
            return NIXL_ERR_INVALID_PARAM;
        }
        auto *lane = rv.channels + channel_id;
        if (lane->blue_flame) {
            return NIXL_ERR_NOT_SUPPORTED;
        }
        if (batch.lane && batch.lane != lane) {
            return NIXL_ERR_INVALID_PARAM;
        }
        doca_gpu_dev_verbs_qp *qp = nullptr;
        uint32_t capacity = 0;
        if (batch.lane_held) {
            qp = static_cast<doca_gpu_dev_verbs_qp *>(batch.qp);
            if (batch.pending) {
                publishLocked(lane, qp);
                ++batch.doorbells;
                batch.pending = 0;
            }
            batch.lane_held = 0;
            unlockLane(lane, true);
            return NIXL_SUCCESS;
        }
        rc = acquireLane(lane,
                         &qp,
                         &capacity,
                         static_cast<doca_gpu_dev_verbs_qp *>(batch.qp),
                         batch.capacity,
                         batch.phase_hint);
        if (rc != NIXL_SUCCESS) {
            return rc;
        }
        if (batch.pending) {
            publishLocked(lane, qp);
            ++batch.doorbells;
            batch.pending = 0;
        }
        unlockLane(lane, true);
        return NIXL_SUCCESS;
    }

} // namespace scalar_batch_detail

template<typename T, exec_mode_t mode>
__device__ nixl_status_t
putScalar(T value,
          const memViewElem &dst,
          uint32_t active_mask,
          unsigned channel_id,
          uint64_t flags,
          xferStatusH *xfer_status) {
    return scalar_batch_detail::putScalarImpl<T, mode>(
        value, dst, active_mask, channel_id, flags, xfer_status);
}

template<exec_mode_t mode>
__device__ nixl_status_t
putBatch(const memViewElem &src,
         const memViewElem &dst,
         size_t bytes,
         unsigned channel_id,
         PutBatchState &batch,
         uint64_t flags,
         xferStatusH *xfer_status) {
    return scalar_batch_detail::putBatchImpl<mode>(
        src, dst, bytes, channel_id, batch, flags, xfer_status);
}

template<exec_mode_t mode>
__device__ nixl_status_t
flushBatch(const memViewElem &remote, unsigned channel_id, PutBatchState &batch) {
    return scalar_batch_detail::flushBatchImpl<mode>(remote, channel_id, batch);
}

} // namespace nixl::gpu

#else

namespace nixl::gpu {

template<typename T, exec_mode_t mode>
__device__ nixl_status_t
putScalar(T, const memViewElem &, uint32_t, unsigned, uint64_t, xferStatusH *) {
    return NIXL_ERR_NOT_SUPPORTED;
}

template<exec_mode_t mode>
__device__ nixl_status_t
putBatch(const memViewElem &,
         const memViewElem &,
         size_t,
         unsigned,
         PutBatchState &,
         uint64_t,
         xferStatusH *) {
    return NIXL_ERR_NOT_SUPPORTED;
}

template<exec_mode_t mode>
__device__ nixl_status_t
flushBatch(const memViewElem &, unsigned, PutBatchState &) {
    return NIXL_ERR_NOT_SUPPORTED;
}

} // namespace nixl::gpu

#endif

#endif // NIXL_SRC_API_DEVICE_GPU_IMPL_GPUNETIO_DEVICE_GPUNETIO_SCALAR_BATCH_CUH
