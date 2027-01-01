/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef NIXL_SRC_API_DEVICE_GPU_IMPL_GPUNETIO_DEVICE_GPUNETIO_BATCH_CUH
#define NIXL_SRC_API_DEVICE_GPU_IMPL_GPUNETIO_DEVICE_GPUNETIO_BATCH_CUH

#include <gpu/nixl_device.cuh>

namespace nixl::gpu::gpunetio::experimental {

#if NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE
/**
 * Experimental split-phase state used inside application CUDA kernels.
 * One CTA owns a session at a time; the methods do not launch host-side kernels.
 * The caller synchronizes the CTA before publishing and before retiring a batch,
 * polls every ticket, and retires batches in FIFO order. A failed or abandoned
 * reserved batch must be failed, not published or reused. Views, registrations,
 * buffers and the session remain alive until all accepted work has retired.
 * For CUDA graph capture, retain the views, registrations and buffers until
 * every replay has completed and the graph can no longer be replayed. Graph
 * replay does not grant simultaneous ownership of a lane to multiple CTAs.
 */
class readSession {
public:
    readSession() = default;
    readSession(const readSession &) = delete;
    readSession &
    operator=(const readSession &) = delete;

    /** Bind prepared views from the same engine; a failed bind clears the prior binding. */
    __device__ nixl_status_t
    bind(nixlMemViewH local, nixlMemViewH remote) {
        using namespace impl::gpunetio;
        if (acquired_) {
            return NIXL_ERR_INVALID_PARAM;
        }
        local_ = nullptr;
        remote_ = nullptr;
        lane_ = nullptr;
        qp_ = nullptr;
        cq_ = nullptr;
        if (!local || !remote) {
            return NIXL_ERR_INVALID_PARAM;
        }
        const auto *lw = static_cast<const memViewWrapper *>(local);
        const auto *rw = static_cast<const memViewWrapper *>(remote);
        if (lw->execution_mode != exec_mode_t::GPUNETIO_DIRECT ||
            rw->execution_mode != exec_mode_t::GPUNETIO_DIRECT || !lw->backend_memview ||
            !rw->backend_memview) {
            return NIXL_ERR_NOT_SUPPORTED;
        }
        const auto *l = static_cast<const view_t *>(lw->backend_memview);
        const auto *r = static_cast<const view_t *>(rw->backend_memview);
        if (l->abiVersion != device_view_abi_version || r->abiVersion != device_view_abi_version ||
            l->role != device_view_role_local || r->role != device_view_role_remote ||
            !l->context || l->context != r->context || !l->context->lane || !l->contextCookie ||
            l->contextCookie != r->contextCookie || l->executionGpu != r->executionGpu ||
            !l->elems || !r->elems) {
            return NIXL_ERR_INVALID_PARAM;
        }
        local_ = l;
        remote_ = r;
        lane_ = l->context->lane;
        return NIXL_SUCCESS;
    }

    __device__ size_t
    sourceLength(size_t index) const {
        return remote_ && index < remote_->count && remote_->elems[index].valid ?
            remote_->elems[index].length :
            0;
    }

    __device__ size_t
    destinationLength(size_t index) const {
        return local_ && index < local_->count && local_->elems[index].valid ?
            local_->elems[index].length :
            0;
    }

    __device__ bool
    needsConsistency() const {
        return qp_ && impl::gpunetio::compat::needsDump(qp_);
    }

    __device__ uint32_t
    capacity() const {
        return capacity_;
    }

    __device__ uint32_t
    sendQueueCapacity() const {
        return qp_ ? qp_->sq_wqe_num : 0;
    }

    /** Claim an idle lane; a failure poisons the lane until engine teardown. */
    __device__ nixl_status_t
    acquire() {
        using namespace impl::gpunetio;
        if (!lane_ || acquired_) {
            return NIXL_ERR_INVALID_PARAM;
        }
        auto phase = deviceAtomic(lane_->phase);
        uint32_t old = lane_phase_idle;
        if (!phase.compare_exchange_strong(
                old, lane_phase_posting, cuda::memory_order_acq_rel, cuda::memory_order_acquire)) {
            return old == lane_phase_failed ? NIXL_ERR_BACKEND : NIXL_ERR_NOT_ALLOWED;
        }
        qp_ = lane_->qp;
        if (deviceAtomic(lane_->failed).load(cuda::memory_order_relaxed) || !qp_ ||
            !compat::usesGpuSmDoorbell(qp_)) {
            deviceAtomic(lane_->failed).store(1, cuda::memory_order_relaxed);
            phase.store(lane_phase_failed, cuda::memory_order_release);
            return NIXL_ERR_BACKEND;
        }
        if (compat::needsDump(qp_)) {
            phase.store(lane_phase_idle, cuda::memory_order_release);
            return NIXL_ERR_NOT_SUPPORTED;
        }
        cq_ = doca_gpu_dev_verbs_qp_get_cq_sq(qp_);
        if (!cq_ || qp_->sq_wqe_num < 2 || cq_->cqe_num < 2 ||
            deviceAtomic(lane_->generation).load(cuda::memory_order_relaxed) == ~uint64_t{0}) {
            phase.store(lane_phase_idle, cuda::memory_order_release);
            return NIXL_ERR_INVALID_PARAM;
        }
        capacity_ = qp_->sq_wqe_num < cq_->cqe_num ? qp_->sq_wqe_num : cq_->cqe_num;
        deviceAtomic(lane_->generation).fetch_add(1, cuda::memory_order_relaxed);
        outstanding_ = 0;
        reserved_ = false;
        acquired_ = true;
        fifoMode_ = false;
        fifoFailed_ = false;
        consistencyPending_ = false;
        dumpPending_ = false;
        return NIXL_SUCCESS;
    }

    /** Claim a lane for single-thread FIFO polling using the public DOCA API. */
    __device__ nixl_status_t
    acquireFifo() {
        const auto rc = acquire();
        if (rc == NIXL_SUCCESS) {
            fifoMode_ = true;
        }
        return rc;
    }

    /** Reserve at most capacity-1 entries. No concurrent reservation in this session.
     * In the public-only profile, a non-FIFO session cannot reserve READs.
     */
    __device__ nixl_status_t
    reserve(uint32_t count, uint64_t &first) {
        if (acquired_ &&
            impl::gpunetio::deviceAtomic(lane_->failed).load(cuda::memory_order_relaxed)) {
            return NIXL_ERR_BACKEND;
        }
#if NIXL_GPUNETIO_PUBLIC_FIFO_ONLY
        if (acquired_ && !fifoMode_) {
            return NIXL_ERR_NOT_SUPPORTED;
        }
#endif
        if (!acquired_ || reserved_ || dumpPending_ || !count || count >= capacity_ ||
            (needsConsistency() && outstanding_) || outstanding_ >= capacity_ - count) {
            return NIXL_ERR_INVALID_PARAM;
        }
        first = doca_gpu_dev_verbs_reserve_wq_slots<>(qp_, count);
        if (!outstanding_) {
            nextRetire_ = first;
            nextFifo_ = first;
        }
        outstanding_ += count;
        reserved_ = true;
        reservedFirst_ = first;
        reservedCount_ = count;
        return NIXL_SUCCESS;
    }

    /**
     * Prepare one read in a reserved slot. CTA threads may prepare distinct
     * tickets in parallel. The caller must prepare every reserved ticket exactly
     * once successfully and check every return value before publishing; this
     * session does not track which slots were initialized. If preparation cannot
     * be completed, synchronize the CTA and fail the session rather than publish
     * a partially prepared range.
     */
    __device__ nixl_status_t
    prepare(uint64_t ticket,
            size_t remote_index,
            size_t remote_offset,
            size_t local_index,
            size_t local_offset,
            size_t bytes) {
        using namespace impl::gpunetio;
        if (!acquired_ || !reserved_ || ticket - reservedFirst_ >= reservedCount_ ||
            remote_index >= remote_->count || local_index >= local_->count || !bytes ||
            bytes > DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE) {
            return NIXL_ERR_INVALID_PARAM;
        }
        const elem_t &r = remote_->elems[remote_index], &l = local_->elems[local_index];
        uint64_t ra, la;
        if (!r.valid || !l.valid || r.peerSlot != remote_peer_slot ||
            l.peerSlot != local_peer_slot ||
            !rangeIsValid(r.base, r.length, remote_offset, bytes, &ra) ||
            !rangeIsValid(l.base, l.length, local_offset, bytes, &la)) {
            return NIXL_ERR_INVALID_PARAM;
        }
        doca_gpu_dev_verbs_wqe_prepare_read(qp_,
                                            doca_gpu_dev_verbs_get_wqe_ptr(qp_, ticket),
                                            ticket,
                                            DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE,
                                            ra,
                                            r.key,
                                            la,
                                            l.key,
                                            bytes);
        return NIXL_SUCCESS;
    }

    /**
     * Publish only after every reserved ticket was prepared successfully and
     * all WQE builders have synchronized. Returns NIXL_IN_PROG when submitted.
     */
    __device__ nixl_status_t
    publish(uint64_t first, uint32_t count) {
        if (acquired_ &&
            impl::gpunetio::deviceAtomic(lane_->failed).load(cuda::memory_order_relaxed)) {
            return NIXL_ERR_BACKEND;
        }
        if (!acquired_ || !reserved_ || first != reservedFirst_ || count != reservedCount_) {
            return NIXL_ERR_INVALID_PARAM;
        }
        doca_gpu_dev_verbs_mark_wqes_ready<>(qp_, first, first + count - 1);
        doca_gpu_dev_verbs_submit<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                                  DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU,
                                  DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB>(qp_, first + count);
        reserved_ = false;
        reservedCount_ = 0;
        if (needsConsistency()) {
            consistencyPending_ = true;
        }
        return NIXL_IN_PROG;
    }

    /** Post a registered, disjoint scratch byte to make prior READ data visible. */
    __device__ nixl_status_t
    postConsistency(size_t local_index, size_t offset, uint64_t &ticket) {
        using namespace impl::gpunetio;
        if (!acquired_ || reserved_ || outstanding_ || dumpPending_ || !consistencyPending_ ||
            local_index >= local_->count) {
            return NIXL_ERR_INVALID_PARAM;
        }
        const elem_t &scratch = local_->elems[local_index];
        uint64_t address;
        if (!scratch.valid || scratch.peerSlot != local_peer_slot ||
            !rangeIsValid(scratch.base, scratch.length, offset, 1, &address)) {
            return NIXL_ERR_INVALID_PARAM;
        }
        ticket = doca_gpu_dev_verbs_reserve_wq_slots<>(qp_, 1);
        doca_gpu_dev_verbs_wqe_prepare_dump(qp_,
                                            doca_gpu_dev_verbs_get_wqe_ptr(qp_, ticket),
                                            ticket,
                                            DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE,
                                            address,
                                            scratch.key,
                                            1);
        doca_gpu_dev_verbs_mark_wqes_ready<>(qp_, ticket, ticket);
        doca_gpu_dev_verbs_submit<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU,
                                  DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU,
                                  DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB>(qp_, ticket + 1);
        dumpTicket_ = ticket;
        nextRetire_ = ticket;
        nextFifo_ = ticket;
        outstanding_ = 1;
        dumpPending_ = true;
        return NIXL_IN_PROG;
    }

    /**
     * Check one CQE without advancing the CQ; CTA threads may poll in parallel.
     * This experimental path uses a DOCA SDK internal helper and has no SDK
     * compatibility guarantee. The default public-only profile returns
     * NIXL_ERR_NOT_SUPPORTED; use acquireFifo() and pollFifo() instead.
     * Define the macro consistently in every CUDA translation unit using this API.
     * Success here does not by itself make the destination ready for consumption.
     * After all pollers synchronize, retire the successful FIFO range. If
     * needsConsistency() is true, retire all outstanding reads, then post,
     * poll and retire the consistency operation. Synchronize the CTA before
     * other threads consume the data.
     */
    __device__ nixl_status_t
    poll(uint64_t ticket) const {
#if NIXL_GPUNETIO_PUBLIC_FIFO_ONLY
        if (acquired_ && !fifoMode_) {
            return NIXL_ERR_NOT_SUPPORTED;
        }
#endif
        if (!acquired_ || fifoMode_ ||
            ticket - nextRetire_ >= outstanding_ - (reserved_ ? reservedCount_ : 0)) {
            return NIXL_ERR_INVALID_PARAM;
        }
#if defined(NIXL_GPUNETIO_PUBLIC_FIFO_ONLY) && NIXL_GPUNETIO_PUBLIC_FIFO_ONLY
        return NIXL_ERR_NOT_SUPPORTED;
#else
        const int rc = impl::gpunetio::compat::nixl_gpunetio_dev_priv_poll_one_cq_at<>(cq_, ticket);
        if (rc == 0) {
            return NIXL_SUCCESS;
        }
        if (rc == EBUSY) {
            return NIXL_IN_PROG;
        }
        impl::gpunetio::deviceAtomic(lane_->failed).store(1, cuda::memory_order_relaxed);
        return NIXL_ERR_BACKEND;
#endif
    }

    /**
     * Poll the next published ticket using the public SDK helper. One thread
     * owns this operation and must check every ticket in FIFO order. A later
     * ticket is rejected even if its CQE is already available. Checking only a
     * later completion can hide errors in earlier CQEs after the SDK advances
     * its consumer index. Success does not replace retire() or a required
     * consistency operation.
     */
    __device__ nixl_status_t
    pollFifo(uint64_t ticket) {
        if (!acquired_ || !fifoMode_) {
            return NIXL_ERR_INVALID_PARAM;
        }
        if (fifoFailed_) {
            return NIXL_ERR_BACKEND;
        }
        if (ticket != nextFifo_ ||
            ticket - nextRetire_ >= outstanding_ - (reserved_ ? reservedCount_ : 0)) {
            return NIXL_ERR_INVALID_PARAM;
        }
        const int rc = impl::gpunetio::compat::pollOne(qp_, ticket);
        if (rc == 0) {
            ++nextFifo_;
            return NIXL_SUCCESS;
        }
        if (rc == EBUSY) {
            return NIXL_IN_PROG;
        }
        fifoFailed_ = true;
        impl::gpunetio::deviceAtomic(lane_->failed).store(1, cuda::memory_order_relaxed);
        return NIXL_ERR_BACKEND;
    }

    /** Retire an entirely successful FIFO range after all pollers synchronize. */
    __device__ nixl_status_t
    retire(uint64_t first, uint32_t count) {
        if (acquired_ &&
            impl::gpunetio::deviceAtomic(lane_->failed).load(cuda::memory_order_relaxed)) {
            return NIXL_ERR_BACKEND;
        }
        if (!acquired_ || !count || first != nextRetire_ ||
            count > outstanding_ - (reserved_ ? reservedCount_ : 0) ||
            (fifoMode_ && count > nextFifo_ - nextRetire_)) {
            return NIXL_ERR_INVALID_PARAM;
        }
        doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
        doca_gpu_dev_verbs_atomic_max<uint64_t, DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
            &cq_->cqe_ci, first + count);
        nextRetire_ += count;
        outstanding_ -= count;
        if (dumpPending_ && first == dumpTicket_ && count == 1) {
            dumpPending_ = false;
            consistencyPending_ = false;
        }
        return NIXL_SUCCESS;
    }

    /** Finish only after all reads and any required consistency operation retire. */
    __device__ nixl_status_t
    finish() {
        using namespace impl::gpunetio;
        if (acquired_ && deviceAtomic(lane_->failed).load(cuda::memory_order_relaxed)) {
            return NIXL_ERR_BACKEND;
        }
        if (!acquired_ || reserved_ || outstanding_ || consistencyPending_ || dumpPending_) {
            return NIXL_ERR_NOT_ALLOWED;
        }
        const uint64_t tail =
            doca_gpu_dev_verbs_atomic_read<uint64_t, DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
                &qp_->sq_rsvd_index);
        deviceAtomic(lane_->nextRetire).store(tail, cuda::memory_order_release);
        lane_->activeTicket = tail;
        deviceAtomic(lane_->phase).store(lane_phase_idle, cuda::memory_order_release);
        acquired_ = false;
        return NIXL_SUCCESS;
    }

    /** Preserve the lane after any failure; release is not cancellation. */
    __device__ void
    fail() {
        using namespace impl::gpunetio;
        if (!acquired_) {
            return;
        }
        deviceAtomic(lane_->failed).store(1, cuda::memory_order_relaxed);
        deviceAtomic(lane_->phase).store(lane_phase_failed, cuda::memory_order_release);
        acquired_ = false;
    }

private:
    using view_t = impl::gpunetio::deviceView;
    using elem_t = impl::gpunetio::viewElem;
    using lane_t = impl::gpunetio::deviceLane;
    view_t const *local_ = nullptr;
    view_t const *remote_ = nullptr;
    lane_t *lane_ = nullptr;
    doca_gpu_dev_verbs_qp *qp_ = nullptr;
    doca_gpu_dev_verbs_cq *cq_ = nullptr;
    uint64_t nextRetire_ = 0;
    uint64_t nextFifo_ = 0;
    uint64_t reservedFirst_ = 0;
    uint64_t dumpTicket_ = 0;
    uint32_t capacity_ = 0;
    uint32_t outstanding_ = 0;
    uint32_t reservedCount_ = 0;
    bool acquired_ = false;
    bool fifoMode_ = false;
    bool fifoFailed_ = false;
    bool reserved_ = false;
    bool consistencyPending_ = false;
    bool dumpPending_ = false;
};
#else
class readSession {
public:
    readSession() = default;
    readSession(const readSession &) = delete;
    readSession &
    operator=(const readSession &) = delete;

    __device__ nixl_status_t
    bind(nixlMemViewH, nixlMemViewH) {
        return NIXL_ERR_NOT_SUPPORTED;
    }

    __device__ size_t
    sourceLength(size_t) const {
        return 0;
    }

    __device__ size_t
    destinationLength(size_t) const {
        return 0;
    }

    __device__ bool
    needsConsistency() const {
        return false;
    }

    __device__ uint32_t
    capacity() const {
        return 0;
    }

    __device__ uint32_t
    sendQueueCapacity() const {
        return 0;
    }

    __device__ nixl_status_t
    acquire() {
        return NIXL_ERR_NOT_SUPPORTED;
    }

    __device__ nixl_status_t
    acquireFifo() {
        return NIXL_ERR_NOT_SUPPORTED;
    }

    __device__ nixl_status_t
    reserve(uint32_t, uint64_t &) {
        return NIXL_ERR_NOT_SUPPORTED;
    }

    __device__ nixl_status_t
    prepare(uint64_t, size_t, size_t, size_t, size_t, size_t) {
        return NIXL_ERR_NOT_SUPPORTED;
    }

    __device__ nixl_status_t
    publish(uint64_t, uint32_t) {
        return NIXL_ERR_NOT_SUPPORTED;
    }

    __device__ nixl_status_t
    postConsistency(size_t, size_t, uint64_t &) {
        return NIXL_ERR_NOT_SUPPORTED;
    }

    __device__ nixl_status_t
    poll(uint64_t) const {
        return NIXL_ERR_NOT_SUPPORTED;
    }

    __device__ nixl_status_t
    pollFifo(uint64_t) {
        return NIXL_ERR_NOT_SUPPORTED;
    }

    __device__ nixl_status_t
    retire(uint64_t, uint32_t) {
        return NIXL_ERR_NOT_SUPPORTED;
    }

    __device__ nixl_status_t
    finish() {
        return NIXL_ERR_NOT_SUPPORTED;
    }

    __device__ void
    fail() {}
};
#endif
} // namespace nixl::gpu::gpunetio::experimental
#endif
