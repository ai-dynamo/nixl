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

#ifndef GPUNETIO_BACKEND_QP_H
#define GPUNETIO_BACKEND_QP_H

#include <atomic>
#include <cstring>
#include <iostream>
#include <mutex>
#include <sys/types.h>
#include <thread>
#include <vector>
#include <stdexcept>

#include <infiniband/verbs.h>
#include <infiniband/mlx5dv.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <doca_ctx.h>
#include <doca_dev.h>
#include <doca_error.h>
#include <doca_log.h>
#include <doca_uar.h>
#include <doca_umem.h>
#include <doca_verbs.h>
#include <doca_verbs_bridge.h>
#include <doca_rdma_bridge.h>
#include <doca_gpunetio.h>
#include <doca_gpunetio_verbs_def.h>

#include "common/nixl_log.h"

namespace nixl::doca::verbs {
class teardown_error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/**
 * GPU memory to free later. Freeing GPU memory waits for every kernel in the process, and a
 * GPUNETIO progress kernel runs until its engine is destroyed, so CQs and QPs hand their GPU memory
 * here when they close. The owner frees it when no kernel runs.
 */
class gpu_free_list {
public:
    /** Takes ptr; returns false, and leaves ptr to the caller, when it cannot. */
    bool
    defer(void *ptr) noexcept;

    /** Frees everything taken; returns false if a free failed. */
    bool
    release(doca_gpu *gpu_dev) noexcept;

private:
    std::mutex lock_;
    std::vector<void *> ptrs_;
};

class cq {
public:
    /** With a non-null free_list, close() hands the CQ's GPU memory to it instead of freeing it. */
    cq(doca_gpu *gpu_dev,
       doca_dev *dev,
       doca_verbs_context *verbs_context,
       doca_verbs_pd *verbs_pd,
       uint16_t ncqe,
       gpu_free_list *free_list);
    ~cq();

    bool
    close() noexcept;

    [[nodiscard]] doca_verbs_cq *
    get_cq() const {
        return cq_verbs;
    }

private:
    [[nodiscard]] doca_verbs_cq *
    createCq();

    bool
    destroyCq() noexcept;

    doca_gpu *gpu_dev;
    doca_dev *dev;
    doca_verbs_context *verbs_ctx;
    doca_verbs_pd *verbs_pd;
    doca_uar *external_uar = nullptr;
    uint16_t ncqe;
    gpu_free_list *free_list;

    doca_verbs_cq *cq_verbs = nullptr;
    void *cq_umem_gpu_ptr = nullptr;
    doca_umem *cq_umem = nullptr;
    void *cq_umem_dbr_gpu_ptr = nullptr;
    doca_umem *cq_umem_dbr = nullptr;
};

class qp {
public:
    /**
     * With a non-null free_list, the QP and its CQs hand their GPU memory to it instead of freeing
     * it, so a failed construction does not wait for running kernels.
     */
    qp(doca_gpu *gpu_dev,
       doca_dev *dev,
       doca_verbs_context *verbs_context,
       doca_verbs_pd *verbs_pd,
       uint16_t sq_nwqe,
       uint16_t rq_nwqe,
       doca_gpu_dev_verbs_nic_handler nic_handler,
       gpu_free_list *free_list);

    ~qp();

    /**
     * @brief Unexport the GPU QP and release its backing resources.
     * Unexporting frees GPU memory even with a free list, so it waits for running kernels.
     * @return true when teardown completed; false when resources must remain alive.
     */
    bool
    close() noexcept;

    [[nodiscard]] doca_verbs_qp *
    get_qp() const {
        return qp_verbs;
    }

    [[nodiscard]] doca_gpu_verbs_qp *
    get_qp_gpu() const {
        return qp_gverbs;
    }

    [[nodiscard]] doca_gpu_dev_verbs_qp *
    get_qp_gpu_dev() const {
        return qp_gdev_verbs;
    }

private:
    [[nodiscard]] doca_verbs_qp *
    createQp();

    bool
    destroyQp() noexcept;

    doca_gpu *gpu_dev;
    doca_dev *dev;
    doca_verbs_context *verbs_ctx;
    doca_verbs_pd *verbs_pd;
    uint16_t sq_nwqe;
    uint16_t rq_nwqe;
    doca_gpu_dev_verbs_nic_handler nic_handler;
    gpu_free_list *free_list;

    doca_verbs_qp *qp_verbs = nullptr;
    void *qp_umem_gpu_ptr = nullptr;
    doca_umem *qp_umem = nullptr;
    void *qp_umem_dbr_gpu_ptr = nullptr;
    doca_umem *qp_umem_dbr = nullptr;
    doca_uar *external_uar = nullptr;
    doca_gpu_verbs_qp *qp_gverbs = nullptr;
    doca_gpu_dev_verbs_qp *qp_gdev_verbs = nullptr;

    std::unique_ptr<nixl::doca::verbs::cq> cq_rq;
    std::unique_ptr<nixl::doca::verbs::cq> cq_sq;
};

class mr {
public:
    mr(doca_gpu *gpu_dev,
       void *addr,
       uint32_t elem_num,
       size_t elem_size,
       struct ibv_pd *pd,
       bool use_dmabuf);
    mr(void *addr, size_t tot_size, uint32_t rkey);
    ~mr();

    [[nodiscard]] struct ibv_mr *
    get_mr() const {
        return ibmr;
    }

    [[nodiscard]] uint32_t
    get_lkey() const {
        return lkey;
    }

    [[nodiscard]] uint32_t
    get_rkey() const {
        return rkey;
    }

    [[nodiscard]] size_t
    get_tot_size() const {
        return tot_size;
    }

    [[nodiscard]] void *
    get_addr() const {
        return addr;
    }

private:
    doca_gpu *gpu_dev;
    void *addr;
    uint32_t elem_num;
    size_t elem_size;
    size_t tot_size;
    struct ibv_pd *pd;
    struct ibv_mr *ibmr;
    uint32_t lkey;
    uint32_t rkey;
    bool remote;
    int dmabuf_fd = -1;
};

} // namespace nixl::doca::verbs

#endif
