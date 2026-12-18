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

#include <unistd.h>

#include "verbs.h"
#include "gpunetio_backend_aux.h"

#define VERBS_TEST_MAX_RECEIVE_SEGS (1)
#define VERBS_TEST_DBR_SIZE (8)
#define ROUND_UP(unaligned_mapping_size, align_val) \
    ((unaligned_mapping_size) + (align_val) - 1) & (~((align_val) - 1))

static uint32_t
align_up_uint32(uint32_t value, uint32_t alignment) {
    uint64_t remainder = (value % alignment);
    if (remainder == 0) {
        return value;
    }
    return (uint32_t)(value + (alignment - remainder));
}

static size_t
get_page_size(void) {
    long ret = sysconf(_SC_PAGESIZE);
    if (ret == -1) {
        return 4096; // 4KB, default Linux page size
    }

    return (size_t)ret;
}

static uint32_t
calc_qp_external_umem_size(uint32_t rq_nwqes, uint32_t sq_bbs) {
    uint32_t rq_ring_size = 0;
    uint32_t sq_ring_size = 0;

    if (rq_nwqes != 0) {
        rq_ring_size = (uint32_t)(rq_nwqes * sizeof(struct mlx5_wqe_data_seg));
    }
    // SQ capacity is measured in 64-byte basic blocks, independently of sq_wr.
    if (sq_bbs != 0) {
        sq_ring_size = (uint32_t)(sq_bbs * sizeof(doca_gpu_dev_verbs_wqe));
    }

    return align_up_uint32(rq_ring_size + sq_ring_size, get_page_size());
}

static uint32_t
calc_cq_external_umem_size(uint32_t queue_size) {
    uint32_t cqe_buf_size = 0;

    if (queue_size != 0) {
        cqe_buf_size = (uint32_t)(queue_size * sizeof(struct mlx5_cqe64));
    }

    return align_up_uint32(cqe_buf_size + VERBS_TEST_DBR_SIZE, get_page_size());
}

static void
mlx5_init_cqes(struct mlx5_cqe64 *cqes, uint32_t nb_cqes) {
    for (uint32_t cqe_idx = 0; cqe_idx < nb_cqes; cqe_idx++) {
        cqes[cqe_idx].op_own =
            (MLX5_CQE_INVALID << DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT) | MLX5_CQE_OWNER_MASK;
    }
}

namespace {

class CqAttrGuard {
public:
    CqAttrGuard() = default;
    CqAttrGuard(const CqAttrGuard &) = delete;
    CqAttrGuard &
    operator=(const CqAttrGuard &) = delete;

    doca_verbs_cq_attr *value = nullptr;

    doca_error_t
    destroy() noexcept {
        auto *attr = value;
        value = nullptr;
        return attr == nullptr ? DOCA_SUCCESS : doca_verbs_cq_attr_destroy(attr);
    }

    ~CqAttrGuard() {
        if (destroy() != DOCA_SUCCESS) {
            NIXL_ERROR << "Failed to destroy doca verbs cq attributes";
        }
    }
};

class QpAttrGuard {
public:
    QpAttrGuard() = default;
    QpAttrGuard(const QpAttrGuard &) = delete;
    QpAttrGuard &
    operator=(const QpAttrGuard &) = delete;

    doca_verbs_qp_init_attr *value = nullptr;

    doca_error_t
    destroy() noexcept {
        auto *attr = value;
        value = nullptr;
        return attr == nullptr ? DOCA_SUCCESS : doca_verbs_qp_init_attr_destroy(attr);
    }

    ~QpAttrGuard() {
        if (destroy() != DOCA_SUCCESS) {
            NIXL_ERROR << "Failed to destroy doca verbs qp attributes";
        }
    }
};

} // namespace

namespace nixl::doca::verbs {

cq::cq(doca_gpu *gpu_dev_,
       doca_dev *dev_,
       doca_verbs_context *verbs_ctx_,
       doca_verbs_pd *verbs_pd_,
       uint16_t ncqe_)
    : gpu_dev(gpu_dev_),
      dev(dev_),
      verbs_ctx(verbs_ctx_),
      verbs_pd(verbs_pd_),
      ncqe(ncqe_) {
    cq_verbs = createCq();
}

cq::~cq() {
    close();
}

bool
cq::close() noexcept {
    return destroyCq();
}

doca_verbs_cq *
cq::createCq() {
    doca_error_t status = DOCA_SUCCESS;
    cudaError_t status_cuda = cudaSuccess;
    CqAttrGuard verbs_cq_attr;
    doca_verbs_cq *new_cq = nullptr;
    struct mlx5_cqe64 *cq_ring_haddr = nullptr;
    uint32_t external_umem_size = 0;
    external_uar = nullptr;
    const auto rollback = [this]() {
        if (!destroyCq()) {
            throw teardown_error("CQ construction rollback failed");
        }
    };

    status = doca_verbs_cq_attr_create(&verbs_cq_attr.value);
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to create doca verbs cq attributes");
    }

    status = doca_verbs_cq_attr_set_external_datapath_en(verbs_cq_attr.value, 1);
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to set doca verbs cq external datapath en");
    }

    external_umem_size = calc_cq_external_umem_size(ncqe);

    status = doca_gpu_mem_alloc(gpu_dev,
                                external_umem_size,
                                get_page_size(),
                                DOCA_GPU_MEM_TYPE_GPU,
                                (void **)&cq_umem_gpu_ptr,
                                nullptr);
    if (status != DOCA_SUCCESS) {
        rollback();
        throw std::runtime_error("Failed to alloc gpu memory for external umem cq");
    }

    cq_ring_haddr = (struct mlx5_cqe64 *)(calloc(external_umem_size, sizeof(uint8_t)));
    if (cq_ring_haddr == nullptr) {
        rollback();
        throw std::runtime_error(
            "Failed to allocate cq host ring buffer memory for initialization");
    }

    mlx5_init_cqes(cq_ring_haddr, ncqe);

    status_cuda =
        cudaMemcpy(cq_umem_gpu_ptr, (void *)(cq_ring_haddr), external_umem_size, cudaMemcpyDefault);
    if (status_cuda != cudaSuccess) {
        free(cq_ring_haddr);
        cq_ring_haddr = nullptr;
        rollback();
        throw std::runtime_error("Failed to cudaMempy gpu cq cq ring buffer");
    }

    free(cq_ring_haddr);
    cq_ring_haddr = nullptr;

    status = doca_umem_gpu_create(gpu_dev,
                                  dev,
                                  cq_umem_gpu_ptr,
                                  external_umem_size,
                                  DOCA_ACCESS_FLAG_LOCAL_READ_WRITE | DOCA_ACCESS_FLAG_RDMA_WRITE |
                                      DOCA_ACCESS_FLAG_RDMA_READ | DOCA_ACCESS_FLAG_RDMA_ATOMIC,
                                  &cq_umem);
    if (status != DOCA_SUCCESS) {
        rollback();
        throw std::runtime_error("Failed to create gpu umem");
    }

    status = doca_verbs_cq_attr_set_external_umem(verbs_cq_attr.value, cq_umem, 0);
    if (status != DOCA_SUCCESS) {
        rollback();
        throw std::runtime_error("Failed to set doca verbs cq external umem");
    }

    status = doca_verbs_cq_attr_set_cq_size(verbs_cq_attr.value, ncqe);
    if (status != DOCA_SUCCESS) {
        rollback();
        throw std::runtime_error("Failed to set doca verbs cq size");
    }

    status = doca_verbs_cq_attr_set_cq_overrun(verbs_cq_attr.value, 1);
    if (status != DOCA_SUCCESS) {
        rollback();
        throw std::runtime_error("Failed to set doca verbs cq size");
    }

    status = doca_uar_create(dev, DOCA_UAR_ALLOCATION_TYPE_NONCACHE_DEDICATED, &external_uar);
    if (status != DOCA_SUCCESS) {
        rollback();
        throw std::runtime_error("Failed to doca_uar_create NC DEDICATED");
    }

    status = doca_verbs_cq_attr_set_external_uar(verbs_cq_attr.value, external_uar);
    if (status != DOCA_SUCCESS) {
        rollback();
        throw std::runtime_error("Failed to set doca verbs cq external uar");
    }

    status = doca_verbs_cq_create(verbs_ctx, verbs_cq_attr.value, &new_cq);
    if (status != DOCA_SUCCESS) {
        rollback();
        throw std::runtime_error("Failed to create doca verbs cq");
    }
    cq_verbs = new_cq;

    status = verbs_cq_attr.destroy();
    if (status != DOCA_SUCCESS) {
        rollback();
        throw std::runtime_error("Failed to destroy doca verbs cq attributes");
    }
    return new_cq;
}

bool
cq::destroyCq() noexcept {
    doca_error_t status;

    if (cq_verbs != nullptr) {
        status = doca_verbs_cq_destroy(cq_verbs);
        if (status != DOCA_SUCCESS) {
            NIXL_ERROR << "Failed to destroy doca verbs CQ";
            return false;
        }
        cq_verbs = nullptr;
    }

    if (external_uar != nullptr) {
        status = doca_uar_destroy(external_uar);
        if (status != DOCA_SUCCESS) {
            NIXL_ERROR << "Failed to destroy gpu external_uar";
            return false;
        }
        external_uar = nullptr;
    }

    if (cq_umem != nullptr) {
        status = doca_umem_destroy(cq_umem);
        if (status != DOCA_SUCCESS) {
            NIXL_ERROR << "Failed to destroy gpu cq_umem";
            return false;
        }
        cq_umem = nullptr;
    }

    if (cq_umem_gpu_ptr != nullptr) {
        status = doca_gpu_mem_free(gpu_dev, cq_umem_gpu_ptr);
        if (status != DOCA_SUCCESS) {
            NIXL_ERROR << "Failed to destroy gpu memory of cq_umem_gpu_ptr";
            return false;
        }
        cq_umem_gpu_ptr = nullptr;
    }

    if (cq_umem_dbr != nullptr) {
        status = doca_umem_destroy(cq_umem_dbr);
        if (status != DOCA_SUCCESS) {
            NIXL_ERROR << "Failed to destroy gpu cq_umem_dbr";
            return false;
        }
        cq_umem_dbr = nullptr;
    }

    if (cq_umem_dbr_gpu_ptr != nullptr) {
        status = doca_gpu_mem_free(gpu_dev, cq_umem_dbr_gpu_ptr);
        if (status != DOCA_SUCCESS) {
            NIXL_ERROR << "Failed to destroy gpu cq_umem_dbr_gpu_ptr";
            return false;
        }
        cq_umem_dbr_gpu_ptr = nullptr;
    }
    return true;
}

qp::qp(doca_gpu *gpu_dev_,
       doca_dev *dev_,
       doca_verbs_context *verbs_ctx_,
       doca_verbs_pd *verbs_pd_,
       uint16_t sq_nwqe_,
       uint16_t rq_nwqe_,
       doca_gpu_dev_verbs_nic_handler nic_handler_,
       uint32_t send_max_sges_)
    : gpu_dev(gpu_dev_),
      dev(dev_),
      verbs_ctx(verbs_ctx_),
      verbs_pd(verbs_pd_),
      sq_nwqe(sq_nwqe_),
      rq_nwqe(rq_nwqe_),
      send_max_sges(send_max_sges_),
      nic_handler(nic_handler_) {
    doca_error_t status;

    try {
        cq_rq = std::make_unique<nixl::doca::verbs::cq>(gpu_dev, dev, verbs_ctx, verbs_pd, rq_nwqe);
        cq_sq = std::make_unique<nixl::doca::verbs::cq>(gpu_dev, dev, verbs_ctx, verbs_pd, sq_nwqe);
        qp_verbs = createQp();

        status = doca_gpu_verbs_export_qp(gpu_dev,
                                          dev,
                                          qp_verbs,
                                          nic_handler,
                                          qp_umem_gpu_ptr,
                                          cq_sq->get_cq(),
                                          cq_rq->get_cq(),
                                          &qp_gverbs);
        if (status != DOCA_SUCCESS) {
            throw std::runtime_error("Failed to create GPU verbs QP");
        }

        status = doca_gpu_verbs_get_qp_dev(qp_gverbs, &qp_gdev_verbs);
        if (status != DOCA_SUCCESS) {
            throw std::runtime_error("Failed to create GPU verbs QP");
        }
    }
    catch (const teardown_error &) {
        cq_rq.release();
        cq_sq.release();
        throw;
    }
    catch (...) {
        if (qp_gverbs != nullptr) {
            const doca_error_t unexport_status = doca_gpu_verbs_unexport_qp(gpu_dev, qp_gverbs);
            if (unexport_status != DOCA_SUCCESS) {
                NIXL_ERROR << "Failed to unexport DOCA GPU verbs QP during rollback; retaining "
                              "dependent resources";
                cq_rq.release();
                cq_sq.release();
                throw teardown_error("QP construction rollback unexport failed");
            }
            qp_gverbs = nullptr;
            qp_gdev_verbs = nullptr;
        }
        if (!destroyQp() || (cq_rq && !cq_rq->close()) || (cq_sq && !cq_sq->close())) {
            cq_rq.release();
            cq_sq.release();
            throw teardown_error("QP construction rollback failed");
        }
        throw;
    }
}

qp::~qp() {
    if (!close()) {
        // Keep CQ dependencies alive when DOCA still owns the exported QP.
        cq_rq.release();
        cq_sq.release();
    }
}

bool
qp::close() noexcept {
    if (qp_gverbs != nullptr) {
        const doca_error_t status = doca_gpu_verbs_unexport_qp(gpu_dev, qp_gverbs);
        if (status != DOCA_SUCCESS) {
            NIXL_ERROR << "Failed to unexport DOCA GPU verbs QP";
            return false;
        }
        qp_gverbs = nullptr;
        qp_gdev_verbs = nullptr;
    }

    if (!destroyQp()) {
        return false;
    }
    if ((cq_rq && !cq_rq->close()) || (cq_sq && !cq_sq->close())) {
        return false;
    }
    cq_rq.reset();
    cq_sq.reset();
    return true;
}

doca_verbs_qp *
qp::createQp() {
    doca_error_t status = DOCA_SUCCESS;
    QpAttrGuard verbs_qp_init_attr;
    doca_verbs_qp *new_qp = nullptr;
    uint32_t external_umem_size = 0;
    size_t dbr_umem_align_sz = ROUND_UP(VERBS_TEST_DBR_SIZE, get_page_size());

    status = doca_verbs_qp_init_attr_create(&verbs_qp_init_attr.value);
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to create doca verbs qp attributes");
    }

    status = doca_verbs_qp_init_attr_set_external_datapath_en(verbs_qp_init_attr.value, 1);
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to set doca verbs external datapath en");
    }

    status = doca_uar_create(dev, DOCA_UAR_ALLOCATION_TYPE_NONCACHE_DEDICATED, &external_uar);
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to doca_uar_create NC DEDICATED");
    }

    status = doca_verbs_qp_init_attr_set_external_uar(verbs_qp_init_attr.value, external_uar);
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to set external_uar");
    }

    external_umem_size = calc_qp_external_umem_size(rq_nwqe, sq_nwqe);

    status = doca_gpu_mem_alloc(gpu_dev,
                                external_umem_size,
                                get_page_size(),
                                DOCA_GPU_MEM_TYPE_GPU,
                                (void **)&qp_umem_gpu_ptr,
                                nullptr);
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to alloc gpu memory for external umem qp");
    }

    status = doca_umem_gpu_create(gpu_dev,
                                  dev,
                                  qp_umem_gpu_ptr,
                                  external_umem_size,
                                  DOCA_ACCESS_FLAG_LOCAL_READ_WRITE | DOCA_ACCESS_FLAG_RDMA_WRITE |
                                      DOCA_ACCESS_FLAG_RDMA_READ | DOCA_ACCESS_FLAG_RDMA_ATOMIC,
                                  &qp_umem);
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to create gpu umem");
    }

    status = doca_verbs_qp_init_attr_set_external_umem(verbs_qp_init_attr.value, qp_umem, 0);
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to set doca verbs qp external umem");
    }

    status = doca_gpu_mem_alloc(gpu_dev,
                                dbr_umem_align_sz,
                                get_page_size(),
                                DOCA_GPU_MEM_TYPE_GPU,
                                (void **)&qp_umem_dbr_gpu_ptr,
                                nullptr);
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to alloc gpu memory for external umem qp");
    }

    status = doca_umem_gpu_create(gpu_dev,
                                  dev,
                                  qp_umem_dbr_gpu_ptr,
                                  dbr_umem_align_sz,
                                  DOCA_ACCESS_FLAG_LOCAL_READ_WRITE | DOCA_ACCESS_FLAG_RDMA_WRITE |
                                      DOCA_ACCESS_FLAG_RDMA_READ | DOCA_ACCESS_FLAG_RDMA_ATOMIC,
                                  &qp_umem_dbr);
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to create gpu umem");
    }

    status =
        doca_verbs_qp_init_attr_set_external_dbr_umem(verbs_qp_init_attr.value, qp_umem_dbr, 0);
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to set doca verbs qp external dbr umem");
    }

    status = doca_verbs_qp_init_attr_set_pd(verbs_qp_init_attr.value, verbs_pd);
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to set doca verbs PD");
    }

    // DOCA rounds the complete SQ byte size to a power of two. Keep the
    // existing BB budget, including when a maximum-size WQE occupies three BBs.
    const uint32_t wqe_bbs = nixl::gpunetio::sendWqeBbs(send_max_sges);
    const uint32_t sq_wr = nixl::gpunetio::sendWrCapacity(sq_nwqe, send_max_sges);
    if (send_max_sges == 0 || sq_wr == 0) {
        throw std::runtime_error("Invalid QP SGE or SQ basic-block budget");
    }
    status = doca_verbs_qp_init_attr_set_sq_wr(verbs_qp_init_attr.value, sq_wr);
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to set SQ size");
    }

    status = doca_verbs_qp_init_attr_set_rq_wr(verbs_qp_init_attr.value, rq_nwqe);
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to set RQ size");
    }

    status = doca_verbs_qp_init_attr_set_qp_type(verbs_qp_init_attr.value, DOCA_VERBS_QP_TYPE_RC);
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to set QP type");
    }

    status = doca_verbs_qp_init_attr_set_send_cq(verbs_qp_init_attr.value, cq_sq->get_cq());
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to set doca verbs CQ");
    }

    status = doca_verbs_qp_init_attr_set_send_max_sges(verbs_qp_init_attr.value,
                                                       send_max_sges);
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to set send_max_sges");
    }

    status = doca_verbs_qp_init_attr_set_receive_max_sges(verbs_qp_init_attr.value,
                                                          VERBS_TEST_MAX_RECEIVE_SEGS);
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to set receive_max_sges");
    }

    status = doca_verbs_qp_init_attr_set_receive_cq(verbs_qp_init_attr.value, cq_rq->get_cq());
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to set doca verbs CQ");
    }

    status = doca_verbs_qp_create(verbs_ctx, verbs_qp_init_attr.value, &new_qp);
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error(std::string("Failed to create doca verbs QP with send_max_sges=") +
                                 std::to_string(send_max_sges) + ": " +
                                 doca_error_get_descr(status));
    }
    // Publish ownership before any validation can throw, so rollback destroys the QP
    // before freeing its external UMEM and CQs.
    qp_verbs = new_qp;
    doca_verbs_qp_attr *actual = nullptr;
    status = doca_verbs_qp_attr_create(&actual);
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to create QP query attributes");
    }
    int attr_mask = 0;
    status = doca_verbs_qp_query(qp_verbs, actual, verbs_qp_init_attr.value, &attr_mask);
    const doca_error_t attr_destroy_status = doca_verbs_qp_attr_destroy(actual);
    if (status != DOCA_SUCCESS || attr_destroy_status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to query created QP capabilities");
    }
    void *sq_buf = nullptr, *rq_buf = nullptr;
    uint32_t sq_bbs = 0, rq_entries = 0, rq_stride = 0;
    // DOCA 3.6.1007 declares get_wq as void. Validate its initialized outputs;
    // this check covers queue capacities and backing bytes. GPU external-UMEM
    // address interpretation remains with the GPUNETIO exporter.
    doca_verbs_qp_get_wq(qp_verbs, &sq_buf, &sq_bbs, &rq_buf, &rq_entries, &rq_stride);
    const uint64_t queue_bytes = uint64_t(sq_bbs) * sizeof(doca_gpu_dev_verbs_wqe) +
                                 uint64_t(rq_entries) * rq_stride;
    const uint32_t actual_sges =
        doca_verbs_qp_init_attr_get_send_max_sges(verbs_qp_init_attr.value);
    const uint32_t actual_sq_wr = doca_verbs_qp_init_attr_get_sq_wr(verbs_qp_init_attr.value);
    if (actual_sges < send_max_sges || actual_sq_wr != sq_wr ||
        sq_bbs != sq_nwqe ||
        uint64_t(DOCA_XFER_REQ_SIZE - 1) * wqe_bbs + 2 > sq_bbs ||
        queue_bytes > external_umem_size) {
        throw std::runtime_error("Created QP exceeds the external SQ/CQ or UMEM budget");
    }

    status = verbs_qp_init_attr.destroy();
    if (status != DOCA_SUCCESS) {
        throw std::runtime_error("Failed to destroy doca verbs QP attributes");
    }
    NIXL_INFO << "GPUNETIO QP capacity requested_sges=" << send_max_sges
              << " actual_sges=" << actual_sges << " requested_sq_wr=" << sq_wr
              << " actual_sq_wr=" << actual_sq_wr << " sq_bbs=" << sq_bbs
              << " umem_bytes=" << external_umem_size;
    return qp_verbs;
}

bool
qp::destroyQp() noexcept {
    doca_error_t status;

    if (qp_verbs != nullptr) {
        status = doca_verbs_qp_destroy(qp_verbs);
        if (status != DOCA_SUCCESS) {
            NIXL_ERROR << "Failed to destroy doca verbs QP";
            return false;
        }
        qp_verbs = nullptr;
    }

    if (external_uar != nullptr) {
        status = doca_uar_destroy(external_uar);
        if (status != DOCA_SUCCESS) {
            NIXL_ERROR << "Failed to destroy gpu external_uar";
            return false;
        }
        external_uar = nullptr;
    }

    if (qp_umem != nullptr) {
        status = doca_umem_destroy(qp_umem);
        if (status != DOCA_SUCCESS) {
            NIXL_ERROR << "Failed to destroy gpu qp umem";
            return false;
        }
        qp_umem = nullptr;
    }

    if (qp_umem_gpu_ptr != nullptr) {
        status = doca_gpu_mem_free(gpu_dev, qp_umem_gpu_ptr);
        if (status != DOCA_SUCCESS) {
            NIXL_ERROR << "Failed to destroy gpu memory of qp ring buffer";
            return false;
        }
        qp_umem_gpu_ptr = nullptr;
    }

    if (qp_umem_dbr != nullptr) {
        status = doca_umem_destroy(qp_umem_dbr);
        if (status != DOCA_SUCCESS) {
            NIXL_ERROR << "Failed to destroy gpu qp umem dbr";
            return false;
        }
        qp_umem_dbr = nullptr;
    }

    if (qp_umem_dbr_gpu_ptr != nullptr) {
        status = doca_gpu_mem_free(gpu_dev, qp_umem_dbr_gpu_ptr);
        if (status != DOCA_SUCCESS) {
            NIXL_ERROR << "Failed to destroy gpu memory of qp dbr";
            return false;
        }
        qp_umem_dbr_gpu_ptr = nullptr;
    }
    return true;
}

mr::mr(doca_gpu *gpu_dev_,
       void *addr_,
       uint32_t elem_num_,
       size_t elem_size_,
       struct ibv_pd *pd_,
       bool use_dmabuf)
    : gpu_dev(gpu_dev_),
      addr(addr_),
      elem_num(elem_num_),
      elem_size(elem_size_),
      pd(pd_) {
    if ((use_dmabuf && gpu_dev == nullptr) || addr == nullptr || elem_num == 0 || elem_size == 0 ||
        pd == nullptr) {
        throw std::invalid_argument("Invalid mr input values");
    }

    doca_error_t status;
    static size_t host_page_size = sysconf(_SC_PAGESIZE);

    gpu_dev = gpu_dev_;
    dmabuf_fd = -1;
    addr = addr_;
    elem_num = elem_num_;
    elem_size = elem_size_;
    pd = pd_;
    tot_size = elem_num * elem_size;
    remote = false;
    ibmr = nullptr;

    /* Try to map GPU memory with dmabuf (host memory can't be exported as GPU dmabuf).
     * The dmabuf range must be aligned to host page size, so export the enclosing
     * page-aligned range and register the requested region at an offset into it.
     */
    if (use_dmabuf) {
        uintptr_t start = reinterpret_cast<uintptr_t>(addr);
        uintptr_t aligned_start = start & ~(host_page_size - 1);
        uintptr_t aligned_end = (start + tot_size + host_page_size - 1) & ~(host_page_size - 1);
        status = doca_gpu_dmabuf_fd(gpu_dev,
                                    reinterpret_cast<void *>(aligned_start),
                                    aligned_end - aligned_start,
                                    &dmabuf_fd);
        if (status == DOCA_SUCCESS) {
            ibmr = ibv_reg_dmabuf_mr(pd,
                                     start - aligned_start,
                                     tot_size,
                                     (uint64_t)addr,
                                     dmabuf_fd,
                                     IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                                         IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC);
            if (ibmr == nullptr) {
                close(dmabuf_fd);
                dmabuf_fd = -1;
            }
        }
    }

    /* Possible failure due to:
     * - GPU not supporting dmabuf mapping
     * - page-aligned range not fully backed by the GPU allocation
     * - linux kernel doesn't have the dmabuf capability
     * Fallback mechanism using legacy mode with nvidia-peermem module and ibv_reg_mr.
     */
    if (ibmr == nullptr) {
        ibmr = ibv_reg_mr(pd,
                          addr,
                          tot_size,
                          IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                              IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC);
        if (ibmr == nullptr) {
            throw std::invalid_argument("Failed to create mr");
        }
    }

    lkey = htobe32(ibmr->lkey);
    rkey = htobe32(ibmr->rkey);
}

mr::mr(void *addr_, size_t tot_size_, uint32_t rkey_)
    : addr(addr_),
      tot_size(tot_size_),
      rkey(rkey_) {
    remote = true;
    ibmr = nullptr;
}

mr::~mr() {
    if (ibmr != nullptr) {
        int ret = ibv_dereg_mr(ibmr);
        if (ret != 0) {
            NIXL_ERROR << "ibv_dereg_mr failed with error " << ret;
        }
    }
    if (dmabuf_fd >= 0) {
        close(dmabuf_fd);
    }
}

} // namespace nixl::doca::verbs
