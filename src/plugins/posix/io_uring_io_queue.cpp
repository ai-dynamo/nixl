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

#include "io_queue.h"
#include "io_uring_dmabuf.h"
#include "common/nixl_log.h"
#include <liburing.h>
#include <absl/strings/str_format.h>
#include <algorithm>
#include <cerrno>
#include <new>
#include <sys/syscall.h>
#include <unistd.h>

#define MAX_IO_SUBMIT_BATCH_SIZE 64
#define MAX_IO_CHECK_COMPLETED_BATCH_SIZE 64

// Size of the registered buffer table, i.e. how many (dma-buf, file) pairs can be mapped
// at a time. The table is sparse, a slot costs nothing until it is used.
#define DMABUF_TABLE_SIZE 1024

// The most that one I/O to a registered buffer asks of the kernel, which fails a larger one.
// The rest of a longer I/O follows as for a partial completion. Aligned for direct I/O.
#define MAX_FIXED_IO_SIZE (1UL << 30)

enum class nixlPosixIoUringCQEKind {
    IO,
    CANCEL,
};

struct nixlPosixIoUringCQEData {
    explicit nixlPosixIoUringCQEData(nixlPosixIoUringCQEKind kind) : kind_(kind) {}

    nixlPosixIoUringCQEKind kind_;
    void *ctx_ = nullptr;
};

struct nixlPosixIoUringIO : public nixlPosixIoUringCQEData {
    nixlPosixIoUringIO() : nixlPosixIoUringCQEData(nixlPosixIoUringCQEKind::IO) {}

    void *
    currentBuf() const {
        return reinterpret_cast<void *>(buf_ + completed_);
    }

    off_t
    currentOffset() const {
        return offset_ + static_cast<off_t>(completed_);
    }

    size_t
    remaining() const {
        return len_ - completed_;
    }

    // How much of what remains to submit next.
    size_t
    nextLen() const {
        return buf_index_ >= 0 ? std::min<size_t>(remaining(), MAX_FIXED_IO_SIZE) : remaining();
    }

    void
    advance(size_t completed) {
        NIXL_ASSERT(completed <= remaining());
        completed_ += completed;
    }

    int fd;
    uintptr_t buf_; // an address, or an offset into the registered buffer if buf_index_ >= 0
    int buf_index_ = -1;
    size_t len_;
    off_t offset_;
    size_t completed_ = 0;
    bool read_;
    nixlPosixIOQueueDoneCb clb_;
    bool in_flight_ = false; // owned by the ring, not yet reaped
    bool cancel_requested_ = false;
    bool cancel_pending_ = false; // cancellation is queued or its CQE is pending
};

struct nixlPosixIoUringCancel : public nixlPosixIoUringCQEData {
    nixlPosixIoUringCancel() : nixlPosixIoUringCQEData(nixlPosixIoUringCQEKind::CANCEL) {}

    nixlPosixIoUringIO *io_ = nullptr;
    nixlPosixIOQueueCancelDoneCb clb_;
};

class nixlPosixIOQueueUring : public nixlPosixIOQueueImpl<nixlPosixIoUringIO> {
public:
    nixlPosixIOQueueUring(uint32_t ios_pool_size, uint32_t kernel_queue_size);

    virtual nixl_status_t
    post(void) override;
    virtual nixl_status_t
    enqueue(int fd,
            void *buf,
            size_t len,
            off_t offset,
            bool read,
            nixlPosixIOQueueDoneCb clb,
            void *ctx) override;
    virtual nixl_status_t
    poll(void) override;
    virtual unsigned
    cancel(void *ctx, nixlPosixIOQueueCancelDoneCb clb) override;

    virtual bool
    supportsDmabuf(void) const override {
        return dmabuf_supported_;
    }

    virtual nixl_status_t
    registerDmabuf(int dmabuf_fd, int target_fd, uint32_t &buf_index) override;
    virtual void
    unregisterDmabuf(uint32_t buf_index) override;
    virtual nixl_status_t
    enqueueDmabuf(int fd,
                  uint32_t buf_index,
                  uint64_t buf_offset,
                  size_t len,
                  off_t offset,
                  bool read,
                  nixlPosixIOQueueDoneCb clb,
                  void *ctx) override;
    virtual ~nixlPosixIOQueueUring() override;

protected:
    nixl_status_t
    doCheckCompleted(void);

private:
    nixl_status_t
    driveSubmissions(void);
    nixl_status_t
    enqueueIO(int fd,
              uintptr_t buf,
              int buf_index,
              size_t len,
              off_t offset,
              bool read,
              nixlPosixIOQueueDoneCb clb,
              void *ctx);
    int
    registerBufferTable(void);
    int
    updateBufferSlot(uint32_t buf_index, const nixlIoUringRegbufDesc &desc);
    void
    releaseBufferSlot(uint32_t buf_index);
    void
    putBufferSlot(nixlPosixIoUringIO *io);
    void
    failQueuedIOs(void *ctx);
    void
    prepareSQEs(void);
    void
    releaseIOIfIdle(nixlPosixIoUringIO *io);
    void
    queueForSubmission(nixlPosixIoUringIO *io);
    void
    finishIO(nixlPosixIoUringIO *io, int res, bool error);
    void
    handleIOCompletion(nixlPosixIoUringIO *io, int res);
    void
    handleCancelCompletion(nixlPosixIoUringCancel *cancel);

    struct io_uring uring; // The io_uring instance for async I/O operations
    bool terminal_error_ = false;
    bool dmabuf_supported_ = false;
    bool buf_table_registered_ = false;
    std::vector<uint32_t> free_buf_slots_;

    // Per slot: the I/Os that have not completed, and whether it holds a dma-buf. RETIRED
    // is unregistered with such I/O left: the slot is released once that has completed.
    enum class bufSlotState { FREE, REGISTERED, RETIRED };

    struct bufSlot {
        uint32_t users = 0;
        bufSlotState state = bufSlotState::FREE;
    };

    std::vector<bufSlot> buf_slots_;
    std::list<nixlPosixIoUringIO *> cancels_to_submit_;
    std::vector<nixlPosixIoUringCancel> cancels_;
};

nixlPosixIOQueueUring::nixlPosixIOQueueUring(uint32_t ios_pool_size, uint32_t kernel_queue_size)
    : nixlPosixIOQueueImpl<nixlPosixIoUringIO>(ios_pool_size, kernel_queue_size),
      cancels_(ios_.size()) {
    for (size_t i = 0; i < ios_.size(); i++) {
        cancels_[i].io_ = &ios_[i];
    }

    io_uring_params params = {};
    int ret = io_uring_queue_init_params(kernel_queue_size_, &uring, &params);
    if (ret < 0) {
        throw std::runtime_error(
            absl::StrFormat("Failed to initialize io_uring instance: %s", nixl_strerror(-ret)));
    }
    dmabuf_supported_ = params.features & NIXL_IORING_FEAT_REGBUF_TYPES;
}

// Prepare pending cancellation SQEs before normal I/O SQEs, without submitting them.
void
nixlPosixIOQueueUring::prepareSQEs(void) {
    int num_sqes = 0;
    while (num_sqes < MAX_IO_SUBMIT_BATCH_SIZE) {
        if (cancels_to_submit_.empty() && ios_to_submit_.empty()) {
            break;
        }

        struct io_uring_sqe *sqe = io_uring_get_sqe(&uring);
        if (!sqe) {
            break;
        }

        if (!cancels_to_submit_.empty()) {
            nixlPosixIoUringIO *io = cancels_to_submit_.front();
            cancels_to_submit_.pop_front();
            size_t index = static_cast<size_t>(io - ios_.data());
            auto *io_data = static_cast<nixlPosixIoUringCQEData *>(io);
            io_uring_prep_cancel(sqe, io_data, 0);
            io_uring_sqe_set_data(sqe, static_cast<nixlPosixIoUringCQEData *>(&cancels_[index]));
            NIXL_ASSERT(io->cancel_pending_);
        } else {
            nixlPosixIoUringIO *io = ios_to_submit_.front();
            ios_to_submit_.pop_front();
            if (io->buf_index_ >= 0) {
                if (io->read_) {
                    io_uring_prep_read_fixed(sqe,
                                             io->fd,
                                             io->currentBuf(),
                                             io->nextLen(),
                                             io->currentOffset(),
                                             io->buf_index_);
                } else {
                    io_uring_prep_write_fixed(sqe,
                                              io->fd,
                                              io->currentBuf(),
                                              io->nextLen(),
                                              io->currentOffset(),
                                              io->buf_index_);
                }
            } else if (io->read_) {
                io_uring_prep_read(
                    sqe, io->fd, io->currentBuf(), io->remaining(), io->currentOffset());
            } else {
                io_uring_prep_write(
                    sqe, io->fd, io->currentBuf(), io->remaining(), io->currentOffset());
            }
            io_uring_sqe_set_data(sqe, static_cast<nixlPosixIoUringCQEData *>(io));
            io->in_flight_ = true;
        }
        num_sqes++;
    }
}

void
nixlPosixIOQueueUring::failQueuedIOs(void *ctx) {
    for (auto it = ios_to_submit_.begin(); it != ios_to_submit_.end();) {
        nixlPosixIoUringIO *io = *it;
        if (io->ctx_ != ctx) {
            ++it;
            continue;
        }
        if (io->clb_) {
            io->clb_(io->ctx_, 0, 1);
        }
        putBufferSlot(io);
        it = ios_to_submit_.erase(it);
        free_ios_.push_back(io);
    }
}

void
nixlPosixIOQueueUring::releaseIOIfIdle(nixlPosixIoUringIO *io) {
    if (!io->in_flight_ && !io->cancel_pending_) {
        free_ios_.push_back(io);
    }
}

void
nixlPosixIOQueueUring::queueForSubmission(nixlPosixIoUringIO *io) {
    io->in_flight_ = false;
    ios_to_submit_.push_back(io);
}

void
nixlPosixIOQueueUring::finishIO(nixlPosixIoUringIO *io, int res, bool error) {
    if (error) {
        NIXL_DEBUG << absl::StrFormat(
            "IO operation incomplete: result %d, %zu bytes remaining", res, io->remaining());
    }

    if (io->clb_) {
        io->clb_(io->ctx_, error ? 0 : static_cast<uint32_t>(io->len_), error);
    }

    putBufferSlot(io);
    io->in_flight_ = false;
    releaseIOIfIdle(io);
}

void
nixlPosixIOQueueUring::handleIOCompletion(nixlPosixIoUringIO *io, int res) {
    if (res < 0) {
        finishIO(io, res, true);
        return;
    }

    const size_t completed = static_cast<size_t>(res);

    if (completed == 0 && io->remaining() != 0) {
        finishIO(io, res, true);
        return;
    }

    io->advance(completed);

    if (io->remaining() == 0) {
        finishIO(io, res, false);
        return;
    }

    if (io->cancel_requested_) {
        finishIO(io, res, true);
        return;
    }

    NIXL_DEBUG << absl::StrFormat(
        "io_uring operation completed partially: %zu bytes completed, %zu remaining; "
        "resubmitting remainder",
        completed,
        io->remaining());
    queueForSubmission(io);
}

void
nixlPosixIOQueueUring::handleCancelCompletion(nixlPosixIoUringCancel *cancel) {
    nixlPosixIoUringIO *io = cancel->io_;
    NIXL_ASSERT(io && io->cancel_pending_);
    io->cancel_pending_ = false;

    if (cancel->clb_) {
        cancel->clb_(cancel->ctx_);
    }

    cancel->clb_ = nullptr;
    cancel->ctx_ = nullptr;
    releaseIOIfIdle(io);
}

nixl_status_t
nixlPosixIOQueueUring::post(void) {
    return driveSubmissions();
}

// Prepare I/O SQEs and submit every ring-ready SQE.
nixl_status_t
nixlPosixIOQueueUring::driveSubmissions(void) {
    if (terminal_error_) {
        return NIXL_IN_PROG;
    }

    prepareSQEs();

    int ret = io_uring_submit(&uring);
    if (ret >= 0 || ret == -EAGAIN || ret == -EBUSY || ret == -EINTR) {
        return NIXL_IN_PROG;
    }

    NIXL_ERROR << "io_uring_submit failed: " << nixl_strerror(-ret);
    terminal_error_ = true;
    return NIXL_IN_PROG;
}

inline nixl_status_t
nixlPosixIOQueueUring::doCheckCompleted(void) {
    struct io_uring_cqe *cqe;
    unsigned head;
    int count = 0;
    io_uring_for_each_cqe(&uring, head, cqe) {
        int res = cqe->res;
        auto *data = static_cast<nixlPosixIoUringCQEData *>(io_uring_cqe_get_data(cqe));
        NIXL_ASSERT(data);

        switch (data->kind_) {
        case nixlPosixIoUringCQEKind::IO:
            handleIOCompletion(static_cast<nixlPosixIoUringIO *>(data), res);
            break;
        case nixlPosixIoUringCQEKind::CANCEL:
            handleCancelCompletion(static_cast<nixlPosixIoUringCancel *>(data));
            break;
        }

        if (++count == MAX_IO_CHECK_COMPLETED_BATCH_SIZE) {
            break;
        }
    }

    // Mark all seen
    io_uring_cq_advance(&uring, count);

    if (free_ios_.size() == ios_pool_size_) {
        return NIXL_SUCCESS; // All ios and cancellation cleanup are done
    }

    return NIXL_IN_PROG; // Some ios or cancellation SQEs still need to drain
}

nixl_status_t
nixlPosixIOQueueUring::enqueue(int fd,
                               void *buf,
                               size_t len,
                               off_t offset,
                               bool read,
                               nixlPosixIOQueueDoneCb clb,
                               void *ctx) {
    NIXL_ASSERT(buf != nullptr);
    return enqueueIO(fd, reinterpret_cast<uintptr_t>(buf), -1, len, offset, read, clb, ctx);
}

nixl_status_t
nixlPosixIOQueueUring::enqueueDmabuf(int fd,
                                     uint32_t buf_index,
                                     uint64_t buf_offset,
                                     size_t len,
                                     off_t offset,
                                     bool read,
                                     nixlPosixIOQueueDoneCb clb,
                                     void *ctx) {
    if (buf_index >= buf_slots_.size() || buf_slots_[buf_index].state != bufSlotState::REGISTERED) {
        return NIXL_ERR_INVALID_PARAM;
    }
    return enqueueIO(fd,
                     static_cast<uintptr_t>(buf_offset),
                     static_cast<int>(buf_index),
                     len,
                     offset,
                     read,
                     clb,
                     ctx);
}

nixl_status_t
nixlPosixIOQueueUring::enqueueIO(int fd,
                                 uintptr_t buf,
                                 int buf_index,
                                 size_t len,
                                 off_t offset,
                                 bool read,
                                 nixlPosixIOQueueDoneCb clb,
                                 void *ctx) {
    if (free_ios_.empty()) {
        NIXL_ERROR << "No more free blocks available";
        return NIXL_ERR_NOT_ALLOWED;
    }

    nixlPosixIoUringIO *io = free_ios_.front();
    free_ios_.pop_front();
    io->fd = fd;
    io->buf_ = buf;
    io->buf_index_ = buf_index;
    io->len_ = len;
    io->offset_ = offset;
    io->completed_ = 0;
    io->read_ = read;
    io->clb_ = clb;
    io->ctx_ = ctx;
    io->in_flight_ = false;
    io->cancel_requested_ = false;
    io->cancel_pending_ = false;
    if (buf_index >= 0) {
        buf_slots_[buf_index].users++;
    }

    queueForSubmission(io);

    return NIXL_SUCCESS;
}

nixl_status_t
nixlPosixIOQueueUring::poll(void) {
    nixl_status_t completion_status = doCheckCompleted();
    if (completion_status == NIXL_SUCCESS) {
        return NIXL_SUCCESS;
    }
    if (terminal_error_) {
        return NIXL_ERR_BACKEND;
    }

    return driveSubmissions();
}

unsigned
nixlPosixIOQueueUring::cancel(void *ctx, nixlPosixIOQueueCancelDoneCb clb) {
    if (!ctx) {
        return 0;
    }

    failQueuedIOs(ctx);

    unsigned cancels_requested = 0;
    for (auto &io : ios_) {
        if (io.in_flight_ && io.ctx_ == ctx && !io.cancel_pending_) {
            size_t index = static_cast<size_t>(&io - ios_.data());
            io.cancel_requested_ = true;
            io.cancel_pending_ = true;
            cancels_[index].clb_ = clb;
            cancels_[index].ctx_ = ctx;
            cancels_to_submit_.push_back(&io);
            cancels_requested++;
        }
    }

    if (cancels_requested != 0) {
        // Best-effort cancellation blocks only its owning request until callbacks are invoked.
        driveSubmissions();
    }
    return cancels_requested;
}

int
nixlPosixIOQueueUring::registerBufferTable(void) {
    nixlIoUringRsrcRegister reg = {};
    reg.nr = DMABUF_TABLE_SIZE;
    reg.flags = NIXL_IORING_RSRC_REGISTER_SPARSE;

    // Before the table is registered, so that running out of memory leaves nothing behind.
    std::vector<uint32_t> free_slots;
    std::vector<bufSlot> slots;
    try {
        free_slots.reserve(DMABUF_TABLE_SIZE);
        slots.resize(DMABUF_TABLE_SIZE);
    }
    catch (const std::bad_alloc &) {
        return -ENOMEM;
    }
    for (uint32_t i = DMABUF_TABLE_SIZE; i > 0; i--) {
        free_slots.push_back(i - 1);
    }

    if (syscall(__NR_io_uring_register,
                uring.ring_fd,
                NIXL_IORING_REGISTER_BUFFERS2,
                &reg,
                sizeof(reg)) < 0) {
        return -errno;
    }

    free_buf_slots_ = std::move(free_slots);
    buf_slots_ = std::move(slots);
    buf_table_registered_ = true;
    return 0;
}

int
nixlPosixIOQueueUring::updateBufferSlot(uint32_t buf_index, const nixlIoUringRegbufDesc &desc) {
    nixlIoUringRsrcUpdate2 up = {};
    up.offset = buf_index;
    up.flags = NIXL_IORING_RSRC_UPDATE_EXTENDED;
    up.data = reinterpret_cast<uintptr_t>(&desc);
    up.nr = 1;

    long ret = syscall(__NR_io_uring_register,
                       uring.ring_fd,
                       NIXL_IORING_REGISTER_BUFFERS_UPDATE,
                       &up,
                       sizeof(up));
    if (ret < 0) {
        return -errno;
    }
    return ret == 1 ? 0 : -EINVAL;
}

nixl_status_t
nixlPosixIOQueueUring::registerDmabuf(int dmabuf_fd, int target_fd, uint32_t &buf_index) {
    if (!dmabuf_supported_) {
        return NIXL_ERR_NOT_SUPPORTED;
    }

    if (!buf_table_registered_) {
        int ret = registerBufferTable();
        if (ret < 0) {
            NIXL_ERROR << "Failed to register an io_uring buffer table: " << nixl_strerror(-ret);
            return NIXL_ERR_BACKEND;
        }
    }

    if (free_buf_slots_.empty()) {
        return NIXL_ERR_NOT_ALLOWED;
    }

    nixlIoUringRegbufDesc desc = {};
    desc.type = NIXL_IO_REGBUF_TYPE_DMABUF;
    desc.dmabuf_fd = dmabuf_fd;
    desc.target_fd = target_fd;

    const uint32_t slot = free_buf_slots_.back();
    int ret = updateBufferSlot(slot, desc);
    if (ret == -EOPNOTSUPP) {
        NIXL_ERROR << "The file does not support I/O to a dma-buf, or the dma-buf does not "
                      "support being mapped for it";
        return NIXL_ERR_NOT_SUPPORTED;
    }
    if (ret < 0) {
        NIXL_ERROR << "Failed to register a dma-buf with io_uring: " << nixl_strerror(-ret);
        return NIXL_ERR_BACKEND;
    }

    free_buf_slots_.pop_back();
    buf_slots_[slot].state = bufSlotState::REGISTERED;
    buf_index = slot;
    return NIXL_SUCCESS;
}

// I/O that has not completed, queued or resubmitted after a partial completion included, is
// to go to the buffer it was queued for. The slot is released, and can be reused, after it.
void
nixlPosixIOQueueUring::unregisterDmabuf(uint32_t buf_index) {
    // An index that is not registered is left alone: releasing it again would put it on the
    // free list twice, and two registrations would then share it.
    if (buf_index >= buf_slots_.size() || buf_slots_[buf_index].state != bufSlotState::REGISTERED) {
        return;
    }
    if (buf_slots_[buf_index].users != 0) {
        buf_slots_[buf_index].state = bufSlotState::RETIRED;
        return;
    }
    releaseBufferSlot(buf_index);
}

void
nixlPosixIOQueueUring::putBufferSlot(nixlPosixIoUringIO *io) {
    if (io->buf_index_ < 0) {
        return;
    }
    bufSlot &slot = buf_slots_[io->buf_index_];
    NIXL_ASSERT(slot.users != 0);
    if (--slot.users == 0 && slot.state == bufSlotState::RETIRED) {
        releaseBufferSlot(io->buf_index_);
    }
    io->buf_index_ = -1;
}

void
nixlPosixIOQueueUring::releaseBufferSlot(uint32_t buf_index) {
    buf_slots_[buf_index].state = bufSlotState::FREE;

    nixlIoUringRegbufDesc desc = {};
    desc.type = NIXL_IO_REGBUF_TYPE_EMPTY;

    int ret = updateBufferSlot(buf_index, desc);
    if (ret < 0) {
        NIXL_ERROR << "Failed to unregister a dma-buf from io_uring: " << nixl_strerror(-ret);
        return;
    }
    free_buf_slots_.push_back(buf_index);
}

nixlPosixIOQueueUring::~nixlPosixIOQueueUring() {
    io_uring_queue_exit(&uring);
}

std::unique_ptr<nixlPosixIOQueue>
nixlPosixIOQueueUringCreate(uint32_t ios_pool_size, uint32_t kernel_queue_size) {
    return std::make_unique<nixlPosixIOQueueUring>(ios_pool_size, kernel_queue_size);
}
