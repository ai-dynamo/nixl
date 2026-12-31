/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include "hf3fs_backend.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

// When non-zero, the next hf3fs_prep_io read clamps its result to this many
// bytes, simulating a partial completion.  Atomically reset to zero after use.
std::atomic<size_t> g_force_partial_bytes{0};

// Fake of the 3FS usrbio calls that the plugin uses, on top of ordinary files. Like 3FS, it reports
// the number of bytes transferred in cqe.result, which is short when a read reaches end of file.
namespace {
struct fakeRing {
    std::mutex lock;
    std::vector<hf3fs_cqe> prepared;
    std::deque<hf3fs_cqe> completed;
};

fakeRing *
getRing(const hf3fs_ior *ior) {
    return static_cast<fakeRing *>(ior->iorh);
}
} // namespace

extern "C" {
int
hf3fs_extract_mount_point(char *mount_point, int size, const char *path) {
    const int len = static_cast<int>(strlen(path)) + 1;
    if (len <= size) {
        memcpy(mount_point, path, len);
    }
    return len;
}

int
hf3fs_reg_fd(int, uint64_t) {
    return 0;
}

void
hf3fs_dereg_fd(int) {}

int
hf3fs_iovcreate(hf3fs_iov *iov, const char *, size_t size, size_t block_size, int) {
    *iov = {};
    iov->base = static_cast<uint8_t *>(calloc(1, size));
    iov->size = size;
    iov->block_size = block_size;
    return iov->base ? 0 : -ENOMEM;
}

int
hf3fs_iovwrap(hf3fs_iov *iov,
              void *base,
              const uint8_t[16],
              const char *,
              size_t size,
              size_t block_size,
              int) {
    *iov = {};
    iov->base = static_cast<uint8_t *>(base);
    iov->size = size;
    iov->block_size = block_size;
    return 0;
}

void
hf3fs_iovdestroy(hf3fs_iov *iov) {
    free(iov->base);
    iov->base = nullptr;
}

int
hf3fs_iorcreate(hf3fs_ior *ior, const char *, int, bool for_read, int, int) {
    *ior = {};
    ior->iorh = new fakeRing;
    ior->for_read = for_read;
    return 0;
}

void
hf3fs_iordestroy(hf3fs_ior *ior) {
    delete getRing(ior);
    ior->iorh = nullptr;
}

int
hf3fs_prep_io(const hf3fs_ior *ior,
              const hf3fs_iov *,
              bool read,
              void *ptr,
              int fd,
              size_t off,
              uint64_t len,
              const void *userdata) {
    ssize_t ret = read ? pread(fd, ptr, len, off) : pwrite(fd, ptr, len, off);
    // Simulate a partial completion when requested.
    size_t cap = g_force_partial_bytes.exchange(0);
    if (cap > 0 && read && ret > 0 && static_cast<size_t>(ret) > cap) {
        ret = static_cast<ssize_t>(cap);
    }
    hf3fs_cqe cqe = {};
    cqe.result = ret < 0 ? -errno : ret;
    cqe.userdata = userdata;

    fakeRing *ring = getRing(ior);
    const std::lock_guard<std::mutex> guard(ring->lock);
    ring->prepared.push_back(cqe);
    return static_cast<int>(ring->prepared.size()) - 1;
}

int
hf3fs_submit_ios(const hf3fs_ior *ior) {
    fakeRing *ring = getRing(ior);
    const std::lock_guard<std::mutex> guard(ring->lock);
    ring->completed.insert(ring->completed.end(), ring->prepared.begin(), ring->prepared.end());
    ring->prepared.clear();
    return 0;
}

int
hf3fs_wait_for_ios(const hf3fs_ior *ior, hf3fs_cqe *cqes, int cqec, int, const timespec *) {
    fakeRing *ring = getRing(ior);
    const std::lock_guard<std::mutex> guard(ring->lock);
    int count = 0;
    while (count < cqec && !ring->completed.empty()) {
        cqes[count++] = ring->completed.front();
        ring->completed.pop_front();
    }
    return count;
}
}

namespace gtest::hf3fs {

// Two pages: a page multiple for dram_zc registration on any page size.
const size_t io_size = static_cast<size_t>(sysconf(_SC_PAGESIZE)) * 2;
constexpr char file_byte = 0x11;
constexpr char stale_byte = 0x55;

// The parameter is the plugin's mem_config: "dram" copies, "dram_zc" is zero copy.
class hf3fsShortReadTest : public testing::TestWithParam<const char *> {
protected:
    void
    SetUp() override {
        std::string dir_template = testing::TempDir() + "hf3fs_XXXXXX";
        ASSERT_NE(mkdtemp(dir_template.data()), nullptr);
        dir_ = dir_template;
        std::filesystem::create_directories(dir_ / "3fs-virt/iovs");

        customParams_ = {{"mount_point", dir_.string()}, {"mem_config", GetParam()}};
        nixlBackendInitParams init_params;
        init_params.localAgent = "agent";
        init_params.type = "HF3FS";
        init_params.customParams = &customParams_;
        engine_ = std::make_unique<nixlHf3fsEngine>(&init_params);
        ASSERT_FALSE(engine_->getInitErr());

        // Zero copy needs page-aligned memory.
        ASSERT_EQ(posix_memalign(&buffer_, sysconf(_SC_PAGESIZE), io_size), 0);
        memset(buffer_, stale_byte, io_size);
    }

    void
    TearDown() override {
        engine_.reset();
        free(buffer_);
        std::filesystem::remove_all(dir_);
    }

    // Reads io_size bytes from a file that holds file_size bytes.
    nixl_status_t
    readFile(size_t file_size) {
        const std::string path = (dir_ / "data").string();
        const int fd = open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
        EXPECT_GE(fd, 0);
        const std::string content(file_size, file_byte);
        EXPECT_EQ(write(fd, content.data(), file_size), static_cast<ssize_t>(file_size));

        nixlBlobDesc mem_desc(reinterpret_cast<uintptr_t>(buffer_), io_size, 0);
        nixlBlobDesc file_desc(0, io_size, fd);
        nixlBackendMD *mem_md = nullptr;
        nixlBackendMD *file_md = nullptr;
        EXPECT_EQ(engine_->registerMem(mem_desc, DRAM_SEG, mem_md), NIXL_SUCCESS);
        EXPECT_EQ(engine_->registerMem(file_desc, FILE_SEG, file_md), NIXL_SUCCESS);

        nixl_meta_dlist_t local(DRAM_SEG);
        nixl_meta_dlist_t remote(FILE_SEG);
        local.addDesc(nixlMetaDesc(mem_desc.addr, io_size, 0, mem_md));
        remote.addDesc(nixlMetaDesc(0, io_size, fd, file_md));

        nixlBackendReqH *handle = nullptr;
        EXPECT_EQ(engine_->prepXfer(NIXL_READ, local, remote, "agent", handle, nullptr),
                  NIXL_SUCCESS);
        nixl_status_t status =
            engine_->postXfer(NIXL_READ, local, remote, "agent", handle, nullptr);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
            status = engine_->checkXfer(handle);
        }

        EXPECT_EQ(engine_->releaseReqH(handle), NIXL_SUCCESS);
        EXPECT_EQ(engine_->deregisterMem(file_md), NIXL_SUCCESS);
        EXPECT_EQ(engine_->deregisterMem(mem_md), NIXL_SUCCESS);
        close(fd);
        return status;
    }

    std::filesystem::path dir_;
    nixl_b_params_t customParams_;
    std::unique_ptr<nixlHf3fsEngine> engine_;
    void *buffer_ = nullptr;
};

TEST_P(hf3fsShortReadTest, FullReadSucceeds) {
    EXPECT_EQ(readFile(io_size), NIXL_SUCCESS);
    const char *data = static_cast<const char *>(buffer_);
    EXPECT_TRUE(std::all_of(data, data + io_size, [](char c) { return c == file_byte; }));
}

TEST_P(hf3fsShortReadTest, PartialReadRetries) {
    // The file has all the data, but the fake forces the first read to return
    // only half the bytes.  The retry reads the rest and succeeds.
    g_force_partial_bytes = io_size / 2;
    EXPECT_EQ(readFile(io_size), NIXL_SUCCESS);
    const char *data = static_cast<const char *>(buffer_);
    EXPECT_TRUE(std::all_of(data, data + io_size, [](char c) { return c == file_byte; }));
}

TEST_P(hf3fsShortReadTest, TruncatedFileFails) {
    // File is shorter than requested.  The first read returns partial data,
    // the retry gets zero bytes (EOF), triggering NIXL_ERR_BACKEND.
    EXPECT_EQ(readFile(io_size / 2), NIXL_ERR_BACKEND);
}

TEST_P(hf3fsShortReadTest, EmptyFileFails) {
    // Zero-progress completion: pread returns 0 immediately.
    EXPECT_EQ(readFile(0), NIXL_ERR_BACKEND);
}

INSTANTIATE_TEST_SUITE_P(memConfig, hf3fsShortReadTest, testing::Values("dram", "dram_zc"));

} // namespace gtest::hf3fs
