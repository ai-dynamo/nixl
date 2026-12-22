/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include "codec_options.h"
#include "operations_peer_fixture.h"
#include "storage_header.h"
#include "../../src/core/storage_runtime.h"

#include <endian.h>
#include <unistd.h>

#ifdef HAVE_POSIX_OPERATIONS_TEST
#include <spawn.h>
#include <sys/wait.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace std::chrono_literals;
using namespace nixlOperations;
using namespace nixlOperations::test;

void
expectStorageBytes(const nixl_xfer_entry_event_t &event, size_t index, size_t bytes) {
    EXPECT_EQ(event.index, index);
    EXPECT_EQ(event.status, NIXL_SUCCESS);
    const auto *size = std::get_if<xferEntryEventDataCompression>(&event.data);
    ASSERT_NE(size, nullptr);
    EXPECT_EQ(size->compressedSize, bytes);
}

struct recordedStorageTransfer {
    nixl_xfer_op_t op;
    uintptr_t localAddress;
    uintptr_t remoteAddress;
    size_t bytes;
    std::optional<nixl_blob_t> notif;
    bool released = false;
    std::vector<std::pair<nixlBasicDesc, nixlBasicDesc>> otherPairs;
    nixl_mem_t localMemory = DRAM_SEG;
    nixl_mem_t remoteMemory = DRAM_SEG;
};

struct mockStorageRequest : nixlBackendReqH {
    std::optional<size_t> transfer;
};

struct mockStorageTransport {
    mockStorageTransport() {
        using testing::_;
        ON_CALL(engine, getSupportedMems())
            .WillByDefault(testing::Return(nixl_mem_list_t{DRAM_SEG, VRAM_SEG, FILE_SEG}));
        ON_CALL(engine, registerMem(_, _, _)).WillByDefault([this](const auto &, auto, auto *&out) {
            out = &registration;
            return NIXL_SUCCESS;
        });
        ON_CALL(engine, getPublicData(_, _)).WillByDefault([](const auto *, auto &description) {
            description = "mock storage";
            return NIXL_SUCCESS;
        });
        ON_CALL(engine, loadLocalMD(_, _)).WillByDefault([](auto *in, auto *&out) {
            out = in;
            return NIXL_SUCCESS;
        });
        ON_CALL(engine, loadRemoteMD(_, _, _, _))
            .WillByDefault([this](const auto &, auto, const auto &, auto *&out) {
                out = &registration;
                return NIXL_SUCCESS;
            });
        ON_CALL(engine, prepXfer(_, _, _, _, _, _))
            .WillByDefault(
                [this](auto, const auto &local, const auto &, const auto &, auto *&handle, auto) {
                    if (local.descCount() > 1 &&
                        (refuseBatches ||
                         (refusePayloadGroups && local[0].len == storage_file_alignment))) {
                        return NIXL_ERR_NOT_FOUND;
                    }
                    handle = new mockStorageRequest;
                    return NIXL_SUCCESS;
                });
        ON_CALL(engine, postXfer(_, _, _, _, _, _))
            .WillByDefault([this](auto op,
                                  const auto &local,
                                  const auto &remote,
                                  const auto &,
                                  auto *&handle,
                                  const auto *opts) {
                if (local.isEmpty() || local.descCount() != remote.descCount()) {
                    return NIXL_ERR_MISMATCH;
                }
                for (int i = 0; i < local.descCount(); ++i) {
                    if (local[i].len != remote[i].len) {
                        return NIXL_ERR_MISMATCH;
                    }
                }
                auto &request = *static_cast<mockStorageRequest *>(handle);
                EXPECT_FALSE(request.transfer);
                request.transfer = transfers.size();
                const std::optional<nixl_blob_t> notif =
                    opts && opts->hasNotif ? std::optional{opts->notifMsg} : std::nullopt;
                transfers.push_back({op,
                                     local[0].addr,
                                     remote[0].addr,
                                     remote[0].len,
                                     notif,
                                     false,
                                     {},
                                     local.getType(),
                                     remote.getType()});
                auto &transfer = transfers.back();
                for (int i = 1; i < local.descCount(); ++i) {
                    transfer.otherPairs.emplace_back(local[i], remote[i]);
                }
                return complete(transfer);
            });
        ON_CALL(engine, checkXfer(_)).WillByDefault([this](auto *handle) {
            const auto &request = *static_cast<mockStorageRequest *>(handle);
            return complete(transfers[*request.transfer]);
        });
        ON_CALL(engine, releaseReqH(_)).WillByDefault([this](auto *handle) {
            const std::unique_ptr<mockStorageRequest> request(
                static_cast<mockStorageRequest *>(handle));
            if (request->transfer) {
                auto &transfer = transfers[*request->transfer];
                EXPECT_FALSE(transfer.released);
                transfer.released = true;
            }
            return NIXL_SUCCESS;
        });
        ON_CALL(engine, genNotif(_, _)).WillByDefault([this](const auto &, const auto &message) {
            notifications.push_back(message);
            return NIXL_SUCCESS;
        });
    }

    nixl_status_t
    complete(const recordedStorageTransfer &transfer) {
        const auto status_for = [this](uintptr_t address) {
            const auto status = blocked.find(address);
            return status == blocked.end() ? NIXL_SUCCESS : status->second;
        };
        if (const auto status = status_for(transfer.remoteAddress); status != NIXL_SUCCESS) {
            return status;
        }
        for (const auto &[local, remote] : transfer.otherPairs) {
            if (const auto status = status_for(remote.addr); status != NIXL_SUCCESS) {
                return status;
            }
        }
        const bool write = transfer.op == NIXL_WRITE;
        const bool gpu = transfer.localMemory == VRAM_SEG || transfer.remoteMemory == VRAM_SEG;
        const auto copy = [write, gpu](uintptr_t local, uintptr_t remote, size_t bytes) {
            const auto *from = reinterpret_cast<const void *>(write ? local : remote);
            auto *to = reinterpret_cast<void *>(write ? remote : local);
            if (gpu) {
                return cudaMemcpy(to, from, bytes, cudaMemcpyDefault) == cudaSuccess;
            }
            std::memcpy(to, from, bytes);
            return true;
        };
        if (!copy(transfer.localAddress, transfer.remoteAddress, transfer.bytes)) {
            return NIXL_ERR_BACKEND;
        }
        for (const auto &[local, remote] : transfer.otherPairs) {
            if (!copy(local.addr, remote.addr, local.len)) {
                return NIXL_ERR_BACKEND;
            }
        }
        if (transfer.notif) {
            notifications.push_back(*transfer.notif);
        }
        return NIXL_SUCCESS;
    }

    testing::NiceMock<mocks::GMockBackendEngine> engine;
    nixlBackendMD registration{true};
    std::vector<recordedStorageTransfer> transfers;
    std::map<uintptr_t, nixl_status_t> blocked;
    bool refuseBatches = false;
    bool refusePayloadGroups = false;
    std::vector<nixl_blob_t> notifications;
};

void
makeEncodedObject(std::span<uint8_t> object, size_t chunk_bytes, std::span<const uint8_t> values) {
    storageHeader header;
    header.version = htole16(storage_header_version);
    header.headerBytes = htole16(storage_header_bytes);
    header.plainBytes = htole64(values.size() * chunk_bytes);
    std::ranges::copy(std::string_view("MOCK_CODEC"), header.codec.begin());
    for (size_t i = 0; i < values.size(); ++i) {
        header.chunks[i] = {htole32(static_cast<uint32_t>(chunk_bytes)), htole32(2)};
        const auto offset = storage_header_bytes + i * storage_payload_alignment;
        object[offset] = 0xff;
        object[offset + 1] = values[i];
    }
    std::memcpy(object.data(), &header, sizeof(header));
}

class operationsStorageTest : public operationsPeerTest {
protected:
    mockStorageTransport senderTransport_, targetTransport_;
    nixlBackendH *senderAlternate_ = nullptr, *targetAlternate_ = nullptr;

    void
    SetUp() override {
        operationsPeerTest::SetUp();
        sender_.operationsCapture = true;
    }

    ~operationsStorageTest() override {
        // Tear down the agents while their recording backends still exist.
        resetPeers();
    }

    void
    createStoragePeers(bool real_codec = false) {
        // Exercise contiguous UCX I/O for the storage headers and payloads.
        env_.addVar("NIXL_PLUGIN_UCX_SGL_ENABLE", "0");
        ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, real_codec));
        ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, real_codec, false));
    }

    void
    createMockStoragePeers(bool real_codec = false) {
        sender_.useUcx = false;
        target_.useUcx = false;
        ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, real_codec, false));
        ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, false, false));
        const auto type = gtest::GetMockBackendName();
        nixl_b_params_t sender_params, target_params;
        senderTransport_.engine.SetToParams(sender_params);
        targetTransport_.engine.SetToParams(target_params);
        ASSERT_EQ(sender_.agent->createBackend(type, sender_params, senderAlternate_),
                  NIXL_SUCCESS);
        ASSERT_EQ(target_.agent->createBackend(type, target_params, targetAlternate_),
                  NIXL_SUCCESS);
        // The recording transport handles storage I/O and has no callback path.
        const gtest::LogIgnoreGuard no_callback(
            "registered a notification callback, but no loaded backend supports it");
        ASSERT_NO_FATAL_FAILURE(attachPeer(sender_, real_codec));
    }

    template<typename Condition>
    bool
    progressStorageUntil(nixlOperationsXferReqH *request, Condition condition) {
        return waitUntil([&] {
            sender_.operations->getXferStatus(request);
            return condition();
        });
    }

    nixl_operations_opt_args_t
    storageOptions(nixl_xfer_op_t op) const {
        nixl_operations_opt_args_t args;
        const nixl::ops::backendSpecificCfg codec{sender_.codec, {}};
        if (op == NIXL_WRITE) {
            args.ops = {
                nixl::ops::opElement(nixl::ops::compression::op_compress_lossless_t{}, codec),
                nixl::ops::op_xfer_t{}};
        } else {
            args.ops = {
                nixl::ops::op_xfer_t{},
                nixl::ops::opElement(nixl::ops::compression::op_decompress_lossless_t{}, codec)};
        }
        return args;
    }

    nixl_status_t
    awaitStorage(nixlOperationsXferReqH *request) {
        auto status = NIXL_IN_PROG;
        waitUntil([&] {
            status = sender_.operations->getXferStatus(request);
            return status != NIXL_IN_PROG;
        });
        return status;
    }

    void
    makeStorage(nixl_xfer_op_t op,
                const nixl_xfer_dlist_t &local,
                const nixl_xfer_dlist_t &stored,
                nixlOperationsXferReqH *&request,
                bool prepared = false,
                nixl_xfer_track_flags_t track_flags = 0) {
        auto args = storageOptions(op);
        args.trackFlags = track_flags;
        if (!prepared) {
            ASSERT_EQ(
                sender_.operations->createXferReq(op, local, stored, target_name, request, &args),
                NIXL_SUCCESS);
            return;
        }
        nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
        ASSERT_EQ(sender_.operations->prepXferDlist(local, local_list), NIXL_SUCCESS);
        ASSERT_EQ(sender_.operations->prepXferDlist(target_name, stored, remote_list),
                  NIXL_SUCCESS);
        std::vector<int> indices;
        for (int i = 0; i < local.descCount(); ++i) {
            indices.push_back(i);
        }
        const auto status = sender_.operations->makeXferReq(
            op, local_list, indices, remote_list, indices, request, &args);
        EXPECT_EQ(sender_.operations->releasedDlistH(remote_list), NIXL_SUCCESS);
        EXPECT_EQ(sender_.operations->releasedDlistH(local_list), NIXL_SUCCESS);
        ASSERT_EQ(status, NIXL_SUCCESS);
    }

    void
    checkMixedPayloadAndSkippedGap(bool fail_encode_poll);

    void
    checkAllRawTelemetry(bool capture);

#ifdef HAVE_POSIX_OPERATIONS_TEST
    void
    transferPosixStoredObject(nixl_xfer_op_t op, const char *path);
#endif

#ifdef HAVE_NVCOMP_OPERATIONS_TEST
    void
    checkNvcompRoundTrip(nixl_mem_t memory);
#endif

    void
    completeStorage(nixlOperationsXferReqH *request,
                    size_t bytes,
                    const std::optional<nixl_blob_t> &notif = std::nullopt,
                    bool check_size_event = false) {
        const auto before_post = std::chrono::steady_clock::now();
        ASSERT_EQ(sender_.operations->postXferReq(request, notif), NIXL_IN_PROG);
        const auto after_post = std::chrono::steady_clock::now();
        ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
        const auto completed = std::chrono::steady_clock::now();
        nixl_xfer_telem_t telemetry{};
        ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
        EXPECT_EQ(telemetry.totalBytes, bytes);
        EXPECT_GE(telemetry.startTime, before_post);
        EXPECT_LE(telemetry.startTime, after_post);
        EXPECT_GE(telemetry.postDuration, chrono_period_us_t::zero());
        EXPECT_LE(telemetry.postDuration,
                  std::chrono::duration_cast<chrono_period_us_t>(after_post - telemetry.startTime));
        EXPECT_GE(telemetry.xferDuration, telemetry.postDuration);
        EXPECT_LE(telemetry.xferDuration,
                  std::chrono::duration_cast<chrono_period_us_t>(completed - telemetry.startTime));
        if (check_size_event) {
            nixl_xfer_entry_events_t events;
            ASSERT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
            ASSERT_EQ(events.size(), 1u);
            ASSERT_NO_FATAL_FAILURE(expectStorageBytes(events.front(), 0, bytes));
            EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
            EXPECT_EQ(events.size(), 1u);
        }
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    }
};

TEST_F(operationsStorageTest, FencesDeviceStagingCopyBeforeReuse) {
    constexpr size_t bytes = storage_file_alignment;
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    const std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)>
        owned_stream(stream, cudaStreamDestroy);
    int device = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    void *src = nullptr, *dst = nullptr;
    ASSERT_EQ(cudaMalloc(&src, bytes), cudaSuccess);
    const std::unique_ptr<void, decltype(&cudaFree)> source(src, cudaFree);
    ASSERT_EQ(cudaMalloc(&dst, bytes), cudaSuccess);
    const std::unique_ptr<void, decltype(&cudaFree)> destination(dst, cudaFree);
    ASSERT_EQ(cudaMemsetAsync(src, 0x5d, bytes, stream), cudaSuccess);

    copyRequest copy;

    struct streamGate {
        explicit streamGate(cudaStream_t stream) : stream(stream) {}

        ~streamGate() {
            release();
            cudaStreamSynchronize(stream);
        }

        void
        release() {
            open.store(true);
            open.notify_one();
        }

        cudaStream_t stream;
        std::atomic<bool> open{false};
    } gate(stream);

    ASSERT_EQ(cudaLaunchHostFunc(
                  stream,
                  [](void *flag) { static_cast<std::atomic<bool> *>(flag)->wait(false); },
                  &gate.open),
              cudaSuccess);
    const nixlBasicDesc from{
        reinterpret_cast<uintptr_t>(src), bytes, static_cast<uint64_t>(device)};
    const nixlBasicDesc to{reinterpret_cast<uintptr_t>(dst), bytes, static_cast<uint64_t>(device)};
    ASSERT_EQ(copy.start(VRAM_SEG, from, to, stream), NIXL_IN_PROG);
    EXPECT_EQ(copy.poll(), NIXL_IN_PROG);
    gate.release();
    nixl_status_t status = NIXL_IN_PROG;
    ASSERT_TRUE(waitUntil([&] {
        status = copy.poll();
        return status != NIXL_IN_PROG;
    }));
    ASSERT_EQ(status, NIXL_SUCCESS);
    std::array<uint8_t, bytes> data{};
    ASSERT_EQ(cudaMemcpy(data.data(), dst, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::ranges::all_of(data, [](uint8_t byte) { return byte == 0x5d; }));
}

#ifdef HAVE_NVCOMP_OPERATIONS_TEST
TEST_F(operationsStorageTest, ReadsGpuFileGroupIntoDestinationsBeforeDecode) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers(true));
    constexpr size_t count = 2;
    constexpr size_t bytes = 1 << 20;
    constexpr size_t extent = aligned_storage_header_bytes + bytes;
    constexpr size_t guard_bytes = 256;
    int device = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    void *gpu = nullptr;
    ASSERT_EQ(cudaMalloc(&gpu, count * bytes + guard_bytes), cudaSuccess);
    const std::unique_ptr<void, decltype(&cudaFree)> buffer(gpu, cudaFree);
    const auto base = reinterpret_cast<uintptr_t>(gpu);
    std::vector<uint8_t> file(count * extent, 0x6a);
    const auto address = reinterpret_cast<uintptr_t>(file.data());
    ASSERT_NO_FATAL_FAILURE(registerBuffer(
        sender_, {base, count * bytes + guard_bytes, static_cast<uint64_t>(device)}, VRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {address, file.size(), 0}, FILE_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(VRAM_SEG), stored(FILE_SEG);
    for (size_t i = 0; i < count; ++i) {
        const auto offset = i * bytes;
        ASSERT_EQ(cudaMemset(static_cast<uint8_t *>(gpu) + offset, 0x31 + i, bytes), cudaSuccess);
        local.addDesc({base + offset, bytes, static_cast<uint64_t>(device)});
        stored.addDesc({address + i * extent, extent, 0});
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, local, stored, request));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        storageHeader header;
        std::memcpy(&header, file.data() + i * extent, sizeof(header));
        EXPECT_EQ(le16toh(header.version), storage_header_version);
        EXPECT_EQ(le16toh(header.headerBytes), aligned_storage_header_bytes);
        const auto encoded = le32toh(header.chunks[0].wireBytesAndRaw);
        ASSERT_GT(encoded, 0u);
        ASSERT_LT(encoded, bytes);
        total += aligned_storage_header_bytes +
            (encoded + storage_file_alignment - 1) / storage_file_alignment *
                storage_file_alignment;
    }
    auto &mock = senderTransport_;
    mock.transfers.clear();
    ASSERT_EQ(cudaMemset(gpu, 0x6a, count * bytes + guard_bytes), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, local, stored, request, true));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, total));
    ASSERT_EQ(mock.transfers.size(), 2u);
    const auto &payload = mock.transfers.back();
    EXPECT_EQ(payload.localMemory, VRAM_SEG);
    EXPECT_EQ(payload.localAddress, base);
    ASSERT_EQ(payload.otherPairs.size(), 1u);
    EXPECT_EQ(payload.otherPairs.front().first.addr, base + bytes);
    EXPECT_TRUE(payload.released);

    std::vector<uint8_t> actual(count * bytes + guard_bytes);
    ASSERT_EQ(cudaMemcpy(actual.data(), gpu, actual.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    for (size_t i = 0; i < count; ++i) {
        EXPECT_TRUE(std::ranges::all_of(std::span(actual).subspan(i * bytes, bytes),
                                        [i](auto byte) { return byte == 0x31 + i; }));
    }
    EXPECT_TRUE(std::ranges::all_of(std::span(actual).last(guard_bytes),
                                    [](auto byte) { return byte == 0x6a; }));
}
#endif

class operationsFileHeaderTest : public operationsStorageTest {
protected:
    size_t extent = aligned_storage_header_bytes + 2 * storage_file_alignment + block_bytes;

    ~operationsFileHeaderTest() override {
        senderTransport_.blocked.clear();
        resetPeers();
    }

    void
    makeFile(size_t count, bool mixed_first = false, bool independent_files = false) {
        ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
        file_.resize(count * extent, 0xa5);
        const auto bytes = count * block_bytes + (mixed_first ? block_bytes : 0);
        largeSource_.reset(std::aligned_alloc(block_bytes, bytes));
        ASSERT_NE(largeSource_, nullptr);
        auto *plain = static_cast<uint8_t *>(largeSource_.get());
        std::fill_n(plain, bytes, 0x6a);
        const auto plain_addr = reinterpret_cast<uintptr_t>(plain);
        ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, {plain_addr, bytes, 0}, DRAM_SEG));
        if (!independent_files) {
            const nixlBasicDesc file_extent{headerAddress(0), file_.size(), 0};
            ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, file_extent, FILE_SEG));
        }
        size_t plain_offset = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto value = static_cast<uint8_t>(0x20 + i);
            const bool mixed = mixed_first && i == 0;
            const bool raw = mixed || i % 2 != 0;
            const auto plain_bytes = mixed ? 2 * block_bytes : block_bytes;
            auto object = std::span(file_).subspan(i * extent, extent);
            storageHeader header;
            header.version = htole16(storage_header_version);
            header.headerBytes = htole16(aligned_storage_header_bytes);
            header.plainBytes = htole64(plain_bytes);
            std::ranges::copy(std::string_view("MOCK_CODEC"), header.codec.begin());
            header.chunks[0] = {htole32(block_bytes), htole32(2)};
            object[aligned_storage_header_bytes] = 0xff;
            object[aligned_storage_header_bytes + 1] = value;
            size_t payload_bytes = storage_file_alignment;
            if (raw) {
                header.chunks[0].wireBytesAndRaw = htole32(storage_raw_flag | block_bytes);
                std::ranges::fill(object.subspan(aligned_storage_header_bytes, block_bytes), value);
                payload_bytes = block_bytes;
            }
            if (mixed) {
                header.chunks[1] = {htole32(block_bytes), htole32(2)};
                const auto offset = aligned_storage_header_bytes + storage_file_alignment;
                object[offset] = 0xff;
                object[offset + 1] = value;
                payload_bytes += storage_file_alignment;
            }
            std::memcpy(object.data(), &header, sizeof(header));
            std::ranges::fill(
                object.subspan(sizeof(header), aligned_storage_header_bytes - sizeof(header)),
                uint8_t{0});
            expectedBytes_.push_back(aligned_storage_header_bytes + payload_bytes);
            local_.addDesc({plain_addr + plain_offset, plain_bytes, 0});
            const nixlBasicDesc stored{headerAddress(i), extent, independent_files ? i + 1 : 0};
            if (independent_files) {
                ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, stored, FILE_SEG));
                fileIds_.push_back(stored.devId);
            }
            stored_.addDesc(stored);
            plain_offset += plain_bytes;
        }
        ASSERT_NO_FATAL_FAILURE(exchange());
    }

    void
    makeDirectFile(size_t count, size_t chunks = 1) {
        ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
        const auto bytes = chunks * storage_file_alignment;
        extent = aligned_storage_header_bytes + bytes;
        file_.resize(count * extent, 0);
        largeSource_.reset(std::aligned_alloc(block_bytes, count * bytes));
        ASSERT_NE(largeSource_, nullptr);
        auto *plain = static_cast<uint8_t *>(largeSource_.get());
        std::fill_n(plain, count * bytes, 0x6a);
        const auto address = reinterpret_cast<uintptr_t>(plain);
        ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, {address, count * bytes, 0}, DRAM_SEG));
        ASSERT_NO_FATAL_FAILURE(
            registerBuffer(target_, {headerAddress(0), file_.size(), 0}, FILE_SEG));
        for (size_t index = 0; index < count; ++index) {
            storageHeader header;
            header.version = htole16(storage_header_version);
            header.headerBytes = htole16(aligned_storage_header_bytes);
            header.plainBytes = htole64(bytes);
            std::ranges::copy(std::string_view("MOCK_CODEC"), header.codec.begin());
            auto *object = file_.data() + index * extent;
            for (size_t chunk = 0; chunk < chunks; ++chunk) {
                header.chunks[chunk] = {htole32(storage_file_alignment), htole32(2)};
                auto *frame =
                    object + aligned_storage_header_bytes + chunk * storage_file_alignment;
                frame[0] = 0xff;
                frame[1] = static_cast<uint8_t>(0x20 + index);
            }
            std::memcpy(object, &header, sizeof(header));
            local_.addDesc({address + index * bytes, bytes, 0});
            stored_.addDesc({headerAddress(index), extent, 0});
            expectedBytes_.push_back(extent);
        }
        ASSERT_NO_FATAL_FAILURE(exchange());
    }

    uintptr_t
    payloadAddress(size_t descriptor, size_t chunk = 0) const {
        return headerAddress(descriptor) + aligned_storage_header_bytes +
            chunk * storage_file_alignment;
    }

    auto
    findTransfer(uintptr_t address) {
        return std::ranges::find(
            senderTransport_.transfers, address, &recordedStorageTransfer::remoteAddress);
    }

    uintptr_t
    headerAddress(size_t index) const {
        return reinterpret_cast<uintptr_t>(file_.data()) + index * extent;
    }

    std::vector<size_t>
    checkHeaderTransfers() const {
        std::vector<size_t> sizes;
        size_t index = 0;
        for (const auto &transfer : senderTransport_.transfers) {
            if (transfer.bytes != aligned_storage_header_bytes) {
                continue;
            }
            EXPECT_EQ(transfer.op, NIXL_READ);
            EXPECT_EQ(transfer.remoteAddress, headerAddress(index++));
            EXPECT_TRUE(transfer.released);
            EXPECT_FALSE(transfer.notif);
            EXPECT_EQ(transfer.localAddress % storage_file_alignment, 0u);
            for (size_t i = 0; i < transfer.otherPairs.size(); ++i) {
                const auto &[local, remote] = transfer.otherPairs[i];
                EXPECT_EQ(local.addr,
                          transfer.localAddress + (i + 1) * aligned_storage_header_bytes);
                EXPECT_EQ(remote.addr, headerAddress(index));
                if (!fileIds_.empty()) {
                    EXPECT_EQ(remote.devId, fileIds_[index]);
                }
                ++index;
                EXPECT_EQ(local.len, aligned_storage_header_bytes);
                EXPECT_EQ(remote.len, aligned_storage_header_bytes);
            }
            sizes.push_back(1 + transfer.otherPairs.size());
        }
        return sizes;
    }

    void
    readFile(bool prepared) {
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_NO_FATAL_FAILURE(
            makeStorage(NIXL_READ, local_, stored_, request, prepared, NIXL_XFER_TRACK_SUCCESSES));
        const nixl_blob_t notification{"file decoded"};
        ASSERT_EQ(sender_.operations->postXferReq(request, notification), NIXL_IN_PROG);
        ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
        ASSERT_NO_FATAL_FAILURE(checkFileRead(request));
    }

    void
    checkFileRead(nixlOperationsXferReqH *request) {
        nixl_xfer_telem_t telemetry{};
        ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
        size_t total = 0;
        nixl_xfer_entry_events_t events;
        ASSERT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
        ASSERT_EQ(events.size(), expectedBytes_.size());
        for (size_t i = 0; i < events.size(); ++i) {
            const auto &plain = local_[static_cast<int>(i)];
            const auto bytes = std::span(reinterpret_cast<const uint8_t *>(plain.addr), plain.len);
            const auto expected = static_cast<uint8_t>(0x20 + i);
            EXPECT_TRUE(std::ranges::all_of(
                bytes, [expected](uint8_t value) { return value == expected; }));
            ASSERT_NO_FATAL_FAILURE(expectStorageBytes(events[i], i, expectedBytes_[i]));
            total += expectedBytes_[i];
        }
        EXPECT_EQ(telemetry.totalBytes, total);
        EXPECT_EQ(senderTransport_.notifications, (std::vector<nixl_blob_t>{"file decoded"}));
        ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    }

    void
    rejectOversizedPayloadGroup() {
        using testing::_;
        const auto oversized = testing::Truly([](const auto &remote) {
            return remote.descCount() == storage_file_read_group_size &&
                remote[0].len == storage_file_alignment;
        });
        EXPECT_CALL(senderTransport_.engine, prepXfer(NIXL_READ, _, oversized, _, _, _))
            .WillOnce(testing::Return(NIXL_ERR_BACKEND))
            .RetiresOnSaturation();
    }

    void
    checkIndividualPayloadTransfers(std::span<const uintptr_t> addresses) {
        const auto &transfers = senderTransport_.transfers;
        ASSERT_EQ(transfers.size(), addresses.size() + 1);
        EXPECT_EQ(checkHeaderTransfers(),
                  (std::vector<size_t>{static_cast<size_t>(local_.descCount())}));
        for (const auto address : addresses) {
            const auto posts =
                std::ranges::count(transfers, address, &recordedStorageTransfer::remoteAddress);
            EXPECT_EQ(posts, 1);
            const auto transfer = findTransfer(address);
            ASSERT_NE(transfer, transfers.end());
            EXPECT_EQ(transfer->op, NIXL_READ);
            EXPECT_EQ(transfer->bytes, storage_file_alignment);
            EXPECT_TRUE(transfer->otherPairs.empty());
            EXPECT_TRUE(transfer->released);
        }
    }

    void
    checkFailedSecondBatch(bool malformed) {
        ASSERT_NO_FATAL_FAILURE(makeFile(7));
        auto &mock = senderTransport_;
        for (size_t i = 0; i < 4; ++i) {
            mock.blocked[payloadAddress(i)] = NIXL_IN_PROG;
        }
        const auto held_header = headerAddress(5);
        mock.blocked[held_header] = NIXL_IN_PROG;
        if (malformed) {
            file_[5 * extent] = '?';
        }
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_NO_FATAL_FAILURE(
            makeStorage(NIXL_READ, local_, stored_, request, false, NIXL_XFER_TRACK_SUCCESSES));
        ASSERT_EQ(sender_.operations->postXferReq(request, nixl_blob_t{"unsent"}), NIXL_IN_PROG);
        ASSERT_TRUE(progressStorageUntil(request, [&] { return mock.transfers.size() >= 3; }));
        ASSERT_EQ(mock.transfers.size(), 3u);
        // One header batch, one held payload group, and the next header batch.
        EXPECT_TRUE(mock.transfers[0].released);
        EXPECT_EQ(mock.transfers[0].localAddress, mock.transfers[2].localAddress);
        EXPECT_EQ(mock.transfers[2].remoteAddress, headerAddress(4));
        ASSERT_EQ(mock.transfers[2].otherPairs.size(), 2u);
        EXPECT_FALSE(mock.transfers[1].released);
        EXPECT_EQ(mock.transfers[1].remoteAddress, payloadAddress(0));
        ASSERT_EQ(mock.transfers[1].otherPairs.size(), 3u);
        for (size_t i = 0; i < 3; ++i) {
            EXPECT_EQ(mock.transfers[1].otherPairs[i].second.addr, payloadAddress(i + 1));
        }
        EXPECT_FALSE(mock.transfers[2].released);
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);

        const gtest::LogIgnoreGuard io_error(".*returned error status");
        mock.blocked[held_header] = malformed ? NIXL_SUCCESS : NIXL_ERR_BACKEND;
        nixl_xfer_entry_events_t events;
        EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_IN_PROG);
        EXPECT_TRUE(events.empty());
        EXPECT_TRUE(mock.transfers[2].released);
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
        mock.blocked.clear();
        const auto expected = malformed ? NIXL_ERR_INVALID_PARAM : NIXL_ERR_BACKEND;
        EXPECT_EQ(awaitStorage(request), expected);
        EXPECT_EQ(sender_.operations->getXferStatus(request, events), expected);
        EXPECT_TRUE(events.empty());
        EXPECT_TRUE(mock.notifications.empty());
        EXPECT_EQ(mock.transfers.size(), 3u);
        EXPECT_TRUE(std::ranges::all_of(mock.transfers, &recordedStorageTransfer::released));
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    }

    std::vector<uint8_t> file_;
    nixl_xfer_dlist_t local_{DRAM_SEG}, stored_{FILE_SEG};
    std::vector<size_t> expectedBytes_;
    std::vector<uint64_t> fileIds_;
};

TEST_F(operationsFileHeaderTest, ReadsAheadWhileBothDecodePermitsAreHeld) {
    ASSERT_NO_FATAL_FAILURE(makeDirectFile(6));
    auto &mock = senderTransport_;
    auto &codec = sender_.control;
    codec.decodeLimit = 6;
    codec.holdDecode = true;
    mock.blocked[headerAddress(4)] = NIXL_IN_PROG;
    nixl_xfer_dlist_t first_local(DRAM_SEG), first_stored(FILE_SEG);
    for (int i = 0; i < 5; ++i) {
        first_local.addDesc(local_[i]);
        first_stored.addDesc(stored_[i]);
    }
    nixlOperationsXferReqH *first = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, first_local, first_stored, first, true));
    ASSERT_EQ(sender_.operations->postXferReq(first, nixl_blob_t{"first"}), NIXL_IN_PROG);
    ASSERT_TRUE(progressStorageUntil(first, [&] { return codec.decodePosts == 2; }));
    EXPECT_EQ(findTransfer(payloadAddress(4)), mock.transfers.end());

    nixl_xfer_dlist_t last_local(DRAM_SEG), last_stored(FILE_SEG);
    last_local.addDesc(local_[5]);
    last_stored.addDesc(stored_[5]);
    nixlOperationsXferReqH *last = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, last_local, last_stored, last));
    ASSERT_EQ(sender_.operations->postXferReq(last, nixl_blob_t{"last"}), NIXL_IN_PROG);
    mock.blocked.clear();
    const auto arrived = [this, &mock](size_t index) {
        const auto io = findTransfer(payloadAddress(index));
        return io != mock.transfers.end() && io->released &&
            io->localAddress == local_[static_cast<int>(index)].addr;
    };
    ASSERT_TRUE(progressStorageUntil(first, [&] { return arrived(4) && arrived(5); }));
    EXPECT_EQ(codec.decodePosts, 2u);
    EXPECT_EQ(codec.decodeRefusals, 0u);
    EXPECT_TRUE(mock.notifications.empty());
    EXPECT_EQ(sender_.operations->releaseXferReq(first), NIXL_ERR_REPOST_ACTIVE);
    EXPECT_EQ(sender_.operations->releaseXferReq(last), NIXL_ERR_REPOST_ACTIVE);

    codec.holdDecode = false;
    EXPECT_EQ(awaitStorage(first), NIXL_SUCCESS);
    EXPECT_EQ(awaitStorage(last), NIXL_SUCCESS);
    EXPECT_THAT(mock.notifications, testing::UnorderedElementsAre("first", "last"));
    EXPECT_EQ(codec.decodePosts, 6u);
    EXPECT_EQ(sender_.operations->releaseXferReq(first), NIXL_SUCCESS);
    EXPECT_EQ(sender_.operations->releaseXferReq(last), NIXL_SUCCESS);
    for (int index = 0; index < local_.descCount(); ++index) {
        const auto *data = reinterpret_cast<const uint8_t *>(local_[index].addr);
        EXPECT_EQ(data[0], 0x20 + index);
        EXPECT_EQ(data[local_[index].len - 1], 0x20 + index);
    }
}

TEST_F(operationsFileHeaderTest, WholeBlockReadsAheadIntoDestinationsWithDecodeHeld) {
    constexpr size_t count = 33;
    constexpr size_t block = storage_file_alignment;
    constexpr size_t bytes = count * block;
    constexpr size_t guard = block;
    extent = aligned_storage_header_bytes + bytes;
    sender_.control.storageBlockBytes = block;
    sender_.decodeBatchSize = 8;
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());

    file_.resize(extent + block - 1);
    const auto file_addr = (headerAddress(0) + block - 1) & ~(block - 1);
    auto *file = reinterpret_cast<uint8_t *>(file_addr);
    storageHeader header;
    header.version = htole16(whole_block_storage_header_version);
    header.headerBytes = htole16(aligned_storage_header_bytes);
    header.plainBytes = htole64(bytes);
    std::ranges::copy(std::string_view("MOCK_CODEC"), header.codec.begin());
    for (size_t i = 0; i < count; ++i) {
        header.chunks[i] = {htole32(block), htole32(2)};
        auto *frame = file + aligned_storage_header_bytes + i * block;
        frame[0] = 0xff;
        frame[1] = static_cast<uint8_t>(i + 1);
    }
    std::memcpy(file, &header, sizeof(header));

    largeSource_.reset(std::aligned_alloc(block, bytes + guard));
    ASSERT_NE(largeSource_, nullptr);
    auto *output = static_cast<uint8_t *>(largeSource_.get());
    std::fill_n(output, bytes + guard, 0xa5);
    const auto destination = reinterpret_cast<uintptr_t>(output);
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, {destination, bytes + guard, 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {file_addr, extent, 0}, FILE_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    local_.addDesc({destination, bytes, 0});
    stored_.addDesc({file_addr, extent, 0});

    auto &codec = sender_.control;
    auto &transport = senderTransport_;
    const auto first_frame = file_addr + aligned_storage_header_bytes;
    const auto last_frame = first_frame + (count - 1) * block;
    codec.holdDecode = true;
    transport.blocked[first_frame] = NIXL_IN_PROG;
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, local_, stored_, request));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_TRUE(progressStorageUntil(request, [&] {
        const auto last = findTransfer(last_frame);
        return codec.decodePosts == 2 && last != transport.transfers.end() && last->released;
    }));
    EXPECT_EQ(output[0], 0xa5);
    EXPECT_EQ(output[bytes - block], 0xff);
    EXPECT_EQ(output[bytes - block + 1], count);

    transport.blocked.clear();
    ASSERT_TRUE(progressStorageUntil(request, [&] { return output[0] == 0xff; }));
    EXPECT_EQ(codec.decodePosts, 2u);
    codec.holdDecode = false;
    EXPECT_EQ(awaitStorage(request), NIXL_SUCCESS);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    size_t decoded = 0;
    for (const auto batch_size : codec.decodeBatchSizes) {
        EXPECT_LE(batch_size, sender_.decodeBatchSize);
        decoded += batch_size;
    }
    EXPECT_EQ(decoded, count);
    EXPECT_LT(codec.decodePosts, count);
    for (size_t i = 0; i < count; ++i) {
        EXPECT_TRUE(std::ranges::all_of(std::span(output + i * block, block),
                                        [i](uint8_t byte) { return byte == i + 1; }));
    }
    EXPECT_TRUE(std::ranges::all_of(std::span(output + bytes, guard),
                                    [](uint8_t byte) { return byte == 0xa5; }));
}

TEST_F(operationsFileHeaderTest, LimitsFileGroupsAndRefillsWithOneFreeEntry) {
    constexpr auto depth = storage_file_read_depth;
    constexpr auto width = storage_file_read_group_size;
    ASSERT_NO_FATAL_FAILURE(makeDirectFile(2, depth + 4));
    auto &mock = senderTransport_;
    auto &codec = sender_.control;
    codec.holdDecodeAttempt = 2;
    for (size_t i = 0; i < depth; i += width) {
        mock.blocked[payloadAddress(0, i)] = NIXL_IN_PROG;
    }
    nixl_xfer_dlist_t first_local(DRAM_SEG), first_stored(FILE_SEG);
    first_local.addDesc(local_[0]);
    first_stored.addDesc(stored_[0]);
    nixlOperationsXferReqH *first = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, first_local, first_stored, first));
    ASSERT_EQ(sender_.operations->postXferReq(first), NIXL_IN_PROG);
    ASSERT_TRUE(progressStorageUntil(first, [&] { return mock.transfers.size() >= 9; }));
    ASSERT_EQ(mock.transfers.size(), 9u);
    for (size_t i = 0; i < depth; i += width) {
        const auto io = findTransfer(payloadAddress(0, i));
        ASSERT_NE(io, mock.transfers.end());
        EXPECT_FALSE(io->released);
        EXPECT_EQ(io->localAddress, local_[0].addr + i * storage_file_alignment);
        ASSERT_EQ(io->otherPairs.size(), width - 1);
        EXPECT_EQ(io->otherPairs.back().second.addr, payloadAddress(0, i + width - 1));
    }

    // Keep the replacement group active while checking admission from another request.
    const auto refill = payloadAddress(0, depth);
    mock.blocked[refill] = NIXL_IN_PROG;
    mock.blocked.erase(payloadAddress(0));
    ASSERT_TRUE(
        progressStorageUntil(first, [&] { return findTransfer(refill) != mock.transfers.end(); }));
    EXPECT_TRUE(findTransfer(refill)->otherPairs.empty());

    nixl_xfer_dlist_t last_local(DRAM_SEG), last_stored(FILE_SEG);
    last_local.addDesc(local_[1]);
    last_stored.addDesc(stored_[1]);
    nixlOperationsXferReqH *last = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, last_local, last_stored, last));
    ASSERT_EQ(sender_.operations->postXferReq(last), NIXL_IN_PROG);
    ASSERT_TRUE(progressStorageUntil(
        last, [&] { return findTransfer(headerAddress(1)) != mock.transfers.end(); }));
    EXPECT_EQ(sender_.operations->getXferStatus(last), NIXL_IN_PROG);
    EXPECT_EQ(findTransfer(payloadAddress(1)), mock.transfers.end());

    const gtest::LogIgnoreGuard io_error(".*returned error status NIXL_ERR_BACKEND");
    mock.blocked[payloadAddress(0, width)] = NIXL_ERR_BACKEND;
    ASSERT_TRUE(progressStorageUntil(
        first, [&] { return findTransfer(payloadAddress(0, width))->released; }));
    EXPECT_EQ(sender_.operations->getXferStatus(first), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->releaseXferReq(first), NIXL_ERR_REPOST_ACTIVE);

    mock.blocked.clear();
    codec.holdDecodeAttempt = 0;
    EXPECT_EQ(awaitStorage(first), NIXL_ERR_BACKEND);
    EXPECT_EQ(sender_.operations->releaseXferReq(first), NIXL_SUCCESS);
    EXPECT_EQ(awaitStorage(last), NIXL_SUCCESS);
    EXPECT_EQ(sender_.operations->releaseXferReq(last), NIXL_SUCCESS);
    EXPECT_EQ(std::ranges::count(mock.transfers,
                                 payloadAddress(0, width),
                                 &recordedStorageTransfer::remoteAddress),
              1);
    EXPECT_TRUE(std::ranges::all_of(mock.transfers, &recordedStorageTransfer::released));
}

TEST_F(operationsFileHeaderTest, FallsBackToIndividualPayloadPreparation) {
    ASSERT_NO_FATAL_FAILURE(makeDirectFile(3));
    senderTransport_.refusePayloadGroups = true;
    const gtest::LogIgnoreGuard prep_error(".*failed to prepare the transfer request.*");
    ASSERT_NO_FATAL_FAILURE(readFile(true));
    ASSERT_EQ(senderTransport_.transfers.size(), 4u);
    for (size_t i = 0; i < 3; ++i) {
        const auto transfer = findTransfer(payloadAddress(i));
        ASSERT_NE(transfer, senderTransport_.transfers.end());
        EXPECT_EQ(transfer->localAddress, local_[static_cast<int>(i)].addr);
        EXPECT_TRUE(transfer->otherPairs.empty());
        EXPECT_TRUE(transfer->released);
    }
}

TEST_F(operationsFileHeaderTest, BoundsIndividualReadsAfterOversizedGroupRejection) {
    constexpr size_t descriptors = 4;
    constexpr size_t chunks = 2;
    ASSERT_NO_FATAL_FAILURE(makeDirectFile(descriptors, chunks));
    using testing::_;
    EXPECT_CALL(senderTransport_.engine, prepXfer(_, _, _, _, _, _))
        .WillRepeatedly(testing::DoDefault());
    rejectOversizedPayloadGroup();
    const gtest::LogIgnoreGuard prep_error(".*failed to prepare the transfer request.*");
    auto &mock = senderTransport_;
    std::array<uintptr_t, descriptors * chunks> payloads{};
    for (size_t i = 0; i < payloads.size(); ++i) {
        payloads[i] = payloadAddress(i / chunks, i % chunks);
        mock.blocked[payloads[i]] = NIXL_IN_PROG;
    }

    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(
        makeStorage(NIXL_READ, local_, stored_, request, true, NIXL_XFER_TRACK_SUCCESSES));
    ASSERT_EQ(sender_.operations->postXferReq(request, nixl_blob_t{"file decoded"}), NIXL_IN_PROG);
    EXPECT_TRUE(progressStorageUntil(request, [&] { return mock.transfers.size() >= 3; }));
    EXPECT_EQ(mock.transfers.size(), 3u);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(mock.transfers.size(), 3u);

    // Finish the second chunk first. Exactly one replacement can be admitted.
    mock.blocked.erase(payloads[1]);
    EXPECT_TRUE(progressStorageUntil(request, [&] { return mock.transfers.size() >= 4; }));
    EXPECT_EQ(mock.transfers.size(), 4u);
    const auto first = findTransfer(payloads[0]);
    const auto second = findTransfer(payloads[1]);
    EXPECT_TRUE(first != mock.transfers.end() && !first->released);
    EXPECT_TRUE(second != mock.transfers.end() && second->released);
    EXPECT_NE(findTransfer(payloads[2]), mock.transfers.end());
    EXPECT_TRUE(mock.notifications.empty());
    nixl_xfer_entry_events_t events;
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_IN_PROG);
    EXPECT_TRUE(events.empty());

    mock.blocked.clear();
    ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(checkFileRead(request));
    ASSERT_NO_FATAL_FAILURE(checkIndividualPayloadTransfers(payloads));
}

TEST_F(operationsFileHeaderTest, DrainsPostedReadsAfterIndividualPreparationFails) {
    constexpr size_t chunks_per_descriptor = 2;
    constexpr size_t descriptors_per_group = storage_file_read_group_size / chunks_per_descriptor;
    ASSERT_NO_FATAL_FAILURE(
        makeDirectFile(storage_file_read_groups * descriptors_per_group, chunks_per_descriptor));
    auto full_local = local_;
    auto full_stored = stored_;
    local_.resize(descriptors_per_group);
    stored_.resize(descriptors_per_group);
    using testing::_;
    EXPECT_CALL(senderTransport_.engine, prepXfer(_, _, _, _, _, _))
        .WillRepeatedly(testing::DoDefault());
    rejectOversizedPayloadGroup();
    const gtest::LogIgnoreGuard prep_error(".*failed to prepare the transfer request.*");
    auto &mock = senderTransport_;
    const std::array posted{payloadAddress(0), payloadAddress(0, 1)};
    const auto refused = payloadAddress(1);
    bool refused_preparation = false;
    const auto individual = testing::Truly([refused](const auto &remote) {
        return remote.descCount() == 1 && remote[0].addr == refused;
    });
    EXPECT_CALL(mock.engine, prepXfer(NIXL_READ, _, individual, _, _, _))
        .WillOnce([&](auto &&...) {
            refused_preparation = true;
            return NIXL_ERR_BACKEND;
        })
        .RetiresOnSaturation();
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(
        makeStorage(NIXL_READ, local_, stored_, request, false, NIXL_XFER_TRACK_SUCCESSES));
    mock.blocked[posted[0]] = NIXL_IN_PROG;
    mock.blocked[posted[1]] = NIXL_IN_PROG;
    ASSERT_EQ(sender_.operations->postXferReq(request, nixl_blob_t{"unsent"}), NIXL_IN_PROG);
    EXPECT_TRUE(progressStorageUntil(request, [&] { return mock.transfers.size() >= 3; }));
    EXPECT_EQ(mock.transfers.size(), 3u);
    EXPECT_FALSE(refused_preparation);
    mock.blocked.erase(posted[1]);
    EXPECT_TRUE(progressStorageUntil(request, [&] { return refused_preparation; }));
    EXPECT_EQ(findTransfer(refused), mock.transfers.end());
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);

    mock.blocked.clear();
    EXPECT_EQ(awaitStorage(request), NIXL_ERR_BACKEND);
    nixl_xfer_entry_events_t events;
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_BACKEND);
    EXPECT_TRUE(events.empty());
    EXPECT_TRUE(mock.notifications.empty());
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(checkIndividualPayloadTransfers(posted));

    // Hold one payload group per header batch to verify that all group permits are available.
    mock.transfers.clear();
    local_ = std::move(full_local);
    stored_ = std::move(full_stored);
    for (size_t i = 0; i < storage_file_read_groups; ++i) {
        mock.blocked[payloadAddress(i * descriptors_per_group)] = NIXL_IN_PROG;
    }
    nixlOperationsXferReqH *retry = nullptr;
    ASSERT_NO_FATAL_FAILURE(
        makeStorage(NIXL_READ, local_, stored_, retry, false, NIXL_XFER_TRACK_SUCCESSES));
    ASSERT_EQ(sender_.operations->postXferReq(retry, nixl_blob_t{"file decoded"}), NIXL_IN_PROG);
    const auto all_posted = [&] { return mock.transfers.size() >= 2 * storage_file_read_groups; };
    ASSERT_TRUE(progressStorageUntil(retry, all_posted));
    ASSERT_EQ(mock.transfers.size(), 2 * storage_file_read_groups);
    for (size_t i = 0; i < storage_file_read_groups; ++i) {
        const auto group = findTransfer(payloadAddress(i * descriptors_per_group));
        ASSERT_NE(group, mock.transfers.end());
        EXPECT_EQ(group->op, NIXL_READ);
        EXPECT_EQ(group->otherPairs.size(), storage_file_read_group_size - 1);
        EXPECT_FALSE(group->released);
    }

    mock.blocked.clear();
    ASSERT_EQ(awaitStorage(retry), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(checkFileRead(retry));
    EXPECT_TRUE(std::ranges::all_of(mock.transfers, &recordedStorageTransfer::released));
}

TEST_F(operationsFileHeaderTest, ReadsOneHeader) {
    ASSERT_NO_FATAL_FAILURE(makeFile(1));
    ASSERT_NO_FATAL_FAILURE(readFile(false));
    EXPECT_EQ(checkHeaderTransfers(), (std::vector<size_t>{1}));
}

TEST_F(operationsFileHeaderTest, RejectsWrongVersionAndHeaderSizeBeforePayloadRead) {
    ASSERT_NO_FATAL_FAILURE(makeDirectFile(1));
    storageHeader valid;
    std::memcpy(&valid, file_.data(), sizeof(valid));
    const auto *plain = reinterpret_cast<const uint8_t *>(local_[0].addr);
    const auto bytes = std::span(plain, local_[0].len);
    const std::array fields{
        std::pair{htole16(storage_header_version + 1), valid.headerBytes},
        std::pair{valid.version, htole16(storage_header_bytes)},
    };
    for (const auto &[version, header_bytes] : fields) {
        SCOPED_TRACE(le16toh(version));
        auto broken = valid;
        broken.version = version;
        broken.headerBytes = header_bytes;
        std::memcpy(file_.data(), &broken, sizeof(broken));
        senderTransport_.transfers.clear();
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, local_, stored_, request));
        ASSERT_EQ(sender_.operations->postXferReq(request, nixl_blob_t{"unsent"}), NIXL_IN_PROG);
        EXPECT_EQ(awaitStorage(request), NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
        ASSERT_EQ(senderTransport_.transfers.size(), 1u);
        EXPECT_EQ(checkHeaderTransfers(), (std::vector<size_t>{1}));
        EXPECT_EQ(sender_.control.decodePosts, 0u);
        EXPECT_TRUE(senderTransport_.notifications.empty());
        EXPECT_TRUE(std::ranges::all_of(bytes, [](uint8_t value) { return value == 0x6a; }));
    }

    std::memcpy(file_.data(), &valid, sizeof(valid));
    senderTransport_.transfers.clear();
    ASSERT_NO_FATAL_FAILURE(readFile(false));
}

TEST_F(operationsFileHeaderTest, ReadsFourHeadersInOneNativeRequest) {
    ASSERT_NO_FATAL_FAILURE(makeFile(4));
    ASSERT_NO_FATAL_FAILURE(readFile(false));
    EXPECT_EQ(checkHeaderTransfers(), (std::vector<size_t>{4}));
}

TEST_F(operationsFileHeaderTest, ReusesHeaderSlotsAcrossPartialBatchAndMixedChunks) {
    constexpr size_t count = storage_header_slots + 2;
    ASSERT_NO_FATAL_FAILURE(makeFile(count, true));
    ASSERT_NO_FATAL_FAILURE(readFile(true));
    const auto batches = count / storage_read_header_batch_size;
    std::vector<size_t> expected(batches, storage_read_header_batch_size);
    expected.push_back(count % storage_read_header_batch_size);
    EXPECT_EQ(checkHeaderTransfers(), expected);
}

TEST_F(operationsFileHeaderTest, BatchesIndependentlyRegisteredFiles) {
    ASSERT_NO_FATAL_FAILURE(makeFile(6, false, true));
    const auto before = file_;
    ASSERT_NO_FATAL_FAILURE(readFile(true));
    EXPECT_EQ(checkHeaderTransfers(), (std::vector<size_t>{4, 2}));
    EXPECT_EQ(file_, before);
}

TEST_F(operationsFileHeaderTest, ReadsIndividuallyWhenBatchPreparationFails) {
    ASSERT_NO_FATAL_FAILURE(makeFile(4));
    senderTransport_.refuseBatches = true;
    const gtest::LogIgnoreGuard prep_error(".*failed to prepare the transfer request.*");
    ASSERT_NO_FATAL_FAILURE(readFile(false));
    EXPECT_EQ(checkHeaderTransfers(), (std::vector<size_t>{1, 1, 1, 1}));
}

TEST_F(operationsFileHeaderTest, DrainsPriorPayloadsOnMalformedHeaderInBatch) {
    ASSERT_NO_FATAL_FAILURE(checkFailedSecondBatch(true));
}

TEST_F(operationsFileHeaderTest, DrainsPriorPayloadsOnHeaderBatchIoFailure) {
    ASSERT_NO_FATAL_FAILURE(checkFailedSecondBatch(false));
}

TEST_F(operationsStorageTest, PublishesHeadersOutOfOrderAndNotifiesAfterAllComplete) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    constexpr size_t extent = storage_header_bytes + block_bytes;
    constexpr size_t descriptor_count = 3;
    std::vector<uint8_t> object(descriptor_count * extent, 0xa5);
    const auto object_addr = reinterpret_cast<uintptr_t>(object.data());
    auto &mock = senderTransport_;
    const auto header = [&](size_t index) {
        return std::ranges::find(
            mock.transfers, object_addr + index * extent, &recordedStorageTransfer::remoteAddress);
    };
    const auto retired = [&](size_t index) {
        const auto transfer = header(index);
        return transfer != mock.transfers.end() && transfer->released;
    };
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {object_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    source_.fill(0x31);
    std::fill_n(source_.begin() + block_bytes, block_bytes, 0x42);
    constexpr std::array<size_t, descriptor_count> sizes{
        storage_header_bytes + 2, storage_header_bytes + block_bytes, storage_header_bytes + 2};
    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    for (size_t i = 0; i < descriptor_count; ++i) {
        local.addDesc({address(source_) + i * block_bytes, block_bytes, 0});
        stored.addDesc({object_addr + i * extent, extent, 0});
        mock.blocked[object_addr + i * extent] = NIXL_IN_PROG;
    }

    auto args = storageOptions(NIXL_WRITE);
    args.notif = "published";
    args.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
    nixl_xfer_entry_events_t events{{99, NIXL_ERR_NOT_FOUND}};
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, stored, target_name, request, &args),
        NIXL_SUCCESS);
    nixl_xfer_telem_t telemetry{};
    EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_ERR_NOT_POSTED);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_TRUE(progressStorageUntil(request, [&] {
        return header(0) != mock.transfers.end() && header(1) != mock.transfers.end() &&
            object[2 * extent + storage_header_bytes] == 0xff;
    }));
    EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_IN_PROG);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_NE(header(0)->localAddress, header(1)->localAddress);
    EXPECT_EQ(header(2), mock.transfers.end());
    for (size_t i = 0; i < descriptor_count; ++i) {
        EXPECT_EQ(object[i * extent], 0xa5);
        EXPECT_EQ(object[i * extent + storage_header_bytes + 1], i == 1 ? 0xc2 : 0x31);
    }
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);

    mock.blocked[object_addr + extent] = NIXL_SUCCESS;
    ASSERT_TRUE(progressStorageUntil(request, [&] { return retired(1); }));
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_IN_PROG);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events.front().index, 99u);
    EXPECT_EQ(events.front().status, NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(object[extent], 'N');
    EXPECT_EQ(object[0], 0xa5);
    EXPECT_EQ(header(2), mock.transfers.end());
    EXPECT_TRUE(mock.notifications.empty());

    mock.blocked[object_addr] = NIXL_SUCCESS;
    ASSERT_TRUE(progressStorageUntil(request, [&] { return header(2) != mock.transfers.end(); }));
    EXPECT_EQ(object[0], 'N');
    EXPECT_EQ(object[2 * extent], 0xa5);
    EXPECT_TRUE(mock.notifications.empty());
    EXPECT_EQ(header(2)->notif, "published");

    mock.blocked[object_addr + 2 * extent] = NIXL_SUCCESS;
    ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
    EXPECT_EQ(object[2 * extent], 'N');
    EXPECT_EQ(mock.notifications, (std::vector<nixl_blob_t>{"published"}));
    ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
    EXPECT_EQ(telemetry.totalBytes, sizes[0] + sizes[1] + sizes[2]);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
    ASSERT_EQ(events.size(), 4u);
    for (size_t i = 0; i < sizes.size(); ++i) {
        ASSERT_NO_FATAL_FAILURE(expectStorageBytes(events[i + 1], i, sizes[i]));
    }
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
    EXPECT_EQ(events.size(), 4u);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

    // A failed header leaves the request active until all other posted headers drain.
    mock.transfers.clear();
    mock.notifications.clear();
    for (size_t i = 0; i < descriptor_count; ++i) {
        mock.blocked[object_addr + i * extent] = NIXL_IN_PROG;
    }
    args.notif.reset();
    events.resize(1);
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, stored, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_TRUE(progressStorageUntil(request, [&] { return header(2) != mock.transfers.end(); }));
    mock.blocked[object_addr + extent] = NIXL_SUCCESS;
    ASSERT_TRUE(progressStorageUntil(request, [&] { return retired(1); }));
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_IN_PROG);
    EXPECT_EQ(events.size(), 1u);
    mock.blocked[object_addr] = NIXL_ERR_REMOTE_DISCONNECT;
    ASSERT_TRUE(progressStorageUntil(request, [&] { return retired(0); }));
    EXPECT_FALSE(retired(2));
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_IN_PROG);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
    mock.blocked[object_addr + 2 * extent] = NIXL_SUCCESS;
    ASSERT_EQ(awaitStorage(request), NIXL_ERR_REMOTE_DISCONNECT);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_REMOTE_DISCONNECT);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_REMOTE_DISCONNECT);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events.front().index, 99u);
    EXPECT_EQ(events.front().status, NIXL_ERR_NOT_FOUND);
    EXPECT_TRUE(retired(1));
    EXPECT_TRUE(retired(2));
    EXPECT_TRUE(mock.notifications.empty());
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsStorageTest, OverlapsIndependentDescriptorsWhileFirstPayloadIsHeld) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    constexpr size_t extent = storage_header_bytes + block_bytes;
    constexpr size_t second_offset = 3 * block_bytes;
    constexpr size_t second_size = block_bytes / 2;
    std::vector<uint8_t> objects(2 * extent, 0xa5);
    const auto stored_addr = reinterpret_cast<uintptr_t>(objects.data());
    const auto first_payload = stored_addr + storage_header_bytes;
    const auto last_header = stored_addr + extent;
    auto &mock = senderTransport_;
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {stored_addr, objects.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());

    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    local.addDesc({address(source_) + second_offset, second_size, 0});
    stored.addDesc({stored_addr, extent, 0});
    stored.addDesc({last_header, extent, 0});
    source_.fill(0x6a);
    std::fill_n(source_.begin(), block_bytes, 0x31);
    std::fill_n(source_.begin() + second_offset, second_size, 0x37);
    const auto expected = source_;

    for (const auto op : {NIXL_WRITE, NIXL_READ}) {
        SCOPED_TRACE(op);
        const bool read = op == NIXL_READ;
        if (read) {
            source_.fill(0x6a);
        }
        mock.transfers.clear();
        mock.notifications.clear();
        mock.blocked[first_payload] = NIXL_IN_PROG;
        nixlOperationsXferReqH *request = nullptr;
        nixl_xfer_entry_events_t events;
        ASSERT_NO_FATAL_FAILURE(
            makeStorage(op, local, stored, request, read, NIXL_XFER_TRACK_SUCCESSES));
        ASSERT_EQ(sender_.operations->postXferReq(request, nixl_blob_t{"complete"}), NIXL_IN_PROG);
        ASSERT_TRUE(progressStorageUntil(request, [&] {
            return read ?
                source_[second_offset] == expected[second_offset] :
                objects[extent + storage_header_bytes] == (expected[second_offset] ^ 0x80);
        }));
        EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_IN_PROG);
        EXPECT_TRUE(events.empty());
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
        EXPECT_TRUE(mock.notifications.empty());
        if (read) {
            EXPECT_TRUE(std::ranges::all_of(std::span(source_).first(block_bytes),
                                            [](auto byte) { return byte == 0x6a; }));
        } else {
            EXPECT_TRUE(std::ranges::none_of(mock.transfers, [&](const auto &transfer) {
                return transfer.remoteAddress == stored_addr ||
                    transfer.remoteAddress == last_header;
            }));
        }

        mock.blocked[first_payload] = NIXL_SUCCESS;
        ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
        EXPECT_EQ(mock.notifications, (std::vector<nixl_blob_t>{"complete"}));
        ASSERT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
        ASSERT_EQ(events.size(), 2u);
        ASSERT_NO_FATAL_FAILURE(expectStorageBytes(events[0], 0, storage_header_bytes + 2));
        ASSERT_NO_FATAL_FAILURE(
            expectStorageBytes(events[1], 1, storage_header_bytes + second_size));
        EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
        EXPECT_EQ(events.size(), 2u);
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
        EXPECT_EQ(source_, expected);
    }
}

TEST_F(operationsStorageTest, OrdersPackedWritesAndDrainsHeldSiblingOnPayloadError) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");
    constexpr size_t plain_bytes = payload_slot_bytes + block_bytes;
    constexpr size_t second_offset = storage_header_bytes + storage_payload_alignment;
    constexpr size_t extent = second_offset + block_bytes;
    std::unique_ptr<uint8_t, decltype(&std::free)> plain(
        static_cast<uint8_t *>(std::aligned_alloc(64, plain_bytes)), std::free);
    ASSERT_NE(plain, nullptr);
    std::fill_n(plain.get(), payload_slot_bytes, 0x31);
    std::fill_n(plain.get() + payload_slot_bytes, block_bytes, 0x42);
    std::vector<uint8_t> object(2 * extent, 0xa5);
    const auto plain_addr = reinterpret_cast<uintptr_t>(plain.get());
    const auto object_addr = reinterpret_cast<uintptr_t>(object.data());
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, {plain_addr, plain_bytes, 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {object_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());

    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({plain_addr, plain_bytes, 0});
    local.addDesc({plain_addr + payload_slot_bytes, block_bytes, 0});
    stored.addDesc({object_addr, extent, 0});
    stored.addDesc({object_addr + extent, extent, 0});
    auto &mock = senderTransport_;
    mock.blocked[object_addr + storage_header_bytes] = NIXL_IN_PROG;
    mock.blocked[object_addr + second_offset] = NIXL_IN_PROG;
    sender_.control.holdEncode = 1;
    sender_.control.failEncodePost = 2;
    auto args = storageOptions(NIXL_WRITE);
    args.notif = "unpublished";
    args.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
    nixl_xfer_entry_events_t events{{99, NIXL_ERR_NOT_FOUND}};
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, stored, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_TRUE(progressStorageUntil(request, [&] { return sender_.control.encodePosts == 2; }));
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_TRUE(mock.transfers.empty());
    sender_.control.holdEncode = 0;

    ASSERT_TRUE(progressStorageUntil(request, [&] { return mock.transfers.size() == 2; }));
    EXPECT_EQ(mock.transfers[0].remoteAddress, object_addr + storage_header_bytes);
    EXPECT_EQ(mock.transfers[0].bytes, 2u);
    EXPECT_EQ(mock.transfers[1].remoteAddress, object_addr + second_offset);
    EXPECT_EQ(mock.transfers[1].bytes, block_bytes);
    mock.blocked[object_addr + storage_header_bytes] = NIXL_ERR_REMOTE_DISCONNECT;
    ASSERT_TRUE(progressStorageUntil(request, [&] { return mock.transfers[0].released; }));
    EXPECT_FALSE(mock.transfers[1].released);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_IN_PROG);
    EXPECT_EQ(events.size(), 1u);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);

    mock.blocked[object_addr + second_offset] = NIXL_SUCCESS;
    ASSERT_EQ(awaitStorage(request), NIXL_ERR_REMOTE_DISCONNECT);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_REMOTE_DISCONNECT);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events.front().index, 99u);
    EXPECT_EQ(events.front().status, NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_REMOTE_DISCONNECT);
    EXPECT_EQ(events.size(), 1u);
    EXPECT_TRUE(mock.transfers[1].released);
    EXPECT_EQ(mock.transfers.size(), 2u);
    EXPECT_EQ(sender_.control.encodePosts, 2u);
    EXPECT_TRUE(mock.notifications.empty());
    EXPECT_TRUE(std::ranges::all_of(std::span(object).first(second_offset),
                                    [](uint8_t value) { return value == 0xa5; }));
    EXPECT_TRUE(std::ranges::all_of(std::span(object).subspan(second_offset, block_bytes),
                                    [](uint8_t value) { return value == 0x42; }));
    EXPECT_TRUE(std::ranges::all_of(std::span(object).subspan(extent),
                                    [](uint8_t value) { return value == 0xa5; }));
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsStorageTest, OverlapsPayloadReadWithDecodeAndDrainsOnDecodeError) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    const gtest::LogIgnoreGuard decode_poll("MOCK_CODEC.*returned error status");
    constexpr size_t chunks = 3;
    constexpr size_t extent = storage_header_bytes + chunks * storage_payload_alignment;
    constexpr size_t first_wire_bytes = storage_header_bytes + 2;
    constexpr size_t second_wire_bytes = storage_header_bytes + 2 * chunks;
    std::vector<uint8_t> object(2 * extent, 0xa5);
    constexpr std::array<uint8_t, 1> first{0x43};
    constexpr std::array<uint8_t, chunks> values{0x31, 0x32, 0x33};
    makeEncodedObject(std::span(object).first(extent), block_bytes, first);
    makeEncodedObject(std::span(object).subspan(extent), block_bytes, values);
    const auto object_addr = reinterpret_cast<uintptr_t>(object.data());
    const auto held_payload =
        object_addr + extent + storage_header_bytes + storage_payload_alignment;
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {object_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    local.addDesc({address(source_) + block_bytes, chunks * block_bytes, 0});
    stored.addDesc({object_addr, extent, 0});
    stored.addDesc({object_addr + extent, extent, 0});
    auto &mock = senderTransport_;
    mock.blocked[held_payload] = NIXL_IN_PROG;
    sender_.control.holdDecodeAttempt = 2;
    sender_.control.failDecode = 2;
    source_.fill(0x6a);

    nixlOperationsXferReqH *request = nullptr;
    auto args = storageOptions(NIXL_READ);
    args.notif = "decoded";
    args.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
    nixl_xfer_entry_events_t events{{99, NIXL_ERR_NOT_FOUND}};
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_READ, local, stored, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_TRUE(progressStorageUntil(
        request, [&] { return mock.transfers.size() == 5 && sender_.control.decodePosts == 2; }));
    EXPECT_TRUE(mock.transfers[0].released);
    EXPECT_EQ(mock.transfers[0].bytes, storage_header_bytes);
    EXPECT_EQ(mock.transfers[4].remoteAddress, held_payload);
    EXPECT_FALSE(mock.transfers[4].released);
    EXPECT_TRUE(std::ranges::all_of(std::span(source_).first(block_bytes),
                                    [&](uint8_t value) { return value == first[0]; }));
    EXPECT_TRUE(std::ranges::all_of(std::span(source_).subspan(block_bytes),
                                    [](uint8_t value) { return value == 0x6a; }));
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_IN_PROG);
    EXPECT_EQ(events.size(), 1u);

    sender_.control.holdDecodeAttempt = 0;
    ASSERT_TRUE(progressStorageUntil(request, [&] { return sender_.control.decodeFailures == 1; }));
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_IN_PROG);
    EXPECT_EQ(events.size(), 1u);
    EXPECT_FALSE(mock.transfers[4].released);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
    mock.blocked[held_payload] = NIXL_SUCCESS;
    ASSERT_EQ(awaitStorage(request), NIXL_ERR_BACKEND);
    EXPECT_EQ(sender_.operations->postXferReq(request), NIXL_ERR_NOT_ALLOWED);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_BACKEND);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_BACKEND);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events.front().index, 99u);
    EXPECT_EQ(events.front().status, NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(mock.transfers.size(), 5u);
    EXPECT_TRUE(mock.transfers[4].released);
    EXPECT_EQ(sender_.control.decodePosts, 2u);
    EXPECT_TRUE(mock.notifications.empty());
    EXPECT_TRUE(std::ranges::all_of(std::span(source_).subspan(2 * block_bytes),
                                    [](uint8_t value) { return value == 0x6a; }));
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

    ASSERT_NO_FATAL_FAILURE(
        makeStorage(NIXL_READ, local, stored, request, true, NIXL_XFER_TRACK_SUCCESSES));
    ASSERT_EQ(sender_.operations->postXferReq(request, nixl_blob_t{"decoded"}), NIXL_IN_PROG);
    ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
    nixl_xfer_telem_t telemetry{};
    ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
    EXPECT_EQ(telemetry.totalBytes, first_wire_bytes + second_wire_bytes);
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
    ASSERT_EQ(events.size(), 3u);
    ASSERT_NO_FATAL_FAILURE(expectStorageBytes(events[1], 0, first_wire_bytes));
    ASSERT_NO_FATAL_FAILURE(expectStorageBytes(events[2], 1, second_wire_bytes));
    EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
    EXPECT_EQ(events.size(), 3u);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_EQ(mock.notifications, (std::vector<nixl_blob_t>{"decoded"}));
    for (size_t i = 0; i < chunks; ++i) {
        EXPECT_TRUE(
            std::ranges::all_of(std::span(source_).subspan((i + 1) * block_bytes, block_bytes),
                                [i](uint8_t value) { return value == 0x31 + i; }));
    }
}

TEST_F(operationsStorageTest, DelaysFinalNotificationWhileDecodingAtDescriptorBoundary) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    constexpr size_t extent = storage_header_bytes + 2 * storage_payload_alignment;
    constexpr size_t second_offset = 3 * block_bytes;
    constexpr size_t second_plain_bytes = block_bytes / 2;
    std::vector<uint8_t> objects(2 * extent, 0xa5);
    constexpr std::array<uint8_t, 2> first{0x31, 0x32};
    constexpr std::array<uint8_t, 1> second{0x43};
    makeEncodedObject(std::span(objects).first(extent), block_bytes, first);
    makeEncodedObject(std::span(objects).subspan(extent), second_plain_bytes, second);
    const auto stored_addr = reinterpret_cast<uintptr_t>(objects.data());
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {stored_addr, objects.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({address(source_), first.size() * block_bytes, 0});
    local.addDesc({address(source_) + second_offset, second_plain_bytes, 0});
    stored.addDesc({stored_addr, extent, 0});
    stored.addDesc({stored_addr + extent, extent, 0});
    source_.fill(0x6a);
    sender_.control.holdDecodeAttempt = 2;

    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, local, stored, request));
    ASSERT_EQ(sender_.operations->postXferReq(request, nixl_blob_t{"both decoded"}), NIXL_IN_PROG);
    ASSERT_TRUE(progressStorageUntil(request, [&] { return source_[second_offset] == second[0]; }));
    EXPECT_EQ(source_[block_bytes], 0x6a);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
    EXPECT_TRUE(senderTransport_.notifications.empty());

    sender_.control.holdDecodeAttempt = 0;
    ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
    auto expected = source_;
    expected.fill(0x6a);
    std::fill_n(expected.begin(), block_bytes, first[0]);
    std::fill_n(expected.begin() + block_bytes, block_bytes, first[1]);
    std::fill_n(expected.begin() + second_offset, second_plain_bytes, second[0]);
    EXPECT_EQ(source_, expected);
    EXPECT_EQ(senderTransport_.notifications, (std::vector<nixl_blob_t>{"both decoded"}));
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsStorageTest, ValidatesStorageDirectionAndTrackingFlagsAtCreation) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    constexpr size_t extent = storage_header_bytes + block_bytes;
    std::vector<uint8_t> object(2 * extent);
    const auto address_on_peer = reinterpret_cast<uintptr_t>(object.data());
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), 2 * block_bytes, 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {address_on_peer, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());

    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    for (size_t i = 0; i < 2; ++i) {
        local.addDesc({address(source_) + i * block_bytes, block_bytes, 0});
        stored.addDesc({address_on_peer + i * extent, extent, 0});
    }
    nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
    ASSERT_EQ(sender_.operations->prepXferDlist(local, local_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->prepXferDlist(target_name, stored, remote_list), NIXL_SUCCESS);
    const std::array selected{1, 0};
    const std::array single{1};
    nixl_xfer_dlist_t single_local(DRAM_SEG), single_stored(DRAM_SEG);
    single_local.addDesc(local[single.front()]);
    single_stored.addDesc(stored[single.front()]);
    constexpr nixl_xfer_track_flags_t errors = NIXL_XFER_TRACK_ERRORS;
    constexpr nixl_xfer_track_flags_t unknown_flag = 4;
    for (const auto invalid_direction : {NIXL_READ, NIXL_WRITE}) {
        SCOPED_TRACE(invalid_direction);
        const auto direction = invalid_direction == NIXL_READ ? NIXL_WRITE : NIXL_READ;
        auto args = storageOptions(direction);
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_EQ(sender_.operations->createXferReq(
                      direction, local, stored, target_name, request, &args),
                  NIXL_SUCCESS);
        ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

        EXPECT_EQ(sender_.operations->createXferReq(
                      invalid_direction, local, stored, target_name, request, &args),
                  NIXL_ERR_NOT_SUPPORTED);
        EXPECT_EQ(request, nullptr);
        for (const auto flags : {errors, errors | NIXL_XFER_TRACK_SUCCESSES}) {
            args.trackFlags = flags;
            EXPECT_EQ(sender_.operations->createXferReq(
                          direction, local, stored, target_name, request, &args),
                      NIXL_ERR_NOT_SUPPORTED);
            EXPECT_EQ(request, nullptr);
            EXPECT_EQ(sender_.operations->makeXferReq(
                          direction, local_list, selected, remote_list, selected, request, &args),
                      NIXL_ERR_NOT_SUPPORTED);
            EXPECT_EQ(request, nullptr);
        }
        for (const auto flags :
             {unknown_flag, unknown_flag | errors, unknown_flag | NIXL_XFER_TRACK_SUCCESSES}) {
            SCOPED_TRACE(flags);
            auto invalid = args;
            invalid.trackFlags = flags;
            EXPECT_EQ(sender_.operations->createXferReq(
                          direction, single_local, single_stored, target_name, request, &invalid),
                      NIXL_ERR_INVALID_PARAM);
            EXPECT_EQ(request, nullptr);
            EXPECT_EQ(sender_.operations->makeXferReq(
                          direction, local_list, single, remote_list, single, request, &invalid),
                      NIXL_ERR_INVALID_PARAM);
            EXPECT_EQ(request, nullptr);
        }
        ASSERT_EQ(sender_.operations->makeXferReq(
                      direction, local_list, single, remote_list, single, request, &args),
                  NIXL_SUCCESS);
        ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    }
    EXPECT_EQ(sender_.operations->releasedDlistH(local_list), NIXL_SUCCESS);
    EXPECT_EQ(sender_.operations->releasedDlistH(remote_list), NIXL_SUCCESS);
    EXPECT_TRUE(senderTransport_.transfers.empty());
}

TEST_F(operationsStorageTest, EnforcesPlaintextChunkCeilingAtCreationForDirectAndPrepared) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    constexpr size_t ceiling = payload_slot_bytes * max_chunks_per_descriptor;
    constexpr size_t granularity = 16; // Default scalar geometry in createPeer.
    constexpr uintptr_t plain_address = uintptr_t{1} << 44;
    constexpr uintptr_t stored_address = uintptr_t{2} << 44;
    constexpr size_t extent = storage_header_bytes + block_bytes;
    nixl_opt_args_t local_hint, remote_hint;
    local_hint.backends = {senderAlternate_};
    remote_hint.backends = {targetAlternate_};
    // The mock registers these extents without accessing them. No request is posted.
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {plain_address, ceiling + granularity, 0}, DRAM_SEG, &local_hint));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(
        target_, {stored_address, ceiling + granularity, 0}, DRAM_SEG, &remote_hint));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t stored(DRAM_SEG);
    stored.addDesc({stored_address, extent, 0});
    nixlOperationsDlistH *remote_list = nullptr;
    ASSERT_EQ(sender_.operations->prepXferDlist(target_name, stored, remote_list), NIXL_SUCCESS);
    constexpr std::array indices{0};
    for (const size_t length : {ceiling, ceiling + granularity}) {
        SCOPED_TRACE(length);
        const auto expected = length == ceiling ? NIXL_SUCCESS : NIXL_ERR_INVALID_PARAM;
        nixl_xfer_dlist_t local(DRAM_SEG);
        local.addDesc({plain_address, length, 0});
        nixlOperationsDlistH *local_list = nullptr;
        ASSERT_EQ(sender_.operations->prepXferDlist(local, local_list), NIXL_SUCCESS);
        for (auto op : {NIXL_WRITE, NIXL_READ}) {
            SCOPED_TRACE(op);
            auto args = storageOptions(op);
            nixlOperationsXferReqH *request = nullptr;
            EXPECT_EQ(
                sender_.operations->createXferReq(op, local, stored, target_name, request, &args),
                expected);
            if (request) {
                EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
            }
            EXPECT_EQ(sender_.operations->makeXferReq(
                          op, local_list, indices, remote_list, indices, request, &args),
                      expected);
            if (request) {
                EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
            }
        }
        nixl_xfer_dlist_t symmetric_remote(DRAM_SEG);
        symmetric_remote.addDesc({stored_address, length, 0});
        nixlOperationsDlistH *symmetric_remote_list = nullptr;
        ASSERT_EQ(
            sender_.operations->prepXferDlist(target_name, symmetric_remote, symmetric_remote_list),
            NIXL_SUCCESS);
        const auto args = options();
        for (auto op : {NIXL_WRITE, NIXL_READ}) {
            SCOPED_TRACE(op);
            nixlOperationsXferReqH *request = nullptr;
            EXPECT_EQ(sender_.operations->createXferReq(
                          op, local, symmetric_remote, target_name, request, &args),
                      expected);
            if (request) {
                EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
            }
            EXPECT_EQ(sender_.operations->makeXferReq(
                          op, local_list, indices, symmetric_remote_list, indices, request, &args),
                      expected);
            if (request) {
                EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
            }
        }
        EXPECT_EQ(sender_.operations->releasedDlistH(symmetric_remote_list), NIXL_SUCCESS);
        EXPECT_EQ(sender_.operations->releasedDlistH(local_list), NIXL_SUCCESS);
    }
    EXPECT_EQ(sender_.operations->releasedDlistH(remote_list), NIXL_SUCCESS);
    EXPECT_TRUE(senderTransport_.transfers.empty());
}

void
operationsStorageTest::checkMixedPayloadAndSkippedGap(bool fail_encode_poll) {
    sender_.nativeCapture = false;
    sender_.control.inlineEncode = !fail_encode_poll;
    if (fail_encode_poll) {
        sender_.control.failEncodePoll = 2;
    } else {
        sender_.control.failEncodePrepare = 2;
    }
    const gtest::LogIgnoreGuard encode_prepare("MOCK_CODEC.*failed to prepare the transfer");
    const gtest::LogIgnoreGuard encode_poll("MOCK_CODEC.*returned error status");
    const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());

    constexpr size_t plain_bytes = payload_slot_bytes + block_bytes;
    constexpr size_t wire_bytes = storage_header_bytes + 2 + block_bytes;
    constexpr size_t raw_offset = storage_header_bytes + storage_payload_alignment;
    constexpr size_t stored_bytes = raw_offset + block_bytes;
    std::unique_ptr<uint8_t, decltype(&std::free)> plain(
        static_cast<uint8_t *>(std::aligned_alloc(64, plain_bytes)), std::free);
    ASSERT_NE(plain, nullptr);
    std::fill_n(plain.get(), payload_slot_bytes, 0x31);
    std::fill_n(plain.get() + payload_slot_bytes, block_bytes, 0x42);
    std::vector<uint8_t> object(stored_bytes + block_bytes, 0xa5);
    const auto plain_addr = reinterpret_cast<uintptr_t>(plain.get());
    const auto stored_addr = reinterpret_cast<uintptr_t>(object.data());
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, {plain_addr, plain_bytes, 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {stored_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());

    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({plain_addr, plain_bytes, 0});
    stored.addDesc({stored_addr, stored_bytes, 0});
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(
        makeStorage(NIXL_WRITE, local, stored, request, false, NIXL_XFER_TRACK_SUCCESSES));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, wire_bytes, std::nullopt, true));
    EXPECT_EQ(sender_.control.encodePrepares, 2u);
    EXPECT_EQ(sender_.control.encodePosts, fail_encode_poll ? 2u : 1u);

    storageHeader header;
    std::memcpy(&header, object.data(), sizeof(header));
    EXPECT_EQ(header.magic, (std::array<char, 4>{'N', 'X', 'S', 'T'}));
    EXPECT_EQ(le16toh(header.version), storage_header_version);
    EXPECT_EQ(le16toh(header.headerBytes), storage_header_bytes);
    EXPECT_EQ(le64toh(header.plainBytes), plain_bytes);
    EXPECT_EQ(std::string_view(header.codec.data(), 10), "MOCK_CODEC");
    EXPECT_EQ(le32toh(header.chunks[0].plainBytes), payload_slot_bytes);
    EXPECT_EQ(le32toh(header.chunks[0].wireBytesAndRaw), 2u);
    EXPECT_EQ(le32toh(header.chunks[1].plainBytes), block_bytes);
    EXPECT_EQ(le32toh(header.chunks[1].wireBytesAndRaw), storage_raw_flag | block_bytes);
    EXPECT_EQ(object[storage_header_bytes], 0xff);
    EXPECT_EQ(object[storage_header_bytes + 1], 0x31);
    EXPECT_TRUE(std::all_of(object.begin() + storage_header_bytes + 2,
                            object.begin() + raw_offset,
                            [](uint8_t value) { return value == 0xa5; }));
    EXPECT_TRUE(std::all_of(object.begin() + raw_offset,
                            object.begin() + stored_bytes,
                            [](uint8_t value) { return value == 0x42; }));

    std::fill_n(plain.get(), plain_bytes, 0x6a);
    ASSERT_NO_FATAL_FAILURE(
        makeStorage(NIXL_READ, local, stored, request, true, NIXL_XFER_TRACK_SUCCESSES));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, wire_bytes, std::nullopt, true));
    EXPECT_EQ(sender_.control.decodePrepares, 1u);
    EXPECT_EQ(sender_.control.decodePosts, 1u);
    EXPECT_TRUE(std::all_of(plain.get(), plain.get() + payload_slot_bytes, [](uint8_t value) {
        return value == 0x31;
    }));
    EXPECT_TRUE(std::all_of(plain.get() + payload_slot_bytes,
                            plain.get() + plain_bytes,
                            [](uint8_t value) { return value == 0x42; }));
    EXPECT_TRUE(std::all_of(
        object.begin() + stored_bytes, object.end(), [](uint8_t value) { return value == 0xa5; }));

    const auto &transfers = senderTransport_.transfers;
    ASSERT_EQ(transfers.size(), 6u);
    const std::array expected_offsets{
        storage_header_bytes, raw_offset, size_t{0}, size_t{0}, storage_header_bytes, raw_offset};
    const std::array expected_sizes{
        size_t{2}, block_bytes, storage_header_bytes, storage_header_bytes, size_t{2}, block_bytes};
    size_t written = 0, read = 0;
    for (size_t i = 0; i < transfers.size(); ++i) {
        EXPECT_EQ(transfers[i].op, i < 3 ? NIXL_WRITE : NIXL_READ);
        EXPECT_EQ(transfers[i].remoteAddress, stored_addr + expected_offsets[i]);
        EXPECT_EQ(transfers[i].bytes, expected_sizes[i]);
        (i < 3 ? written : read) += transfers[i].bytes;
    }
    EXPECT_EQ(written, wire_bytes);
    EXPECT_EQ(read, wire_bytes);

    nixl_xfer_dlist_t short_plain(DRAM_SEG);
    short_plain.addDesc({plain_addr, block_bytes, 0});
    std::fill_n(plain.get(), block_bytes, 0x53);
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, short_plain, stored, request));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + block_bytes));
    std::memcpy(&header, object.data(), sizeof(header));
    EXPECT_EQ(le64toh(header.plainBytes), block_bytes);
    EXPECT_EQ(le32toh(header.chunks.front().plainBytes), block_bytes);
    EXPECT_EQ(le32toh(header.chunks.front().wireBytesAndRaw), block_bytes);
    EXPECT_TRUE(std::ranges::all_of(std::span(header.chunks).subspan(1), [](const auto &entry) {
        return entry.plainBytes == 0 && entry.wireBytesAndRaw == 0;
    }));
    std::fill_n(plain.get(), block_bytes, 0x6a);
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, short_plain, stored, request));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + block_bytes));
    EXPECT_TRUE(std::ranges::all_of(std::span(plain.get(), block_bytes),
                                    [](uint8_t value) { return value == 0x53; }));

    // The first payload fits, but the raw tail would cross the descriptor boundary.
    std::fill_n(plain.get(), block_bytes, 0x31);
    std::fill(object.begin(), object.end(), 0xa5);
    sender_.control.failEncodePost = sender_.control.encodePosts + 2;
    senderTransport_.transfers.clear();
    nixl_xfer_dlist_t short_store(DRAM_SEG);
    short_store.addDesc({stored_addr, stored_bytes - 1, 0});
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, local, short_store, request));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    EXPECT_EQ(awaitStorage(request), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    ASSERT_EQ(transfers.size(), 1u);
    EXPECT_EQ(transfers.front().remoteAddress, stored_addr + storage_header_bytes);
    EXPECT_EQ(transfers.front().bytes, 2u);
    EXPECT_TRUE(std::all_of(object.begin(),
                            object.begin() + storage_header_bytes,
                            [](uint8_t value) { return value == 0xa5; }));
    EXPECT_TRUE(std::all_of(object.begin() + storage_header_bytes + 2,
                            object.end(),
                            [](uint8_t value) { return value == 0xa5; }));
}

TEST_F(operationsStorageTest, RecordsMixedPayloadAndSkippedGapInBothDirections) {
    ASSERT_NO_FATAL_FAILURE(checkMixedPayloadAndSkippedGap(false));
}

TEST_F(operationsStorageTest, FallsBackToOriginalBytesAfterEncodePollError) {
    ASSERT_NO_FATAL_FAILURE(checkMixedPayloadAndSkippedGap(true));
}

TEST_F(operationsStorageTest, RejectsMalformedHeadersBeforeReadingPayload) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    std::vector<uint8_t> object(storage_header_bytes + block_bytes);
    const auto stored_addr = reinterpret_cast<uintptr_t>(object.data());
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {stored_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    stored.addDesc({stored_addr, object.size(), 0});
    source_.fill(0x31);
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, local, stored, request));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + 2));
    storageHeader valid;
    std::memcpy(&valid, object.data(), sizeof(valid));
    using edit_t = void (*)(storageHeader &);
    const std::array<edit_t, 9> edits{
        [](storageHeader &h) { h.magic[0] = '?'; },
        [](storageHeader &h) { h.version = htole16(storage_header_version + 1); },
        [](storageHeader &h) { h.headerBytes = htole16(aligned_storage_header_bytes); },
        [](storageHeader &h) { h.plainBytes = htole64(block_bytes + 1); },
        [](storageHeader &h) { h.chunks[0].wireBytesAndRaw = htole32(storage_raw_flag | 2); },
        [](storageHeader &h) { h.codec[0] = '?'; },
        [](storageHeader &h) { h.chunks[1].wireBytesAndRaw = htole32(1); },
        [](storageHeader &h) { h.chunks[0] = {}; },
        nullptr, // Keep a valid header and truncate only the declared extent.
    };
    source_.fill(0x6a);
    for (size_t i = 0; i < edits.size(); ++i) {
        SCOPED_TRACE(i);
        auto broken = valid;
        nixl_xfer_dlist_t extent(DRAM_SEG);
        if (edits[i]) {
            edits[i](broken);
            extent.addDesc(stored[0]);
        } else {
            extent.addDesc({stored_addr, storage_header_bytes + 1, 0});
        }
        std::memcpy(object.data(), &broken, sizeof(broken));
        senderTransport_.transfers.clear();
        ASSERT_NO_FATAL_FAILURE(
            makeStorage(NIXL_READ, local, extent, request, false, NIXL_XFER_TRACK_ERRORS));
        ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
        EXPECT_EQ(awaitStorage(request), NIXL_ERR_INVALID_PARAM);
        nixl_xfer_entry_events_t events;
        EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(sender_.operations->getXferStatus(request, events), NIXL_ERR_INVALID_PARAM);
        ASSERT_EQ(events.size(), 1u);
        EXPECT_EQ(events.front().index, 0u);
        EXPECT_EQ(events.front().status, NIXL_ERR_INVALID_PARAM);
        EXPECT_TRUE(std::holds_alternative<std::monostate>(events.front().data));
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
        ASSERT_EQ(senderTransport_.transfers.size(), 1u);
        EXPECT_EQ(senderTransport_.transfers[0].bytes, storage_header_bytes);
        EXPECT_EQ(sender_.control.decodePosts, 0u);
        EXPECT_TRUE(std::ranges::all_of(source_, [](uint8_t value) { return value == 0x6a; }));
    }
    std::memcpy(object.data(), &valid, sizeof(valid));
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, local, stored, request));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + 2));
    EXPECT_EQ(sender_.control.decodePosts, 1u);
    EXPECT_EQ(source_.front(), 0x31);
}

TEST_F(operationsStorageTest, InvalidEncodedSizeFailsBeforePayloadWrite) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    std::vector<uint8_t> object(storage_header_bytes + block_bytes, 0xa5);
    const auto stored_addr = reinterpret_cast<uintptr_t>(object.data());
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {stored_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    stored.addDesc({stored_addr, object.size(), 0});
    source_.fill(0x31);
    for (const size_t reported : {size_t{0}, block_bytes + 1}) {
        SCOPED_TRACE(reported);
        senderTransport_.transfers.clear();
        senderTransport_.notifications.clear();
        std::ranges::fill(object, 0xa5);
        sender_.control.reportedEncodedBytes = reported;
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, local, stored, request));
        ASSERT_EQ(sender_.operations->postXferReq(request, nixl_blob_t{"stored"}), NIXL_IN_PROG);
        EXPECT_EQ(awaitStorage(request), NIXL_ERR_BACKEND);
        EXPECT_TRUE(senderTransport_.transfers.empty());
        EXPECT_TRUE(senderTransport_.notifications.empty());
        EXPECT_EQ(sender_.control.decodePosts, 0u);
        EXPECT_TRUE(std::ranges::all_of(object, [](uint8_t byte) { return byte == 0xa5; }));
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

        sender_.control.reportedEncodedBytes.reset();
        ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, local, stored, request));
        ASSERT_NO_FATAL_FAILURE(
            completeStorage(request, storage_header_bytes + 2, nixl_blob_t{"stored"}));
        EXPECT_EQ(senderTransport_.notifications, (std::vector<nixl_blob_t>{"stored"}));
        EXPECT_EQ(object[storage_header_bytes], 0xff);
        EXPECT_EQ(object[storage_header_bytes + 1], 0x31);
        EXPECT_TRUE(
            std::ranges::equal(storage_magic, std::span(object).first(storage_magic.size())));
    }
}

void
operationsStorageTest::checkAllRawTelemetry(bool capture) {
    env_.unsetVar("NIXL_TELEMETRY_ENABLE");
    sender_.nativeCapture = !capture;
    sender_.operationsCapture = capture;
    sender_.control.failEncodePost = 1;
    const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());

    constexpr size_t extent = storage_header_bytes + block_bytes;
    std::vector<uint8_t> object(extent, 0xa5);
    const auto object_addr = reinterpret_cast<uintptr_t>(object.data());
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {object_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    stored.addDesc({object_addr, extent, 0});
    source_.fill(0x31);

    for (const auto op : {NIXL_WRITE, NIXL_READ}) {
        SCOPED_TRACE(op);
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_NO_FATAL_FAILURE(makeStorage(op, local, stored, request));
        nixl_xfer_telem_t telemetry{};
        telemetry.totalBytes = 17;
        EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_ERR_NOT_POSTED);
        EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry),
                  capture ? NIXL_ERR_NOT_POSTED : NIXL_ERR_NO_TELEMETRY);
        EXPECT_EQ(telemetry.totalBytes, 17u);
        ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
        EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
        EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry),
                  capture ? NIXL_IN_PROG : NIXL_ERR_NO_TELEMETRY);
        EXPECT_EQ(telemetry.totalBytes, 17u);
        ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
        EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry),
                  capture ? NIXL_SUCCESS : NIXL_ERR_NO_TELEMETRY);
        if (capture) {
            EXPECT_EQ(telemetry.descCount, 1u);
            EXPECT_EQ(telemetry.totalBytes, extent);
        } else {
            EXPECT_EQ(telemetry.totalBytes, 17u);
        }
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
        if (op == NIXL_WRITE) {
            source_.fill(0xa5);
        }
    }
    EXPECT_EQ(sender_.control.decodePrepares, 0u);
    EXPECT_TRUE(std::equal(
        source_.begin(), source_.begin() + block_bytes, object.begin() + storage_header_bytes));
    EXPECT_EQ(source_.front(), 0x31);
}

TEST_F(operationsStorageTest, DisabledTelemetryTakesPrecedenceOverRequestStatus) {
    ASSERT_NO_FATAL_FAILURE(checkAllRawTelemetry(false));
}

TEST_F(operationsStorageTest, CapturesAllRawTransfersWithNativeCaptureDisabled) {
    ASSERT_NO_FATAL_FAILURE(checkAllRawTelemetry(true));
}

TEST_F(operationsStorageTest, WaitsForHeaderSlotAndReusesItBeforeReleasingEarlierRequest) {
    constexpr size_t count = storage_header_slots + 1;
    // Keep the mock decoder's admission limit above the load in this header-pool test.
    sender_.control.decodeLimit = count;
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    constexpr size_t extent = storage_header_bytes + block_bytes;
    constexpr size_t plain_bytes = count * block_bytes;
    alignas(64) std::array<uint8_t, plain_bytes> plaintext{};
    plaintext.fill(0x31);
    std::vector<uint8_t> objects(count * extent, 0xa5);
    const auto input_addr = address(plaintext);
    const auto object_addr = reinterpret_cast<uintptr_t>(objects.data());
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, {input_addr, plaintext.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {object_addr, objects.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());

    auto &mock = senderTransport_;
    for (const auto op : {NIXL_WRITE, NIXL_READ}) {
        SCOPED_TRACE(op);
        mock.transfers.clear();
        mock.notifications.clear();
        if (op == NIXL_READ) {
            plaintext.fill(0x6a);
        }
        std::array<nixlOperationsXferReqH *, count> requests{};
        for (size_t i = 0; i < count; ++i) {
            mock.blocked[object_addr + i * extent] = NIXL_IN_PROG;
        }
        const auto post = [&](size_t i, const std::optional<nixl_blob_t> &notif = std::nullopt) {
            nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
            local.addDesc({input_addr + i * block_bytes, block_bytes, 0});
            stored.addDesc({object_addr + i * extent, extent, 0});
            ASSERT_NO_FATAL_FAILURE(makeStorage(op, local, stored, requests[i]));
            ASSERT_EQ(sender_.operations->postXferReq(requests[i], notif), NIXL_IN_PROG);
        };
        for (size_t i = 0; i < storage_header_slots; ++i) {
            ASSERT_NO_FATAL_FAILURE(post(i));
        }
        const auto headers = [&] {
            return static_cast<size_t>(std::ranges::count(
                mock.transfers, storage_header_bytes, &recordedStorageTransfer::bytes));
        };
        ASSERT_TRUE(progressStorageUntil(requests.front(),
                                         [&] { return headers() == storage_header_slots; }));
        EXPECT_TRUE(std::ranges::none_of(mock.transfers, [](const auto &transfer) {
            return transfer.bytes == storage_header_bytes && transfer.released;
        }));
        const auto admitted = mock.transfers.size();
        const auto encode_posts = sender_.control.encodePosts.load();
        const auto encode_prepares = sender_.control.encodePrepares.load();
        ASSERT_NO_FATAL_FAILURE(post(storage_header_slots, nixl_blob_t{"waiter completed"}));
        auto *const waiter = requests.back();
        for (size_t i = 0; i < 3; ++i) {
            EXPECT_EQ(sender_.operations->getXferStatus(waiter), NIXL_IN_PROG);
        }
        EXPECT_EQ(mock.transfers.size(), admitted);
        EXPECT_EQ(sender_.control.encodePosts, encode_posts);
        EXPECT_EQ(sender_.control.encodePrepares, encode_prepares);
        EXPECT_TRUE(mock.notifications.empty());

        mock.blocked[object_addr] = NIXL_SUCCESS;
        const auto waiter_addr = object_addr + storage_header_slots * extent;
        ASSERT_TRUE(progressStorageUntil(waiter, [&] {
            return std::ranges::any_of(mock.transfers, [&](const auto &transfer) {
                return transfer.remoteAddress == waiter_addr &&
                    transfer.bytes == storage_header_bytes;
            });
        }));
        EXPECT_EQ(sender_.operations->getXferStatus(waiter), NIXL_IN_PROG);
        ASSERT_EQ(awaitStorage(requests.front()), NIXL_SUCCESS);
        EXPECT_TRUE(mock.notifications.empty());
        mock.blocked[waiter_addr] = NIXL_SUCCESS;
        ASSERT_EQ(awaitStorage(waiter), NIXL_SUCCESS);
        EXPECT_EQ(mock.notifications, (std::vector<nixl_blob_t>{"waiter completed"}));

        mock.blocked.clear();
        for (auto *request : requests) {
            EXPECT_EQ(awaitStorage(request), NIXL_SUCCESS);
            EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
        }
        EXPECT_EQ(headers(), count);
        EXPECT_TRUE(std::ranges::all_of(mock.transfers, &recordedStorageTransfer::released));
        EXPECT_EQ(mock.notifications, (std::vector<nixl_blob_t>{"waiter completed"}));
        if (op == NIXL_WRITE) {
            for (size_t i = 0; i < count; ++i) {
                EXPECT_EQ(objects[i * extent + storage_header_bytes], 0xff);
                EXPECT_EQ(objects[i * extent + storage_header_bytes + 1], 0x31);
                EXPECT_EQ(objects[(i + 1) * extent - 1], 0xa5);
            }
        }
    }
    EXPECT_EQ(sender_.control.decodePosts, count);
    EXPECT_EQ(sender_.control.decodeRefusals, 0u);
    EXPECT_TRUE(std::ranges::all_of(plaintext, [](uint8_t byte) { return byte == 0x31; }));
}

TEST_F(operationsStorageTest, OverflowReturnsTerminalErrorAndReleasesLeases) {
    ASSERT_NO_FATAL_FAILURE(createStoragePeers());
    constexpr size_t extent = storage_header_bytes + block_bytes;
    std::vector<uint8_t> object(2 * extent, 0xa5);
    const auto stored_addr = reinterpret_cast<uintptr_t>(object.data());
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {stored_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(DRAM_SEG), short_store(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    short_store.addDesc({stored_addr, storage_header_bytes + 1, 0});
    stored.addDesc({stored_addr, extent, 0});
    source_.fill(0x31);

    // Cycle beyond the header pool capacity with a failure after encoding.
    for (size_t i = 0; i <= storage_header_slots; ++i) {
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, local, short_store, request));
        ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
        if (i == 0) {
            sender_.control.holdEncode = 1;
            EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
            EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
            EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
            EXPECT_EQ(sender_.operations->postXferReq(request), NIXL_ERR_REPOST_ACTIVE);
            sender_.control.holdEncode = 0;
        }
        ASSERT_EQ(awaitStorage(request), NIXL_ERR_INVALID_PARAM);
        ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    }
    EXPECT_TRUE(std::ranges::all_of(object, [](uint8_t value) { return value == 0xa5; }));

    local.addDesc({address(source_) + block_bytes, block_bytes, 0});
    stored.addDesc({stored_addr + extent, extent, 0});
    nixlOperationsXferReqH *request = nullptr;
    auto args = storageOptions(NIXL_WRITE);
    args.notif = "creation";
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, stored, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request, nixl_blob_t{"published"}), NIXL_IN_PROG);
    ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
    nixl_xfer_telem_t telemetry{};
    ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
    EXPECT_EQ(telemetry.totalBytes, 2 * (storage_header_bytes + 2));
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    nixl_notifs_t messages;
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    do {
        ASSERT_EQ(target_.agent->getNotifs(messages), NIXL_SUCCESS);
        if (!messages.empty()) {
            break;
        }
        std::this_thread::sleep_for(1ms);
    } while (std::chrono::steady_clock::now() < deadline);
    EXPECT_EQ(messages[sender_name], (std::vector<nixl_blob_t>{"published"}));
    EXPECT_EQ(object[storage_header_bytes], 0xff);
    EXPECT_EQ(object[storage_header_bytes + 1], 0x31);
    EXPECT_EQ(object[extent + storage_header_bytes], 0xff);
    EXPECT_EQ(object[extent + storage_header_bytes + 1], 0x31);
    source_.fill(0x6a);

    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, local, stored, request));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, 2 * (storage_header_bytes + 2)));
    EXPECT_TRUE(std::all_of(source_.begin(), source_.begin() + 2 * block_bytes, [](uint8_t value) {
        return value == 0x31;
    }));
}

TEST_F(operationsStorageTest, RecreatesPreparedStorageHandlesAfterMetadataReload) {
    ASSERT_NO_FATAL_FAILURE(createStoragePeers());
    constexpr size_t extent = storage_header_bytes + block_bytes;
    std::vector<uint8_t> original(extent, 0xa5), replacement(extent, 0x6a);
    const nixlBasicDesc old_object{reinterpret_cast<uintptr_t>(original.data()), extent, 0};
    const nixlBasicDesc new_object{reinterpret_cast<uintptr_t>(replacement.data()), extent, 0};
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, old_object, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    source_.fill(0x31);

    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    stored.addDesc(old_object);
    nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
    ASSERT_EQ(sender_.operations->prepXferDlist(local, local_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->prepXferDlist(target_name, stored, remote_list), NIXL_SUCCESS);
    const std::array indices{0};
    const auto args = storageOptions(NIXL_WRITE);
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(sender_.operations->makeXferReq(
                  NIXL_WRITE, local_list, indices, remote_list, indices, request, &args),
              NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->getXferStatus(request), NIXL_ERR_NOT_POSTED);

    ASSERT_EQ(sender_.agent->invalidateRemoteMD(target_name), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(remote_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(local_list), NIXL_SUCCESS);
    nixl_reg_dlist_t registration(DRAM_SEG);
    registration.addDesc(nixlBlobDesc(old_object, {}));
    ASSERT_EQ(target_.agent->deregisterMem(registration), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, new_object, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(loadPeer(sender_, target_, target_name));

    stored[0] = new_object;
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, local, stored, request, true));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + 2));
    EXPECT_TRUE(std::ranges::all_of(original, [](uint8_t value) { return value == 0xa5; }));
    EXPECT_EQ(replacement[storage_header_bytes + 1], 0x31);

    source_.fill(0x6a);
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, local, stored, request, true));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + 2));
    EXPECT_TRUE(std::all_of(source_.begin(), source_.begin() + block_bytes, [](uint8_t value) {
        return value == 0x31;
    }));
}

TEST_F(operationsStorageTest, DefaultCodecMustAdvertiseLosslessDecode) {
    sender_.supportedOps = "compress_lossless";
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
    ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, false, false));
    // Install a test codec in the lossless default slot with an encode-only instance.
    sender_.operations = std::make_unique<nixlOperationsAgent>(nixlOperationsAgentConfig{
        .agent = sender_.agent.get(), .backends = {{"NVCOMP", sender_.codec}}});

    std::vector<uint8_t> object(storage_header_bytes + block_bytes);
    const nixlBasicDesc input{address(source_), block_bytes, 0};
    const nixlBasicDesc extent{reinterpret_cast<uintptr_t>(object.data()), object.size(), 0};
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, input, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, extent, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc(input);
    stored.addDesc(extent);

    nixlOperationsXferReqH *request = nullptr;
    nixl_operations_opt_args_t args;
    args.ops = {nixl::ops::compression::op_compress_lossless_t{}, nixl::ops::op_xfer_t{}};
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, stored, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    args.ops = {nixl::ops::op_xfer_t{}, nixl::ops::compression::op_decompress_lossless_t{}};
    EXPECT_EQ(
        sender_.operations->createXferReq(NIXL_READ, local, stored, target_name, request, &args),
        NIXL_ERR_NOT_SUPPORTED);
    EXPECT_EQ(request, nullptr);
    EXPECT_EQ(sender_.control.decodePrepares, 0u);
}

#ifdef HAVE_POSIX_OPERATIONS_TEST
void
operationsStorageTest::transferPosixStoredObject(nixl_xfer_op_t op, const char *path) {
    ucxTls_.addVar("UCX_TLS", "self,tcp,cuda_copy");
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
    nixlBackendH *posix = nullptr;
    ASSERT_EQ(sender_.agent->createBackend("POSIX", {}, posix), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(attachPeer(sender_));

    const bool write = op == NIXL_WRITE;
    const auto close_file = [](FILE *file) { std::fclose(file); };
    const std::unique_ptr<FILE, decltype(close_file)> file(std::fopen(path, write ? "w+b" : "rb"),
                                                           close_file);
    ASSERT_NE(file, nullptr) << path;
    const int fd = fileno(file.get());
    constexpr size_t file_bytes = aligned_storage_header_bytes + storage_file_alignment;
    constexpr uint8_t plaintext = 0x31;
    if (write) {
        ASSERT_EQ(ftruncate(fd, file_bytes), 0);
    }
    const nixlBasicDesc extent{0, file_bytes, static_cast<uint64_t>(fd)};
    const nixlBasicDesc buffer{address(source_), block_bytes, 0};
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, extent, FILE_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, buffer, DRAM_SEG));

    nixl_xfer_dlist_t local(DRAM_SEG), stored(FILE_SEG);
    local.addDesc(buffer);
    stored.addDesc(extent);
    source_.fill(0x6a);
    if (write) {
        std::fill_n(source_.begin(), block_bytes, plaintext);
    }
    const auto args = storageOptions(op);
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(sender_.operations->createXferReq(op, local, stored, sender_name, request, &args),
              NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, file_bytes));

    if (write) {
        storageHeader header;
        ASSERT_EQ(pread(fd, &header, sizeof(header), 0), static_cast<ssize_t>(sizeof(header)));
        EXPECT_EQ(header.magic, storage_magic);
        EXPECT_EQ(le16toh(header.version), storage_header_version);
        EXPECT_EQ(le16toh(header.headerBytes), aligned_storage_header_bytes);
        EXPECT_EQ(le64toh(header.plainBytes), block_bytes);
        EXPECT_EQ(le32toh(header.chunks[0].wireBytesAndRaw), 2u);
        EXPECT_EQ(sender_.control.encodePosts, 1u);
    } else {
        EXPECT_EQ(sender_.control.decodePosts, 1u);
        EXPECT_TRUE(std::ranges::all_of(std::span(source_).first(block_bytes),
                                        [](uint8_t value) { return value == plaintext; }));
    }
    resetPeers();
}

TEST_F(operationsStorageTest, PosixStorageUsesFixedLayoutAndKeepsRawExact) {
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
    nixlBackendH *posix = nullptr;
    ASSERT_EQ(sender_.agent->createBackend("POSIX", {}, posix), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(attachPeer(sender_));

    const auto close_file = [](FILE *file) { std::fclose(file); };
    const std::unique_ptr<FILE, decltype(close_file)> file(std::tmpfile(), close_file);
    ASSERT_NE(file, nullptr);
    const auto fd = fileno(file.get());
    constexpr size_t base = storage_file_alignment + 3;
    constexpr size_t capacity = aligned_storage_header_bytes + storage_file_alignment;
    std::vector<uint8_t> contents(base + capacity + storage_file_alignment, 0xa5);
    ASSERT_EQ(pwrite(fd, contents.data(), contents.size(), 0),
              static_cast<ssize_t>(contents.size()));
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {0, contents.size(), static_cast<uint64_t>(fd)}, FILE_SEG));
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    nixl_xfer_dlist_t local(DRAM_SEG), stored(FILE_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    stored.addDesc({base, capacity, static_cast<uint64_t>(fd)});
    nixlOperationsXferReqH *request = nullptr;
    const auto create = [&](nixl_xfer_op_t op, const nixl_xfer_dlist_t &extent) {
        auto args = storageOptions(op);
        args.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
        ASSERT_EQ(sender_.operations->createXferReq(op, local, extent, sender_name, request, &args),
                  NIXL_SUCCESS);
    };
    const auto payload = base + aligned_storage_header_bytes;
    source_.fill(0x42);
    ASSERT_NO_FATAL_FAILURE(create(NIXL_WRITE, stored));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, capacity, std::nullopt, true));

    // Unspecified nonzero tail bytes do not affect decoding.
    std::vector<uint8_t> stale(storage_file_alignment - 2, 0x5d);
    ASSERT_EQ(pwrite(fd, stale.data(), stale.size(), payload + 2),
              static_cast<ssize_t>(stale.size()));
    source_.fill(0x6a);
    ASSERT_NO_FATAL_FAILURE(create(NIXL_READ, stored));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, capacity, std::nullopt, true));
    EXPECT_EQ(source_[0], 0x42);
    EXPECT_EQ(source_[block_bytes], 0x6a);

    source_.fill(0x31);
    ASSERT_NO_FATAL_FAILURE(create(NIXL_WRITE, stored));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, capacity, std::nullopt, true));
    ASSERT_EQ(pread(fd, contents.data(), contents.size(), 0),
              static_cast<ssize_t>(contents.size()));
    storageHeader header;
    std::memcpy(&header, contents.data() + base, sizeof(header));
    EXPECT_EQ(le16toh(header.version), storage_header_version);
    EXPECT_EQ(le16toh(header.headerBytes), aligned_storage_header_bytes);
    EXPECT_EQ(le32toh(header.chunks[0].wireBytesAndRaw), 2u);
    EXPECT_EQ(contents[payload], 0xff);
    EXPECT_EQ(contents[payload + 1], 0x31);
    constexpr auto is_zero = [](uint8_t byte) { return byte == 0; };
    constexpr auto is_guard = [](uint8_t byte) { return byte == 0xa5; };
    EXPECT_TRUE(std::ranges::all_of(std::span(contents).first(base), is_guard));
    EXPECT_TRUE(std::ranges::all_of(
        std::span(contents).subspan(base + storage_header_bytes,
                                    aligned_storage_header_bytes - storage_header_bytes),
        is_zero));
    EXPECT_TRUE(std::ranges::all_of(std::span(contents).subspan(base + capacity), is_guard));

    nixl_xfer_dlist_t larger_extent(FILE_SEG);
    larger_extent.addDesc({base, capacity + 1, static_cast<uint64_t>(fd)});
    source_.fill(0x6a);
    ASSERT_NO_FATAL_FAILURE(create(NIXL_READ, larger_extent));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, capacity, std::nullopt, true));
    EXPECT_EQ(source_[0], 0x31);
    EXPECT_EQ(source_[block_bytes], 0x6a);

    nixl_xfer_dlist_t short_extent(FILE_SEG);
    short_extent.addDesc({base, capacity - 1, static_cast<uint64_t>(fd)});
    for (const auto op : {NIXL_WRITE, NIXL_READ}) {
        ASSERT_NO_FATAL_FAILURE(create(op, short_extent));
        ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
        EXPECT_EQ(awaitStorage(request), NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    }

    sender_.control.failAllEncodePosts = true;
    const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");
    source_.fill(0x37);
    // Preserve the padding guard: the exact raw transfer must not copy past the source.
    ASSERT_EQ(pwrite(fd, contents.data(), contents.size(), 0),
              static_cast<ssize_t>(contents.size()));
    std::vector<uint8_t> tail(storage_file_alignment - block_bytes, 0xa5);
    ASSERT_EQ(pwrite(fd, tail.data(), tail.size(), payload + block_bytes),
              static_cast<ssize_t>(tail.size()));
    ASSERT_NO_FATAL_FAILURE(create(NIXL_WRITE, stored));
    ASSERT_NO_FATAL_FAILURE(
        completeStorage(request, aligned_storage_header_bytes + block_bytes, std::nullopt, true));
    ASSERT_EQ(pread(fd, tail.data(), tail.size(), payload + block_bytes),
              static_cast<ssize_t>(tail.size()));
    EXPECT_TRUE(std::ranges::all_of(tail, is_guard));
    source_.fill(0x6a);
    ASSERT_NO_FATAL_FAILURE(create(NIXL_READ, stored));
    ASSERT_NO_FATAL_FAILURE(
        completeStorage(request, aligned_storage_header_bytes + block_bytes, std::nullopt, true));
    EXPECT_TRUE(std::ranges::all_of(std::span(source_).first(block_bytes),
                                    [](auto byte) { return byte == 0x37; }));
    EXPECT_EQ(source_[block_bytes], 0x6a);

    const uint16_t compact_bytes = htole16(storage_header_bytes);
    ASSERT_EQ(
        pwrite(
            fd, &compact_bytes, sizeof(compact_bytes), base + offsetof(storageHeader, headerBytes)),
        static_cast<ssize_t>(sizeof(compact_bytes)));
    source_.fill(0x6a);
    ASSERT_NO_FATAL_FAILURE(create(NIXL_READ, stored));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    EXPECT_EQ(awaitStorage(request), NIXL_ERR_INVALID_PARAM);
    EXPECT_TRUE(std::ranges::all_of(source_, [](auto byte) { return byte == 0x6a; }));
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsStorageTest, PosixStorageBatchesUnequalFileExtents) {
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
    nixlBackendH *posix = nullptr;
    ASSERT_EQ(sender_.agent->createBackend("POSIX", {}, posix), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(attachPeer(sender_));

    const auto close_file = [](FILE *file) { std::fclose(file); };
    const std::unique_ptr<FILE, decltype(close_file)> file(std::tmpfile(), close_file);
    ASSERT_NE(file, nullptr);
    const int fd = fileno(file.get());
    constexpr size_t extent = aligned_storage_header_bytes + storage_file_alignment;
    constexpr size_t count = 3;
    constexpr size_t gap = storage_file_alignment;
    constexpr size_t file_bytes = count * (extent + gap);
    ASSERT_EQ(ftruncate(fd, file_bytes), 0);
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {0, file_bytes, static_cast<uint64_t>(fd)}, FILE_SEG));
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));

    const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");
    sender_.control.failEncodePost = count;
    nixl_xfer_dlist_t local(DRAM_SEG), stored(FILE_SEG);
    constexpr std::array<uint8_t, count> values{0x31, 0x42, 0x37};
    source_.fill(0x6a);
    for (size_t index = 0; index < count; ++index) {
        const auto offset = index * block_bytes + (index == count - 1 ? block_bytes : 0);
        const size_t bytes = index == count - 1 ? block_bytes / 2 : block_bytes;
        local.addDesc({address(source_) + offset, bytes, 0});
        const auto capacity = index == count - 1 ? aligned_storage_header_bytes + bytes : extent;
        stored.addDesc({index * (extent + gap), capacity, static_cast<uint64_t>(fd)});
        std::fill_n(source_.begin() + offset, bytes, values[index]);
    }
    const auto expected = source_;
    for (const auto op : {NIXL_WRITE, NIXL_READ}) {
        SCOPED_TRACE(op);
        auto args = storageOptions(op);
        args.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
        if (op == NIXL_READ) {
            source_.fill(0x6a);
        }
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_EQ(sender_.operations->createXferReq(op, local, stored, sender_name, request, &args),
                  NIXL_SUCCESS);
        ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
        ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
        nixl_xfer_entry_events_t events;
        ASSERT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
        ASSERT_EQ(events.size(), count);
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
        EXPECT_EQ(source_, expected);
        for (size_t index = 0; index < count; ++index) {
            const auto bytes = index == count - 1 ?
                aligned_storage_header_bytes + block_bytes / 2 :
                aligned_storage_header_bytes + storage_file_alignment;
            ASSERT_NO_FATAL_FAILURE(expectStorageBytes(events[index], index, bytes));
            uint8_t guard{};
            ASSERT_EQ(
                pread(fd, &guard, 1, index * (extent + gap) + stored[static_cast<int>(index)].len),
                1);
            EXPECT_EQ(guard, 0);
        }
    }
}

TEST_F(operationsStorageTest, PosixStorageRoundTrip) {
    // POSIX handles the stored extent locally and UCX delivers the completion notification.
    ucxTls_.addVar("UCX_TLS", "self,tcp,cuda_copy");
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
    nixlBackendH *posix = nullptr;
    ASSERT_EQ(sender_.agent->createBackend("POSIX", {}, posix), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(attachPeer(sender_));

    const auto close_file = [](FILE *file) { std::fclose(file); };
    const std::unique_ptr<FILE, decltype(close_file)> file(std::tmpfile(), close_file);
    ASSERT_NE(file, nullptr);
    const auto fd = fileno(file.get());
    constexpr size_t file_bytes = aligned_storage_header_bytes + storage_file_alignment;
    ASSERT_EQ(ftruncate(fd, file_bytes), 0);
    const nixlBasicDesc extent{0, file_bytes, static_cast<uint64_t>(fd)};
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, extent, FILE_SEG));
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    nixl_xfer_dlist_t local(DRAM_SEG), stored(FILE_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    stored.addDesc(extent);
    source_.fill(0x31);

    const auto expect_notification = [&](const nixl_blob_t &expected) {
        nixl_notifs_t messages;
        auto status = NIXL_SUCCESS;
        waitUntil(
            [&] {
                status = sender_.operations->getNotifs(messages);
                return status != NIXL_SUCCESS || !messages.empty();
            },
            5s);
        ASSERT_EQ(status, NIXL_SUCCESS);
        EXPECT_EQ(messages, (nixl_notifs_t{{sender_name, {expected}}}));
        messages.clear();
        ASSERT_EQ(sender_.operations->getNotifs(messages), NIXL_SUCCESS);
        EXPECT_TRUE(messages.empty());
    };

    nixlOperationsXferReqH *request = nullptr;
    auto args = storageOptions(NIXL_WRITE);
    args.notif = "write at creation";
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, stored, sender_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, file_bytes, nixl_blob_t{}));
    storageHeader header;
    ASSERT_EQ(pread(fd, &header, sizeof(header), 0), static_cast<ssize_t>(sizeof(header)));
    EXPECT_EQ(header.magic, storage_magic);
    EXPECT_EQ(le16toh(header.version), storage_header_version);
    EXPECT_EQ(le16toh(header.headerBytes), aligned_storage_header_bytes);
    EXPECT_EQ(le64toh(header.plainBytes), block_bytes);
    EXPECT_EQ(le32toh(header.chunks[0].wireBytesAndRaw), 2u);
    ASSERT_NO_FATAL_FAILURE(expect_notification(""));

    source_.fill(0x6a);
    args = storageOptions(NIXL_READ);
    args.notif = "read decoded";
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_READ, local, stored, sender_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, file_bytes));
    EXPECT_EQ(sender_.control.decodePosts, 1u);
    EXPECT_TRUE(std::all_of(source_.begin(), source_.begin() + block_bytes, [](uint8_t value) {
        return value == 0x31;
    }));
    ASSERT_NO_FATAL_FAILURE(expect_notification("read decoded"));
}

TEST_F(operationsStorageTest, PosixStoredObjectSurvivesWriterExit) {
    constexpr char writer_env[] = "NIXL_TEST_OPS_STORAGE_WRITER";
    constexpr char reader_env[] = "NIXL_TEST_OPS_STORAGE_READER";
    constexpr char writer_marker[] = ".write-complete";
    constexpr char reader_marker[] = ".read-complete";
    const char *write_path = std::getenv(writer_env);
    const char *read_path = std::getenv(reader_env);
    if (write_path || read_path) {
        ASSERT_FALSE(write_path && read_path);
        const bool write = write_path != nullptr;
        const auto *path = write ? write_path : read_path;
        ASSERT_NO_FATAL_FAILURE(transferPosixStoredObject(write ? NIXL_WRITE : NIXL_READ, path));
        if (!HasFailure()) {
            const auto marker_path = std::string(path) + (write ? writer_marker : reader_marker);
            std::ofstream marker(marker_path);
            marker.close();
            ASSERT_TRUE(marker.good()) << marker_path;
        }
        return;
    }

    std::string directory = testing::TempDir() + "/nixl-ops-storage-XXXXXX";
    ASSERT_NE(mkdtemp(directory.data()), nullptr) << std::strerror(errno);
    const auto remove_directory = [](const char *dir) {
        std::error_code error;
        std::filesystem::remove_all(dir, error);
    };
    const std::unique_ptr<char, decltype(remove_directory)> cleanup(directory.data(),
                                                                    remove_directory);
    const auto path = directory + "/object";

    std::vector<std::string> args{
        "nixl_ops_storage",
        "--gtest_filter=operationsStorageTest.PosixStoredObjectSurvivesWriterExit"};
    // Preserve each plugin directory argument exactly as passed to this process.
    std::ifstream cmdline("/proc/self/cmdline", std::ios::binary);
    ASSERT_TRUE(cmdline.is_open());
    for (std::string arg; std::getline(cmdline, arg, '\0');) {
        if (arg.starts_with("--tests_plugin_dirs=")) {
            args.push_back(arg);
        }
    }
    std::vector<char *> argv;
    for (auto &arg : args) {
        argv.push_back(arg.data());
    }
    argv.push_back(nullptr);
    std::vector<std::string> child_env;
    for (char **entry = environ; *entry != nullptr; ++entry) {
        const std::string_view var(*entry);
        if (!var.starts_with("GTEST_") && !var.starts_with("XML_OUTPUT_FILE=") &&
            !var.starts_with("TEST_PREMATURE_EXIT_FILE=")) {
            child_env.emplace_back(var);
        }
    }

    for (const bool write : {true, false}) {
        const char *role = write ? writer_env : reader_env;
        SCOPED_TRACE(role);
        std::string data = std::string(role) + "=" + path;
        std::vector<char *> envp;
        for (auto &var : child_env) {
            envp.push_back(var.data());
        }
        envp.push_back(data.data());
        envp.push_back(nullptr);

        pid_t child{};
        ASSERT_EQ(posix_spawn(&child, "/proc/self/exe", nullptr, nullptr, argv.data(), envp.data()),
                  0);
        int status = 0;
        pid_t waited;
        do {
            waited = waitpid(child, &status, 0);
        } while (waited == -1 && errno == EINTR);
        ASSERT_EQ(waited, child);
        ASSERT_TRUE(WIFEXITED(status)) << status;
        ASSERT_EQ(WEXITSTATUS(status), EXIT_SUCCESS);

        // A skipped child can exit successfully without exercising storage.
        const auto marker_path = path + (write ? writer_marker : reader_marker);
        ASSERT_TRUE(std::filesystem::is_regular_file(marker_path)) << marker_path;
    }
}
#endif

#ifdef HAVE_NVCOMP_OPERATIONS_TEST
TEST_F(operationsStorageTest, ExplicitCodecMustAdvertiseLossyEncode) {
    sender_.control.registerVramOnly = true;
    sender_.supportedOps = "compress_lossy";
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
    ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, false, false));
    nixlBackendH *nvcomp = nullptr;
    ASSERT_EQ(sender_.agent->createBackend("NVCOMP", {}, nvcomp), NIXL_SUCCESS);
    sender_.operations = std::make_unique<nixlOperationsAgent>(
        nixlOperationsAgentConfig{.agent = sender_.agent.get(),
                                  .backends = {{"NVCOMP", nvcomp}, {"MOCK_CODEC", sender_.codec}}});

    int device = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    void *plaintext = nullptr;
    ASSERT_EQ(cudaMalloc(&plaintext, block_bytes), cudaSuccess);
    gpuSource_.reset(plaintext);
    std::vector<uint8_t> object(storage_header_bytes + block_bytes);
    const nixlBasicDesc input{
        reinterpret_cast<uintptr_t>(plaintext), block_bytes, static_cast<uint64_t>(device)};
    const nixlBasicDesc extent{reinterpret_cast<uintptr_t>(object.data()), object.size(), 0};
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, input, VRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, extent, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(VRAM_SEG), stored(DRAM_SEG);
    local.addDesc(input);
    stored.addDesc(extent);

    nixlOperationsXferReqH *request = nullptr;
    auto args = storageOptions(NIXL_WRITE);
    args.ops.front().backendCfg->handle = nvcomp;
    const auto create = [&] {
        return sender_.operations->createXferReq(
            NIXL_WRITE, local, stored, target_name, request, &args);
    };
    ASSERT_EQ(create(), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

    args.ops.front().op = nixl::ops::compression::op_compress_lossy_t{};
    EXPECT_EQ(create(), NIXL_ERR_NOT_SUPPORTED);
    EXPECT_EQ(request, nullptr);

    args.ops.front().backendCfg->handle = sender_.codec;
    ASSERT_EQ(create(), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_EQ(sender_.control.encodePrepares, 0u);
}

void
operationsStorageTest::checkNvcompRoundTrip(nixl_mem_t memory) {
    sender_.nativeCapture = false;
    ASSERT_NO_FATAL_FAILURE(createStoragePeers(true));
    constexpr size_t bytes = 1024 * 1024;
    constexpr size_t capacity = bytes + storage_header_bytes;
    int device = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    const auto device_id = static_cast<uint64_t>(device);
    void *plain = nullptr, *object = nullptr;
    ASSERT_EQ(cudaMalloc(&plain, bytes), cudaSuccess);
    gpuSource_.reset(plain);
    if (memory == VRAM_SEG) {
        ASSERT_EQ(cudaMalloc(&object, capacity), cudaSuccess);
        gpuDestination_.reset(object);
    } else {
        largeDestination_.reset(std::malloc(capacity));
        object = largeDestination_.get();
        ASSERT_NE(object, nullptr);
    }
    const nixlBasicDesc local_desc{reinterpret_cast<uintptr_t>(plain), bytes, device_id};
    const nixlBasicDesc stored_desc{
        reinterpret_cast<uintptr_t>(object), capacity, memory == VRAM_SEG ? device_id : 0};
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, local_desc, VRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, stored_desc, memory));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(VRAM_SEG), stored(memory);
    local.addDesc(local_desc);
    stored.addDesc(stored_desc);
    ASSERT_EQ(cudaMemset(plain, 0x31, bytes), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(
        makeStorage(NIXL_WRITE, local, stored, request, false, NIXL_XFER_TRACK_SUCCESSES));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
    storageHeader header;
    if (memory == VRAM_SEG) {
        ASSERT_EQ(cudaMemcpy(&header, object, sizeof(header), cudaMemcpyDeviceToHost), cudaSuccess);
    } else {
        std::memcpy(&header, object, sizeof(header));
    }
    EXPECT_EQ(le16toh(header.version), storage_header_version);
    EXPECT_EQ(le16toh(header.headerBytes), storage_header_bytes);
    EXPECT_EQ(std::string_view(header.codec.data(), 6), "NVCOMP");
    const auto encoded = le32toh(header.chunks[0].wireBytesAndRaw);
    EXPECT_EQ(encoded & storage_raw_flag, 0u);
    EXPECT_GT(encoded, 0u);
    EXPECT_LT(encoded, bytes);
    nixl_xfer_telem_t telemetry{};
    ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
    EXPECT_EQ(telemetry.totalBytes, storage_header_bytes + encoded);
    nixl_xfer_entry_events_t events;
    ASSERT_EQ(sender_.operations->getXferStatus(request, events), NIXL_SUCCESS);
    ASSERT_EQ(events.size(), 1u);
    ASSERT_NO_FATAL_FAILURE(expectStorageBytes(events.front(), 0, storage_header_bytes + encoded));
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

    ASSERT_EQ(cudaMemset(plain, 0x6a, bytes), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, local, stored, request));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + encoded));
    std::vector<uint8_t> restored(bytes);
    ASSERT_EQ(cudaMemcpy(restored.data(), plain, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::ranges::all_of(restored, [](uint8_t byte) { return byte == 0x31; }));
}

TEST_F(operationsStorageTest, UcxNvcompStorageRoundTrip) {
    ASSERT_NO_FATAL_FAILURE(checkNvcompRoundTrip(VRAM_SEG));
}

TEST_F(operationsStorageTest, UcxNvcompDramStorageRoundTrip) {
    ASSERT_NO_FATAL_FAILURE(checkNvcompRoundTrip(DRAM_SEG));
}
#endif

} // namespace
