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
#include "storage_runtime.h"

#include <endian.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <span>

namespace nixlOperations {
namespace {

    static_assert(payload_slot_count == 8);
    static_assert(symmetric_payload_slots * payload_slot_stride == payload_slot_count);
    static_assert(storage_payload_slots * payload_slot_stride == payload_slot_count);
    static_assert(0 < storage_payload_first_slot &&
                  storage_payload_first_slot < payload_slot_stride);

    constexpr auto decode_batch_wait = std::chrono::microseconds(50);

    class packedRegistration final : public nixl::detail::StorageRegistration {
    public:
        packedRegistration(nixlAgent &agent, nixl_mem_t memory, const nixlBasicDesc &buffer)
            : agent_(agent),
              registration_(memory) {
            registration_.addDesc(nixlBlobDesc{buffer.addr, buffer.len, buffer.devId});
        }

        nixl_status_t
        open() {
            const auto status = agent_.registerMem(registration_);
            registered_ = status == NIXL_SUCCESS;
            return status;
        }

        ~packedRegistration() override {
            if (registered_) {
                agent_.deregisterMem(registration_);
            }
        }

    private:
        nixlAgent &agent_;
        nixl_reg_dlist_t registration_;
        bool registered_ = false;
    };

    bool
    disjoint(const nixl_xfer_dlist_t &descs) {
        std::vector<std::pair<uintptr_t, size_t>> ranges;
        ranges.reserve(descs.descCount());
        for (int i = 0; i < descs.descCount(); ++i) {
            ranges.emplace_back(descs[i].addr, descs[i].len);
        }
        std::ranges::sort(ranges);
        return std::ranges::adjacent_find(ranges, [](const auto &left, const auto &right) {
                   return right.first - left.first < left.second;
               }) == ranges.end();
    }

    size_t
    paddingAfter(size_t end, size_t alignment) {
        return (alignment - end % alignment) % alignment;
    }

    struct storageFormat {
        uint16_t headerBytes;
        size_t alignment;
        bool roundEncoded;

        size_t
        ioBytes(const storageChunk &chunk) const {
            return roundEncoded && !chunk.raw ?
                chunk.wireBytes + paddingAfter(chunk.wireBytes, alignment) :
                chunk.wireBytes;
        }
    };

    storageFormat
    formatFor(nixl_mem_t type) {
        if (type == FILE_SEG) {
            return {aligned_storage_header_bytes, storage_file_alignment, true};
        }
        return {storage_header_bytes, storage_payload_alignment, false};
    }

    bool
    fits(size_t offset, size_t length, size_t extent) {
        return offset <= extent && length <= extent - offset;
    }

    [[nodiscard]] bool
    fullyAdmitted(const storageRequest &request, const storageDescriptor &descriptor) noexcept {
        return descriptor.plainOffset == request.plaintext[descriptor.index].len;
    }

    // The extent check includes transmitted padding and any gap before another chunk.
    bool
    locatePayload(const storageFormat &format,
                  size_t &offset,
                  const storageChunk &chunk,
                  bool more,
                  size_t extent,
                  bool whole_blocks) {
        const auto bytes = format.ioBytes(chunk);
        if (!fits(offset, bytes, extent) ||
            (!chunk.raw && bytes > (whole_blocks ? chunk.plainBytes : payload_slot_bytes))) {
            return false;
        }
        const auto end = offset + bytes;
        const auto gap = more ? paddingAfter(end, format.alignment) : 0;
        if (!fits(end, gap, extent)) {
            return false;
        }
        offset = end + gap;
        return true;
    }

    std::unique_ptr<storageSlot>
    acquire(std::span<bool> slots,
            const nixlBasicDesc &region,
            size_t slot_bytes,
            size_t step,
            size_t first) {
        const auto it = std::ranges::find(slots, false);
        if (it == slots.end()) {
            return nullptr;
        }
        const size_t index = first + step * static_cast<size_t>(it - slots.begin());
        return std::make_unique<storageSlot>(
            *it, nixlBasicDesc{region.addr + index * slot_bytes, slot_bytes, region.devId});
    }

    void
    writeHeader(const storageRequest &request, const storageDescriptor &descriptor) {
        storageHeader header;
        const auto format = formatFor(request.stored.getType());
        header.version = htole16(request.wholeBlocks ? whole_block_storage_header_version :
                                                      storage_header_version);
        header.headerBytes = htole16(format.headerBytes);
        header.plainBytes = htole64(request.plaintext[descriptor.index].len);
        std::ranges::copy(request.codec.type, header.codec.begin());
        for (size_t i = 0; i < descriptor.layout.size(); ++i) {
            const auto &chunk = descriptor.layout[i];
            const auto wire = static_cast<uint32_t>(chunk.wireBytes);
            header.chunks[i] = {htole32(static_cast<uint32_t>(chunk.plainBytes)),
                                htole32(wire | (chunk.raw ? storage_raw_flag : 0))};
        }
        auto *destination = reinterpret_cast<std::byte *>(descriptor.header->slot->buffer.addr);
        std::memcpy(destination, &header, sizeof(header));
        std::memset(destination + sizeof(header), 0, format.headerBytes - sizeof(header));
    }

    [[nodiscard]] nixl_status_t
    readHeader(const storageRequest &request, storageDescriptor &descriptor, uintptr_t address) {
        storageHeader header;
        std::memcpy(&header, reinterpret_cast<const void *>(address), sizeof(header));
        const auto &plain = request.plaintext[descriptor.index];
        const auto &stored = request.stored[descriptor.index];
        const auto format = formatFor(request.stored.getType());
        const auto version = request.wholeBlocks ? whole_block_storage_header_version :
                                                   storage_header_version;
        if (header.magic != storage_magic || le16toh(header.version) != version ||
            le16toh(header.headerBytes) != format.headerBytes ||
            le64toh(header.plainBytes) != plain.len) {
            return NIXL_ERR_INVALID_PARAM;
        }
        const auto codec_end = std::ranges::find(header.codec, '\0');
        if (codec_end == header.codec.begin() || codec_end == header.codec.end()) {
            return NIXL_ERR_INVALID_PARAM;
        }
        const std::string_view stored_codec(header.codec.data(), codec_end - header.codec.begin());
        const auto last = std::ranges::find(header.chunks, 0u, &storedChunk::plainBytes);
        descriptor.layout.reserve(static_cast<size_t>(last - header.chunks.begin()));
        size_t plain_offset = 0;
        size_t payload_offset = format.headerBytes;
        for (const auto &entry : header.chunks) {
            const size_t plain_bytes = le32toh(entry.plainBytes);
            const uint32_t marked_wire = le32toh(entry.wireBytesAndRaw);
            if (plain_offset == plain.len) {
                if (plain_bytes != 0 || marked_wire != 0) {
                    return NIXL_ERR_INVALID_PARAM;
                }
                continue;
            }
            const size_t wire = marked_wire & ~storage_raw_flag;
            const bool raw = (marked_wire & storage_raw_flag) != 0;
            if (plain_bytes == 0 ||
                (request.wholeBlocks ? plain_bytes != request.stride :
                                       plain_bytes > payload_slot_bytes) ||
                !fits(plain_offset, plain_bytes, plain.len) || wire == 0 || wire > plain_bytes ||
                (raw && wire != plain_bytes)) {
                return NIXL_ERR_INVALID_PARAM;
            }
            if (!raw &&
                (stored_codec != request.codec.type ||
                 !meetsGeometry({plain.addr + plain_offset, plain_bytes, plain.devId},
                                request.codec))) {
                return NIXL_ERR_INVALID_PARAM;
            }
            const storageChunk chunk{plain_bytes, wire, raw};
            plain_offset += plain_bytes;
            if (!locatePayload(format,
                               payload_offset,
                               chunk,
                               plain_offset < plain.len,
                               stored.len,
                               request.wholeBlocks)) {
                return NIXL_ERR_INVALID_PARAM;
            }
            descriptor.layout.push_back(chunk);
        }
        return plain_offset == plain.len ? NIXL_SUCCESS : NIXL_ERR_INVALID_PARAM;
    }

    nixlBasicDesc
    subrange(const nixlBasicDesc &desc, size_t offset, size_t length) {
        return {desc.addr + offset, length, desc.devId};
    }

    void
    saveError(storageRequest &request, nixl_status_t status) {
        if (status < NIXL_SUCCESS && request.error == NIXL_SUCCESS) {
            request.error = status;
        }
    }

    size_t
    transferredBytes(const storageFormat &format, const std::vector<storageChunk> &layout) {
        size_t bytes = format.headerBytes;
        for (const auto &chunk : layout) {
            bytes += format.ioBytes(chunk);
        }
        return bytes;
    }

    bool
    progressEncode(storageRequest &request, storagePayload &payload) {
        auto &io = payload.io;
        auto &chunk = payload.chunk;
        if ((io.status != NIXL_IN_PROG && io.status != NIXL_SUCCESS) || chunk.wireBytes != 0) {
            return true;
        }

        const auto post_status = io.status;
        io.status = io.child.pollEncode(*payload.encodeEvents);
        if (io.status == NIXL_IN_PROG) {
            return false;
        }
        if (io.status == NIXL_SUCCESS) {
            chunk.wireBytes = encodedExtent(*payload.encodeEvents, chunk.plainBytes);
            if (chunk.wireBytes == 0) {
                saveError(request, NIXL_ERR_BACKEND);
            }
        } else if (post_status == NIXL_SUCCESS) {
            saveError(request, io.status);
        }
        return true;
    }

} // namespace

nixl_status_t
storageRequest::appendEvents(nixl_status_t status, nixl_xfer_entry_events_t &out) {
    if (!trackFlags) {
        return NIXL_ERR_INVALID_PARAM;
    }
    if (status == NIXL_SUCCESS) {
        while (nextEvent < pairWireBytes.size()) {
            out.push_back(
                {nextEvent, NIXL_SUCCESS, xferEntryEventDataCompression{pairWireBytes[nextEvent]}});
            ++nextEvent;
        }
    } else if (status != NIXL_IN_PROG && status != NIXL_ERR_NOT_POSTED &&
               (trackFlags & NIXL_XFER_TRACK_ERRORS) && nextEvent == 0) {
        out.push_back({0, status});
        ++nextEvent;
    }
    return status;
}

storageSlot::storageSlot(bool &busy, const nixlBasicDesc &buffer) : busy(busy), buffer(buffer) {
    busy = true;
}

storageSlot::~storageSlot() {
    busy = false;
}

bool
storageIo::ready() {
    if (status == NIXL_IN_PROG) {
        status = child.poll();
    }
    return status != NIXL_IN_PROG;
}

storageRuntime::storageRuntime(nixlAgent &agent,
                               const codec_map_t &codecs,
                               const std::string &name,
                               const nixlBasicDesc &host_payload,
                               const nixlBasicDesc &gpu_payload,
                               const nixlBasicDesc &headers)
    : agent_(agent),
      codecs_(codecs),
      name_(name),
      payloads_{host_payload, gpu_payload},
      headers_(headers) {}

storageRuntime::~storageRuntime() {
    if (copyStream_) {
        const deviceScope scope(payloads_[1].devId);
        cudaStreamDestroy(copyStream_);
    }
}

nixl_status_t
storageRuntime::borrowPackedWrite(const storageRequest &request, storagePayload &payload) {
    auto &session = writeSessions_[request.codec.storage];
    if (!session) {
        session = request.codec.storage->openStorageWrite(
            storage_file_alignment,
            [&agent = agent_](nixl_mem_t memory,
                             const nixlBasicDesc &buffer,
                             std::unique_ptr<nixl::detail::StorageRegistration> &registration) {
                auto registered = std::make_unique<packedRegistration>(agent, memory, buffer);
                const auto status = registered->open();
                if (status == NIXL_SUCCESS) {
                    registration = std::move(registered);
                }
                return status;
            });
        if (!session) {
            return NIXL_ERR_NOT_SUPPORTED;
        }
    }
    const auto device = request.plaintext[payload.descriptor.index].devId;
    const auto status = session->borrow(device, payload.packedWrite);
    const auto &loan = payload.packedWrite;
    if (status == NIXL_SUCCESS &&
        (!loan || !validRange(*loan) || loan->len < payload.chunk.plainBytes || loan->devId != device ||
         loan->addr % storage_file_alignment != 0 || loan->addr % request.codec.alignment != 0)) {
        return NIXL_ERR_BACKEND;
    }
    return status;
}

nixl_status_t
storageRuntime::prepare(nixl_xfer_op_t operation,
                        const nixl_xfer_dlist_t &local,
                        const nixl_xfer_dlist_t &remote,
                        const std::string &peer,
                        const nixl::ops::opElement &element,
                        const nixl_operations_opt_args_t &args,
                        storageRequest &request) const {
    if (local.isEmpty() || local.descCount() != remote.descCount() || peer.empty() ||
        (local.getType() != DRAM_SEG && local.getType() != VRAM_SEG)) {
        return NIXL_ERR_INVALID_PARAM;
    }
    if (local.descCount() > 1 && (args.trackFlags & NIXL_XFER_TRACK_ERRORS)) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    const auto status = resolveCodec(codecs_, element, request.codec);
    if (status != NIXL_SUCCESS) {
        return status;
    }
    if (!supportsMemory(codecs_, request.codec, local.getType())) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    if (request.codec.type.size() >= storage_codec_name_bytes) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const auto block = request.codec.storage && remote.getType() == FILE_SEG ?
        request.codec.storage->storageBlockBytes(local.getType()) : 0;
    request.wholeBlocks = block != 0;
    if (request.wholeBlocks &&
        (block >= storage_raw_flag || block % storage_file_alignment != 0 ||
         block % request.codec.alignment != 0 || !disjoint(local))) {
        return NIXL_ERR_INVALID_PARAM;
    }
    request.stride = request.wholeBlocks ? block : chunkStride(request.codec, request.codec);
    const auto &pool = payloads_[memoryIndex(local.getType())];
    if (!request.wholeBlocks && (pool.addr % request.codec.alignment != 0 ||
                                 payload_slot_bytes % request.codec.alignment != 0)) {
        return NIXL_ERR_INVALID_PARAM;
    }
    for (int i = 0; i < local.descCount(); ++i) {
        const auto &plain = local[i];
        const auto &stored = remote[i];
        if (!meetsGeometry(plain, request.codec) || plain.devId != pool.devId ||
            stored.len == 0 ||
            stored.len > std::numeric_limits<uintptr_t>::max() - stored.addr) {
            return NIXL_ERR_INVALID_PARAM;
        }
        if (request.wholeBlocks) {
            if (plain.addr % storage_file_alignment != 0 || plain.len % block != 0 ||
                plain.len / block > max_chunks_per_descriptor ||
                stored.addr % storage_file_alignment != 0) {
                return NIXL_ERR_INVALID_PARAM;
            }
        } else if ((plain.len - 1) / payload_slot_bytes >= max_chunks_per_descriptor ||
                   (operation == NIXL_WRITE && plain.len > payload_slot_bytes &&
                    (request.stride == 0 ||
                     (plain.len - 1) / request.stride >= max_chunks_per_descriptor))) {
            return NIXL_ERR_INVALID_PARAM;
        }
    }
    request.operation = operation;
    if (operation == NIXL_WRITE) {
        request.codec.args.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
    }
    request.trackFlags = args.trackFlags;
    if (request.trackFlags & NIXL_XFER_TRACK_SUCCESSES) {
        request.pairWireBytes.resize(local.descCount());
    }
    request.plaintext = local;
    request.stored = remote;
    request.peer = peer;
    request.transport.customParam = args.customParam;
    request.transport.notif = args.notif;
    if (request.telemetry) {
        request.telemetry->descCount = local.descCount();
    }
    return NIXL_SUCCESS;
}

nixl_status_t
storageRuntime::start(storageRequest &request, const std::optional<nixl_blob_t> &notif) const {
    if (request.telemetry) {
        request.telemetry->startTime = std::chrono::steady_clock::now();
    }
    const auto extra = request.isFileRead() ? storage_read_header_batch_size : 1;
    request.descriptors.reserve(std::min(request.payloadEntries().size() + extra,
                                         static_cast<size_t>(request.stored.descCount())));
    if (request.operation == NIXL_WRITE) {
        request.pendingHeaders.reserve(
            std::min(storage_header_slots, static_cast<size_t>(request.stored.descCount())));
    }
    if (notif) {
        request.transport.notif = notif;
    }
    if (request.telemetry) {
        request.telemetry->postDuration = std::chrono::duration_cast<chrono_period_us_t>(
            std::chrono::steady_clock::now() - request.telemetry->startTime);
    }
    return NIXL_IN_PROG;
}

void
storageRuntime::open(storageRequest &request) {
    if (request.opened == request.stored.descCount() ||
        request.descriptors.size() == request.payloadEntries().size() + 1) {
        return;
    }
    const auto &stored = request.stored[request.opened];
    const auto format = formatFor(request.stored.getType());
    if (stored.len < format.headerBytes) {
        saveError(request, NIXL_ERR_INVALID_PARAM);
        return;
    }
    auto slot = acquire(headerSlots_, headers_, storage_header_slot_bytes, 1, 0);
    if (slot) {
        auto descriptor = std::make_unique<storageDescriptor>(request.opened, format.headerBytes);
        if (request.operation == NIXL_WRITE) {
            const auto bytes = request.plaintext[descriptor->index].len;
            const auto chunks = request.wholeBlocks ? bytes / request.stride :
                bytes <= payload_slot_bytes       ? 1 :
                                                     1 + (bytes - 1) / request.stride;
            descriptor->layout.reserve(chunks);
        }
        descriptor->header = std::make_unique<storageHeaderWork>(agent_);
        descriptor->header->slot = std::move(slot);
        request.descriptors.push_back(std::move(descriptor));
        ++request.opened;
        if (request.operation == NIXL_READ) {
            auto &opened = *request.descriptors.back();
            transferHeader(request, opened, *opened.header, false);
        }
    }
}

void
storageRuntime::openReadBatch(storageRequest &request) {
    if (request.readBatch || request.opened == request.stored.descCount()) {
        return;
    }
    const auto &first = request.stored[request.opened];
    if (first.len < aligned_storage_header_bytes) {
        saveError(request, NIXL_ERR_INVALID_PARAM);
        return;
    }
    auto slot = acquire(headerSlots_, headers_, storage_header_slot_bytes, 1, 0);
    if (!slot) {
        return;
    }

    auto &batch = request.readBatch.emplace(agent_, request.opened);
    auto &work = batch.work;
    work.slot = std::move(slot);
    nixl_xfer_dlist_t local(DRAM_SEG), remote(FILE_SEG);
    for (size_t i = 0; i < storage_read_header_batch_size; ++i) {
        const int index = batch.first + static_cast<int>(i);
        if (index == request.stored.descCount()) {
            break;
        }
        const auto &stored = request.stored[index];
        if (stored.len < aligned_storage_header_bytes) {
            break;
        }
        const auto offset = i * aligned_storage_header_bytes;
        local.addDesc(subrange(work.slot->buffer, offset, aligned_storage_header_bytes));
        remote.addDesc(subrange(stored, 0, aligned_storage_header_bytes));
    }

    auto opts = request.transport;
    opts.notif.reset();
    batch.count = local.descCount();
    auto &io = work.io;
    io.status = io.child.prepare(NIXL_READ, local, remote, request.peer, opts);
    if (io.status != NIXL_SUCCESS && batch.count > 1) {
        // Core requires one backend to cover every pair. Keep the individual path
        // when a batch cannot be prepared. The failed preparation posted no I/O.
        batch.count = 1;
        io.status = io.child.prepare(
            NIXL_READ, DRAM_SEG, local[0], FILE_SEG, remote[0], request.peer, opts);
    }
    if (io.status == NIXL_SUCCESS) {
        io.status = io.child.post();
    }
    saveError(request, io.status);
    work.bytes = batch.count * aligned_storage_header_bytes;
    request.opened += batch.count;
}

void
storageRuntime::transferHeader(storageRequest &request,
                               const storageDescriptor &descriptor,
                               storageHeaderWork &header,
                               bool notify) {
    auto opts = request.transport;
    if (!notify) {
        opts.notif.reset();
    }
    const auto &stored = request.stored[descriptor.index];
    header.bytes = formatFor(request.stored.getType()).headerBytes;
    auto &io = header.io;
    io.status = io.child.prepare(request.operation,
                                 DRAM_SEG,
                                 subrange(header.slot->buffer, 0, header.bytes),
                                 request.stored.getType(),
                                 subrange(stored, 0, header.bytes),
                                 request.peer,
                                 opts);
    if (io.status == NIXL_SUCCESS) {
        io.status = io.child.post();
    }
    saveError(request, io.status);
}

void
storageRuntime::progressHeaders(storageRequest &request) {
    const auto completed = [&request](storageHeaderWork &header) {
        if (!header.io.ready()) {
            return false;
        }
        saveError(request, header.io.status);
        if (header.io.child.close() != NIXL_SUCCESS) {
            return false;
        }
        if (request.telemetry && header.io.status == NIXL_SUCCESS) {
            request.telemetry->totalBytes += header.bytes;
        }
        return true;
    };
    if (request.operation == NIXL_WRITE) {
        std::erase_if(request.pendingHeaders,
                      [&completed](const auto &header) { return completed(*header); });
        return;
    }
    if (request.isFileRead()) {
        if (request.readBatch && completed(request.readBatch->work)) {
            const auto &batch = *request.readBatch;
            constexpr auto header_bytes = aligned_storage_header_bytes;
            for (int i = 0; i < batch.count && request.error == NIXL_SUCCESS; ++i) {
                auto descriptor =
                    std::make_unique<storageDescriptor>(batch.first + i, header_bytes);
                const auto offset = static_cast<size_t>(i) * header_bytes;
                const auto address = batch.work.slot->buffer.addr + offset;
                saveError(request, readHeader(request, *descriptor, address));
                request.descriptors.push_back(std::move(descriptor));
            }
            request.readBatch.reset();
        }
        return;
    }
    for (auto &descriptor : request.descriptors) {
        if (descriptor->header && completed(*descriptor->header)) {
            if (request.error == NIXL_SUCCESS) {
                const auto address = descriptor->header->slot->buffer.addr;
                saveError(request, readHeader(request, *descriptor, address));
            }
            descriptor->header.reset();
        }
    }
}

nixl_status_t
storageRuntime::prepareCodec(const storageRequest &request, storagePayload &payload) const {
    const auto type = request.plaintext.getType();
    const auto &plain = request.plaintext[payload.descriptor.index];
    auto opts = request.codec.args;
    if (request.wholeBlocks) {
        request.codec.storage->setStorageWriteParams(storage_file_alignment, opts.customParam);
    }
    const auto &packed = payload.packedWrite ? *payload.packedWrite : payload.slot->buffer;
    // Core requires equal extents, even though only part of the packed buffer holds a frame.
    return payload.io.child.prepare(request.operation,
                                    type,
                                    subrange(plain, payload.plainOffset, payload.chunk.plainBytes),
                                    type,
                                    subrange(packed, 0, payload.chunk.plainBytes),
                                    name_,
                                    opts);
}

void
storageRuntime::transferPayload(storageRequest &request, storagePayload &payload) {
    auto &descriptor = payload.descriptor;
    const auto &chunk = payload.chunk;
    const auto &plain = request.plaintext[descriptor.index];
    const auto &stored = request.stored[descriptor.index];
    const auto format = formatFor(request.stored.getType());
    auto next = descriptor.payloadOffset;
    if (!locatePayload(format,
                       next,
                       chunk,
                       payload.plainOffset + chunk.plainBytes < plain.len,
                       stored.len,
                       request.wholeBlocks)) {
        saveError(request, NIXL_ERR_INVALID_PARAM);
        return;
    }
    payload.transferredBytes = format.ioBytes(chunk);
    auto opts = request.transport;
    opts.notif.reset();
    const auto local = chunk.raw ? subrange(plain, payload.plainOffset, payload.transferredBytes) :
        subrange(payload.packedWrite ? *payload.packedWrite : payload.slot->buffer,
                 0,
                 payload.transferredBytes);
    auto &io = payload.io;
    payload.stage = storage_payload_stage::TRANSFER;
    io.status =
        io.child.prepare(request.operation,
                         request.plaintext.getType(),
                         local,
                         request.stored.getType(),
                         subrange(stored, descriptor.payloadOffset, payload.transferredBytes),
                         request.peer,
                         opts);
    if (io.status == NIXL_SUCCESS) {
        io.status = io.child.post();
    }
    saveError(request, io.status);
    descriptor.payloadOffset = next;
}

void
storageRuntime::admitFileReads(storageRequest &request) {
    const auto memory = request.plaintext.getType();
    const auto entries = request.payloadEntries();
    const auto vacant = [](const auto &payload) { return !payload; };
    while (request.error == NIXL_SUCCESS) {
        const auto first = std::ranges::find_if(request.descriptors, [&request](const auto &desc) {
            return !fullyAdmitted(request, *desc);
        });
        if (first == request.descriptors.end()) {
            openReadBatch(request);
            return;
        }
        const size_t limit = std::min(request.singleFileReads ? 1 : storage_file_read_group_size,
                                      static_cast<size_t>(std::ranges::count_if(entries, vacant)));
        const auto active = request.readGroups.size();
        if (limit == 0 || fileReads_ == storage_file_read_groups ||
            (request.singleFileReads && active >= storage_request_depth)) {
            return;
        }

        std::array<fileReadEntry, storage_file_read_group_size> planned;
        nixl_xfer_dlist_t local(memory), remote(FILE_SEG);
        const auto status = planFileReads(request,
                                          std::span(first, request.descriptors.end()),
                                          std::span(planned).first(limit),
                                          local,
                                          remote);
        saveError(request, status);
        auto count = static_cast<size_t>(local.descCount());
        if (status != NIXL_SUCCESS || count == 0) {
            return;
        }

        auto &group = request.readGroups.emplace_back(agent_);
        auto opts = request.transport;
        opts.notif.reset();
        auto &io = group.io;
        io.status = io.child.prepare(NIXL_READ, local, remote, request.peer, opts);
        if (io.status != NIXL_SUCCESS && count > 1) {
            // Like a header batch, a failed preparation has not posted any I/O.
            request.singleFileReads = true;
            if (active >= storage_request_depth) {
                request.readGroups.pop_back();
                return;
            }
            count = 1;
            io.status = io.child.prepare(
                NIXL_READ, memory, local[0], FILE_SEG, remote[0], request.peer, opts);
        }
        if (io.status != NIXL_SUCCESS) {
            saveError(request, io.status);
            request.readGroups.pop_back();
            return;
        }

        auto entry = entries.begin();
        for (size_t i = 0; i < count; ++i) {
            auto &payload = planned[i].payload;
            auto &descriptor = payload->descriptor;
            ++descriptor.admitted;
            ++descriptor.outstanding;
            descriptor.plainOffset += payload->chunk.plainBytes;
            descriptor.payloadOffset = planned[i].nextOffset;
            entry = std::find_if(entry, entries.end(), vacant);
            group.members[i] = payload.get();
            *entry = std::move(payload);
        }
        group.count = count;
        group.permit.emplace(fileReads_);
        io.status = io.child.post();
        saveError(request, io.status);
    }
}

nixl_status_t
storageRuntime::planFileReads(const storageRequest &request,
                              std::span<const std::unique_ptr<storageDescriptor>> descriptors,
                              std::span<fileReadEntry> planned,
                              nixl_xfer_dlist_t &local,
                              nixl_xfer_dlist_t &remote) {
    const auto mem = memoryIndex(request.plaintext.getType());
    const auto format = formatFor(FILE_SEG);
    local.reserve(planned.size());
    remote.reserve(planned.size());
    size_t count = 0;
    // Plan a prefix without advancing the descriptors or counting any payloads as admitted.
    for (const auto &entry : descriptors) {
        auto &descriptor = *entry;
        const auto &plain = request.plaintext[descriptor.index];
        const auto &stored = request.stored[descriptor.index];
        auto plain_offset = descriptor.plainOffset;
        auto file_offset = descriptor.payloadOffset;
        for (size_t index = descriptor.admitted; index < descriptor.layout.size(); ++index) {
            if (count == planned.size()) {
                return NIXL_SUCCESS;
            }
            const auto &chunk = descriptor.layout[index];
            const auto bytes = format.ioBytes(chunk);
            std::unique_ptr<storageSlot> slot;
            if (!request.wholeBlocks && !chunk.raw && bytes > chunk.plainBytes) {
                slot = acquire(payloadSlots_[mem],
                               payloads_[mem],
                               payload_slot_bytes,
                               payload_slot_stride,
                               storage_payload_first_slot);
                if (!slot) {
                    return NIXL_SUCCESS;
                }
            }

            auto next = file_offset;
            if (!locatePayload(format,
                               next,
                               chunk,
                               index + 1 < descriptor.layout.size(),
                               stored.len,
                               request.wholeBlocks)) {
                return NIXL_ERR_INVALID_PARAM;
            }
            local.addDesc(slot ? subrange(slot->buffer, 0, bytes) :
                                 subrange(plain, plain_offset, bytes));
            remote.addDesc(subrange(stored, file_offset, bytes));
            auto payload = std::make_unique<storagePayload>(agent_, descriptor);
            payload->stage = storage_payload_stage::GROUP;
            payload->slot = std::move(slot);
            payload->chunk = chunk;
            payload->plainOffset = plain_offset;
            payload->transferredBytes = bytes;
            planned[count++] = {std::move(payload), next};
            plain_offset += chunk.plainBytes;
            file_offset = next;
        }
    }
    return NIXL_SUCCESS;
}

void
storageRuntime::progressReadGroups(storageRequest &request) {
    std::erase_if(request.readGroups, [&request](storageReadGroup &group) {
        auto &io = group.io;
        if (!io.ready()) {
            return false;
        }
        saveError(request, io.status);
        if (io.child.close() != NIXL_SUCCESS) {
            return false;
        }
        for (auto *payload : std::span(group.members).first(group.count)) {
            payload->io.status = io.status;
            payload->stage = storage_payload_stage::TRANSFER;
        }
        return true;
    });
}

void
storageRuntime::admitPayloads(storageRequest &request) {
    if (request.isFileRead()) {
        admitFileReads(request);
        return;
    }
    const bool write = request.operation == NIXL_WRITE;
    const auto entries = request.payloadEntries();
    while (request.error == NIXL_SUCCESS) {
        const auto vacant =
            std::ranges::find_if(entries, [](const auto &payload) { return !payload; });
        // A READ can fetch its next header while every payload entry is occupied.
        const bool admitted =
            request.descriptors.empty() || fullyAdmitted(request, *request.descriptors.back());
        if ((!write || vacant != entries.end()) && admitted) {
            open(request);
        }
        if (request.error != NIXL_SUCCESS || request.descriptors.empty()) {
            break;
        }
        auto *next = request.descriptors.back().get();
        if ((!write && next->header) || fullyAdmitted(request, *next) || vacant == entries.end()) {
            break;
        }
        auto &descriptor = *next;
        auto &entry = *vacant;
        const auto plain_bytes = request.plaintext[descriptor.index].len;
        storageChunk chunk{};
        if (write) {
            const auto remaining = plain_bytes - descriptor.plainOffset;
            const auto length = request.wholeBlocks ? request.stride :
                plain_bytes <= payload_slot_bytes   ? remaining :
                                                       std::min(remaining, request.stride);
            chunk = {length, 0, false};
        } else {
            chunk = descriptor.layout[descriptor.admitted];
        }
        auto payload = std::make_unique<storagePayload>(agent_, descriptor);
        payload->chunk = chunk;
        if (request.wholeBlocks) {
            const auto status = borrowPackedWrite(request, *payload);
            if (status != NIXL_SUCCESS) {
                if (status != NIXL_ERR_NOT_ALLOWED) {
                    saveError(request, status);
                }
                break;
            }
        } else if (!chunk.raw) {
            const auto mem = memoryIndex(request.plaintext.getType());
            // The symmetric path uses the even-numbered slots for this memory type.
            payload->slot = acquire(payloadSlots_[mem],
                                    payloads_[mem],
                                    payload_slot_bytes,
                                    payload_slot_stride,
                                    storage_payload_first_slot);
            if (!payload->slot) {
                break;
            }
        }

        payload->index = descriptor.admitted++;
        ++descriptor.outstanding;
        payload->plainOffset = descriptor.plainOffset;
        descriptor.plainOffset += chunk.plainBytes;
        entry = std::move(payload);
        if (write) {
            entry->stage = storage_payload_stage::ENCODE;
            auto &io = entry->io;
            io.status = prepareCodec(request, *entry);
            if (io.status == NIXL_SUCCESS) {
                entry->encodeEvents.emplace();
                io.status = io.child.post();
            } else if (io.status != NIXL_ERR_BACKEND) {
                saveError(request, io.status);
            }
        } else {
            transferPayload(request, *entry);
        }
    }
}

void
storageRuntime::progressPayload(storageRequest &request, std::unique_ptr<storagePayload> &payload) {
    auto &io = payload->io;
    const auto stage = payload->stage;
    if (stage == storage_payload_stage::GROUP || stage == storage_payload_stage::DECODE_BATCH) {
        return;
    }
    if (request.wholeBlocks && stage == storage_payload_stage::DECODE_READY) {
        if (request.error != NIXL_SUCCESS) {
            payload.reset();
        }
        return;
    }
    if (stage == storage_payload_stage::DECODE_READY || stage == storage_payload_stage::COPY) {
        progressDecode(request, payload);
        return;
    }
    if (stage == storage_payload_stage::READY) {
        if (request.error != NIXL_SUCCESS) {
            payload.reset();
        }
        return;
    }
    if (stage == storage_payload_stage::DECODE && io.status == NIXL_ERR_NOT_ALLOWED) {
        if (request.error != NIXL_SUCCESS) {
            if (io.child.close() == NIXL_SUCCESS) {
                payload.reset();
            }
            return;
        }
        io.status = io.child.post();
        if (io.status == NIXL_ERR_NOT_ALLOWED) {
            return;
        }
    }

    if (stage == storage_payload_stage::ENCODE) {
        if (!progressEncode(request, *payload)) {
            return;
        }
    } else {
        if (!io.ready()) {
            return;
        }
        saveError(request, io.status);
    }
    if (io.child.close() != NIXL_SUCCESS) {
        return;
    }

    if (request.telemetry && stage == storage_payload_stage::TRANSFER &&
        io.status == NIXL_SUCCESS) {
        request.telemetry->totalBytes += payload->transferredBytes;
    }
    if (request.error != NIXL_SUCCESS) {
        payload.reset();
        return;
    }
    if (stage == storage_payload_stage::ENCODE) {
        auto &chunk = payload->chunk;
        if (io.status != NIXL_SUCCESS) {
            chunk.raw = true;
            chunk.wireBytes = chunk.plainBytes;
            payload->slot.reset();
            payload->packedWrite.reset();
        }
        payload->stage = storage_payload_stage::READY;
    } else if (stage == storage_payload_stage::TRANSFER && request.operation == NIXL_READ &&
               !payload->chunk.raw) {
        payload->stage = storage_payload_stage::DECODE_READY;
        if (!request.wholeBlocks) {
            progressDecode(request, payload);
        }
    } else {
        payload.reset();
    }
}

void
storageRuntime::progressDecode(storageRequest &request, std::unique_ptr<storagePayload> &payload) {
    auto copy_status = NIXL_SUCCESS;
    if (payload->stage == storage_payload_stage::DECODE_READY) {
        if (request.error != NIXL_SUCCESS) {
            payload.reset();
            return;
        }
        if (decoding_ == storage_decode_depth) {
            return;
        }
        if (!payload->slot) {
            const auto memory = request.plaintext.getType();
            const auto mem = memoryIndex(memory);
            auto slot = acquire(payloadSlots_[mem],
                                payloads_[mem],
                                payload_slot_bytes,
                                payload_slot_stride,
                                storage_payload_first_slot);
            if (!slot) {
                return;
            }
            payload->decode.emplace(decoding_);
            payload->slot = std::move(slot);
            const auto &plain = request.plaintext[payload->descriptor.index];
            const auto source = subrange(plain, payload->plainOffset, payload->chunk.wireBytes);
            payload->stage = storage_payload_stage::COPY;
            copy_status = payload->copy.start(memory, source, payload->slot->buffer, copyStream_);
        } else {
            payload->decode.emplace(decoding_);
        }
    } else {
        copy_status = payload->copy.poll();
    }
    if (copy_status == NIXL_IN_PROG) {
        return;
    }
    saveError(request, copy_status);
    if (request.error != NIXL_SUCCESS) {
        payload.reset();
        return;
    }
    payload->stage = storage_payload_stage::DECODE;
    auto &io = payload->io;
    io.status = prepareCodec(request, *payload);
    if (io.status != NIXL_SUCCESS) {
        saveError(request, io.status);
        payload.reset();
        return;
    }
    io.status = io.child.post();
    if (io.status != NIXL_ERR_NOT_ALLOWED) {
        saveError(request, io.status);
    }
}

void
storageRuntime::progressDecodeBatches(storageRequest &request) {
    std::erase_if(request.decodeBatches, [this, &request](storageDecodeBatch &batch) {
        auto &io = batch.io;
        if (io.status == NIXL_ERR_NOT_ALLOWED && request.error == NIXL_SUCCESS) {
            if (decoding_ == storage_decode_depth) {
                return false;
            }
            io.status = io.child.post();
            if (io.status == NIXL_ERR_NOT_ALLOWED) {
                return false;
            }
            batch.permit.emplace(decoding_);
        }
        if (!io.ready()) {
            return false;
        }
        saveError(request, io.status);
        if (io.child.close() != NIXL_SUCCESS) {
            return false;
        }
        for (auto *member : batch.members) {
            --(*member)->descriptor.outstanding;
            member->reset();
        }
        return true;
    });
}

void
storageRuntime::postDecodeBatches(storageRequest &request) {
    const auto limit = std::clamp(request.codec.decodeBatchSize, size_t{1}, storage_file_read_depth);
    while (request.error == NIXL_SUCCESS && decoding_ < storage_decode_depth &&
           (request.decodeBatches.empty() ||
            request.decodeBatches.back().io.status != NIXL_ERR_NOT_ALLOWED)) {
        std::array<std::unique_ptr<storagePayload> *, storage_file_read_depth> ready;
        size_t count = 0;
        for (auto &entry : request.payloadEntries()) {
            if (entry && entry->stage == storage_payload_stage::DECODE_READY) {
                ready[count++] = &entry;
                if (count == limit) {
                    break;
                }
            }
        }
        if (count == 0) {
            request.decodeReadySince.reset();
            return;
        }
        const bool more = !request.readGroups.empty() ||
            request.opened != request.stored.descCount() ||
            std::ranges::any_of(request.descriptors, [&request](const auto &descriptor) {
                return !fullyAdmitted(request, *descriptor);
            });
        if (count < limit && more) {
            const auto now = std::chrono::steady_clock::now();
            if (!request.decodeReadySince) {
                request.decodeReadySince = now;
            }
            if (now - *request.decodeReadySince < decode_batch_wait) {
                return;
            }
        }
        request.decodeReadySince.reset();

        nixl_xfer_dlist_t ranges(request.plaintext.getType());
        ranges.reserve(count);
        std::array<size_t, storage_file_read_depth> wire_bytes;
        const auto members = std::span(ready).first(count);
        for (size_t i = 0; i < count; ++i) {
            const auto &payload = **members[i];
            ranges.addDesc(subrange(request.plaintext[payload.descriptor.index],
                                    payload.plainOffset,
                                    payload.chunk.plainBytes));
            wire_bytes[i] = payload.chunk.wireBytes;
        }
        auto opts = request.codec.args;
        opts.skipDescMerge = true;
        request.codec.storage->setStorageReadParams(std::span(wire_bytes).first(count),
                                                    opts.customParam);
        auto &batch = request.decodeBatches.emplace_back(agent_);
        batch.members.assign(members.begin(), members.end());
        auto &io = batch.io;
        io.status = io.child.prepare(NIXL_READ, ranges, ranges, name_, opts);
        if (io.status != NIXL_SUCCESS) {
            saveError(request, io.status);
            request.decodeBatches.pop_back();
            return;
        }
        for (auto *member : members) {
            (*member)->stage = storage_payload_stage::DECODE_BATCH;
        }
        io.status = io.child.post();
        if (io.status != NIXL_ERR_NOT_ALLOWED) {
            batch.permit.emplace(decoding_);
            saveError(request, io.status);
        }
    }
}

void
storageRuntime::postWritePayloads(storageRequest &request) {
    // An encode may finish ahead of its predecessor. Only assign offsets in chunk order.
    const auto entries = request.payloadEntries();
    while (request.error == NIXL_SUCCESS) {
        const auto next = std::ranges::find_if(entries, [](const auto &payload) {
            return payload && payload->stage == storage_payload_stage::READY &&
                payload->index == payload->descriptor.layout.size();
        });
        if (next == entries.end()) {
            break;
        }
        transferPayload(request, **next);
        if (request.error == NIXL_SUCCESS) {
            (*next)->descriptor.layout.push_back((*next)->chunk);
        }
    }
}

bool
storageRuntime::completeDescriptor(storageRequest &request, storageDescriptor &descriptor) {
    if (!fullyAdmitted(request, descriptor) || descriptor.outstanding != 0) {
        return false;
    }
    if (request.operation == NIXL_WRITE) {
        // File requests notify separately once all headers have completed.
        const bool notify = request.stored.getType() != FILE_SEG && request.transport.notif &&
            descriptor.index + 1 == request.stored.descCount();
        // The notifying header follows every other header, including those of open descriptors.
        if (notify && (request.descriptors.size() > 1 || !request.pendingHeaders.empty())) {
            return false;
        }
        writeHeader(request, descriptor);
        request.pendingHeaders.push_back(std::move(descriptor.header));
        transferHeader(request, descriptor, *request.pendingHeaders.back(), notify);
    }
    if (!request.pairWireBytes.empty()) {
        request.pairWireBytes[descriptor.index] =
            transferredBytes(formatFor(request.stored.getType()), descriptor.layout);
    }
    return true;
}

nixl_status_t
storageRuntime::progress(storageRequest &request) {
    progressHeaders(request);
    progressReadGroups(request);
    if (request.wholeBlocks && request.operation == NIXL_READ) {
        progressDecodeBatches(request);
    }
    for (auto &payload : request.payloadEntries()) {
        if (payload) {
            auto &descriptor = payload->descriptor;
            progressPayload(request, payload);
            if (!payload) {
                --descriptor.outstanding;
            }
        }
    }
    if (request.error == NIXL_SUCCESS) {
        if (request.operation == NIXL_WRITE) {
            postWritePayloads(request);
        } else if (request.wholeBlocks) {
            postDecodeBatches(request);
        }
        for (auto it = request.descriptors.begin(); it != request.descriptors.end();) {
            if (request.error == NIXL_SUCCESS && completeDescriptor(request, **it)) {
                it = request.descriptors.erase(it);
            } else {
                ++it;
            }
        }
        admitPayloads(request);
    }

    if (request.error != NIXL_SUCCESS && request.operation == NIXL_WRITE) {
        for (auto &descriptor : request.descriptors) {
            descriptor->header.reset(); // An unsubmitted header cannot publish its descriptor.
        }
    }
    const bool payload_active = std::ranges::any_of(request.payloadEntries(),
                                                    [](const auto &payload) { return !!payload; });
    const bool header_active = std::ranges::any_of(
        request.descriptors, [](const auto &descriptor) { return !!descriptor->header; });
    if (header_active || request.readBatch || !request.pendingHeaders.empty() || payload_active ||
        (request.error == NIXL_SUCCESS &&
         (request.opened < request.stored.descCount() || !request.descriptors.empty()))) {
        return NIXL_IN_PROG;
    }

    const bool file = request.stored.getType() == FILE_SEG;
    if (request.error == NIXL_SUCCESS && request.transport.notif &&
        (file || request.operation == NIXL_READ)) {
        saveError(request, agent_.genNotif(request.peer, *request.transport.notif));
    }
    if (request.telemetry) {
        request.telemetry->xferDuration = std::chrono::duration_cast<chrono_period_us_t>(
            std::chrono::steady_clock::now() - request.telemetry->startTime);
    }
    return request.error;
}

} // namespace nixlOperations
