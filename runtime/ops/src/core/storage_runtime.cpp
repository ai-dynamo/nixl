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

    size_t
    paddingAfter(size_t end) {
        return (storage_payload_alignment - end % storage_payload_alignment) %
            storage_payload_alignment;
    }

    bool
    fits(size_t offset, size_t length, size_t extent) {
        return offset <= extent && length <= extent - offset;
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
    writeHeader(const storageRequest &request) {
        storageHeader header;
        header.version = htole32(storage_header_version);
        header.plainBytes = htole64(request.plaintext[request.descriptor].len);
        std::ranges::copy(request.codec.type, header.codec.begin());
        for (size_t i = 0; i < request.layout.size(); ++i) {
            const auto &chunk = request.layout[i];
            const auto wire = static_cast<uint32_t>(chunk.wireBytes);
            header.chunks[i] = {htole32(static_cast<uint32_t>(chunk.plainBytes)),
                                htole32(wire | (chunk.raw ? storage_raw_flag : 0))};
        }
        std::memcpy(
            reinterpret_cast<void *>(request.header->slot->buffer.addr), &header, sizeof(header));
    }

    nixl_status_t
    readHeader(storageRequest &request) {
        storageHeader header;
        std::memcpy(&header,
                    reinterpret_cast<const void *>(request.header->slot->buffer.addr),
                    sizeof(header));
        const auto &plain = request.plaintext[request.descriptor];
        const auto &stored = request.stored[request.descriptor];
        if (header.magic != storage_magic || le32toh(header.version) != storage_header_version ||
            le64toh(header.plainBytes) != plain.len) {
            return NIXL_ERR_INVALID_PARAM;
        }
        const auto codec_end = std::ranges::find(header.codec, '\0');
        if (codec_end == header.codec.begin() || codec_end == header.codec.end()) {
            return NIXL_ERR_INVALID_PARAM;
        }
        const std::string_view stored_codec(header.codec.data(), codec_end - header.codec.begin());
        size_t plain_offset = 0;
        size_t payload_offset = storage_header_bytes;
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
            if (plain_bytes == 0 || plain_bytes > payload_slot_bytes ||
                !fits(plain_offset, plain_bytes, plain.len) || wire == 0 || wire > plain_bytes ||
                !fits(payload_offset, wire, stored.len) || (raw && wire != plain_bytes)) {
                return NIXL_ERR_INVALID_PARAM;
            }
            if (!raw &&
                (stored_codec != request.codec.type ||
                 !meetsGeometry({plain.addr + plain_offset, plain_bytes, plain.devId},
                                request.codec))) {
                return NIXL_ERR_INVALID_PARAM;
            }
            request.layout.push_back({plain_bytes, wire, raw});
            plain_offset += plain_bytes;
            if (plain_offset < plain.len) {
                // The next aligned offset must fit within the same extent.
                const size_t end = payload_offset + wire;
                const auto padding = paddingAfter(end);
                if (!fits(end, padding, stored.len)) {
                    return NIXL_ERR_INVALID_PARAM;
                }
                payload_offset = end + padding;
            }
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
    transferredBytes(const std::vector<storageChunk> &layout) {
        size_t bytes = storage_header_bytes;
        for (const auto &chunk : layout) {
            bytes += chunk.wireBytes;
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
    request.stride = chunkStride(request.codec, request.codec);
    const auto &pool = payloads_[memoryIndex(local.getType())];
    if (pool.addr % request.codec.alignment != 0 ||
        payload_slot_bytes % request.codec.alignment != 0) {
        return NIXL_ERR_INVALID_PARAM;
    }
    for (int i = 0; i < local.descCount(); ++i) {
        const auto &plain = local[i];
        const auto &stored = remote[i];
        if (!meetsGeometry(plain, request.codec) || plain.devId != pool.devId ||
            (plain.len - 1) / payload_slot_bytes >= max_chunks_per_descriptor || stored.len == 0 ||
            stored.len > std::numeric_limits<uintptr_t>::max() - stored.addr) {
            return NIXL_ERR_INVALID_PARAM;
        }
        if (operation == NIXL_WRITE && plain.len > payload_slot_bytes &&
            (request.stride == 0 ||
             (plain.len - 1) / request.stride >= max_chunks_per_descriptor)) {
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
    request.layout.reserve(max_chunks_per_descriptor);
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
    if (request.stored[request.descriptor].len < storage_header_bytes) {
        saveError(request, NIXL_ERR_INVALID_PARAM);
        return;
    }
    auto slot = acquire(headerSlots_, headers_, storage_header_slot_bytes, 1, 0);
    if (slot) {
        request.header = std::make_unique<storageHeaderWork>(agent_);
        request.header->slot = std::move(slot);
        if (request.operation == NIXL_READ) {
            transferHeader(request, *request.header, false);
        }
    }
}

void
storageRuntime::transferHeader(storageRequest &request, storageHeaderWork &header, bool notify) {
    auto opts = request.transport;
    if (!notify) {
        opts.notif.reset();
    }
    auto &io = header.io;
    io.status =
        io.child.prepare(request.operation,
                         DRAM_SEG,
                         subrange(header.slot->buffer, 0, storage_header_bytes),
                         request.stored.getType(),
                         subrange(request.stored[request.descriptor], 0, storage_header_bytes),
                         request.peer,
                         opts);
    if (io.status == NIXL_SUCCESS) {
        io.status = io.child.post();
    }
    saveError(request, io.status);
}

void
storageRuntime::progressHeaders(storageRequest &request) {
    const auto completed = [&request](auto &header) {
        if (!header->io.ready()) {
            return false;
        }
        saveError(request, header->io.status);
        if (header->io.child.close() != NIXL_SUCCESS) {
            return false;
        }
        if (request.telemetry && header->io.status == NIXL_SUCCESS) {
            request.telemetry->totalBytes += storage_header_bytes;
        }
        return true;
    };
    if (request.operation == NIXL_WRITE) {
        std::erase_if(request.pendingHeaders, completed);
    } else if (request.header && completed(request.header)) {
        if (request.error == NIXL_SUCCESS) {
            saveError(request, readHeader(request));
        }
        request.header.reset();
    }
}

nixl_status_t
storageRuntime::prepareCodec(const storageRequest &request, storagePayload &payload) const {
    const auto type = request.plaintext.getType();
    const auto &plain = request.plaintext[request.descriptor];
    // Core requires equal extents. The decoder reads the frame in the padded slot.
    return payload.io.child.prepare(request.operation,
                                    type,
                                    subrange(plain, payload.plainOffset, payload.chunk.plainBytes),
                                    type,
                                    subrange(payload.slot->buffer, 0, payload.chunk.plainBytes),
                                    name_,
                                    request.codec.args);
}

void
storageRuntime::transferPayload(storageRequest &request, storagePayload &payload) {
    const auto &chunk = payload.chunk;
    const auto &stored = request.stored[request.descriptor];
    if (!fits(request.payloadOffset, chunk.wireBytes, stored.len)) {
        saveError(request, NIXL_ERR_INVALID_PARAM);
        return;
    }
    const auto end = request.payloadOffset + chunk.wireBytes;
    const auto padding =
        payload.plainOffset + chunk.plainBytes < request.plaintext[request.descriptor].len ?
        paddingAfter(end) :
        0;
    auto opts = request.transport;
    opts.notif.reset();
    const auto local = chunk.raw ?
        subrange(request.plaintext[request.descriptor], payload.plainOffset, chunk.wireBytes) :
        subrange(payload.slot->buffer, 0, chunk.wireBytes);
    auto &io = payload.io;
    payload.stage = storage_payload_stage::TRANSFER;
    io.status = io.child.prepare(request.operation,
                                 request.plaintext.getType(),
                                 local,
                                 request.stored.getType(),
                                 subrange(stored, request.payloadOffset, chunk.wireBytes),
                                 request.peer,
                                 opts);
    if (io.status == NIXL_SUCCESS) {
        io.status = io.child.post();
    }
    saveError(request, io.status);
    if (!fits(end, padding, stored.len)) {
        saveError(request, NIXL_ERR_INVALID_PARAM);
        return;
    }
    request.payloadOffset = end + padding;
}

void
storageRuntime::admitPayloads(storageRequest &request) {
    const bool write = request.operation == NIXL_WRITE;
    const auto plain_bytes = request.plaintext[request.descriptor].len;
    for (auto &entry : request.payloads) {
        if (request.error != NIXL_SUCCESS || request.plainOffset == plain_bytes) {
            break;
        }
        if (entry) {
            continue;
        }
        storageChunk chunk{};
        if (write) {
            const auto remaining = plain_bytes - request.plainOffset;
            const auto length =
                plain_bytes <= payload_slot_bytes ? remaining : std::min(remaining, request.stride);
            chunk = {length, 0, false};
        } else {
            chunk = request.layout[request.admitted];
        }
        std::unique_ptr<storageSlot> slot;
        if (!chunk.raw) {
            const auto mem = memoryIndex(request.plaintext.getType());
            // The symmetric path uses the even-numbered slots for this memory type.
            slot = acquire(payloadSlots_[mem], payloads_[mem], payload_slot_bytes, 2, 1);
            if (!slot) {
                break;
            }
        }

        auto payload = std::make_unique<storagePayload>(agent_);
        payload->slot = std::move(slot);
        payload->chunk = chunk;
        payload->index = request.admitted++;
        payload->plainOffset = request.plainOffset;
        request.plainOffset += chunk.plainBytes;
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
        request.telemetry->totalBytes += payload->chunk.wireBytes;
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
        }
        payload->stage = storage_payload_stage::READY;
    } else if (stage == storage_payload_stage::TRANSFER && request.operation == NIXL_READ &&
               !payload->chunk.raw) {
        payload->stage = storage_payload_stage::DECODE;
        const auto status = prepareCodec(request, *payload);
        if (status == NIXL_SUCCESS) {
            io.status = io.child.post();
            if (io.status != NIXL_ERR_NOT_ALLOWED) {
                saveError(request, io.status);
            }
        } else {
            saveError(request, status);
        }
    } else {
        payload.reset();
    }
}

void
storageRuntime::postWritePayloads(storageRequest &request) {
    // An encode may finish ahead of its predecessor. Only assign offsets in chunk order.
    while (request.error == NIXL_SUCCESS) {
        const auto next = std::ranges::find_if(request.payloads, [&](const auto &payload) {
            return payload && payload->stage == storage_payload_stage::READY &&
                payload->index == request.layout.size();
        });
        if (next == request.payloads.end()) {
            break;
        }
        transferPayload(request, **next);
        if (request.error == NIXL_SUCCESS) {
            request.layout.push_back((*next)->chunk);
        }
    }
}

void
storageRuntime::completeDescriptor(storageRequest &request) {
    if (request.operation == NIXL_WRITE) {
        // File requests notify separately once all headers have completed.
        const bool notify = request.stored.getType() != FILE_SEG && request.transport.notif &&
            request.descriptor + 1 == request.stored.descCount();
        if (notify && !request.pendingHeaders.empty()) {
            return;
        }
        writeHeader(request);
        request.pendingHeaders.push_back(std::move(request.header));
        transferHeader(request, *request.pendingHeaders.back(), notify);
    }
    if (!request.pairWireBytes.empty()) {
        request.pairWireBytes[request.descriptor] = transferredBytes(request.layout);
    }
    ++request.descriptor;
    request.admitted = 0;
    request.plainOffset = 0;
    request.payloadOffset = storage_header_bytes;
    request.layout.clear();
}

nixl_status_t
storageRuntime::progress(storageRequest &request) {
    progressHeaders(request);
    for (auto &payload : request.payloads) {
        if (payload) {
            progressPayload(request, payload);
        }
    }
    const auto payload_active = [&] {
        return std::ranges::any_of(request.payloads, [](const auto &payload) { return !!payload; });
    };
    if (request.error == NIXL_SUCCESS && request.descriptor < request.stored.descCount()) {
        const bool write = request.operation == NIXL_WRITE;
        if (!request.header && request.layout.empty()) {
            open(request);
        }
        if ((write && request.header) || (!write && !request.layout.empty())) {
            if (write) {
                postWritePayloads(request);
            }
            admitPayloads(request);
            if (request.error == NIXL_SUCCESS && !payload_active() &&
                request.plainOffset == request.plaintext[request.descriptor].len) {
                completeDescriptor(request);
            }
        }
    }

    if (request.error != NIXL_SUCCESS && request.operation == NIXL_WRITE) {
        request.header.reset(); // An unsubmitted header cannot publish this descriptor.
    }
    if (request.header || !request.pendingHeaders.empty() || payload_active() ||
        (request.error == NIXL_SUCCESS && request.descriptor < request.stored.descCount())) {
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
