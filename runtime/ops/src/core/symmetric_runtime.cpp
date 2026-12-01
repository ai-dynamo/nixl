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
#include "symmetric_runtime.h"

#include "common/nixl_log.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>

namespace nixlOperations {
namespace {

    bool
    validRange(const nixlBasicDesc &desc) {
        return desc.addr != 0 && desc.len != 0 &&
            desc.len <= std::numeric_limits<uintptr_t>::max() - desc.addr;
    }

    bool
    meetsGeometry(const nixlBasicDesc &desc, const codecOptions &codec) {
        return validRange(desc) && desc.addr % codec.alignment == 0 &&
            desc.len % codec.granularity == 0;
    }

    size_t
    chunkStride(const codecOptions &encode, const codecOptions &decode) {
        size_t unit = 1;
        for (size_t requirement :
             {encode.alignment, encode.granularity, decode.alignment, decode.granularity}) {
            const auto factor = requirement / std::gcd(unit, requirement);
            if (factor > payload_slot_bytes / unit) {
                return 0;
            }
            unit *= factor;
        }
        return payload_slot_bytes - payload_slot_bytes % unit;
    }

    size_t
    memoryIndex(nixl_mem_t memory) {
        return memory == VRAM_SEG ? 1 : 0;
    }

    nixlBasicDesc
    slotDescriptor(const nixlBasicDesc &region, size_t slot, size_t length) {
        return {region.addr + slot * 2 * payload_slot_bytes, length, region.devId};
    }

    class deviceScope {
    public:
        explicit deviceScope(uint64_t device) {
            status = cudaGetDevice(&previous_);
            if (status == cudaSuccess && previous_ != static_cast<int>(device)) {
                status = cudaSetDevice(static_cast<int>(device));
                changed_ = status == cudaSuccess;
            }
        }

        ~deviceScope() {
            if (changed_) {
                cudaSetDevice(previous_);
            }
        }

        cudaError_t status = cudaSuccess;

    private:
        int previous_ = 0;
        bool changed_ = false;
    };

    class copyRequest {
    public:
        ~copyRequest() {
            if (event_) {
                const deviceScope scope(device_);
                if (pending_ && cudaEventSynchronize(event_) != cudaSuccess) {
                    fenceStream(scope.status);
                }
                cudaEventDestroy(event_);
            }
        }

        nixl_status_t
        start(nixl_mem_t mem,
              const postedChunk &posted,
              const nixlBasicDesc &slot,
              cudaStream_t &stream) {
            auto *dst = reinterpret_cast<void *>(slot.addr);
            const auto *src = reinterpret_cast<const void *>(posted.destination.addr);
            if (mem == DRAM_SEG) {
                std::memcpy(dst, src, posted.wireBytes);
                return NIXL_SUCCESS;
            }
            device_ = slot.devId;
            const deviceScope scope(device_);
            if (scope.status != cudaSuccess ||
                (!stream &&
                 cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) ||
                cudaEventCreateWithFlags(&event_, cudaEventDisableTiming) != cudaSuccess ||
                cudaMemcpyAsync(dst, src, posted.wireBytes, cudaMemcpyDeviceToDevice, stream) !=
                    cudaSuccess) {
                return NIXL_ERR_BACKEND;
            }
            stream_ = stream;
            pending_ = true;
            const auto recorded = cudaEventRecord(event_, stream_);
            if (recorded != cudaSuccess) {
                NIXL_ERROR << "Record operations copy completion: " << cudaGetErrorString(recorded);
                fenceStream(scope.status);
                return NIXL_ERR_BACKEND;
            }
            return NIXL_IN_PROG;
        }

        nixl_status_t
        poll() {
            const auto status = cudaEventQuery(event_);
            if (status == cudaErrorNotReady) {
                return NIXL_IN_PROG;
            }
            if (status != cudaSuccess) {
                NIXL_ERROR << "Query operations copy completion: " << cudaGetErrorString(status);
                const deviceScope scope(device_);
                fenceStream(scope.status);
                return NIXL_ERR_BACKEND;
            }
            pending_ = false;
            return NIXL_SUCCESS;
        }

    private:
        void
        fenceStream(cudaError_t device_status) {
            const auto status =
                device_status == cudaSuccess ? cudaStreamSynchronize(stream_) : device_status;
            if (status != cudaSuccess) {
                NIXL_FATAL << "Cannot fence an operations copy on CUDA device " << device_ << ": "
                           << cudaGetErrorString(status);
            }
            pending_ = false;
        }

        uint64_t device_ = 0;
        cudaEvent_t event_ = nullptr;
        cudaStream_t stream_ = nullptr;
        bool pending_ = false;
    };

    class slotLease {
    public:
        explicit slotLease(bool &busy) : busy_(busy) {
            busy_ = true;
        }

        ~slotLease() {
            busy_ = false;
        }

        slotLease(const slotLease &) = delete;
        slotLease &
        operator=(const slotLease &) = delete;

    private:
        bool &busy_;
    };

} // namespace

class childTransfer {
public:
    explicit childTransfer(nixlAgent &agent) : agent_(agent) {}

    ~childTransfer() {
        while (handle_ && close() != NIXL_SUCCESS) {
            std::this_thread::yield();
        }
    }

    nixl_status_t
    prepare(nixl_xfer_op_t op,
            nixl_mem_t local_mem,
            const nixlBasicDesc &local,
            nixl_mem_t remote_mem,
            const nixlBasicDesc &remote,
            const std::string &peer,
            const nixl_opt_args_t &opts) {
        nixl_xfer_dlist_t local_list(local_mem), remote_list(remote_mem);
        local_list.addDesc(local);
        remote_list.addDesc(remote);
        return agent_.createXferReq(op, local_list, remote_list, peer, handle_, &opts);
    }

    nixl_status_t
    post() {
        return agent_.postXferReq(handle_);
    }

    nixl_status_t
    poll() {
        return agent_.getXferStatus(handle_);
    }

    nixl_status_t
    pollEncode(nixl_xfer_entry_events_t &events) {
        const auto status = agent_.getXferStatus(handle_, events);
        return status == NIXL_IN_PROG_WITH_ERR ? NIXL_IN_PROG : status;
    }

    nixl_status_t
    close() {
        if (!handle_) {
            return NIXL_SUCCESS;
        }
        const auto status = agent_.releaseXferReq(handle_);
        if (status == NIXL_SUCCESS) {
            handle_ = nullptr;
        }
        return status;
    }

private:
    nixlAgent &agent_;
    nixlXferReqH *handle_ = nullptr;
};

struct sendChunk {
    sendChunk(nixlAgent &agent,
              bool &pool_slot,
              const nixlBasicDesc &source,
              const nixlBasicDesc &destination,
              const nixlBasicDesc &encoded,
              uint64_t index,
              size_t *pair_bytes)
        : lease(pool_slot),
          source(source),
          destination(destination),
          encoded(encoded),
          index(index),
          pairBytes(pair_bytes),
          child(agent) {}

    slotLease lease;
    nixlBasicDesc source;
    nixlBasicDesc destination;
    nixlBasicDesc encoded;
    uint64_t index;
    size_t *pairBytes;
    nixl_xfer_entry_events_t encodeEvents;
    size_t wireBytes = 0;
    bool raw = false;
    bool sending = false;
    bool waitingToPost = false;
    bool measured = false;
    nixl_status_t status = NIXL_IN_PROG;
    childTransfer child;
};

struct receiveChunk {
    receiveChunk(nixlAgent &agent, bool &pool_slot) : lease(pool_slot), child(agent) {}

    slotLease lease;
    childTransfer child;
    copyRequest copy;
    nixl_status_t copyStatus = NIXL_ERR_NOT_POSTED;
    nixl_status_t status = NIXL_ERR_NOT_POSTED;
};

struct receiveTransfer {
    receiveTransfer(nixl_mem_t mem, uint64_t count, codecOptions decoder)
        : mem(mem),
          count(count),
          decoder(std::move(decoder)) {}

    nixl_mem_t mem;
    uint64_t count;
    codecOptions decoder;
    std::set<uint64_t> seen;
    std::deque<postedChunk> pending;
    std::array<std::unique_ptr<receiveChunk>, 2> active;
    nixl_status_t error = NIXL_SUCCESS;
    bool deleted = false;
    bool done = false;
};

symmetricRequest::symmetricRequest() = default;
symmetricRequest::~symmetricRequest() = default;

nixl_status_t
symmetricRequest::appendEvents(nixl_status_t status, nixl_xfer_entry_events_t &events) {
    if (!trackFlags) {
        return NIXL_ERR_INVALID_PARAM;
    }

    if (status == NIXL_SUCCESS) {
        while (nextEvent < pairResults.size()) {
            events.push_back({nextEvent,
                              NIXL_SUCCESS,
                              xferEntryEventDataCompression{pairResults[nextEvent].wireBytes}});
            ++nextEvent;
        }
    } else if (status != NIXL_IN_PROG && status != NIXL_ERR_NOT_POSTED &&
               (trackFlags & NIXL_XFER_TRACK_ERRORS) && nextEvent == 0) {
        events.push_back({0, status});
        ++nextEvent;
    }
    return status;
}

symmetricRuntime::symmetricRuntime(nixlAgent &agent,
                                   const codec_map_t &codecs,
                                   const std::string &name,
                                   const nixlBasicDesc &host_payload,
                                   const nixlBasicDesc &gpu_payload,
                                   const nixlBasicDesc &storage_headers)
    : agent_(agent),
      codecs_(codecs),
      name_(name),
      regions_{host_payload, gpu_payload, storage_headers} {}

symmetricRuntime::~symmetricRuntime() {
    receiving_.clear();
    if (copyStream_) {
        const deviceScope scope(regions_[1].devId);
        cudaStreamDestroy(copyStream_);
    }
}

nixl_status_t
symmetricRuntime::prepare(nixl_xfer_op_t operation,
                          const nixl_xfer_dlist_t &local,
                          const nixl_xfer_dlist_t &remote,
                          const std::string &peer,
                          const nixl_operations_opt_args_t &args,
                          symmetricRequest &request) const {
    if (local.isEmpty() || local.descCount() != remote.descCount() || peer.empty() ||
        (local.getType() != DRAM_SEG && local.getType() != VRAM_SEG) ||
        (remote.getType() != DRAM_SEG && remote.getType() != VRAM_SEG)) {
        return NIXL_ERR_INVALID_PARAM;
    }
    if (local.descCount() > 1 && (args.trackFlags & NIXL_XFER_TRACK_ERRORS)) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    if (operation == NIXL_READ && peer == name_) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    request.operation = operation;
    const auto &source = operation == NIXL_WRITE ? local : remote;
    const auto &destination = operation == NIXL_WRITE ? remote : local;
    auto status = resolveCodec(codecs_, args.ops.front(), request.encoder);
    if (status != NIXL_SUCCESS) {
        return status;
    }
    status = resolveCodec(codecs_, args.ops.back(), request.decoder);
    if (status != NIXL_SUCCESS) {
        return status;
    }
    if (!supportsMemory(codecs_, request.encoder, source.getType()) ||
        !supportsMemory(codecs_, request.decoder, destination.getType())) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    request.peer = peer;
    request.sourceMem = source.getType();
    request.destinationMem = destination.getType();
    request.transport.customParam = args.customParam;
    request.transport.notif = args.notif;
    request.encoder.args.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
    request.trackFlags = args.trackFlags;

    request.stride = chunkStride(request.encoder, request.decoder);
    const auto &slot_region = regions_[memoryIndex(local.getType())];
    const auto alignment =
        operation == NIXL_WRITE ? request.encoder.alignment : request.decoder.alignment;
    if (slot_region.addr % alignment != 0 || payload_slot_bytes % alignment != 0) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const bool track_success = request.trackFlags & NIXL_XFER_TRACK_SUCCESSES;
    request.pairs.reserve(local.descCount());
    if (track_success) {
        request.pairResults.reserve(local.descCount());
    }
    for (int i = 0; i < local.descCount(); ++i) {
        const auto &src = source[i];
        const auto &dst = destination[i];
        if (src.len != dst.len || !meetsGeometry(src, request.encoder) ||
            !meetsGeometry(dst, request.decoder) || local[i].devId != slot_region.devId ||
            (src.len > payload_slot_bytes && request.stride == 0)) {
            return NIXL_ERR_INVALID_PARAM;
        }
        const size_t count = src.len <= payload_slot_bytes ? 1 : 1 + (src.len - 1) / request.stride;
        if (count > max_chunks_per_descriptor) {
            return NIXL_ERR_INVALID_PARAM;
        }
        request.count += count;
        request.pairs.push_back({src, dst});
        if (track_success) {
            request.pairResults.push_back({request.count});
        }
    }
    if (request.telemetry) {
        request.telemetry->descCount = request.pairs.size();
    }
    return NIXL_SUCCESS;
}

nixl_status_t
symmetricRuntime::start(symmetricRequest &request, const std::optional<nixl_blob_t> &notif) {
    if (request.telemetry) {
        request.telemetry->startTime = std::chrono::steady_clock::now();
    }
    if (notif) {
        request.transport.notif = notif;
    }
    request.id = ++lastId_;
    if (request.operation == NIXL_READ) {
        return startRead(request);
    }
    const auto start_msg = serialize(writeStart{request.id,
                                                request.count,
                                                payload_slot_bytes,
                                                request.destinationMem,
                                                request.decoder.type,
                                                request.decoder.args.customParam});
    sending_.emplace(request.id, &request);
    const auto status = sendControl(request.peer, start_msg);
    if (status != NIXL_SUCCESS) {
        sending_.erase(request.id);
        return status;
    }
    if (request.telemetry) {
        request.telemetry->postDuration = std::chrono::duration_cast<chrono_period_us_t>(
            std::chrono::steady_clock::now() - request.telemetry->startTime);
    }
    return NIXL_IN_PROG;
}

nixl_status_t
symmetricRuntime::startRead(symmetricRequest &request) {
    request.readReceive = std::make_unique<receiveTransfer>(
        request.destinationMem, request.count, std::move(request.decoder));
    const auto query = serialize(readQuery{request.id,
                                           request.count,
                                           payload_slot_bytes,
                                           request.stride,
                                           request.sourceMem,
                                           request.destinationMem,
                                           request.encoder.type,
                                           request.encoder.args.customParam,
                                           std::move(request.pairs)});
    reading_.emplace(request.id, &request);
    const auto status = sendControl(request.peer, query);
    if (status != NIXL_SUCCESS) {
        reading_.erase(request.id);
        return status;
    }
    if (request.telemetry) {
        request.telemetry->postDuration = std::chrono::duration_cast<chrono_period_us_t>(
            std::chrono::steady_clock::now() - request.telemetry->startTime);
    }
    return NIXL_IN_PROG;
}

nixl_status_t
symmetricRuntime::send(symmetricRequest &request, sendChunk &chunk) {
    auto opts = request.transport;
    opts.notif = serialize(postedChunk{request.id,
                                       chunk.index,
                                       chunk.destination,
                                       chunk.wireBytes,
                                       chunk.raw,
                                       request.operation == NIXL_READ});
    auto source = chunk.raw ? chunk.source : chunk.encoded;
    source.len = chunk.wireBytes;
    auto destination = chunk.destination;
    destination.len = chunk.wireBytes;
    chunk.sending = true;
    auto status = chunk.child.prepare(NIXL_WRITE,
                                      request.sourceMem,
                                      source,
                                      request.destinationMem,
                                      destination,
                                      request.peer,
                                      opts);
    if (status != NIXL_SUCCESS) {
        return status;
    }
    return request.operation == NIXL_WRITE ? postWritePayload(request, chunk) : chunk.child.post();
}

nixl_status_t
symmetricRuntime::postWritePayload(symmetricRequest &request, sendChunk &chunk) {
    // Count actual posts across both slots to keep earlier PUTs pipelined.
    if (request.postedPayloads + 1 == request.count &&
        std::ranges::any_of(request.active, [&chunk](const auto &other) {
            return other && other.get() != &chunk && other->sending && !other->waitingToPost &&
                other->status == NIXL_IN_PROG;
        })) {
        chunk.waitingToPost = true;
        return NIXL_IN_PROG;
    }

    chunk.waitingToPost = false;
    const auto status = chunk.child.post();
    if (status == NIXL_SUCCESS || status == NIXL_IN_PROG) {
        ++request.postedPayloads;
    } else if (request.error == NIXL_SUCCESS) {
        request.error = status;
    }
    return status;
}

nixl_status_t
symmetricRuntime::advanceSend(symmetricRequest &request, sendChunk &chunk) {
    const auto cancelled = [&request] {
        return request.abortRequested || request.error != NIXL_SUCCESS ||
            request.peerStatus.value_or(NIXL_SUCCESS) != NIXL_SUCCESS;
    };
    if (chunk.waitingToPost) {
        if (cancelled()) {
            return chunk.child.close() == NIXL_SUCCESS ? NIXL_SUCCESS : NIXL_IN_PROG;
        }
        chunk.status = postWritePayload(request, chunk);
        return NIXL_IN_PROG;
    }
    if (chunk.sending && chunk.status == NIXL_IN_PROG) {
        chunk.status = chunk.child.poll();
    } else if (!chunk.sending && !chunk.measured &&
               (chunk.status == NIXL_IN_PROG || chunk.status == NIXL_SUCCESS)) {
        // Even an inline post success delivers its size through the event overload.
        const auto codec_status = chunk.child.pollEncode(chunk.encodeEvents);
        if (codec_status != NIXL_IN_PROG) {
            chunk.measured = true;
            if (codec_status == NIXL_SUCCESS) {
                chunk.wireBytes = encodedExtent(chunk.encodeEvents, chunk.source.len);
                if (chunk.wireBytes == 0 && request.error == NIXL_SUCCESS) {
                    request.error = NIXL_ERR_BACKEND;
                }
            } else if (chunk.status == NIXL_SUCCESS && request.error == NIXL_SUCCESS) {
                request.error = codec_status;
            }
        }
        chunk.status = codec_status;
    }
    if (chunk.status == NIXL_IN_PROG) {
        return NIXL_IN_PROG;
    }
    if (chunk.sending && chunk.status < 0 && request.error == NIXL_SUCCESS) {
        request.error = chunk.status;
    }
    if (chunk.child.close() != NIXL_SUCCESS) {
        return NIXL_IN_PROG;
    }
    if (chunk.sending) {
        if (chunk.status == NIXL_SUCCESS) {
            if (request.telemetry) {
                request.telemetry->totalBytes += chunk.wireBytes;
            }
            if (chunk.pairBytes) {
                *chunk.pairBytes += chunk.wireBytes;
            }
        }
        return chunk.status;
    }
    if (cancelled()) {
        return NIXL_SUCCESS;
    }
    if (chunk.status != NIXL_SUCCESS) {
        chunk.raw = true;
        chunk.wireBytes = chunk.source.len;
    }
    chunk.status = send(request, chunk);
    if (chunk.status < 0 && request.error == NIXL_SUCCESS) {
        request.error = chunk.status;
    }
    return NIXL_IN_PROG;
}

nixl_status_t
symmetricRuntime::progressSend(symmetricRequest &request) {
    const auto advance = [this, &request](auto &chunk) {
        auto status = advanceSend(request, *chunk);
        if (status != NIXL_IN_PROG) {
            if (status != NIXL_SUCCESS && request.error == NIXL_SUCCESS) {
                request.error = status;
            }
            chunk.reset();
        }
    };
    for (auto &chunk : request.active) {
        if (chunk && !chunk->waitingToPost) {
            advance(chunk);
        }
    }
    if (request.operation == NIXL_WRITE) {
        // A predecessor in a later slot may have finished during this pass.
        for (auto &chunk : request.active) {
            if (chunk && chunk->waitingToPost) {
                advance(chunk);
            }
        }
    }

    const auto index = memoryIndex(request.sourceMem);
    auto &slots = slots_[index];
    for (size_t slot = 0;
         slot < request.active.size() && request.next < request.count && !request.abortRequested &&
         request.error == NIXL_SUCCESS && request.peerStatus.value_or(NIXL_SUCCESS) == NIXL_SUCCESS;
         ++slot) {
        if (slots[slot] || request.active[slot]) {
            continue;
        }
        const auto &pair = request.pairs[request.pair];
        const auto remaining = pair.source.len - request.offset;
        const size_t length =
            pair.source.len <= payload_slot_bytes ? remaining : std::min(remaining, request.stride);
        const nixlBasicDesc src(pair.source.addr + request.offset, length, pair.source.devId);
        const nixlBasicDesc dst(
            pair.destination.addr + request.offset, length, pair.destination.devId);
        const auto encoded = slotDescriptor(regions_[index], slot, length);
        size_t *pair_bytes =
            request.pairResults.empty() ? nullptr : &request.pairResults[request.pair].wireBytes;
        auto chunk = std::make_unique<sendChunk>(
            agent_, slots[slot], src, dst, encoded, request.next, pair_bytes);
        const auto status = chunk->child.prepare(NIXL_WRITE,
                                                 request.sourceMem,
                                                 src,
                                                 request.sourceMem,
                                                 encoded,
                                                 name_,
                                                 request.encoder.args);
        if (status != NIXL_SUCCESS && status != NIXL_ERR_BACKEND) {
            request.error = status;
            break;
        }
        // A backend setup failure has no codec request to post. Advance it through raw fallback.
        chunk->status = status == NIXL_SUCCESS ? chunk->child.post() : status;
        request.active[slot] = std::move(chunk);
        ++request.next;
        request.offset += length;
        if (request.offset == pair.source.len) {
            ++request.pair;
            request.offset = 0;
        }
    }

    if (std::ranges::any_of(request.active, [](const auto &chunk) { return bool(chunk); })) {
        return NIXL_IN_PROG;
    }
    if (!request.abortRequested && request.error == NIXL_SUCCESS &&
        request.peerStatus.value_or(NIXL_SUCCESS) == NIXL_SUCCESS && request.next < request.count) {
        return NIXL_IN_PROG;
    }
    return request.error;
}

nixl_status_t
symmetricRuntime::progress(symmetricRequest &request) {
    if (request.operation == NIXL_READ) {
        return progressRead(request);
    }
    if (progressSend(request) == NIXL_IN_PROG) {
        return NIXL_IN_PROG;
    }
    if (request.error == NIXL_SUCCESS &&
        (!request.peerStatus ||
         (*request.peerStatus == NIXL_SUCCESS && request.next < request.count))) {
        return NIXL_IN_PROG;
    }

    // For a sender-side error DELETE is best effort after local codec and transport drain.
    // The target can still be decoding and need not send WDONE on this path.
    const auto cleanup = sendControl(request.peer, serialize(writeDelete{request.id}));
    sending_.erase(request.id);
    if (request.error != NIXL_SUCCESS) {
        return request.error;
    }
    if (*request.peerStatus != NIXL_SUCCESS) {
        return *request.peerStatus;
    }
    if (cleanup != NIXL_SUCCESS) {
        return cleanup;
    }
    if (request.transport.notif) {
        const auto status = sendControl(request.peer, *request.transport.notif);
        if (status != NIXL_SUCCESS) {
            return status;
        }
    }
    if (request.telemetry) {
        request.telemetry->xferDuration = std::chrono::duration_cast<chrono_period_us_t>(
            std::chrono::steady_clock::now() - request.telemetry->startTime);
    }
    return NIXL_SUCCESS;
}

nixl_status_t
symmetricRuntime::progressRead(symmetricRequest &request) {
    auto &receive = *request.readReceive;
    const bool busy = progressReceive(receive);
    if (receive.error != NIXL_SUCCESS) {
        if (!request.remoteQuiesced && !request.abortRequested) {
            request.abortRequested = true;
            (void)sendControl(request.peer, serialize(readAbort{request.id}));
        }
        if (busy || !request.remoteQuiesced) {
            return NIXL_IN_PROG;
        }
        reading_.erase(request.id);
        return receive.error;
    }
    if (busy || receive.seen.size() != receive.count) {
        return NIXL_IN_PROG;
    }

    reading_.erase(request.id);
    if (request.transport.notif) {
        const auto status = sendControl(request.peer, *request.transport.notif);
        if (status != NIXL_SUCCESS) {
            return status;
        }
    }
    if (request.telemetry) {
        request.telemetry->xferDuration = std::chrono::duration_cast<chrono_period_us_t>(
            std::chrono::steady_clock::now() - request.telemetry->startTime);
    }
    return NIXL_SUCCESS;
}

void
symmetricRuntime::receive(const std::string &peer, std::string_view message) {
    auto decoded = parseSymmetricMessage(message);
    if (!decoded) {
        return;
    }
    std::visit(
        [&](auto &&value) {
            using message_t = std::remove_cvref_t<decltype(value)>;
            if constexpr (std::is_same_v<message_t, writeStart>) {
                receiveStart(peer, std::move(value));
            } else if constexpr (std::is_same_v<message_t, postedChunk>) {
                receivePosted(peer, value);
            } else if constexpr (std::is_same_v<message_t, writeDone>) {
                receiveDone(peer, value);
            } else if constexpr (std::is_same_v<message_t, writeDelete>) {
                receiveDelete(peer, value);
            } else if constexpr (std::is_same_v<message_t, readQuery>) {
                receiveQuery(peer, std::move(value));
            } else if constexpr (std::is_same_v<message_t, readReject>) {
                receiveReject(peer, value);
            } else if constexpr (std::is_same_v<message_t, readAbort>) {
                receiveAbort(peer, value);
            } else {
                receiveAbortAck(peer, value);
            }
        },
        std::move(*decoded));
}

void
symmetricRuntime::receiveStart(const std::string &peer, writeStart start) {
    const auto key = key_t(peer, start.id);
    if (receiving_.contains(key)) {
        return;
    }
    codecOptions decoder;
    const auto status = start.slotBytes != payload_slot_bytes || start.chunks == 0 ||
            start.chunks > uint64_t{std::numeric_limits<int>::max()} * max_chunks_per_descriptor ?
        NIXL_ERR_INVALID_PARAM :
        resolvePeerCodec(codecs_, start.codec, start.parameters, start.mem, decoder);
    auto request = std::make_unique<receiveTransfer>(start.mem, start.chunks, std::move(decoder));
    request->error = status;
    auto early = earlyPosted_.extract(key);
    if (status != NIXL_SUCCESS) {
        completeReceive(peer, start.id, *request);
    }
    receiving_.emplace(key, std::move(request));
    if (status == NIXL_SUCCESS && !early.empty()) {
        for (const auto &posted : early.mapped()) {
            receivePosted(peer, posted);
        }
    }
}

void
symmetricRuntime::receivePosted(const std::string &peer, const postedChunk &posted) {
    receiveTransfer *request = nullptr;
    symmetricRequest *read = nullptr;
    if (posted.read) {
        read = findRead(peer, posted.id);
        if (read) {
            request = read->readReceive.get();
        }
    } else {
        const key_t key(peer, posted.id);
        const auto it = receiving_.find(key);
        if (it == receiving_.end()) {
            earlyPosted_[key].push_back(posted);
            return;
        }
        request = it->second.get();
    }
    if (!request || request->done || request->deleted || posted.index >= request->count ||
        !request->seen.insert(posted.index).second || request->error != NIXL_SUCCESS) {
        return;
    }
    if (posted.wireBytes == 0 || posted.wireBytes > posted.destination.len ||
        posted.destination.len > payload_slot_bytes ||
        (posted.raw && posted.wireBytes != posted.destination.len)) {
        request->error = NIXL_ERR_INVALID_PARAM;
        request->pending.clear();
        return;
    }
    if (read && read->telemetry) {
        read->telemetry->totalBytes += posted.wireBytes;
    }
    if (read && !read->pairResults.empty()) {
        // POSTED uses a chunk index in request order. The cumulative ends map it to its pair.
        const auto pair = std::ranges::upper_bound(
            read->pairResults, posted.index, {}, &symmetricRequest::pairResult::endChunk);
        pair->wireBytes += posted.wireBytes;
    }
    if (!posted.raw) {
        request->pending.push_back(posted);
    }
}

void
symmetricRuntime::receiveDone(const std::string &peer, const writeDone &done) {
    const auto it = sending_.find(done.id);
    if (it != sending_.end() && it->second->peer == peer && !it->second->peerStatus) {
        it->second->peerStatus = done.status;
    }
}

void
symmetricRuntime::receiveDelete(const std::string &peer, const writeDelete &remove) {
    const key_t key(peer, remove.id);
    earlyPosted_.erase(key);
    const auto it = receiving_.find(key);
    if (it != receiving_.end()) {
        it->second->deleted = true;
        it->second->pending.clear();
    }
}

void
symmetricRuntime::receiveQuery(const std::string &peer, readQuery query) {
    const key_t key(peer, query.id);
    if (serving_.contains(key)) {
        return;
    }
    const auto reject = [&](nixl_status_t status) {
        (void)sendControl(peer, serialize(readReject{query.id, status}));
    };
    if (query.slotBytes != payload_slot_bytes || query.chunks == 0 || query.pairs.empty() ||
        query.stride > payload_slot_bytes) {
        reject(NIXL_ERR_INVALID_PARAM);
        return;
    }

    auto request = std::make_unique<symmetricRequest>();
    const auto status =
        resolvePeerCodec(codecs_, query.codec, query.parameters, query.sourceMem, request->encoder);
    if (status != NIXL_SUCCESS) {
        reject(status);
        return;
    }
    const auto &region = regions_[memoryIndex(query.sourceMem)];
    const auto alignment = request->encoder.alignment;
    if (region.addr % alignment != 0 || payload_slot_bytes % alignment != 0 ||
        query.stride % alignment != 0 || query.stride % request->encoder.granularity != 0) {
        reject(NIXL_ERR_INVALID_PARAM);
        return;
    }
    uint64_t count = 0;
    for (const auto &pair : query.pairs) {
        if (!meetsGeometry(pair.source, request->encoder) || !validRange(pair.destination) ||
            pair.source.devId != region.devId || pair.source.len != pair.destination.len ||
            (pair.source.len > payload_slot_bytes && query.stride == 0)) {
            reject(NIXL_ERR_INVALID_PARAM);
            return;
        }
        const size_t chunks =
            pair.source.len <= payload_slot_bytes ? 1 : 1 + (pair.source.len - 1) / query.stride;
        if (chunks > max_chunks_per_descriptor) {
            reject(NIXL_ERR_INVALID_PARAM);
            return;
        }
        count += chunks;
    }
    if (count != query.chunks) {
        reject(NIXL_ERR_INVALID_PARAM);
        return;
    }

    request->operation = NIXL_READ;
    request->encoder.args.trackFlags = NIXL_XFER_TRACK_SUCCESSES;
    request->id = query.id;
    request->peer = peer;
    request->sourceMem = query.sourceMem;
    request->destinationMem = query.destinationMem;
    request->stride = query.stride;
    request->count = count;
    request->pairs = std::move(query.pairs);
    serving_.emplace(key, std::move(request));
}

symmetricRequest *
symmetricRuntime::findRead(const std::string &peer, uint64_t id) {
    const auto it = reading_.find(id);
    return it != reading_.end() && it->second->peer == peer ? it->second : nullptr;
}

void
symmetricRuntime::receiveReject(const std::string &peer, const readReject &reject) {
    if (auto *request = findRead(peer, reject.id)) {
        auto &receive = *request->readReceive;
        if (receive.error == NIXL_SUCCESS) {
            receive.error = reject.status;
            receive.pending.clear();
        }
        request->remoteQuiesced = true;
    }
}

void
symmetricRuntime::receiveAbort(const std::string &peer, const readAbort &abort) {
    const auto it = serving_.find({peer, abort.id});
    if (it == serving_.end()) {
        // The responder can have finished the last WRITE before the initiator decodes it.
        (void)sendControl(peer, serialize(readAbortAck{abort.id}));
    } else {
        it->second->abortRequested = true;
    }
}

void
symmetricRuntime::receiveAbortAck(const std::string &peer, const readAbortAck &ack) {
    if (auto *request = findRead(peer, ack.id); request && request->abortRequested) {
        request->remoteQuiesced = true;
    }
}

nixl_status_t
symmetricRuntime::advanceReceive(receiveTransfer &request,
                                 const postedChunk &posted,
                                 size_t slot,
                                 bool &busy) {
    const auto index = memoryIndex(request.mem);
    const auto buffer = slotDescriptor(regions_[index], slot + 2, posted.destination.len);
    if (posted.wireBytes == 0 || posted.wireBytes > posted.destination.len ||
        posted.destination.len > payload_slot_bytes || posted.destination.devId != buffer.devId ||
        buffer.addr % request.decoder.alignment != 0 ||
        !meetsGeometry(posted.destination, request.decoder)) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const auto &dst = posted.destination;
    for (const auto &region : regions_) {
        if (dst.addr < region.addr + region.len && region.addr < dst.addr + dst.len) {
            return NIXL_ERR_INVALID_PARAM;
        }
    }

    auto chunk = std::make_unique<receiveChunk>(agent_, busy);
    const auto status = chunk->child.prepare(
        NIXL_READ, request.mem, dst, request.mem, buffer, name_, request.decoder.args);
    if (status != NIXL_SUCCESS) {
        return status;
    }
    chunk->copyStatus = chunk->copy.start(request.mem, posted, buffer, copyStream_);
    request.active[slot] = std::move(chunk);
    return NIXL_SUCCESS;
}

nixl_status_t
symmetricRuntime::sendControl(const std::string &peer, const nixl_blob_t &message) const {
    return agent_.genNotif(peer, message);
}

void
symmetricRuntime::completeReceive(const std::string &peer, uint64_t id, receiveTransfer &request) {
    request.done = true;
    (void)sendControl(peer, serialize(writeDone{id, request.error}));
}

bool
symmetricRuntime::progressReceive(receiveTransfer &request) {
    for (auto &chunk : request.active) {
        if (!chunk) {
            continue;
        }
        if (chunk->copyStatus == NIXL_IN_PROG) {
            chunk->copyStatus = chunk->copy.poll();
            if (chunk->copyStatus == NIXL_IN_PROG) {
                continue;
            }
        }
        if (chunk->status == NIXL_ERR_NOT_POSTED || chunk->status == NIXL_ERR_NOT_ALLOWED) {
            if (chunk->copyStatus == NIXL_SUCCESS && request.error == NIXL_SUCCESS &&
                !request.deleted) {
                chunk->status = chunk->child.post();
                if (chunk->status == NIXL_ERR_NOT_ALLOWED) {
                    continue;
                }
            } else {
                chunk->status = chunk->copyStatus;
            }
        } else if (chunk->status == NIXL_IN_PROG) {
            chunk->status = chunk->child.poll();
        }
        if (chunk->status == NIXL_IN_PROG || chunk->child.close() != NIXL_SUCCESS) {
            continue;
        }
        if (chunk->status < 0 && request.error == NIXL_SUCCESS) {
            request.error = chunk->status;
            request.pending.clear();
        }
        chunk.reset();
    }

    if (!request.done && !request.deleted) {
        for (size_t slot = 0; slot < request.active.size() && !request.pending.empty(); ++slot) {
            auto &taken = slots_[memoryIndex(request.mem)][slot + 2];
            if (taken || request.active[slot]) {
                continue;
            }
            auto status = advanceReceive(request, request.pending.front(), slot, taken);
            if (status != NIXL_SUCCESS) {
                request.error = status;
                request.pending.clear();
                break;
            }
            request.pending.pop_front();
        }
    }
    const bool active =
        std::ranges::any_of(request.active, [](const auto &chunk) { return bool(chunk); });
    return active || !request.pending.empty();
}

bool
symmetricRuntime::progressPeers() {
    bool busy = false;
    for (auto it = receiving_.begin(); it != receiving_.end();) {
        auto &[key, request_ptr] = *it;
        auto &request = *request_ptr;
        const bool receiving = progressReceive(request);
        if (!receiving && request.deleted) {
            it = receiving_.erase(it);
            continue;
        }
        if (!receiving && !request.done && request.seen.size() == request.count) {
            completeReceive(key.first, key.second, request);
        }
        busy = busy || receiving;
        ++it;
    }
    for (auto it = serving_.begin(); it != serving_.end();) {
        auto &[key, request_ptr] = *it;
        auto &request = *request_ptr;
        const auto status = progressSend(request);
        if (status == NIXL_IN_PROG) {
            busy = true;
            ++it;
            continue;
        }
        if (request.abortRequested) {
            (void)sendControl(key.first, serialize(readAbortAck{key.second}));
        } else if (status != NIXL_SUCCESS) {
            (void)sendControl(key.first, serialize(readReject{key.second, status}));
        }
        it = serving_.erase(it);
    }
    return busy;
}

} // namespace nixlOperations
