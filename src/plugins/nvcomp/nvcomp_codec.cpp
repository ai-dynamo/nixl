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

#include "nvcomp_codec.h"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <string>
#include <utility>
#include <cuda_runtime.h>
#include "nixl_log.h"

namespace nixl::nvcomp {

namespace {
    constexpr size_t max_chunks = chunkCount(max_plain_bytes);
    constexpr size_t temp_alignment = 256;
    constexpr size_t actual_sizes_offset =
        max_chunks * (sizeof(const void *) + sizeof(void *) + sizeof(size_t));
    constexpr size_t status_offset = actual_sizes_offset + max_chunks * sizeof(size_t);
    constexpr size_t failure_offset = status_offset + max_chunks * sizeof(nvcompStatus_t);
    constexpr size_t verification_offset = failure_offset + sizeof(unsigned int);
    constexpr size_t temp_offset =
        alignUp(verification_offset + verification_words * sizeof(unsigned int), temp_alignment);

    const auto decode_options = [] {
        auto options = nvcompBatchedANSDecompressDefaultOpts;
        options.skip_validate = 0;
        return options;
    }();

    void
    requireCuda(cudaError_t status, const char *operation) {
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
        }
    }

    void
    requireNvcomp(nvcompStatus_t status, const char *operation) {
        if (status != nvcompSuccess) {
            throw std::runtime_error(std::string(operation) + ": nvCOMP status " +
                                     std::to_string(status));
        }
    }

    bool
    cudaOk(cudaError_t status, const char *operation) {
        if (status != cudaSuccess) {
            NIXL_ERROR << "NVCOMP: " << operation << ": " << cudaGetErrorString(status);
            return false;
        }
        return true;
    }

    // These CUDA runtime errors require restarting the process before further CUDA work.
    bool
    isProcessFatalCudaError(cudaError_t status) {
        switch (status) {
        case cudaErrorContained:
        case cudaErrorIllegalAddress:
        case cudaErrorLaunchTimeout:
        case cudaErrorAssert:
        case cudaErrorHardwareStackError:
        case cudaErrorIllegalInstruction:
        case cudaErrorMisalignedAddress:
        case cudaErrorInvalidAddressSpace:
        case cudaErrorInvalidPc:
        case cudaErrorLaunchFailure:
        case cudaErrorTensorMemoryLeak:
        case cudaErrorMpsClientTerminated:
            return true;
        default:
            return false;
        }
    }

    int
    streamDevice(cudaStream_t stream) {
        int device = 0;
        requireCuda(cudaStreamGetDevice(stream, &device), "cudaStreamGetDevice");
        return device;
    }

    nvcompBatchedANSCompressOpts_t
    compressOptions(const dataTypeInfo &type) {
        nvcompBatchedANSCompressOpts_t options{};
        options.type = nvcomp_rANS;
        options.data_type = type.type;
        options.states_per_lane = 1;
        options.histogram_reduction_log2 = 4;
        options.enable_compaction = 1;
        return options;
    }

    nvcompAlignmentRequirements_t
    compressionAlignments(nvcompBatchedANSCompressOpts_t options) {
        nvcompAlignmentRequirements_t alignments{};
        requireNvcomp(nvcompBatchedANSCompressGetRequiredAlignments(options, &alignments),
                      "query ANS encode alignments");
        return alignments;
    }

    nvcompAlignmentRequirements_t
    decompressionAlignments() {
        nvcompAlignmentRequirements_t alignments{};
        requireNvcomp(nvcompBatchedANSDecompressGetRequiredAlignments(decode_options, &alignments),
                      "query ANS decode alignments");
        return alignments;
    }

    ansRequirements
    externalRequirements(const dataTypeInfo &type,
                         const nvcompAlignmentRequirements_t &encode,
                         const nvcompAlignmentRequirements_t &decode) {
        return {std::max({frame_alignment, encode.input, decode.output}),
                std::max({type.elementBytes, encode.input, decode.output})};
    }

    class cudaDeviceScope {
    public:
        explicit cudaDeviceScope(int device) : device_(device) {
            status_ = cudaGetDevice(&previous_);
            if (status_ == cudaSuccess && previous_ != device_) {
                status_ = cudaSetDevice(device_);
            }
        }

        ~cudaDeviceScope() {
            if (status_ == cudaSuccess && previous_ != device_) {
                cudaOk(cudaSetDevice(previous_), "restore CUDA device");
            }
        }

        cudaDeviceScope(const cudaDeviceScope &) = delete;
        cudaDeviceScope &
        operator=(const cudaDeviceScope &) = delete;

        cudaError_t
        status() const {
            return status_;
        }

    private:
        int device_;
        int previous_ = 0;
        cudaError_t status_;
    };

    bool
    overlaps(const std::byte *src, size_t plain_bytes, const std::byte *dst, size_t capacity) {
        const auto from = reinterpret_cast<uintptr_t>(src);
        const auto to = reinterpret_cast<uintptr_t>(dst);
        return to >= from ? to - from < plain_bytes : from - to < capacity;
    }

} // namespace

void
completionFence::record(cudaEvent_t event, cudaStream_t stream, bool submitted) {
    const bool recorded = cudaOk(cudaEventRecord(event, stream), "record ANS completion event");
    event_ = recorded ? event : nullptr;
    failed_ = !submitted || !recorded;
}

nixl_status_t
completionFence::poll(cudaStream_t stream, int device) {
    const auto fail = [this](cudaError_t status, const char *operation) {
        if (!failed_) {
            cudaOk(status, operation);
            failed_ = true;
        }
    };

    // Events can be queried from a different current device. Keep the event after
    // a query error so a later call can still fence only the recorded work.
    auto event_status = cudaErrorNotReady;
    if (event_) {
        event_status = cudaEventQuery(event_);
        if (event_status == cudaSuccess) {
            return failed_ ? NIXL_ERR_BACKEND : NIXL_SUCCESS;
        }
        if (event_status == cudaErrorNotReady) {
            return NIXL_IN_PROG;
        }
        fail(event_status, "query ANS completion event");
    }

    // A missing or failing event leaves a stream query as a fallback. For the
    // default stream the current device must be the device used for submission.
    const cudaDeviceScope device_scope(device);
    const bool selected = device_scope.status() == cudaSuccess;
    const auto stream_status = selected ? cudaStreamQuery(stream) : device_scope.status();
    if (stream_status == cudaSuccess) {
        return failed_ ? NIXL_ERR_BACKEND : NIXL_SUCCESS;
    }
    if (isProcessFatalCudaError(event_status) || isProcessFatalCudaError(stream_status)) {
        NIXL_FATAL << "NVCOMP: cannot fence ANS work while polling on CUDA device " << device
                   << ": completion event: "
                   << (event_ ? cudaGetErrorString(event_status) : "unavailable") << ", "
                   << (selected ? "stream query: " : "device selection: ")
                   << cudaGetErrorString(stream_status);
    }
    if (!selected || stream_status != cudaErrorNotReady) {
        fail(stream_status,
             selected ? "query ANS stream completion" :
                        "select CUDA stream device for ANS progress");
    }
    return NIXL_IN_PROG;
}

void
completionFence::drain(cudaStream_t stream, int device, const char *operation) const {
    const auto event_status =
        event_ ? cudaEventSynchronize(event_) : cudaErrorInvalidResourceHandle;
    if (event_status == cudaSuccess) {
        return;
    }

    const cudaDeviceScope device_scope(device);
    const bool selected = device_scope.status() == cudaSuccess;
    const auto stream_status = selected ? cudaStreamSynchronize(stream) : device_scope.status();
    if (stream_status != cudaSuccess) {
        // A terminal return would let the caller reuse potentially live buffers.
        NIXL_FATAL << "NVCOMP: cannot fence " << operation << " during teardown on CUDA device "
                   << device << ": completion event: "
                   << (event_ ? cudaGetErrorString(event_status) : "unavailable") << ", "
                   << (selected ? "stream synchronization: " : "device selection: ")
                   << cudaGetErrorString(stream_status);
    }
}

codec::codec(cudaStream_t stream, size_t word_limit)
    : stream_(stream),
      device_(streamDevice(stream)) {
    if (word_limit == 0 || word_limit > verification_words) {
        throw std::invalid_argument("NVCOMP: invalid verification table limit");
    }
    for (size_t i = 0; i < word_limit; ++i) {
        freeWords_[i / bitsPerWord] |= uint64_t{1} << (i % bitsPerWord);
    }
    const cudaDeviceScope device_scope(device_);
    requireCuda(device_scope.status(), "select CUDA stream device");
    requireCuda(getScanScratchSize(max_chunks, stream_, scanBytes_), "size ANS offset scan");
    scratchBytes_ = scanBytes_;

    decodeAlignments_ = decompressionAlignments();
    if (decodeAlignments_.input > frame_alignment || decodeAlignments_.temp > temp_alignment) {
        throw std::runtime_error("NVCOMP: ANS decode alignment exceeds frame or scratch alignment");
    }
    size_t decode_temp_bytes = 0;
    requireNvcomp(
        nvcompBatchedANSDecompressGetTempSize(
            max_chunks, chunk_bytes, decode_options, &decode_temp_bytes, max_plain_bytes, stream_),
        "size ANS decode scratch");
    scratchBytes_ = std::max(scratchBytes_, decode_temp_bytes);
    for (size_t i = 0; i < layouts_.size(); ++i) {
        auto &layout = layouts_[i];
        const auto &type = data_types[i];
        layout.options = compressOptions(type);
        const auto alignments = compressionAlignments(layout.options);
        if (alignments.output > frame_alignment || alignments.temp > temp_alignment) {
            throw std::runtime_error(
                "NVCOMP: ANS alignment exceeds the frame or scratch alignment");
        }
        layout.requirements = externalRequirements(type, alignments, decodeAlignments_);

        size_t max_output = 0;
        requireNvcomp(
            nvcompBatchedANSCompressGetMaxOutputChunkSize(chunk_bytes, layout.options, &max_output),
            "query ANS output bound");
        if (max_output > max_compressed_chunk_bytes) {
            throw std::runtime_error("NVCOMP: ANS chunk bound exceeds the two-phase split ratio");
        }
        layout.stride = alignUp(std::max(max_output, chunk_bytes), frame_alignment);
        requireCuda(getCoalesceLaunch(layout.stride, stream_, layout.launch),
                    "configure ANS coalescing");

        size_t temp_bytes = 0;
        requireNvcomp(
            nvcompBatchedANSCompressGetTempSize(
                max_chunks, chunk_bytes, layout.options, &temp_bytes, max_plain_bytes, stream_),
            "size ANS encode scratch");
        scratchBytes_ = std::max(scratchBytes_, temp_bytes);
    }

    requireCuda(cudaMallocHost(&hostResults_, word_limit * sizeof(*hostResults_)),
                "allocate ANS decode results");
    const auto status = cudaMalloc(&scratch_, temp_offset + scratchBytes_);
    if (status != cudaSuccess) {
        cudaOk(cudaFreeHost(hostResults_), "free ANS decode results");
        requireCuda(status, "allocate ANS workspace");
    }
    deviceResults_ = reinterpret_cast<unsigned int *>(scratch_ + verification_offset);
}

codec::~codec() {
    const cudaDeviceScope device_scope(device_);
    cudaOk(device_scope.status(), "select CUDA stream device for workspace destruction");
    cudaOk(cudaFree(scratch_), "free ANS workspace");
    cudaOk(cudaFreeHost(hostResults_), "free ANS decode results");
    for (auto *result : idleEncodeResults_) {
        if (result) {
            cudaOk(cudaFreeHost(result), "free ANS phase result");
        }
    }
}

uint64_t *
codec::acquireEncodeResult() {
    {
        const std::lock_guard lock(mutex_);
        for (auto &result : idleEncodeResults_) {
            if (result) {
                return std::exchange(result, nullptr);
            }
        }
    }
    uint64_t *result = nullptr;
    requireCuda(cudaMallocHost(&result, sizeof(*result)), "allocate ANS phase result");
    return result;
}

void
codec::releaseEncodeResult(uint64_t *result) {
    {
        const std::lock_guard lock(mutex_);
        const auto slot = std::ranges::find(idleEncodeResults_, nullptr);
        if (slot != idleEncodeResults_.end()) {
            *slot = result;
            return;
        }
    }
    cudaOk(cudaFreeHost(result), "free ANS phase result");
}

std::array<ansRequirements, data_types.size()>
codec::queryRequirements() {
    const auto decode = decompressionAlignments();
    std::array<ansRequirements, data_types.size()> requirements{};
    for (size_t i = 0; i < requirements.size(); ++i) {
        const auto &type = data_types[i];
        requirements[i] =
            externalRequirements(type, compressionAlignments(compressOptions(type)), decode);
    }
    return requirements;
}

int
codec::device() const {
    return device_;
}

nixl_status_t
codec::prepare(const std::byte *src,
               size_t plain_bytes,
               std::byte *dst,
               size_t capacity,
               nvcompType_t type,
               std::unique_ptr<encodeRequest> &request) {
    const auto info = std::ranges::find(data_types, type, &dataTypeInfo::type);
    if (info == data_types.end() || !src || !dst || plain_bytes == 0 ||
        plain_bytes > max_plain_bytes || capacity == 0) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const auto index = static_cast<size_t>(info - data_types.begin());
    const auto requirements = layouts_[index].requirements;
    if (plain_bytes % requirements.granularity != 0 ||
        reinterpret_cast<uintptr_t>(src) % requirements.alignment != 0 ||
        reinterpret_cast<uintptr_t>(dst) % requirements.alignment != 0 ||
        overlaps(src, plain_bytes, dst, capacity)) {
        return NIXL_ERR_INVALID_PARAM;
    }
    try {
        request.reset(new encodeRequest(*this, src, plain_bytes, dst, capacity, index));
    }
    catch (const std::exception &error) {
        NIXL_ERROR << "NVCOMP: " << error.what();
        return NIXL_ERR_BACKEND;
    }
    return NIXL_SUCCESS;
}

bool
codec::enqueueCompress(const std::byte *src,
                       size_t plain_bytes,
                       std::byte *dst,
                       const ansLayout &layout) {
    const size_t chunks = chunkCount(plain_bytes);
    auto **inputs = reinterpret_cast<const void **>(scratch_);
    auto **outputs = reinterpret_cast<void **>(scratch_ + max_chunks * sizeof(const void *));
    auto *input_sizes = reinterpret_cast<size_t *>(outputs + max_chunks);
    auto *statuses = reinterpret_cast<nvcompStatus_t *>(scratch_ + status_offset);
    auto *failed = reinterpret_cast<unsigned int *>(scratch_ + failure_offset);
    auto *temp = scratch_ + temp_offset;
    if (!cudaOk(prepareCompression(src,
                                   plain_bytes,
                                   dst,
                                   layout.stride,
                                   chunks,
                                   inputs,
                                   input_sizes,
                                   outputs,
                                   statuses,
                                   failed,
                                   stream_),
                "initialize ANS phase")) {
        return false;
    }

    auto *sizes = reinterpret_cast<size_t *>(dst + sizeof(phaseHeader)) + chunks;
    const auto status = nvcompBatchedANSCompressAsync(inputs,
                                                      input_sizes,
                                                      chunk_bytes,
                                                      chunks,
                                                      temp,
                                                      scratchBytes_,
                                                      outputs,
                                                      sizes,
                                                      layout.options,
                                                      statuses,
                                                      stream_);
    if (status != nvcompSuccess) {
        NIXL_ERROR << "NVCOMP: ANS compression submission failed with status " << status;
        return false;
    }
    return cudaOk(packCompressed(dst,
                                 outputs,
                                 chunks,
                                 layout.stride,
                                 statuses,
                                 failed,
                                 temp,
                                 scanBytes_,
                                 layout.launch,
                                 stream_),
                  "pack ANS phase");
}

encodeRequest::encodeRequest(codec &codec,
                             const std::byte *src,
                             size_t plain_bytes,
                             std::byte *dst,
                             size_t capacity,
                             size_t layout_index)
    : codec_(codec),
      src_(src),
      plainBytes_(plain_bytes),
      dst_(dst),
      capacity_(capacity),
      layoutIndex_(layout_index) {
    const cudaDeviceScope device_scope(codec_.device_);
    requireCuda(device_scope.status(), "select CUDA stream device");
    payloadBytes_ = codec_.acquireEncodeResult();
    const auto status = cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming);
    if (status != cudaSuccess) {
        codec_.releaseEncodeResult(payloadBytes_);
        requireCuda(status, "create ANS completion event");
    }
}

encodeRequest::~encodeRequest() {
    if (status_ == NIXL_IN_PROG) {
        completion_.drain(codec_.stream_, codec_.device_, "WRITE");
    }
    const cudaDeviceScope device_scope(codec_.device_);
    cudaOk(device_scope.status(), "select CUDA stream device for request destruction");
    cudaOk(cudaEventDestroy(ready_), "destroy ANS completion event");
    codec_.releaseEncodeResult(payloadBytes_);
}

nixl_status_t
encodeRequest::post() {
    if (status_ == NIXL_IN_PROG) {
        return NIXL_ERR_REPOST_ACTIVE;
    }
    encodedBytes_ = 0;
    firstBytes_ = phaseOneBytes(plainBytes_);
    if (firstBytes_ == 0 ||
        !fits(capacity_, 0, chunkCount(firstBytes_), codec_.layouts_[layoutIndex_].stride)) {
        return finish(NIXL_ERR_NOT_SUPPORTED);
    }
    return enqueue(state_t::FIRST, 0, firstBytes_, 0);
}

nixl_status_t
encodeRequest::enqueue(state_t next, size_t src_offset, size_t plain_bytes, size_t dst_offset) {
    const cudaDeviceScope device_scope(codec_.device_);
    if (!cudaOk(device_scope.status(), "select CUDA stream device")) {
        return finish(NIXL_ERR_BACKEND);
    }

    const std::lock_guard lock(codec_.mutex_);
    const auto *src = src_ + src_offset;
    auto *dst = dst_ + dst_offset;
    const auto stream = codec_.stream_;
    bool queued = false;
    if (next == state_t::TAIL_COPY) {
        queued =
            cudaOk(writeCopyHeader(dst, plain_bytes, stream), "write ANS copy header") &&
            cudaOk(
                cudaMemcpyAsync(
                    dst + sizeof(phaseHeader), src, plain_bytes, cudaMemcpyDeviceToDevice, stream),
                "copy ANS tail");
    } else {
        queued = codec_.enqueueCompress(src, plain_bytes, dst, codec_.layouts_[layoutIndex_]) &&
            cudaOk(cudaMemcpyAsync(payloadBytes_,
                                   dst + offsetof(phaseHeader, payloadSize),
                                   sizeof(*payloadBytes_),
                                   cudaMemcpyDeviceToHost,
                                   stream),
                   "read packed ANS bytes");
    }

    // Even a failed submission can leave kernels referencing the caller's buffers.
    completion_.record(ready_, stream, queued);
    state_ = next;
    status_ = NIXL_IN_PROG;
    return status_;
}

nixl_status_t
encodeRequest::poll() {
    if (status_ != NIXL_IN_PROG) {
        return status_;
    }

    const auto ready = completion_.poll(codec_.stream_, codec_.device_);
    if (ready != NIXL_SUCCESS) {
        return ready == NIXL_IN_PROG ? ready : finish(ready);
    }

    const size_t tail_bytes = plainBytes_ - firstBytes_;
    if (state_ == state_t::TAIL_COPY) {
        encodedBytes_ = tailOffset_ + sizeof(phaseHeader) + tail_bytes;
        return finish(NIXL_SUCCESS);
    }

    const bool first = state_ == state_t::FIRST;
    const size_t offset = first ? 0 : tailOffset_;
    const size_t chunks = chunkCount(first ? firstBytes_ : tail_bytes);
    const size_t stride = codec_.layouts_[layoutIndex_].stride;
    if (*payloadBytes_ == 0 || *payloadBytes_ > chunks * stride ||
        !fits(capacity_ - offset, *payloadBytes_, chunks)) {
        return finish(NIXL_ERR_BACKEND);
    }
    const size_t end = offset + sizeof(phaseHeader) + tableBytes(chunks) + *payloadBytes_;
    if (!first) {
        encodedBytes_ = end;
        return finish(NIXL_SUCCESS);
    }

    if (end > firstBytes_) {
        return finish(NIXL_ERR_NOT_SUPPORTED);
    }
    tailOffset_ = alignUp(end, frame_alignment);
    if (tailOffset_ > capacity_) {
        return finish(NIXL_ERR_NOT_SUPPORTED);
    }
    const auto action = selectTail(capacity_ - tailOffset_, tail_bytes, stride);
    if (!action) {
        return finish(NIXL_ERR_NOT_SUPPORTED);
    }
    const auto next =
        *action == phase_action::COMPRESS ? state_t::TAIL_COMPRESS : state_t::TAIL_COPY;
    return enqueue(next, firstBytes_, tail_bytes, tailOffset_);
}

nixl_status_t
encodeRequest::finish(nixl_status_t status) {
    status_ = status;
    return status_;
}

size_t
encodeRequest::encodedBytes() const {
    return encodedBytes_;
}

nixl_status_t
codec::prepareDecode(std::span<const decodePair> pairs,
                     nvcompType_t type,
                     std::unique_ptr<decodeRequest> &request) {
    const auto info = std::ranges::find(data_types, type, &dataTypeInfo::type);
    if (info == data_types.end() || pairs.empty()) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const auto index = static_cast<size_t>(info - data_types.begin());
    const auto requirements = layouts_[index].requirements;
    for (const auto &pair : pairs) {
        if (!pair.source || !pair.destination || pair.bytes == 0 ||
            pair.bytes % requirements.granularity != 0 ||
            reinterpret_cast<uintptr_t>(pair.source) % requirements.alignment != 0 ||
            reinterpret_cast<uintptr_t>(pair.destination) % requirements.alignment != 0 ||
            overlaps(pair.source, pair.bytes, pair.destination, pair.bytes)) {
            return NIXL_ERR_INVALID_PARAM;
        }
    }

    try {
        const cudaDeviceScope device_scope(device_);
        requireCuda(device_scope.status(), "select CUDA stream device for decode preparation");
        auto prepared = std::unique_ptr<decodeRequest>(new decodeRequest(*this, pairs));
        for (auto &pair : prepared->pairs_) {
            requireCuda(cudaEventCreateWithFlags(&pair.event, cudaEventDisableTiming),
                        "create ANS decode completion event");
        }
        request = std::move(prepared);
    }
    catch (const std::exception &error) {
        NIXL_ERROR << "NVCOMP: " << error.what();
        return NIXL_ERR_BACKEND;
    }
    return NIXL_SUCCESS;
}

std::optional<size_t>
codec::reserveWord() {
    const std::lock_guard lock(mutex_);
    for (size_t i = 0; i < freeWords_.size(); ++i) {
        auto &free = freeWords_[i];
        if (free != 0) {
            const auto bit = std::countr_zero(free);
            free &= free - 1;
            return i * bitsPerWord + bit;
        }
    }
    return std::nullopt;
}

void
codec::releaseWord(size_t word) {
    const std::lock_guard lock(mutex_);
    freeWords_[word / bitsPerWord] |= uint64_t{1} << (word % bitsPerWord);
}

bool
codec::enqueueDecompress(const std::byte *tables,
                         std::byte *dst,
                         const phaseHeader &header,
                         size_t word) {
    const size_t chunks = header.numChunks;
    const auto *offsets = reinterpret_cast<const size_t *>(tables);
    const auto *sizes = offsets + chunks;
    const auto *payload = reinterpret_cast<const std::byte *>(sizes + chunks);
    auto **inputs = reinterpret_cast<const void **>(scratch_);
    auto **outputs = reinterpret_cast<void **>(scratch_ + max_chunks * sizeof(const void *));
    auto *expected_sizes = reinterpret_cast<size_t *>(outputs + max_chunks);
    auto *actual_sizes = reinterpret_cast<size_t *>(scratch_ + actual_sizes_offset);
    auto *statuses = reinterpret_cast<nvcompStatus_t *>(scratch_ + status_offset);

    if (!cudaOk(prepareDecompression(payload,
                                     offsets,
                                     dst,
                                     header.originalSize,
                                     chunks,
                                     inputs,
                                     outputs,
                                     expected_sizes,
                                     statuses,
                                     stream_),
                "initialize ANS decode phase")) {
        return false;
    }
    const auto status = nvcompBatchedANSDecompressAsync(inputs,
                                                        sizes,
                                                        expected_sizes,
                                                        actual_sizes,
                                                        chunks,
                                                        scratch_ + temp_offset,
                                                        scratchBytes_,
                                                        outputs,
                                                        decode_options,
                                                        statuses,
                                                        stream_);
    if (status != nvcompSuccess) {
        NIXL_ERROR << "NVCOMP: ANS decompression submission failed with status " << status;
        return false;
    }
    return cudaOk(
               verifyDecompression(
                   actual_sizes, expected_sizes, statuses, chunks, deviceResults_ + word, stream_),
               "verify decoded ANS chunks") &&
        cudaOk(cudaMemcpyAsync(&hostResults_[word].status,
                               deviceResults_ + word,
                               sizeof(hostResults_[word].status),
                               cudaMemcpyDeviceToHost,
                               stream_),
               "copy ANS verification result");
}

decodeRequest::decodeRequest(codec &owner, std::span<const decodePair> pairs) : codec_(owner) {
    pairs_.reserve(pairs.size());
    for (const auto &pair : pairs) {
        pairState state{};
        state.buffers = pair;
        pairs_.push_back(state);
    }
}

decodeRequest::~decodeRequest() {
    for (auto &pair : pairs_) {
        if (pair.word) {
            pair.completion.drain(codec_.stream_, codec_.device_, "READ");
            codec_.releaseWord(*pair.word);
        }
    }
    const cudaDeviceScope device_scope(codec_.device_);
    cudaOk(device_scope.status(), "select CUDA device for decode event destruction");
    for (const auto &pair : pairs_) {
        if (pair.event) {
            cudaOk(cudaEventDestroy(pair.event), "destroy ANS decode event");
        }
    }
}

nixl_status_t
decodeRequest::post() {
    if (status_ == NIXL_IN_PROG) {
        return NIXL_ERR_REPOST_ACTIVE;
    }
    nextPair_ = 0;
    completed_ = 0;
    deviceError_ = false;
    for (auto &pair : pairs_) {
        pair.sourceOffset = 0;
        pair.destOffset = 0;
        pair.result = NIXL_IN_PROG;
    }

    const cudaDeviceScope device_scope(codec_.device_);
    if (!cudaOk(device_scope.status(), "select CUDA device for ANS decode")) {
        status_ = NIXL_ERR_BACKEND;
        return status_;
    }
    startPending();
    status_ = nextPair_ == 0 ? NIXL_ERR_NOT_ALLOWED : NIXL_IN_PROG;
    return status_;
}

nixl_status_t
decodeRequest::poll() {
    if (status_ != NIXL_IN_PROG) {
        return status_;
    }

    const cudaDeviceScope device_scope(codec_.device_);
    if (!deviceError_ && !cudaOk(device_scope.status(), "select CUDA device for decode progress")) {
        deviceError_ = true;
        // Unstarted pairs have no outstanding accesses. Retire them now and let
        // each started pair keep its buffers and word until its fence succeeds.
        for (size_t i = nextPair_; i < pairs_.size(); ++i) {
            pairs_[i].result = NIXL_ERR_BACKEND;
        }
        completed_ += pairs_.size() - nextPair_;
    }
    for (size_t i = 0; i < nextPair_; ++i) {
        if (pairs_[i].word) {
            advance(pairs_[i]);
        }
    }
    if (!deviceError_) {
        startPending();
    }
    if (completed_ == pairs_.size()) {
        const auto failed = std::find_if(pairs_.begin(), pairs_.end(), [](const pairState &pair) {
            return pair.result != NIXL_SUCCESS;
        });
        status_ = failed == pairs_.end() ? NIXL_SUCCESS : failed->result;
    }
    return status_;
}

nixl_status_t
decodeRequest::pairStatus(size_t index) const {
    const auto result = pairs_.at(index).result;
    return result == NIXL_IN_PROG && status_ != NIXL_IN_PROG ? status_ : result;
}

void
decodeRequest::startPending() {
    while (nextPair_ < pairs_.size()) {
        const auto word = codec_.reserveWord();
        if (!word) {
            return;
        }
        auto &pair = pairs_[nextPair_++];
        pair.word = word;
        readHeader(pair);
    }
}

void
decodeRequest::readHeader(pairState &pair) {
    if (pair.buffers.bytes - pair.sourceOffset < sizeof(phaseHeader)) {
        finish(pair, NIXL_ERR_BACKEND);
        return;
    }
    const std::lock_guard lock(codec_.mutex_);
    const bool copied = cudaOk(cudaMemcpyAsync(&codec_.hostResults_[*pair.word].header,
                                               pair.buffers.source + pair.sourceOffset,
                                               sizeof(phaseHeader),
                                               cudaMemcpyDeviceToHost,
                                               codec_.stream_),
                               "copy ANS decode header");
    record(pair, stage_t::HEADER, copied);
}

void
decodeRequest::record(pairState &pair, stage_t next, bool queued) {
    // A failed enqueue may have left writes to the owned word or destination in flight.
    pair.completion.record(pair.event, codec_.stream_, queued);
    pair.pending = next;
}

void
decodeRequest::advance(pairState &pair) {
    const auto ready = pair.completion.poll(codec_.stream_, codec_.device_);
    if (ready == NIXL_IN_PROG) {
        return;
    }
    if (deviceError_ || ready != NIXL_SUCCESS) {
        finish(pair, NIXL_ERR_BACKEND);
        return;
    }
    if (pair.pending == stage_t::HEADER) {
        processHeader(pair);
        return;
    }
    if (pair.header.action == phase_action::COMPRESS &&
        codec_.hostResults_[*pair.word].status != 0) {
        finish(pair, NIXL_ERR_BACKEND);
        return;
    }
    if (pair.pending == stage_t::TABLES) {
        const std::lock_guard lock(codec_.mutex_);
        const bool queued =
            codec_.enqueueDecompress(pair.buffers.source + pair.sourceOffset + sizeof(phaseHeader),
                                     pair.buffers.destination + pair.destOffset,
                                     pair.header,
                                     *pair.word);
        record(pair, stage_t::OUTPUT, queued);
        return;
    }

    pair.destOffset += pair.header.originalSize;
    if (pair.destOffset == pair.buffers.bytes) {
        finish(pair, NIXL_SUCCESS);
        return;
    }
    const size_t end = pair.sourceOffset + sizeof(phaseHeader) + tableBytes(pair.header.numChunks) +
        pair.header.payloadSize;
    const size_t padding = (frame_alignment - end % frame_alignment) % frame_alignment;
    if (padding > pair.buffers.bytes - end) {
        finish(pair, NIXL_ERR_BACKEND);
        return;
    }
    pair.sourceOffset = end + padding;
    readHeader(pair);
}

void
decodeRequest::processHeader(pairState &pair) {
    const auto &header = codec_.hostResults_[*pair.word].header;
    if (header.magic != frame_magic || header.version != frame_version) {
        finish(pair, NIXL_ERR_BACKEND);
        return;
    }
    const size_t remaining = pair.buffers.bytes - pair.sourceOffset;
    if (header.originalSize == 0 || header.originalSize > pair.buffers.bytes - pair.destOffset ||
        !fits(remaining, header.payloadSize, header.numChunks)) {
        finish(pair, NIXL_ERR_BACKEND);
        return;
    }

    const auto *tables = pair.buffers.source + pair.sourceOffset + sizeof(phaseHeader);
    auto *dst = pair.buffers.destination + pair.destOffset;
    if (header.action == phase_action::COPY) {
        if (header.numChunks != 0 || header.payloadSize != header.originalSize) {
            finish(pair, NIXL_ERR_BACKEND);
            return;
        }
        pair.header = header;
        const std::lock_guard lock(codec_.mutex_);
        const bool copied =
            cudaOk(cudaMemcpyAsync(
                       dst, tables, header.payloadSize, cudaMemcpyDeviceToDevice, codec_.stream_),
                   "copy decoded ANS literals");
        record(pair, stage_t::OUTPUT, copied);
        return;
    }
    const auto alignments = codec_.decodeAlignments_;
    if (header.action != phase_action::COMPRESS || header.originalSize > max_plain_bytes ||
        header.numChunks != chunkCount(header.originalSize) || header.payloadSize == 0 ||
        reinterpret_cast<uintptr_t>(dst) % alignments.output != 0) {
        finish(pair, NIXL_ERR_BACKEND);
        return;
    }

    pair.header = header;
    auto *device_result = codec_.deviceResults_ + *pair.word;
    auto *host_result = &codec_.hostResults_[*pair.word].status;
    const std::lock_guard lock(codec_.mutex_);
    const bool queued = cudaOk(validateChunkTables(tables,
                                                   header.numChunks,
                                                   header.payloadSize,
                                                   alignments.input,
                                                   device_result,
                                                   codec_.stream_),
                               "validate ANS chunk tables") &&
        cudaOk(cudaMemcpyAsync(host_result,
                               device_result,
                               sizeof(*host_result),
                               cudaMemcpyDeviceToHost,
                               codec_.stream_),
               "copy ANS table validation result");
    record(pair, stage_t::TABLES, queued);
}

void
decodeRequest::finish(pairState &pair, nixl_status_t result) {
    pair.result = result;
    codec_.releaseWord(*pair.word);
    pair.word.reset();
    ++completed_;
}

} // namespace nixl::nvcomp
