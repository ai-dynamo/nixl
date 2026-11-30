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
#include <stdexcept>
#include <string>
#include <utility>
#include <cuda_runtime.h>
#include "nixl_log.h"

namespace nixl::nvcomp {

namespace {
    constexpr size_t max_chunks = chunkCount(max_plain_bytes);
    constexpr size_t temp_alignment = 256;
    constexpr size_t status_offset =
        max_chunks * (sizeof(const void *) + sizeof(void *) + sizeof(size_t));
    constexpr size_t failure_offset = status_offset + max_chunks * sizeof(nvcompStatus_t);
    constexpr size_t temp_offset = alignUp(failure_offset + sizeof(unsigned int), temp_alignment);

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

encoder::encoder(cudaStream_t stream) : stream_(stream), device_(streamDevice(stream)) {
    const cudaDeviceScope device_scope(device_);
    requireCuda(device_scope.status(), "select CUDA stream device");
    requireCuda(getScanScratchSize(max_chunks, stream_, scanBytes_), "size ANS offset scan");
    scratchBytes_ = scanBytes_;

    nvcompAlignmentRequirements_t decode_alignments{};
    requireNvcomp(nvcompBatchedANSDecompressGetRequiredAlignments(
                      nvcompBatchedANSDecompressDefaultOpts, &decode_alignments),
                  "query ANS decode alignments");
    for (size_t i = 0; i < layouts_.size(); ++i) {
        auto &layout = layouts_[i];
        layout.options.type = nvcomp_rANS;
        layout.options.data_type = data_types[i].type;
        layout.options.states_per_lane = 1;
        layout.options.histogram_reduction_log2 = 4;
        layout.options.enable_compaction = 1;

        nvcompAlignmentRequirements_t alignments{};
        requireNvcomp(nvcompBatchedANSCompressGetRequiredAlignments(layout.options, &alignments),
                      "query ANS encode alignments");
        if (alignments.output > frame_alignment || decode_alignments.input > frame_alignment ||
            alignments.temp > temp_alignment) {
            throw std::runtime_error(
                "NVCOMP: ANS alignment exceeds the frame or scratch alignment");
        }
        layout.requirements = {
            std::max({frame_alignment, alignments.input, decode_alignments.output}),
            std::max({data_types[i].elementBytes, alignments.input, decode_alignments.output})};

        size_t max_output = 0;
        requireNvcomp(
            nvcompBatchedANSCompressGetMaxOutputChunkSize(chunk_bytes, layout.options, &max_output),
            "query ANS output bound");
        if (max_output > chunk_bytes * 3 / 2) {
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

    requireCuda(cudaMalloc(&scratch_, temp_offset + scratchBytes_), "allocate ANS workspace");
}

encoder::~encoder() {
    const cudaDeviceScope device_scope(device_);
    cudaOk(device_scope.status(), "select CUDA stream device for workspace destruction");
    cudaOk(cudaFree(scratch_), "free ANS workspace");
    for (auto *result : idleEncodeResults_) {
        if (result) {
            cudaOk(cudaFreeHost(result), "free ANS phase result");
        }
    }
}

uint64_t *
encoder::acquireEncodeResult() {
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
encoder::releaseEncodeResult(uint64_t *result) {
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

nixl_status_t
encoder::prepare(const std::byte *src,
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
encoder::enqueueCompress(const std::byte *src,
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

encodeRequest::encodeRequest(encoder &codec,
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

} // namespace nixl::nvcomp
