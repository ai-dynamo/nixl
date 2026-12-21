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

#include "nvtx_trace_backend.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <variant>

#include "nvtx_events.h"
#include "nvtx_span.h"

namespace nixl::trace::nvtx_internal {
namespace {

    class correlation_stack_t {
    public:
        void
        push(std::uint64_t request_id) noexcept {
            if (depth_ < ids_.size()) {
                ids_[depth_] = request_id;
            }
            ++depth_;
        }

        void
        pop() noexcept {
            if (depth_ > 0) {
                --depth_;
            }
        }

        [[nodiscard]] bool
        empty() const noexcept {
            return depth_ == 0;
        }

        [[nodiscard]] std::uint64_t
        top() const noexcept {
            return ids_[std::min(depth_, ids_.size()) - 1];
        }

    private:
        std::array<std::uint64_t, 16> ids_{};
        std::size_t depth_ = 0;
    };

    // static thread_local is shared across backend instances on a thread, which
    // is safe here: push/pop are balanced within a single agent call, so the
    // stack is empty between calls.
    [[nodiscard]] correlation_stack_t &
    correlationStack() noexcept {
        static thread_local correlation_stack_t stack;
        return stack;
    }

    void
    setCorrelation(nvtxEventAttributes_t &ev, const std::uint64_t request_id) noexcept {
        if (request_id != 0) {
            ev.payloadType = NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;
            ev.payload.ullValue = request_id;
        }
    }

    void
    applyCorrelation(nvtxEventAttributes_t &ev) noexcept {
        const correlation_stack_t &stack = correlationStack();
        setCorrelation(ev, stack.empty() ? 0 : stack.top());
    }

    void
    addAttributes(NvtxSpan &range, const std::span<const Attribute> attrs) {
        for (const Attribute &attr : attrs) {
            std::visit([&](const auto value) { range.addAttribute(attr.key, value); }, attr.value);
        }
    }

} // namespace

NvtxTraceBackend::NvtxTraceBackend(const std::string_view domain,
                                   const bool record_without_profiler)
    : domainName_(domain),
      domain_(nvtxDomainCreateA(domainName_.c_str())),
      schemaIds_(registerPayloadSchemas(domain_)),
      registeredHandles_(registerSpanNames(domain_)),
      recordWithoutProfiler_(record_without_profiler) {}

NvtxTraceBackend::~NvtxTraceBackend() {
    nvtxDomainDestroy(domain_);
}

std::unique_ptr<SpanBackend>
NvtxTraceBackend::beginSpan(const Name name, const Kind kind) {
    NvtxEvent ev;
    eventForName(ev, name, kind, domain_, registeredHandles_);
    applyCorrelation(ev.attributes);
    auto span = std::make_unique<NvtxSpan>(domain_, schemaIds_);
    nvtxDomainRangePushEx(domain_, &ev.attributes);
    return span;
}

std::unique_ptr<SpanBackend>
NvtxTraceBackend::beginContextSpan(const Name name,
                                   const Kind kind,
                                   const TraceIdentity &identity) {
    NvtxEvent ev;
    eventForName(ev, name, kind, domain_, registeredHandles_);
    setCorrelation(ev.attributes, *identity.requestId);
    auto span = std::make_unique<NvtxSpan>(domain_, schemaIds_);
    nvtxDomainRangePushEx(domain_, &ev.attributes);
    return span;
}

void
NvtxTraceBackend::emitSpan(const Name name,
                           const Kind kind,
                           const TraceIdentity &identity,
                           const nixlTime::us_t start,
                           const nixlTime::us_t end,
                           const std::span<const Attribute> attrs) {
    NvtxEvent ev;
    eventForName(ev, name, kind, domain_, registeredHandles_);
    setCorrelation(ev.attributes, *identity.requestId);
    NvtxSpan range(domain_, schemaIds_);
    nvtxDomainRangePushEx(domain_, &ev.attributes);
    range.addAttribute(AttributeKey::NixlStartUs, static_cast<std::int64_t>(start));
    range.addAttribute(AttributeKey::NixlEndUs, static_cast<std::int64_t>(end));
    addAttributes(range, attrs);
}

void
NvtxTraceBackend::emitContextSpan(const Name name,
                                  const Kind kind,
                                  const TraceIdentity &identity,
                                  const nixlTime::us_t start,
                                  const nixlTime::us_t end,
                                  const std::span<const Attribute> attrs) {
    emitSpan(name, kind, identity, start, end, attrs);
}

void
NvtxTraceBackend::emitEvent(const Name name,
                            const Kind kind,
                            const TraceIdentity &identity,
                            nixlTime::us_t,
                            const std::span<const Attribute> attrs) {
    NvtxEvent ev;
    eventForName(ev, name, kind, domain_, registeredHandles_);
    setCorrelation(ev.attributes, *identity.requestId);
    NvtxSpan range(domain_, schemaIds_);
    nvtxDomainRangePushEx(domain_, &ev.attributes);
    addAttributes(range, attrs);
}

void
NvtxTraceBackend::pushContext(const TraceIdentity &identity) noexcept {
    correlationStack().push(*identity.requestId);
}

void
NvtxTraceBackend::popContext() noexcept {
    correlation_stack_t &stack = correlationStack();
    if (!stack.empty()) {
        stack.pop();
    }
}

} // namespace nixl::trace::nvtx_internal
