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
#ifndef NIXL_SRC_CORE_TRACING_API_TRACING_H
#define NIXL_SRC_CORE_TRACING_API_TRACING_H

/*
 * nixl::trace -- internal NIXL core tracing API.
 *
 * A single set of call sites fans out to every enabled tracing backend at
 * runtime (NVTX today; Chakra and others later). This is an internal core API
 * (implemented by the tracing core plugin, libtrace_core.so, and not installed
 * as a public header). It is kept deliberately self-contained -- depending only
 * on standard headers and on attribute.h, attribute_key.h, log_once.h, record.h,
 * trace_identity.h, tracer.h and the tracing/api/detail/ headers -- so it stays
 * easy to reason about and could be promoted to a public header later without
 * churn if an external consumer appears.
 *
 * A module uses only the NIXL_TRACE_* macros, Traceable and Scope, with Record,
 * Attribute and AttributeKey as their arguments; logOnce(); what
 * trace_identity.h declares; and the tracer from makeAgentTracer(), the Tracer
 * interface of tracer.h, whose makeSink() gives a backend its trace sink.
 * tracing/api/detail/ holds only what the macros and Traceable expand into.
 */

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "common/nixl_time.h"
#include "nixl_types.h"
#include "tracing/api/attribute.h"
#include "tracing/api/attribute_key.h"
#include "tracing/api/log_once.h"
#include "tracing/api/record.h"
#include "tracing/api/trace_identity.h"

#if defined(NIXL_TRACE_ENABLED)
#include "tracing/api/detail/call_scope.h"
#include "tracing/api/detail/span.h"
#include "tracing/api/tracer.h"
#endif

class nixlBackendTraceSink;
class nixlTelemetry;

enum class nixl_trace_phase_t : std::uint8_t;

namespace nixl::trace {

#if defined(NIXL_TRACE_ENABLED)

[[nodiscard]] TracerPtr
makeAgentTracer(const std::string &name);

/**
 * @brief A traced object's trace state: the context and request id it was
 *        created with, and the context and execution number of its latest post,
 *        whose parent is the span supplied to that post or else the request's
 *        span, each with the application's baggage when sampled.
 */
class Traceable {
public:
    Traceable();

    Traceable(Tracer *tracer, const TraceIdentity &identity) noexcept;

    ~Traceable();

    Traceable(const Traceable &) = delete;
    Traceable &
    operator=(const Traceable &) = delete;

    [[nodiscard]] Tracer *
    tracer() const noexcept;

    [[nodiscard]] const TraceIdentity &
    postIdentity() const noexcept;

    [[nodiscard]] TraceIdentity
    requestIdentity() const noexcept;

    [[nodiscard]] std::string_view
    requestBaggage() const noexcept;

    [[nodiscard]] std::string_view
    postBaggage() const noexcept;

    [[nodiscard]] const TraceIdentity &
    post(const nixl_blob_t &parent = noSuppliedContext,
         const nixl_blob_t &baggage = noSuppliedBaggage);

    [[nodiscard]] bool
    recording() const noexcept;

    void
    trace(Record record) const;

    void
    trace(Record record, const Attribute &attr) const;

    void
    trace(Record record, std::span<const Attribute> attrs) const;

    template<std::size_t N>
    void
    trace(Record record, const Attribute (&attrs)[N]) const;

private:
    explicit Traceable(const detail::Call &call);

    void
    emitRequestSpan() const noexcept;

    void
    advancePost(const nixl_blob_t &parent, const nixl_blob_t &baggage);

    void
    emitEvent(Record record) const;

    void
    emitEvent(Record record, const Attribute &attr) const;

    void
    emitEvent(Record record, std::span<const Attribute> attrs) const;

    template<std::size_t N, std::size_t... I>
    void
    emitEvent(Record record, const Attribute (&attrs)[N], std::index_sequence<I...>) const;

    Tracer *const tracer_;
    const TraceContext requestContext_;
    TraceIdentity postIdentity_;
    const nixlTime::us_t createdAt_;
    std::string requestBaggage_;
    std::string postBaggage_;
};

/**
 * @brief Records the phases a backend reports for a request's latest post through the
 *        backend's trace sink, and the post's in-flight span from its `submit` to its
 *        `wire.completed`.
 */
class PostPhases {
public:
    void
    attach(nixlBackendTraceSink *sink) noexcept {
        sink_ = sink;
    }

    void
    record(const Traceable &traceable,
           nixl_xfer_op_t operation,
           nixl_trace_phase_t phase,
           nixl_status_t status) noexcept;

private:
    nixlBackendTraceSink *sink_ = nullptr;
    std::atomic<nixlTime::us_t> inflightSince_ = 0;
};

/**
 * @brief Makes @p identity and @p baggage current on the calling thread until it
 *        ends, so a backend called meanwhile reads them through its sink's
 *        currentIdentity() and currentBaggage().
 *        Scopes nest; a scope without a tracer does nothing. A scope whose
 *        context is valid and sampled also pushes it to the tracer's backends
 *        for its lifetime, to correlate records across threads.
 */
class Scope {
public:
    [[nodiscard]] Scope(Tracer *tracer,
                        const TraceIdentity &identity,
                        std::string_view baggage = {});
    [[nodiscard]] explicit Scope(Tracer *tracer);
    ~Scope();

    Scope(const Scope &) = delete;
    Scope &
    operator=(const Scope &) = delete;

    [[nodiscard]] Tracer *
    tracer() const noexcept {
        return tracer_;
    }

    [[nodiscard]] const TraceIdentity &
    identity() const noexcept {
        return identity_;
    }

private:
    Tracer *const tracer_;
    const TraceIdentity identity_;
    const CurrentScope previous_;
    const bool pushed_;
};

/**
 * @brief Makes @p tracer and the trace context and baggage in @p options current
 *        on the calling thread until it ends, so a Traceable built meanwhile
 *        takes them. Call scopes nest; one without a tracer does nothing.
 */
class CallScope {
public:
    [[nodiscard]] CallScope(Tracer *tracer, const nixl_opt_args_t *options) noexcept;
    ~CallScope();

    CallScope(const CallScope &) = delete;
    CallScope &
    operator=(const CallScope &) = delete;

private:
    const bool active_;
    const detail::Call previous_;
};

[[nodiscard]] nixl_status_t
traceInfo(const Traceable &traceable, nixl_xfer_trace_info_t &info);

#else

struct TracerPtr {
    [[nodiscard]] constexpr Tracer *
    get() const noexcept {
        return nullptr;
    }
};

struct BackendTraceSinkPtr {
    [[nodiscard]] constexpr nixlBackendTraceSink *
    get() const noexcept {
        return nullptr;
    }
};

[[nodiscard]] TracerPtr
makeAgentTracer(const std::string &name);

class Traceable {
public:
    Traceable() noexcept = default;

    Traceable(Tracer *, const TraceIdentity &) noexcept {}

    [[nodiscard]] TraceIdentity
    postIdentity() const noexcept {
        return {};
    }

    [[nodiscard]] TraceIdentity
    requestIdentity() const noexcept {
        return {};
    }

    [[nodiscard]] constexpr bool
    recording() const noexcept {
        return false;
    }

    void
    trace(Record) const noexcept {}

    void
    trace(Record, const Attribute &) const noexcept {}

    void
    trace(Record, std::span<const Attribute>) const noexcept {}
};

class PostPhases {
public:
    void
    attach(nixlBackendTraceSink *) noexcept {}

    void
    record(const Traceable &, nixl_xfer_op_t, nixl_trace_phase_t, nixl_status_t) const noexcept {}
};

class CallScope {
public:
    CallScope(Tracer *, const nixl_opt_args_t *) noexcept {}
};

[[nodiscard]] inline nixl_status_t
traceInfo(const Traceable &, nixl_xfer_trace_info_t &) noexcept {
    return NIXL_ERR_NOT_FOUND;
}

#endif

[[nodiscard]] inline const nixl_blob_t &
suppliedContext(const nixl_opt_args_t *extra_params) noexcept {
    return (extra_params != nullptr) ? extra_params->trace.context : noSuppliedContext;
}

[[nodiscard]] inline const nixl_blob_t &
suppliedBaggage(const nixl_opt_args_t *extra_params) noexcept {
    return (extra_params != nullptr) ? extra_params->trace.baggage : noSuppliedBaggage;
}

} // namespace nixl::trace

/*
 * One-line call-site macros for nixl::trace.
 *
 * When tracing is compiled out (NIXL_TRACE_ENABLED undefined) every macro
 * expands to nothing, NIXL_TRACE_FINISH and NIXL_TRACE_END to their status and
 * NIXL_TRACE_NOW to 0, so call sites cost nothing. When compiled in, the span
 * macros declare a caller-named RAII Span and take a predictable null-check
 * branch on the tracer.
 *
 * Usage: NIXL_TRACE_SCOPE(span, tracer, record, {key, value}...) declares
 * the local `span` with its attributes; NIXL_TRACE_ATTR(span, key, value) adds
 * one known later, and `return NIXL_TRACE_FINISH(span, status);` records the
 * call's status as it returns it. NIXL_TRACE_REQUEST_SPAN(span, traceable,
 * record, {key, value}...) does the same for a call on a request, inside the
 * request's scope, and NIXL_TRACE_POST_SPAN(span, traceable, options, record, ...)
 * for a post, inside the scope of the post it begins under the context the call's
 * `options` supply, if any; both add the request id and execution number, and the
 * baggage when sampled. NIXL_TRACE_SCOPE_UNDER(span, tracer, options, record, ...)
 * is NIXL_TRACE_SCOPE for a call the application may give a context: under a sampled
 * one its span is a child of it, inside a scope of its own, with the baggage the
 * `options` supply; under an unsampled one there is no span.
 * NIXL_TRACE_END(span, status) records the status as NIXL_TRACE_FINISH does and
 * ends the span at once, for a call whose last step must follow its span.
 * The explicit name avoids any hidden coupling/shadowing and allows more than
 * one span per scope. Attribute arguments are only evaluated when a backend is
 * actually active.
 */

#define NIXL_TRACE_SCOPE(span, tracer_ptr, trace_record, ...) \
    NIXL_TRACE_DETAIL_SCOPE(span, tracer_ptr, trace_record __VA_OPT__(, ) __VA_ARGS__)

#define NIXL_TRACE_SCOPE_UNDER(span, tracer_ptr, options, trace_record, ...) \
    NIXL_TRACE_DETAIL_SCOPE_UNDER(                                           \
        span, tracer_ptr, options, trace_record __VA_OPT__(, ) __VA_ARGS__)

#define NIXL_TRACE_REQUEST_SPAN(span, traceable, trace_record, ...) \
    NIXL_TRACE_DETAIL_REQUEST_SPAN(span, traceable, trace_record __VA_OPT__(, ) __VA_ARGS__)

#define NIXL_TRACE_POST_SPAN(span, traceable, options, trace_record, ...) \
    NIXL_TRACE_DETAIL_POST_SPAN(span, traceable, options, trace_record __VA_OPT__(, ) __VA_ARGS__)

#define NIXL_TRACE_ATTR(span, attr_key, attr_value) \
    NIXL_TRACE_DETAIL_ATTR(span, attr_key, attr_value)

#define NIXL_TRACE_FINISH(span, status) NIXL_TRACE_DETAIL_FINISH(span, status)

#define NIXL_TRACE_END(span, status) NIXL_TRACE_DETAIL_END(span, status)

#define NIXL_TRACE_NOW(tracer_ptr) NIXL_TRACE_DETAIL_NOW(tracer_ptr)

#define NIXL_TRACE_EMIT_SPAN(tracer_ptr, trace_record, start_us) \
    NIXL_TRACE_DETAIL_EMIT_SPAN(tracer_ptr, trace_record, start_us)

#if defined(NIXL_TRACE_ENABLED)

#include "tracing/api/detail/tracing_impl.h"

#else

#define NIXL_TRACE_DETAIL_SCOPE(span, tracer_ptr, trace_record, ...) \
    do {                                                             \
    } while (0)
#define NIXL_TRACE_DETAIL_SCOPE_UNDER(span, tracer_ptr, options, trace_record, ...) \
    do {                                                                            \
    } while (0)
#define NIXL_TRACE_DETAIL_REQUEST_SPAN(span, traceable, trace_record, ...) \
    do {                                                                   \
    } while (0)
#define NIXL_TRACE_DETAIL_POST_SPAN(span, traceable, options, trace_record, ...) \
    do {                                                                         \
    } while (0)
#define NIXL_TRACE_DETAIL_FINISH(span, status) (status)
#define NIXL_TRACE_DETAIL_END(span, status) (status)
#define NIXL_TRACE_DETAIL_ATTR(span, attr_key, attr_value) \
    do {                                                   \
    } while (0)
#define NIXL_TRACE_DETAIL_NOW(tracer_ptr) (::nixlTime::us_t{0})
#define NIXL_TRACE_DETAIL_EMIT_SPAN(tracer_ptr, trace_record, start_us) \
    do {                                                                \
    } while (0)

#endif

#endif // NIXL_SRC_CORE_TRACING_API_TRACING_H
