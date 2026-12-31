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

#include <string_view>
#include <utility>

#include "tracing/core/trace.h"
#include "tracing/core/trace_sink.h"

namespace {

constinit thread_local nixl::trace::CurrentScope current_scope;

} // namespace

nixl::trace::CurrentScope
nixl::trace::CompositeTracer::swapCurrentScope(const CurrentScope &scope) noexcept {
    return std::exchange(current_scope, scope);
}

const nixl::trace::TraceIdentity *
nixl::trace::TracerPhaseSink::currentIdentity() const noexcept {
    return (current_scope.owner == &tracer_) ? current_scope.identity : nullptr;
}

std::string_view
nixl::trace::TracerPhaseSink::currentBaggage() const noexcept {
    return (current_scope.owner == &tracer_) ? current_scope.baggage : std::string_view{};
}
