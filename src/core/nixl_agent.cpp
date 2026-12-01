/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <array>
#include <bit>
#include <chrono>
#include <iostream>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <type_traits>

#include "nixl.h"
#include "serdes/serdes.h"
#include "backend/backend_engine.h"
#include "transfer_request.h"
#include "agent_data.h"
#include "nixl_md_manager.h"
#include "plugin_manager.h"
#include "common/configuration.h"
#include "common/nixl_log.h"
#include "common/operators.h"
#include "common/hw_info.h"
#include "common/str_util.h"
#include "telemetry.h"
#include "telemetry_event.h"
#include "tracing/log_once.h"
#include "tracing/trace.h"
#include "tracing/trace_macros.h"
#include "tracing/trace_sink.h"

namespace {

const std::vector<std::vector<std::string>> illegal_plugin_combinations = {
    {"GDS", "GDS_MT"},
};

// One continuation bit per index pair: set when both indices grow by one from the pair before.
// Filled on the stack one chunk of pairs at a time.
class nixlContinuationBitmap {
public:
    nixlContinuationBitmap(const unsigned *local, const unsigned *remote, size_t count) noexcept
        : local_(local),
          remote_(remote),
          count_(count) {}

    // Number of consecutive pairs from `pair` with a continuation bit, at most `limit`.
    size_t
    countContinuations(size_t pair, size_t limit) noexcept {
        size_t count = 0;
        while (count < limit) {
            const size_t next = pair + count;
            if (next >= chunkEnd_) {
                fillChunk(next);
            }
            const size_t in_chunk = std::min(limit - count, chunkEnd_ - next);
            const size_t continued = countInChunk(next, in_chunk);
            count += continued;
            if (continued < in_chunk) {
                break;
            }
        }
        return count;
    }

private:
    static constexpr size_t chunkPairs = 8192;
    static constexpr size_t wordBits = 64;
    static constexpr size_t halfBits = wordBits / 2;

    static bool
    isContinuation(const unsigned *local, const unsigned *remote, size_t pair) noexcept {
        return (local[pair] - local[pair - 1] == 1) & (remote[pair] - remote[pair - 1] == 1);
    }

    // Continuation bits of half a word of pairs
    static unsigned
    continuationBits(const unsigned *local, const unsigned *remote, size_t first) noexcept {
        // The vectorizer cannot form 1u << lane on its own.
        static constexpr auto lane_bits = [] {
            std::array<unsigned, halfBits> bits{};
            for (unsigned lane = 0; lane < halfBits; ++lane) {
                bits[lane] = 1u << lane;
            }
            return bits;
        }();

        unsigned bits = 0;
        for (unsigned lane = 0; lane < halfBits; ++lane) {
            bits += (lane_bits[lane]) & (0u - isContinuation(local, remote, first + lane));
        }
        return bits;
    }

    void
    fillChunk(size_t first) noexcept {
        chunkFirst_ = first;
        chunkEnd_ = std::min(first + chunkPairs, count_);
        for (size_t i = 0; first < chunkEnd_; ++i, first += wordBits) {
            if (first + wordBits <= count_) {
                const uint64_t high = continuationBits(local_, remote_, first + halfBits);
                words_[i] = continuationBits(local_, remote_, first) | high << halfBits;
            } else {
                words_[i] = 0;
                for (size_t pair = first; pair < count_; ++pair) {
                    if (isContinuation(local_, remote_, pair)) {
                        words_[i] |= uint64_t{1} << (pair - first);
                    }
                }
            }
        }
    }

    // Consecutive continuation bits from `pair` inside the chunk, at most `limit`.
    size_t
    countInChunk(size_t pair, size_t limit) const noexcept {
        const size_t first_bit = pair - chunkFirst_;
        size_t ones = std::countr_one(words_[first_bit / wordBits] >> (first_bit % wordBits));
        size_t count = ones;
        // The run continues into the next word while it reaches a word boundary.
        while (ones > 0 && count < limit && (first_bit + count) % wordBits == 0) {
            ones = std::countr_one(words_[(first_bit + count) / wordBits]);
            count += ones;
        }
        return std::min(count, limit);
    }

    const unsigned *local_;
    const unsigned *remote_;
    size_t count_;
    uint64_t words_[chunkPairs / wordBits];
    size_t chunkFirst_ = 0;
    size_t chunkEnd_ = 0;
};

[[nodiscard]] bool
isMemorySeg(const nixl_mem_t mem_type) noexcept {
    return (mem_type == DRAM_SEG) || (mem_type == VRAM_SEG);
}

template<class dlist_t>
[[nodiscard]] std::optional<dlist_t>
filterZeroLenMemoryDescs(const dlist_t &descs) {
    if (!isMemorySeg(descs.getType()) ||
        std::none_of(descs.begin(), descs.end(), [](const auto &d) { return d.len == 0; })) {
        return std::nullopt;
    }
    dlist_t filtered(descs.getType());
    filtered.reserve(descs.descCount());
    for (const auto &desc : descs) {
        if (desc.len != 0) {
            filtered.addDesc(desc);
        }
    }
    return filtered;
}

nixlBackendMD *
resolveZeroLenMeta(const nixlMemSection &section,
                   const nixl_mem_t mem_type,
                   const nixlBasicDesc &desc,
                   nixlBackendEngine *backend) {
    nixl_xfer_dlist_t single(mem_type);
    single.addDesc(desc);
    nixl_meta_dlist_t single_meta(mem_type);
    return (section.populate(single, backend, single_meta) == NIXL_SUCCESS) ?
        single_meta[0].metadataP :
        nullptr;
}

// Populates a meta dlist when `descs` is a DRAM/VRAM xfer dlist containing zero-length entries
// that must be preserved (e.g. a memory-to-storage transfer after zero-only memory registration).
nixl_status_t
populateMetaWithZeroLen(const nixlMemSection &section,
                        const nixl_xfer_dlist_t &descs,
                        const nixl_xfer_dlist_t &non_zero_descs,
                        nixlBackendEngine *backend,
                        nixl_meta_dlist_t &resp) {
    nixl_meta_dlist_t non_zero_meta(descs.getType());
    if (!non_zero_descs.isEmpty()) {
        const nixl_status_t ret = section.populate(non_zero_descs, backend, non_zero_meta);
        if (ret != NIXL_SUCCESS) {
            resp.clear();
            return ret;
        }
    }

    resp.clear();
    resp.reserve(descs.descCount());
    int nz_idx = 0;
    for (const auto &desc : descs) {
        nixlBackendMD *const meta = (desc.len != 0) ?
            non_zero_meta[nz_idx++].metadataP :
            resolveZeroLenMeta(section, descs.getType(), desc, backend);
        resp.emplace(desc.addr, desc.len, desc.devId, meta);
    }
    return NIXL_SUCCESS;
}

// Populates a stride dlist when `descs` is a DRAM/VRAM xfer dlist containing at least one
// zero-length descriptor, preserving stride compression across compatible nonzero runs.
nixl_status_t
populateWithZeroLen(const nixlMemSection &section,
                    const nixl_xfer_dlist_t &descs,
                    const nixl_xfer_dlist_t &non_zero_descs,
                    nixlBackendEngine *backend,
                    nixl_meta_stride_dlist_t &resp) {
    nixl_meta_dlist_t non_zero_meta(descs.getType());
    if (!non_zero_descs.isEmpty()) {
        const nixl_status_t ret = section.populate(non_zero_descs, backend, non_zero_meta);
        if (ret != NIXL_SUCCESS) {
            return ret;
        }
    }

    resp.clear();
    int nz_idx = 0;
    auto resolve_meta = [&](const nixlBasicDesc &desc) -> nixlBackendMD * {
        return (desc.len != 0) ? non_zero_meta[nz_idx++].metadataP :
                                 resolveZeroLenMeta(section, descs.getType(), desc, backend);
    };

    nixlMetaStrideDesc current(
        descs[0].addr, descs[0].len, descs[0].devId, resolve_meta(descs[0]), descs[0].len, 1);
    current.start_idx = 0;
    uintptr_t prev_addr = descs[0].addr;

    for (int i = 1; i < descs.descCount(); ++i) {
        const nixlBasicDesc &it = descs[i];
        nixlBackendMD *const meta = resolve_meta(it);
        bool extends = false;
        if ((it.len != 0) && (it.len == current.len) && (it.devId == current.devId) &&
            (meta == current.metadataP)) {
            if (current.count == 1) {
                extends = (it.addr > prev_addr);
                if (extends) {
                    current.stride = it.addr - prev_addr;
                }
            } else {
                extends = ((it.addr - prev_addr) == current.stride);
            }
        }
        if (extends) {
            ++current.count;
        } else {
            resp.addDesc(current);
            current = nixlMetaStrideDesc(it.addr, it.len, it.devId, meta, it.len, 1);
            current.start_idx = static_cast<size_t>(i);
        }
        prev_addr = it.addr;
    }
    resp.addDesc(current);
    return NIXL_SUCCESS;
}

// Builds the transfer descriptors, merging consecutive pairs inside dense stride runs.
// Inlined or IPA-cloned into its single caller, the merge loop gets slower code.
[[gnu::noinline, gnu::noclone]] nixl_status_t
mergeIndices(const nixl_meta_stride_dlist_t &local_descs,
             const nixl_meta_stride_dlist_t &remote_descs,
             std::span<const int> local_indices,
             std::span<const int> remote_indices,
             bool skip_desc_merge,
             bool drop_zero_len,
             nixl_meta_dlist_t &initiator_descs,
             nixl_meta_dlist_t &target_descs,
             size_t &total_bytes) {
    const size_t desc_count = local_indices.size();
    // Compared as unsigned, so that the difference of two indices wraps instead of overflowing.
    auto local = reinterpret_cast<const unsigned *>(local_indices.data());
    auto remote = reinterpret_cast<const unsigned *>(remote_indices.data());
    const size_t local_size = local_descs.flatSize();
    const size_t remote_size = remote_descs.flatSize();
    // Ceiling division so that find()'s first probe (flat_idx / run_size) can never exceed
    // the last run index, letting find() skip a bounds clamp on its hot path.
    const size_t local_run_size =
        (local_size + local_descs.descCount() - 1) / local_descs.descCount();
    const size_t remote_run_size =
        (remote_size + remote_descs.descCount() - 1) / remote_descs.descCount();

    // Cached stride runs; the first pair leaves the empty run.
    const nixlMetaStrideDesc empty_run;
    const nixlMetaStrideDesc *local_run = &empty_run;
    const nixlMetaStrideDesc *remote_run = &empty_run;
    bool dense = false;
    nixlContinuationBitmap bitmap(local, remote, desc_count);

    size_t seq_count = 1;
    for (size_t i = 0; i < desc_count; i += seq_count) {
        // A negative index becomes a huge one and fails the range check.
        const size_t local_idx = local_indices[i];
        const size_t remote_idx = remote_indices[i];

        // The checks run only when a pair leaves the cached runs; inside them an index is valid.
        if (local_idx - local_run->start_idx >= local_run->count ||
            remote_idx - remote_run->start_idx >= remote_run->count) [[unlikely]] {
            if (local_idx >= local_size) {
                NIXL_ERROR_FUNC << "local index out of range at index " << i << " with value "
                                << local_indices[i];
                return NIXL_ERR_INVALID_PARAM;
            }
            if (remote_idx >= remote_size) {
                NIXL_ERROR_FUNC << "remote index out of range at index " << i << " with value "
                                << remote_indices[i];
                return NIXL_ERR_INVALID_PARAM;
            }
            local_run = &local_descs.find(local_idx, local_run_size);
            remote_run = &remote_descs.find(remote_idx, remote_run_size);
            if (local_run->len != remote_run->len) {
                NIXL_ERROR_FUNC << "length mismatch at index " << i << " with local index "
                                << local_indices[i] << " and remote index " << remote_indices[i];
                return NIXL_ERR_INVALID_PARAM;
            }
            // Merge only dense strides
            dense = !skip_desc_merge && local_run->stride == local_run->len &&
                local_run->stride == remote_run->stride;
        }

        seq_count = 1;
        if (drop_zero_len && local_run->len == 0) [[unlikely]] {
            continue;
        }
        if (dense) [[likely]] {
            const size_t cap =
                std::min(std::min(local_run->start_idx + local_run->count - local_idx,
                                  remote_run->start_idx + remote_run->count - remote_idx),
                         desc_count - i);
            seq_count += bitmap.countContinuations(i + 1, cap - 1);
        }

        local_run->getMetaDesc(initiator_descs.emplace(), local_idx, seq_count);
        remote_run->getMetaDesc(target_descs.emplace(), remote_idx, seq_count);
        total_bytes += local_run->len * seq_count;
    }
    return NIXL_SUCCESS;
}

} // namespace

void
nixlEngineDeleter::operator()(nixlBackendEngine *engine) const noexcept {
    auto &plugin_manager = nixlPluginManager::getInstance();
    auto plugin_handle = plugin_manager.getBackendPlugin(engine->getType());

    if (plugin_handle) {
        // If we have a plugin handle, use it to destroy the engine
        plugin_handle->destroyEngine(engine);
    }
    // TODO: Else delete engine?
}

nixlXferReqH::nixlXferReqH(const std::string &remote_agent,
                           const nixl_xfer_op_t backend_op,
                           const nixl_mem_t local_type,
                           const nixl_mem_t remote_type,
                           const size_t desc_count,
                           std::shared_ptr<nixlRemoteSection> remote_section_ref,
                           const nixl::trace::TraceContext &trace_context,
                           const std::uint64_t trace_request_id)
    : initiatorDescs(local_type),
      targetDescs(remote_type),
      remoteAgent(remote_agent),
      remoteSection(std::move(remote_section_ref)),
      traceContext_(trace_context),
      tracePostContext_(trace_context),
      traceRequestId_(trace_request_id),
      backendOp(backend_op) {
    initiatorDescs.reserve(desc_count);
    targetDescs.reserve(desc_count);
}

void
nixlXferReqH::updateRequestStats(nixlTelemetry *telemetry_pub,
                                 nixl_telemetry_stat_status_t stat_status) {

    static const std::array<std::string, 3> nixl_post_status_str = {
        " Posted", " Posted and Completed", " Completed"};
    auto duration = timer.elapsed();
    if (stat_status == NIXL_TELEMETRY_POST) {
        telemetry.postDuration = duration;
    } else if (stat_status == NIXL_TELEMETRY_POST_AND_FINISH) {
        telemetry.postDuration = duration;
        telemetry.xferDuration = duration;
    } else { // stat_status == NIXL_TELEMETRY_FINISH
        telemetry.xferDuration = duration;
    }

    if (telemetry_pub && (stat_status != NIXL_TELEMETRY_POST)) {
        telemetry_pub->addXferStats(
            duration, backendOp == NIXL_WRITE, telemetry.totalBytes, telemetry.postDuration);
    }

    NIXL_TRACE << "[NIXL TELEMETRY]: From backend " << engine->getType()
               << nixl_post_status_str[stat_status] << " Xfer with " << telemetry.descCount
               << " descriptors of total size " << telemetry.totalBytes << "B in "
               << duration.count() << "us.";
}

nixlDlistH::nixlDlistH(const std::string &remote_agent,
                       descs_t &&descs,
                       const nixl_remote_section_weak_t &remote_section_ref)
    : remoteAgent(remote_agent),
      descs(std::move(descs)),
      remoteSectionRef(remote_section_ref) {}

/*** nixlAgentData constructor/destructor, as part of nixlAgent's ***/

namespace nixl::trace {

// True when the process runs under Nsight Systems: nsys injects
// NVTX_INJECTION64_PATH into the profiled process's environment (its presence
// means "running under nsys", not merely that nsys is installed).
[[nodiscard]] bool
runningUnderNsys() {
    return nixl::config::checkExistence("NVTX_INJECTION64_PATH");
}

// Backend-selection policy for the agent-wiring layer (kept out of the
// backend-agnostic facade so nsys/NVTX specifics never reach makeTracer()).
// Running under nsys auto-enables NVTX *in addition to* any explicitly requested
// backends; a set-but-empty NIXL_TRACE_BACKENDS is a hard "off" that beats it.
[[nodiscard]] std::vector<std::string>
resolveTraceBackends(const std::optional<std::string> &explicit_spec, bool under_nsys) {
    std::set<std::string> backends;
    bool explicit_off = false;
    if (explicit_spec) {
        // Trim entries so a padded value like "chakra, nvtx" matches backend
        // names; the set dedups them.
        backends = nixl::str::splitStrippedSet(*explicit_spec);
        // Set-but-empty (or all-blank) is an explicit "off" that must beat the
        // nsys auto-enable below.
        explicit_off = backends.empty();
    }

    if (under_nsys && !explicit_off) {
        backends.emplace("nvtx");
    }
    return {backends.begin(), backends.end()};
}

} // namespace nixl::trace

namespace {

// A metadata backend thread shares agent data structures (remoteSections_,
// remoteBackends_, …) with the caller. SYNC_NONE performs no locking at all, so
// it is the one mode that would leave those accesses unprotected; RW and STRICT
// are both real locking and need no upgrade.
[[nodiscard]] nixl_thread_sync_t
effectiveSyncMode(nixl_thread_sync_t requested, bool uses_thread) {
    if (uses_thread && (requested == nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE)) {
        NIXL_INFO << "syncMode upgraded from NONE to STRICT "
                     "because a metadata backend thread will be started";
        return nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT;
    }
    return requested;
}

// Build the agent's composite tracer. Backend selection follows
// nixl::trace::resolveTraceBackends (explicit NIXL_TRACE_BACKENDS wins; unset +
// running under nsys auto-enables NVTX). Returns null when nothing resolves, so
// the agent can hold the result in a const member and call sites take the no-op
// branch.
[[nodiscard]] std::unique_ptr<nixl::trace::Tracer>
makeAgentTracer(const std::string &name) {
    const auto trace_env = nixl::config::getValueOptional<std::string>("NIXL_TRACE_BACKENDS");
    auto requested_backends =
        nixl::trace::resolveTraceBackends(trace_env, nixl::trace::runningUnderNsys());
    const auto sample_ratio = nixl::trace::resolveTraceSampleRatio();
    if (requested_backends.empty()) {
        return nullptr;
    }
    return nixl::trace::makeTracer(
        nixl::trace::TracerConfig{name, std::move(requested_backends), sample_ratio});
}

// The settings the manager and its backends need, taken at construction so they
// never reach back into the agent for configuration.
[[nodiscard]] nixlMDConfig
makeMDConfig(const nixlAgentConfig &config) {
    // lthrDelay is a public uint64_t of microseconds and cannot change without
    // an ABI break, so this is the one place the unit is reattached by hand.
    return {config.useListenThread,
            config.listenPort,
            config.etcdWatchTimeout,
            std::chrono::microseconds(config.lthrDelay)};
}

void
traceXferComplete(nixl::trace::Tracer *tracer, const nixlXferReqH &req) {
    NIXL_TRACE_EVENT(tracer,
                     "nixl::xfer.complete",
                     nixl::trace::Kind::Metadata,
                     req.tracePostContext(),
                     req.traceRequestId(),
                     {"nixl.xfer_request_id", std::to_string(req.traceRequestId())},
                     {"nixl.xfer_execution", static_cast<std::int64_t>(req.traceExecution())});
}

void
traceXferError(nixl::trace::Tracer *tracer, const nixlXferReqH &req, nixl_status_t status) {
    NIXL_TRACE_EVENT(tracer,
                     "nixl::xfer.error",
                     nixl::trace::Kind::Metadata,
                     req.tracePostContext(),
                     req.traceRequestId(),
                     {"nixl.xfer_request_id", std::to_string(req.traceRequestId())},
                     {"nixl.xfer_execution", static_cast<std::int64_t>(req.traceExecution())},
                     {"nixl.status", static_cast<std::int64_t>(status)});
}

[[nodiscard]] nixl_status_t
setNotif(const nixlBackendEngine &engine,
         const nixl_opt_args_t *extra_params,
         nixl_opt_b_args_t &opt_args) {
    if (extra_params != nullptr) {
        if (extra_params->notif) {
            opt_args.notifMsg = *extra_params->notif;
            opt_args.hasNotif = true;
        } else if (extra_params->hasNotif) {
            opt_args.notifMsg = extra_params->notifMsg;
            opt_args.hasNotif = true;
        }
    }

    if (opt_args.hasNotif && !engine.supportsNotif()) {
        NIXL_ERROR << "the selected backend '" << engine.getType()
                   << "' does not support notifications";
        return NIXL_ERR_BACKEND;
    }

    return NIXL_SUCCESS;
}

} // namespace

nixlAgentData::nixlAgentData(const std::string &name, const nixlAgentConfig &config)
    : name_(name),
      config_(config),
      // The manager is the single metadata path, built unconditionally so the
      // public methods can delegate without a fallback. It selects its backends
      // from the environment (P2P plus an optional name-addressed backend).
      md_(*this, makeMDConfig(config)),
      // Each backend decides whether it runs a thread, and such a thread shares
      // agent state - so they also decide the effective sync mode.
      lock(effectiveSyncMode(config.syncMode, md_.usesThread())),
      tracer_(makeAgentTracer(name)) {
    if (name.empty()) {
        throw std::invalid_argument("Agent needs a non-empty name");
    }

    const auto telemetry_enabled = nixl::config::getValueOptional<bool>("NIXL_TELEMETRY_ENABLE");

    if (telemetry_enabled) {
        if (*telemetry_enabled) {
            telemetry_ = nixlTelemetry::create(name);
        } else if (config.captureTelemetry) {
            NIXL_WARN << "NIXL telemetry is disabled; ignoring telemetry requested through agent "
                         "config";
        } else {
            NIXL_DEBUG << "NIXL telemetry is disabled";
        }
    } else if (config.captureTelemetry) {
        telemetry_ = nixlTelemetry::create(name);
    }

    // Last statement: a metadata backend thread sees the agent data object
    // through nixlMetadataContext, so everything it can reach is now built, and
    // nothing after this point can throw while those threads run.
    md_.start();
}

nixlAgentData::~nixlAgentData() {
    // Runs before any member is destroyed, so no metadata backend thread can
    // still be in the caches below.
    md_.stop();
}

/*** nixlAgent implementation ***/
nixlAgent::nixlAgent(const std::string &name, const nixlAgentConfig &cfg)
    : data(std::make_unique<nixlAgentData>(name, cfg)) {}

nixlAgent::~nixlAgent() = default;

nixl_status_t
nixlAgent::getAvailPlugins (std::vector<nixl_backend_t> &plugins) {
    auto& plugin_manager = nixlPluginManager::getInstance();
    plugins = plugin_manager.getAvailBackendPluginNames();
    return NIXL_SUCCESS;
}

nixl_status_t
nixlAgent::getPluginParams (const nixl_backend_t &type,
                            nixl_mem_list_t &mems,
                            nixl_b_params_t &params) const {

    // TODO: unify to uppercase/lowercase and do ltrim/rtrim for type

    auto &plugin_manager = nixlPluginManager::getInstance();
    return plugin_manager.getBackendParams(type, mems, params);
}

nixl_status_t
nixlAgent::getBackendParams (const nixlBackendH* backend,
                             nixl_mem_list_t &mems,
                             nixl_b_params_t &params) const {
    if (!backend) {
        NIXL_ERROR_FUNC << "backend handle is not provided";
        return NIXL_ERR_INVALID_PARAM;
    }

    NIXL_LOCK_GUARD(data->lock);
    mems = backend->getEngine()->getSupportedMems();
    params = backend->getEngine()->getCustomParams();
    return NIXL_SUCCESS;
}

void
nixlAgentData::warnAboutEfaHardwareMismatch() {
    // Atomic test-and-set so concurrent registerMem() calls warn at most once
    // without racing on the flag.
    if (efaWarningChecked.exchange(true)) {
        return;
    }

    if ((backendEngines_.count("UCX") != 0) && (backendEngines_.count("LIBFABRIC") == 0)) {
        const auto &hw_info = nixl::hwInfo::instance();
        if (hw_info.numEfaDevices > 0) {
            NIXL_WARN
                << hw_info.numEfaDevices
                << " Amazon EFA(s) were detected, but the UCX backend was configured."
                   " For best performance, it's recommended to use the LIBFABRIC backend instead.";
        }
    }
}

void
nixlAgentData::warnIfTraceContextUnsupported(const nixlBackendEngine &backend,
                                             const nixl::trace::TraceContext &context) noexcept {
    if (!context.sampled()) {
        return;
    }
    const auto it = traceContextUnsupported_.find(backend.getType());
    if (it == traceContextUnsupported_.end()) {
        return;
    }
    nixl::trace::logOnce(it->second, [&backend] {
        NIXL_WARN << "nixl::trace: backend '" << backend.getType()
                  << "' cannot carry trace contexts, so sampled transfers through it reach "
                     "remote agents untraced; logged once per backend and agent";
    });
}

/** Create and register a backend engine. */
nixl_status_t
nixlAgent::createBackend(const nixl_backend_t &type,
                         const nixl_b_params_t &params,
                         nixlBackendH* &bknd_hndl) {

    NIXL_LOCK_GUARD(data->lock);
    // Registering same type of backend is not supported, unlikely and prob error
    if (data->backendEngines_.count(type) != 0) {
        NIXL_ERROR_FUNC << "backend already created for type '" << type << "'";
        return NIXL_ERR_INVALID_PARAM;
    }

    // Check if the plugin is in an illegal combination with another plugin backend already created
    for (const auto &combination : illegal_plugin_combinations) {
        if (std::find(combination.begin(), combination.end(), type) != combination.end()) {
            for (const auto &plugin_name : combination) {
                if (plugin_name != type &&
                    data->backendEngines_.find(plugin_name) != data->backendEngines_.end()) {
                    NIXL_ERROR_FUNC << "Plugin backend " << type
                                    << " is in illegal combination with " << plugin_name;
                    return NIXL_ERR_NOT_ALLOWED;
                }
            }
        }
    }

    nixlBackendInitParams init_params;
    init_params.localAgent = data->name_;
    init_params.type = type;
    init_params.customParams = const_cast<nixl_b_params_t *>(&params);
    init_params.enableProgTh = data->config_.useProgThread;
    init_params.pthrDelay = data->config_.pthrDelay;
    init_params.syncMode = data->config_.syncMode;
    init_params.enableTelemetry_ = (data->telemetry_ != nullptr);

    std::unique_ptr<nixlBackendTraceSink> trace_sink;
    if (data->tracer_ != nullptr) {
        trace_sink = std::make_unique<nixl::trace::TracerPhaseSink>(
            *data->tracer_, type, data->telemetry_.get());
        init_params.traceSink = trace_sink.get();
    }

    // First, try to load the backend as a plugin
    auto& plugin_manager = nixlPluginManager::getInstance();
    auto plugin_handle = plugin_manager.loadBackendPlugin(type);

    if (!plugin_handle) {
        NIXL_ERROR_FUNC << "unsupported backend '" << type << "'";
        return NIXL_ERR_NOT_FOUND;
    }

    // Plugin found, use it to create the backend
    backend_ptr_t backend(plugin_handle->createEngine(&init_params));

    if (!backend) {
        NIXL_ERROR_FUNC << "backend creation failed for '" << type << "'";
        return NIXL_ERR_BACKEND;
    }

    if (backend->getInitErr()) {
        NIXL_ERROR_FUNC << "backend initialization error for '" << type << "'";
        return NIXL_ERR_BACKEND;
    }

    std::string conn_info;

    if (backend->supportsRemote()) {
        if (!backend->supportsNotif()) {
            NIXL_ERROR_FUNC << "backend '" << type << "' supportsRemote but not notifications";
            return NIXL_ERR_BACKEND;
        }

        const nixl_status_t ret = backend->getConnInfo(conn_info);
        if (ret != NIXL_SUCCESS) {
            NIXL_ERROR_FUNC << "failed to get connection info for '" << type << "' with status "
                            << ret;
            return ret;
        }
    }

    if (backend->supportsLocal()) {
        const nixl_status_t ret = backend->connect(data->name_);

        if (NIXL_SUCCESS != ret) {
            NIXL_ERROR_FUNC << "backend '" << type
                            << "' encountered error during intra-agent transfer setup with status "
                            << ret;
            return ret;
        }
    }

    for (auto &elm : backend->getSupportedMems()) {
        // First time creating this backend handle, so unique
        // The order of creation sets the preference order
        data->memToBackend[elm].push_back(backend.get());
    }

    if (backend->supportsRemote()) {
        data->notifEngines.push_back(backend.get());
        data->connMd_[type] = conn_info;
        if ((data->tracer_ != nullptr) &&
            !backend->supportsCapability(nixl_backend_capability_t::TRACE_CONTEXT)) {
            data->traceContextUnsupported_.try_emplace(type);
        }
    }

    const auto [it, inserted] =
        data->backendHandles_.try_emplace(type, std::make_unique<nixlBackendH>(backend.get()));
    NIXL_ASSERT(inserted);
    bknd_hndl = it->second.get();

    if (trace_sink != nullptr) {
        data->traceSinks_.insert_or_assign(type, std::move(trace_sink));
    }
    data->backendEngines_.try_emplace(type, std::move(backend));

    // TODO: Check if backend supports ProgThread
    //       when threading is in agent

    NIXL_DEBUG << "Created backend: " << type;

    return NIXL_SUCCESS;
}

nixl_status_t
nixlAgent::queryMem(const nixl_reg_dlist_t &descs,
                    std::vector<nixl_query_resp_t> &resp,
                    const nixl_opt_args_t *extra_params) const {

    if (!extra_params || extra_params->backends.size() != 1) {
        NIXL_ERROR_FUNC << "this method requires exactly one backend to be passed";
        return NIXL_ERR_INVALID_PARAM;
    }

    return extra_params->backends[0]->getEngine()->queryMem(descs, resp);
}

nixl_status_t
nixlAgent::registerMem(const nixl_reg_dlist_t &descs,
                       const nixl_opt_args_t* extra_params) {
    NIXL_TRACE_SCOPE(
        trace_span, data->tracer_.get(), "nixl::registerMem", nixl::trace::Kind::MemoryW);
    NIXL_TRACE_ATTR(trace_span, "mem_type", static_cast<std::int64_t>(descs.getType()));

    const auto filtered_descs = filterZeroLenMemoryDescs(descs);
    const nixl_reg_dlist_t &eff_descs = filtered_descs ? *filtered_descs : descs;

    backend_list_t* backend_list;
    unsigned int    count = 0;

    NIXL_LOCK_GUARD(data->lock);

    data->warnAboutEfaHardwareMismatch();

    if (!extra_params || extra_params->backends.size() == 0) {
        backend_list = &data->memToBackend[descs.getType()];
        if (backend_list->empty()) {
            NIXL_ERROR_FUNC << "no available backends for mem type '" << descs.getType() << "'";
            return NIXL_ERR_NOT_FOUND;
        }
    } else {
        backend_list = new backend_list_t();
        for (auto & elm : extra_params->backends)
            backend_list->push_back(elm->getEngine());
    }

    if (filtered_descs && eff_descs.isEmpty()) [[unlikely]] {
        const auto &supported = data->memToBackend[descs.getType()];
        for (auto *backend : *backend_list) {
            if (std::find(supported.begin(), supported.end(), backend) != supported.end()) {
                count++;
                if (backend->supportsLocal()) {
                    data->remoteSections_.try_emplace(
                        data->name_, std::make_shared<nixlRemoteSection>(data->name_));
                }
            }
        }
    }

    // Best effort, if at least one succeeds NIXL_SUCCESS is returned
    // Can become more sophisticated to have a soft error case
    for (size_t i = 0; !(filtered_descs && eff_descs.isEmpty()) && i < backend_list->size(); ++i) {
        nixlBackendEngine* backend = (*backend_list)[i];
        // meta_descs use to be passed to loadLocalData
        nixl_sec_dlist_t sec_descs(eff_descs.getType());
        nixl_status_t ret = data->localSection_.addDescList(eff_descs, backend, sec_descs);
        if (ret == NIXL_SUCCESS) {
            if (backend->supportsLocal()) {
                const auto [it, inserted] = data->remoteSections_.try_emplace(
                    data->name_, std::make_shared<nixlRemoteSection>(data->name_));

                ret = it->second->loadLocalData(std::move(sec_descs), backend);
                if (ret == NIXL_SUCCESS) {
                    count++;
                } else {
                    data->localSection_.remDescList(eff_descs, backend);
                }
            } else {
                count++;
            }
        } // a bad_ret can be saved in an else
    }

    if (extra_params && extra_params->backends.size() > 0)
        delete backend_list;

    if (count > 0) {
        // sum all the sizes of the descriptors using std::accumulate
        if (data->telemetry_) {
            uint64_t total_size = std::accumulate(
                descs.begin(),
                descs.end(),
                uint64_t{0},
                [](uint64_t sum, const nixlBlobDesc &desc) { return sum + desc.len; });
            data->telemetry_->updateMemoryRegistered(total_size);
        }
        return NIXL_SUCCESS;
    }
    NIXL_ERROR_FUNC << "registration failed for the specified or all potential backends";
    return NIXL_ERR_BACKEND;
}

nixl_status_t
nixlAgent::deregisterMem(const nixl_reg_dlist_t &descs,
                         const nixl_opt_args_t* extra_params) {
    NIXL_TRACE_SCOPE(
        trace_span, data->tracer_.get(), "nixl::deregisterMem", nixl::trace::Kind::Generic);
    NIXL_TRACE_ATTR(trace_span, "mem_type", static_cast<std::int64_t>(descs.getType()));

    const auto filtered_descs = filterZeroLenMemoryDescs(descs);
    const nixl_reg_dlist_t &eff_descs = filtered_descs ? *filtered_descs : descs;

    backend_set_t backend_set;
    nixl_status_t bad_ret = NIXL_SUCCESS;

    NIXL_LOCK_GUARD(data->lock);
    if (filtered_descs && eff_descs.isEmpty()) [[unlikely]] {
        if ((!extra_params || extra_params->backends.empty()) &&
            data->memToBackend[descs.getType()].empty()) {
            NIXL_ERROR_FUNC << "no available backends for mem type '" << descs.getType() << "'";
            return NIXL_ERR_NOT_FOUND;
        }
        if (data->telemetry_) {
            data->telemetry_->updateMemoryDeregistered(0);
        }
        return NIXL_SUCCESS;
    }

    if (!extra_params || extra_params->backends.size() == 0) {
        backend_set_t *avail_backends = data->localSection_.queryBackends(eff_descs.getType());
        if (!avail_backends || avail_backends->empty()) {
            NIXL_ERROR_FUNC << "no available backends for mem type '" << eff_descs.getType() << "'";
            return NIXL_ERR_NOT_FOUND;
        }
        // Make a copy as we might change it in remDescList
        backend_set = *avail_backends;
    } else {
        for (auto & elm : extra_params->backends)
            backend_set.insert(elm->getEngine());
    }

    // Doing best effort, and returning err if any
    for (auto &backend : backend_set) {
        if (backend->supportsLocal()) {
            const auto it = data->remoteSections_.find(data->name_);
            if (it != data->remoteSections_.end()) {
                it->second->removeLocalData(eff_descs, *backend);
            }
        }

        const nixl_status_t ret = data->localSection_.remDescList(eff_descs, backend);
        if (ret != NIXL_SUCCESS) {
            bad_ret = ret;
        }
    }
    if (bad_ret == NIXL_SUCCESS) {
        if (data->telemetry_) {
            uint64_t total_size = std::accumulate(
                descs.begin(),
                descs.end(),
                uint64_t{0},
                [](uint64_t sum, const nixlBlobDesc &desc) { return sum + desc.len; });
            data->telemetry_->updateMemoryDeregistered(total_size);
        }
    } else {
        NIXL_ERROR_FUNC << "deregistration failed on at least one backend with status " << bad_ret;
    }
    return bad_ret;
}

nixl_status_t
nixlAgent::makeConnection(const std::string &remote_agent,
                          const nixl_opt_args_t* extra_params) {
    NIXL_TRACE_SCOPE(
        trace_span, data->tracer_.get(), "nixl::makeConnection", nixl::trace::Kind::Generic);
    NIXL_TRACE_ATTR(trace_span, "remote_agent", std::string_view{remote_agent});

    std::set<nixl_backend_t> backend_set;
    int count = 0;

    NIXL_LOCK_GUARD(data->lock);
    if (data->remoteBackends_.count(remote_agent) == 0) {
        NIXL_ERROR_FUNC << "metadata for remote agent '" << remote_agent << "' not found";
        return NIXL_ERR_NOT_FOUND;
    }

    if (!extra_params || extra_params->backends.size() == 0) {
        if (data->remoteBackends_[remote_agent].empty()) {
            NIXL_ERROR_FUNC << "no backends are found in metadata for remote agent '"
                            << remote_agent << "'";
            return NIXL_ERR_NOT_FOUND;
        }
        for (auto &[r_bknd, conn_info] : data->remoteBackends_[remote_agent])
            backend_set.insert(r_bknd);
    } else {
        for (auto & elm : extra_params->backends)
            backend_set.insert(elm->getEngine()->getType());
    }

    // For now trying to make all the connections, can become best effort,
    nixl_status_t ret = NIXL_SUCCESS;
    for (auto & backend: backend_set) {
        const auto iter = data->backendEngines_.find(backend);
        if (iter != data->backendEngines_.end()) {
            nixlBackendEngine *eng = iter->second.get();
            ret = eng->connect(remote_agent);
            if (ret) {
                NIXL_ERROR_FUNC << "connect('" << remote_agent << "') failed on backend '"
                                << eng->getType() << "' with status " << ret;
                break;
            }
            count++;
        }
    }

    if (ret) { // Error is already logged
        return ret;
    }

    if (count == 0) { // No common backend
        NIXL_ERROR_FUNC << "no common backend to connect with '" << remote_agent << "'";
        return NIXL_ERR_BACKEND;
    }

    return NIXL_SUCCESS;
}

template<class dlist_t>
nixl_status_t
nixlAgentData::prepXferDlist(const std::string &agent_name,
                             const dlist_t &descs,
                             nixlDlistH *&dlist_hndl,
                             const nixl_opt_args_t *extra_params) {

    // Using a set as order is not important to revert the operation
    backend_set_t *backend_set;
    const bool init_side = (agent_name == NIXL_INIT_AGENT);

    NIXL_SHARED_LOCK_GUARD(lock);
    // When central KV is supported, still it should return error,
    // just we can add a call to fetchRemoteMD for next time
    const auto rem_sec_it = remoteSections_.find(agent_name);
    if (!init_side && (remoteSections_.end() == rem_sec_it)) {
        NIXL_ERROR_FUNC << "metadata for remote agent '" << agent_name << "' not found";
        addErrorTelemetry(NIXL_ERR_NOT_FOUND);
        return NIXL_ERR_NOT_FOUND;
    }

    nixlMemSection &section = init_side ? static_cast<nixlMemSection &>(localSection_) :
                                          static_cast<nixlMemSection &>(*rem_sec_it->second);

    std::optional<nixl_xfer_dlist_t> non_zero_descs;
    if constexpr (std::is_same_v<dlist_t, nixl_xfer_dlist_t>) {
        non_zero_descs = filterZeroLenMemoryDescs(descs);
    }
    const bool all_zero_len = non_zero_descs && non_zero_descs->isEmpty();

    backend_set_t fallback_backends;
    if (!extra_params || (extra_params->backends.size() == 0)) {
        backend_set = section.queryBackends(descs.getType());

        if (all_zero_len) [[unlikely]] {
            if (backend_set) {
                fallback_backends.insert(backend_set->begin(), backend_set->end());
            }
            if (init_side || (agent_name == name_)) {
                for (auto *backend : memToBackend[descs.getType()]) {
                    if (init_side || backend->supportsLocal()) {
                        fallback_backends.insert(backend);
                    }
                }
            } else if (const auto rb_it = remoteBackends_.find(agent_name);
                       rb_it != remoteBackends_.end()) {
                for (const auto &[bknd_name, conn_info] : rb_it->second) {
                    if (const auto be_it = backendEngines_.find(bknd_name);
                        be_it != backendEngines_.end()) {
                        fallback_backends.insert(be_it->second.get());
                    }
                }
            }
            backend_set = &fallback_backends;
        }

        if (!backend_set || backend_set->empty()) {
            NIXL_ERROR_FUNC << "no available backends for mem type '" << descs.getType() << "'";
            addErrorTelemetry(NIXL_ERR_NOT_FOUND);
            return NIXL_ERR_NOT_FOUND;
        }
    } else {
        backend_set = new backend_set_t();
        for (auto &elm : extra_params->backends) {
            backend_set->insert(elm->getEngine());
        }
    }

    // TODO [Perf]: Avoid heap allocation on the datapath, maybe use a mem pool

    nixlDlistH::descs_t dlists;

    for (const auto &backend : *backend_set) {
        nixl_meta_stride_dlist_t dlist(descs.getType());
        nixl_status_t pop_ret;
        if constexpr (std::is_same_v<dlist_t, nixl_xfer_dlist_t>) {
            pop_ret = non_zero_descs ?
                populateWithZeroLen(section, descs, *non_zero_descs, backend, dlist) :
                section.populate(descs, backend, dlist);
        } else {
            pop_ret = section.populate(descs, backend, dlist);
        }
        if (pop_ret == NIXL_SUCCESS) {
            NIXL_DEBUG << "backend " << backend->getType() << ": prepared " << descs.descCount()
                       << " descriptors into " << dlist.descCount() << " strides";

            dlists.try_emplace(backend,
                               std::make_unique<nixl_meta_stride_dlist_t>(std::move(dlist)));
        }
    }

    if (extra_params && (extra_params->backends.size() > 0)) {
        delete backend_set;
    }

    if (dlists.empty()) {
        dlist_hndl = nullptr;
        NIXL_ERROR_FUNC << "failed to prepare the descriptors for any of "
                           "the specified or potential backends for agent '"
                        << agent_name << "'";
        addErrorTelemetry(NIXL_ERR_NOT_FOUND);
        return NIXL_ERR_NOT_FOUND;
    }

    dlist_hndl =
        new nixlDlistH(agent_name,
                       std::move(dlists),
                       init_side ? std::weak_ptr<nixlRemoteSection>() : rem_sec_it->second);
    return NIXL_SUCCESS;
}

nixl_status_t
nixlAgent::prepXferDlist(const std::string &agent_name,
                         const nixl_xfer_dlist_t &descs,
                         nixlDlistH *&dlist_hndl,
                         const nixl_opt_args_t *extra_params) const {
    return data->prepXferDlist(agent_name, descs, dlist_hndl, extra_params);
}

nixl_status_t
nixlAgent::prepXferDlist(const nixl_xfer_dlist_t &descs,
                         nixlDlistH *&dlist_hndl,
                         const nixl_opt_args_t *extra_params) const {
    return prepXferDlist(NIXL_INIT_AGENT, descs, dlist_hndl, extra_params);
}

nixl_status_t
nixlAgent::prepXferDlist(const std::string &agent_name,
                         const nixl_stride_dlist_t &descs,
                         nixlDlistH *&dlist_hndl,
                         const nixl_opt_args_t *extra_params) const {
    return data->prepXferDlist(agent_name, descs, dlist_hndl, extra_params);
}

nixl_status_t
nixlAgent::prepXferDlist(const nixl_stride_dlist_t &descs,
                         nixlDlistH *&dlist_hndl,
                         const nixl_opt_args_t *extra_params) const {
    return prepXferDlist(NIXL_INIT_AGENT, descs, dlist_hndl, extra_params);
}

nixl_status_t
nixlAgent::makeXferReq (const nixl_xfer_op_t &operation,
                        const nixlDlistH* local_side,
                        const std::vector<int> &local_indices,
                        const nixlDlistH* remote_side,
                        const std::vector<int> &remote_indices,
                        nixlXferReqH* &req_hndl,
                        const nixl_opt_args_t* extra_params) const {
    if (!local_side || !remote_side) {
        NIXL_ERROR_FUNC << "local or remote side handle is null";
        data->addErrorTelemetry(NIXL_ERR_INVALID_PARAM);
        req_hndl = nullptr;
        return NIXL_ERR_INVALID_PARAM;
    }

    return makeXferReq(operation,
                       *local_side,
                       local_indices,
                       *remote_side,
                       remote_indices,
                       req_hndl,
                       extra_params);
}

nixl_status_t
nixlAgent::makeXferReq(nixl_xfer_op_t operation,
                       const nixlDlistH &local_side,
                       std::span<const int> local_indices,
                       const nixlDlistH &remote_side,
                       std::span<const int> remote_indices,
                       nixlXferReqH *&req_hndl,
                       const nixl_opt_args_t *extra_params) const {
    NIXL_TRACE_SCOPE(
        trace_span, data->tracer_.get(), "nixl::makeXferReq", nixl::trace::Kind::Generic);
    NIXL_TRACE_ATTR(trace_span, "desc_count", static_cast<std::int64_t>(local_indices.size()));

    nixl_opt_b_args_t  opt_args;
    nixl_status_t      ret;
    int                desc_count = (int) local_indices.size();
    nixlBackendEngine* backend    = nullptr;

    req_hndl = nullptr;

    if ((!local_side.remoteAgent.empty()) || remote_side.remoteAgent.empty()) {
        NIXL_ERROR_FUNC << "invalid sides (local must be local, remote must be remote)";
        data->addErrorTelemetry(NIXL_ERR_INVALID_PARAM);
        return NIXL_ERR_INVALID_PARAM;
    }

    if ((desc_count == 0) || (remote_indices.size() == 0) ||
        (desc_count != (int)remote_indices.size())) {
        NIXL_ERROR_FUNC << "different number of indices for local (" << desc_count << "), remote ("
                        << remote_indices.size() << ")";
        return NIXL_ERR_INVALID_PARAM;
    }

    const bool need_notif = extra_params && (extra_params->notif || extra_params->hasNotif);
    if (extra_params && extra_params->backends.size() > 0) {
        for (auto & elm : extra_params->backends) {
            if ((local_side.descs.count(elm->getEngine()) > 0) &&
                (remote_side.descs.count(elm->getEngine()) > 0)) {
                backend = elm->getEngine();
                break;
            }
        }
    } else {
        for (auto &loc_bknd : local_side.descs) {
            if (remote_side.descs.count(loc_bknd.first) != 0) {
                if (!backend) {
                    backend = loc_bknd.first;
                }
                if (!need_notif || loc_bknd.first->supportsNotif()) {
                    backend = loc_bknd.first;
                    break;
                }
            }
        }
    }

    if (!backend) {
        NIXL_ERROR_FUNC << "could not find a common backend in the specified or "
                           "available list of backends for the prepped Dlists";
        return NIXL_ERR_INVALID_PARAM;
    }

    if (extra_params) {
        opt_args.customParam = extra_params->customParam;
    }

    const nixl_status_t notif_status = setNotif(*backend, extra_params, opt_args);
    if (notif_status != NIXL_SUCCESS) {
        return notif_status;
    }

    NIXL_SHARED_LOCK_GUARD(data->lock);
    // The prepped remote dlist snapshot is only valid for the remote registration generation
    // it was prepared from: reject if that generation was invalidated or replaced since.
    auto remote_sec_ref = remote_side.remoteSectionRef.lock();
    if (!remote_sec_ref || !remote_sec_ref->isValid()) {
        NIXL_ERROR_FUNC << "remote agent '" << remote_side.remoteAgent
                        << "' was invalidated or re-registered after prepped xfer request "
                           "creation; prepped descriptor lists must be re-created";
        data->addErrorTelemetry(NIXL_ERR_NOT_FOUND);
        return NIXL_ERR_NOT_FOUND;
    }

    const nixl_meta_stride_dlist_t &local_descs = *local_side.descs.at(backend);
    const nixl_meta_stride_dlist_t &remote_descs = *remote_side.descs.at(backend);

    // TODO [Perf]: Avoid heap allocation on the datapath, maybe use a mem pool

    auto handle =
        std::make_unique<nixlXferReqH>(remote_side.remoteAgent,
                                       operation,
                                       local_descs.getType(),
                                       remote_descs.getType(),
                                       desc_count,
                                       std::move(remote_sec_ref),
                                       nixl::trace::TraceContext{data->tracer_.get()},
                                       nixl::trace::generateRequestId(data->tracer_.get()));
    NIXL_TRACE_ATTR(trace_span, "nixl.xfer_request_id", std::to_string(handle->traceRequestId()));

    size_t total_bytes = 0;
    const bool skip_desc_merge = extra_params && extra_params->skipDescMerge;
    const bool drop_zero_len =
        isMemorySeg(local_descs.getType()) && isMemorySeg(remote_descs.getType());
    ret = mergeIndices(local_descs,
                       remote_descs,
                       local_indices,
                       remote_indices,
                       skip_desc_merge,
                       drop_zero_len,
                       handle->initiatorDescs,
                       handle->targetDescs,
                       total_bytes);
    if (ret != NIXL_SUCCESS) {
        return ret;
    }

    NIXL_DEBUG << "makeXfer bytes: " << total_bytes
               << ", descs: " << handle->initiatorDescs.descCount() << ", indices: " << desc_count;

    handle->engine = backend;
    handle->notifMsg = opt_args.notifMsg;
    handle->hasNotif = opt_args.hasNotif;
    handle->isNoOp_ = (handle->initiatorDescs.descCount() == 0);

    // Set unconditionally so the trace bytes/desc_count attributes are correct
    // even when telemetry is disabled; both telemetry and tracing read these
    // fields when active.
    handle->telemetry.totalBytes = total_bytes;
    handle->telemetry.descCount = handle->initiatorDescs.descCount();

    if (handle->isNoOp_) [[unlikely]] {
        data->warnIfTraceContextUnsupported(*backend, handle->traceContext());
        req_hndl = handle.release();
        return NIXL_SUCCESS;
    }

    opt_args.traceContext = &handle->traceContext();
    opt_args.traceRequestId = handle->traceRequestId();
    ret = handle->engine->prepXfer(handle->backendOp,
                                   handle->initiatorDescs,
                                   handle->targetDescs,
                                   handle->remoteAgent,
                                   handle->backendHandle,
                                   &opt_args);
    if (ret != NIXL_SUCCESS) {
        NIXL_ERROR_FUNC << "backend '" << backend->getType()
                        << "' failed to prepare the transfer request with status " << ret;
        data->addErrorTelemetry(ret);
        return ret;
    }

    data->warnIfTraceContextUnsupported(*backend, handle->traceContext());
    req_hndl = handle.release();
    return NIXL_SUCCESS;
}

nixl_status_t
nixlAgent::createXferReq(const nixl_xfer_op_t &operation,
                         const nixl_xfer_dlist_t &local_descs,
                         const nixl_xfer_dlist_t &remote_descs,
                         const std::string &remote_agent,
                         nixlXferReqH* &req_hndl,
                         const nixl_opt_args_t* extra_params) const {
    NIXL_TRACE_SCOPE(
        trace_span, data->tracer_.get(), "nixl::createXferReq", nixl::trace::Kind::Generic);
    NIXL_TRACE_ATTR(trace_span, "remote_agent", std::string_view{remote_agent});
    NIXL_TRACE_ATTR(trace_span, "desc_count", static_cast<std::int64_t>(local_descs.descCount()));

    nixl_status_t ret1, ret2;
    nixl_opt_b_args_t opt_args;
    backend_set_t backend_set;

    req_hndl = nullptr;

    // Check the correspondence between descriptor lists
    if (local_descs.descCount() != remote_descs.descCount()) {
        NIXL_ERROR_FUNC << "different descriptor list sizes (local=" << local_descs.descCount()
                        << ", remote=" << remote_descs.descCount() << ")";
        return NIXL_ERR_INVALID_PARAM;
    }

    size_t total_bytes = 0;
    for (int i = 0; i < local_descs.descCount(); ++i) {
        if (local_descs[i].len != remote_descs[i].len) [[unlikely]] {
            NIXL_ERROR_FUNC << "length mismatch at index " << i;
            return NIXL_ERR_INVALID_PARAM;
        }
        total_bytes += local_descs[i].len;
    }

    const bool drop_zero_len =
        isMemorySeg(local_descs.getType()) && isMemorySeg(remote_descs.getType());
    const auto filtered_local = filterZeroLenMemoryDescs(local_descs);
    const auto filtered_remote = filterZeroLenMemoryDescs(remote_descs);
    const nixl_xfer_dlist_t &eff_local =
        (drop_zero_len && filtered_local) ? *filtered_local : local_descs;
    const nixl_xfer_dlist_t &eff_remote =
        (drop_zero_len && filtered_remote) ? *filtered_remote : remote_descs;
    const bool all_zero_len = drop_zero_len && filtered_local && eff_local.isEmpty();

    NIXL_SHARED_LOCK_GUARD(data->lock);
    const auto rem_sec_it = data->remoteSections_.find(remote_agent);
    if (data->remoteSections_.end() == rem_sec_it) {
        NIXL_ERROR_FUNC << "metadata for remote agent '" << remote_agent << "' not found";
        data->addErrorTelemetry(NIXL_ERR_NOT_FOUND);
        return NIXL_ERR_NOT_FOUND;
    }

    if (!extra_params || extra_params->backends.size() == 0) {
        // Finding backends that support the corresponding memories
        // locally and remotely, and find the common ones.
        backend_set_t *local_set = data->localSection_.queryBackends(local_descs.getType());
        backend_set_t *remote_set = rem_sec_it->second->queryBackends(remote_descs.getType());
        if (!local_set || !remote_set) {
            NIXL_ERROR_FUNC << "no backends found for local or remote for their "
                               "corresponding memory type";
            return NIXL_ERR_NOT_FOUND;
        }

        for (auto & elm : *local_set)
            if (remote_set->count(elm) != 0) {
                backend_set.insert(elm);
            }

        const bool local_zero_only = filtered_local && filtered_local->isEmpty();
        const bool remote_zero_only = filtered_remote && filtered_remote->isEmpty();
        if (all_zero_len || (backend_set.empty() && (local_zero_only || remote_zero_only)))
            [[unlikely]] {
            const bool is_self = (remote_agent == data->name_);
            const auto &local_mem = data->memToBackend[local_descs.getType()];
            const auto &remote_mem = data->memToBackend[remote_descs.getType()];
            const auto rb_it = data->remoteBackends_.find(remote_agent);

            backend_set_t local_cands = *local_set;
            if (local_zero_only) {
                local_cands.insert(local_mem.begin(), local_mem.end());
            }
            for (auto *backend : local_cands) {
                bool remote_ok = (remote_set->count(backend) != 0);
                if (!remote_ok && remote_zero_only) {
                    remote_ok = is_self ?
                        (backend->supportsLocal() &&
                         std::find(remote_mem.begin(), remote_mem.end(), backend) !=
                             remote_mem.end()) :
                        (rb_it != data->remoteBackends_.end() &&
                         rb_it->second.count(backend->getType()) != 0);
                }
                if (remote_ok) {
                    backend_set.insert(backend);
                }
            }
        }

        if (backend_set.empty()) {
            NIXL_ERROR_FUNC << "no potential backend found to be able to do the transfer";
            return NIXL_ERR_NOT_FOUND;
        }
    } else {
        for (auto & elm : extra_params->backends)
            backend_set.insert(elm->getEngine());
    }

    // TODO: when central KV is supported, add a call to fetchRemoteMD
    // TODO: merge descriptors back to back in memory (like makeXferReq).
    // TODO [Perf]: Avoid heap allocation on the datapath, maybe use a mem pool

    auto handle =
        std::make_unique<nixlXferReqH>(remote_agent,
                                       operation,
                                       local_descs.getType(),
                                       remote_descs.getType(),
                                       eff_local.descCount(),
                                       rem_sec_it->second,
                                       nixl::trace::TraceContext{data->tracer_.get()},
                                       nixl::trace::generateRequestId(data->tracer_.get()));
    NIXL_TRACE_ATTR(trace_span, "nixl.xfer_request_id", std::to_string(handle->traceRequestId()));

    // Currently we loop through and find first local match. Can use a
    // preference list or more exhaustive search.
    if (all_zero_len) [[unlikely]] {
        const bool need_notif = extra_params && (extra_params->notif || extra_params->hasNotif);
        const auto it = need_notif ?
            std::find_if(backend_set.begin(),
                         backend_set.end(),
                         [](const nixlBackendEngine *b) { return b->supportsNotif(); }) :
            backend_set.end();
        handle->engine = (it != backend_set.end()) ? *it : *backend_set.begin();
        NIXL_DEBUG << "Selected backend for zero-length transfer: " << handle->engine->getType();
    }
    for (auto &backend : backend_set) {
        if (handle->engine) {
            break;
        }
        // If populate fails, it clears the resp before return
        ret1 = (!drop_zero_len && filtered_local) ?
            populateMetaWithZeroLen(
                data->localSection_, eff_local, *filtered_local, backend, handle->initiatorDescs) :
            data->localSection_.populate(eff_local, backend, handle->initiatorDescs);
        ret2 = (!drop_zero_len && filtered_remote) ?
            populateMetaWithZeroLen(
                *rem_sec_it->second, eff_remote, *filtered_remote, backend, handle->targetDescs) :
            rem_sec_it->second->populate(eff_remote, backend, handle->targetDescs);

        if ((ret1 == NIXL_SUCCESS) && (ret2 == NIXL_SUCCESS)) {
            NIXL_DEBUG << "Selected backend: " << backend->getType();
            handle->engine = backend;
            break;
        }
    }

    if (!handle->engine) {
        NIXL_ERROR_FUNC << "no specified or potential backend had the required "
                           "registrations to be able to do the transfer";
        data->addErrorTelemetry(NIXL_ERR_NOT_FOUND);
        return NIXL_ERR_NOT_FOUND;
    }

    if (extra_params) {
        if (extra_params->customParam.length() > 0)
            opt_args.customParam = extra_params->customParam;
    }

    const nixl_status_t notif_status = setNotif(*handle->engine, extra_params, opt_args);
    if (notif_status != NIXL_SUCCESS) {
        data->addErrorTelemetry(notif_status);
        return notif_status;
    }

    handle->notifMsg = opt_args.notifMsg;
    handle->hasNotif = opt_args.hasNotif;
    handle->isNoOp_ = all_zero_len;

    // Set unconditionally so the trace bytes/desc_count attributes are correct
    // even when telemetry is disabled; both telemetry and tracing read these
    // fields when active.
    handle->telemetry.totalBytes = total_bytes;
    handle->telemetry.descCount = handle->initiatorDescs.descCount();

    if (handle->isNoOp_) [[unlikely]] {
        data->warnIfTraceContextUnsupported(*handle->engine, handle->traceContext());
        req_hndl = handle.release();
        return NIXL_SUCCESS;
    }

    opt_args.traceContext = &handle->traceContext();
    opt_args.traceRequestId = handle->traceRequestId();
    ret1 = handle->engine->prepXfer(handle->backendOp,
                                    handle->initiatorDescs,
                                    handle->targetDescs,
                                    handle->remoteAgent,
                                    handle->backendHandle,
                                    &opt_args);
    if (ret1 != NIXL_SUCCESS) {
        NIXL_ERROR_FUNC << "backend '" << handle->engine->getType()
                        << "' failed to prepare the transfer request with status " << ret1;
        data->addErrorTelemetry(ret1);
        return ret1;
    }

    data->warnIfTraceContextUnsupported(*handle->engine, handle->traceContext());
    req_hndl = handle.release();
    return NIXL_SUCCESS;
}

nixl_status_t
nixlAgent::estimateXferCost(const nixlXferReqH *req_hndl,
                            std::chrono::microseconds &duration,
                            std::chrono::microseconds &err_margin,
                            nixl_cost_t &method,
                            const nixl_opt_args_t* extra_params) const
{
    nixl_status_t ret;
    NIXL_SHARED_LOCK_GUARD(data->lock);

    // Check if the remote agent connection info is still valid
    // (assuming cost estimation requires connection info like transfers)
    if (!req_hndl->remoteAgent.empty() &&
        (!req_hndl->remoteSection || !req_hndl->remoteSection->isValid())) {
        NIXL_ERROR_FUNC << "invalid request handle, remote agent was invalidated or "
                           "re-registered after transfer request creation";
        data->addErrorTelemetry(NIXL_ERR_NOT_FOUND);
        return NIXL_ERR_NOT_FOUND;
    }

    if (!req_hndl->engine) {
        NIXL_ERROR_FUNC << "invalid request handle: engine is null";
        data->addErrorTelemetry(NIXL_ERR_UNKNOWN);
        return NIXL_ERR_UNKNOWN;
    }

    if (req_hndl->isNoOp_) [[unlikely]] {
        duration = std::chrono::microseconds(0);
        err_margin = std::chrono::microseconds(0);
        method = nixl_cost_t::ANALYTICAL_BACKEND;
        return NIXL_SUCCESS;
    }

    ret = req_hndl->engine->estimateXferCost(req_hndl->backendOp,
                                             req_hndl->initiatorDescs,
                                             req_hndl->targetDescs,
                                             req_hndl->remoteAgent,
                                             req_hndl->backendHandle,
                                             duration,
                                             err_margin,
                                             method,
                                             extra_params);
    if (ret != NIXL_SUCCESS) {
        NIXL_ERROR_FUNC << "backend '" << req_hndl->engine->getType()
                        << "' failed to estimate the transfer cost with status " << ret;
    }
    return ret;
}

nixl_status_t
nixlAgent::postXferReq(nixlXferReqH *req_hndl,
                       const nixl_opt_args_t* extra_params) const {
    nixl_opt_b_args_t opt_args;

    opt_args.hasNotif = false;

    if (!req_hndl) {
        NIXL_ERROR_FUNC << "transfer request handle is null";
        data->addErrorTelemetry(NIXL_ERR_INVALID_PARAM);
        return NIXL_ERR_INVALID_PARAM;
    }

    nixl::trace::TraceContext call_context = req_hndl->traceContext();
    if (call_context.sampled() && req_hndl->traceRequestSpanIdUsed_) {
        call_context = nixl::trace::generatePostContext(call_context, data->tracer_.get());
    }

    NIXL_TRACE_CORRELATION_SCOPE(data->tracer_.get(), call_context, req_hndl->traceRequestId());
    NIXL_TRACE_CONTEXT_SPAN(trace_span,
                            data->tracer_.get(),
                            req_hndl->backendOp == NIXL_WRITE ? "nixl::postXferReq.write" :
                                                                "nixl::postXferReq.read",
                            req_hndl->backendOp == NIXL_WRITE ? nixl::trace::Kind::CommSend :
                                                                nixl::trace::Kind::CommRecv,
                            call_context,
                            req_hndl->traceRequestId());
    NIXL_TRACE_ATTR(trace_span, "remote_agent", std::string_view{req_hndl->remoteAgent});
    NIXL_TRACE_ATTR(trace_span, "bytes", static_cast<std::int64_t>(req_hndl->telemetry.totalBytes));
    NIXL_TRACE_ATTR(trace_span, "nixl.xfer_request_id", std::to_string(req_hndl->traceRequestId()));

    chrono_point_t start_time;
    std::optional<nixlTime::nixlDuration> timer;
    if (data->telemetry_) {
        start_time = std::chrono::steady_clock::now();
        timer.emplace();
    }

    std::shared_lock<nixlLock> read_lock(data->lock);
    req_hndl->traceRequestSpanIdUsed_ = true;
    // The request was created against a specific remote registration generation: refuse to
    // post if that generation was invalidated or replaced by a re-registration meanwhile.
    if (!req_hndl->remoteSection || !req_hndl->remoteSection->isValid()) {
        NIXL_ERROR_FUNC << "remote agent '" << req_hndl->remoteAgent
                        << "' was invalidated or re-registered after transfer request creation; "
                           "not posting stale handle";
        data->addErrorTelemetry(NIXL_ERR_NOT_FOUND);
        NIXL_TRACE_ATTR(trace_span, "nixl.status", static_cast<std::int64_t>(NIXL_ERR_NOT_FOUND));
        return NIXL_ERR_NOT_FOUND;
    }

    // We can't repost while a request is in progress
    if (req_hndl->status == NIXL_IN_PROG) {
        req_hndl->status = req_hndl->engine->checkXfer(
                                     req_hndl->backendHandle);
        if (req_hndl->status == NIXL_SUCCESS) {
            traceXferComplete(data->tracer_.get(), *req_hndl);
            if (data->telemetry_) {
                req_hndl->updateRequestStats(data->telemetry_.get(), NIXL_TELEMETRY_FINISH);
            }
        }
        if (req_hndl->status == NIXL_IN_PROG) {
            NIXL_ERROR_FUNC << "transfer request is still in progress and cannot be reposted";
            data->addErrorTelemetry(NIXL_ERR_REPOST_ACTIVE);
            NIXL_TRACE_ATTR(
                trace_span, "nixl.status", static_cast<std::int64_t>(NIXL_ERR_REPOST_ACTIVE));
            return NIXL_ERR_REPOST_ACTIVE;
        }

        if (req_hndl->status < 0) {
            traceXferError(data->tracer_.get(), *req_hndl, req_hndl->status);
            data->addErrorTelemetry(req_hndl->status);
        }

        if (req_hndl->status == NIXL_ERR_REMOTE_DISCONNECT) {
            NIXL_ERROR_FUNC << "remote agent '" << req_hndl->remoteAgent
                            << "' was disconnected after transfer request creation";
            NIXL_TRACE_ATTR(
                trace_span, "nixl.status", static_cast<std::int64_t>(NIXL_ERR_REMOTE_DISCONNECT));
            return NIXL_ERR_REMOTE_DISCONNECT;
        }
    }

    // Carrying over notification from xfer handle creation time
    if (req_hndl->hasNotif) {
        opt_args.notifMsg = req_hndl->notifMsg;
        opt_args.hasNotif = true;
    }

    if (extra_params) {
        opt_args.customParam = extra_params->customParam;
    }

    // A notification of extra_params replaces the one of the request
    const nixl_status_t notif_status = setNotif(*req_hndl->engine, extra_params, opt_args);
    if (notif_status != NIXL_SUCCESS) {
        data->addErrorTelemetry(notif_status);
        NIXL_TRACE_ATTR(trace_span, "nixl.status", static_cast<std::int64_t>(notif_status));
        return notif_status;
    }

    if (extra_params) {
        req_hndl->notifMsg = opt_args.notifMsg;
        req_hndl->hasNotif = opt_args.hasNotif;
    }

    req_hndl->tracePostContext_ = call_context;
    opt_args.traceContext = &req_hndl->tracePostContext();
    if (req_hndl->traceRequestId_ != 0) {
        req_hndl->traceExecution_.fetch_add(1, std::memory_order_relaxed);
    }
    opt_args.traceRequestId = req_hndl->traceRequestId();
    opt_args.traceExecution = req_hndl->traceExecution();
    NIXL_TRACE_ATTR(
        trace_span, "nixl.xfer_execution", static_cast<std::int64_t>(opt_args.traceExecution));

    if (timer) {
        req_hndl->telemetry.startTime = start_time;
        req_hndl->timer = *timer;
    }

    // If status is not NIXL_IN_PROG we can repost,
    if (req_hndl->isNoOp_) [[unlikely]] {
        req_hndl->status = opt_args.hasNotif ?
            req_hndl->engine->genNotif(req_hndl->remoteAgent, opt_args.notifMsg) :
            NIXL_SUCCESS;
    } else {
        req_hndl->status = req_hndl->engine->postXfer(req_hndl->backendOp,
                                                      req_hndl->initiatorDescs,
                                                      req_hndl->targetDescs,
                                                      req_hndl->remoteAgent,
                                                      req_hndl->backendHandle,
                                                      &opt_args);
    }

    if (req_hndl->status < 0) {
        traceXferError(data->tracer_.get(), *req_hndl, req_hndl->status);
        if (req_hndl->status == NIXL_ERR_REMOTE_DISCONNECT) {
            NIXL_ERROR_FUNC << "remote agent '" << req_hndl->remoteAgent
                            << "' was disconnected after transfer request creation";
            data->addErrorTelemetry(NIXL_ERR_REMOTE_DISCONNECT);
            NIXL_TRACE_ATTR(
                trace_span, "nixl.status", static_cast<std::int64_t>(NIXL_ERR_REMOTE_DISCONNECT));
            return NIXL_ERR_REMOTE_DISCONNECT;
        } else {
            NIXL_ERROR_FUNC << "backend '" << req_hndl->engine->getType()
                            << "' failed to post the transfer request with status "
                            << req_hndl->status;
        }
    }

    if (req_hndl->status == NIXL_SUCCESS) {
        traceXferComplete(data->tracer_.get(), *req_hndl);
    }

    if (data->telemetry_) {
        NIXL_DEBUG << req_hndl->initiatorDescs.to_string(true);

        if (req_hndl->status < 0) {
            data->addErrorTelemetry(req_hndl->status);
        } else if (req_hndl->status == NIXL_IN_PROG) {
            req_hndl->updateRequestStats(data->telemetry_.get(), NIXL_TELEMETRY_POST);
        } else {
            req_hndl->updateRequestStats(data->telemetry_.get(), NIXL_TELEMETRY_POST_AND_FINISH);
        }
    }

    NIXL_TRACE_ATTR(trace_span, "nixl.status", static_cast<std::int64_t>(req_hndl->status));
    return req_hndl->status;
}

nixl_status_t
nixlAgent::getXferStatus (nixlXferReqH *req_hndl) const {

    std::shared_lock<nixlLock> read_lock(data->lock);
    // If the status is done, no need to recheck and no state changes.
    // Same for users incorrectly recalling this method in error/done.
    if (req_hndl->status == NIXL_IN_PROG) {
        req_hndl->status = req_hndl->engine->checkXfer(req_hndl->backendHandle);
        if (req_hndl->status < 0) {
            traceXferError(data->tracer_.get(), *req_hndl, req_hndl->status);
            if (req_hndl->status == NIXL_ERR_REMOTE_DISCONNECT) {
                data->addErrorTelemetry(NIXL_ERR_REMOTE_DISCONNECT);
                return NIXL_ERR_REMOTE_DISCONNECT;
            } else {
                NIXL_ERROR_FUNC << "backend '" << req_hndl->engine->getType()
                                << "' returned error status " << req_hndl->status;
            }
        }
        if (req_hndl->status == NIXL_SUCCESS) {
            traceXferComplete(data->tracer_.get(), *req_hndl);
        }
        if (data->telemetry_) {
            if (req_hndl->status == NIXL_SUCCESS) {
                req_hndl->updateRequestStats(data->telemetry_.get(), NIXL_TELEMETRY_FINISH);
            } else if (req_hndl->status < 0) {
                data->addErrorTelemetry(req_hndl->status);
            }
        }
    }

    // If the status is error when entering this method, it was already logged
    return req_hndl->status;
}

nixl_status_t
nixlAgent::getXferTelemetry(const nixlXferReqH *req_hndl, nixl_xfer_telem_t &telemetry) const {

    if (!data->telemetry_) {
        NIXL_ERROR_FUNC << "cannot return values when telemetry is not enabled.";
        return NIXL_ERR_NO_TELEMETRY;
    }

    if (req_hndl->status != NIXL_SUCCESS) {
        NIXL_ERROR_FUNC << "Transfer is not complete yet";
        return req_hndl->status;
    }

    telemetry = req_hndl->telemetry;
    return NIXL_SUCCESS;
}

nixl_status_t
nixlAgent::getXferTraceInfo(const nixlXferReqH *req_hndl, nixl_xfer_trace_info_t &info) const {
    if (!req_hndl) {
        NIXL_ERROR_FUNC << "transfer request handle is null";
        return NIXL_ERR_INVALID_PARAM;
    }

    if (req_hndl->traceRequestId() == 0) {
        return NIXL_ERR_NOT_FOUND;
    }

    info.requestId = req_hndl->traceRequestId();
    info.execution = req_hndl->traceExecution();
    info.traceparent = nixl::trace::formatTraceparent(req_hndl->tracePostContext());
    return NIXL_SUCCESS;
}

nixl_status_t
nixlAgent::queryXferBackend(const nixlXferReqH* req_hndl,
                            nixlBackendH* &backend) const {
    NIXL_LOCK_GUARD(data->lock);
    backend = data->backendHandles_[req_hndl->engine->getType()].get();
    return NIXL_SUCCESS;
}

/** Release only when safe; refusal preserves the request and its backend handle for retry. */
nixl_status_t
nixlAgent::releaseXferReq(nixlXferReqH *req_hndl) const {
    NIXL_TRACE_CORRELATION_SCOPE(
        data->tracer_.get(), req_hndl->tracePostContext(), req_hndl->traceRequestId());
    NIXL_TRACE_SCOPE(
        trace_span, data->tracer_.get(), "nixl::releaseXferReq", nixl::trace::Kind::Generic);
    NIXL_TRACE_ATTR(trace_span, "nixl.xfer_request_id", std::to_string(req_hndl->traceRequestId()));
    NIXL_TRACE_ATTR(
        trace_span, "nixl.xfer_execution", static_cast<std::int64_t>(req_hndl->traceExecution()));

    std::shared_lock<nixlLock> read_lock(data->lock);
    std::unique_lock<nixlLock> write_lock(data->lock, std::defer_lock);
    if (req_hndl->remoteSection && !req_hndl->remoteSection->isValid()) [[unlikely]] {
        read_lock.unlock();
        write_lock.lock();
    }
    // Refresh the transfer status before releasing its resources.
    if(req_hndl->status == NIXL_IN_PROG) {
        req_hndl->status = req_hndl->engine->checkXfer(
                                     req_hndl->backendHandle);
        if (req_hndl->status == NIXL_SUCCESS) {
            traceXferComplete(data->tracer_.get(), *req_hndl);
            if (data->telemetry_) {
                req_hndl->updateRequestStats(data->telemetry_.get(), NIXL_TELEMETRY_FINISH);
            }
        } else if (req_hndl->status < 0) {
            traceXferError(data->tracer_.get(), *req_hndl, req_hndl->status);
            data->addErrorTelemetry(req_hndl->status);
        }
    }
    if (req_hndl->status == NIXL_IN_PROG) {
        NIXL_DEBUG << "backend '" << req_hndl->engine->getType()
                   << "' cannot release an active transfer";
        NIXL_TRACE_ATTR(
            trace_span, "nixl.status", static_cast<std::int64_t>(NIXL_ERR_REPOST_ACTIVE));
        return NIXL_ERR_REPOST_ACTIVE;
    }
    // Honor backend release refusal in every cached transfer state. Only a
    // successful release transfers ownership away from the caller.
    if (req_hndl->backendHandle != nullptr) {
        const nixl_status_t release_status = req_hndl->engine->releaseReqH(req_hndl->backendHandle);
        if (release_status != NIXL_SUCCESS) {
            if (release_status == NIXL_IN_PROG || release_status == NIXL_ERR_NOT_ALLOWED) {
                NIXL_DEBUG << "backend '" << req_hndl->engine->getType()
                           << "' deferred transfer request release with status " << release_status;
            } else {
                NIXL_ERROR_FUNC << "backend '" << req_hndl->engine->getType()
                                << "' could not release transfer request and returned status "
                                << release_status;
                data->addErrorTelemetry(NIXL_ERR_REPOST_ACTIVE);
            }
            NIXL_TRACE_ATTR(
                trace_span, "nixl.status", static_cast<std::int64_t>(NIXL_ERR_REPOST_ACTIVE));
            return NIXL_ERR_REPOST_ACTIVE;
        }
        // Prevent a second release in the destructor.
        req_hndl->backendHandle = nullptr;
    }
    NIXL_TRACE_ATTR(trace_span, "nixl.status", static_cast<std::int64_t>(NIXL_SUCCESS));
    delete req_hndl;
    return NIXL_SUCCESS;
}

nixl_status_t
nixlAgent::releasedDlistH (nixlDlistH* dlist_hndl) const {
    NIXL_LOCK_GUARD(data->lock);
    delete dlist_hndl;
    return NIXL_SUCCESS;
}

nixl_status_t
nixlAgent::getNotifs(nixl_notifs_t &notif_map,
                     const nixl_opt_args_t* extra_params) {
    NIXL_TRACE_SCOPE(
        trace_span, data->tracer_.get(), "nixl::getNotifs", nixl::trace::Kind::Metadata);

    notif_list_t bknd_notif_list;
    nixl_status_t   ret, bad_ret=NIXL_SUCCESS;
    backend_list_t* backend_list;

    NIXL_LOCK_GUARD(data->lock);
    if (!extra_params || extra_params->backends.size() == 0) {
        backend_list = &data->notifEngines;
        if (backend_list->empty()) {
            NIXL_ERROR_FUNC << "no backends support notifications";
            return NIXL_ERR_BACKEND;
        }
    } else {
        backend_list = new backend_list_t();
        for (auto & elm : extra_params->backends)
            if (elm->getEngine()->supportsNotif()) {
                backend_list->push_back(elm->getEngine());
            }

        if (backend_list->empty()) {
            NIXL_ERROR_FUNC << "none of specified backends support notifications";
            delete backend_list;
            return NIXL_ERR_BACKEND;
        }
    }

    // Doing best effort, if any backend errors out we return
    // error but proceed with the rest. We can add metadata about
    // the backend to the msg, but user could put it themselves.
    for (auto & eng: *backend_list) {
        bknd_notif_list.clear();
        ret = eng->getNotifs(bknd_notif_list);
        if (ret < 0) {
            NIXL_ERROR_FUNC << "backend '" << eng->getType() << "' returned error status " << ret
                            << " while getting notifications";
            bad_ret=ret;
        }

        if (bknd_notif_list.size() == 0)
            continue;

        for (auto & elm: bknd_notif_list) {
            if (notif_map.count(elm.first) == 0)
                notif_map[elm.first] = std::vector<nixl_blob_t>();

            notif_map[elm.first].push_back(elm.second);
        }
    }

    if (extra_params && extra_params->backends.size() > 0)
        delete backend_list;

    // If any backend had an error, it was already logged
    return bad_ret;
}

nixl_status_t
nixlAgent::genNotif(const std::string &remote_agent,
                    const nixl_blob_t &msg,
                    const nixl_opt_args_t *extra_params) const {
    NIXL_TRACE_SCOPE(
        trace_span, data->tracer_.get(), "nixl::genNotif", nixl::trace::Kind::Metadata);
    NIXL_TRACE_ATTR(trace_span, "remote_agent", std::string_view{remote_agent});

    backend_list_t backend_list_value;
    backend_list_t *backend_list;
    nixl_status_t ret;

    if (!extra_params || extra_params->backends.empty()) {
        backend_list = &data->notifEngines;
    } else {
        backend_list = &backend_list_value;
        for (auto &elm : extra_params->backends) {
            if (elm->getEngine()->supportsNotif()) {
                backend_list->push_back(elm->getEngine());
            }
        }
    }

    if (backend_list->empty()) {
        NIXL_ERROR_FUNC << "no specified or potential backend supports notifications";
        return NIXL_ERR_BACKEND;
    }

    NIXL_SHARED_LOCK_GUARD(data->lock);

    if (data->name_ == remote_agent) {
        for (const auto &eng : *backend_list) {
            if (eng->supportsLocal()) {
                ret = eng->genNotif(remote_agent, msg);
                if (ret < 0) {
                    NIXL_ERROR_FUNC << "backend '" << eng->getType() << "' returned error status "
                                    << ret << " while sending intra-agent notifications";
                }
                return ret;
            }
        }
        NIXL_ERROR_FUNC << "no specified or potential backend can send intra-agent notifications";
        return NIXL_ERR_NOT_FOUND;
    }
    const auto iter = data->remoteBackends_.find(remote_agent);

    if (iter != data->remoteBackends_.end()) {
        for (const auto &eng : *backend_list) {
            if (iter->second.count(eng->getType()) != 0) {
                ret = eng->genNotif(remote_agent, msg);
                if (ret < 0) {
                    NIXL_ERROR_FUNC << "backend '" << eng->getType() << "' returned error status "
                                    << ret << " while sending notification to agent '"
                                    << remote_agent << "'";
                }
                return ret;
            }
        }
    }

    NIXL_ERROR_FUNC << "no specified or potential backend could send the inter-agent notifications";
    return NIXL_ERR_NOT_FOUND;
}

nixl_status_t
nixlAgentData::getLocalMD(nixl_blob_t &str) {
    nixl_backend_t nixl_backend;
    nixl_status_t ret;

    NIXL_LOCK_GUARD(lock);
    // connMd_ was populated when the backend was created
    const size_t conn_cnt = connMd_.size();

    if (conn_cnt == 0) { // Error, no backend supports remote
        NIXL_ERROR_FUNC << "no backends support remote operations";
        return NIXL_ERR_INVALID_PARAM;
    }

    nixlSerDes sd;
    ret = sd.addStr("Agent", name_);
    // Always returns SUCCESS, serdes class logs errors if necessary
    if (ret != NIXL_SUCCESS) {
        return NIXL_ERR_UNKNOWN;
    }

    ret = sd.addBuf("Conns", &conn_cnt, sizeof(conn_cnt));
    if (ret != NIXL_SUCCESS) {
        return NIXL_ERR_UNKNOWN;
    }

    for (auto &c : connMd_) {
        nixl_backend = c.first;
        ret = sd.addStr("t", nixl_backend);
        if (ret != NIXL_SUCCESS) {
            break;
        }
        ret = sd.addStr("c", c.second);
        if (ret != NIXL_SUCCESS) {
            break;
        }
    }
    if (ret != NIXL_SUCCESS) {
        return NIXL_ERR_UNKNOWN;
    }

    ret = sd.addStr("", "MemSection");
    if (ret != NIXL_SUCCESS) {
        return NIXL_ERR_UNKNOWN;
    }

    ret = localSection_.serialize(&sd);
    if (ret != NIXL_SUCCESS) {
        NIXL_ERROR_FUNC << "serialization failed";
        return ret;
    }

    str = sd.exportStr();
    return NIXL_SUCCESS;
}

nixl_status_t
nixlAgent::getLocalMD(nixl_blob_t &str) const {
    // Single serialization implementation lives in nixlAgentData (the metadata
    // context the manager also uses); this public entry point delegates to it.
    return data->getLocalMD(str);
}

nixl_status_t
nixlAgentData::getLocalPartialMD(const nixl_reg_dlist_t &descs,
                                 nixl_blob_t &str,
                                 const nixl_opt_args_t *extra_params) {
    backend_list_t tmp_list;
    backend_list_t *backend_list;
    nixl_status_t ret;

    NIXL_LOCK_GUARD(lock);

    if (!extra_params || extra_params->backends.size() == 0) {
        if (!descs.isEmpty()) {
            // Non-empty dlist, return backends that support the memory type
            backend_list = &memToBackend[descs.getType()];
            if (backend_list->empty()) {
                NIXL_ERROR_FUNC << "no available backends for mem type '" << descs.getType() << "'";
                return NIXL_ERR_NOT_FOUND;
            }
        } else {
            // Empty dlist, return all backends
            backend_list = &tmp_list;
            for (const auto &elm : backendEngines_) {
                backend_list->push_back(elm.second.get());
            }
        }
    } else {
        backend_list = &tmp_list;
        for (const auto &elm : extra_params->backends) {
            backend_list->push_back(elm->getEngine());
        }
    }

    // First find all relevant engines and their conn info.
    // Best effort, ignore if no conn info (meaning backend doesn't support remote).
    backend_set_t selected_engines;
    std::vector<typename decltype(connMd_)::iterator> found_iters;
    for (const auto &backend : *backend_list) {
        auto it = connMd_.find(backend->getType());
        if (it == connMd_.end()) {
            continue;
        }
        found_iters.push_back(it);
        selected_engines.insert(backend);
    }

    if (selected_engines.size() == 0 && descs.descCount() > 0) {
        NIXL_ERROR_FUNC << "no backends support the requested descriptors";
        return NIXL_ERR_BACKEND;
    }

    nixlSerDes sd;
    ret = sd.addStr("Agent", name_);
    // Always returns SUCCESS, serdes class logs errors if necessary
    if (ret != NIXL_SUCCESS) {
        return NIXL_ERR_UNKNOWN;
    }

    // Only add connection info if requested via extra_params or empty dlist
    size_t conn_cnt = ((extra_params && extra_params->includeConnInfo) || descs.descCount() == 0) ?
        found_iters.size() :
        0;
    ret = sd.addBuf("Conns", &conn_cnt, sizeof(conn_cnt));
    if (ret != NIXL_SUCCESS) {
        return NIXL_ERR_UNKNOWN;
    }

    for (size_t i = 0; i < conn_cnt; i++) {
        ret = sd.addStr("t", found_iters[i]->first);
        if (ret != NIXL_SUCCESS) {
            break;
        }
        ret = sd.addStr("c", found_iters[i]->second);
        if (ret != NIXL_SUCCESS) {
            break;
        }
    }
    if (ret != NIXL_SUCCESS) {
        return NIXL_ERR_UNKNOWN;
    }

    ret = sd.addStr("", "MemSection");
    if (ret != NIXL_SUCCESS) {
        return NIXL_ERR_UNKNOWN;
    }

    const auto filtered_descs = filterZeroLenMemoryDescs(descs);
    ret = localSection_.serializePartial(
        &sd, selected_engines, filtered_descs ? *filtered_descs : descs);
    if (ret != NIXL_SUCCESS) {
        NIXL_ERROR_FUNC << "serialization failed";
        return ret;
    }

    str = sd.exportStr();
    return NIXL_SUCCESS;
}

// Deserializes a metadata blob into the two per-remote maps that make a peer
// addressable: remoteSections_ (its memory descriptors) and remoteBackends_ (its
// connection info, per backend). Until both exist, no transfer to that peer can
// be built.
nixl_status_t
nixlAgentData::loadRemoteMD(const nixl_blob_t &remote_metadata, std::string &out_name) {
    nixlSerDes sd;
    nixl_blob_t conn_info;
    nixl_backend_t nixl_backend;
    nixl_status_t ret;

    NIXL_LOCK_GUARD(lock);
    ret = sd.importStr(remote_metadata);
    if (ret != NIXL_SUCCESS) {
        NIXL_ERROR_FUNC << "failed to deserialize remote metadata";
        return NIXL_ERR_MISMATCH;
    }

    const std::string remote_agent = sd.getStr("Agent");
    if (remote_agent.empty()) {
        NIXL_ERROR_FUNC << "error in deserializing remote agent name";
        return NIXL_ERR_MISMATCH;
    }

    if (remote_agent == name_) {
        NIXL_ERROR_FUNC << "remote agent name same as local agent, "
                           "no need to load metadata";
        return NIXL_ERR_INVALID_PARAM;
    }

    NIXL_DEBUG << "Loading remote metadata for agent: " << remote_agent;

    size_t conn_cnt;
    ret = sd.getBuf("Conns", &conn_cnt, sizeof(conn_cnt));
    if (ret != NIXL_SUCCESS) {
        NIXL_ERROR_FUNC << "error getting connection count: " << ret;
        return NIXL_ERR_MISMATCH;
    }

    int count = 0;
    for (size_t i = 0; i < conn_cnt; ++i) {
        nixl_backend = sd.getStr("t");
        conn_info = sd.getStr("c");

        if (nixl_backend.empty() || conn_info.empty()) {
            NIXL_ERROR_FUNC << "failed to deserialize remote metadata";
            return NIXL_ERR_MISMATCH;
        }

        ret = loadConnInfo(remote_agent, nixl_backend, conn_info);
        if (ret == NIXL_SUCCESS) {
            count++;
        } else if (ret != NIXL_ERR_NOT_SUPPORTED) {
            NIXL_ERROR_FUNC << "error loading connection info for backend '" << nixl_backend
                            << "' with status " << ret;
            return ret;
        }
    }

    if ((count == 0) && (conn_cnt > 0)) {
        NIXL_ERROR_FUNC << "no common backend found";
        return NIXL_ERR_BACKEND;
    }

    if (sd.getStr("") != "MemSection") {
        NIXL_ERROR_FUNC << "failed to deserialize remote metadata";
        return NIXL_ERR_MISMATCH;
    }

    ret = loadRemoteSections(remote_agent, sd);
    if (ret != NIXL_SUCCESS) {
        NIXL_ERROR_FUNC << "error loading remote metadata for agent '" << remote_agent
                        << "' with status " << ret;
        return ret;
    }

    out_name = remote_agent;
    return NIXL_SUCCESS;
}

nixl_status_t
nixlAgent::getLocalPartialMD(const nixl_reg_dlist_t &descs,
                             nixl_blob_t &str,
                             const nixl_opt_args_t *extra_params) const {
    // Single serialization implementation lives in nixlAgentData (the metadata
    // context the manager also uses); this public entry point delegates to it.
    return data->getLocalPartialMD(descs, str, extra_params);
}

nixl_status_t
nixlAgent::loadRemoteMD(const nixl_blob_t &remote_metadata, std::string &agent_name) {
    NIXL_TRACE_SCOPE(
        trace_span, data->tracer_.get(), "nixl::loadRemoteMD", nixl::trace::Kind::Metadata);

    // Single deserialization implementation lives in nixlAgentData (the metadata
    // context the manager also uses); this public entry point delegates to it.
    const nixl_status_t ret = data->loadRemoteMD(remote_metadata, agent_name);
    if (ret == NIXL_SUCCESS) {
        NIXL_TRACE_ATTR(trace_span, "remote_agent", std::string_view{agent_name});
    }
    return ret;
}

// Evicts a peer from both per-remote maps and disconnects the backends that were
// connected to it. Called by the public method and, through the metadata context,
// by backends acting on an inbound invalidation (P2P INVL, etcd watch).
nixl_status_t
nixlAgentData::invalidateRemoteMD(const std::string &remote_agent) {
    // name_ is fixed at construction, so this needs no lock.
    if (remote_agent == name_) {
        NIXL_ERROR_FUNC << "remote agent same as local agent, cannot invalidate local metadata";
        return NIXL_ERR_INVALID_PARAM;
    }

    NIXL_LOCK_GUARD(lock);
    return invalidateRemoteMDLocked(remote_agent);
}

nixl_status_t
nixlAgentData::invalidateRemoteMDLocked(const std::string &remote_agent) {
    nixl_status_t ret = NIXL_SUCCESS;
    const auto sec_it = remoteSections_.find(remote_agent);
    if (sec_it == remoteSections_.end()) {
        NIXL_INFO << __FUNCTION__ << ": remote metadata for agent '" << remote_agent
                  << "' not found.";
        ret = NIXL_ERR_NOT_FOUND;
    } else {
        sec_it->second->invalidate();
        remoteSections_.erase(sec_it);
    }

    const auto rb_it = remoteBackends_.find(remote_agent);
    if (rb_it != remoteBackends_.end()) {
        for (const auto &[backend, conn_info] : rb_it->second) {
            const nixl_status_t status = backendEngines_[backend]->disconnect(remote_agent);
            if (status != NIXL_SUCCESS) {
                NIXL_WARN << "backend '" << backend << "' failed to disconnect from agent '"
                          << remote_agent << "' with status " << status;
                ret = status;
            }
        }

        remoteBackends_.erase(rb_it);
    }
    return ret;
}

// Relocated from the former nixl_listener.cpp (shared cache helpers used by the
// load/invalidate paths).
nixl_status_t
nixlAgentData::loadConnInfo(const std::string &remote_name,
                            const nixl_backend_t &backend,
                            const nixl_blob_t &conn_info) {
    const auto be_it = backendEngines_.find(backend);
    if (be_it == backendEngines_.end()) {
        NIXL_DEBUG << "Agent " << name_ << " does not support a remote backend: " << backend;
        return NIXL_ERR_NOT_SUPPORTED;
    }

    // No need to reload same conn info, error if it changed
    auto r_it = remoteBackends_.find(remote_name);
    if (r_it != remoteBackends_.end()) {
        const auto rb_it = r_it->second.find(backend);
        if (rb_it != r_it->second.end()) {
            if (rb_it->second != conn_info) {
                return NIXL_ERR_NOT_ALLOWED;
            }
            return NIXL_SUCCESS;
        }
    }

    nixlBackendEngine *eng = be_it->second.get();
    if (!eng->supportsRemote()) {
        NIXL_DEBUG << backend << " does not support remote operations";
        return NIXL_ERR_NOT_SUPPORTED;
    }

    const nixl_status_t ret = eng->loadRemoteConnInfo(remote_name, conn_info);
    if (ret != NIXL_SUCCESS) {
        return ret;
    }

    // Only now, so a failed load leaves no empty entry behind for this remote.
    if (r_it == remoteBackends_.end()) {
        r_it = remoteBackends_.try_emplace(remote_name).first;
    }
    r_it->second.emplace(backend, conn_info);
    return NIXL_SUCCESS;
}

nixl_status_t
nixlAgentData::loadRemoteSections(const std::string &remote_name, nixlSerDes &sd) {
    // Reloads merge into the existing section so that partial metadata updates
    // accumulate. The handles weakly bound to the registration stay valid across
    // refreshes; handles retire only when the registration is explicitly
    // invalidated and this entry is erased.
    const auto [it, inserted] =
        remoteSections_.try_emplace(remote_name, std::make_shared<nixlRemoteSection>(remote_name));
    const nixl_status_t ret = it->second->loadRemoteData(&sd, backendEngines_);
    // TODO: can be more graceful, if just the new MD blob was improper
    if (ret != NIXL_SUCCESS) {
        invalidateRemoteMDLocked(remote_name);
        return ret;
    }

    return NIXL_SUCCESS;
}

nixl_status_t
nixlAgent::invalidateRemoteMD(const std::string &remote_agent) {
    return data->invalidateRemoteMD(remote_agent);
}

nixl_status_t
nixlAgent::sendLocalMD(const nixl_opt_args_t *extra_params) const {
    // Metadata exchange is owned by the manager, which routes to P2P when a peer
    // address is given, otherwise to the configured name-addressed backend.
    return data->md_.sendLocalMD(extra_params);
}

nixl_status_t
nixlAgent::sendLocalPartialMD(const nixl_reg_dlist_t &descs,
                              const nixl_opt_args_t *extra_params) const {
    return data->md_.sendLocalPartialMD(descs, extra_params);
}

nixl_status_t
nixlAgent::fetchRemoteMD (const std::string remote_name,
                          const nixl_opt_args_t* extra_params) {
    NIXL_TRACE_SCOPE(
        trace_span, data->tracer_.get(), "nixl::fetchRemoteMD", nixl::trace::Kind::Metadata);
    NIXL_TRACE_ATTR(trace_span, "remote_agent", std::string_view{remote_name});

    return data->md_.fetchRemoteMD(remote_name, extra_params);
}

nixl_status_t
nixlAgent::invalidateLocalMD (const nixl_opt_args_t* extra_params) const {
    return data->md_.invalidateLocalMD(extra_params);
}

nixl_status_t
nixlAgent::checkRemoteMD (const std::string remote_name,
                          const nixl_xfer_dlist_t &descs) const {
    NIXL_LOCK_GUARD(data->lock);
    const auto rem_sec_it = data->remoteSections_.find(remote_name);
    if (data->remoteSections_.end() == rem_sec_it) {
        // This is a checker method, returning not found is not an error to be logged
        return NIXL_ERR_NOT_FOUND;
    }

    if (descs.isEmpty()) {
        return NIXL_SUCCESS;
    }

    const auto filtered_descs = filterZeroLenMemoryDescs(descs);
    const nixl_xfer_dlist_t &eff_descs = filtered_descs ? *filtered_descs : descs;
    if (eff_descs.isEmpty()) {
        return NIXL_SUCCESS;
    }

    nixl_meta_dlist_t dummy(eff_descs.getType());
    // We only add to data->remoteBackends_ if data->backendEngines_[backend] exists
    for (const auto &[backend, conn_info] : data->remoteBackends_[remote_name]) {
        if (rem_sec_it->second->populate(eff_descs, data->backendEngines_[backend].get(), dummy) ==
            NIXL_SUCCESS) {
            return NIXL_SUCCESS;
        }
    }

    // This is a checker method, returning not found is not an error to be logged
    return NIXL_ERR_NOT_FOUND;
}

backend_set_t
nixlAgentData::getBackends(const nixl_opt_args_t *opt_args,
                           const nixlMemSection &section,
                           nixl_mem_t mem_type) {
    if (opt_args && !opt_args->backends.empty()) {
        backend_set_t backends;
        for (const auto &backend : opt_args->backends) {
            backends.insert(backend->getEngine());
        }

        return backends;
    }

    const auto mem_type_backends = section.queryBackends(mem_type);
    return mem_type_backends ? *mem_type_backends : backend_set_t{};
}

nixl_status_t
nixlAgent::prepMemView(const nixl_remote_dlist_t &dlist,
                       nixlMemViewH &mvh,
                       const nixl_opt_args_t *extra_params) const {
    const auto desc_count = static_cast<size_t>(dlist.descCount());
    const auto mem_type = dlist.getType();
    NIXL_TRACE_SCOPE(
        trace_span, data->tracer_.get(), "nixl::prepMemView", nixl::trace::Kind::MemoryR);
    NIXL_TRACE_ATTR(trace_span, "mem_type", static_cast<std::int64_t>(mem_type));
    NIXL_TRACE_ATTR(trace_span, "desc_count", static_cast<std::int64_t>(desc_count));

    nixl_remote_meta_dlist_t remote_meta_dlist{mem_type};
    nixlBackendEngine *engine{nullptr};
    nixl_opt_b_args_t opt_args;
    if (extra_params) {
        opt_args.customParam = extra_params->customParam;
    }

    const std::lock_guard lock_guard(data->lock);
    for (size_t i = 0; i < desc_count; ++i) {
        const auto &desc = dlist[i];
        if (desc.remoteAgent == nixl_null_agent) {
            remote_meta_dlist.addDesc(nixlRemoteMetaDesc(nixl_null_agent));
            continue;
        }

        const auto it = data->remoteSections_.find(desc.remoteAgent);
        if (it == data->remoteSections_.end()) {
            NIXL_ERROR_FUNC << "Metadata for remote agent '" << desc.remoteAgent << "' not found";
            return NIXL_ERR_NOT_FOUND;
        }

        if (engine) {
            // Engine has already been selected, add element to the remote metadata
            const auto status = it->second->addElement(desc, engine, remote_meta_dlist);
            if (status != NIXL_SUCCESS) {
                return status;
            }

            continue;
        }

        // Engine has not been selected yet, try to find a backend that can add an element to the
        // remote metadata
        const auto backends = data->getBackends(extra_params, *it->second, mem_type);
        for (const auto &backend : backends) {
            const auto status = it->second->addElement(desc, backend, remote_meta_dlist);
            if (status == NIXL_SUCCESS) {
                NIXL_DEBUG << "Selected backend: " << backend->getType();
                engine = backend;
                break;
            }
        }

        // If no backend can add an element to the remote metadata, return an error
        if (!engine) {
            break;
        }
    }

    if (!engine) {
        NIXL_ERROR_FUNC
            << "A backend capable of creating a list of remote memory descriptors was not found";
        return NIXL_ERR_NOT_FOUND;
    }

    const auto status = engine->prepMemView(remote_meta_dlist, mvh, &opt_args);
    if (status == NIXL_SUCCESS) {
        data->mvhToEngine.emplace(mvh, *engine);
    }

    return status;
}

nixl_status_t
nixlAgent::prepMemView(const nixl_local_dlist_t &dlist,
                       nixlMemViewH &mvh,
                       const nixl_opt_args_t *extra_params) const {
    const auto mem_type = dlist.getType();
    NIXL_TRACE_SCOPE(
        trace_span, data->tracer_.get(), "nixl::prepMemView", nixl::trace::Kind::MemoryR);
    NIXL_TRACE_ATTR(trace_span, "mem_type", static_cast<std::int64_t>(mem_type));
    NIXL_TRACE_ATTR(trace_span, "desc_count", static_cast<std::int64_t>(dlist.descCount()));

    nixl_meta_dlist_t meta_dlist{mem_type};
    nixlBackendEngine *engine{nullptr};
    nixl_opt_b_args_t opt_args;
    if (extra_params) {
        opt_args.customParam = extra_params->customParam;
    }

    const std::lock_guard lock_guard(data->lock);
    const auto backends = data->getBackends(extra_params, data->localSection_, mem_type);
    for (const auto &backend : backends) {
        const auto status = data->localSection_.populate(dlist, backend, meta_dlist);
        if (status == NIXL_SUCCESS) {
            NIXL_DEBUG << "Selected backend: " << backend->getType();
            engine = backend;
            break;
        }
    }

    if (!engine) {
        NIXL_ERROR_FUNC
            << "A backend capable of creating a list of local memory descriptors was not found";
        return NIXL_ERR_NOT_FOUND;
    }

    const auto status = engine->prepMemView(meta_dlist, mvh, &opt_args);
    if (status == NIXL_SUCCESS) {
        data->mvhToEngine.emplace(mvh, *engine);
    }

    return status;
}

void
nixlAgent::releaseMemView(nixlMemViewH mvh) const {
    NIXL_TRACE_SCOPE(
        trace_span, data->tracer_.get(), "nixl::releaseMemView", nixl::trace::Kind::Generic);

    const std::lock_guard lock_guard(data->lock);
    const auto it = data->mvhToEngine.find(mvh);
    if (it == data->mvhToEngine.end()) {
        NIXL_WARN << "Invalid memory view handle: " << mvh;
        return;
    }

    it->second.releaseMemView(mvh);
    data->mvhToEngine.erase(it);
}
