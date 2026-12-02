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
#include "transfer_bindings.h"
#include "nixl_operations_agent.h"

#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <variant>

namespace nixlPython {
namespace {

    using backend_map_t = std::unordered_map<nixl_backend_t, uintptr_t>;
    using python_op_t = std::variant<nixl::ops::opElement, nixl::ops::op_t>;
    using python_notifs_t = std::map<std::string, std::vector<py::bytes>>;

    struct operationsConfig {
        nixlAgent *agent;
        bool useProgThread;
        backend_map_t backends;
        bool captureTelemetry;
    };

    template<typename Descs>
    uintptr_t
    prepare(const nixlOperationsAgent &agent, const std::string &agent_name, const Descs &descs) {
        nixlOperationsDlistH *handle = nullptr;
        throw_nixl_exception(agent.prepXferDlist(agent_name, descs, handle));
        return reinterpret_cast<uintptr_t>(handle);
    }

    nixl_operations_opt_args_t
    operationArgs(const std::optional<std::string> &notif,
                  const std::optional<std::vector<python_op_t>> &ops,
                  const nixl_blob_t &custom_param,
                  nixl_xfer_track_flags_t track_flags) {
        nixl_operations_opt_args_t args;
        args.customParam = custom_param;
        args.trackFlags = track_flags;
        args.notif = notif;
        if (ops) {
            args.ops.clear();
            args.ops.reserve(ops->size());
            for (const auto &op : *ops) {
                std::visit([&args](const auto &value) { args.ops.emplace_back(value); }, op);
            }
        }
        return args;
    }

} // namespace

void
bindOperations(py::module_ &m) {
    m.attr("NIXL_XFER_TRACK_SUCCESSES") =
        py::int_(static_cast<nixl_xfer_track_flags_t>(NIXL_XFER_TRACK_SUCCESSES));
    m.attr("NIXL_XFER_TRACK_ERRORS") =
        py::int_(static_cast<nixl_xfer_track_flags_t>(NIXL_XFER_TRACK_ERRORS));
    py::class_<nixl_xfer_entry_event_t>(m, "nixlXferEntryEvent")
        .def_readonly("index", &nixl_xfer_entry_event_t::index)
        .def_readonly("status", &nixl_xfer_entry_event_t::status)
        .def_property_readonly(
            "compressed_size", [](const nixl_xfer_entry_event_t &event) -> std::optional<size_t> {
                if (const auto *result = std::get_if<xferEntryEventDataCompression>(&event.data)) {
                    return result->compressedSize;
                }
                return std::nullopt;
            });
    py::class_<nixl::ops::op_xfer_t>(m, "opXfer")
        .def(py::init([](bool skip_desc_merge) {
                 return nixl::ops::op_xfer_t{.skipDescMerge = skip_desc_merge};
             }),
             py::arg("skip_desc_merge") = false);
    py::class_<nixl::ops::compression::op_compress_lossless_t>(m, "opCompressLossless")
        .def(py::init<>());
    py::class_<nixl::ops::compression::op_decompress_lossless_t>(m, "opDecompressLossless")
        .def(py::init<>());
    py::class_<nixl::ops::compression::op_compress_lossy_t>(m, "opCompressLossy").def(py::init<>());
    py::class_<nixl::ops::compression::op_decompress_lossy_t>(m, "opDecompressLossy")
        .def(py::init<>());

    py::class_<nixl::ops::backendSpecificCfg>(m, "backendSpecificCfg")
        .def(py::init([](uintptr_t handle, nixl_b_params_t params) {
                 return nixl::ops::backendSpecificCfg{reinterpret_cast<nixlBackendH *>(handle),
                                                      std::move(params)};
             }),
             py::arg("handle") = 0,
             py::arg("params") = nixl_b_params_t{})
        .def_property(
            "handle",
            [](const nixl::ops::backendSpecificCfg &cfg) {
                return reinterpret_cast<uintptr_t>(cfg.handle);
            },
            [](nixl::ops::backendSpecificCfg &cfg, uintptr_t handle) {
                cfg.handle = reinterpret_cast<nixlBackendH *>(handle);
            })
        .def_readwrite("params", &nixl::ops::backendSpecificCfg::params);

    py::class_<nixl::ops::opElement>(m, "opElement")
        .def(py::init<nixl::ops::op_t, std::optional<nixl::ops::backendSpecificCfg>>(),
             py::arg("op"),
             py::arg("backendCfg") = std::nullopt)
        .def_readwrite("op", &nixl::ops::opElement::op)
        .def_readwrite("backendCfg", &nixl::ops::opElement::backendCfg);

    py::class_<operationsConfig>(m, "nixlOperationsAgentConfig")
        .def(py::init([](nixlAgent &agent,
                         bool use_prog_thread,
                         backend_map_t backends,
                         bool capture_telemetry) {
                 return operationsConfig{
                     &agent, use_prog_thread, std::move(backends), capture_telemetry};
             }),
             py::arg("agent"),
             py::arg("useProgThread") = false,
             py::arg("backends") = backend_map_t{},
             py::arg("captureTelemetry") = false,
             py::keep_alive<1, 2>())
        .def_readonly("agent", &operationsConfig::agent)
        .def_readwrite("useProgThread", &operationsConfig::useProgThread)
        .def_readwrite("backends", &operationsConfig::backends)
        .def_readwrite("captureTelemetry", &operationsConfig::captureTelemetry);

    py::class_<nixlOperationsAgent>(m, "nixlOperationsAgent")
        .def(py::init([](const operationsConfig &config) {
                 nixlOperationsAgentConfig cfg{.agent = config.agent,
                                               .useProgThread = config.useProgThread,
                                               .backends = {},
                                               .captureTelemetry = config.captureTelemetry};
                 for (const auto &[name, handle] : config.backends) {
                     cfg.backends.emplace(name, reinterpret_cast<nixlBackendH *>(handle));
                 }
                 return std::make_unique<nixlOperationsAgent>(cfg);
             }),
             py::arg("config"),
             py::keep_alive<1, 2>(),
             py::call_guard<py::gil_scoped_release>())
        .def(
            "prepXferDlist",
            [](const nixlOperationsAgent &agent,
               const std::string &agent_name,
               const nixl_xfer_dlist_t &descs) { return prepare(agent, agent_name, descs); },
            py::arg("agent_name"),
            py::arg("descs"),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "prepXferDlist",
            [](const nixlOperationsAgent &agent, const nixl_xfer_dlist_t &descs) {
                return prepare(agent, NIXL_INIT_AGENT, descs);
            },
            py::arg("descs"),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "prepXferDlist",
            [](const nixlOperationsAgent &agent,
               const std::string &agent_name,
               nixl_mem_t mem,
               const py::array &descs) {
                const auto strided = to_stride_dlist(mem, descs);
                py::gil_scoped_release release;
                return prepare(agent, agent_name, strided);
            },
            py::arg("agent_name"),
            py::arg("mem_type"),
            py::arg("descs").noconvert())
        .def(
            "makeXferReq",
            [](const nixlOperationsAgent &agent,
               nixl_xfer_op_t op,
               uintptr_t local,
               const py::object &local_indices,
               uintptr_t remote,
               const py::object &remote_indices,
               const std::optional<std::string> &notif,
               const std::optional<std::vector<python_op_t>> &ops,
               const nixl_blob_t &custom_param,
               nixl_xfer_track_flags_t track_flags) {
                nixlOperationsXferReqH *request = nullptr;
                const auto args = operationArgs(notif, ops, custom_param, track_flags);
                std::vector<int> local_backing, remote_backing;
                const auto local_span = indices_to_span(local_indices, local_backing);
                const auto remote_span = indices_to_span(remote_indices, remote_backing);
                py::gil_scoped_release release;
                throw_nixl_exception(
                    agent.makeXferReq(op,
                                      reinterpret_cast<nixlOperationsDlistH *>(local),
                                      local_span,
                                      reinterpret_cast<nixlOperationsDlistH *>(remote),
                                      remote_span,
                                      request,
                                      &args));
                return reinterpret_cast<uintptr_t>(request);
            },
            py::arg("operation"),
            py::arg("local_side"),
            py::arg("local_indices"),
            py::arg("remote_side"),
            py::arg("remote_indices"),
            py::arg("notif_msg") = std::nullopt,
            py::arg("ops") = std::nullopt,
            py::arg("custom_param") = nixl_blob_t{},
            py::arg("track_flags") = 0)
        .def(
            "createXferReq",
            [](const nixlOperationsAgent &agent,
               nixl_xfer_op_t op,
               const nixl_xfer_dlist_t &local,
               const nixl_xfer_dlist_t &remote,
               const std::string &peer,
               const std::optional<std::string> &notif,
               const std::optional<std::vector<python_op_t>> &ops,
               const nixl_blob_t &custom_param,
               nixl_xfer_track_flags_t track_flags) {
                nixlOperationsXferReqH *request = nullptr;
                const auto args = operationArgs(notif, ops, custom_param, track_flags);
                throw_nixl_exception(agent.createXferReq(op, local, remote, peer, request, &args));
                return reinterpret_cast<uintptr_t>(request);
            },
            py::arg("operation"),
            py::arg("local_descs"),
            py::arg("remote_descs"),
            py::arg("remote_agent"),
            py::arg("notif_msg") = std::nullopt,
            py::arg("ops") = std::nullopt,
            py::arg("custom_param") = nixl_blob_t{},
            py::arg("track_flags") = 0,
            py::call_guard<py::gil_scoped_release>())
        .def(
            "postXferReq",
            [](const nixlOperationsAgent &agent,
               uintptr_t request,
               const std::optional<std::string> &notif) {
                const auto status =
                    agent.postXferReq(reinterpret_cast<nixlOperationsXferReqH *>(request), notif);
                throw_nixl_exception(status);
                return status;
            },
            py::arg("reqh"),
            py::arg("notif_msg") = std::nullopt,
            py::call_guard<py::gil_scoped_release>())
        .def(
            "getXferStatus",
            [](const nixlOperationsAgent &agent, uintptr_t request) {
                const auto status =
                    agent.getXferStatus(reinterpret_cast<nixlOperationsXferReqH *>(request));
                throw_nixl_exception(status);
                return status;
            },
            py::call_guard<py::gil_scoped_release>())
        .def(
            "getXferStatus",
            [](const nixlOperationsAgent &agent, uintptr_t request, py::list events_out) {
                nixl_xfer_entry_events_t events;
                nixl_status_t status;
                {
                    py::gil_scoped_release release;
                    status = agent.getXferStatus(
                        reinterpret_cast<nixlOperationsXferReqH *>(request), events);
                }
                for (auto &event : events) {
                    events_out.append(py::cast(std::move(event)));
                }
                throw_nixl_exception(status);
                return status;
            },
            py::arg("reqh"),
            py::arg("events_out").noconvert())
        .def(
            "getXferTelemetry",
            [](const nixlOperationsAgent &agent,
               uintptr_t request) -> std::optional<nixl_xfer_telem_t> {
                nixl_xfer_telem_t telemetry{};
                const auto status = agent.getXferTelemetry(
                    reinterpret_cast<nixlOperationsXferReqH *>(request), telemetry);
                throw_nixl_exception(status);
                if (status == NIXL_SUCCESS) {
                    return telemetry;
                }
                return std::nullopt;
            },
            py::call_guard<py::gil_scoped_release>())
        .def(
            "releaseXferReq",
            [](const nixlOperationsAgent &agent, uintptr_t request) {
                const auto status =
                    agent.releaseXferReq(reinterpret_cast<nixlOperationsXferReqH *>(request));
                throw_nixl_exception(status);
                return status;
            },
            py::call_guard<py::gil_scoped_release>())
        .def(
            "releasedDlistH",
            [](const nixlOperationsAgent &agent, uintptr_t list) {
                const auto status =
                    agent.releasedDlistH(reinterpret_cast<nixlOperationsDlistH *>(list));
                throw_nixl_exception(status);
                return status;
            },
            py::call_guard<py::gil_scoped_release>())
        .def(
            "getNotifs",
            [](nixlOperationsAgent &agent,
               python_notifs_t &notifications,
               const std::vector<uintptr_t> &backends) {
                nixl_notifs_t fresh;
                const auto args = make_opt_args(backends);
                {
                    py::gil_scoped_release release;
                    throw_nixl_exception(agent.getNotifs(fresh, &args));
                }
                for (const auto &[peer, messages] : fresh) {
                    for (const auto &message : messages) {
                        notifications[peer].emplace_back(message);
                    }
                }
                return notifications;
            },
            py::arg("notif_map"),
            py::arg("backends") = std::vector<uintptr_t>{});
}

} // namespace nixlPython
