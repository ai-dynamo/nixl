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
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/operators.h>
#include <pybind11/numpy.h>
#include <pybind11/chrono.h>

#include <chrono>
#include <tuple>
#include <iostream>
#include <optional>
#include <span>
#include <vector>

#include "nixl.h"
#include "nixl_monitor_impl.h"
#include "gpu/device_types.cuh"
#include "monitors.h"
#include "serdes/serdes.h"

namespace py = pybind11;

typedef std::map<std::string, std::vector<py::bytes>> nixl_py_notifs_t;

/**
 * Wrapper to hold nixl_xfer_entry_events_t for reuse across getXferStatus polling loops.
 * Create once, pass to getXferStatus each poll to avoid per-call allocation.
 */
class nixlXferEntryEvents {
public:
    nixl_xfer_entry_events_t &
    events() {
        return data_;
    }

    const nixl_xfer_entry_events_t &
    events() const {
        return data_;
    }

    size_t
    size() const {
        return data_.size();
    }

    const nixl_xfer_entry_event_t &
    get(size_t i) const {
        if (i >= data_.size()) throw std::out_of_range("index out of range");
        return data_[i];
    }

private:
    nixl_xfer_entry_events_t data_;
};

class nixlNotPostedError : public std::runtime_error {
public:
    nixlNotPostedError(const char *what) : runtime_error(what) {}
};

class nixlInvalidParamError : public std::runtime_error {
public:
    nixlInvalidParamError(const char *what) : runtime_error(what) {}
};

class nixlBackendError : public std::runtime_error {
public:
    nixlBackendError(const char *what) : runtime_error(what) {}
};

class nixlNotFoundError : public std::runtime_error {
public:
    nixlNotFoundError(const char *what) : runtime_error(what) {}
};

class nixlMismatchError : public std::runtime_error {
public:
    nixlMismatchError(const char *what) : runtime_error(what) {}
};

class nixlNotAllowedError : public std::runtime_error {
public:
    nixlNotAllowedError(const char *what) : runtime_error(what) {}
};

class nixlRepostActiveError : public std::runtime_error {
public:
    nixlRepostActiveError(const char *what) : runtime_error(what) {}
};

class nixlUnknownError : public std::runtime_error {
public:
    nixlUnknownError(const char *what) : runtime_error(what) {}
};

class nixlNotSupportedError : public std::runtime_error {
public:
    nixlNotSupportedError(const char *what) : runtime_error(what) {}
};

class nixlRemoteDisconnectError : public std::runtime_error {
public:
    nixlRemoteDisconnectError(const char *what) : runtime_error(what) {}
};

class nixlCancelledError : public std::runtime_error {
public:
    nixlCancelledError(const char *what) : runtime_error(what) {}
};

class nixlNoTelemetryError : public std::runtime_error {
public:
    nixlNoTelemetryError(const char *what) : runtime_error(what) {}
};

void
throw_nixl_exception(const nixl_status_t &status) {
    switch (status) {
    case NIXL_IN_PROG:
    case NIXL_IN_PROG_WITH_ERR:
        return; // not an error (in progress)
    case NIXL_SUCCESS:
        return; // not an error
    case NIXL_ERR_NOT_POSTED:
        throw nixlNotPostedError(nixlEnumStrings::statusStr(status).c_str());
        break;
    case NIXL_ERR_INVALID_PARAM:
        throw nixlInvalidParamError(nixlEnumStrings::statusStr(status).c_str());
        break;
    case NIXL_ERR_BACKEND:
        throw nixlBackendError(nixlEnumStrings::statusStr(status).c_str());
        break;
    case NIXL_ERR_NOT_FOUND:
        throw nixlNotFoundError(nixlEnumStrings::statusStr(status).c_str());
        break;
    case NIXL_ERR_MISMATCH:
        throw nixlMismatchError(nixlEnumStrings::statusStr(status).c_str());
        break;
    case NIXL_ERR_NOT_ALLOWED:
        throw nixlNotAllowedError(nixlEnumStrings::statusStr(status).c_str());
        break;
    case NIXL_ERR_REPOST_ACTIVE:
        throw nixlRepostActiveError(nixlEnumStrings::statusStr(status).c_str());
        break;
    case NIXL_ERR_UNKNOWN:
        throw nixlUnknownError(nixlEnumStrings::statusStr(status).c_str());
        break;
    case NIXL_ERR_NOT_SUPPORTED:
        throw nixlNotSupportedError(nixlEnumStrings::statusStr(status).c_str());
        break;
    case NIXL_ERR_REMOTE_DISCONNECT:
        throw nixlRemoteDisconnectError(nixlEnumStrings::statusStr(status).c_str());
        break;
    case NIXL_ERR_CANCELED:
        throw nixlCancelledError(nixlEnumStrings::statusStr(status).c_str());
        break;
    case NIXL_ERR_NO_TELEMETRY:
        throw nixlNoTelemetryError(nixlEnumStrings::statusStr(status).c_str());
        break;
    default:
        throw std::runtime_error("BAD_STATUS");
    }
}

namespace {

// Wait without the GIL. When a signal interrupts poll, run the Python signal handlers,
// which may raise, and otherwise resume waiting until the original deadline.
std::vector<nixl::python::Notification>
waitForNotifications(nixl::python::NotificationInbox &inbox, int timeout_ms) {
    using Inbox = nixl::python::NotificationInbox;
    if (timeout_ms < -1) {
        throw std::invalid_argument("timeout_ms must be nonnegative or -1");
    }
    const Inbox::Deadline deadline = timeout_ms < 0 ?
        Inbox::Deadline() :
        Inbox::Deadline(Inbox::Clock::now() + std::chrono::milliseconds(timeout_ms));
    for (;;) {
        std::optional<std::vector<nixl::python::Notification>> batch;
        {
            const py::gil_scoped_release release;
            batch = inbox.waitAny(deadline);
        }
        if (batch) {
            return std::move(*batch);
        }
        if (PyErr_CheckSignals() != 0) {
            throw py::error_already_set();
        }
    }
}

// Builds a compressed (strided) descriptor list from an Nx5 numpy array, where each row is a run
// of `count` blocks of `len` bytes with consecutive block starts spaced `stride` bytes apart:
// (addr, len, dev_id, stride, count). A dense run has stride == len.
nixl_stride_dlist_t
to_stride_dlist(nixl_mem_t mem, const py::array &descs) {
    static_assert(sizeof(nixlStrideDesc) == 5 * sizeof(uint64_t), "nixlStrideDesc size mismatch");

    if (descs.ndim() != 2 || descs.shape(1) != 5) {
        throw std::invalid_argument("descs must be a Nx5 numpy array");
    }
    if (!py::dtype::of<uint64_t>().equal(descs.dtype()) &&
        !py::dtype::of<int64_t>().equal(descs.dtype())) {
        throw std::invalid_argument("descs must be a Nx5 numpy array of uint64 or int64");
    }
    if (!(descs.flags() & py::array::c_style)) {
        throw std::invalid_argument("descs must be a C-contiguous numpy array");
    }

    size_t n = descs.shape(0);
    nixl_stride_dlist_t new_list(mem, n);
    if (n > 0) {
        // The Nx5 array matches the nixlStrideDesc layout so we can simply memcpy
        std::memcpy(&new_list[0], descs.data(), descs.size() * sizeof(uint64_t));
    }

    return new_list;
}

// Resolves a Python index into a descriptor list. Negative indices count from the end, and an
// index outside the list raises IndexError, which is also what stops Python's iteration over it.
template<typename dlistT>
size_t
checkedIndex(const dlistT &list, py::ssize_t i) {
    const py::ssize_t n = list.descCount();
    if (i < 0) {
        i += n;
    }
    if (i < 0 || i >= n) {
        throw py::index_error("descriptor list index out of range");
    }
    return static_cast<size_t>(i);
}

nixl_opt_args_t
make_opt_args(const std::vector<uintptr_t> &backends) {
    nixl_opt_args_t extra_params;
    for (uintptr_t backend : backends) {
        extra_params.backends.push_back(reinterpret_cast<nixlBackendH *>(backend));
    }
    return extra_params;
}

template<typename DlistT>
uintptr_t
prep_xfer_dlist(const nixlAgent &agent,
                const std::string &agent_name,
                const DlistT &descs,
                const std::vector<uintptr_t> &backends) {
    const nixl_opt_args_t extra_params = make_opt_args(backends);
    nixlDlistH *handle = nullptr;
    throw_nixl_exception(agent.prepXferDlist(agent_name, descs, handle, &extra_params));
    return reinterpret_cast<uintptr_t>(handle);
}

template<typename DlistT>
uintptr_t
prep_mem_view(const nixlAgent &agent, const DlistT &dlist, const std::vector<uintptr_t> &backends) {
    const nixl_opt_args_t extra_params = make_opt_args(backends);
    nixlMemViewH mvh;
    throw_nixl_exception(agent.prepMemView(dlist, mvh, &extra_params));
    return reinterpret_cast<uintptr_t>(mvh);
}

using nixl_py_completions_t = std::vector<std::pair<uintptr_t, nixl_status_t>>;

nixl_py_completions_t
wait_completions(nixlCompletionMonitor &monitor, int timeout_ms, bool any) {
    using Impl = nixlCompletionMonitor::impl;
    using std::chrono::milliseconds;
    const auto timeout = timeout_ms < 0 ? milliseconds::max() : milliseconds(timeout_ms);
    const auto deadline = Impl::makeDeadline(timeout);
    auto *const impl = Impl::get(&monitor);
    std::vector<nixlXferCompletion> completions;
    for (;;) {
        const auto status = impl->waitUntil(completions, deadline, any);
        if (status != NIXL_ERR_CANCELED) {
            throw_nixl_exception(status);
            break;
        }
        const py::gil_scoped_acquire acquire;
        if (PyErr_CheckSignals() != 0) {
            throw py::error_already_set();
        }
    }

    nixl_py_completions_t result;
    result.reserve(completions.size());
    for (const auto &completion : completions) {
        result.emplace_back(reinterpret_cast<uintptr_t>(completion.req), completion.status);
    }
    return result;
}
} // namespace

PYBIND11_MODULE(_bindings, m) {

    using nixl::python::NotificationMonitor;

    // TODO: each nixl class and/or function can be documented in place
    m.doc() = "pybind11 NIXL plugin: Implements NIXL descriptors and lists, as well as bindings of "
              "NIXL CPP APIs";

    m.attr("NIXL_INIT_AGENT") = NIXL_INIT_AGENT;

    m.attr("DEFAULT_COMM_PORT") = default_comm_port;

    py::class_<NotificationMonitor>(
        m, "_NotificationMonitor", "Wait on notifications routed by an agent's byte prefixes.")
        .def(py::init<>())
        .def("fd",
             &NotificationMonitor::fd,
             "Borrow the eventfd for poll or an event loop. When it becomes readable, "
             "drain the monitor with wait_any(timeout_ms=0) instead of reading it. "
             "Raises RuntimeError after close().")
        .def("fileno", &NotificationMonitor::fd, "Same as fd(), for select and asyncio.")
        .def("close",
             &NotificationMonitor::close,
             py::call_guard<py::gil_scoped_release>(),
             "Remove all subscriptions, discard queued notifications, wake a waiter with "
             "RuntimeError, and release the eventfd. Closing twice is allowed.")
        .def(
            "wait_any",
            [](const NotificationMonitor &monitor, int timeout_ms) {
                const auto inbox = monitor.inbox();
                py::list notifications;
                for (const auto &event : waitForNotifications(*inbox, timeout_ms)) {
                    notifications.append(
                        py::make_tuple(event.local, event.remote, py::bytes(event.message)));
                }
                return notifications;
            },
            py::arg("timeout_ms") = -1,
            "Return all queued (local_agent, remote_agent, message) tuples. Waits until at "
            "least one notification is queued. timeout_ms=0 drains without blocking, -1 "
            "waits indefinitely, and a timeout returns an empty list. Raises RuntimeError "
            "when the monitor is closed. Use one consumer per monitor.");

    // Whether NIXL was built against a UCX with the GPU device API, which the
    // prepMemView/releaseMemView path requires. Mirrors the meson
    // HAVE_UCX_GPU_DEVICE_API gate so callers (and tests) can probe support.
#ifdef HAVE_UCX_GPU_DEVICE_API
    m.attr("HAVE_UCX_GPU_DEVICE_API") = true;
#else
    m.attr("HAVE_UCX_GPU_DEVICE_API") = false;
#endif

    py::enum_<nixl_gpu_level_t>(m, "nixl_gpu_level_t")
        .value("THREAD", nixl_gpu_level_t::THREAD)
        .value("WARP", nixl_gpu_level_t::WARP)
        .value("BLOCK", nixl_gpu_level_t::BLOCK)
        .value("GRID", nixl_gpu_level_t::GRID);
    m.attr("NIXL_GPU_DEFER") = nixl_gpu_flags::defer;
    m.attr("NIXL_GPU_REQUEST_BYTES") = sizeof(nixlGpuXferStatusH);

    // cast types
    py::enum_<nixl_thread_sync_t>(m, "nixl_thread_sync_t")
        .value("NIXL_THREAD_SYNC_NONE", nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE)
        .value("NIXL_THREAD_SYNC_STRICT", nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT)
        .value("NIXL_THREAD_SYNC_RW", nixl_thread_sync_t::NIXL_THREAD_SYNC_RW)
        .value("NIXL_THREAD_SYNC_DEFAULT", nixl_thread_sync_t::NIXL_THREAD_SYNC_DEFAULT)
        .export_values();

    py::enum_<nixl_mem_t>(m, "nixl_mem_t")
        .value("DRAM_SEG", DRAM_SEG)
        .value("VRAM_SEG", VRAM_SEG)
        .value("BLK_SEG", BLK_SEG)
        .value("OBJ_SEG", OBJ_SEG)
        .value("FILE_SEG", FILE_SEG)
        .export_values();

    py::enum_<nixl_xfer_op_t>(m, "nixl_xfer_op_t")
        .value("NIXL_READ", NIXL_READ)
        .value("NIXL_WRITE", NIXL_WRITE)
        .export_values();

    py::enum_<nixl_cost_t>(m, "nixl_cost_t")
        .value("NIXL_COST_ANALYTICAL_BACKEND", nixl_cost_t::ANALYTICAL_BACKEND)
        .export_values();

    py::enum_<nixl_status_t>(m, "nixl_status_t")
        .value("NIXL_IN_PROG", NIXL_IN_PROG)
        .value("NIXL_SUCCESS", NIXL_SUCCESS)
        .value("NIXL_ERR_NOT_POSTED", NIXL_ERR_NOT_POSTED)
        .value("NIXL_ERR_INVALID_PARAM", NIXL_ERR_INVALID_PARAM)
        .value("NIXL_ERR_BACKEND", NIXL_ERR_BACKEND)
        .value("NIXL_ERR_NOT_FOUND", NIXL_ERR_NOT_FOUND)
        .value("NIXL_ERR_MISMATCH", NIXL_ERR_MISMATCH)
        .value("NIXL_ERR_NOT_ALLOWED", NIXL_ERR_NOT_ALLOWED)
        .value("NIXL_ERR_REPOST_ACTIVE", NIXL_ERR_REPOST_ACTIVE)
        .value("NIXL_ERR_UNKNOWN", NIXL_ERR_UNKNOWN)
        .value("NIXL_ERR_NOT_SUPPORTED", NIXL_ERR_NOT_SUPPORTED)
        .value("NIXL_ERR_REMOTE_DISCONNECT", NIXL_ERR_REMOTE_DISCONNECT)
        .value("NIXL_ERR_CANCELED", NIXL_ERR_CANCELED)
        .value("NIXL_ERR_NO_TELEMETRY", NIXL_ERR_NO_TELEMETRY)
        .value("NIXL_IN_PROG_WITH_ERR", NIXL_IN_PROG_WITH_ERR)
        .export_values();

    m.attr("NIXL_XFER_TRACK_ERRORS") = py::int_(static_cast<uint32_t>(NIXL_XFER_TRACK_ERRORS));
    m.attr("NIXL_XFER_TRACK_SUCCESSES") =
        py::int_(static_cast<uint32_t>(NIXL_XFER_TRACK_SUCCESSES));

    py::class_<nixl_xfer_telem_t>(m, "nixlXferTelemetry")
        .def(py::init<>())
        .def_property_readonly("startTime",
                               [](const nixl_xfer_telem_t &t) {
                                   return std::chrono::duration_cast<chrono_period_us_t>(
                                              t.startTime.time_since_epoch())
                                       .count();
                               })
        .def_property_readonly("postDuration",
                               [](const nixl_xfer_telem_t &t) { return t.postDuration.count(); })
        .def_property_readonly("xferDuration",
                               [](const nixl_xfer_telem_t &t) { return t.xferDuration.count(); })
        .def_readonly("totalBytes", &nixl_xfer_telem_t::totalBytes)
        .def_readonly("descCount", &nixl_xfer_telem_t::descCount);

    py::class_<nixl_xfer_trace_info_t>(m, "nixlXferTraceInfo")
        .def(py::init<>())
        .def_readonly("requestId", &nixl_xfer_trace_info_t::requestId)
        .def_readonly("execution", &nixl_xfer_trace_info_t::execution)
        .def_readonly("traceparent", &nixl_xfer_trace_info_t::traceparent);

    py::class_<nixlXferEntryEvents>(
        m,
        "nixlXferEntryEvents",
        "Reusable container for per-entry transfer events. "
        "Create once, pass to getXferStatus each poll to avoid allocation.")
        .def(py::init<>())
        .def("__len__", &nixlXferEntryEvents::size)
        .def("__getitem__",
             [](const nixlXferEntryEvents &v, size_t i) {
                 if (i >= v.size()) throw py::index_error("index out of range");
                 const auto &e = v.get(i);
                 return py::make_tuple(e.index, static_cast<int>(e.status));
             })
        .def(
            "__iter__",
            [](const nixlXferEntryEvents &v) -> py::iterator {
                py::list result;
                for (const auto &e : v.events())
                    result.append(py::make_tuple(e.index, static_cast<int>(e.status)));
                return py::iter(result);
            })
        .def(
            "to_list",
            [](const nixlXferEntryEvents &v) {
                py::list result;
                for (const auto &e : v.events())
                    result.append(py::make_tuple(e.index, static_cast<int>(e.status)));
                return result;
            },
            "Convert to a Python list of (index, status) tuples");

    py::register_exception<nixlNotPostedError>(m, "nixlNotPostedError");
    py::register_exception<nixlInvalidParamError>(m, "nixlInvalidParamError");
    py::register_exception<nixlBackendError>(m, "nixlBackendError");
    py::register_exception<nixlNotFoundError>(m, "nixlNotFoundError");
    py::register_exception<nixlMismatchError>(m, "nixlMismatchError");
    py::register_exception<nixlNotAllowedError>(m, "nixlNotAllowedError");
    py::register_exception<nixlRepostActiveError>(m, "nixlRepostActiveError");
    py::register_exception<nixlUnknownError>(m, "nixlUnknownError");
    py::register_exception<nixlNotSupportedError>(m, "nixlNotSupportedError");
    py::register_exception<nixlRemoteDisconnectError>(m, "nixlRemoteDisconnectError");
    py::register_exception<nixlCancelledError>(m, "nixlCancelledError");
    py::register_exception<nixlNoTelemetryError>(m, "nixlNoTelemetryError");

    py::class_<nixl_xfer_dlist_t>(m, "nixlXferDList")
        .def(py::init<nixl_mem_t, int>(), py::arg("type"), py::arg("init_size") = 0)
        .def(py::init([](nixl_mem_t mem, py::array descs) {
                 static_assert(sizeof(nixlBasicDesc) == 3 * sizeof(uint64_t),
                               "nixlBasicDesc size mismatch");
                 // Check array shape and dtype
                 if (descs.ndim() != 2 || descs.shape(1) != 3)
                     throw std::invalid_argument("descs must be a Nx3 numpy array");
                 if (!py::dtype::of<uint64_t>().equal(descs.dtype()) &&
                     !py::dtype::of<int64_t>().equal(descs.dtype()))
                     throw std::invalid_argument(
                         "descs must be a Nx3 numpy array of uint64 or int64");
                 if (!(descs.flags() & py::array::c_style)) {
                     throw std::invalid_argument("descs must be a C-contiguous numpy array");
                 }
                 size_t n = descs.shape(0);
                 nixl_xfer_dlist_t new_list(mem, n);
                 // We assume that the Nx3 array matches the nixlBasicDesc layout so we can simply
                 // memcpy
                 if (n > 0) {
                     std::memcpy(&new_list[0], descs.data(), descs.size() * sizeof(uint64_t));
                 }

                 return new_list;
             }),
             py::arg("type"),
             py::arg("descs").noconvert())
        .def(py::init([](nixl_mem_t mem, py::list descs) {
                 nixl_xfer_dlist_t new_list(mem, descs.size());
                 for (size_t i = 0; i < descs.size(); i++) {
                     if (!py::isinstance<py::tuple>(descs[i])) {
                         throw py::type_error(
                             "Each descriptor must be a tuple when provided as a list");
                     }
                     auto desc = py::reinterpret_borrow<py::tuple>(descs[i]);
                     if (desc.size() != 3) {
                         throw py::value_error(
                             "Each descriptor tuple must have exactly 3 elements");
                     }
                     new_list[i] = nixlBasicDesc(desc[0].cast<uintptr_t>(),
                                                 desc[1].cast<size_t>(),
                                                 desc[2].cast<uint64_t>());
                 }

                 return new_list;
             }),
             py::arg("type"),
             py::arg("descs").noconvert())
        .def("getType", &nixl_xfer_dlist_t::getType)
        .def("descCount", &nixl_xfer_dlist_t::descCount)
        .def("isEmpty", &nixl_xfer_dlist_t::isEmpty)
        .def(py::self == py::self)
        .def("__getitem__",
             [](nixl_xfer_dlist_t &list, py::ssize_t i) -> py::tuple {
                 nixlBasicDesc &desc = list[checkedIndex(list, i)];
                 return py::make_tuple(desc.addr, desc.len, desc.devId);
             })
        .def("__setitem__",
             [](nixl_xfer_dlist_t &list, py::ssize_t i, const py::tuple &desc) {
                 const size_t idx = checkedIndex(list, i);
                 list[idx] = nixlBasicDesc(
                     desc[0].cast<uintptr_t>(), desc[1].cast<size_t>(), desc[2].cast<uint64_t>());
             })
        .def("addDesc",
             [](nixl_xfer_dlist_t &list, const py::tuple &desc) {
                 list.addDesc(nixlBasicDesc(
                     desc[0].cast<uintptr_t>(), desc[1].cast<size_t>(), desc[2].cast<uint64_t>()));
             })
        .def("append",
             [](nixl_xfer_dlist_t &list, const py::tuple &desc) {
                 list.addDesc(nixlBasicDesc(
                     desc[0].cast<uintptr_t>(), desc[1].cast<size_t>(), desc[2].cast<uint64_t>()));
             })
        .def("index",
             [](nixl_xfer_dlist_t &list, const py::tuple &desc) {
                 int ret = (nixl_status_t)list.getIndex(nixlBasicDesc(
                     desc[0].cast<uintptr_t>(), desc[1].cast<size_t>(), desc[2].cast<uint64_t>()));
                 if (ret < 0) {
                     throw_nixl_exception((nixl_status_t)ret);
                 }
                 return (int)ret;
             })
        .def("remDesc", &nixl_xfer_dlist_t::remDesc)
        .def("clear", &nixl_xfer_dlist_t::clear)
        .def("print", &nixl_xfer_dlist_t::print)
        .def(py::pickle(
            [](const nixl_xfer_dlist_t &self) { // __getstate__
                nixlSerDes serdes;
                self.serialize(&serdes);
                return py::bytes(serdes.exportStr());
            },
            [](py::bytes serdes_str) { // __setstate__
                nixlSerDes serdes;
                serdes.importStr(std::string(serdes_str));
                nixl_xfer_dlist_t newObj = nixl_xfer_dlist_t(&serdes);
                return newObj;
            }));

    py::class_<nixl_remote_dlist_t>(m, "nixlRemoteDList")
        .def(py::init<nixl_mem_t, int>(), py::arg("type"), py::arg("init_size") = 0)
        .def(py::init([](nixl_mem_t mem, py::list descs) {
                 nixl_remote_dlist_t new_list(mem, descs.size());
                 for (size_t i = 0; i < descs.size(); i++) {
                     if (!py::isinstance<py::tuple>(descs[i])) {
                         throw py::type_error(
                             "Each descriptor must be a tuple when provided as a list");
                     }
                     auto desc = py::reinterpret_borrow<py::tuple>(descs[i]);
                     if (desc.size() != 4) {
                         throw py::value_error(
                             "Each descriptor must be (addr, len, dev_id, agent_name)");
                     }
                     new_list[i] = nixlRemoteDesc(desc[0].cast<uintptr_t>(),
                                                  desc[1].cast<size_t>(),
                                                  desc[2].cast<uint64_t>(),
                                                  desc[3].cast<std::string>());
                 }

                 return new_list;
             }),
             py::arg("type"),
             py::arg("descs").noconvert())
        .def("getType", &nixl_remote_dlist_t::getType)
        .def("descCount", &nixl_remote_dlist_t::descCount)
        .def("isEmpty", &nixl_remote_dlist_t::isEmpty)
        .def(py::self == py::self)
        .def("__getitem__",
             [](nixl_remote_dlist_t &list, py::ssize_t i) -> py::tuple {
                 nixlRemoteDesc &desc = list[checkedIndex(list, i)];
                 return py::make_tuple(desc.addr, desc.len, desc.devId, desc.remoteAgent);
             })
        .def("__setitem__",
             [](nixl_remote_dlist_t &list, py::ssize_t i, const py::tuple &desc) {
                 const size_t idx = checkedIndex(list, i);
                 list[idx] = nixlRemoteDesc(desc[0].cast<uintptr_t>(),
                                            desc[1].cast<size_t>(),
                                            desc[2].cast<uint64_t>(),
                                            desc[3].cast<std::string>());
             })
        .def("addDesc",
             [](nixl_remote_dlist_t &list, const py::tuple &desc) {
                 list.addDesc(nixlRemoteDesc(desc[0].cast<uintptr_t>(),
                                             desc[1].cast<size_t>(),
                                             desc[2].cast<uint64_t>(),
                                             desc[3].cast<std::string>()));
             })
        .def("append",
             [](nixl_remote_dlist_t &list, const py::tuple &desc) {
                 list.addDesc(nixlRemoteDesc(desc[0].cast<uintptr_t>(),
                                             desc[1].cast<size_t>(),
                                             desc[2].cast<uint64_t>(),
                                             desc[3].cast<std::string>()));
             })
        .def("remDesc", &nixl_remote_dlist_t::remDesc)
        .def("clear", &nixl_remote_dlist_t::clear)
        .def("print", &nixl_remote_dlist_t::print);

    py::class_<nixl_reg_dlist_t>(m, "nixlRegDList")
        .def(py::init<nixl_mem_t, int>(), py::arg("type"), py::arg("init_size") = 0)
        .def(py::init([](nixl_mem_t mem, py::array descs) {
            if (descs.ndim() != 2 || descs.shape(1) != 3)
                throw std::invalid_argument("descs must be a Nx3 numpy array");
            if (!py::dtype::of<uint64_t>().equal(descs.dtype()) &&
                !py::dtype::of<int64_t>().equal(descs.dtype()))
                throw std::invalid_argument("descs must be a Nx3 numpy array of uint64 or int64");
            if (!(descs.flags() & py::array::c_style)) {
                throw std::invalid_argument("descs must be a C-contiguous numpy array");
            }
            size_t n = descs.shape(0);
            nixl_reg_dlist_t new_list(mem, n);
            if (py::dtype::of<uint64_t>().equal(descs.dtype())) {
                auto buffer = descs.unchecked<uint64_t, 2>();
                for (size_t i = 0; i < n; i++) {
                    new_list[i] = nixlBlobDesc(buffer(i, 0), buffer(i, 1), buffer(i, 2), "");
                }
            } else {
                auto buffer = descs.unchecked<int64_t, 2>();
                for (size_t i = 0; i < n; i++) {
                    new_list[i] = nixlBlobDesc(buffer(i, 0), buffer(i, 1), buffer(i, 2), "");
                }
            }

            return new_list;
        }))
        .def(py::init([](nixl_mem_t mem, py::list descs) {
                 nixl_reg_dlist_t new_list(mem, descs.size());
                 for (size_t i = 0; i < descs.size(); i++) {
                     if (!py::isinstance<py::tuple>(descs[i])) {
                         throw py::type_error(
                             "Each descriptor must be a tuple when provided as a list");
                     }
                     auto desc = descs[i].cast<py::tuple>();
                     if (desc.size() != 4) {
                         throw py::value_error(
                             "Each descriptor tuple must have exactly 4 elements");
                     }
                     new_list[i] = nixlBlobDesc(desc[0].cast<uintptr_t>(),
                                                desc[1].cast<size_t>(),
                                                desc[2].cast<uint64_t>(),
                                                desc[3].cast<std::string>());
                 }

                 return new_list;
             }),
             py::arg("type"),
             py::arg("descs"))
        .def("getType", &nixl_reg_dlist_t::getType)
        .def("descCount", &nixl_reg_dlist_t::descCount)
        .def("isEmpty", &nixl_reg_dlist_t::isEmpty)
        .def(py::self == py::self)
        .def("__getitem__",
             [](nixl_reg_dlist_t &list, py::ssize_t i) -> py::tuple {
                 nixlBlobDesc desc = list[checkedIndex(list, i)];
                 return py::make_tuple(desc.addr, desc.len, desc.devId, py::bytes(desc.metaInfo));
             })
        .def("__setitem__",
             [](nixl_reg_dlist_t &list, py::ssize_t i, const py::tuple &desc) {
                 const size_t idx = checkedIndex(list, i);
                 list[idx] = nixlBlobDesc(desc[0].cast<uintptr_t>(),
                                          desc[1].cast<size_t>(),
                                          desc[2].cast<uint64_t>(),
                                          desc[3].cast<std::string>());
             })
        .def("addDesc",
             [](nixl_reg_dlist_t &list, const py::tuple &desc) {
                 list.addDesc(nixlBlobDesc(desc[0].cast<uintptr_t>(),
                                           desc[1].cast<size_t>(),
                                           desc[2].cast<uint64_t>(),
                                           desc[3].cast<std::string>()));
             })
        .def("append",
             [](nixl_reg_dlist_t &list, const py::tuple &desc) {
                 list.addDesc(nixlBlobDesc(desc[0].cast<uintptr_t>(),
                                           desc[1].cast<size_t>(),
                                           desc[2].cast<uint64_t>(),
                                           desc[3].cast<std::string>()));
             })
        .def("index",
             [](nixl_reg_dlist_t &list, const py::tuple &desc) {
                 int ret = list.getIndex(nixlBlobDesc(desc[0].cast<uintptr_t>(),
                                                      desc[1].cast<size_t>(),
                                                      desc[2].cast<uint64_t>(),
                                                      desc[3].cast<std::string>()));
                 if (ret < 0) {
                     throw_nixl_exception((nixl_status_t)ret);
                 }
                 return ret;
             })
        .def("trim", &nixl_reg_dlist_t::trim)
        .def("remDesc", &nixl_reg_dlist_t::remDesc)
        .def("clear", &nixl_reg_dlist_t::clear)
        .def("print", &nixl_reg_dlist_t::print)
        .def(py::pickle(
            [](const nixl_reg_dlist_t &self) { // __getstate__
                nixlSerDes serdes;
                self.serialize(&serdes);
                return py::bytes(serdes.exportStr());
            },
            [](py::bytes serdes_str) { // __setstate__
                nixlSerDes serdes;
                serdes.importStr(std::string(serdes_str));
                nixl_reg_dlist_t newObj = nixl_reg_dlist_t(&serdes);
                return newObj;
            }));

    py::class_<nixlAgentConfig>(m, "nixlAgentConfig")
        .def(py::init<>())
        // legacy constructors kept for compatibility
        .def(py::init<bool>())
        .def(py::init<bool, bool>())
        .def(py::init<bool, bool, int>())
        .def(py::init<bool, bool, int, nixl_thread_sync_t>())
        .def(py::init<bool, bool, int, nixl_thread_sync_t, int>())
        .def(py::init<bool, bool, int, nixl_thread_sync_t, int, uint64_t>())
        .def(py::init<bool, bool, int, nixl_thread_sync_t, int, uint64_t, uint64_t>())
        .def(py::init<bool, bool, int, nixl_thread_sync_t, int, uint64_t, uint64_t, bool>())
        .def_readwrite("useProgThread", &nixlAgentConfig::useProgThread)
        .def_readwrite("useListenThread", &nixlAgentConfig::useListenThread)
        .def_readwrite("listenPort", &nixlAgentConfig::listenPort)
        .def_readwrite("syncMode", &nixlAgentConfig::syncMode)
        .def_readwrite("captureTelemetry", &nixlAgentConfig::captureTelemetry)
        .def_readwrite("pthrDelay", &nixlAgentConfig::pthrDelay)
        .def_readwrite("lthrDelay", &nixlAgentConfig::lthrDelay)
        .def_readwrite("etcdWatchTimeout", &nixlAgentConfig::etcdWatchTimeout);

    // note: pybind will automatically convert notif_map to python types:
    // so, a Dictionary of string: List<string>

    // Registered before nixlAgent, whose postXferReq takes it as an argument
    py::class_<nixlCompletionMonitor> completion_monitor(m, "nixlCompletionMonitor");

    py::class_<nixlAgent>(m, "nixlAgent")
        .def(py::init<std::string, nixlAgentConfig>())
        .def(
            "getAvailPlugins",
            [](nixlAgent &agent) -> std::vector<nixl_backend_t> {
                std::vector<nixl_backend_t> backends;
                throw_nixl_exception(agent.getAvailPlugins(backends));
                return backends;
            },
            py::call_guard<py::gil_scoped_release>())
        .def(
            "getPluginParams",
            [](nixlAgent &agent,
               const nixl_backend_t type) -> std::pair<nixl_b_params_t, std::vector<std::string>> {
                nixl_b_params_t params;
                nixl_mem_list_t mems;
                std::vector<std::string> mems_vec;
                throw_nixl_exception(agent.getPluginParams(type, mems, params));
                for (const auto &elm : mems) {
                    mems_vec.push_back(nixlEnumStrings::memTypeStr(elm));
                }
                return std::make_pair(params, mems_vec);
            },
            py::call_guard<py::gil_scoped_release>())
        .def(
            "getBackendParams",
            [](nixlAgent &agent,
               uintptr_t backend) -> std::pair<nixl_b_params_t, std::vector<std::string>> {
                nixl_b_params_t params;
                nixl_mem_list_t mems;
                std::vector<std::string> mems_vec;
                throw_nixl_exception(agent.getBackendParams((nixlBackendH *)backend, mems, params));
                for (const auto &elm : mems) {
                    mems_vec.push_back(nixlEnumStrings::memTypeStr(elm));
                }
                return std::make_pair(params, mems_vec);
            },
            py::call_guard<py::gil_scoped_release>())
        .def(
            "getBackendCapabilities",
            [](nixlAgent &agent, uintptr_t backend) -> std::vector<std::string> {
                const nixl_backend_capability_t capabilities =
                    agent.getBackendCapabilities((nixlBackendH *)backend);
                // One name per set flag, in bit order.
                std::vector<std::string> names;
                for (uint64_t bit = 1; bit != 0; bit <<= 1) {
                    const auto flag = static_cast<nixl_backend_capability_t>(bit);
                    if ((capabilities & flag) != nixl_backend_capability_t::NONE) {
                        names.emplace_back(nixlEnumStrings::backendCapabilityStr(flag));
                    }
                }
                return names;
            },
            py::call_guard<py::gil_scoped_release>())
        .def(
            "createBackend",
            [](nixlAgent &agent,
               const nixl_backend_t &type,
               const nixl_b_params_t &initParams) -> uintptr_t {
                nixlBackendH *backend = nullptr;
                throw_nixl_exception(agent.createBackend(type, initParams, backend));
                return (uintptr_t)backend;
            },
            py::call_guard<py::gil_scoped_release>())
        .def(
            "registerMem",
            [](nixlAgent &agent,
               nixl_reg_dlist_t descs,
               const std::vector<uintptr_t> &backends) -> nixl_status_t {
                nixl_opt_args_t extra_params;
                nixl_status_t ret;
                for (uintptr_t backend : backends)
                    extra_params.backends.push_back((nixlBackendH *)backend);

                ret = agent.registerMem(descs, &extra_params);
                throw_nixl_exception(ret);
                return ret;
            },
            py::arg("descs"),
            py::arg("backends") = std::vector<uintptr_t>({}),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "deregisterMem",
            [](nixlAgent &agent,
               nixl_reg_dlist_t descs,
               const std::vector<uintptr_t> &backends) -> nixl_status_t {
                nixl_opt_args_t extra_params;
                nixl_status_t ret;
                for (uintptr_t backend : backends)
                    extra_params.backends.push_back((nixlBackendH *)backend);

                ret = agent.deregisterMem(descs, &extra_params);
                throw_nixl_exception(ret);
                return ret;
            },
            py::arg("descs"),
            py::arg("backends") = std::vector<uintptr_t>({}),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "queryMem",
            [](nixlAgent &agent,
               nixl_reg_dlist_t descs,
               uintptr_t backend) -> std::vector<nixl_query_resp_t> {
                std::vector<nixl_query_resp_t> resp;
                nixl_opt_args_t extra_params;

                extra_params.backends.push_back((nixlBackendH *)backend);

                nixl_status_t ret = agent.queryMem(descs, resp, &extra_params);
                throw_nixl_exception(ret);
                return resp;
            },
            py::arg("descs"),
            py::arg("backend"),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "makeConnection",
            [](nixlAgent &agent,
               const std::string &remote_agent,
               const std::vector<uintptr_t> &backends) {
                nixl_opt_args_t extra_params;

                for (uintptr_t backend : backends)
                    extra_params.backends.push_back((nixlBackendH *)backend);

                nixl_status_t ret = agent.makeConnection(remote_agent, &extra_params);
                throw_nixl_exception(ret);
                return ret;
            },
            py::call_guard<py::gil_scoped_release>())
        .def(
            "prepXferDlist",
            [](nixlAgent &agent,
               std::string &agent_name,
               const nixl_xfer_dlist_t &descs,
               const std::vector<uintptr_t> &backends) -> uintptr_t {
                return prep_xfer_dlist(agent, agent_name, descs, backends);
            },
            py::arg("agent_name"),
            py::arg("descs"),
            py::arg("backend") = std::vector<uintptr_t>({}),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "prepXferDlist",
            [](nixlAgent &agent,
               const nixl_xfer_dlist_t &descs,
               const std::vector<uintptr_t> &backends) -> uintptr_t {
                return prep_xfer_dlist(agent, NIXL_INIT_AGENT, descs, backends);
            },
            py::arg("descs"),
            py::arg("backend") = std::vector<uintptr_t>({}),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "prepXferDlist",
            [](nixlAgent &agent,
               std::string &agent_name,
               nixl_mem_t mem,
               const py::array &descs,
               const std::vector<uintptr_t> &backends) -> uintptr_t {
                const nixl_stride_dlist_t stride_descs = to_stride_dlist(mem, descs);

                py::gil_scoped_release release;
                return prep_xfer_dlist(agent, agent_name, stride_descs, backends);
            },
            py::arg("agent_name"),
            py::arg("mem_type"),
            py::arg("descs").noconvert(),
            py::arg("backend") = std::vector<uintptr_t>({}))
        .def(
            "makeXferReq",
            [](nixlAgent &agent,
               const nixl_xfer_op_t &operation,
               uintptr_t local_side,
               py::object local_indices,
               uintptr_t remote_side,
               py::object remote_indices,
               const std::string &notif_msg,
               const std::vector<uintptr_t> &backends,
               bool skip_desc_merge,
               const std::string &trace_context,
               const std::string &trace_baggage,
               const py::bytes &custom_param,
               uint32_t track_flags) -> uintptr_t {
                nixlXferReqH *handle = nullptr;
                nixl_opt_args_t extra_params;
                extra_params.customParam = static_cast<std::string>(custom_param);

                if (!local_side || !remote_side) {
                    throw nixlInvalidParamError(
                        "local_side and remote_side must be valid pointers");
                }

                for (uintptr_t backend : backends)
                    extra_params.backends.push_back((nixlBackendH *)backend);

                if (notif_msg.size() > 0) {
                    extra_params.notif = notif_msg;
                }
                extra_params.skipDescMerge = skip_desc_merge;
                extra_params.trace.context = trace_context;
                extra_params.trace.baggage = trace_baggage;
                extra_params.trackFlags = track_flags;
                std::vector<int> local_indices_vec;
                std::vector<int> remote_indices_vec;

                auto indices_to_span = [](const py::object &indices,
                                          std::vector<int> &backing) -> std::span<const int> {
                    if (py::isinstance<py::array>(indices)) {
                        const auto indices_array = indices.cast<py::array>();
                        if (indices_array.ndim() != 1)
                            throw std::invalid_argument("indices numpy array must be 1D");

                        if (py::dtype::of<int>().equal(indices_array.dtype()) &&
                            (indices_array.flags() & py::array::c_style)) {
                            return std::span<const int>(
                                static_cast<const int *>(indices_array.data()),
                                static_cast<size_t>(indices_array.size()));
                        }

                        // TODO: compatibility with previous version, to be removed
                        using int_array_t =
                            py::array_t<int, py::array::c_style | py::array::forcecast>;
                        const auto converted = indices.cast<int_array_t>();
                        backing.assign(converted.data(), converted.data() + converted.size());
                        return std::span<const int>(backing);
                    }
                    backing = indices.cast<std::vector<int>>();
                    return std::span<const int>(backing);
                };

                const auto local_span = indices_to_span(local_indices, local_indices_vec);
                const auto remote_span = indices_to_span(remote_indices, remote_indices_vec);

                const auto local_dlist = reinterpret_cast<nixlDlistH *>(local_side);
                const auto remote_dlist = reinterpret_cast<nixlDlistH *>(remote_side);

                {
                    py::gil_scoped_release release;
                    throw_nixl_exception(agent.makeXferReq(operation,
                                                           *local_dlist,
                                                           local_span,
                                                           *remote_dlist,
                                                           remote_span,
                                                           handle,
                                                           &extra_params));
                }

                return (uintptr_t)handle;
            },
            py::arg("operation"),
            py::arg("local_side"),
            py::arg("local_indices"),
            py::arg("remote_side"),
            py::arg("remote_indices"),
            py::arg("notif_msg") = std::string(""),
            py::arg("backend") = std::vector<uintptr_t>({}),
            py::arg("skip_desc_merge") = false,
            py::arg("trace_context") = std::string(""),
            py::arg("trace_baggage") = std::string(""),
            py::kw_only(),
            py::arg("custom_param") = py::bytes(),
            py::arg("track_flags") = 0)
        .def(
            "createXferReq",
            [](nixlAgent &agent,
               const nixl_xfer_op_t &operation,
               const nixl_xfer_dlist_t &local_descs,
               const nixl_xfer_dlist_t &remote_descs,
               const std::string &remote_agent,
               const std::string &notif_msg,
               const std::vector<uintptr_t> &backends,
               const std::string &trace_context,
               const std::string &trace_baggage,
               const py::bytes &custom_param,
               uint32_t track_flags) -> uintptr_t {
                nixlXferReqH *handle = nullptr;
                nixl_opt_args_t extra_params;
                extra_params.customParam = static_cast<std::string>(custom_param);

                for (uintptr_t backend : backends)
                    extra_params.backends.push_back((nixlBackendH *)backend);

                if (notif_msg.size() > 0) {
                    extra_params.notif = notif_msg;
                }
                extra_params.trace.context = trace_context;
                extra_params.trace.baggage = trace_baggage;
                extra_params.trackFlags = track_flags;
                py::gil_scoped_release release;
                throw_nixl_exception(agent.createXferReq(
                    operation, local_descs, remote_descs, remote_agent, handle, &extra_params));
                return (uintptr_t)handle;
            },
            py::arg("operation"),
            py::arg("local_descs"),
            py::arg("remote_descs"),
            py::arg("remote_agent"),
            py::arg("notif_msg") = std::string(""),
            py::arg("backend") = std::vector<uintptr_t>({}),
            py::arg("trace_context") = std::string(""),
            py::arg("trace_baggage") = std::string(""),
            py::kw_only(),
            py::arg("custom_param") = py::bytes(),
            py::arg("track_flags") = 0)
        .def(
            "estimateXferCost",
            [](nixlAgent &agent, uintptr_t reqh) -> std::tuple<int64_t, int64_t, int> {
                std::chrono::microseconds duration;
                std::chrono::microseconds err_margin;
                nixl_cost_t method;
                nixl_status_t ret = agent.estimateXferCost(
                    reinterpret_cast<const nixlXferReqH *>(reqh), duration, err_margin, method);
                throw_nixl_exception(ret);
                return std::make_tuple(duration.count(), err_margin.count(), int(method));
            },
            py::arg("req_handle"),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "postXferReq",
            [](nixlAgent &agent,
               uintptr_t reqh,
               std::string notif_msg,
               nixlCompletionMonitor *monitor,
               const std::string &trace_context,
               const std::string &trace_baggage) -> nixl_status_t {
                nixl_opt_args_t extra_params;
                nixl_status_t ret;
                extra_params.monitor = monitor;
                if (notif_msg.size() > 0) {
                    extra_params.notif = notif_msg;
                }
                extra_params.trace.context = trace_context;
                extra_params.trace.baggage = trace_baggage;
                if ((notif_msg.size() > 0) || (monitor != nullptr) || (trace_context.size() > 0) ||
                    (trace_baggage.size() > 0)) {
                    ret = agent.postXferReq((nixlXferReqH *)reqh, &extra_params);
                } else {
                    ret = agent.postXferReq((nixlXferReqH *)reqh);
                }
                throw_nixl_exception(ret);
                return ret;
            },
            py::arg("reqh"),
            py::arg("notif_msg") = std::string(""),
            py::arg("monitor") = py::none(),
            py::arg("trace_context") = std::string(""),
            py::arg("trace_baggage") = std::string(""),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "getXferStatus",
            [](nixlAgent &agent, uintptr_t reqh) -> nixl_status_t {
                nixl_status_t ret;
                {
                    py::gil_scoped_release release;
                    ret = agent.getXferStatus((nixlXferReqH *)reqh);
                }
                throw_nixl_exception(ret);
                return ret;
            },
            py::arg("reqh"),
            R"pbdoc(
                Get aggregate transfer status. Raises an exception on error.
                Returns NIXL_SUCCESS when complete or NIXL_IN_PROG while running.
            )pbdoc")
        .def(
            "getXferStatus",
            [](nixlAgent &agent, uintptr_t reqh, nixlXferEntryEvents &events) -> nixl_status_t {
                // GIL must be held: C++ appends to events.data_ which Python may concurrently read.
                return agent.getXferStatus((nixlXferReqH *)reqh, events.events());
            },
            py::arg("reqh"),
            py::arg("events"),
            R"pbdoc(
                Get transfer status with per-entry events. Never throws — always returns
                a nixl_status_t so the caller can inspect per-entry (index, status) pairs
                even when the overall status indicates partial failure.
                NIXL_SUCCESS: complete, no errors.
                NIXL_IN_PROG: still running, no errors observed yet; poll again.
                NIXL_IN_PROG_WITH_ERR: still running, but at least one entry has errored; poll again.
                Other negative value: transfer finished with errors; inspect events.
                Requires trackFlags != 0.
            )pbdoc")
        .def(
            "getXferTelemetry",
            [](nixlAgent &agent, uintptr_t reqh) -> nixl_xfer_telem_t {
                nixl_xfer_telem_t telemetry;
                nixl_status_t ret = agent.getXferTelemetry((nixlXferReqH *)reqh, telemetry);
                throw_nixl_exception(ret);
                return telemetry;
            },
            py::arg("reqh"),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "getXferTraceInfo",
            [](nixlAgent &agent, uintptr_t reqh) -> std::optional<nixl_xfer_trace_info_t> {
                nixl_xfer_trace_info_t info;
                const nixl_status_t ret = agent.getXferTraceInfo((nixlXferReqH *)reqh, info);
                if (ret == NIXL_ERR_NOT_FOUND) {
                    return std::nullopt;
                }
                throw_nixl_exception(ret);
                return info;
            },
            py::arg("reqh"),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "queryXferBackend",
            [](nixlAgent &agent, uintptr_t reqh) -> uintptr_t {
                nixlBackendH *backend = nullptr;
                throw_nixl_exception(agent.queryXferBackend((nixlXferReqH *)reqh, backend));
                return (uintptr_t)backend;
            },
            py::call_guard<py::gil_scoped_release>())
        .def(
            "cancelXferReq",
            [](nixlAgent &agent, uintptr_t reqh) {
                if (!reqh) {
                    throw nixlInvalidParamError("transfer request handle is null");
                }
                agent.cancelXferReq(*(nixlXferReqH *)reqh);
            },
            py::arg("reqh"),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "releaseXferReq",
            [](nixlAgent &agent, uintptr_t reqh) -> nixl_status_t {
                nixl_status_t ret = agent.releaseXferReq((nixlXferReqH *)reqh);
                throw_nixl_exception(ret);
                return ret;
            },
            py::call_guard<py::gil_scoped_release>())
        .def(
            "releasedDlistH",
            [](nixlAgent &agent, uintptr_t handle) -> nixl_status_t {
                nixl_status_t ret = agent.releasedDlistH((nixlDlistH *)handle);
                throw_nixl_exception(ret);
                return ret;
            },
            py::call_guard<py::gil_scoped_release>())
        .def(
            "addNotifMonitor",
            [](nixlAgent &agent,
               NotificationMonitor &monitor,
               std::string local,
               py::bytes prefix) {
                const std::string native_prefix = prefix;
                const py::gil_scoped_release release;
                throw_nixl_exception(monitor.subscribe(agent, std::move(local), native_prefix));
            },
            py::arg("monitor"),
            py::arg("local_agent"),
            py::arg("prefix"))
        .def(
            "removeNotifMonitor",
            [](nixlAgent &agent, NotificationMonitor &monitor, py::bytes prefix) {
                const std::string native_prefix = prefix;
                const py::gil_scoped_release release;
                return monitor.unsubscribe(agent, native_prefix);
            },
            py::arg("monitor"),
            py::arg("prefix"))
        .def(
            "getNotifs",
            [](nixlAgent &agent,
               nixl_py_notifs_t &notif_map,
               const std::vector<uintptr_t> &backends) -> nixl_py_notifs_t {
                nixl_notifs_t new_notifs;
                nixl_opt_args_t extra_params;

                {
                    py::gil_scoped_release release;
                    for (uintptr_t backend : backends)
                        extra_params.backends.push_back((nixlBackendH *)backend);

                    nixl_status_t ret = agent.getNotifs(new_notifs, &extra_params);

                    throw_nixl_exception(ret);
                }

                for (const auto &pair : new_notifs) {
                    for (const auto &str : pair.second)
                        notif_map[pair.first].push_back(py::bytes(str));
                }
                return notif_map;
            },
            py::arg("notif_map"),
            py::arg("backends") = std::vector<uintptr_t>({}))
        .def(
            "genNotif",
            [](nixlAgent &agent,
               const std::string &remote_agent,
               const std::string &msg,
               const std::vector<uintptr_t> &backends,
               const std::string &trace_context,
               const std::string &trace_baggage) {
                nixl_opt_args_t extra_params;
                nixl_status_t ret;

                for (uintptr_t backend : backends)
                    extra_params.backends.push_back((nixlBackendH *)backend);
                extra_params.trace.context = trace_context;
                extra_params.trace.baggage = trace_baggage;


                ret = agent.genNotif(remote_agent, msg, &extra_params);

                throw_nixl_exception(ret);
                return ret;
            },
            py::arg("remote_agent"),
            py::arg("msg"),
            py::arg("backends") = std::vector<uintptr_t>({}),
            py::arg("trace_context") = std::string(""),
            py::arg("trace_baggage") = std::string(""),
            py::call_guard<py::gil_scoped_release>())
        .def("getLocalMD",
             [](nixlAgent &agent) -> py::bytes {
                 // python can only interpret text strings
                 std::string ret_str("");
                 {
                     py::gil_scoped_release release;
                     throw_nixl_exception(agent.getLocalMD(ret_str));
                 }
                 return py::bytes(ret_str);
             })
        .def(
            "getLocalPartialMD",
            [](nixlAgent &agent,
               nixl_reg_dlist_t descs,
               bool inc_conn_info,
               const std::vector<uintptr_t> &backends) -> py::bytes {
                std::string ret_str("");

                nixl_opt_args_t extra_params;

                for (uintptr_t backend : backends)
                    extra_params.backends.push_back((nixlBackendH *)backend);
                extra_params.includeConnInfo = inc_conn_info;

                {
                    py::gil_scoped_release release;
                    throw_nixl_exception(agent.getLocalPartialMD(descs, ret_str, &extra_params));
                }
                return py::bytes(ret_str);
            },
            py::arg("descs"),
            py::arg("inc_conn_info") = false,
            py::arg("backends") = std::vector<uintptr_t>({}))
        .def("loadRemoteMD",
             [](nixlAgent &agent, const std::string &remote_metadata) -> py::bytes {
                 // python can only interpret text strings
                 std::string remote_name("");
                 {
                     py::gil_scoped_release release;
                     throw_nixl_exception(agent.loadRemoteMD(remote_metadata, remote_name));
                 }
                 return py::bytes(remote_name);
             })
        .def(
            "invalidateRemoteMD",
            [](nixlAgent &agent, const std::string &remote_agent) -> nixl_status_t {
                const nixl_status_t ret = agent.invalidateRemoteMD(remote_agent);
                // Not finding the agent is a normal outcome, e.g. after the peer invalidated it
                if (ret == NIXL_ERR_NOT_FOUND) {
                    return ret;
                }
                throw_nixl_exception(ret);
                return ret;
            },
            py::call_guard<py::gil_scoped_release>())
        .def(
            "sendLocalMD",
            [](nixlAgent &agent, std::string ip_addr, int port) {
                nixl_opt_args_t extra_params;

                extra_params.ipAddr = ip_addr;
                extra_params.port = port;

                throw_nixl_exception(agent.sendLocalMD(&extra_params));
            },
            py::arg("ip_addr") = std::string(""),
            py::arg("port") = 0,
            py::call_guard<py::gil_scoped_release>())
        .def(
            "sendLocalPartialMD",
            [](nixlAgent &agent,
               nixl_reg_dlist_t descs,
               bool inc_conn_info,
               const std::vector<uintptr_t> &backends,
               std::string ip_addr,
               int port,
               std::string label) {
                std::string ret_str("");

                nixl_opt_args_t extra_params;

                for (uintptr_t backend : backends)
                    extra_params.backends.push_back((nixlBackendH *)backend);
                extra_params.includeConnInfo = inc_conn_info;
                extra_params.ipAddr = ip_addr;
                extra_params.port = port;
                extra_params.metadataLabel = label;

                throw_nixl_exception(agent.sendLocalPartialMD(descs, &extra_params));
            },
            py::arg("descs"),
            py::arg("inc_conn_info") = false,
            py::arg("backends") = std::vector<uintptr_t>({}),
            py::arg("ip_addr") = std::string(""),
            py::arg("port") = 0,
            py::arg("label") = std::string(""),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "fetchRemoteMD",
            [](nixlAgent &agent,
               std::string remote_agent,
               std::string ip_addr,
               int port,
               std::string label) {
                nixl_opt_args_t extra_params;

                extra_params.ipAddr = ip_addr;
                extra_params.port = port;
                extra_params.metadataLabel = label;

                throw_nixl_exception(agent.fetchRemoteMD(remote_agent, &extra_params));
            },
            py::arg("remote_agent"),
            py::arg("ip_addr") = std::string(""),
            py::arg("port") = 0,
            py::arg("label") = std::string(""),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "invalidateLocalMD",
            [](nixlAgent &agent, std::string ip_addr, int port) {
                nixl_opt_args_t extra_params;

                extra_params.ipAddr = ip_addr;
                extra_params.port = port;

                throw_nixl_exception(agent.invalidateLocalMD(&extra_params));
            },
            py::arg("ip_addr") = std::string(""),
            py::arg("port") = 0,
            py::call_guard<py::gil_scoped_release>())
        .def("checkRemoteMD", &nixlAgent::checkRemoteMD, py::call_guard<py::gil_scoped_release>())
        .def(
            "prepMemView",
            [](nixlAgent &agent,
               const nixl_xfer_dlist_t &dlist,
               const std::vector<uintptr_t> &backends) -> uintptr_t {
                return prep_mem_view(agent, dlist, backends);
            },
            py::arg("dlist"),
            py::arg("backends") = std::vector<uintptr_t>({}),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "prepMemView",
            [](nixlAgent &agent,
               const nixl_remote_dlist_t &dlist,
               const std::vector<uintptr_t> &backends) -> uintptr_t {
                return prep_mem_view(agent, dlist, backends);
            },
            py::arg("dlist"),
            py::arg("backends") = std::vector<uintptr_t>({}),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "releaseMemView",
            [](nixlAgent &agent, uintptr_t mvh) {
                agent.releaseMemView(reinterpret_cast<nixlMemViewH>(mvh));
            },
            py::arg("mvh"),
            py::call_guard<py::gil_scoped_release>());

    // The monitor keeps a reference to its agent, so the agent must outlive it
    completion_monitor.def(py::init<const nixlAgent &>(), py::keep_alive<1, 2>())
        .def("fd", [](const nixlCompletionMonitor &monitor) { return monitor.fd(); })
        .def("size", [](const nixlCompletionMonitor &monitor) { return monitor.size(); })
        .def("_contains",
             [](const nixlCompletionMonitor &monitor, uintptr_t reqh) {
                 return monitor.contains(reinterpret_cast<const nixlXferReqH *>(reqh));
             })
        .def(
            "waitAny",
            [](nixlCompletionMonitor &monitor, int timeout_ms) {
                return wait_completions(monitor, timeout_ms, true);
            },
            py::arg("timeout_ms") = -1,
            py::call_guard<py::gil_scoped_release>())
        .def(
            "waitAll",
            [](nixlCompletionMonitor &monitor, int timeout_ms) {
                return wait_completions(monitor, timeout_ms, false);
            },
            py::arg("timeout_ms") = -1,
            py::call_guard<py::gil_scoped_release>());
}
