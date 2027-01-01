// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT AND Apache-2.0

#include <pybind11/pybind11.h>
#include <torch/python.h>

#include <nixl_ep_v2/common/compiled.cuh>

#include "elastic/afd_buffer.hpp"
#include "elastic/elastic_buffer.hpp"

#ifndef TORCH_EXTENSION_NAME
#define TORCH_EXTENSION_NAME _C
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "NIXL EP: an efficient expert-parallel communication library";

    m.def("is_fabric_handle_supported", &nixl::runtime::ep::elastic::nixl::is_fabric_handle_supported);

    // The integer type of top-k indices
    m.attr("topk_idx_t") = py::cast(c10::CppTypeToScalarType<nixl::runtime::ep::topk_idx_t>::value);

    using namespace nixl::runtime::ep::elastic;
    using ::nixl::runtime::ep::EventHandle;
    register_jit_apis(m);

    py::class_<EventHandle>(m, "EventHandle")
        .def(py::init<>())
        .def("current_stream_wait", &EventHandle::current_stream_wait);

    py::class_<BufferShape>(m, "_BufferShape")
        .def(py::init<int, int, int, int, int, bool>());
    py::class_<BufferConfig>(m, "_BufferConfig")
        .def(py::init<BufferShape, int, int, int, int, std::string, bool, bool, int, int>());
    py::class_<StreamOptions>(m, "_StreamOptions")
        .def(py::init<OptionalEvent, OptionalEvent, bool, bool>());

    py::class_<BufferBase>(m, "_BufferBase")
        .def_property_readonly("num_bytes", &BufferBase::get_num_bytes)
        .def("destroy", &BufferBase::destroy)
        .def("get_comm_stream", &BufferBase::get_comm_stream)
        .def("get_mode", &BufferBase::get_mode)
        .def("get_topology_masks", &BufferBase::get_topology_masks)
        .def("get_active_ranks", &BufferBase::get_active_ranks)
        .def("get_rank_mapping", &BufferBase::get_rank_mapping)
        .def("get_local_agent_name", &BufferBase::get_local_agent_name)
        .def("get_local_metadata", [](const BufferBase& self) { return pybind11::bytes(self.get_local_metadata()); })
        .def("get_local_peer_info", &BufferBase::get_local_peer_info)
        .def("connect_ranks", &BufferBase::connect_ranks)
        .def("get_connected_ranks", &BufferBase::get_connected_ranks)
        .def("read_profile", &BufferBase::read_profile)
        .def("barrier", &BufferBase::barrier);

    py::class_<ElasticBuffer, BufferBase>(m, "ElasticBuffer")
        .def(py::init<const BufferConfig&, bool, int>())
        .def_static("get_buffer_size_hint", &ElasticBuffer::get_buffer_size_hint)
        .def("update_topology_masks", &ElasticBuffer::update_topology_masks)
        .def("dispatch", &ElasticBuffer::dispatch)
        .def("combine", &ElasticBuffer::combine);

    py::enum_<AFDRole>(m, "AFDRole")
        .value("ATTENTION", AFDRole::Attention)
        .value("FFN", AFDRole::FFN);

    py::class_<AFDBuffer, BufferBase>(m, "AFDBuffer")
        .def(py::init<const BufferConfig&, AFDRole, const std::string&, int, int, bool>())
        .def_readonly("with_weights", &AFDBuffer::with_weights)
        .def_static("get_buffer_size_hint", &AFDBuffer::get_buffer_size_hint)
        .def_property_readonly("is_activated", &AFDBuffer::is_activated)
        .def("get_afd_dispatch_channels", &AFDBuffer::get_afd_dispatch_channels)
        .def("update_topology_masks", &AFDBuffer::update_topology_masks,
             py::arg("mode"), py::arg("scaleout_mask"), py::arg("scaleup_mask_words"), py::arg("disconnect_ranks"),
             py::arg("attention_ranks") = std::vector<int>{}, py::arg("ffn_ranks") = std::vector<int>{})
        .def("dispatch_send", &AFDBuffer::dispatch_send)
        .def("dispatch_recv", &AFDBuffer::dispatch_recv)
        .def("combine_send", &AFDBuffer::combine_send)
        .def("combine_recv", &AFDBuffer::combine_recv);
}
