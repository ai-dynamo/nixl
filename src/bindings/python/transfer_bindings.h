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
#ifndef NIXL_SRC_BINDINGS_PYTHON_TRANSFER_BINDINGS_H
#define NIXL_SRC_BINDINGS_PYTHON_TRANSFER_BINDINGS_H

#include "nixl.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <span>
#include <vector>

void
throw_nixl_exception(const nixl_status_t &status);

namespace nixlPython {

namespace py = pybind11;

// Builds a compressed (strided) descriptor list from an Nx5 numpy array, where each row is a run
// of `count` blocks of `len` bytes with consecutive block starts spaced `stride` bytes apart:
// (addr, len, dev_id, stride, count). A dense run has stride == len.
inline nixl_stride_dlist_t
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

inline nixl_opt_args_t
make_opt_args(const std::vector<uintptr_t> &backends) {
    nixl_opt_args_t extra_params;
    for (uintptr_t backend : backends) {
        extra_params.backends.push_back(reinterpret_cast<nixlBackendH *>(backend));
    }
    return extra_params;
}

inline std::span<const int>
indices_to_span(const py::object &indices, std::vector<int> &backing) {
    if (py::isinstance<py::array>(indices)) {
        const auto indices_array = indices.cast<py::array>();
        if (indices_array.ndim() != 1) {
            throw std::invalid_argument("indices numpy array must be 1D");
        }

        if (py::dtype::of<int>().equal(indices_array.dtype()) &&
            (indices_array.flags() & py::array::c_style)) {
            return std::span<const int>(static_cast<const int *>(indices_array.data()),
                                        static_cast<size_t>(indices_array.size()));
        }

        // TODO: compatibility with previous version, to be removed
        using int_array_t = py::array_t<int, py::array::c_style | py::array::forcecast>;
        const auto converted = indices.cast<int_array_t>();
        backing.assign(converted.data(), converted.data() + converted.size());
        return std::span<const int>(backing);
    }
    backing = indices.cast<std::vector<int>>();
    return std::span<const int>(backing);
}

void
bindOperations(py::module_ &m);

} // namespace nixlPython

#endif
