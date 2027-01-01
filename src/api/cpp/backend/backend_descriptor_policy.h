/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef NIXL_BACKEND_DESCRIPTOR_POLICY_H
#define NIXL_BACKEND_DESCRIPTOR_POLICY_H

#include "nixl_types.h"

// Optional side interface for backends whose request parameters give descriptor
// boundaries meaning. Publicly inherit alongside nixlBackendEngine to opt in.
// Keeping this separate preserves the existing engine layout and virtual table.
class nixlBackendDescriptorPolicy {
public:
    virtual ~nixlBackendDescriptorPolicy() = default;

    // Called on the selected backend before makeXferReq merges descriptors.
    // True preserves each selected descriptor, including an ordering marker.
    // This is a side-effect-free query; prepXfer still validates the request.
    [[nodiscard]] virtual bool
    preserveDescriptorBoundaries(nixl_xfer_op_t operation,
                                 std::string_view custom_param) const noexcept = 0;
};

#endif
