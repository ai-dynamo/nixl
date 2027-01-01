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
#include "proxy_submission.h"

#include "nixl_log.h"
#include "proxy_host_view.h"

namespace nixl {

namespace {

    bool
    rangeFits(const nixlMetaDesc &desc, size_t offset, size_t size) {
        return offset <= desc.len && size <= desc.len - offset;
    }

    nixl_status_t
    lookupDesc(uint64_t host_view,
               size_t index,
               size_t offset,
               size_t size,
               const char *role,
               bool want_remote,
               const proxyHostView::storedDesc *&desc_out) {
        desc_out = nullptr;

        const auto *view =
            reinterpret_cast<const proxyHostView *>(static_cast<uintptr_t>(host_view));
        if (view == nullptr) {
            NIXL_DEBUG << "resolveSubmission: " << role << " not ready, host_view=" << host_view;
            return NIXL_ERR_NOT_FOUND;
        }
        if (view->remote != want_remote) {
            NIXL_DEBUG << "resolveSubmission: " << role
                       << " has the wrong role, host_view=" << host_view;
            return NIXL_ERR_INVALID_PARAM;
        }
        if (index >= view->descs.size()) {
            return NIXL_ERR_INVALID_PARAM;
        }

        const proxyHostView::storedDesc &desc = view->descs[index];
        if (!desc.usable || !rangeFits(desc.desc, offset, size)) {
            return NIXL_ERR_INVALID_PARAM;
        }

        desc_out = &desc;
        return NIXL_SUCCESS;
    }

    /** The range [offset, offset + size) of a stored descriptor. */
    nixlMetaDesc
    sliceOf(const proxyHostView::storedDesc &stored, size_t offset, size_t size) {
        nixlMetaDesc slice = stored.desc;
        slice.addr += offset;
        slice.len = size;
        return slice;
    }

} // namespace

nixl_status_t
resolveSubmission(const nixlProxyCommand &command,
                  uint32_t channel,
                  uint32_t peer,
                  proxyBackendSubmission &out) noexcept {
    bool known_opcode = false;
    bool needs_source = false;
    const bool remote_is_source = command.opcode == nixl_proxy_opcode_t::GET;
    size_t transfer_size = 0;
    switch (command.opcode) {
    case nixl_proxy_opcode_t::PUT:
    case nixl_proxy_opcode_t::GET:
        known_opcode = true;
        needs_source = true;
        transfer_size = command.size;
        break;
    case nixl_proxy_opcode_t::ATOMIC_ADD:
        known_opcode = true;
        transfer_size = sizeof(uint64_t);
        break;
    }
    // The GPU writes the opcode, so a value outside the enum can still arrive here.
    if (!known_opcode) {
        NIXL_ERROR << "resolveSubmission: unsupported opcode: "
                   << static_cast<uint32_t>(command.opcode);
        return NIXL_ERR_NOT_SUPPORTED;
    }

    const proxyHostView::storedDesc *dst_desc = nullptr;
    nixl_status_t status = lookupDesc(command.dst_view,
                                      command.dst_index,
                                      command.dst_offset,
                                      transfer_size,
                                      "dst",
                                      /*want_remote=*/!remote_is_source,
                                      dst_desc);
    if (status != NIXL_SUCCESS) {
        return status;
    }

    proxyBackendSubmission prepared{};
    prepared.op_idx = command.op_idx;
    prepared.opcode = command.opcode;
    prepared.channel_id = channel;
    prepared.peer_index = peer;
    prepared.size = transfer_size;
    prepared.value = needs_source ? 0 : command.atomicValue();

    const proxyHostView::storedDesc *src_desc = nullptr;
    if (needs_source) {
        status = lookupDesc(command.src_view,
                            command.src_index,
                            command.sourceOffset(),
                            transfer_size,
                            "src",
                            /*want_remote=*/remote_is_source,
                            src_desc);
        if (status != NIXL_SUCCESS) {
            return status;
        }
    }

    switch (command.opcode) {
    case nixl_proxy_opcode_t::PUT:
        prepared.remote = sliceOf(*dst_desc, command.dst_offset, transfer_size);
        prepared.local = sliceOf(*src_desc, command.sourceOffset(), transfer_size);
        break;
    case nixl_proxy_opcode_t::GET:
        prepared.remote = sliceOf(*src_desc, command.sourceOffset(), transfer_size);
        prepared.local = sliceOf(*dst_desc, command.dst_offset, transfer_size);
        break;
    case nixl_proxy_opcode_t::ATOMIC_ADD:
        prepared.remote = sliceOf(*dst_desc, command.dst_offset, transfer_size);
        break;
    }

    out = prepared;
    return NIXL_SUCCESS;
}

} // namespace nixl
