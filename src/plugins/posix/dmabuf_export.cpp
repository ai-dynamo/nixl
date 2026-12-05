/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "dmabuf_export.h"
#include "common/nixl_log.h"

#ifdef HAVE_ROCM_DMABUF

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

namespace {
const char *
hsaStatusString(hsa_status_t status) {
    const char *str = nullptr;
    if (hsa_status_string(status, &str) != HSA_STATUS_SUCCESS || !str) {
        return "unknown HSA error";
    }
    return str;
}
} // namespace

bool
nixlPosixDmabufExportAvailable(void) {
    return true;
}

nixl_status_t
nixlPosixDmabufExportVram(uintptr_t addr, size_t len, nixlPosixDmabufExport &out) {
    int fd = -1;
    uint64_t offset = 0;
    hsa_status_t status =
        hsa_amd_portable_export_dmabuf(reinterpret_cast<const void *>(addr), len, &fd, &offset);
    if (status != HSA_STATUS_SUCCESS) {
        NIXL_ERROR << "hsa_amd_portable_export_dmabuf failed for " << len << " bytes at 0x"
                   << std::hex << addr << std::dec << ": " << hsaStatusString(status);
        return NIXL_ERR_BACKEND;
    }

    out.fd = fd;
    out.offset = offset;
    return NIXL_SUCCESS;
}

void
nixlPosixDmabufExportClose(nixlPosixDmabufExport &exp) {
    if (exp.fd < 0) {
        return;
    }
    hsa_status_t status = hsa_amd_portable_close_dmabuf(exp.fd);
    if (status != HSA_STATUS_SUCCESS) {
        NIXL_WARN << "hsa_amd_portable_close_dmabuf failed: " << hsaStatusString(status);
    }
    exp.fd = -1;
}

#else // !HAVE_ROCM_DMABUF

bool
nixlPosixDmabufExportAvailable(void) {
    return false;
}

nixl_status_t
nixlPosixDmabufExportVram(uintptr_t, size_t, nixlPosixDmabufExport &) {
    return NIXL_ERR_NOT_SUPPORTED;
}

void
nixlPosixDmabufExportClose(nixlPosixDmabufExport &) {}

#endif // HAVE_ROCM_DMABUF
