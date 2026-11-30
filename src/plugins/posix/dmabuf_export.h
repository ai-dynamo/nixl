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

#ifndef POSIX_DMABUF_EXPORT_H
#define POSIX_DMABUF_EXPORT_H

#include <cstddef>
#include <cstdint>

#include "nixl_types.h"

/** Device memory exported as a dma-buf. The memory starts @p offset bytes into the dma-buf,
 * which can be larger than what was exported. */
struct nixlPosixDmabufExport {
    int fd = -1;
    uint64_t offset = 0;
};

/** Whether this build can export device memory as a dma-buf. */
bool
nixlPosixDmabufExportAvailable(void);

/** Export [addr, addr + len), which has to lie within one device memory allocation. */
nixl_status_t
nixlPosixDmabufExportVram(uintptr_t addr, size_t len, nixlPosixDmabufExport &out);

void
nixlPosixDmabufExportClose(nixlPosixDmabufExport &exp);

#endif // POSIX_DMABUF_EXPORT_H
