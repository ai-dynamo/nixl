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
#ifndef NIXL_SRC_UTILS_CODEC_STORAGE_H
#define NIXL_SRC_UTILS_CODEC_STORAGE_H

#include "nixl_descriptors.h"

#include <functional>
#include <memory>
#include <span>

namespace nixl::detail {

// Internal interface between codecs and the Operations file pipeline.
class StorageRegistration {
public:
    virtual ~StorageRegistration() = default;
};

using StorageRegistrar = std::function<nixl_status_t(
    nixl_mem_t, const nixlBasicDesc &, std::unique_ptr<StorageRegistration> &)>;

class StorageWriteSession {
public:
    virtual ~StorageWriteSession() = default;

    // Keep the loan until all codec and storage I/O using it has completed.
    // NOT_ALLOWED means the scheduler should retry on a later progress pass.
    virtual nixl_status_t
    borrow(uint64_t device, std::shared_ptr<const nixlBasicDesc> &loan) = 0;
};

class StorageCodec {
public:
    virtual ~StorageCodec() = default;

    // A nonzero size selects independently relocatable storage blocks.
    virtual size_t
    storageBlockBytes(nixl_mem_t memory) const noexcept = 0;

    virtual std::unique_ptr<StorageWriteSession>
    openStorageWrite(size_t io_alignment, StorageRegistrar registrar) const = 0;

    virtual void
    setStorageWriteParams(size_t io_alignment, nixl_blob_t &params) const = 0;

    // Wire lengths exclude storage I/O padding.
    virtual void
    setStorageReadParams(std::span<const size_t> wire_bytes, nixl_blob_t &params) const = 0;
};

} // namespace nixl::detail

#endif
