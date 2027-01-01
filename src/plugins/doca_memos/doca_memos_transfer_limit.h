/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef NIXL_DOCA_MEMOS_TRANSFER_LIMIT_H
#define NIXL_DOCA_MEMOS_TRANSFER_LIMIT_H

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

struct nixlMemosQueueLimits {
    uint64_t transferBytes;
    uint64_t segmentBytes;
};

inline uint64_t
nixlMemosReadQueueLimit(const std::filesystem::path &attribute) {
    std::ifstream input(attribute);
    uint64_t value = 0;
    char extra;
    if (!(input >> value) || value > UINT32_MAX || input >> extra) {
        return 0;
    }
    return value;
}

inline nixlMemosQueueLimits
nixlMemosReadQueueLimits(const std::filesystem::path &queue, uint64_t page_bytes) {
    const auto kib = nixlMemosReadQueueLimit(queue / "max_hw_sectors_kb");
    const auto max_segments = nixlMemosReadQueueLimit(queue / "max_segments");
    const auto max_segment_size = nixlMemosReadQueueLimit(queue / "max_segment_size");
    const auto transfer_bytes = kib <= UINT32_MAX / 1024 ? kib * 1024 : 0;
    // Leave one page of headroom for an unaligned buffer. Select one fixed
    // chunk size for the backend so buffer alignment cannot change object keys.
    const auto segment_bytes = page_bytes && max_segments >= 2 && max_segment_size >= page_bytes ?
        (max_segments - 1) * page_bytes :
        0;
    return {transfer_bytes, segment_bytes};
}

// MXVL describes stored values, not the kernel's single-command transfer cap.
// Map ngXnY to its block namespace. A multipath head can fail over, so
// account for every matching nvmeXcCnY controller queue.
inline nixlMemosQueueLimits
nixlMemosKernelQueueLimits(const std::string &device,
                           uint64_t page_bytes,
                           const std::filesystem::path &sysfs = "/sys") {
    std::error_code error;
    auto path = std::filesystem::canonical(device, error);
    const auto name = (error ? std::filesystem::path(device) : path).filename().string();
    unsigned controller, ns;
    char extra;
    if (std::sscanf(name.c_str(), "ng%un%u%c", &controller, &ns, &extra) != 2 &&
        std::sscanf(name.c_str(), "nvme%un%u%c", &controller, &ns, &extra) != 2) {
        return {};
    }
    const auto block = "nvme" + std::to_string(controller) + "n" + std::to_string(ns);
    auto limits = nixlMemosReadQueueLimits(sysfs / "block" / block / "queue", page_bytes);
    const auto path_prefix = "nvme" + std::to_string(controller) + "c";
    auto entries = std::filesystem::directory_iterator(sysfs / "class" / "block", error);
    const auto end = std::filesystem::directory_iterator{};
    bool all_transfer_limits_known = limits.transferBytes != 0;
    for (; entries != end && !error; entries.increment(error)) {
        const auto entry = entries->path().filename().string();
        unsigned name_space;
        if (entry.compare(0, path_prefix.size(), path_prefix) != 0 ||
            std::sscanf(entry.c_str() + path_prefix.size(), "%*un%u%c", &name_space, &extra) != 1 ||
            name_space != ns) {
            continue;
        }
        const auto path_limits = nixlMemosReadQueueLimits(entries->path() / "queue", page_bytes);
        all_transfer_limits_known = all_transfer_limits_known && path_limits.transferBytes != 0;
        if (path_limits.transferBytes && limits.transferBytes) {
            limits.transferBytes = std::min(limits.transferBytes, path_limits.transferBytes);
        }
        limits.segmentBytes = std::min(limits.segmentBytes, path_limits.segmentBytes);
    }
    if (!all_transfer_limits_known || error) {
        limits.segmentBytes = 0;
    }
    return limits;
}

inline uint32_t
nixlMemosChunkSize(uint32_t namespace_max, nixlMemosQueueLimits limits, uint32_t override_bytes) {
    if (namespace_max == 0 ||
        (!override_bytes && (!limits.transferBytes || !limits.segmentBytes))) {
        return 0;
    }
    const auto requested = override_bytes ? override_bytes : limits.segmentBytes;
    const auto size = std::min(uint64_t{namespace_max}, requested);
    return static_cast<uint32_t>(limits.transferBytes ? std::min(size, limits.transferBytes) :
                                                        size);
}

#endif // NIXL_DOCA_MEMOS_TRANSFER_LIMIT_H
