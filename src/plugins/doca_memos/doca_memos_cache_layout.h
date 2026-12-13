/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef NIXL_DOCA_MEMOS_CACHE_LAYOUT_H
#define NIXL_DOCA_MEMOS_CACHE_LAYOUT_H

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

inline constexpr uint64_t nixlMemosHugepageBytes = 2u << 20;

// Every byte of the registration must be backed by explicit 2 MiB hugetlb
// mappings. THP can split after registration and is deliberately excluded.
inline bool
nixlMemosIsHugepageRange(uintptr_t addr, size_t len, std::istream &maps) {
    if (!len || len > UINTPTR_MAX - addr) {
        return false;
    }
    const auto end = addr + len;
    auto covered = addr;
    unsigned long long start = 0, stop = 0;
    bool covers_next = false;
    bool correct_page_size = false;
    for (std::string line; std::getline(maps, line);) {
        if (std::sscanf(line.c_str(), "%llx-%llx", &start, &stop) == 2) {
            if (start > covered) {
                return false;
            }
            covers_next = start <= covered && covered < stop;
            correct_page_size = false;
        } else if (covers_next && line.compare(0, 15, "KernelPageSize:") == 0) {
            unsigned long long kib = 0;
            correct_page_size =
                std::sscanf(line.c_str(), "KernelPageSize: %llu kB", &kib) == 1 &&
                kib == nixlMemosHugepageBytes / 1024;
        } else if (covers_next && line.compare(0, 8, "VmFlags:") == 0) {
            if (!correct_page_size || (line + ' ').find(" ht ") == std::string::npos) {
                return false;
            }
            if (stop >= end) {
                return true;
            }
            covered = stop;
            covers_next = false;
        }
    }
    return false;
}

// Publish a complete immutable record once. Linking a synced temporary file
// cannot overwrite an existing cache layout, including during concurrent setup.
inline std::error_code
nixlMemosCreateLayout(const std::filesystem::path &path, const std::string &record) {
    auto pattern = path.string() + ".tmp.XXXXXX";
    std::vector<char> name(pattern.begin(), pattern.end());
    name.push_back('\0');
    const int fd = mkstemp(name.data());
    if (fd == -1) {
        return {errno, std::generic_category()};
    }
    int error = 0;
    for (size_t offset = 0; offset < record.size();) {
        const auto count = write(fd, record.data() + offset, record.size() - offset);
        if (count <= 0) {
            if (count < 0 && errno == EINTR) {
                continue;
            }
            error = count < 0 ? errno : EIO;
            break;
        }
        offset += count;
    }
    if (!error && fsync(fd) == -1) {
        error = errno;
    }
    if (close(fd) == -1 && !error) {
        error = errno;
    }
    if (!error && link(name.data(), path.c_str()) == -1) {
        error = errno;
    }
    unlink(name.data());
    if (!error) {
        const auto parent = path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
        const int dir = open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dir == -1) {
            error = errno;
        } else {
            if (fsync(dir) == -1) {
                error = errno;
            }
            close(dir);
        }
    }
    return {error, std::generic_category()};
}

inline bool
nixlMemosMatchesLayout(const std::filesystem::path &path, const std::string &record) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) {
        return false;
    }
    std::ifstream file(path, std::ios::binary);
    std::string actual(record.size() + 1, '\0');
    file.read(actual.data(), actual.size());
    actual.resize(file.gcount());
    return file.eof() && !file.bad() && actual == record;
}

#endif // NIXL_DOCA_MEMOS_CACHE_LAYOUT_H
