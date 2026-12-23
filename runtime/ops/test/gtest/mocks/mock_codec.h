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
#ifndef TEST_GTEST_MOCKS_MOCK_CODEC_H
#define TEST_GTEST_MOCKS_MOCK_CODEC_H

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace mocks {

struct codecControl {
    std::atomic<bool> holdDecode{false};
    std::atomic<size_t> holdDecodeAttempt{0};
    std::atomic<size_t> holdEncode{0};
    std::atomic<size_t> encodePosts{0};
    std::atomic<size_t> encodePrepares{0};
    size_t failEncodePrepare = 0;
    std::string_view expectedCustomParam;
    std::atomic<size_t> decodePosts{0};
    std::atomic<size_t> decodePrepares{0};
    std::atomic<size_t> decodeRefusals{0};
    std::atomic<size_t> decodeFailures{0};
    size_t storageBlockBytes = 0;
    std::vector<size_t> decodeBatchSizes;
    size_t registrationCalls = 0;
    size_t deregistrationCalls = 0;
    bool registerVramOnly = false;
    bool registerNoMemory = false;
    bool rejectRegistration = false;
    uintptr_t payload = 0;
    uintptr_t headers = 0;
    std::optional<size_t> reportedEncodedBytes;
    bool inlineEncode = false;
    bool failAllEncodePosts = false;
    size_t failEncodePost = 0;
    size_t failEncodePoll = 0;
    size_t failDecode = 0;
    size_t decodeLimit = 2;
};

} // namespace mocks

#endif
