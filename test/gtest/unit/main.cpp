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
#include <gtest/gtest.h>
#include <sstream>
#include <string>
#include <string_view>

#include "common.h"
#include "plugin_manager.h"

namespace gtest {

namespace {

    void
    ParseArguments(int argc, char **argv) {
        constexpr std::string_view kPluginDirsPrefix = "--tests_plugin_dirs=";
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg.rfind(kPluginDirsPrefix, 0) != 0) {
                continue;
            }
            std::istringstream stream(std::string(arg.substr(kPluginDirsPrefix.size())));
            std::string dir;
            while (std::getline(stream, dir, ',')) {
                if (!dir.empty()) {
                    nixlPluginManager::getInstance().addPluginDirectory(dir);
                }
            }
        }
    }

} // namespace

int
RunTests(int argc, char **argv) {
    testing::InitGoogleTest(&argc, argv);
    maybeEnableTapOutput(argc, argv);
    ParseArguments(argc, argv);
    return RUN_ALL_TESTS();
}

} // namespace gtest

int
main(int argc, char **argv) {
    return gtest::RunTests(argc, argv);
}
