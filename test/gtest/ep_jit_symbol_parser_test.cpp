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
#include <gtest/gtest.h>

#include "kernel_symbol_parser.hpp"

namespace {

using nixl::runtime::ep::jit::parse_kernel_symbols;

constexpr char kBarrierSymbol[] =
    "_ZN4nixl7runtime2ep7elastic12barrier_implILb1ELi512ELi4ELl206200000000EEEvPKNS2_"
    "8topology10EPTopologyE";

// These fixtures retain selected rows from both tools' dumps of the same CUBIN.
TEST(EpJitSymbolParserTest, Cuda13085) {
    const auto symbols = parse_kernel_symbols(R"(
symbols:
STT_OBJECT       STB_LOCAL  STV_DEFAULT    __unnamed_1
STT_FUNC         STB_LOCAL  STV_DEFAULT    $__internal_0_$__cuda_sm20_rem_u64
STT_FUNC         STB_GLOBAL STO_ENTRY      _ZN4nixl7runtime2ep7elastic12barrier_implILb1ELi512ELi4ELl206200000000EEEvPKNS2_8topology10EPTopologyE
STT_OBJECT       STB_WEAK   STV_DEFAULT  U .nv.reservedSmem.offset0
STT_?            STB_WEAK   STO_RESERVED_SHARED   __nv_reservedSMEM_offset_0_alias
STT_FUNC         STB_GLOBAL STV_DEFAULT  U vprintf
STT_FUNC         STB_GLOBAL STV_DEFAULT  U __assertfail
)");

    ASSERT_EQ(symbols.size(), 1u);
    EXPECT_EQ(symbols.front(), kBarrierSymbol);
}

TEST(EpJitSymbolParserTest, Cuda13537) {
    const auto symbols = parse_kernel_symbols(R"(
symbols:
OBJECT        LOCAL   DEFAULT    -                                    __unnamed_1
FUNC          LOCAL   DEFAULT    -                                    $__internal_0_$__cuda_sm20_rem_u64
FUNC          GLOBAL  DEFAULT    ENTRY                                _ZN4nixl7runtime2ep7elastic12barrier_implILb1ELi512ELi4ELl206200000000EEEvPKNS2_8topology10EPTopologyE
OBJECT        WEAK    DEFAULT    -                                 U  .nv.reservedSmem.offset0
NOTYPE        WEAK    DEFAULT    RESERVED_SHARED                      __nv_reservedSMEM_offset_0_alias
FUNC          GLOBAL  DEFAULT    -                                 U  vprintf
FUNC          GLOBAL  DEFAULT    -                                 U  __assertfail
)");

    ASSERT_EQ(symbols.size(), 1u);
    EXPECT_EQ(symbols.front(), kBarrierSymbol);
}

TEST(EpJitSymbolParserTest, SkipsEntryMarkedHelper) {
    const auto symbols = parse_kernel_symbols("FUNC GLOBAL DEFAULT ENTRY __instantiate_kernel\n"
                                              "FUNC GLOBAL DEFAULT ENTRY barrier_impl\n");

    ASSERT_EQ(symbols.size(), 1u);
    EXPECT_EQ(symbols.front(), "barrier_impl");
}

} // namespace
