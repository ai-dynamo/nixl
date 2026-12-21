# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Check coverage of optional methods that C++ allows the forwarder to inherit."""

import re
import sys
from collections import Counter
from pathlib import Path


def class_body(path: str, name: str) -> str:
    source = re.sub(r"//[^\n]*|/\*.*?\*/", "", Path(path).read_text(), flags=re.S)
    match = re.search(rf"\bclass\s+{name}\b[^;{{]*{{(.*?)^}};", source, re.M | re.S)
    if not match:
        sys.exit(f"Cannot locate {name} in {path}")
    return match.group(1)


backend = class_body(sys.argv[1], "nixlBackendEngine")
forwarder = class_body(sys.argv[2], "forwardingEngine")
expected = Counter(re.findall(r"\bvirtual\b[^;{}()]*?\b(\w+)\s*\(", backend))
expected.pop("nixlBackendEngine", None)  # The compiler supplies the destructor.
actual = Counter(re.findall(r"\b(\w+)\s*\([^;{}]*?\)[^;{}]*?\boverride\b", forwarder))
if not expected or sum(expected.values()) + 1 != len(
    re.findall(r"\bvirtual\b", backend)
):
    sys.exit("Cannot identify every virtual method in nixlBackendEngine")
if expected != actual:
    sys.exit(
        f"Forwarding interface mismatch: missing {dict(expected - actual)}, "
        f"unexpected {dict(actual - expected)}"
    )
