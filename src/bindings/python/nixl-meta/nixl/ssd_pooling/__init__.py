# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""NIXL SSD Pooling, provided by the selected NIXL backend (see runtime/ssd_pooling)."""

import importlib
import sys
from typing import Any

from .. import _pkg

_impl_name = f"{_pkg.__name__}.ssd_pooling"
try:
    _impl = importlib.import_module(_impl_name)
except ModuleNotFoundError as e:
    if e.name != _impl_name:
        raise
    raise ImportError(
        f"{_pkg.__name__} was built without NIXL SSD Pooling "
        "(build the wheel with contrib/build-wheel.sh --build-ssd-pooling)"
    ) from e

# Make the backend's submodules importable as nixl.ssd_pooling.<name>, as the
# same module objects.
for _sub in ("agent", "types"):
    sys.modules[f"{__name__}.{_sub}"] = importlib.import_module(f"{_impl_name}.{_sub}")

# Expose the public API (nixl.ssd_pooling.Agent, ...).
for _attr in dir(_impl):
    if not _attr.startswith("_"):
        setattr(sys.modules[__name__], _attr, getattr(_impl, _attr))


def __getattr__(name: str) -> Any:
    # Static type checkers: the names above are set dynamically, accept any of them.
    # Unknown names still fail at run time.
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
