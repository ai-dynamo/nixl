# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import sys as _sys

from . import _bindings as _bindings  # type: ignore[attr-defined]
from ._api import (
    DEFAULT_COMM_PORT,
    nixl_agent,
    nixl_agent_config,
    nixl_backend_handle,
    nixl_completion_monitor,
    nixl_notification_monitor,
    nixl_prepped_dlist_handle,
    nixl_thread_sync_t,
    nixl_xfer_handle,
)

__all__ = [
    # Constants
    "DEFAULT_COMM_PORT",
    # Main classes
    "nixl_agent",
    "nixl_agent_config",
    "nixl_backend_handle",
    "nixl_completion_monitor",
    "nixl_notification_monitor",
    "nixl_prepped_dlist_handle",
    "nixl_thread_sync_t",
    "nixl_xfer_handle",
]

if hasattr(_bindings, "_operations_bindings"):
    from . import _operations_api
    from ._operations_api import (  # noqa: F401
        NIXL_XFER_TRACK_ERRORS,
        NIXL_XFER_TRACK_SUCCESSES,
        backendSpecificCfg,
        nixl_operations_agent,
        nixl_operations_agent_config,
        nixl_operations_prepped_dlist_handle,
        nixl_operations_xfer_handle,
        nixlXferEntryEvent,
        opCompressLossless,
        opCompressLossy,
        opDecompressLossless,
        opDecompressLossy,
        opElement,
        opXfer,
    )

    _operations_bindings = _bindings._operations_bindings
    _sys.modules[f"{__name__}._operations_bindings"] = _operations_bindings
    __all__ += _operations_api.__all__
