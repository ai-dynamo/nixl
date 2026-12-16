# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NIXL Store bindings over the public Rust Connector."""

from typing import Callable

from ._asyncio import await_future as _await_future
from ._native import (
    BufferRef,
    Connector,
    DestinationState,
    Future,
    GetItem,
    GetResult,
    MemoryType,
    PlacementDescriptor,
    PutItem,
    PutResult,
    SizeResult,
    Status,
    StoreError,
)

# The extension type installs the Python await adapter at import time.
Future.__await__ = _await_future  # type: ignore[method-assign]

CopyFunction = Callable[[BufferRef, BufferRef, int], Status]

__all__ = [
    "CopyFunction",
    "BufferRef",
    "Connector",
    "Future",
    "StoreError",
    "DestinationState",
    "GetResult",
    "MemoryType",
    "PlacementDescriptor",
    "PutResult",
    "PutItem",
    "GetItem",
    "SizeResult",
    "Status",
]
