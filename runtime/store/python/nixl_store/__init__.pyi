# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable as _Callable

from ._native import BufferRef as BufferRef
from ._native import Connector as Connector
from ._native import DestinationState as DestinationState
from ._native import Future as Future
from ._native import GetItem as GetItem
from ._native import GetResult as GetResult
from ._native import MemoryType as MemoryType
from ._native import PlacementDescriptor as PlacementDescriptor
from ._native import PutItem as PutItem
from ._native import PutResult as PutResult
from ._native import SizeResult as SizeResult
from ._native import Status as Status
from ._native import StoreError as StoreError

CopyFunction = _Callable[[BufferRef, BufferRef, int], Status]
