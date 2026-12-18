# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NIXL SSD Pooling: tiered SSD object store client (Python bindings over the native Rust agent)."""

import logging
import warnings

from . import _native, _nixl_check
from ._native import live_index_region_bytes, reset_log_levels
from .agent import Agent
from .types import (
    AgentConfig,
    AgentInfo,
    AgentStats,
    BatchResult,
    BufferDescriptor,
    CloseMode,
    DiskCapacity,
    DiskCapacityEntry,
    DiskConfig,
    DiskStatus,
    Endpoint,
    EtcdEndpoint,
    EvictionPolicyConfig,
    IndexRegionDescriptor,
    IndexRegionDevice,
    KeyChangeCallback,
    KeyChangeEvent,
    KeyLookupMethod,
    LocationHints,
    ObjectDescriptor,
    ObjectIdentity,
    ObjectResult,
    PeerDiscoveryMethod,
    PeerDisks,
    PeerInfo,
    PeerState,
    PlacementPolicyConfig,
    PythonMetadataLookup,
    TcpStoreEndpoint,
    TransferHandle,
    TransferMetadata,
    TransferStatus,
    UcxConfig,
    UcxGroupConfig,
    UnreachableDisks,
)

__all__ = [
    "Agent",
    "live_index_region_bytes",
    "reset_log_levels",
    "AgentConfig",
    "AgentInfo",
    "AgentStats",
    "BatchResult",
    "BufferDescriptor",
    "CloseMode",
    "DiskCapacity",
    "DiskCapacityEntry",
    "DiskConfig",
    "DiskStatus",
    "Endpoint",
    "EtcdEndpoint",
    "EvictionPolicyConfig",
    "IndexRegionDescriptor",
    "IndexRegionDevice",
    "KeyChangeCallback",
    "KeyChangeEvent",
    "KeyLookupMethod",
    "LocationHints",
    "ObjectDescriptor",
    "ObjectIdentity",
    "ObjectResult",
    "PeerDiscoveryMethod",
    "PeerDisks",
    "PeerInfo",
    "PeerState",
    "PlacementPolicyConfig",
    "PythonMetadataLookup",
    "TcpStoreEndpoint",
    "TransferHandle",
    "TransferMetadata",
    "TransferStatus",
    "UcxConfig",
    "UcxGroupConfig",
    "UnreachableDisks",
]

# Library convention: without a handler on "ssd_pooling" (nor on the root logger) an opted-in app
# (log_level != "off") would get Python's lastResort stderr output; the NullHandler keeps it
# silent until the app configures logging.
logging.getLogger("ssd_pooling").addHandler(logging.NullHandler())

# The extension and the libnixl.so of the process must come from the same build.
_nixl_mismatch = _nixl_check.verify_nixl(_native.nixl_build_id())
if _nixl_mismatch:
    warnings.warn(_nixl_mismatch, RuntimeWarning, stacklevel=2)
