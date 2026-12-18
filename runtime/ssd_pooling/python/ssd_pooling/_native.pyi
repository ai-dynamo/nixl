# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed contract for the compiled extension module (PyO3).

AgentConfig carries the same execution/receive settings, copied UCX configuration,
pipeline_group_bytes and staging_device_numa_nodes map as the public Agent.
UCX grouping, progress and group affinity default on. With grouped=True and no
explicit ucx.groups, per-NIC scheduling selects one context per NIC: an explicit
UCX_NET_DEVICES list of 1-64 unique RDMA device:1 selectors names them, otherwise
automatic discovery selects every active accessible RDMA device (also up to 64),
respecting standard UCX_TLS and UCX_NET_DEVICES restrictions; TCP-only transports
or one NIC use one context. Dispatch is by the fewest cumulative useful payload
bytes, without source-NUMA selection or affinity. Duplicate NICs or more than 64
raise ValueError.
Explicit groups select their named devices and require RDMA enabled by UCX_TLS
when grouped=True, otherwise construction raises RuntimeError. Validation uses
the shared native Agent.
Composite peers need matching context counts; a single-context peer uses child zero.
Private contexts add no Python methods.
"""

from .types import (
    AgentConfig,
    AgentInfo,
    AgentStats,
    BatchResult,
    BufferDescriptor,
    CloseMode,
    DiskCapacityEntry,
    Endpoint,
    IndexRegionDescriptor,
    ObjectDescriptor,
    PeerInfo,
    TransferHandle,
    TransferStatus,
)

def reset_log_levels() -> None: ...

class Agent:
    def __init__(
        self, config: AgentConfig, *, index_region: IndexRegionDescriptor | None = None
    ) -> None: ...
    def register_memory(self, regions: list[BufferDescriptor]) -> None: ...
    def batch_store(
        self, objects: list[ObjectDescriptor], traceparent: str = ""
    ) -> TransferHandle:
        """NIXL transfer errors complete the native I/O and are reported as I/O failures."""
        ...

    def batch_load(
        self, objects: list[ObjectDescriptor], traceparent: str = ""
    ) -> TransferHandle:
        """NIXL transfer errors complete the native I/O and are reported as I/O failures."""
        ...

    def local_contains(self, namespace: str, key: bytes) -> bool | None: ...
    def batch_exists(
        self, objects: list[ObjectDescriptor], traceparent: str = ""
    ) -> TransferHandle: ...
    def batch_delete(
        self, objects: list[ObjectDescriptor], traceparent: str = ""
    ) -> TransferHandle: ...
    def poll(self, handle: TransferHandle) -> TransferStatus: ...
    def get_results(self, handle: TransferHandle) -> BatchResult: ...
    def cancel(self, handle: TransferHandle) -> None: ...
    def release(self, handle: TransferHandle) -> None: ...
    def add_peer(self, owner: str, endpoint: Endpoint) -> None: ...
    def update_peer(self, owner: str, endpoint: Endpoint) -> None: ...
    def remove_peer(self, owner: str) -> None: ...
    def get_peers(self) -> dict[str, PeerInfo]: ...
    def disk_capacity(
        self, peers: list[str] | None = None, timeout_ms: int = 2000
    ) -> dict[str, DiskCapacityEntry]: ...
    def checkpoint(self) -> None:
        """Persist the current local index on every local device and wait for completion.

        Each device captures its own snapshot. Stores still in progress may be absent.
        An agent with no local disks succeeds immediately. Raises an error if any device
        fails to checkpoint (every device does with ephemeral_index), the agent is closing or
        closed, or the call is made from the agent thread (a callback).
        """
        ...

    def close(self, mode: CloseMode) -> None:
        """A close failure raises an error. If shutdown cannot drain or retire native
        resources, keep affected buffers valid until process exit.
        """
        ...

    def info(self) -> AgentInfo: ...
    def stats(self) -> AgentStats: ...

def live_index_region_bytes(data_units: list[int]) -> int: ...
def nixl_build_id() -> str | None:
    """GNU build id of the libnixl.so this module was linked against, if the build recorded it."""
    ...
