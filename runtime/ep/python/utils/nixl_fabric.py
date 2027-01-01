# SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT AND Apache-2.0

"""Discover NVLink domains from fabric enrollment or pairwise P2P evidence, resolving GPUs by UUID."""

import ctypes
import uuid
from pathlib import Path

# Public NVML constant
_NVML_GPU_FABRIC_STATE_COMPLETED = 3
# Fixed marker of `emulated_fabric_record` records
_EMULATED_CLUSTER_UUID = "emulated"


def _gpu_uuid(value):
    if isinstance(value, bytes):
        value = value.decode("ascii")
    if not isinstance(value, str) or not value.startswith("GPU-"):
        raise ValueError(f"Expected a full GPU UUID; MIG is unsupported: {value!r}")
    return "GPU-" + str(uuid.UUID(value[4:]))


def _fabric_info(pynvml, handle):
    # The NVML fabric info of a GPU, or None when the driver or the binding predates the fabric API
    unavailable = (pynvml.NVMLError_NotSupported, pynvml.NVMLError_FunctionNotFound)
    query = getattr(pynvml, "nvmlDeviceGetGpuFabricInfoV", None)
    info_type = getattr(pynvml, "c_nvmlGpuFabricInfo_v2_t", None)
    if query is None or info_type is None:
        return None
    info = info_type()
    try:
        query(handle, ctypes.byref(info))
    except unavailable:
        return None
    return info


def _fabric_handle_supported(device_idx):
    # The CUDA driver attribute `HANDLE_TYPE_FABRIC_SUPPORTED`, read by the extension (no driver binding of our own)
    from .. import _C

    return bool(_C.is_fabric_handle_supported(device_idx))


def _validate_fabric_record(record):
    """Require one completed fabric enrollment."""
    if (
        record["state"] != _NVML_GPU_FABRIC_STATE_COMPLETED
        or record["status"] != 0
        or not record["handle_supported"]
    ):
        raise ValueError(
            f"Fabric registration incomplete, failed or unsupported: {record!r}"
        )


def _device_identity():
    """The current CUDA device's index and UUID, and the host's boot id."""
    import torch

    device_idx = torch.cuda.current_device()
    raw_uuid = bytes(torch.cuda.get_device_properties(device_idx).uuid.bytes)
    device_uuid = "GPU-" + str(uuid.UUID(bytes=raw_uuid))
    host_id = str(
        uuid.UUID(Path("/proc/sys/kernel/random/boot_id").read_text().strip())
    )
    return device_idx, device_uuid, host_id


def inspect_fabric_device():
    """Inspect the current CUDA device: its UUID, the host's boot id, its NVLink P2P peers (NVML) and, when enrolled,
    its fabric clique. Without the NVML fabric API a domain spanning hosts is seen as per-host domains.
    """
    import pynvml

    device_idx, device_uuid, host_id = _device_identity()
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByUUID(device_uuid)
        if pynvml.nvmlDeviceIsMigDeviceHandle(handle):
            raise ValueError("MIG is unsupported for NVLink domain discovery")
        fabric = None
        info = _fabric_info(pynvml, handle)
        if info is not None:
            cluster = bytes(info.clusterUuid)
            # A zero cluster means this GPU is not enrolled in a fabric; a partial enrollment fails closed below
            if any(cluster):
                fabric = dict(
                    cluster_uuid=cluster.hex(),
                    clique_id=int(info.cliqueId),
                    state=int(info.state),
                    status=int(info.status),
                    handle_supported=_fabric_handle_supported(device_idx),
                )
        # A completed fabric clique proves the connectivity; local P2P enumeration is the fallback only
        peers = []
        if fabric is None:
            for ordinal in range(pynvml.nvmlDeviceGetCount()):
                # A device this rank cannot query (another job's GPU) is not a peer and must not fail the probe
                try:
                    other = pynvml.nvmlDeviceGetHandleByIndex(ordinal)
                    other_uuid = _gpu_uuid(pynvml.nvmlDeviceGetUUID(other))
                    if other_uuid == device_uuid:
                        continue
                    status = pynvml.nvmlDeviceGetP2PStatus(
                        handle, other, pynvml.NVML_P2P_CAPS_INDEX_NVLINK
                    )
                except (pynvml.NVMLError, ValueError):
                    continue
                if status == pynvml.NVML_P2P_STATUS_OK:
                    peers.append(other_uuid)
        return dict(
            gpu_uuid=device_uuid,
            host_id=host_id,
            nvlink_peers=sorted(peers),
            fabric=fabric,
        )
    finally:
        pynvml.nvmlShutdown()


def emulated_fabric_record(domain):
    """The current CUDA device's record in emulated NVLink domain `domain`, for testing on one node."""
    _, device_uuid, host_id = _device_identity()
    return dict(
        gpu_uuid=device_uuid,
        host_id=host_id,
        nvlink_peers=[],
        fabric=dict(
            cluster_uuid=_EMULATED_CLUSTER_UUID,
            clique_id=domain,
            state=_NVML_GPU_FABRIC_STATE_COMPLETED,
            status=0,
            handle_supported=True,
        ),
    )


def _is_emulated(record):
    return (
        record["fabric"] is not None
        and record["fabric"]["cluster_uuid"] == _EMULATED_CLUSTER_UUID
    )


def _fabric_links(records):
    if not records:
        raise ValueError("No GPU records supplied for topology discovery")
    kinds = {_is_emulated(r) for r in records.values() if not r.get("error")}
    if len(kinds) > 1:
        raise ValueError("Emulated and physical NVLink domains cannot be mixed")
    identities = set()
    for rank, record in records.items():
        if record.get("error"):
            raise ValueError(f"Failed fabric evidence at rank {rank}: {record!r}")
        identity = record["gpu_uuid"]
        if identity in identities:
            raise ValueError(f"Duplicate GPU identity at rank {rank}")
        identities.add(identity)
        if record["fabric"] is not None:
            try:
                _validate_fabric_record(record["fabric"])
            except ValueError as e:
                raise ValueError(f"Fabric evidence at rank {rank}: {e}") from None

    def linked(a, b):
        left, right = records[a], records[b]
        lf, rf = left["fabric"], right["fabric"]
        if lf is not None or rf is not None:
            return (
                lf is not None
                and rf is not None
                and (lf["cluster_uuid"], lf["clique_id"])
                == (rf["cluster_uuid"], rf["clique_id"])
            )
        if left["host_id"] != right["host_id"]:
            return False
        forward = right["gpu_uuid"] in left["nvlink_peers"]
        reverse = left["gpu_uuid"] in right["nvlink_peers"]
        if forward != reverse:
            raise ValueError(f"Asymmetric NVLink evidence between ranks {a} and {b}")
        return forward and reverse

    return linked


def _physical_domains(records, linked):
    ranks = sorted(records)
    adjacency = {rank: {rank} for rank in ranks}
    for index, i in enumerate(ranks):
        for j in ranks[:index]:
            if linked(i, j):
                adjacency[i].add(j)
                adjacency[j].add(i)
    unseen, domains = set(ranks), []
    while unseen:
        first = min(unseen)
        domain = adjacency[first]
        if any(adjacency[i] != domain for i in domain):
            raise ValueError(
                f"Ranks {sorted(domain)} lack complete pairwise NVLink evidence"
            )
        ordered = sorted(domain)
        unseen.difference_update(domain)
        domains.append(ordered)
    return domains


def group_fabric_records(records):
    """Group world-rank-keyed GPU records into physical NVLink cliques."""
    return _physical_domains(records, _fabric_links(records))


def _validate_fabric_records(records, requested_scaleup=None):
    """Validate declared contiguous domains or infer uniform, rank-contiguous domains for group-based tests."""
    if requested_scaleup is not None and (
        type(requested_scaleup) is not int
        or requested_scaleup <= 0
        or len(records) % requested_scaleup
    ):
        raise ValueError(
            "Requested scale-up size must be positive and divide the cohort size"
        )
    records = dict(enumerate(records))
    linked = _fabric_links(records)
    if requested_scaleup is not None:
        for first in range(0, len(records), requested_scaleup):
            for i in range(first, first + requested_scaleup):
                for j in range(first, i):
                    if not linked(i, j):
                        raise ValueError(
                            f"Declared scale-up domain [{first}, {first + requested_scaleup}) "
                            f"lacks NVLink connectivity between cohort ranks {j} and {i}"
                        )
        return len(records) // requested_scaleup, requested_scaleup

    domains = _physical_domains(records, linked)
    for domain in domains:
        if domain != list(range(domain[0], domain[0] + len(domain))):
            raise ValueError(
                f"NVLink domain {domain} is not contiguous in cohort rank order"
            )
    sizes = {len(domain) for domain in domains}
    if len(sizes) != 1:
        raise ValueError(
            f"Nonuniform NVLink domain sizes {[len(d) for d in domains]}: "
            "the cohort must be whole domains of one size"
        )
    scaleup = sizes.pop()
    return len(domains), scaleup
