# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native NIXL device operations for CuTe kernels; host setup stays in NIXL.

Submission never adds a completion loop, fence, allocation, or kernel launch.
Handles are from prep_mem_view(); request addresses refer to caller-owned GPU
storage. Bitcode is loaded from the CUDA backend selected by nixl.
"""

from pathlib import Path

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass.cutlass_dsl import CuTeDSL
except ModuleNotFoundError as exc:
    if exc.name != "cutlass":
        raise
    raise ImportError("nixl.cute requires CuTe DSL; install nixl[cute]") from exc

from nixl import _bindings
from nixl._bindings import nixl_gpu_level_t, nixl_status_t

THREAD = int(nixl_gpu_level_t.THREAD)
WARP = int(nixl_gpu_level_t.WARP)
BLOCK = int(nixl_gpu_level_t.BLOCK)
SUCCESS = int(nixl_status_t.NIXL_SUCCESS)
IN_PROGRESS = int(nixl_status_t.NIXL_IN_PROG)
DEFER = _bindings.NIXL_GPU_DEFER
REQUEST_BYTES = _bindings.NIXL_GPU_REQUEST_BYTES
_libdir = Path(_bindings.__file__).parent / "lib"
_bitcodes = {
    path.stem.removeprefix("libnixl_device_"): cute.BitCode(str(path))
    for path in _libdir.glob("libnixl_device_sm_*.bc")
}
if not _bitcodes:
    raise ImportError(
        f"NIXL CuTe bitcode is missing from {_libdir}. "
        "Rebuild this NIXL backend with -Dbuild_cute=true."
    )


def _extern(signature):
    """Select the native symbol's bitcode when CuTe traces a kernel."""
    variants = {
        sm: cute.extern(signature, name="cute_nixl" + signature.__name__, source=source)
        for sm, source in _bitcodes.items()
    }

    def emit(*args):
        # CuTe 4.5.1 exposes the compile target through its private DSL context.
        arch = CuTeDSL._get_dsl().get_arch_enum()
        # Architecture-specific kernels (e.g. sm_90a) can link the base sm_90 shim.
        sm = f"sm_{arch.major}{arch.minor}"
        if sm not in variants:
            raise ValueError(
                f"No NIXL CuTe bitcode for {arch} in {_libdir}. "
                f"Available targets: {', '.join(sorted(variants))}."
            )
        return variants[sm](*args)

    return emit


@_extern
def _put(
    local: cutlass.Uint64,
    remote: cutlass.Uint64,
    size: cutlass.Uint64,
    local_index: cutlass.Uint64,
    remote_index: cutlass.Uint64,
    local_offset: cutlass.Uint64,
    remote_offset: cutlass.Uint64,
    channel: cutlass.Uint32,
    flags: cutlass.Uint64,
    request: cutlass.Uint64,
    level: cutlass.Int32,
) -> cutlass.Int32:
    pass


@_extern
def _atomic_add(
    value: cutlass.Uint64,
    remote: cutlass.Uint64,
    index: cutlass.Uint64,
    offset: cutlass.Uint64,
    channel: cutlass.Uint32,
    flags: cutlass.Uint64,
    request: cutlass.Uint64,
    level: cutlass.Int32,
) -> cutlass.Int32:
    pass


@_extern
def _flush(
    remote: cutlass.Uint64,
    channel: cutlass.Uint32,
    request: cutlass.Uint64,
    level: cutlass.Int32,
) -> cutlass.Int32:
    pass


@_extern
def _get_xfer_status(request: cutlass.Uint64, level: cutlass.Int32) -> cutlass.Int32:
    pass


def _status(value):
    # CuTe 4.5.1 may cache extern results as signless i32; preserve native errors.
    return cutlass.Uint32(value).bitcast(cutlass.Int32)


def put(
    local,
    remote,
    size,
    request=0,
    *,
    local_index=0,
    remote_index=0,
    local_offset=0,
    remote_offset=0,
    channel=0,
    flags=0,
    level=THREAD,
):
    """Submit nixlPut and return its status unchanged.

    Args:
        local: Local memory-view handle.
        remote: Remote memory-view handle.
        size: Bytes to transfer.
        request: GPU request address, or zero to pass a native null request
            (not a blocking-mode selector).

    Other arguments directly select native descriptors, byte offsets, channel,
    flags and cooperation level. Keep the buffers/views/request alive until the
    operation completes. DEFER permits, but does not guarantee, deferral.
    Cooperating threads share one request, aligned to 16 bytes. Independent
    operations need separate requests until completion. A completed request
    can be reused without clearing it.
    """
    return _status(
        _put(
            cutlass.Uint64(local),
            cutlass.Uint64(remote),
            cutlass.Uint64(size),
            cutlass.Uint64(local_index),
            cutlass.Uint64(remote_index),
            cutlass.Uint64(local_offset),
            cutlass.Uint64(remote_offset),
            cutlass.Uint32(channel),
            cutlass.Uint64(flags),
            cutlass.Uint64(request),
            cutlass.Int32(level),
        )
    )


def atomic_add(
    value, remote, request=0, *, index=0, offset=0, channel=0, flags=0, level=THREAD
):
    """Submit native nixlAtomicAdd to a remote uint64 counter.

    Offset is in bytes. Request ownership and cooperation follow put(). There
    is no wrapper fence or wait; use the native ordering contract, including
    publication of writes made by cooperating producer threads.
    """
    return _status(
        _atomic_add(
            cutlass.Uint64(value),
            cutlass.Uint64(remote),
            cutlass.Uint64(index),
            cutlass.Uint64(offset),
            cutlass.Uint32(channel),
            cutlass.Uint64(flags),
            cutlass.Uint64(request),
            cutlass.Int32(level),
        )
    )


def flush(remote, request, *, channel=0, level=THREAD):
    """Post an async flush of prior operations on this remote view's channel.

    Returns the native status (SUCCESS, IN_PROGRESS, or an error such as
    NIXL_ERR_NOT_SUPPORTED). Poll request with get_xfer_status() while
    IN_PROGRESS. A zero request returns NIXL_ERR_INVALID_PARAM.
    """
    return _status(
        _flush(
            cutlass.Uint64(remote),
            cutlass.Uint32(channel),
            cutlass.Uint64(request),
            cutlass.Int32(level),
        )
    )


def get_xfer_status(request, *, level=THREAD):
    """Perform one native progress poll on a nonzero, in-progress request.

    Poll at the submission's cooperation level while the request is IN_PROGRESS.
    Lanes can observe completion at different times. Broadcast one lane's status
    before using it to decide whether the group polls again or submits more work.
    A zero request returns NIXL_ERR_INVALID_PARAM.
    """
    return _status(_get_xfer_status(cutlass.Uint64(request), cutlass.Int32(level)))
