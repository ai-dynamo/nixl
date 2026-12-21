# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which NIXL/UCX the benchmark processes load: the pip ``nixl`` wheel's or the container image's.

The container image may have a source-built NIXL/UCX in /opt/nixl-install and puts it on LD_LIBRARY_PATH (with
NIXL_PLUGIN_DIR). This module builds the environment of the benchmark processes accordingly:

- Python (bench_load.py): ``import nixl.ssd_pooling`` imports ``nixl`` first, which loads the wheel's
  libraries; the extension binds to those already loaded copies, whatever LD_LIBRARY_PATH says:
  a Python with the nixl wheel always runs on the wheel's NIXL/UCX. A Python without it uses
  the image's build.
- Native binaries (the `serve` example) do not import the wheel first and load whatever LD_LIBRARY_PATH names
  first. For the pip source the wheel's directory is put first and the image's NIXL is removed.

NIXL_SOURCE selects the source: ``pip`` (the wheel's libraries; an error without the wheel),
``image`` (the image's build) or ``auto`` (default: pip if this Python has the wheel).

Staged next to benchmark/basic/node.py, which imports it.
"""

from __future__ import annotations

import glob
import importlib.machinery
import importlib.util
import os
import sys
from typing import Mapping

CUDA_LIB = "/usr/local/cuda/lib64"


def pip_nixl_libdir(pkg: str | None = None) -> str | None:
    """Library directory of the nixl wheel (libnixl.so, its plugins/), None without it.

    With `pkg` (a directory with the unpacked wheels, put on PYTHONPATH by the caller) that
    directory is searched first: the benchmark runs on the wheels under test, not on the nixl of
    the interpreter.

    The wheels (nixl-cu12, nixl-cu13) keep their libraries in ``.nixl_cuXX.mesonpy.libs`` next to
    the ``nixl`` package; the newest CUDA variant wins if several are installed.
    """
    spec = (
        importlib.machinery.PathFinder.find_spec("nixl", [pkg])
        if pkg
        else importlib.util.find_spec("nixl")
    )
    if spec is None or not spec.origin:
        return None
    site = os.path.dirname(os.path.dirname(spec.origin))
    pattern = os.path.join(site, ".nixl_*.mesonpy.libs")
    for libs in sorted(glob.glob(pattern), reverse=True):
        if os.path.isfile(os.path.join(libs, "libnixl.so")):
            return libs
    return None


def _outside(path: str, prefix: str) -> bool:
    return path != prefix and not path.startswith(prefix.rstrip("/") + "/")


def bench_env(
    environ: Mapping[str, str],
    image_prefix: str,
    multiarch: str,
    pkg: str | None = None,
) -> dict[str, str]:
    """Environment of a benchmark process, per NIXL_SOURCE (see the module docstring)."""
    env = dict(environ)
    source = env.get("NIXL_SOURCE", "auto")
    if source not in ("auto", "pip", "image"):
        raise ValueError(f"NIXL_SOURCE must be auto, pip or image, not {source!r}")
    pip = pip_nixl_libdir(pkg) if source != "image" else None
    if source == "pip" and pip is None:
        raise RuntimeError(
            "NIXL_SOURCE=pip, but this Python has no nixl wheel (pip install nixl)"
        )
    if pip is not None:
        # The wheel's directory first; the image's NIXL/UCX must not shadow it.
        kept = [
            p
            for p in env.get("LD_LIBRARY_PATH", "").split(":")
            if p and _outside(p, image_prefix)
        ]
        env["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys([pip, CUDA_LIB, *kept]))
        env.pop("NIXL_PLUGIN_DIR", None)  # libnixl finds the plugins/ next to itself
        print(f"nixl: pip wheel libraries in {pip}", file=sys.stderr)
        return env
    lib = f"{image_prefix}/lib/{multiarch}"
    if os.path.isdir(lib):
        parts = [lib, f"{image_prefix}/lib", CUDA_LIB]
        if env.get("LD_LIBRARY_PATH"):
            parts.append(env["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys(parts))
        env.setdefault("NIXL_PLUGIN_DIR", lib + "/plugins")
        print(f"nixl: image build in {lib}", file=sys.stderr)
    return env
