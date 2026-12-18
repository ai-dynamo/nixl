#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Install the NIXL wheels (backend + meta) into a fresh virtual environment and run a store/load
# round trip with a clean environment: no LD_LIBRARY_PATH, NIXL_PLUGIN_DIR, NIXL_PREFIX or
# PYTHONPATH, no other NIXL on the Python path. The test fails if libnixl, the NIXL plugins
# or UCX are loaded from anywhere but the wheel, or if the plugins are not in the plugins/
# directory next to the libnixl of the wheel.
#
# Usage: tools/smoke_wheel.sh <directory with nixl_cu*-*.whl and nixl-*.whl>
# Env:   PYTHON  interpreter whose version the wheel was built for (default: python3)
set -euo pipefail

wheels="$(realpath "${1:?usage: smoke_wheel.sh <wheel directory>}")"
py="${PYTHON:-python3}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
shopt -s nullglob
backend=("$wheels"/nixl_cu*-*.whl)
meta=("$wheels"/nixl-*.whl)
[[ ${#backend[@]} -eq 1 && ${#meta[@]} -eq 1 ]] ||
    { echo "smoke_wheel: need one nixl_cu*-*.whl and one nixl-*.whl in $wheels" >&2; exit 1; }

venv="$(mktemp -d)"
trap 'rm -rf "$venv"' EXIT
"$py" -m venv "$venv"
vpy="$venv/bin/python"
# numpy: the dependency of the backend wheel the tests use. torch is not needed (--no-deps).
"$vpy" -m pip install -q --no-deps "${backend[0]}" "${meta[0]}"
"$vpy" -m pip install -q numpy
clean=(env -u LD_LIBRARY_PATH -u NIXL_PLUGIN_DIR -u NIXL_PREFIX -u PYTHONPATH -u LD_PRELOAD)

"${clean[@]}" "$vpy" - <<'PY'
import os
import tempfile
import sysconfig

import nixl.ssd_pooling as sp
import nixl_cu13.ssd_pooling as backend

assert sp.Agent is backend.Agent, "nixl.ssd_pooling.Agent is not the backend's"

site = os.path.realpath(sysconfig.get_paths()["purelib"])
block = 4096
with tempfile.TemporaryDirectory() as tmp:
    # An Agent with a disk: loads the NIXL POSIX plugin and the UCX plugin.
    agent = sp.Agent(
        {
            "name": "smoke",
            "disks": [
                {
                    "path": os.path.join(tmp, "disk.bin"),
                    "create": True,
                    "capacity_bytes": 16 << 20,
                    "unit_bytes": block,
                }
            ],
        }
    )
    agent.close("CLEAN")

maps = sorted(
    {
        os.path.realpath(line.split()[-1])
        for line in open("/proc/self/maps")
        if line.split()[-1].startswith("/")
    }
)
interesting = [
    p
    for p in maps
    if any(
        key in os.path.basename(p)
        for key in ("libnixl", "libplugin_", "libucp", "libucs", "libuct", "libucm", "libserdes", "libstream", "_native")
    )
]
print("\n".join(interesting))
outside = [p for p in interesting if not p.startswith(site + os.sep)]
assert not outside, f"loaded from outside the wheel ({site}): {outside}"
natives = [p for p in interesting if os.path.basename(p).startswith("_native")]
assert any("ssd_pooling" in p for p in natives), "ssd_pooling _native not loaded from the wheel"
libnixl = [p for p in interesting if os.path.basename(p).startswith("libnixl.")]
assert libnixl, "libnixl not loaded"
plugins = [p for p in interesting if os.path.basename(p).startswith("libplugin_")]
names = {os.path.basename(p) for p in plugins}
assert {"libplugin_POSIX.so", "libplugin_UCX.so"} <= names, f"plugins loaded: {sorted(names)}"
plugin_roots = {os.path.dirname(os.path.dirname(p)) for p in plugins}
assert plugin_roots == {os.path.dirname(libnixl[0])}, (
    f"plugins {plugin_roots} are not next to libnixl {libnixl}"
)
assert len(set(libnixl)) == 1, f"several libnixl: {libnixl}"
print("OK: libnixl, plugins, UCX and _native all come from", site)
PY

cd "$here/tests"
"${clean[@]}" NIXL_SSD_POOLING_ISOLATED_TESTS=1 "$vpy" -m unittest -v test_store_load.StoreLoadTest
