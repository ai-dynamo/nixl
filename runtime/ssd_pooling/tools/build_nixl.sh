#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Build the native NIXL of THIS checkout (libnixl, the POSIX and UCX plugins) and install only
# the libraries and headers, for local cargo runs: nixl-sys (src/bindings/rust) links the install
# through NIXL_PREFIX. contrib/build-wheel.sh --build-ssd-pooling builds the wheels.
# The Python bindings and the wheel are built separately (contrib/build-wheel.sh).
#
# Usage: tools/build_nixl.sh [PREFIX]    (default PREFIX: <repo root>/nixl-install)
# Env:   UCX_PATH   UCX install (default: /opt/nixl-install)
#        BUILD_DIR  meson build directory (default: <repo root>/build-nixl)
#        JOBS       parallel compile jobs (default: nproc)
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
prefix="${1:-$root/nixl-install}"
build="${BUILD_DIR:-$root/build-nixl}"
ucx="${UCX_PATH:-/opt/nixl-install}"
jobs="${JOBS:-$(nproc)}"
mkdir -p "$prefix"
prefix="$(cd -- "$prefix" && pwd)"

# shellcheck disable=SC2054 # commas of meson option values, not array separators
configure=(meson setup "$build" "$root" --prefix="$prefix" --force-fallback-for=absl_base
    -Denable_plugins=POSIX,UCX -Dbuild_tests=false -Dbuild_examples=false -Dwith_trace=false
    -Ducx_path="$ucx")
if [[ -f "$build/build.ninja" ]]; then configure+=(--reconfigure); fi
"${configure[@]}"

# Only the native libraries and plugins: not the Python bindings, not the Rust extension (the
# wheel build builds those into the wheel).
meson compile -C "$build" -j "$jobs" nixl nixl_build file_utils POSIX UCX

# Upstream configures bindings unconditionally; install only the native libraries and headers.
meson introspect "$build" --installed >"$build/native-installed.json"
python3 - "$build/native-installed.json" <<'PY'
import json
import pathlib
import shutil
import sys

for source, destination in json.load(open(sys.argv[1])).items():
    source = pathlib.Path(source)
    destination = pathlib.Path(destination)
    if ("/include/" in str(destination) or ".so" in source.name) and source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        if ".so" in source.name:
            # Meson lists SONAME aliases separately without absolute source paths.
            stem = source.name.split(".so")[0] + ".so"
            for alias in source.parent.glob(stem + "*"):
                if alias.is_symlink():
                    target = destination.parent / alias.name
                    target.unlink(missing_ok=True)
                    target.symlink_to(alias.readlink().name)
PY
echo "NIXL installed in $prefix"
find "$prefix" -name 'lib*.so' | sort
