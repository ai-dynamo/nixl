#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Run the Python test modules against the installed `nixl.ssd_pooling` (a NIXL wheel or install
# built by contrib/build-wheel.sh --build-ssd-pooling; tests/python_build_runner.py).
# Usage: tools/run_py_tests.sh <test module>...   e.g. test_api
# Use module.Class.test names as modules to select tests.
# Env: PYTHON (default python3), NIXL_PREFIX (the NIXL the peer_process example is built against),
# SKIP_BUILD=1 to reuse the last peer_process build.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
py="${PYTHON:-python3}"
target="${CARGO_TARGET_DIR:-$repo/target}"
if [ "${SKIP_BUILD:-0}" != 1 ]; then
  (cd "$repo" && cargo build --release -p ssd_pooling --examples >/dev/null)
fi
# The peer processes of the tests are the `peer_process` example.
export NIXL_SSD_POOLING_PEER_PROCESS="${NIXL_SSD_POOLING_PEER_PROCESS:-$target/release/examples/peer_process}"
export PYTHONPATH="$repo/tests${PYTHONPATH:+:$PYTHONPATH}"
# NIXL exports its vendored absl symbols from several libraries, so a contended NIXL mutex (several
# per-NIC UCX contexts plus G3 initialization) can crash in GraphCycles::Ptr. Preloading one NIXL
# library pins every binding to one copy (docs/environment.md): the one the processes load, that
# of LD_LIBRARY_PATH (a NIXL install, which wins over the wheel's runpath) or else the wheel's.
if [ -z "${LD_PRELOAD:-}" ]; then
  nixl_common=""
  IFS=: read -r -a lib_dirs <<<"${LD_LIBRARY_PATH:-}"
  for d in "${lib_dirs[@]}"; do
    if [ -f "$d/libnixl_common.so" ]; then nixl_common="$d/libnixl_common.so"; break; fi
  done
  if [ -z "$nixl_common" ]; then
    nixl_common="$("$py" - <<'PY'
import importlib.util
import pathlib

spec = importlib.util.find_spec("nixl_cu13")
if spec is not None and spec.origin:
    print(pathlib.Path(spec.origin).parent.parent / ".nixl_cu13.mesonpy.libs" / "libnixl_common.so")
PY
)"
  fi
  if [ -n "$nixl_common" ] && [ -f "$nixl_common" ]; then
    export LD_PRELOAD="$nixl_common"
  fi
fi
"$py" "$repo/tests/python_build_runner.py" "$@"
