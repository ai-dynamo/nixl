#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Run the etcd end-to-end scripts (tests/test_e2e_etcd.py, test_e2e_placement.py) with the
# `e2e_client` example and the cargo-built extension module.
# Usage: tools/run_e2e.sh [test_e2e_etcd.py test_e2e_placement.py]
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
py="${PYTHON:-python3}"
target="${CARGO_TARGET_DIR:-$repo/target}"
(cd "$repo" && cargo build --release -p ssd_pooling --examples >/dev/null)
client="$target/release/examples/e2e_client"
export PYTHONPATH="$repo/tests${PYTHONPATH:+:$PYTHONPATH}"
for t in "${@:-test_e2e_etcd.py test_e2e_placement.py}"; do
  for f in $t; do
    echo "== $f"
    "$py" "$repo/tests/$f" "$client"
  done
done
