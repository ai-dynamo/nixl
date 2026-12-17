#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
if [[ $# -gt 1 || ( $# -eq 1 && ${1:-} != --skip-workspace-checks ) ]]; then
    echo "Usage: $0 [--skip-workspace-checks]" >&2
    exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export RUSTUP_TOOLCHAIN=1.95.0
export CARGO_TARGET_DIR="$(realpath -m "${CARGO_TARGET_DIR:-$PWD/target}")" CARGO_BUILD_JOBS=1
mkdir -p "$CARGO_TARGET_DIR/verification/python-bindings"
binding_run=$(mktemp -d "$CARGO_TARGET_DIR/verification/python-bindings/run.XXXXXX")
bash scripts/test-python-msrv.sh "$@" "$binding_run"
binding_tools="${NIXL_STORE_BUILD_VENV:-$CARGO_TARGET_DIR/python312-build-venv}/bin"
if [ "$#" -eq 0 ]; then
    cargo fmt -- --check
fi
cargo clippy --locked --features python -p nixl-store-python-bindings --all-targets -- -D warnings
"$binding_tools/ruff" check python
"$binding_tools/ruff" format --check python
bash -n scripts/test-python-bindings.sh scripts/test-python-msrv.sh scripts/test-python-e2e.sh
"$binding_tools/python" python/verify_wheel.py "$CARGO_TARGET_DIR" "$binding_run"
