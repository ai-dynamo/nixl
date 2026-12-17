#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
test "$(uname -s)" = Linux
CARGO_TARGET_DIR="$(realpath -m "${CARGO_TARGET_DIR:-$PWD/target}")"
export CARGO_TARGET_DIR CARGO_BUILD_JOBS=1
export TMPDIR="${TMPDIR:-$PWD/target/tmp}" PIP_CACHE_DIR="$PWD/target/python-cache"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" target/verification
if ! .venv/bin/python -c 'import sys; sys.exit(sys.prefix == sys.base_prefix)' 2>/dev/null; then
    python3.12 -m venv --clear .venv
fi
export PIP_REQUIRE_VIRTUALENV=1
.venv/bin/python -m pip install -r python/requirements-dev.txt
export PYO3_PYTHON="$PWD/.venv/bin/python"
VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --locked
cargo build --locked -p nixl-store-manager -p nixl-store-nsclient
export NIXL_STORE_E2E_BIN_DIR="$CARGO_TARGET_DIR/debug"
export NIXL_STORE_E2E_LOG_DIR="${NIXL_STORE_E2E_LOG_DIR:-$PWD/target/verification/e2e-runtime}"
# Missing real NIXL/UCX or unexpected service lifecycle results fail this suite.
.venv/bin/python -m pytest python/e2e -q
