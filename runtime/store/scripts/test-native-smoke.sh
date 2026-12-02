#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if [[ $# != 1 ]]; then
    echo "Usage: $0 <NIXL install prefix>" >&2
    exit 2
fi
prefix=$(realpath -e "$1")
ucx_prefix=$(realpath -e "${UCX_INSTALL_DIR:-$prefix}")
multiarch=$(gcc -print-multiarch)

libdir_for() {
    local dir
    for dir in "$1/lib/$multiarch" "$1/lib" "$1/lib64"; do
        if [[ -f "$dir/$2" ]]; then
            echo "$dir"
            return
        fi
    done
    echo "Missing $2 under $1" >&2
    return 1
}

nixl_lib=$(libdir_for "$prefix" libnixl.so)
ucx_lib=$(libdir_for "$ucx_prefix" libucp.so)
export NIXL_PLUGIN_DIR="$nixl_lib/plugins"
if [[ ! -f "$NIXL_PLUGIN_DIR/libplugin_UCX.so" ]]; then
    echo "Missing UCX plugin under $NIXL_PLUGIN_DIR" >&2
    exit 1
fi
export NIXL_PREFIX="$prefix" NIXL_NO_STUBS_FALLBACK=1 NIXL_STORE_REQUIRE_NIXL=1
export NIXL_PLUGIN_UCX_SGL_ENABLE=false
export LD_LIBRARY_PATH="$nixl_lib:$ucx_lib:$NIXL_PLUGIN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PKG_CONFIG_PATH="$nixl_lib/pkgconfig:$ucx_lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"

cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Keep native builds separate from Cargo targets previously built with the stub API.
CARGO_TARGET_DIR="$(realpath -m "${CARGO_TARGET_DIR:-target}/store-native-smoke")"
export CARGO_TARGET_DIR
cargo build --locked -p nixl-store-manager -p nixl-store-nsclient
export NIXL_STORE_E2E_BIN_DIR="$CARGO_TARGET_DIR/debug"

run=$(mktemp -d)
trap 'rm -rf "$run"' EXIT
uv venv --python 3.12 "$run/venv"
python="$run/venv/bin/python"
uv pip install --python "$python" -c python/requirements-dev.txt maturin pytest typing-extensions
"$run/venv/bin/maturin" build --locked --compatibility linux --interpreter "$python" --out "$run/wheels"
uv pip install --python "$python" --no-deps "$run"/wheels/*.whl

export NIXL_STORE_E2E_LOG_DIR="$run/logs"
mkdir -p "$NIXL_STORE_E2E_LOG_DIR"
if ! "$python" -I -m pytest --import-mode=importlib -q python/e2e/test_data.py::test_native_smoke; then
    find "$NIXL_STORE_E2E_LOG_DIR" -name '*.log' -type f -print -exec cat {} \;
    exit 1
fi
