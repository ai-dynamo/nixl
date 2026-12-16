#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


# shellcheck disable=SC1091
. "$(dirname "$0")/../.ci/scripts/common.sh"

set -e
set -x
ulimit -c unlimited

# Parse commandline arguments with first argument being the install directory.
INSTALL_DIR=$1

if [ -z "$INSTALL_DIR" ]; then
    echo "Usage: $0 <install_dir>"
    exit 1
fi

ARCH=$(uname -m)
[ "$ARCH" = "arm64" ] && ARCH="aarch64"


export PATH=$HOME/.cargo/bin:$PATH

which cargo

cargo --version

export LD_LIBRARY_PATH=${INSTALL_DIR}/lib:${INSTALL_DIR}/lib/$ARCH-linux-gnu:${INSTALL_DIR}/lib/$ARCH-linux-gnu/plugins:/usr/local/lib:${INSTALL_DIR}/lib64:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs:/usr/local/cuda/lib64:/usr/local/cuda-13.0/compat:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib.real:$LD_LIBRARY_PATH
export CPATH=${INSTALL_DIR}/include:$CPATH
export PATH=${INSTALL_DIR}/bin:$PATH
export PKG_CONFIG_PATH=${INSTALL_DIR}/lib64/pkgconfig:${INSTALL_DIR}/lib:${UCX_INSTALL_DIR}/lib/pkgconfig:${INSTALL_DIR}/lib/$ARCH-linux-gnu/pkgconfig:$PKG_CONFIG_PATH
export NIXL_PLUGIN_DIR=${INSTALL_DIR}/lib/$ARCH-linux-gnu/plugins
export NIXL_PREFIX=${INSTALL_DIR}
export NIXL_NO_STUBS_FALLBACK=1

ETCD_PID=""
RUST_TMPDIR=""

cleanup() {
    stop_process "${ETCD_PID}"
    if [ -n "${RUST_TMPDIR}" ]; then
        rm -rf "${RUST_TMPDIR}"
    fi
}
trap cleanup EXIT

start_etcd_server "/nixl/rust_ci"

# Run native Rust unit and integration tests in parallel
cargo test --jobs "$NPROC"

# Test that stubs and real wrapper defined APIs / symbols match
RUST_TMPDIR=$(mktemp -d /tmp/nixl-rust-symbols-XXXXXX)
g++ -std=c++20 -c ./src/bindings/rust/wrapper.cpp -o "${RUST_TMPDIR}/wrapper.o" -I ./src/api/cpp/
g++ -std=c++20 -c ./src/bindings/rust/stubs.cpp -o "${RUST_TMPDIR}/stubs.o"

nm -C --defined-only "${RUST_TMPDIR}/wrapper.o" | awk '$2 ~ /^T$/ {print $3}' | sort > "${RUST_TMPDIR}/wrapper_symbols.txt"
nm -C --defined-only "${RUST_TMPDIR}/stubs.o" | awk '$2 ~ /^T$/ {print $3}' | grep -v nixl_capi_stub_abort | sort > "${RUST_TMPDIR}/stubs_symbols.txt"
diff_status=0
diff "${RUST_TMPDIR}/wrapper_symbols.txt" "${RUST_TMPDIR}/stubs_symbols.txt" || diff_status=$?
rm -rf "${RUST_TMPDIR}"
RUST_TMPDIR=""

if [ "$diff_status" -ne 0 ]; then
    echo "Stubs API and wrapper API differ" >&2
    exit 1
else
    echo "Stubs API and wrapper API match"
fi

# Run Tier-0 pure-CPU stub-api tests and clippy lints
cargo test --jobs "$NPROC" --features stub-api
if cargo clippy --version >/dev/null 2>&1; then
    cargo clippy --jobs "$NPROC" --features stub-api --all-targets -- -D warnings
else
    echo "WARNING: cargo clippy not installed; skipping clippy check" >&2
fi

cargo package

