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

if [ -n "$VIRTUAL_ENV" ] && grep -q '^uv =' "$VIRTUAL_ENV/pyvenv.cfg" 2>/dev/null; then
    pip3="uv pip"
else
    pip3="python3 -m pip"
fi

if [ -n "$INSTALL_DIR" ]
then
    ARCH=$(uname -m)
    [ "$ARCH" = "arm64" ] && ARCH="aarch64"

    export LD_LIBRARY_PATH=${INSTALL_DIR}/lib:${INSTALL_DIR}/lib/$ARCH-linux-gnu:${INSTALL_DIR}/lib/$ARCH-linux-gnu/plugins:/usr/local/lib:$LD_LIBRARY_PATH
    export CPATH=${INSTALL_DIR}/include::$CPATH
    export PATH=${INSTALL_DIR}/bin:$PATH
    export PKG_CONFIG_PATH=${INSTALL_DIR}/lib/pkgconfig:$PKG_CONFIG_PATH
    export NIXL_PLUGIN_DIR=${INSTALL_DIR}/lib/$ARCH-linux-gnu/plugins
    export NIXL_PREFIX=${INSTALL_DIR}
    # Raise exceptions for logging errors
    export NIXL_DEBUG_LOGGING=yes

    # The install below uses --no-build-isolation, so pip does not provision
    # [build-system].requires itself.
    # --ignore-installed: the distro-packaged copies have no pip RECORD and cannot be uninstalled.
    $pip3 install --break-system-packages --upgrade --ignore-installed meson meson-python pybind11 patchelf pyYAML click tabulate auditwheel tomlkit 'setuptools>=80.9.0'
    if command -v nvcc >/dev/null 2>&1; then
        cuda_major=$(nvcc --version | grep -oP 'release \K[0-9]+')
        if [ "$cuda_major" != "13" ]; then
            echo "Error: NIXL requires CUDA 13, found CUDA $cuda_major"; exit 1
        fi
        ./contrib/tomlutil.py --wheel-name nixl-cu13 pyproject.toml
    elif [ "${HAS_GPU}" = "true" ]; then
        echo "Error: HAS_GPU=true but nvcc not found in PATH" >&2
        exit 1
    fi
    # Control ninja parallelism during pip build to prevent OOM (NPROC from common.sh)
    $pip3 install --break-system-packages --no-build-isolation --config-settings=compile-args="-j${NPROC}" .
    if compgen -G "dist/nixl-*none-any.whl" >/dev/null; then
        $pip3 install --break-system-packages dist/nixl-*none-any.whl
    fi
fi

# Install test dependencies
$pip3 install --break-system-packages pytest pytest-timeout zmq

PYTEST_PARALLEL_ARGS=()
if python3 -c "import xdist" 2>/dev/null || \
    $pip3 install --break-system-packages pytest-xdist; then
    PYTEST_PARALLEL_ARGS=(-n "${NPROC}")
else
    echo "WARNING: pytest-xdist unavailable; falling back to serial pytest"
fi

ETCD_PID=""
TARGET_PID=""
TARGET_LOG=""
TELEMETRY_READER_PID=""
TELEMETRY_DIR=""

cleanup() {
    stop_process "${TELEMETRY_READER_PID}"
    stop_process "${TARGET_PID}"
    stop_process "${ETCD_PID}"
    if [ -n "${TARGET_LOG}" ]; then
        rm -f "${TARGET_LOG}"
    fi
    if [ -n "${TELEMETRY_DIR}" ]; then
        rm -rf "${TELEMETRY_DIR}"
    fi
}
trap cleanup EXIT

start_etcd_server "/nixl/python_ci"

echo "==== Running python tests ===="
pytest -s "${PYTEST_PARALLEL_ARGS[@]}" test/python

if $TEST_LIBFABRIC ; then
    cat /sys/devices/virtual/dmi/id/product_name
    echo "Product Name: $(cat /sys/devices/virtual/dmi/id/product_name)"
    echo "Instance ID: $(curl -s http://169.254.169.254/latest/meta-data/instance-id)"
    # To collect libfabric debug logs, uncomment the following lines
    #export FI_LOG_LEVEL=debug
    #export FI_LOG_PROV=efa
    #export NIXL_LOG_LEVEL=TRACE
    pytest -s "${PYTEST_PARALLEL_ARGS[@]}" test/python --backend LIBFABRIC
fi

python3 test/python/prep_xfer_perf.py list
python3 test/python/prep_xfer_perf.py array

echo "==== Running python examples ===="
cd examples/python
python3 partial_md_example.py --init-port "$(get_next_tcp_port)" --target-port "$(get_next_tcp_port)"
python3 partial_md_example.py --etcd
python3 query_mem_example.py

# Run a two-peers example: starts a target on an OS-assigned port,
# reads the port from the target's NIXL_INFO log line on stderr,
# waits until the TCP port accepts connections, then launches the initiator.
# Extra arguments are passed as env vars to the initiator.
# Usage: run_two_peers <script> [ENV=val ...]
run_two_peers() {
    local script=$1
    shift

    TARGET_LOG=$(mktemp /tmp/nixl-two-peers-XXXXXX.log)

    NIXL_LOG_LEVEL=INFO \
        python3 "$script" --mode="target" --ip=127.0.0.1 --port=0 \
        2> "${TARGET_LOG}" &
    TARGET_PID=$!

    # Poll for the listening port in the target's log
    local port=""
    local timeout_sec=30
    local deadline=$((SECONDS + timeout_sec))
    while true; do
        port=$(awk '/MD listener is listening on port/ { print $NF; exit }' "${TARGET_LOG}")
        if [ -n "${port}" ]; then
            break
        fi
        if ! kill -0 "${TARGET_PID}" 2>/dev/null; then
            echo "ERROR: Target (pid=${TARGET_PID}) exited before reporting port" >&2
            cat "${TARGET_LOG}" >&2 || true
            return 1
        fi
        if [ "${SECONDS}" -ge "${deadline}" ]; then
            echo "ERROR: Target (pid=${TARGET_PID}) failed to report port within ${timeout_sec}s" >&2
            cat "${TARGET_LOG}" >&2 || true
            return 1
        fi
        sleep 0.1
    done

    wait_for_tcp_port 127.0.0.1 "${port}" 30

    env "$@" python3 "$script" --mode="initiator" --ip=127.0.0.1 --port="${port}"
    wait "${TARGET_PID}"
    TARGET_PID=""
    rm -f "${TARGET_LOG}"
    TARGET_LOG=""
}

run_two_peers basic_two_peers.py

# Running telemetry for the last test
TELEMETRY_DIR=$(mktemp -d /tmp/nixl-py-telemetry-XXXXXX)
telemetry_log="${TELEMETRY_DIR}/reader.log"

run_two_peers expanded_two_peers.py \
    NIXL_TELEMETRY_ENABLE=y NIXL_TELEMETRY_DIR="${TELEMETRY_DIR}" NIXL_TELEMETRY_RUN_INTERVAL=10

python3 telemetry_reader.py --telemetry_path "${TELEMETRY_DIR}/initiator" >"${telemetry_log}" 2>&1 &
TELEMETRY_READER_PID=$!
wait_for_telemetry_event "${TELEMETRY_READER_PID}" "${telemetry_log}" 15
kill -s INT "${TELEMETRY_READER_PID}"
wait "${TELEMETRY_READER_PID}" || true
TELEMETRY_READER_PID=""
cat "${telemetry_log}"

echo "==== Python tests done ===="
