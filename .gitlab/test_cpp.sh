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
TEXT_YELLOW="\033[1;33m"
TEXT_CLEAR="\033[0m"

# Parse commandline arguments with first argument being the install directory.
INSTALL_DIR=$1
WORKSPACE_DIR=$(pwd)
PREVDIR=$(dirname "$(readlink -f "$0")")

if [ -z "$INSTALL_DIR" ]; then
    echo "Usage: $0 <install_dir>"
    exit 1
fi

ARCH=$(uname -m)
[ "$ARCH" = "arm64" ] && ARCH="aarch64"

export LD_LIBRARY_PATH=${INSTALL_DIR}/lib:${INSTALL_DIR}/lib/$ARCH-linux-gnu:${INSTALL_DIR}/lib/$ARCH-linux-gnu/plugins:/usr/local/lib:$LD_LIBRARY_PATH

export CPATH=${INSTALL_DIR}/include:$CPATH
export PATH=${INSTALL_DIR}/bin:$PATH
export PKG_CONFIG_PATH=${INSTALL_DIR}/lib/pkgconfig:$PKG_CONFIG_PATH
export NIXL_PLUGIN_DIR=${INSTALL_DIR}/lib/$ARCH-linux-gnu/plugins

echo "==== Show system info ===="
env
nvidia-smi topo -m || true
if $TEST_LIBFABRIC ; then
    ibv_devinfo_out=$(ibv_devinfo 2>&1 || true)
    echo "$ibv_devinfo_out"
    if ! echo "$ibv_devinfo_out" | grep -q "hca_id:"; then
        echo "ERROR: TEST_LIBFABRIC=true but ibv_devinfo found no RDMA/EFA devices" >&2
        exit 1
    fi
else
    ibv_devinfo || true
fi
uname -a || true
cat /sys/devices/virtual/dmi/id/product_name || true

echo "==== NVIDIA Peermem check ===="
if ! lsmod | grep -q nvidia_peermem; then
    echo "nvidia_peermem module not loaded"
fi

if [ -f /sys/kernel/mm/memory_peers/nv_mem/version ]; then
    cat /sys/kernel/mm/memory_peers/nv_mem/version
else
    echo "/sys/kernel/mm/memory_peers/nv_mem/version not found "
fi

if [ -f /sys/module/nvidia_peermem/version ]; then
    cat /sys/module/nvidia_peermem/version
else
    echo "/sys/module/nvidia_peermem/version not found"
fi

if [ -f /sys/module/nv_peer_mem/version ]; then
    cat /sys/module/nv_peer_mem/version
else
    echo "/sys/module/nv_peer_mem/version not found"
fi

ETCD_PID=""
REDIS_PID=""
TELEMETRY_READER_PID=""
TELEMETRY_DIR=""
NIXL_TEST_TARGET_PID=""

cleanup() {
    stop_process "${TELEMETRY_READER_PID}"
    stop_process "${NIXL_TEST_TARGET_PID}"
    stop_process "${REDIS_PID}"
    stop_process "${ETCD_PID}"
    if [ -n "${TELEMETRY_DIR}" ]; then
        rm -rf "${TELEMETRY_DIR}"
    fi
}
trap cleanup EXIT

start_etcd_server "/nixl/cpp_ci"
start_redis_server

nixl_build_dir="${NIXL_BUILD_DIR:-nixl_build}"
case "${nixl_build_dir}" in
    /*) ;;
    *) nixl_build_dir="${WORKSPACE_DIR}/${nixl_build_dir}" ;;
esac

echo "==== Running C++ tests ===="
cd "${INSTALL_DIR}"
./bin/desc_example
./bin/agent_example
./bin/nixl_example
if $TEST_LIBFABRIC ; then
    ./bin/nixl_example LIBFABRIC
    ./bin/libfabric_backend_test
fi
./bin/nixl_etcd_example
./bin/ucx_backend_test

TELEMETRY_DIR=$(mktemp -d /tmp/nixl-telemetry-test-XXXXXX)
telemetry_log="${TELEMETRY_DIR}/reader.log"
NIXL_TELEMETRY_ENABLE=y NIXL_TELEMETRY_DIR="${TELEMETRY_DIR}" NIXL_TELEMETRY_RUN_INTERVAL=10 ./bin/agent_example
./bin/telemetry_reader "${TELEMETRY_DIR}/Agent001" >"${telemetry_log}" 2>&1 &
TELEMETRY_READER_PID=$!
wait_for_telemetry_event "${TELEMETRY_READER_PID}" "${telemetry_log}" 15
kill -s INT "${TELEMETRY_READER_PID}"
wait "${TELEMETRY_READER_PID}" || true
TELEMETRY_READER_PID=""
cat "${telemetry_log}"
rm -rf "${TELEMETRY_DIR}"
TELEMETRY_DIR=""

# Run the default POSIX queue and its focused Linux AIO tests, then add the io_uring mode
# when requested by CI.
./bin/nixl_posix_test -n 128 -s 1048576
./bin/nixl_posix_aio_test
for test_arg in "${@:2}"; do
    if [ "$test_arg" = "run_uring" ]; then
        ./bin/nixl_posix_test -n 128 -s 1048576 -U
        ./bin/nixl_posix_uring_test
        break
    fi
done
./bin/nixl_gusli_test -n 4 -s 16
./bin/ucx_backend_multi
./bin/serdes_test
# build.sh builds Mooncake without GPU support, so only the DRAM cases run.
MC_FORCE_TCP=1 NIXL_MOONCAKE_IP_ADDR=127.0.0.1 ./bin/mooncake_backend_test --skip-vram

# Run the full Meson CPU test suites in parallel when the build directory is present;
# otherwise fall back to running installed unit binaries directly.
wqs_unit="${nixl_build_dir}/test/gtest/unit/plugins/wqs/wqs_unit"
if [ -f "${NIXL_PLUGIN_DIR}/libplugin_WQS.so" ] && [ ! -x "${wqs_unit}" ]; then
    echo "ERROR: WQS plugin is built but ${wqs_unit} is missing" >&2
    exit 1
fi
if [ -d "${nixl_build_dir}" ] && command -v meson >/dev/null 2>&1; then
    echo "==== Running Meson cpu-fast and cpu-service test suites ===="
    # Exclude the 'core' suite here so gtest_cpu_fast does not duplicate the gtest-parallel
    # run below; run mt_test explicitly so it is still covered once.
    env -u UCX_NET_DEVICES -u NIXL_ETCD_ENDPOINTS -u NIXL_ETCD_NAMESPACE -u NIXL_ETCD_PEER_URLS \
        meson test -C "${nixl_build_dir}" \
        --suite cpu-fast \
        --no-suite core \
        --no-rebuild \
        --print-errorlogs \
        --num-processes "${NPROC}"
    env -u UCX_NET_DEVICES -u NIXL_ETCD_ENDPOINTS -u NIXL_ETCD_NAMESPACE -u NIXL_ETCD_PEER_URLS \
        meson test -C "${nixl_build_dir}" \
        mt_test \
        --no-rebuild \
        --print-errorlogs
    # azure_blob_gtest runs via test_azure.sh (which manages Azurite), posix_uring runs
    # only when run_uring is requested, and the unfiltered gtest target (tagged 'sanitizer')
    # runs via gtest-parallel below.
    env -u UCX_NET_DEVICES meson test -C "${nixl_build_dir}" \
        --suite cpu-service \
        --no-suite sanitizer \
        --no-suite azure_blob \
        --no-suite posix \
        --no-rebuild \
        --print-errorlogs \
        --num-processes "${NPROC}"
else
    ./bin/unit
    if [ -x "${wqs_unit}" ]; then
        "${wqs_unit}"
    fi
fi

# Run gtest via gtest-parallel. Parallelize isolated suites across NPROC workers on CPU
# nodes while keeping suites that share PortAllocator, etcd agent names, /tmp telemetry,
# or GPU devices serialized.
if [ -n "${GTEST_WORKERS:-}" ]; then
    gtest_workers="${GTEST_WORKERS}"
elif [ "${HAS_GPU}" = "true" ]; then
    gtest_workers=1
else
    gtest_workers="${NPROC}"
fi

# shellcheck disable=SC2154
if [ "${gtest_workers}" -le 1 ]; then
    env -u UCX_NET_DEVICES gtest-parallel --workers=1 --serialize_test_cases ./bin/gtest -- \
        --min-tcp-port="$min_gtest_port" --max-tcp-port="$max_gtest_port"
else
    gtest_shared_filter="*/TestTransfer.*:*/TestTransferTcp.*:*/TestListener.*:*/TestTransferTelemetry.*:*/TestTransferTracing*.*:MetadataExchangeTestFixture.*:MDManager*.*:MpExporterTest.*:MpE2ETest.*:deviceGpu/*"
    env -u UCX_NET_DEVICES gtest-parallel --workers="${gtest_workers}" --serialize_test_cases \
        --gtest_filter="-${gtest_shared_filter}" ./bin/gtest -- \
        --min-tcp-port="$min_gtest_port" --max-tcp-port="$max_gtest_port"
    env -u UCX_NET_DEVICES gtest-parallel --workers="${GTEST_SHARED_WORKERS:-1}" --serialize_test_cases \
        --gtest_filter="${gtest_shared_filter}" ./bin/gtest -- \
        --min-tcp-port="$min_gtest_port" --max-tcp-port="$max_gtest_port"
fi
./bin/test_plugin

# DOCA telemetry exporter tests: present only when built with the DOCA SDK
# (TELEMETRY_DOCA). Self-contained - each binds a free loopback port via
# findFreePort(); the DOCA telemetry exporter libs resolve through ldconfig.
if [ -x ./bin/doca_test ]; then ./bin/doca_test; fi
if [ -x ./bin/doca_nixl_test ]; then ./bin/doca_nixl_test; fi

# Run NIXL client-server test
nixl_test_port=$(get_next_tcp_port)
./bin/nixl_test target 127.0.0.1 "${nixl_test_port}" &
NIXL_TEST_TARGET_PID=$!
wait_for_tcp_port 127.0.0.1 "${nixl_test_port}" 30
./bin/nixl_test initiator 127.0.0.1 "${nixl_test_port}"
wait "${NIXL_TEST_TARGET_PID}"
NIXL_TEST_TARGET_PID=""

echo "${TEXT_YELLOW}==== Disabled tests==="
echo "./bin/md_streamer disabled"
echo "./bin/p2p_test disabled"
echo "${TEXT_CLEAR}"

stop_process "${ETCD_PID}"
ETCD_PID=""

stop_process "${REDIS_PID}"
REDIS_PID=""

# Sample test for Azure Blob Plugin - should be changed to their gtest
cd "${PREVDIR}"
./test_azure.sh
