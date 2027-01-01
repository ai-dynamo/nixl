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

start_etcd_server "/nixl/cpp_ci"

trap 'kill -9 ${REDIS_PID:-} 2>/dev/null || true' EXIT
start_redis_server

echo "==== Running C++ tests ===="
cd ${INSTALL_DIR}
./bin/desc_example
./bin/agent_example
./bin/nixl_example
if $TEST_LIBFABRIC ; then
    ./bin/nixl_example LIBFABRIC
    ./bin/libfabric_backend_test
fi
./bin/nixl_etcd_example
./bin/ucx_backend_test
mkdir -p /tmp/telemetry_test
NIXL_TELEMETRY_ENABLE=y NIXL_TELEMETRY_DIR=/tmp/telemetry_test ./bin/agent_example &
sleep 5
./bin/telemetry_reader /tmp/telemetry_test/Agent001 &
telePID=$!
sleep 15
kill -s INT $telePID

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

# shellcheck disable=SC2154
env -u UCX_NET_DEVICES gtest-parallel --workers=1 --serialize_test_cases ./bin/gtest -- --min-tcp-port="$min_gtest_port" --max-tcp-port="$max_gtest_port"
./bin/test_plugin

# Redis and transforming backend selection unit tests
./bin/unit --gtest_filter='redis*:redisPool*:transformingBackendSelectionTest*'

# NVCOMP tests
./bin/nvcomp_frame_test
./bin/nvcomp_encode_test
./bin/nvcomp_decode_test
UCX_TLS=self,tcp,cuda_copy NIXL_PLUGIN_UCX_SGL_ENABLE=0 ./bin/nvcomp_agent_test
./bin/nvcomp_engine_test --gtest_filter=-nvcompEngineTest.RepeatedConstructionReleasesDeviceMemory
NIXL_NVCOMP_TEST_EXCLUSIVE_GPU=1 ./bin/nvcomp_engine_test --gtest_filter=nvcompEngineTest.RepeatedConstructionReleasesDeviceMemory

nixl_build_dir="${NIXL_BUILD_DIR:-nixl_build}"
case "${nixl_build_dir}" in
    /*) ;;
    *) nixl_build_dir="${WORKSPACE_DIR}/${nixl_build_dir}" ;;
esac

# Keep UCX symbol interposition isolated from the main gtest executable.
"${nixl_build_dir}/test/gtest/ucx_registration"

# WQS plugin unit tests (injected client; need neither hugepages nor a WQS service). The test
# binary is not installed, so run it from the build tree; libwqs_store.so (wqs_mock) is
# resolved through ${INSTALL_DIR}/lib. Skipped when the WQS plugin was not built.
wqs_unit="${nixl_build_dir}/test/gtest/unit/plugins/wqs/wqs_unit"
if [ -x "${wqs_unit}" ]; then
    "${wqs_unit}"
elif [ -f "${NIXL_PLUGIN_DIR}/libplugin_WQS.so" ]; then
    echo "ERROR: WQS plugin is built but ${wqs_unit} is missing" >&2
    exit 1
else
    echo "WQS plugin not built; skipping WQS unit tests"
fi

# DOCA telemetry exporter tests: present only when built with the DOCA SDK
# (TELEMETRY_DOCA). Self-contained - each binds a free loopback port via
# findFreePort(); the DOCA telemetry exporter libs resolve through ldconfig.
if [ -x ./bin/doca_test ]; then ./bin/doca_test; fi
if [ -x ./bin/doca_nixl_test ]; then ./bin/doca_nixl_test; fi

# GPUDirect TCPXO plugin unit tests: present when built with TCPXO plugin on x86_64.
for tcpxo_test in tcpxo_params_test \
                  tcpxo_validation_test \
                  tcpxo_backend_test \
                  mpmc_queue_test \
                  control_channel_test \
                  host_connection_test \
                  tcpxo_nixl_memory_metadata_test \
                  dxs_endpoint_test; do
    if [ -x "./bin/${tcpxo_test}" ]; then
        echo "==== Running ${tcpxo_test} ===="
        "./bin/${tcpxo_test}"
    elif [ "$ARCH" = "x86_64" ]; then
        echo "ERROR: ./bin/${tcpxo_test} not found. Was TCPXO built?" >&2
    fi
done

# Run NIXL client-server test
nixl_test_port=$(get_next_tcp_port)
parallel --line-buffer --halt now,fail=1 ::: "./bin/nixl_test target" "sleep 3 ; ./bin/nixl_test initiator" ::: "127.0.0.1 $nixl_test_port"

echo "${TEXT_YELLOW}==== Disabled tests==="
echo "./bin/md_streamer disabled"
echo "./bin/p2p_test disabled"
echo "./bin/ucx_worker_test disabled"
echo "${TEXT_CLEAR}"

kill -9 $ETCD_PID 2>/dev/null || true

kill -9 $REDIS_PID 2>/dev/null || true

sleep 5

# Sample test for Azure Blob Plugin - should be changed to their gtest
cd $PREVDIR
./test_azure.sh
