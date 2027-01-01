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

export LD_LIBRARY_PATH=${INSTALL_DIR}/lib:${INSTALL_DIR}/lib/$ARCH-linux-gnu:${INSTALL_DIR}/lib/$ARCH-linux-gnu/plugins:/usr/local/lib:$LD_LIBRARY_PATH

export CPATH=${INSTALL_DIR}/include:$CPATH
export PATH=${INSTALL_DIR}/bin:$PATH
export PKG_CONFIG_PATH=${INSTALL_DIR}/lib/pkgconfig:$PKG_CONFIG_PATH
export NIXL_PLUGIN_DIR=${INSTALL_DIR}/lib/$ARCH-linux-gnu/plugins

echo "==== Show system info ===="
env
nvidia-smi topo -m || true
ibv_devinfo || true
uname -a || true

echo "==== Running Nixlbench tests ===="
cd ${INSTALL_DIR}

DEFAULT_NB_PARAMS="--filepath /tmp --total_buffer_size 80000000 --start_block_size 16384 --max_block_size 16384 --start_batch_size 4 --max_batch_size 4"
# Two ranks put no real load on etcd, so poll barriers and messages often instead of every 3 s
ETCD_NB_PARAMS="--etcd_barrier_poll_ms 100 --etcd_msg_poll_ms 100"

run_nixlbench_one_worker() {
    ./bin/nixlbench $DEFAULT_NB_PARAMS "$@"
}

for op_type in READ WRITE; do
    run_nixlbench_one_worker --backend POSIX --op_type $op_type --check_consistency
done


# Both phases are below pipeline depth, and measurement is shorter than warmup.
(
    REGRESSION_DIR=$(mktemp -d)
    trap 'rm -rf "$REGRESSION_DIR"' EXIT
    run_nixlbench_one_worker --backend POSIX --op_type WRITE --check_consistency \
        --filenames "$REGRESSION_DIR/pipeline" --total_buffer_size 262144 \
        --num_threads 1 --pipeline_depth 4 --num_iter 2 --warmup_iter 3 \
        --large_blk_iter_ftr 1
)

# REDIS storage backend: single-process, no peer, no runtime coordinator needed
trap 'kill -9 ${REDIS_PID:-} 2>/dev/null || true; rm -f ${failover_log:-}' EXIT
start_redis_server

for op_type in READ WRITE; do
    run_nixlbench_one_worker --backend REDIS --op_type $op_type --check_consistency
done

kill -9 $REDIS_PID 2>/dev/null || true

# WQS storage backend against the wqs_mock SDK (process-local store, single process, no service).
# Only when the plugin links the mock: a real SDK (WQS_INC_PATH/WQS_LIB_PATH) needs a live wqsd.
wqs_store_lib=$(ldd "${NIXL_PLUGIN_DIR}/libplugin_WQS.so" 2>/dev/null | awk '/libwqs_store/ {print $3}')
if [ -f "${NIXL_PLUGIN_DIR}/libplugin_WQS.so" ] && [ -n "${wqs_store_lib}" ] && grep -q shared_client_mock "${wqs_store_lib}"; then
    for op_type in READ WRITE; do
        run_nixlbench_one_worker --backend WQS --op_type $op_type --check_consistency \
            --wqs_unix_path /unused/wqs_mock --wqs_staging_pool_bytes 8388608
    done
    # The plugin's own nixlbench integration test (threads, batches, odd sizes, re-register, hugepage
    # cases that skip themselves without hugepages), run against the mock.
    # The test binary is only built when the tree has tests/wqs_integration_test.cpp. gtest exits 0
    # when the filter matches nothing, so also require that it selects at least one test.
    wqs_filter='*wqsIntegrationTest*'
    if [ -x ./bin/nixlbench_tests ] && grep -q '^  ' <<< "$(./bin/nixlbench_tests --gtest_filter="${wqs_filter}" --gtest_list_tests)"; then
        NIXLBENCH_WQS_MOCK_TEST=1 NIXLBENCH_BINARY=${INSTALL_DIR}/bin/nixlbench \
            timeout 600 ./bin/nixlbench_tests --gtest_filter="${wqs_filter}"
    else
        echo "ERROR: nixlbench_tests is missing or no tests match ${wqs_filter}; skipping WQS integration test" >&2
    fi
else
    echo "WQS plugin not built or not linked to wqs_mock; skipping WQS nixlbench tests"
fi

if $HAS_GPU ; then
    seg_types="VRAM DRAM"
else
    seg_types="DRAM"
    echo "Worker without GPU, skipping VRAM tests"
fi

run_nixlbench_two_workers_asio() {
    args="$@"
    # Take the port from the range reserved for this run: an ephemeral port can be
    # held by another run on the same host, and a worker that fails to bind
    # connects to it instead, pairing with a worker of the other run
    asio_port=$(get_next_tcp_port)
    command_line="timeout --signal=INT --kill-after=15s 360s ./bin/nixlbench --runtime_type=ASIO --asio_port=$asio_port $DEFAULT_NB_PARAMS $args"
    parallel --line-buffer --halt now,fail=1 ::: "$command_line" "sleep 4 ; $command_line"
}

for op_type in READ WRITE; do
    for initiator in $seg_types; do
        for target in $seg_types; do
            run_nixlbench_two_workers_asio --backend UCX --op_type $op_type --initiator_seg_type $initiator --target_seg_type $target --check_consistency
        done
    done
done

# UCX failover error handling needs an active RDMA port.
if ls /dev/infiniband/uverbs* >/dev/null 2>&1 && ibv_devinfo 2>/dev/null | grep -q PORT_ACTIVE; then
    failover_log=$(mktemp)
    failover_rc=0
    NIXL_PLUGIN_UCX_ERROR_HANDLING_MODE=failover NIXL_LOG_LEVEL=DEBUG \
        run_nixlbench_two_workers_asio --backend UCX --op_type WRITE --initiator_seg_type DRAM --target_seg_type DRAM --check_consistency \
        >"$failover_log" 2>&1 || failover_rc=$?
    cat "$failover_log"
    if grep -q 'Invalid error handling mode: failover' "$failover_log"; then
        echo "NIXL is built without UCX failover support, skipping UCX failover nixlbench test"
    else
        [ "$failover_rc" -eq 0 ]
        # Both workers must use failover, and UCX must not report errors. Without a usable GPU,
        # UCX CUDA support reports a cuDeviceGetCount failure that does not affect the test.
        [ "$(grep -c 'UCX error handling mode failover$' "$failover_log")" -ge 2 ]
        if grep -E 'UCX error handling mode (none|peer)$' "$failover_log" ||
           grep -E 'UCX +(ERROR|DIAG)' "$failover_log" | grep -v 'cuDeviceGetCount'; then
            exit 1
        fi
    fi
else
    echo "No active RDMA port, skipping UCX failover nixlbench test"
fi

# TODO: remove this once https://github.com/ai-dynamo/nixl/issues/1999 is fixed
# Skip UCCL nixlbench transfer tests to reduce CI flakiness
# if $HAS_GPU ; then
#     for op_type in READ WRITE; do
#         for initiator in $seg_types; do
#             for target in $seg_types; do
#                 run_nixlbench_two_workers_asio --backend UCCL --op_type $op_type --initiator_seg_type $initiator --target_seg_type $target --check_consistency
#             done
#         done
#     done
# fi

run_nixlbench_two_workers_etcd() {
    args="$@"
    # Bounded group name: an unbounded /dev/urandom pipeline can hang forever if SIGPIPE is ignored
    benchmark_group="etcd-$$-$(date +%s)-${RANDOM}${RANDOM}"
    command_line="timeout --signal=INT --kill-after=15s 360s ./bin/nixlbench --etcd_endpoints ${NIXL_ETCD_ENDPOINTS} $ETCD_NB_PARAMS $DEFAULT_NB_PARAMS --benchmark_group $benchmark_group $args"
    parallel --line-buffer --halt now,fail=1 ::: "$command_line" "sleep 4 ; $command_line"
}

start_etcd_server "/nixl/nixlbench_ci"

for op_type in READ WRITE; do
    for initiator in $seg_types; do
        for target in $seg_types; do
            run_nixlbench_two_workers_etcd --backend UCX --op_type $op_type --initiator_seg_type $initiator --target_seg_type $target --check_consistency
        done
    done
done

# TODO: remove this once https://github.com/ai-dynamo/nixl/issues/1999 is fixed
# Skip UCCL nixlbench transfer tests to reduce CI flakiness
# if $HAS_GPU ; then
#     for op_type in READ WRITE; do
#         for initiator in $seg_types; do
#             for target in $seg_types; do
#                 run_nixlbench_two_workers_etcd --backend UCCL --op_type $op_type --initiator_seg_type $initiator --target_seg_type $target --check_consistency
#             done
#         done
#     done
# fi

capture_gpunetio_hang() {
    local group=$1 child= pid
    # Keep the watcher and its timer/debugger from surviving a completed case.
    trap 'if [[ -n "${child:-}" ]]; then kill "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; fi' EXIT
    trap 'exit 0' TERM INT
    # gdb stops the workers, etcd keepalive thread included (30 s lease): capture only well
    # after any healthy case has ended, leaving time to dump before the 360 s case timeout.
    sleep "${2:-240}" & child=$!
    wait "$child" || exit 0
    child=
    echo "GPUNETIO diagnostic: workers still running after the capture delay"
    uname -m || true
    printf 'CUDA_DEVICE_MAX_CONNECTIONS=%s CUDA_LAUNCH_BLOCKING=%s CUDA_MODULE_LOADING=%s\n' \
        "${CUDA_DEVICE_MAX_CONNECTIONS:-unset}" "${CUDA_LAUNCH_BLOCKING:-unset}" "${CUDA_MODULE_LOADING:-unset}"
    nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv || true
    sha256sum ./bin/nixlbench "${NIXL_PLUGIN_DIR:-.}/libplugin_GPUNETIO.so" || true
    # The generated group is unique to this case; never attach to other GPU users.
    for pid in $(pgrep -f -- "^./bin/nixlbench .*--benchmark_group $group( |$)" || true); do
        echo "GPUNETIO diagnostic: worker PID $pid"
        ps -L -p "$pid" -o pid,tid,stat,wchan:32 || true
        if command -v gdb >/dev/null 2>&1; then
            # Two workers at up to 47 s each fit before the 360 s case timeout; stacks first,
            # in case the limit is still hit
            timeout --kill-after=2s 45s gdb -batch -iex 'set debuginfod enabled off' \
                -ex 'set pagination off' -ex 'set print frame-arguments none' \
                -ex 'thread apply all bt' -ex 'info sharedlibrary' -p "$pid" & child=$!
            wait "$child" || echo "GPUNETIO diagnostic: gdb capture failed for PID $pid"
            child=
        else
            echo "GPUNETIO diagnostic: gdb unavailable; CPU wait channels shown above"
        fi
    done
    exit 0
}

run_nixlbench_two_workers_gpunetio() {
    local benchmark_group port0 port1 command_line
    # Take the OOB ports from the reserved range: ephemeral ports can be grabbed by
    # lingering sockets of earlier cases before the worker binds, failing with EADDRINUSE.
    port0=$(get_next_tcp_port)
    port1=$(get_next_tcp_port)
    benchmark_group=${port0}-$$
    command_line="timeout --signal=INT --kill-after=15s 360s ./bin/nixlbench --etcd_endpoints ${NIXL_ETCD_ENDPOINTS} $ETCD_NB_PARAMS $DEFAULT_NB_PARAMS --benchmark_group gpunetio-$benchmark_group $*"
    # Each worker keeps a GPUNetIO progress kernel running, and two processes on
    # one GPU get time-sliced: give each worker its own GPU when there are two.
    local gpus gpu0 gpu1
    IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}"
    gpu0=${gpus[0]:-0}
    gpu1=${gpus[1]:-$gpu0}
    # Each local worker owns its listener; never share an SO_REUSEPORT endpoint.
    # Bound a failed case even if its peer is still waiting for a notification.
    local diagnostic_pid status=0
    capture_gpunetio_hang "gpunetio-$benchmark_group" & diagnostic_pid=$!
    parallel --line-buffer --halt now,fail=1 ::: \
        "CUDA_VISIBLE_DEVICES=$gpu0 $command_line --gpunetio_oob_port=$port0" \
        "sleep 4 ; CUDA_VISIBLE_DEVICES=$gpu1 $command_line --gpunetio_oob_port=$port1" || status=$?
    kill "$diagnostic_pid" 2>/dev/null || true
    wait "$diagnostic_pid" 2>/dev/null || true
    return "$status"
}


# Short normal-path cases use their own runner without diagnostic attachment.
run_nixlbench_two_workers_gpunetio_normal() {
    local benchmark_group port0 port1 command_line
    port0=$(get_next_tcp_port)
    port1=$(get_next_tcp_port)
    benchmark_group=${port0}-$$
    command_line="timeout --signal=INT --kill-after=15s 120s ./bin/nixlbench --etcd_endpoints ${NIXL_ETCD_ENDPOINTS} $DEFAULT_NB_PARAMS --benchmark_group gpunetio-normal-$benchmark_group $*"
    local gpus gpu0 gpu1
    IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}"
    gpu0=${gpus[0]:-0}
    gpu1=${gpus[1]:-$gpu0}
    parallel --line-buffer --halt now,fail=1 ::: \
        "CUDA_VISIBLE_DEVICES=$gpu0 $command_line --gpunetio_oob_port=$port0" \
        "sleep 4 ; CUDA_VISIBLE_DEVICES=$gpu1 $command_line --gpunetio_oob_port=$port1"
}


run_gpunetio_ordered_owners() {
    local gpus gpu0 gpu1 log status=0
    IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}"
    if [ "${#gpus[@]}" -lt 2 ]; then
        echo "SKIP ordered owners: two allocated GPUs required"
        return 0
    fi
    gpu0=${gpus[0]}
    gpu1=${gpus[1]}
    log=$(mktemp /tmp/nixl-ordered-owners.XXXXXX)
    CUDA_VISIBLE_DEVICES="$gpu0,$gpu1" NIXL_LOG_LEVEL=DEBUG \
        timeout --signal=INT --kill-after=15s 180s ./bin/nixl_gpunetio_teardown_test \
        --mode ordered-owners --gpu 0 --target-gpu 1 \
        --ports "$(for _ in 1 2 3 4 5; do get_next_tcp_port; done | paste -sd, -)" \
        >"$log" 2>&1 || status=$?
    # Print only the synthetic peer's checked owner/count fields, excluding raw debug logs.
    python3 - "$log" "$status" <<'PYCODE'
import re
import sys
text = open(sys.argv[1]).read()
rows = re.findall(r"peer=(owner-[0-9]+-[0-9]+-[BC]) configured_owner=([01]) completed=128 notifications=128 data_checks=128", text)
valid = int(sys.argv[2]) == 0 and len(rows) == 2 and "PASS ordered two-owner WRITE" in text
valid = valid and {owner for _, owner in rows} == {"0", "1"}
for peer, owner in rows:
    matches = re.findall(r"DOCA addRdmaQp new QP added for " + re.escape(peer) + r" progress owner ([0-3])(?:\s|$)", text)
    valid = valid and matches == [owner]
if not valid:
    print("FAIL ordered owners: exit, actual owner mapping, or completion checks")
    sys.exit(1)
for _, owner in rows:
    print(f"ordered WRITE: actual_owner={owner} completed=128 notifications=128 data_checks=128")
PYCODE
}

if $HAS_GPU ; then
    # GPUNETIO backends sharing a GPU in one process: destroy one while the others run and transfer.
    if [ -x ./bin/nixl_gpunetio_teardown_test ]; then
        timeout --signal=INT --kill-after=15s 180s ./bin/nixl_gpunetio_teardown_test \
            --ports "$(for _ in 1 2 3 4 5; do get_next_tcp_port; done | paste -sd, -)"
        run_gpunetio_ordered_owners
    fi
    if [ -x ./bin/nixl_gpunetio_write_test ]; then
        timeout --signal=INT --kill-after=15s 180s ./bin/nixl_gpunetio_write_test \
            --mode compact-write --gpu 0 \
            --ports "$(for _ in 1 2; do get_next_tcp_port; done | paste -sd, -)"
        timeout --signal=INT --kill-after=15s 180s ./bin/nixl_gpunetio_write_test \
            --mode error-injection --gpu 0 \
            --ports "$(for _ in 1 2; do get_next_tcp_port; done | paste -sd, -)"
        timeout --signal=INT --kill-after=15s 180s ./bin/nixl_gpunetio_write_test \
            --mode compact-error-injection --gpu 0 \
            --ports "$(for _ in 1 2; do get_next_tcp_port; done | paste -sd, -)"
    fi
    # WRITE first: so far every hang was READ, and CI stops at the first failure
    for op_type in WRITE READ; do
        for initiator in $seg_types; do
            for target in $seg_types; do
                for qp_count in 1 2 4; do
                    run_nixlbench_two_workers_gpunetio --backend GPUNETIO --op_type $op_type --initiator_seg_type $initiator --target_seg_type $target --check_consistency --gpunetio_data_qp_count=$qp_count
                done
            done
        done
    done
    # Two agents cover ordered completion, data consistency and notification counts.
    # With two owners only one has a peer; concurrent owners require three agents.
    for owners in 1 2; do
        run_nixlbench_two_workers_gpunetio_normal \
            --backend GPUNETIO --op_type WRITE \
            --initiator_seg_type VRAM --target_seg_type VRAM --check_consistency \
            --gpunetio_data_qp_count=1 --gpunetio_progress_owners=$owners \
            --gpunetio_ordered_notifications --warmup_iter=8 --num_iter=128
    done
    # Device API GET on the device GET QPs (build.sh enables it with DOCA 3.5+):
    # 4 THREAD-level groups and 2 WARP-level groups, sharing 2 channels.
    if pkg-config --atleast-version=3.5 doca-gpunetio 2>/dev/null; then
        for num_threads in 4 64; do
            NIXL_LOG_LEVEL=INFO run_nixlbench_two_workers_gpunetio --backend GPUNETIO --use_device_api --op_type READ --initiator_seg_type VRAM --target_seg_type VRAM --check_consistency --num_threads=$num_threads --device_channel_num=2
        done
        # One backend for both paths: host READs with notifications run during the device GETs.
        NIXL_LOG_LEVEL=INFO run_nixlbench_two_workers_gpunetio --backend GPUNETIO --use_device_api --device_api_mixed --op_type READ --initiator_seg_type VRAM --target_seg_type VRAM --check_consistency --num_threads=4 --device_channel_num=2
    else
        echo "DOCA 3.5+ not found, skipping GPUNETIO Device API GET tests"
    fi
fi

kill -9 $ETCD_PID 2>/dev/null || true
