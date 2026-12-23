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

#
# Common functions for CI scripts
#

#
# Set initial port number for client/server applications to be updated with
# function below
#
tcp_port_range=300
min_port_number=10500
max_port_number=32500

tcp_port_slots=$(((max_port_number - min_port_number) / tcp_port_range))
nixl_concurrent_id=$(( ${CI_CONCURRENT_ID:-${EXECUTOR_NUMBER:-$RANDOM}} % tcp_port_slots ))

# Scripts started by a script that holds a slot share its ports
if [ -n "${NIXL_CI_PORT_FD:-}" ] && [ -e "/proc/self/fd/$NIXL_CI_PORT_FD" ]; then
    port_fd=$NIXL_CI_PORT_FD
    nixl_concurrent_id=$NIXL_CI_PORT_SLOT
# If the job sets NIXL_CI_RESERVE_TCP_PORTS=1, reserve a slot from runs sharing
# the node by listening on its first port. The helper then prints the slot and
# its ports for get_next_tcp_port. It dies with this shell, leaving nothing behind.
# The helper needs python3, and the script fails when every slot is taken.
elif [ "${NIXL_CI_RESERVE_TCP_PORTS:-}" = 1 ]; then
    exec {port_fd}< <(exec setpriv --pdeathsig KILL python3 -c '
import socket, sys
first, slots, base, size = map(int, sys.argv[1:])
for i in range(slots):
    slot = (first + i) % slots
    port = base + slot * size
    sock = socket.socket()
    try:
        sock.bind(("127.0.0.1", port))
    except OSError:
        print("TCP port slot %d is claimed by another run" % slot, file=sys.stderr)
        continue
    sock.listen()
    print(slot, flush=True)
    while True:
        for next_port in range(port + 1, port + size // 2):
            print(next_port, flush=True)
' "$nixl_concurrent_id" "$tcp_port_slots" "$min_port_number" "$tcp_port_range")
    if ! read -r -u "$port_fd" nixl_concurrent_id; then
        echo "ERROR: could not claim a TCP port slot" >&2
        exit 1
    fi
    export NIXL_CI_PORT_FD=$port_fd NIXL_CI_PORT_SLOT=$nixl_concurrent_id
fi

echo nixl_concurrent_id="$nixl_concurrent_id"

# First half of the port range is used for shell script tests
tcp_port_min=$((min_port_number + nixl_concurrent_id * tcp_port_range))
tcp_port_max=$((tcp_port_min + tcp_port_range / 2))

tcp_port_in_use() {
    ss -Htuln | awk '{print $5}' | grep -qE "[:.]$1$"
}

get_next_tcp_port() {
    local next_port

    # Scripts that do not reserve a slot can still use its ports
    if [ -n "${port_fd:-}" ]; then
        # The helper cycles through the ports forever, so give up after one pass
        local tries=$((tcp_port_range / 2 - 1))
        while [ "$tries" -gt 0 ] && read -r -u "$port_fd" next_port; do
            if ! tcp_port_in_use "$next_port"; then
                echo "TCP port $next_port of slot $nixl_concurrent_id" >&2
                echo "$next_port"
                return
            fi
            tries=$((tries - 1))
        done
        echo "ERROR: no free TCP port in slot $nixl_concurrent_id" >&2
        return 1
    fi

    local port_file="/tmp/nixl_tcp_port_${nixl_concurrent_id}"

    if [ ! -f "$port_file" ]; then
        echo "$tcp_port_min" > "$port_file"
    fi

    local current_port
    current_port=$(cat "$port_file")
    next_port=$((current_port + 1))

    # Check if the port is already in use
    while tcp_port_in_use "$next_port"; do
        next_port=$((next_port + 1))
    done

    if [ "$next_port" -ge "$tcp_port_max" ]; then
        next_port="$tcp_port_min"
    fi

    echo "$next_port" > "$port_file"

    echo "$next_port"
}

# Second half of the port range is used for gtest
gtest_offset=$((tcp_port_range / 2))
# shellcheck disable=SC2034
min_gtest_port=$((tcp_port_min + gtest_offset))
# shellcheck disable=SC2034
max_gtest_port=$((tcp_port_max + gtest_offset))

# Check if a GPU is present
if [ -z "${HAS_GPU}" ]; then
    if command -v nvidia-smi > /dev/null 2>&1; then
        nvidia-smi -L | grep -q '^GPU' && HAS_GPU=true || HAS_GPU=false
    elif command -v amd-smi > /dev/null 2>&1; then
        amd-smi static -a | grep -q '^GPU' && HAS_GPU=true || HAS_GPU=false
    else
        HAS_GPU=false
    fi
fi

# Ensure CUDA_HOME is set if CUDA is installed (cuda-dl-base images don't set it by default)
if [ -d "/usr/local/cuda" ] && [ -z "$CUDA_HOME" ]; then
    export CUDA_HOME=/usr/local/cuda
fi

if $HAS_GPU && test -d "$CUDA_HOME"
then
    UCX_CUDA_BUILD_ARGS="--with-cuda=${CUDA_HOME}"
else
    UCX_CUDA_BUILD_ARGS=""
    # This sequence ensures that we can link and load the binaries in all CI environments, even if a GPU is not present
    export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs:/usr/local/cuda/compat:/usr/local/cuda/compat/lib.real:$LD_LIBRARY_PATH
fi

# Default to false, unless TEST_LIBFABRIC is set. AWS EFA tests must set it to true.
export TEST_LIBFABRIC=${TEST_LIBFABRIC:-false}

# Set default parallelism for make/ninja (can be overridden by NPROC env var)
if [ -z "$NPROC" ]; then
    # In containers, calculate based on memory limits to avoid OOM
    if [ -f /.dockerenv ] || [ -f /run/.containerenv ] || [ -n "${KUBERNETES_SERVICE_HOST}" ]; then
        if [ -f /sys/fs/cgroup/memory/memory.limit_in_bytes ]; then
            limit=$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes)
        elif [ -f /sys/fs/cgroup/memory.max ]; then
            limit=$(cat /sys/fs/cgroup/memory.max)
            [ "$limit" = "max" ] && limit=$((4 * 1024 * 1024 * 1024))
        else
            limit=$((4 * 1024 * 1024 * 1024))
        fi
        # Use 1 process per GB of memory, max 16
        nproc=$((limit / (1024 * 1024 * 1024)))
        nproc=$((nproc > 16 ? 16 : nproc))
        nproc=$((nproc < 1 ? 1 : nproc))
    else
        nproc=$(nproc --all)
    fi
    export NPROC=$nproc
fi

# Succeed when the node has ConnectX ports and every one of them is active
# (BlueField front-end ports and smi devices don't count).
rdma_supported() {
    local dev port total=0 down=""
    for dev in /sys/class/infiniband/*; do
        case "${dev##*/}" in smi*) continue ;; esac
        # Keep only NVIDIA (PCI vendor 0x15b3) ConnectX-7/8/9/10 adapters (PCI device
        # 0x1021/0x1023/0x1025/0x1027); all of their ports must be active.
        [ "$(cat "$dev/device/vendor" 2>/dev/null)" = 0x15b3 ] || continue
        case "$(cat "$dev/device/device" 2>/dev/null)" in
            0x1021|0x1023|0x1025|0x1027) ;;
            *) continue ;;
        esac
        for port in "$dev"/ports/*; do
            total=$((total + 1))
            [ "$(cat "$port/state" 2>/dev/null)" = "4: ACTIVE" ] || down+=" ${dev##*/}:${port##*/}"
        done
    done
    echo "RDMA check on $(hostname): ${total} ConnectX port(s), not active:${down:- none}"
    [ "$total" -gt 0 ] && [ -z "$down" ]
}

wait_for_etcd() {
    local timeout=30
    echo "Waiting for etcd to be ready (timeout: ${timeout}s)..."
    while ! curl -s "${NIXL_ETCD_ENDPOINTS}/health" | grep -q 'true'; do
        timeout=$((timeout - 1))
        if [ $timeout -eq 0 ]; then
            echo "Etcd failed to start"
            exit 1
        fi
        sleep 1
    done
    echo "Etcd is ready"
}

wait_for_redis_server() {
    local port=$1
    local retries=30
    command -v redis-cli >/dev/null 2>&1 || { echo "ERROR: redis-cli not found — install redis-tools" >&2; exit 1; }
    echo "Waiting for Redis to be ready on port ${port} (timeout: ${retries}s)..."
    while ! timeout 1 redis-cli -p "${port}" ping 2>&1 | grep -q 'PONG'; do
        if ! kill -0 "${REDIS_PID:-}" 2>/dev/null; then
            echo "Redis process (pid=${REDIS_PID}) exited before becoming ready" >&2
            echo "Redis server log:" >&2; cat "${REDIS_LOG:-/dev/null}" >&2
            exit 1
        fi
        retries=$((retries - 1))
        if [ $retries -eq 0 ]; then
            echo "Redis failed to start on port ${port}" >&2
            ss -tulnp 2>/dev/null | grep ":${port}" || echo "(no socket found on port ${port})" >&2
            kill -0 "${REDIS_PID:-}" 2>/dev/null && echo "redis-server pid=${REDIS_PID} is alive" >&2 || echo "redis-server pid=${REDIS_PID} is dead" >&2
            echo "Redis server log:" >&2; cat "${REDIS_LOG:-/dev/null}" >&2
            kill -9 "${REDIS_PID:-}" 2>/dev/null || true
            exit 1
        fi
        sleep 1
    done
    echo "Redis is ready"
}

start_redis_server() {
    echo "==== Running Redis server ===="
    redis_port=$(get_next_tcp_port)
    export REDIS_HOST="127.0.0.1"
    export REDIS_PORT="${redis_port}"
    export REDIS_LOG
    REDIS_LOG=$(mktemp /tmp/redis-XXXXXX.log)
    local redis_dir
    redis_dir=$(mktemp -d /tmp/redis-dir-XXXXXX)

    redis-server --port "${redis_port}" --bind 127.0.0.1 --protected-mode yes --daemonize no --loglevel notice \
                 --dir "${redis_dir}" --save '' --appendonly no --logfile "${REDIS_LOG}" &
    REDIS_PID=$!

    wait_for_redis_server "${redis_port}"
}

start_etcd_server() {
    local namespace_prefix=$1
    if [ -z "${namespace_prefix}" ]; then
        echo "Usage: start_etcd_server <namespace_prefix>"
        exit 1
    fi

    echo "==== Running ETCD server ===="
    etcd_port=$(get_next_tcp_port)
    etcd_peer_port=$(get_next_tcp_port)
    export NIXL_ETCD_ENDPOINTS="http://127.0.0.1:${etcd_port}"
    export NIXL_ETCD_PEER_URLS="http://127.0.0.1:${etcd_peer_port}"
    export NIXL_ETCD_NAMESPACE="${namespace_prefix}/${etcd_port}"

    etcd --listen-client-urls "${NIXL_ETCD_ENDPOINTS}" --advertise-client-urls "${NIXL_ETCD_ENDPOINTS}" \
         --listen-peer-urls "${NIXL_ETCD_PEER_URLS}" --initial-advertise-peer-urls "${NIXL_ETCD_PEER_URLS}" \
         --initial-cluster "default=${NIXL_ETCD_PEER_URLS}" &
    ETCD_PID=$!

    wait_for_etcd
}

# Write a git config that authenticates every github.com request with
# NIXL_GITHUB_USER/NIXL_GITHUB_TOKEN to $1, or an empty file when no token is bound.
# Used by the CI matrices for image builds (as a build secret) and agent-side clones
# (via git -c include.path). The token is a fine-grained PAT (github_pat_ followed
# by letters, digits and underscores); it only ever appears base64-encoded in a header.
write_github_gitconfig() {
    local dest="$1"
    local restore_xtrace=""
    case "$-" in
        *x*) restore_xtrace=1; set +x ;;
    esac

    (umask 077; : > "${dest}")
    if [ -n "${NIXL_GITHUB_TOKEN:-}" ]; then
        printf '[http "https://github.com/"]\n\textraheader = AUTHORIZATION: basic %s\n' \
            "$(printf '%s:%s' "${NIXL_GITHUB_USER:-x-access-token}" "${NIXL_GITHUB_TOKEN}" | base64 -w0)" \
            > "${dest}"
    fi

    if [ -n "${restore_xtrace}" ]; then
        set -x
    fi
}
