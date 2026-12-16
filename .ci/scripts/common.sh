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

echo nixl_concurrent_id="$nixl_concurrent_id"

# First half of the port range is used for shell script tests
tcp_port_min=$((min_port_number + nixl_concurrent_id * tcp_port_range))
tcp_port_max=$((tcp_port_min + tcp_port_range / 2))

get_next_tcp_port() {
    local port_file="/tmp/nixl_tcp_port_${nixl_concurrent_id}"

    if [ ! -f "$port_file" ]; then
        echo "$tcp_port_min" > "$port_file"
    fi

    local current_port
    current_port=$(cat "$port_file")
    local next_port=$((current_port + 1))

    # Check if the port is already in use
    while ss -Htuln | awk '{print $5}' | grep -qE "[:.]${next_port}$"; do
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

# Stop a background process if running and wait for it to exit.
stop_process() {
    local pid=${1:-}
    if [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null; then
        kill "${pid}" 2>/dev/null || true
        wait "${pid}" 2>/dev/null || true
    fi
}

# Poll a telemetry reader log until at least one event is printed or timeout_sec elapses.
# Usage: wait_for_telemetry_event <reader_pid> <log_file> [timeout_sec]
wait_for_telemetry_event() {
    local reader_pid=$1
    local log_file=$2
    local timeout_sec=${3:-15}
    local deadline=$((SECONDS + timeout_sec))

    while ! grep -q "=== NIXL Telemetry Event ===" "${log_file}" 2>/dev/null; do
        if ! kill -0 "${reader_pid}" 2>/dev/null; then
            echo "ERROR: telemetry reader (pid=${reader_pid}) exited before reading events" >&2
            cat "${log_file}" >&2 || true
            return 1
        fi
        if [ "${SECONDS}" -ge "${deadline}" ]; then
            echo "ERROR: Timed out waiting for telemetry events after ${timeout_sec}s" >&2
            cat "${log_file}" >&2 || true
            return 1
        fi
        sleep 0.1
    done
}

# Poll a TCP endpoint until it accepts connections or timeout_sec elapses.
# Usage: wait_for_tcp_port <host> <port> [timeout_sec]
wait_for_tcp_port() {
    local host=${1:-}
    local port=${2:-}
    local timeout_sec=${3:-30}
    if [ -z "${host}" ] || [ -z "${port}" ]; then
        echo "Usage: wait_for_tcp_port <host> <port> [timeout_sec]" >&2
        return 1
    fi
    case "${timeout_sec}" in
        ''|*[!0-9]*)
            echo "ERROR: timeout_sec must be a non-negative integer, got '${timeout_sec}'" >&2
            return 1
            ;;
    esac
    timeout_sec=$((10#${timeout_sec}))

    local poll_interval="0.1"
    local max_attempts=$((timeout_sec * 10))
    local start_sec=${SECONDS:-0}
    local attempt=0

    while true; do
        if timeout 1 bash -c 'exec 3<>"/dev/tcp/$1/$2"' _ "${host}" "${port}" >/dev/null 2>&1; then
            return 0
        fi

        if [ "${attempt}" -ge "${max_attempts}" ] || [ $(( ${SECONDS:-0} - start_sec )) -gt "${timeout_sec}" ]; then
            echo "ERROR: Timed out waiting for ${host}:${port} after ${timeout_sec}s" >&2
            return 1
        fi
        attempt=$((attempt + 1))
        sleep "${poll_interval}"
    done
}

wait_for_etcd() {
    local timeout=30
    local retries=$((timeout * 5))
    local start_sec=${SECONDS:-0}
    echo "Waiting for etcd to be ready (timeout: ${timeout}s)..."
    while ! curl -s --max-time 1 "${NIXL_ETCD_ENDPOINTS}/health" | grep -q 'true'; do
        retries=$((retries - 1))
        if [ "${retries}" -eq 0 ] || [ $(( ${SECONDS:-0} - start_sec )) -gt "${timeout}" ]; then
            echo "Etcd failed to start"
            exit 1
        fi
        sleep 0.2
    done
    echo "Etcd is ready"
}

wait_for_redis_server() {
    local port=$1
    local timeout=30
    local retries=$((timeout * 5))
    local start_sec=${SECONDS:-0}
    command -v redis-cli >/dev/null 2>&1 || { echo "ERROR: redis-cli not found — install redis-tools" >&2; exit 1; }
    echo "Waiting for Redis to be ready on port ${port} (timeout: ${timeout}s)..."
    while ! timeout 1 redis-cli -p "${port}" ping 2>&1 | grep -q 'PONG'; do
        if ! kill -0 "${REDIS_PID:-}" 2>/dev/null; then
            echo "Redis process (pid=${REDIS_PID}) exited before becoming ready" >&2
            echo "Redis server log:" >&2; cat "${REDIS_LOG:-/dev/null}" >&2
            exit 1
        fi
        retries=$((retries - 1))
        if [ "${retries}" -eq 0 ] || [ $(( ${SECONDS:-0} - start_sec )) -gt "${timeout}" ]; then
            echo "Redis failed to start on port ${port}" >&2
            ss -tulnp 2>/dev/null | grep ":${port}" || echo "(no socket found on port ${port})" >&2
            kill -0 "${REDIS_PID:-}" 2>/dev/null && echo "redis-server pid=${REDIS_PID} is alive" >&2 || echo "redis-server pid=${REDIS_PID} is dead" >&2
            echo "Redis server log:" >&2; cat "${REDIS_LOG:-/dev/null}" >&2
            kill -9 "${REDIS_PID:-}" 2>/dev/null || true
            exit 1
        fi
        sleep 0.2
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
