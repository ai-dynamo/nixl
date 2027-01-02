#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2027 Filipe Oliveira. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Optional UCX integration check. Run on a private host with a free loopback port.
set -euo pipefail
binary=${1:?pass the path to nixlbench}
port=${2:-23075}
work=$(mktemp -d)
pid_a=
pid_b=
cleanup() {
    trap '' HUP INT TERM
    local pid
    for pid in "$pid_a" "$pid_b"; do
        if [[ -n $pid ]]; then kill "$pid" 2>/dev/null || true; fi
    done
    for pid in "$pid_a" "$pid_b"; do
        if [[ -n $pid ]]; then wait "$pid" 2>/dev/null || true; fi
    done
    rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
head -c 4096 /dev/zero > "$work/payload"
head -c 4096 /dev/zero | tr '\000' '\377' >> "$work/payload"
common=(--runtime_type ASIO --asio_address 127.0.0.1 --asio_port "$port"
        --asio_recv_timeout_s 5 --backend UCX --total_buffer_size 8192
        --start_block_size 4096 --max_block_size 4096 --start_batch_size 2
        --max_batch_size 2 --num_iter 16 --warmup_iter 16)
run_pair() {
    local direction=$1 first=$2 second=$3 expected=$4
    local left=(--op_type "$direction") right=(--op_type "$direction") a=0 b=0
    if [[ $first == yes ]]; then left+=(--payload_file "$work/payload"); fi
    if [[ $second == yes ]]; then right+=(--payload_file "$work/payload"); fi
    timeout --kill-after=2s 20s "$binary" "${common[@]}" "${left[@]}" >"$work/a" 2>&1 &
    pid_a=$!
    sleep 1
    timeout --kill-after=2s 20s "$binary" "${common[@]}" "${right[@]}" >"$work/b" 2>&1 &
    pid_b=$!
    wait "$pid_a" || a=$?
    pid_a=
    wait "$pid_b" || b=$?
    pid_b=
    if ((a != expected || b != expected)); then
        cat "$work/a" "$work/b" >&2
        return 1
    fi
    if ((expected != 0)); then
        grep -q 'Start barrier failed' "$work/a"
        grep -q 'Start barrier failed' "$work/b"
    elif [[ $first == yes ]]; then
        grep -q 'Verified payload offset=0 block_size=4096 blocks=2' "$work/a" "$work/b"
    elif grep -q 'Verified payload' "$work/a" "$work/b"; then
        return 1
    fi
    echo "$direction replay=$first/$second exits=$a/$b"
}
run_pair WRITE no no 0
run_pair WRITE yes no 1
run_pair READ no yes 1
run_pair READ yes yes 0
run_pair WRITE yes yes 0
