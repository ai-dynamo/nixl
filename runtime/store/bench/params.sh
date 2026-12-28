#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Options shared by target.sh and initiator.sh. Pass the same values to both.
#
#   --target IP       address of the target node (initiator only)
#   --port N          Manager port                         (default 50051)
#   --value-size N    bytes of every value                 (default 4096)
#   --keys N          keys in one iteration                (default 64)
#   --threads N       concurrent operations, at most 64    (default 1)
#   --batch-size N    max keys per timed call             (default: scalar)
#   --warmup N        unmeasured iterations                (default 100)
#   --iterations N    measured iterations                  (default 1000)
#   --test NAME       put, upsert, get, clear or size-query (default: all)
#
# BIN_DIR names the directory of the release binaries (default target/release).

BIN_DIR=${BIN_DIR:-target/release}
# Seconds to wait for a process to become ready.
WAIT_SECONDS=${WAIT_SECONDS:-120}
TARGET=
PORT=50051
VALUE_SIZE=4096
KEYS=64
THREADS=1
BATCH_SIZE=
WARMUP=100
ITERATIONS=1000
TEST=

# Sets the variables above from the command line, and SLOT_SIZE: the value
# size rounded up to a power of two of at least 64 bytes, the Global alignment.
parse_args() {
    while (( $# )); do
        case $1 in
            --batch-size)
                [[ ${2-} =~ ^[1-9][0-9]*$ ]] || { echo "$1 needs a positive integer" >&2; exit 1; }
                BATCH_SIZE=$2
                shift 2 ;;
            --target|--port|--value-size|--keys|--threads|--warmup|--iterations|--test)
                (( $# >= 2 )) || { echo "$1 needs a value" >&2; exit 1; }
                local name=${1#--}
                name=${name//-/_}
                declare -g "${name^^}=$2"
                shift 2 ;;
            *) echo "unknown option $1" >&2; exit 1 ;;
        esac
    done
    SLOT_SIZE=64
    while (( SLOT_SIZE < VALUE_SIZE )); do SLOT_SIZE=$((SLOT_SIZE * 2)); done
}

# Waits until file $1 contains $2, up to WAIT_SECONDS.
wait_for() {
    for _ in $(seq "$WAIT_SECONDS"); do
        grep -q "$2" "$1" && return
        sleep 1
    done
    echo "timed out waiting for '$2' in $1" >&2
    exit 1
}
