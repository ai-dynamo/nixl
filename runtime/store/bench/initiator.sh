#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Runs the benchmark from this node against the target started by target.sh,
# using the same options. It starts an NSClient without storage, runs the
# benchmark through it and stops it. See params.sh.
set -euo pipefail
source "$(dirname "$0")/params.sh"
parse_args "$@"
[[ -n $TARGET ]] || { echo "--target is required" >&2; exit 1; }

logs=${LOG_DIR:-$(mktemp -d)}
mkdir -p "$logs"
socket=${TMPDIR:-/tmp}/nixl-store-initiator-$$.sock
# Scalar mode allows one staging slot per worker. In batch mode the
# connector can have up to 64 live records with its default options.
staging_slots=$THREADS
if [[ -n $BATCH_SIZE ]]; then
    batch_slots=$((KEYS < 64 ? KEYS : 64))
    if (( batch_slots > staging_slots )); then
        staging_slots=$batch_slots
    fi
fi
# Initiators do not store Global objects.
cat > "$logs/initiator.toml" <<TOML
global_segment = []

[staging.buddy]
length = $((staging_slots * SLOT_SIZE))
min_buffer = $SLOT_SIZE
max_buffer = $SLOT_SIZE
TOML
"$BIN_DIR/nixl-store-nsclient" --config "$logs/initiator.toml" --manager "$TARGET:$PORT" \
    --socket "$socket" > "$logs/initiator-nsclient.log" 2>&1 &
nsclient=$!
trap 'kill $nsclient 2>/dev/null; wait $nsclient 2>/dev/null || true' EXIT

# The socket appears once the NSClient has registered with the Manager.
SECONDS=0
until [[ -S $socket ]]; do
    kill -0 "$nsclient" 2>/dev/null || { echo "NSClient exited, see $logs" >&2; exit 1; }
    ((SECONDS < WAIT_SECONDS)) || { echo "timed out waiting for $socket, see $logs" >&2; exit 1; }
    sleep 0.1
done

"$BIN_DIR/nixl-store-bench" --socket "$socket" --value-size "$VALUE_SIZE" \
    --keys "$KEYS" --threads "$THREADS" --warmup "$WARMUP" \
    --iterations "$ITERATIONS" ${TEST:+--test "$TEST"} ${BATCH_SIZE:+--batch-size "$BATCH_SIZE"}
