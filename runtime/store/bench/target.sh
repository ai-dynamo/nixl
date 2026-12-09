#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Starts the Manager and a storage peer on this node, the target of the
# benchmark. Run it first, wait for "target ready", then run initiator.sh on
# another node with the same options. Stop it with Ctrl-C. See params.sh.
set -euo pipefail
source "$(dirname "$0")/params.sh"
parse_args "$@"

logs=${LOG_DIR:-$(mktemp -d)}
mkdir -p "$logs"
trap 'exit 1' INT TERM
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT

"$BIN_DIR/nixl-store-manager" --listen "0.0.0.0:$PORT" > "$logs/manager.log" 2>&1 &
wait_for "$logs/manager.log" "Manager started"

# One staging buffer, the smallest NSClient accepts, and a Global segment of
# one object size with room for four times the keys: an upsert holds the old
# and the new value of a key, and cleared slots are released a little after
# the clear completes.
cat > "$logs/target.toml" <<TOML
[staging.buddy]
length = $SLOT_SIZE
min_buffer = $SLOT_SIZE
max_buffer = $SLOT_SIZE

[[global_segment]]
length = $((4 * KEYS * SLOT_SIZE))
min_object = $SLOT_SIZE
max_object = $SLOT_SIZE
TOML
"$BIN_DIR/nixl-store-nsclient" --config "$logs/target.toml" --manager "127.0.0.1:$PORT" \
    --socket "${TMPDIR:-/tmp}/nixl-store-target-$$.sock" > "$logs/peer.log" 2>&1 &
wait_for "$logs/peer.log" "NSClient started"
echo "target ready on port $PORT, logs in $logs"

wait -n || true
echo "a target process exited, see $logs" >&2
exit 1
