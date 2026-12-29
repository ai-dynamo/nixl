#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# usage: scrape.sh <out-file> <interval-s> <label>=<host:port> [<label>=<host:port> ...]
# Scrapes each NIXL Prometheus exporter every <interval-s> seconds until killed.
# Output format is what nixl_telemetry.py reads.
# Network: HTTP GET http://<host:port>/metrics only for the exporters listed, 2 s timeout.
# Writes to a new/empty <out-file> until stopped; refuse a non-empty file so runs
# are not silently blended. Prefer a run-unique path such as /tmp/nixl-<run>.prom.
# Stop it by its PID when the run ends.
[ $# -ge 3 ] && [ -n "$1" ] && [ -n "$2" ] || { sed -n '4,10p' "$0"; exit 1; }
out=$1 iv=$2; shift 2
if [ -e "$out" ] && [ -s "$out" ]; then
  echo "refuse non-empty output file: $out (use a new /tmp/nixl-<run>.prom)" >&2
  exit 1
fi
n=0
while :; do
  n=$((n + 1))
  {
    echo "=== scrape $n $(date +%FT%T.%3N%:z) ==="
    for t in "$@"; do
      if body=$(curl -sf -m 2 "http://${t#*=}/metrics"); then
        echo "--- ${t%%=*} ${t#*=} ---"
        printf '%s\n' "$body"
      fi
    done
  } >> "$out"
  sleep "$iv" || exit 1
done
