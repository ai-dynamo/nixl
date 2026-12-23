#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# usage: scrape.sh <out-file> <interval-s> <label>=<host:port> [<label>=<host:port> ...]
# Scrapes each NIXL Prometheus exporter every <interval-s> seconds until killed.
# Output format is what nixl_telemetry.py reads.
# Network: HTTP GET http://<host:port>/metrics only for the exporters listed, 2 s timeout.
# Appends to <out-file> until stopped; stop it by its PID when the run ends.
out=$1 iv=$2; shift 2
[ -n "$out" ] && [ -n "$iv" ] && [ $# -gt 0 ] || { sed -n '4,8p' "$0"; exit 1; }
n=0
while :; do
  n=$((n + 1))
  {
    echo "=== scrape $n $(date +%FT%T.%3N%:z) ==="
    for t in "$@"; do
      echo "--- ${t%%=*} ${t#*=} ---"
      curl -s -m 2 "http://${t#*=}/metrics"
    done
  } >> "$out"
  sleep "$iv"
done
