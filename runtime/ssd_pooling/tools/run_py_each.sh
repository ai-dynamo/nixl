#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Run each given test id (module.Class or module.Class.test) in its own process
# (several Agents with disks in one process crash NIXL's POSIX backend), and summarise.
# Usage: SKIP_BUILD=1 tools/run_py_each.sh test_store_load.StoreLoadTest ...
# Env: TIMEOUT (seconds per test id, default 120), LOGDIR (default /tmp/py_each).
here="$(cd "$(dirname "$0")" && pwd)"
logdir="${LOGDIR:-/tmp/py_each}"
mkdir -p "$logdir"
fail=0
for t in "$@"; do
  log="$logdir/$t.log"
  if timeout "${TIMEOUT:-120}" "$here/run_py_tests.sh" "$t" >"$log" 2>&1; then
    echo "PASS $t"
  else
    echo "FAIL $t (rc=$?, log $log)"
    fail=1
  fi
done
exit $fail
