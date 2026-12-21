#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run tests/chaos_test.py (docs/chaos_test.md) on the `nixl.ssd_pooling` that is already installed
# for PYTHON (a NIXL wheel built by contrib/build-wheel.sh --build-ssd-pooling) instead of installing
# wheels: tools/chaos_wheels.sh (same cleanup, CHAOS_KEEP and signal handling)
# with CHAOS_USE_INSTALLED=1. Defaults differ from chaos_wheels.sh: the `default` transport,
# 8 processes and 30 s; every CHAOS_* variable of tools/chaos_wheels.sh applies.
#
# Needs: the installed NIXL (its own library path, e.g. LD_LIBRARY_PATH for an install without
# wheel), etcd on PATH.
# Env: PYTHON (default python3).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CHAOS_USE_INSTALLED=1
export CHAOS_TRANSPORT="${CHAOS_TRANSPORT:-default}"
export CHAOS_PROCS="${CHAOS_PROCS:-8}"
export CHAOS_DURATION="${CHAOS_DURATION:-30}"
exec "$root/tools/chaos_wheels.sh"
