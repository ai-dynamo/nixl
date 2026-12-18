#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# OTLP/HTTP export of the installed `nixl.ssd_pooling` against a fake collector
# (tools/otel_check.py). The extension of a wheel built by contrib/build-wheel.sh --build-ssd-pooling always has the
# cargo feature `otel` (tools/add_ssd_pooling.py), so any such installation works.
# Env: PYTHON (default python3): the interpreter with the NIXL wheels installed.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
"${PYTHON:-python3}" "$repo/tools/otel_check.py"
