#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

# Pin the renderer so local and CI regeneration use the same version.
D2_BIN="${D2_BIN:-d2}"
if [[ "$("$D2_BIN" --version)" != 'v0.10.1' ]]; then
    echo 'D2 v0.10.1 is required.' >&2
    exit 1
fi
cd "$(dirname "$0")"
for source in initialization.d2 put.d2 get.d2 clear.d2 failure.d2; do
    "$D2_BIN" --layout=dagre --theme=0 --pad=24 "$source" "${source%.d2}-light.svg"
    "$D2_BIN" --layout=dagre --theme=200 --pad=24 "$source" "${source%.d2}-dark.svg"
done
