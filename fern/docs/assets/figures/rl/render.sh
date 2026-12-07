#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

# Pin the renderer so local and CI regeneration use the same version.
D2_BIN="${D2_BIN:-d2}"
if [[ "$D2_BIN" == */* && "$D2_BIN" != /* ]]; then
    D2_BIN="$PWD/$D2_BIN"
fi
if [[ "$("$D2_BIN" --version)" != 'v0.10.1' ]]; then
    echo 'D2 v0.10.1 is required.' >&2
    exit 1
fi
cd "$(dirname "$0")"
render() {
    local theme="$1" output="$2"
    {
        sed -n 's/^# \(SPDX-.*\)$/<!-- \1 -->/p' weight-transfer.d2
        "$D2_BIN" --no-xml-tag --layout=dagre --theme="$theme" --pad=24 weight-transfer.d2 -
    } > "$output"
}
render 0 weight-transfer-light.svg
render 200 weight-transfer-dark.svg
