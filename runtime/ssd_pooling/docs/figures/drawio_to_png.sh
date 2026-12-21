#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Export a draw.io diagram to PNG (needs the draw.io desktop CLI and xvfb-run):
#   docs/figures/drawio_to_png.sh docs/figures/NIXL_SSD_Pooling_Architecture.drawio ../../fern/docs/assets/figures/nixl-ssd-pooling/NIXL_SSD_Pooling_Architecture.png
# writes the PNG to the second argument (default: next to the .drawio file). The figure is
# published from the Fern assets, which hold the only copy of the PNG.
set -euo pipefail
xvfb-run -a drawio --no-sandbox --export --format png --border 10 --output "${2:-${1%.drawio}.png}" "$1"
