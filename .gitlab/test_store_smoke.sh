#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

# The non-GPU image installs rustup and uv for the CI user.
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs:/usr/local/cuda/compat/lib.real${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Override the matrix default (^shm) so this single-node smoke uses only TCP and self inside the container, without requiring RDMA.
export UCX_TLS=tcp,self
exec "$(dirname "${BASH_SOURCE[0]}")/../runtime/store/scripts/test-native-smoke.sh" "$@"
