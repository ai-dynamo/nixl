#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Generate every input that `fern check` / `fern generate` needs but that is not
# committed: the source-backed example snippets and the rendered D2 diagrams.
# CI, local builds and publishing should all run this one script.
#
# Usage: fern/scripts/prepare_docs.sh
#
# Environment:
#   NIXL_DOCS_SOURCE_REF  Git ref used in snippet source links (default: HEAD commit).
#   NIXL_DOCS_TOOLS_DIR   Where the pinned D2 is installed if it is not already on
#                         PATH (default: <repo>/.cache/fern-docs-tools).
set -euo pipefail

# Pinned D2 release. Bump the version and SHA256 together.
D2_VERSION="v0.7.1"
D2_SHA256="eb172adf59f38d1e5a70ab177591356754ffaf9bebb84e0ca8b767dfb421dad7" # linux-amd64

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
TOOLS_DIR="${NIXL_DOCS_TOOLS_DIR:-$REPO_ROOT/.cache/fern-docs-tools}"

ensure_d2() {
  if command -v d2 > /dev/null 2>&1 && [[ "$(d2 --version 2> /dev/null)" == "$D2_VERSION"* ]]; then
    return
  fi

  local os arch
  os="$(uname -s)"
  arch="$(uname -m)"
  if [[ "$os" != Linux || ! "$arch" =~ ^(x86_64|amd64)$ ]]; then
    echo "error: D2 $D2_VERSION not found on PATH and the automatic install only" \
      "supports linux-amd64. Install D2 $D2_VERSION manually." >&2
    exit 1
  fi

  local bin_dir="$TOOLS_DIR/d2-$D2_VERSION/bin"
  if [[ ! -x "$bin_dir/d2" ]]; then
    local tmp archive
    tmp="$(mktemp -d)"
    trap "rm -rf '$tmp'" EXIT
    archive="$tmp/d2.tar.gz"
    echo "Downloading D2 $D2_VERSION"
    # --retry-all-errors also retries connection resets and TLS failures.
    curl -fsSL --retry 5 --retry-delay 5 --retry-all-errors -o "$archive" \
      "https://github.com/d2lang/d2/releases/download/${D2_VERSION}/d2-${D2_VERSION}-linux-amd64.tar.gz"
    echo "${D2_SHA256}  ${archive}" | sha256sum --check
    mkdir -p "$TOOLS_DIR"
    tar -xzf "$archive" -C "$TOOLS_DIR" 2> /dev/null
  fi
  export PATH="$bin_dir:$PATH"
}

ensure_d2

python3 "$SCRIPT_DIR/generate_example_snippets.py"
bash "$SCRIPT_DIR/generate_example_diagrams.sh"
