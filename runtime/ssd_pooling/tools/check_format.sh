#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Repository-wide checks that no language tool covers: SPDX headers and shellcheck. Runs over
# the files git tracks under runtime/ssd_pooling, so run it from a checkout. The pre-commit hook `check-format` runs it; it exits non-zero if any check fails.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)/runtime/ssd_pooling"

rc=0

# Every source and config file starts with the SPDX header. Markdown, JSON, test fixtures and
# generated files (Cargo.lock) can't carry a comment or don't need one.
check_spdx() {
    local missing
    missing=$(git ls-files -- '*.rs' '*.py' '*.pyi' '*.sh' '*.toml' '*.yml' '*.yaml' '*Dockerfile' |
        while read -r f; do
            head -n 5 "$f" | grep -q 'SPDX-License-Identifier: Apache-2.0' || echo "$f"
        done)
    if [[ -n $missing ]]; then
        echo "SPDX header missing (see any .rs file for the text):" >&2
        while read -r f; do echo "  $f" >&2; done <<<"$missing"
        return 1
    fi
}

check_shellcheck() {
    if ! command -v shellcheck >/dev/null; then
        echo "shellcheck not found: pip install shellcheck-py==0.10.0.1" >&2
        return 1
    fi
    git ls-files -z -- '*.sh' | xargs -0 shellcheck -x -P SCRIPTDIR
}

if check_spdx; then echo "spdx: OK"; else echo "spdx: FAILED" >&2; rc=1; fi
if check_shellcheck; then echo "shellcheck: OK"; else echo "shellcheck: FAILED" >&2; rc=1; fi

exit $rc
