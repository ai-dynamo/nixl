#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

TIER="fast"
BUILD_DIR="${BUILD_DIR:-}"
COVERAGE=false
SKIP_BUILD=false
ONLY=""

usage() {
    cat <<'EOF'
Usage: scripts/run_cpu_tests.sh [OPTIONS]

Build and run NIXL CPU-only tests with optional code coverage.

Options:
  --tier=fast|service|all    Test tier to run (default: fast)
  --only=cpp|python|rust     Run only one language suite (default: cpp + python)
  --build-dir=<dir>          Meson build directory (default: build-cpu or build-cpu-cov)
  --coverage                 Enable gcovr / pytest-cov / cargo-llvm-cov reports
  --skip-build               Skip Meson setup and Ninja build
  -h, --help                 Show this help message and exit
EOF
}

die() { echo "ERROR: $*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tier=*)      TIER="${1#*=}" ;;
        --only=*)      ONLY="${1#*=}" ;;
        --build-dir=*) BUILD_DIR="${1#*=}"; [[ -n "$BUILD_DIR" ]] || die "Empty --build-dir" ;;
        --coverage)    COVERAGE=true ;;
        --skip-build)  SKIP_BUILD=true ;;
        -h|--help)     usage; exit 0 ;;
        *)             die "Unknown option: $1 (use --help for usage)" ;;
    esac
    shift
done

case "$TIER" in
    fast|service|all) ;;
    *) die "Invalid --tier '$TIER' (expected: fast, service, or all)" ;;
esac

case "$ONLY" in
    ""|cpp|python|rust) ;;
    *) die "Invalid --only '$ONLY' (expected: cpp, python, or rust)" ;;
esac

if [[ -z "$BUILD_DIR" ]]; then
    BUILD_DIR=$([[ "$COVERAGE" == true ]] && echo "build-cpu-cov" || echo "build-cpu")
fi

run_cpp() {
    if [[ "$SKIP_BUILD" == false ]]; then
        local meson_args=(
            --buildtype=debug
            -Ddisable_cuda=true
            -Dbuild_tests=true
            "-Db_coverage=${COVERAGE}"
        )
        if [[ -f "$BUILD_DIR/build.ninja" ]]; then
            meson setup --reconfigure "$BUILD_DIR" "${meson_args[@]}"
        else
            meson setup "$BUILD_DIR" "${meson_args[@]}"
        fi
        ninja -C "$BUILD_DIR"
    elif [[ ! -f "$BUILD_DIR/build.ninja" ]]; then
        die "Build directory '$BUILD_DIR' is not configured; run without --skip-build"
    fi

    local test_args=(--print-errorlogs)
    case "$TIER" in
        fast)    test_args+=(--suite cpu-fast) ;;
        service) test_args+=(--suite cpu-service) ;;
        all)     test_args+=(--suite cpu-fast --suite cpu-service) ;;
    esac
    meson test -C "$BUILD_DIR" "${test_args[@]}"

    if [[ "$COVERAGE" == true ]]; then
        local xml_report="${BUILD_DIR}/coverage-cpp.xml"
        gcovr -r "$REPO_ROOT" "$BUILD_DIR" \
            --filter "${REPO_ROOT}/src/" \
            --exclude 'src/api/device/gpu/' \
            --exclude '.*_test\.cpp' \
            --txt - --txt-metric line \
            --xml "$xml_report" --xml-pretty
        echo "C++ coverage XML written to ${xml_report}"
    fi
}

run_python() {
    local marker
    case "$TIER" in
        fast)    marker="cpu_fast" ;;
        service) marker="cpu_service" ;;
        all)     marker="cpu_fast or cpu_service" ;;
    esac

    local pytest_args=(-m "$marker")
    if [[ "$COVERAGE" == true ]]; then
        mkdir -p "$BUILD_DIR"
        pytest_args+=(--cov=nixl "--cov-report=xml:${BUILD_DIR}/coverage-py.xml" --cov-report=term-missing)
    fi
    pytest "${pytest_args[@]}" test/python
}

run_rust() {
    local cmd=(cargo test --workspace)
    if [[ "$COVERAGE" == true ]] && cargo llvm-cov --version >/dev/null 2>&1; then
        mkdir -p "$BUILD_DIR"
        cmd=(cargo llvm-cov --workspace --lcov --output-path "${BUILD_DIR}/coverage-rust.lcov")
    elif [[ "$COVERAGE" == true ]]; then
        echo "WARNING: cargo-llvm-cov not found; running cargo test without Rust coverage." >&2
    fi

    case "$TIER" in
        fast)    "${cmd[@]}" --features stub-api ;;
        service) "${cmd[@]}" ;;
        all)
            cargo test --workspace --features stub-api
            "${cmd[@]}"
            ;;
    esac
}

case "$ONLY" in
    "")     run_cpp; run_python ;;
    cpp)    run_cpp ;;
    python) run_python ;;
    rust)   run_rust ;;
esac
