#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
msrv_suite=all
msrv_run_group=python-msrv
msrv_test_packages=(-p nixl-store-python-bindings)
case "${1:-}" in
    --suite=peer|--suite=e2e)
        msrv_suite=${1#--suite=}
        msrv_run_group+="-$msrv_suite"
        shift
        ;;
    --skip-workspace-checks)
        shift
        ;;
    *)
        msrv_test_packages+=(-p nixl-store-nsconnector -p nixl-store-ipc -p nixl-store-types)
        ;;
esac
if [[ $# -gt 1 || ${1:-} == --* ]]; then
    echo "Usage: $0 [--suite=peer|--suite=e2e|--skip-workspace-checks] [artifact-run-directory]" >&2
    exit 2
fi
if [ "$#" -eq 1 ]; then
    msrv_run=$(realpath -e -- "$1")
fi
msrv_selected_python=
if [ "$msrv_suite" = peer ] && [ -n "${NIXL_STORE_TEST_PYTHON:-}" ]; then
    msrv_selected_python=$(command -v -- "$NIXL_STORE_TEST_PYTHON")
    # Keep symlinked paths intact so Python can find its virtual environment.
    if [[ "$msrv_selected_python" != /* ]]; then
        msrv_selected_python="$PWD/${msrv_selected_python#./}"
    fi
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
test "$(uname -s)" = Linux
export RUSTUP_TOOLCHAIN=1.95.0
rustc --version
cargo --version
CARGO_TARGET_DIR="$(realpath -m "${CARGO_TARGET_DIR:-$PWD/target/msrv-1.95}")"
export CARGO_TARGET_DIR CARGO_BUILD_JOBS=1
export TMPDIR="${TMPDIR:-$PWD/target/tmp}" PIP_CACHE_DIR="$PWD/target/python-cache"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$CARGO_TARGET_DIR" target/verification
if [ "$#" -eq 0 ]; then
    msrv_runs="$CARGO_TARGET_DIR/verification/$msrv_run_group"
    mkdir -p "$msrv_runs"
    msrv_run=$(mktemp -d "$msrv_runs/run.XXXXXX")
fi
msrv_python=python3.12
msrv_python_version=3.12
msrv_wheel_compatibility=linux
msrv_python_check='
import sys
import sysconfig

version = sys.version_info[:2]
if sys.implementation.name != "cpython" or sysconfig.get_config_var("Py_GIL_DISABLED"):
    sys.exit("The wheel runner requires conventional CPython")
if not (3, 10) <= version <= (3, 14):
    sys.exit("The wheel runner requires CPython 3.10 through 3.14")
series = f"{version[0]}.{version[1]}"
if len(sys.argv) > 1 and series != sys.argv[1]:
    sys.exit(f"The build environment requires Python {sys.argv[1]}, found {series}")
print(series)
'
if [ "$msrv_suite" = peer ]; then
    if [ -n "$msrv_selected_python" ]; then
        msrv_python="$msrv_selected_python"
        msrv_python_version=$("$msrv_python" -c "$msrv_python_check")
    fi
    msrv_wheel_compatibility="${NIXL_STORE_WHEEL_COMPATIBILITY:-linux}"
fi
# Never reuse wheel outputs, including when invoked by the acceptance wrapper.
mkdir "$msrv_run/wheels"
msrv_build_venv="$CARGO_TARGET_DIR/python312-build-venv"
if [ -n "$msrv_selected_python" ]; then
    msrv_python_key=$(printf '%s\n' "$msrv_selected_python" | sha256sum)
    msrv_build_venv="$CARGO_TARGET_DIR/python${msrv_python_version/.}-peer-build-venvs/${msrv_python_key%% *}"
fi
msrv_build_venv=$(realpath -m -- "${NIXL_STORE_BUILD_VENV:-$msrv_build_venv}")
# Nested runner tests create their own build environments.
unset NIXL_STORE_BUILD_VENV
if ! "$msrv_build_venv/bin/python" -c 'import sys; sys.exit(sys.prefix == sys.base_prefix)' 2>/dev/null; then
    # --clear deletes the directory's contents: only recreate an absent, empty or venv-like directory.
    if [ -n "$(ls -A -- "$msrv_build_venv" 2>/dev/null)" ] \
        && [ ! -e "$msrv_build_venv/pyvenv.cfg" ] \
        && [ ! -e "$msrv_build_venv/bin/python" ] && [ ! -L "$msrv_build_venv/bin/python" ]; then
        echo "Refusing to clear $msrv_build_venv: not a Python virtual environment" >&2
        exit 1
    fi
    "$msrv_python" -m venv --clear "$msrv_build_venv"
fi
export PIP_REQUIRE_VIRTUALENV=1
"$msrv_build_venv/bin/python" -c "$msrv_python_check" "$msrv_python_version" >/dev/null
"$msrv_build_venv/bin/python" python/verify_wheel.py --record-source "$msrv_run"
"$msrv_build_venv/bin/python" -m pip install -r python/requirements-dev.txt
export PYO3_PYTHON="${msrv_selected_python:-$msrv_build_venv/bin/python}"
msrv_root="$PWD"
msrv_cargo_packages=()
msrv_pytest_paths=()
if [ "$msrv_suite" != e2e ]; then
    msrv_cargo_packages+=(-p nixl-store-nsconnector-test-peer)
    msrv_pytest_paths+=("$msrv_root/python/tests")
    export NSCONNECTOR_TEST_PEER="$CARGO_TARGET_DIR/debug/nixl-store-nsconnector-test-peer"
fi
if [ "$msrv_suite" != peer ]; then
    msrv_cargo_packages+=(-p nixl-store-manager -p nixl-store-nsclient)
    msrv_pytest_paths+=("$msrv_root/python/e2e")
    export NIXL_STORE_E2E_BIN_DIR="$CARGO_TARGET_DIR/debug"
    msrv_e2e_logs="$PWD/target/verification/msrv-e2e-runtime"
    if [ "$msrv_suite" = e2e ]; then
        msrv_e2e_logs="$msrv_run/e2e-runtime"
    fi
    export NIXL_STORE_E2E_LOG_DIR="${NIXL_STORE_E2E_LOG_DIR:-$msrv_e2e_logs}"
fi
cargo build --locked "${msrv_cargo_packages[@]}"
if [ "$msrv_suite" = all ]; then
    cargo test --locked --features nixl-store-python-bindings/python "${msrv_test_packages[@]}"
    PYO3_PYTHON=/nonexistent/nixl-store-no-python cargo check --locked -p nixl-store-python-bindings --no-default-features
fi
VIRTUAL_ENV="$msrv_build_venv" "$msrv_build_venv/bin/maturin" build --release --locked --compatibility "$msrv_wheel_compatibility" --interpreter "$PYO3_PYTHON" --out "$msrv_run/wheels"
msrv_wheel=$("$msrv_build_venv/bin/python" - "$msrv_run/wheels" <<'PY'
from pathlib import Path
import sys
wheels = list(Path(sys.argv[1]).glob("nixl_store-*.whl"))
if len(wheels) != 1:
    raise SystemExit(f"Expected exactly one freshly built wheel, found {len(wheels)}")
print(wheels[0].resolve())
PY
)
msrv_install=$(mktemp -d "$CARGO_TARGET_DIR/wheel-install.XXXXXX")
trap 'rm -rf "$msrv_install"' EXIT
"$msrv_python" -m venv "$msrv_install"
"$msrv_install/bin/python" -m pip install -c "$msrv_root/python/requirements-dev.txt" pytest typing-extensions
"$msrv_install/bin/python" -m pip install --no-index --no-deps "$msrv_wheel"
(
    cd "$msrv_install"
    export PYTHONPATH="" PYTHONNOUSERSITE=1
    "$msrv_install/bin/python" - <<'PY'
from pathlib import Path
import sys
import nixl_store._native as native
if not Path(native.__file__).is_relative_to(sys.prefix):
    raise SystemExit(f"Native extension is outside the clean installation: {native.__file__}")
print("MSRV_CLEAN_EXTENSION", native.__file__)
PY
    "$msrv_install/bin/python" -m pytest "${msrv_pytest_paths[@]}" --import-mode=importlib -q
    if [ "$msrv_suite" != e2e ]; then
        cp "$msrv_root/python/typecheck_cases.py" "$msrv_install/typecheck_cases.py"
        MYPYPATH="" "$msrv_build_venv/bin/mypy" --strict --no-incremental \
            --cache-dir "$CARGO_TARGET_DIR/mypy-cache" --python-version "$msrv_python_version" \
            --python-executable "$msrv_install/bin/python" \
            "$msrv_install/typecheck_cases.py"
    fi
)
# Retain the tested wheel and its identity for standalone use and the wrapper.
"$msrv_build_venv/bin/python" python/verify_wheel.py --record-tested "$msrv_run" "$msrv_wheel"

sha256sum "$msrv_wheel"
