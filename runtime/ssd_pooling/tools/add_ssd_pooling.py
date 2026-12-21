#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Add NIXL SSD Pooling to the NIXL backend wheel that contrib/build-wheel.sh --build-ssd-pooling built with meson.

Usage: NIXL_PREFIX=<install of the meson build> CARGO_TARGET_DIR=<dir> add_ssd_pooling.py OUT_DIR

OUT_DIR holds exactly one nixl_cu<N>-*.whl. The extension (settings: pyproject.toml) is built
with maturin against the libnixl of NIXL_PREFIX, the very one in the wheel, and the package
is added to the wheel as nixl_cu<N>/ssd_pooling (same file name). The extension finds libnixl
through the wheel's meson-python libs directory, and carries the GNU build id of the libnixl
it was linked with, which ssd_pooling/_nixl_check.py compares at import.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NoReturn

PROJECT = Path(__file__).resolve().parent.parent


def fail(message: str) -> NoReturn:
    sys.exit(f"add_ssd_pooling: {message}")


def run(*cmd: str, **kwargs) -> None:
    subprocess.run(cmd, check=True, **kwargs)


def main() -> None:
    if len(sys.argv) != 2:
        fail("usage: add_ssd_pooling.py OUT_DIR")
    wheels = list(Path(sys.argv[1]).glob("nixl_cu*-*.whl"))
    if len(wheels) != 1:
        fail(f"expected one nixl_cu*-*.whl in {sys.argv[1]}, found {len(wheels)}")
    wheel = wheels[0].resolve()
    package = wheel.name.split("-")[0]  # nixl_cu<N>
    libs = f".{package}.mesonpy.libs"  # where meson-python puts libnixl.so in the wheel

    prefix = os.environ.get("NIXL_PREFIX")
    if not prefix:
        fail("NIXL_PREFIX is not set")
    found = list(Path(prefix).rglob("libnixl.so"))
    if len(found) != 1:
        fail(f"expected one libnixl.so under {prefix}, found {len(found)}")
    sys.path.insert(0, str(PROJECT / "python" / "ssd_pooling"))
    from _nixl_check import elf_build_id

    build_id = elf_build_id(found[0])
    if not build_id:
        fail(f"no GNU build id in {found[0]}")

    env = dict(
        os.environ, NIXL_NO_STUBS_FALLBACK="1", NIXL_SSD_POOLING_NIXL_BUILD_ID=build_id
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        # rpath: libnixl in the wheel at run time; rpath-link: its dependencies at link time.
        run(
            "maturin", "build", "--out", str(tmp_dir / "maturin"), "--",
            "-C", f"link-arg=-Wl,-rpath,$ORIGIN/../../{libs}",
            "-C", f"link-arg=-Wl,-rpath-link,{found[0].parent}",
            cwd=PROJECT, env=env,
        )  # fmt: skip
        built = list((tmp_dir / "maturin").glob("nixl_ssd_pooling-*.whl"))
        if len(built) != 1:
            fail(f"expected one maturin wheel, found {len(built)}")
        python = [sys.executable, "-m", "wheel"]
        run(*python, "unpack", "--dest", str(tmp_dir / "ssd"), str(built[0]))
        run(*python, "unpack", "--dest", str(tmp_dir / "backend"), str(wheel))
        (ssd_tree,) = (tmp_dir / "ssd").iterdir()
        (backend_tree,) = (tmp_dir / "backend").iterdir()
        shutil.copytree(
            ssd_tree / "ssd_pooling", backend_tree / package / "ssd_pooling"
        )
        run(*python, "pack", "--dest-dir", str(wheel.parent), str(backend_tree))
    print(f"add_ssd_pooling: added {package}/ssd_pooling to {wheel}")


if __name__ == "__main__":
    main()
