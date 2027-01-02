# SPDX-License-Identifier: Apache-2.0
"""Regression for #3057. Run from a prepared Linux NIXL checkout.

Use a Python environment with the build and import dependencies, auditwheel
and patchelf. Supply a same-architecture library from an older NIXL install.
Set PKG_CONFIG_PATH and LD_LIBRARY_PATH as needed for UCX and staged libraries.

python .ci/scripts/check_wheel_repair.py /old/lib/libnixl_common.so /path/to/ucx
"""

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from wheel_inspect.elf import parse_elf

COMMON = "libnixl_common.so"
PIP = [sys.executable, "-m", "pip"]


def check_wheel(wheel: Path, package: str, site: Path) -> None:
    # Check what repair actually bundled. A host copy can happen to import
    # successfully when the two versions are ABI compatible.
    libs = f".{package}.mesonpy.libs"
    with ZipFile(wheel) as archive:
        core = parse_elf(archive.read(f"{libs}/libnixl.so"))
        archive.getinfo(f"{libs}/{COMMON}")
        copies = [
            name
            for name in archive.namelist()
            if Path(name).match("libnixl_common-*.so*")
        ]
    if core is None:
        raise ValueError(f"Cannot read libnixl.so in {wheel}")

    subprocess.run(
        [*PIP, "install", "--no-index", "--no-deps", "--target", site, wheel],
        check=True,
    )
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    # Start a new interpreter for each wheel and rule out an existing install.
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import importlib, pathlib, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "module = importlib.import_module(sys.argv[2])\n"
            "pathlib.Path(module.__file__).resolve().relative_to(sys.argv[1])",
            site.resolve(),
            package,
        ],
        env=env,
    )
    if copies or COMMON not in core.needed or result.returncode:
        raise RuntimeError(
            f"{wheel}: copies={copies}, DT_NEEDED={core.needed}, "
            f"import exit={result.returncode}"
        )


def run_regression(root: Path, old_common: Path, ucx: Path) -> None:
    prefix = root / "prefix"
    subprocess.run(
        [
            *PIP,
            "wheel",
            "--no-index",
            "--no-deps",
            "--no-build-isolation",
            "-w",
            root,
            f"-Csetup-args=--prefix={prefix}",
            "-Csetup-args=--libdir=lib",
            "-Csetup-args=-Dbuild_tests=false",
            "-Csetup-args=-Dbuild_examples=false",
            "-Csetup-args=-Denable_plugins=UCX",
            f"-Csetup-args=-Ducx_path={ucx}",
            ".",
        ],
        check=True,
    )
    (wheel,) = root.glob("*.whl")
    package = wheel.name.split("-", 1)[0]
    lib = prefix / "lib"
    lib.mkdir(parents=True)
    for case in ("clean", "old"):
        if case == "old":
            shutil.copyfile(old_common, lib / COMMON)
        out = root / case
        subprocess.run(
            [
                "auditwheel",
                "repair",
                wheel,
                "--plat",
                f"manylinux_2_39_{platform.machine()}",
                "-w",
                out,
            ],
            check=True,
        )
        (repaired,) = out.glob("*.whl")
        if case == "old":
            prefix.rename(root / "hidden")
        check_wheel(repaired, package, out / "site")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old_common", type=Path)
    parser.add_argument("ucx", type=Path)
    args = parser.parse_args()
    os.environ.pop("NIXL_PREFIX", None)
    with TemporaryDirectory() as tmp:
        run_regression(Path(tmp), args.old_common, args.ucx.resolve())
