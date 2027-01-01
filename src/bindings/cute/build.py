# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build source-matched NIXL device bitcode for CuTe."""

import argparse
import logging
import re
import shlex
import subprocess
import tempfile
from pathlib import Path


def clean_ir(text):
    """Remove optimized IR annotations that CuTe 4.5.1 libNVVM cannot read."""
    ids = re.findall(r"^(!\d+)\s*=.*nvvm-reflect-ftz.*$", text, re.MULTILINE)
    lines = []
    for line in text.splitlines():
        if line.startswith("attributes #"):
            # Older readers do not recognize this LLVM 22 optimization hint.
            parts = re.split(r'("(?:\\.|[^"\\])*")', line)
            for i in range(0, len(parts), 2):
                parts[i] = re.sub(r"(?<=\s)nocreateundeforpoison(?=\s|})", "", parts[i])
            line = "".join(parts)
        # LLVM 22 dropped the size operand. libNVVM expects the older signature.
        # Lifetime markers are optional after the shim has been optimized.
        if re.search(r"@llvm\.lifetime\.(start|end)\.p\d+\(ptr\b", line):
            continue
        if any(line.startswith(f"{key} =") for key in ids):
            continue
        if line.startswith("!llvm.module.flags ="):
            for key in ids:
                line = re.sub(rf"\s*{re.escape(key)}(?!\d),?", "", line)
            line = re.sub(r"!\{\s*,?\s*", "!{", line)
            line = re.sub(r",\s*}", "}", line)
        if line.startswith("define "):
            # Only strip the function alignment emitted by opt. Pointer
            # parameters and return values can carry their own alignment.
            signature, close, attributes = line.rpartition(")")
            line = signature + close + re.sub(r" align [0-9]+\b", "", attributes)
        lines.append(line)
    return "\n".join(lines) + "\n"


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ucx", required=True, type=Path)
    parser.add_argument("--arch", required=True, help="e.g. sm_90 or sm_100")
    parser.add_argument("--cuda", type=Path, default=Path("/usr/local/cuda"))
    parser.add_argument("--llvm", type=Path, default=Path("/usr/lib/llvm-22/bin"))
    parser.add_argument(
        "--llvm-as", type=Path, default=Path("/usr/lib/llvm-21/bin/llvm-as")
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--depfile", type=Path)
    args = parser.parse_args()
    version = subprocess.run(
        [str(args.llvm_as), "--version"], check=True, text=True, capture_output=True
    ).stdout
    if not re.search(r"\bLLVM version 21\.", version):
        parser.error(f"--llvm-as requires LLVM 21; got: {version.strip()}")
    here = Path(__file__).resolve().parent
    root = here.parents[2]
    output = args.output or here / f"libnixl_device_{args.arch}.bc"
    dependencies = ["-MD", "-MF", args.depfile, "-MQ", output] if args.depfile else []
    if not (args.ucx / "include/ucp/api/device/ucp_device_impl.h").is_file():
        parser.error("UCX device development headers are required")
    includes = [
        here / "compat",
        root / "src/api/device",
        root / "src/api/cpp",
        root / "src/utils",
        args.ucx / "include",
        args.cuda / "include/cccl",
    ]
    doca = subprocess.run(
        ["pkg-config", "--cflags", "doca-gpunetio"], text=True, capture_output=True
    )
    extra = shlex.split(doca.stdout) if doca.returncode == 0 else []

    def run(tool, *flags):
        subprocess.run([str(args.llvm / tool), *map(str, flags)], check=True)

    with tempfile.TemporaryDirectory() as tmp:
        raw, optimized, cleaned = (
            Path(tmp) / name for name in ("raw.bc", "opt.ll", "clean.ll")
        )
        run(
            "clang++",
            "-std=gnu++20",  # UCX GDA headers use GNU typeof.
            "-fdelayed-template-parsing",  # GDA completes request types after templates.
            "-x",
            "cuda",
            "--cuda-device-only",
            f"--cuda-path={args.cuda}",
            f"--cuda-gpu-arch={args.arch}",
            "-Wno-unknown-cuda-version",
            "-D_NV_RSQRT_SPECIFIER=",
            "-DNDEBUG",
            "-O3",
            "-emit-llvm",
            "-c",
            *(f"-I{path}" for path in includes),
            *extra,
            *dependencies,
            here / "device.cu",
            "-o",
            raw,
        )
        run(
            "opt",
            "--passes=internalize,inline,globaldce",
            "-internalize-public-api-list=cute_nixl_put,cute_nixl_atomic_add,"
            "cute_nixl_flush,cute_nixl_get_xfer_status",
            "-S",
            raw,
            "-o",
            optimized,
        )
        cleaned.write_text(clean_ir(optimized.read_text()))
        subprocess.run([str(args.llvm_as), str(cleaned), "-o", str(output)], check=True)
    logging.info("Built %s; rebuild after changing NIXL/UCX/GPU.", output)


if __name__ == "__main__":
    main()
