# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inspect the exact wheel accepted by the Python bindings test runner."""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def source_identity(record):
    """Identify checkout inputs, excluding ignored files and this run's outputs."""

    def git(*args):
        return subprocess.check_output(["git", *args])

    root = Path.cwd().resolve()
    head = git("rev-parse", "HEAD").decode().strip()
    tracked = set(git("ls-files", "--cached", "-z").split(b"\0")) - {b""}
    untracked = set(
        git("ls-files", "--others", "--exclude-standard", "-z").split(b"\0")
    ) - {b""}
    outputs = [Path(record).resolve()]
    outputs.extend(
        Path(os.environ[name]).resolve()
        for name in ("CARGO_TARGET_DIR", "TMPDIR", "PIP_CACHE_DIR")
        if os.environ.get(name)
    )
    require(
        all(root != output for output in outputs),
        "Build outputs cannot be the source root",
    )
    # Ancestor temp/cache directories also contain source; exclude only nested outputs.
    outputs = [output for output in outputs if output.is_relative_to(root)]
    untracked = {
        name
        for name in untracked
        if not any(
            (root / os.fsdecode(name)).is_relative_to(output) for output in outputs
        )
    }
    digest = hashlib.sha256()
    for name in sorted(tracked | untracked):
        path = root / os.fsdecode(name)
        try:
            mode = path.lstat().st_mode & 0o170111
        except FileNotFoundError:
            entry = [os.fsdecode(name), "missing"]
        else:
            link = os.readlink(path) if path.is_symlink() else None
            content = (
                hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
            )
            entry = [os.fsdecode(name), mode, link, content]
        digest.update((json.dumps(entry) + "\n").encode())
    dirty = bool(
        git("status", "--porcelain", "--untracked-files=no", "--", ".")
    ) or bool(untracked)
    return {"head": head, "dirty": dirty, "sha256": digest.hexdigest()}


def check_source(record, expected):
    require(
        source_identity(record) == expected, "Source changed during build or acceptance"
    )


def record_source(record):
    record = Path(record).resolve()
    (record / "source.json").write_text(
        json.dumps(source_identity(record), indent=2) + "\n"
    )


def record_tested(record, wheel):
    record, wheel = Path(record).resolve(), Path(wheel).resolve()
    source = json.loads((record / "source.json").read_text())
    check_source(record, source)
    data = {
        "head": source["head"],
        "source": source,
        "wheel": str(wheel),
        "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
    }
    (record / "tested-wheel.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data))


def main(target, record):
    target = Path(target)
    record = Path(record).resolve()
    tested = json.loads((record / "tested-wheel.json").read_text())
    wheel = Path(tested["wheel"])
    require(
        wheel.parent == record / "wheels", "Tested wheel is outside this artifact run"
    )
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    require(
        digest == tested["sha256"], "Tested wheel changed before acceptance inspection"
    )
    check_source(record, tested["source"])
    head = tested["head"]
    with (
        zipfile.ZipFile(wheel) as archive,
        tempfile.TemporaryDirectory(dir=target) as scratch,
    ):
        names = archive.namelist()
        for name in ("py.typed", "_native.pyi", "__init__.pyi"):
            require(f"nixl_store/{name}" in names, f"Missing wheel resource: {name}")
        extensions = [
            name
            for name in names
            if name.startswith("nixl_store/_native.") and name.endswith(".so")
        ]
        require(len(extensions) == 1, f"Expected one native extension: {extensions}")
        extension = archive.extract(extensions[0], scratch)
        for label, args in [
            ("elf", ["readelf", "-d", extension]),
            ("ldd", ["ldd", extension]),
            ("compiler", ["readelf", "-p", ".comment", extension]),
        ]:
            result = subprocess.run(args, capture_output=True, text=True, check=True)
            (record / f"{label}.log").write_text(result.stdout)
        require(
            "NODELETE" in (record / "elf.log").read_text(),
            "Native extension lacks NODELETE",
        )
        require(
            not re.search(
                r"\blib(?:nixl|ucp|ucs|uct|cuda)", (record / "ldd.log").read_text()
            ),
            "Native extension links a forbidden transport/device library",
        )
        require(
            "rustc version 1.95.0" in (record / "compiler.log").read_text(),
            "Wrong Rust compiler",
        )
    check_source(record, tested["source"])
    data = {
        "head": head,
        "source": tested["source"],
        "wheel": str(wheel),
        "sha256": digest,
        "production_fallback": False,
        "acceptance": "Rust1.95,CPython3.12,LinuxCPU,explicit Rust peer and single-node real services",
    }
    output = json.dumps(data, indent=2) + "\n"
    (record / "final-wheel.json").write_text(output)
    # Preserve the conventional latest-result path; each run retains its own report.
    (target / "verification" / "python-bindings" / "final-wheel.json").write_text(
        output
    )
    print(json.dumps(data))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--record-source":
        record_source(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "--record-tested":
        record_tested(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
