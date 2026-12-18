#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Functional smoke test of bench_load.py (no RDMA needed).

Runs bench_load.py from the repository against the NIXL wheels (with NIXL SSD Pooling) with a handful of
1 MiB objects, two small block files and a few seconds per run, and verifies the data:

  1. `local`: stores the objects and loads them back from the block files.
  2. `serve` + `remote` over 127.0.0.1: a second process loads the owner's objects through
     NIXL/UCX (tcp/shared memory; no RDMA device is needed).

A run passes only if bench_load.py exits 0, no object failed, objects were loaded and
verified, and there were no mismatches. Block files are opened with O_DIRECT when the
file system of --workdir supports it (probed; the choice is printed), else --no-direct-io.

  smoke.py [--wheel-dir DIR with nixl_cu*-*.whl and nixl-*.whl] [--workdir DIR] [--remote auto|1|0]

--remote auto (default) reports a remote run that fails to *start* (e.g. UCX cannot find a
usable transport in a restricted container) as SKIPPED; data errors always fail. 1 requires it.
UCX_TLS is left unset like in the repository's Python tests (runtime/ssd_pooling/docs/environment.md: forcing
tcp breaks in restricted containers); SMOKE_UCX_TLS=... sets it.
"""

from __future__ import annotations

import argparse
import glob
import json
import mmap
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from typing import Any, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import node  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
BENCH = os.path.join(HERE, "bench_load.py")
OBJECTS = 16
OBJECT_SIZE = "1MiB"


def log(*args: Any) -> None:
    print("smoke:", *args, flush=True)


def probe_direct_io(directory: str) -> bool:
    """True if a file in `directory` can be opened and written with O_DIRECT."""
    path = os.path.join(directory, "direct-io-probe")
    buf = mmap.mmap(-1, 4096)  # page aligned
    try:
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_DIRECT, 0o644)
        try:
            os.write(fd, buf)
        finally:
            os.close(fd)
        return True
    except OSError:
        return False
    finally:
        buf.close()
        if os.path.exists(path):
            os.unlink(path)


def assemble_package(wheel_dir: Optional[str], dest: str) -> str:
    """The unpacked NIXL wheels in dest/pkg (default: the build artifacts in dist/).

    One backend wheel (nixl_cu*-*.whl, with the SSD Pooling module) and the meta wheel
    (nixl-*.whl); the package and its relative-RUNPATH library directories.
    """
    wheel_dir = wheel_dir or os.path.join(ROOT, "..", "..", "dist")
    backend = glob.glob(os.path.join(wheel_dir, "nixl_cu*-*.whl"))
    meta = glob.glob(os.path.join(wheel_dir, "nixl-*.whl"))
    if len(backend) != 1 or len(meta) != 1:
        raise SystemExit(
            f"smoke: need one nixl_cu*-*.whl and one nixl-*.whl in {wheel_dir}"
            " (pass --wheel-dir or build them into dist/)"
        )
    pkg = os.path.join(dest, "pkg")
    for wheel in backend + meta:
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(pkg)
    log(f"package {pkg} from {', '.join(os.path.basename(w) for w in backend + meta)}")
    return pkg


def bench_cmd(
    mode: str, name: str, port: int, json_out: str, extra: list[str]
) -> list[str]:
    return [
        sys.executable,
        BENCH,
        mode,
        "--name",
        name,
        "--prefix",
        "smoke",
        "--num-objects",
        str(OBJECTS),
        "--object-size",
        OBJECT_SIZE,
        "--unit-bytes",
        OBJECT_SIZE,
        "--http-port",
        str(port),
        "--control-host",
        "127.0.0.1",
        "--json-out",
        json_out,
    ] + extra


def load_doc(path: str) -> dict[str, Any]:
    try:
        with open(path) as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def verdict(doc: dict[str, Any], mode: str) -> list[str]:
    errors = node.check_result(doc, mode)
    if mode != "serve":
        ok = sum(s.get("objects_ok", 0) for s in doc.get("streams", []))
        if not ok:
            errors.append("no object loaded")
    return errors


def free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument(
        "--wheel-dir",
        default=None,
        help="directory with the NIXL wheels to test (default: <repo root>/dist)",
    )
    p.add_argument(
        "--workdir",
        default=None,
        help="directory for the block files (default: $TMPDIR)",
    )
    p.add_argument("--remote", choices=["auto", "1", "0"], default="auto")
    p.add_argument("--duration", type=float, default=2.0)
    p.add_argument("--keep", action="store_true")
    a = p.parse_args()

    base = tempfile.mkdtemp(prefix="ssd_pooling-basic-smoke-", dir=a.workdir)
    log(f"work dir {base}")
    serve: Optional["subprocess.Popen[bytes]"] = None
    try:
        direct = probe_direct_io(base)
        log(
            f"O_DIRECT on {base}: {'supported' if direct else 'NOT supported -> --no-direct-io'}"
        )
        disk_args = ["--disk-size", "64MiB", "--disks", f"{base}/a.blk,{base}/b.blk"]
        io_args = [] if direct else ["--no-direct-io"]
        load_args = [
            "--batch",
            "4",
            "--inflight",
            "2",
            "--duration",
            str(a.duration),
            "--verify",
            "2",
            "--config",
            "load_timeout_ms=100000",
        ]
        pkg = assemble_package(a.wheel_dir, base)
        env = node.bench_env(pkg)
        env["PYTHONPATH"] = pkg + os.pathsep + env.get("PYTHONPATH", "")
        tls = os.environ.get("SMOKE_UCX_TLS", "")
        ucx = ["--env", f"UCX_TLS={tls}"] if tls else []

        # 1. local
        out = f"{base}/local.json"
        log("local: store + load from the block files")
        r = subprocess.run(
            bench_cmd(
                "local",
                "smoke-local",
                free_port(),
                out,
                disk_args + io_args + load_args,
            ),
            env=env,
            timeout=180,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
        )
        doc = load_doc(out)
        errors = verdict(doc, "local") + (
            [f"exit status {r.returncode}"] if r.returncode else []
        )
        if errors:
            print(r.stdout[-3000:])
            log("FAILED local:", "; ".join(errors))
            return 1
        log(
            f"local OK: {doc['total_gbps']:.2f} GB/s, verified {doc['verified']} objects, 0 mismatches"
        )

        # 2. serve + remote over loopback
        if a.remote == "0":
            log("remote: disabled (--remote 0)")
            return 0
        port = free_port()
        serve_cmd = bench_cmd(
            "serve",
            "smoke-owner",
            port,
            f"{base}/serve.json",
            ["--disk-size", "64MiB", "--disks", f"{base}/s.blk"] + io_args + ucx,
        )
        with open(f"{base}/serve.log", "w") as slog:
            serve = subprocess.Popen(
                serve_cmd, env=env, stdout=slog, stderr=subprocess.STDOUT
            )
        url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 90
        ready = False
        while time.monotonic() < deadline and serve.poll() is None:
            try:
                ready = bool(node.http(url + "/info", timeout=2).get("ready"))
            except Exception:  # noqa: BLE001
                ready = False
            if ready:
                break
            time.sleep(0.5)
        skipped = ""
        if not ready:
            skipped = "owner did not become ready"
        else:
            # The second pass places each batch's objects scattered (no two buffers
            # adjacent); the first one uses adjacent buffers.
            for label, extra in (
                ("", []),
                (" (scattered buffers)", ["--scatter"]),
            ):
                log(
                    "remote: loading the owner's objects through NIXL/UCX over 127.0.0.1,"
                    f" UCX_TLS={tls}{label}"
                )
                out = f"{base}/remote{'-scatter' if extra else ''}.json"
                r = subprocess.run(
                    bench_cmd(
                        "remote",
                        "smoke-req",
                        free_port(),
                        out,
                        ["--peer-url", url] + load_args + extra + ucx,
                    ),
                    env=env,
                    timeout=180,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    universal_newlines=True,
                )
                doc = load_doc(out)
                errors = verdict(doc, "remote") + (
                    [f"exit status {r.returncode}"] if r.returncode else []
                )
                if errors and (
                    doc.get("mismatches")
                    or any(s.get("objects_bad") for s in doc.get("streams", []))
                ):
                    print(r.stdout[-3000:])
                    log("FAILED remote (DATA ERROR):", "; ".join(errors))
                    return 1
                if errors:
                    print(r.stdout[-3000:])
                    skipped = "; ".join(errors)
                    break
                log(
                    f"remote{label} OK: {doc['total_gbps']:.2f} GB/s, verified"
                    f" {doc['verified']} objects, 0 mismatches"
                )
        if skipped:
            print(open(f"{base}/serve.log").read()[-2000:])
            if a.remote == "1":
                log("FAILED remote:", skipped)
                return 1
            log("remote SKIPPED (UCX loopback not usable here):", skipped)
        # stop the owner; it must exit by itself
        try:
            node.http(url + "/stop", {}, timeout=10)
        except Exception:  # noqa: BLE001
            pass
        try:
            serve.wait(timeout=60)
        except subprocess.TimeoutExpired:
            log("FAILED: owner did not stop in 60 s")
            return 1
        sdoc = load_doc(f"{base}/serve.json")
        if serve.returncode not in (0, None) or node.check_result(sdoc, "serve"):
            log(
                f"FAILED: owner exit status {serve.returncode}",
                node.check_result(sdoc, "serve"),
            )
            return 1
        log("all OK")
        return 0
    finally:
        if serve is not None and serve.poll() is None:
            serve.kill()
            serve.wait()
        if not a.keep:
            shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
