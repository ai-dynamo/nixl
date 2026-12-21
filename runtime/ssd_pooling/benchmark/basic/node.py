#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-host helper of the two-host performance benchmark (runs inside the container on each host).

Staged by benchmark/basic/run_two_host.sh together with bench_load.py (and benchmark/common/discover.py) and the unpacked NIXL
wheels (`pkg/`: `nixl` and `nixl_cu13`, with the SSD Pooling native module). Every sub-command prints one JSON
document on stdout; logs go to stderr. Exit status != 0 means the step failed.

  discover   RDMA ports/GIDs/netdevs/IPv6, NUMA nodes of NVMe + NICs, free space, tools
  fio        aggregate sequential read over the storage directories
  ib         ib_write_bw tests (--role server on the receiver B, --role client on the writer A)
  bench      bench_load.py (serve is detached; `bench-stop` ends it)
  cleanup    stop leftover processes, remove block/fio files

Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import sysconfig
import threading
import time
import urllib.request
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
# benchmark/common/discover.py, nixl_env.py: next to this file once staged, ../common in the repository.
for _dir in (HERE, os.path.join(HERE, "..", "common")):
    if os.path.isfile(os.path.join(_dir, "discover.py")):
        sys.path.insert(0, _dir)
        break
import discover  # noqa: E402
import nixl_env  # noqa: E402
from discover import read, to_int  # noqa: E402

NIXL_PREFIX = os.environ.get("NIXL_PREFIX", "/opt/nixl-install")
# Debian/Ubuntu multiarch directory of the NIXL libraries (lib/x86_64-linux-gnu, lib/aarch64-linux-gnu).
MULTIARCH = sysconfig.get_config_var("MULTIARCH") or f"{platform.machine()}-linux-gnu"
PREFIX = os.environ.get(
    "PERF_PREFIX", "nixl_ssd_pooling-perf"
)  # name prefix of everything we create


def log(*args: Any) -> None:
    print(time.strftime("%H:%M:%S"), "node:", *args, file=sys.stderr, flush=True)


def emit(doc: Any) -> None:
    print(json.dumps(doc), flush=True)


def cmd_discover(a: argparse.Namespace) -> int:
    emit(discover.discover_host([d for d in a.storage.split() if d]))
    return 0


# ------------------------------------------------------------------------------------
# fio
# ------------------------------------------------------------------------------------
def ensure_fio() -> str:
    path = shutil.which("fio")
    if path:
        return path
    log("fio missing: installing it (apt-get)")
    sudo = [] if os.geteuid() == 0 else ["sudo"]
    for cmd in (
        ["apt-get", "-qq", "update"],
        ["apt-get", "-qq", "install", "-y", "--no-install-recommends", "fio"],
    ):
        subprocess.run(
            sudo + cmd, check=True, stdout=subprocess.DEVNULL, stderr=sys.stderr
        )
    path = shutil.which("fio")
    if not path:
        raise SystemExit("fio could not be installed")
    return path


def cmd_fio(a: argparse.Namespace) -> int:
    fio = ensure_fio()
    dirs = [d for d in a.dirs.split(",") if d]
    files = [os.path.join(d, a.name) for d in dirs]
    job = [
        "[global]",
        "direct=1",
        f"bs={a.bs}",
        "ioengine=libaio",
        f"iodepth={a.iodepth}",
        "rw=read",
        "time_based",
        f"runtime={a.secs}",
        "ramp_time=2",
        "group_reporting",
        f"size={a.gib}g",
        "numjobs=1",
    ]
    for i, f in enumerate(files):
        job += [f"[j{i}]", f"filename={f}"]
    job_path = f"/tmp/{PREFIX}-fio-{os.getpid()}.fio"
    with open(job_path, "w") as f:
        f.write("\n".join(job) + "\n")
    try:
        log(
            f"fio on {files}: {a.bs} O_DIRECT libaio iodepth {a.iodepth} read, {a.secs}s"
        )
        proc = subprocess.run(
            [fio, "--output-format=json", job_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout + proc.stderr)
            raise SystemExit(f"fio failed ({proc.returncode})")
        doc = json.loads(proc.stdout[proc.stdout.index("{") :])
        job_doc = doc["jobs"][0]["read"]
        gbps = job_doc["bw_bytes"] / 1e9
        emit(
            {
                "files": files,
                "bs": a.bs,
                "iodepth": a.iodepth,
                "secs": a.secs,
                "gbps": gbps,
                "iops": job_doc.get("iops"),
                "lat_ms_mean": job_doc.get("lat_ns", {}).get("mean", 0) / 1e6,
            }
        )
        log(f"fio aggregate {gbps:.2f} GB/s")
    finally:
        os.unlink(job_path)
        if not a.keep:
            for f in files:
                try:
                    os.unlink(f)
                except OSError:
                    pass
    return 0


# ------------------------------------------------------------------------------------
# ib_write_bw
# ------------------------------------------------------------------------------------
BW_LINE = re.compile(r"^\s*(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$")


def ib_command(
    role: str, pair: dict[str, Any], port: int, cfg: dict[str, Any]
) -> list[str]:
    side = "a" if role == "client" else "b"
    cmd = [
        "ib_write_bw",
        "-d",
        pair[side + "_dev"],
        "-i",
        str(pair[side + "_port"]),
        "-x",
        str(pair[side + "_gid"]),
        "-p",
        str(port),
        "-s",
        str(cfg["size"]),
        "-q",
        str(cfg["qps"]),
        "-D",
        str(cfg["secs"]),
        "--report_gbits",
        "-F",
    ]
    if pair["family"] == "ipv6":
        # --ipv6: IPv6 GID; --ipv6-addr (a plain flag in perftest 6.20): negotiate over IPv6.
        cmd += ["--ipv6", "--ipv6-addr"]
    if role == "client":
        cmd += [pair["b_addr"]]
    return cmd


def run_ib_client(cmd: list[str], tries: int = 30) -> tuple[int, str]:
    """The client retries until the peer's server listens."""
    output = ""
    rc = 1
    for _ in range(tries):
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            timeout=int(cmd[cmd.index("-D") + 1]) + 60,
        )
        rc, output = proc.returncode, proc.stdout
        if rc == 0 or "connect" not in output.lower():
            break
        time.sleep(1.0)
    return rc, output


def cmd_ib(a: argparse.Namespace) -> int:
    cfg = json.load(sys.stdin if a.tests == "-" else open(a.tests))
    results = []
    failed = False
    for ti, test in enumerate(cfg["tests"]):
        procs: list[tuple[dict[str, Any], list[str], Any]] = []
        outputs: dict[int, tuple[int, str]] = {}
        threads = []
        for pi, pair in enumerate(test["pairs"]):
            port = cfg["port_base"] + ti * 16 + pi
            cmd = ib_command(a.role, pair, port, cfg)
            log(f"[{test['name']}] {' '.join(cmd)}")
            if a.role == "server":
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    universal_newlines=True,
                )
                procs.append((pair, cmd, proc))
            else:

                def work(idx: int = pi, command: list[str] = cmd) -> None:
                    try:
                        outputs[idx] = run_ib_client(command)
                    except subprocess.TimeoutExpired:
                        outputs[idx] = (124, "timeout")

                t = threading.Thread(target=work)
                t.start()
                threads.append(t)
        if a.role == "server":
            for pair, cmd, proc in procs:
                try:
                    text, _ = proc.communicate(timeout=cfg["secs"] + 90)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    text, _ = proc.communicate()
                    failed = True
                if proc.returncode != 0:
                    log(f"server failed ({proc.returncode}): {text[-400:]}")
                    failed = True
            continue
        for t in threads:
            t.join()
        rows = []
        for pi, pair in enumerate(test["pairs"]):
            rc, text = outputs.get(pi, (1, "no output"))
            gbit = None
            for line in text.splitlines():
                m = BW_LINE.match(line)
                if m:
                    gbit = float(m.group(4))
            if rc != 0 or gbit is None:
                log(f"client failed ({rc}): {text[-600:]}")
                failed = True
            rows.append(
                {
                    "a_dev": pair["a_dev"],
                    "b_dev": pair["b_dev"],
                    "gbit": gbit,
                    "gbps": None if gbit is None else gbit / 8,
                }
            )
        total = sum(r["gbit"] or 0.0 for r in rows)
        results.append(
            {"name": test["name"], "pairs": rows, "gbit": total, "gbps": total / 8}
        )
        log(f"[{test['name']}] {total:.2f} Gb/s = {total / 8:.2f} GB/s")
    if a.role == "client":
        emit(
            {
                "size": cfg["size"],
                "qps": cfg["qps"],
                "secs": cfg["secs"],
                "tests": results,
            }
        )
    return 1 if failed else 0


# ------------------------------------------------------------------------------------
# nixl_ssd_pooling (bench_load.py)
# ------------------------------------------------------------------------------------
def bench_env(pkg: str | None = None) -> dict[str, str]:
    """Environment of bench_load.py: the pip nixl wheel's NIXL/UCX or the container image's (NIXL_SOURCE)."""
    return nixl_env.bench_env(os.environ, NIXL_PREFIX, MULTIARCH, pkg)


def cmd_run_bench(a: argparse.Namespace) -> int:
    """Re-exec target: run bench_load.py against the staged package (no install)."""
    import runpy

    sys.meta_path[:] = [
        f
        for f in sys.meta_path
        if not ("editable" in type(f).__module__ and "nixl" in type(f).__module__)
    ]
    sys.path.insert(0, a.pkg)
    sys.argv = [a.script] + a.rest
    runpy.run_path(a.script, run_name="__main__")
    return 0


def http(
    url: str, body: dict[str, Any] | None = None, timeout: float = 5.0
) -> dict[str, Any]:
    data = None if body is None else json.dumps(body).encode()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read())  # type: ignore[no-any-return]


def url_for(addr: str, port: int) -> str:
    return f"http://[{addr}]:{port}" if ":" in addr else f"http://{addr}:{port}"


def bench_args(a: argparse.Namespace) -> list[str]:
    args = [
        a.mode,
        "--name",
        a.name,
        "--prefix",
        "perf",
        "--num-objects",
        str(a.objects),
        "--object-size",
        a.object_size,
        "--unit-bytes",
        "1MiB",
        "--disk-size",
        f"{a.disk_gib}GiB",
        "--disks",
        a.disks,
        "--http-port",
        str(a.http_port),
        "--control-host",
        a.ctrl,
        "--json-out",
        a.json_out,
    ]
    if a.mode != "serve":
        args += ["--batch", str(a.batch), "--inflight", str(a.inflight)]
        args += ["--duration", str(a.duration), "--verify", str(a.verify)]
        if a.hugepages:
            args += ["--hugepages"]
    if a.mode == "remote":
        args[args.index("--disks") : args.index("--disks") + 2] = []
    if a.cpu_node is not None:
        args += ["--cpu-node", str(a.cpu_node)]
    if a.peer_url:
        args += ["--peer-url", a.peer_url]
    if a.mode == "mixed":
        args += ["--remote-ratio", "0.5", "--serve-seconds", "1"]
    if a.ucx_devs:
        args += ["--env", f"UCX_NET_DEVICES={a.ucx_devs}"]
    if a.ucx_gid != "":
        args += ["--env", f"UCX_IB_GID_INDEX={a.ucx_gid}"]
    for item in a.env:
        args += ["--env", item]
    args += a.extra
    return args


def check_result(doc: dict[str, Any], mode: str) -> list[str]:
    """Infrastructure/correctness problems (never low throughput)."""
    errors = []
    if doc.get("error"):
        errors.append(f"error: {doc['error']}")
    if doc.get("exit_code", 0) != 0:
        errors.append(f"bench_load exit_code {doc.get('exit_code')}")
    if mode != "serve":
        bad = sum(s.get("objects_bad", 0) for s in doc.get("streams", []))
        if bad:
            errors.append(f"{bad} failed objects")
        if doc.get("mismatches"):
            errors.append(f"{doc['mismatches']} verify mismatches")
        if not doc.get("verified"):
            errors.append("no objects verified")
        if not doc.get("total_gbps"):
            errors.append("no bytes loaded")
    return errors


def last_json(path: str) -> dict[str, Any]:
    text = read(path)
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)  # type: ignore[no-any-return]
    return {}


def cmd_bench(a: argparse.Namespace) -> int:
    os.makedirs(a.outdir, exist_ok=True)
    tag = a.tag or a.mode
    a.json_out = os.path.join(a.outdir, f"{tag}.json")
    if os.path.exists(a.json_out):
        os.unlink(a.json_out)
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "_run_bench",
        a.pkg,
        a.script,
        "--",
    ] + bench_args(a)
    logfile = os.path.join(a.outdir, f"{tag}.log")
    log(f"bench {tag}: {' '.join(cmd[6:])}")
    env = bench_env(a.pkg)
    if a.detach:  # serve: stay alive, wait until the data set is stored
        busy = url_for(a.ctrl, a.http_port)
        try:
            http(busy + "/info", timeout=2)
        except Exception:  # noqa: BLE001
            pass  # nothing answers: the port is free for our server
        else:
            raise SystemExit(
                f"{busy} already answers (a leftover serve or another process holds "
                f"port {a.http_port}); stop it or set PERF_HTTP_PORT"
            )
        stdout = open(os.path.join(a.outdir, f"{tag}.out"), "w")
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=stdout,
            stderr=open(logfile, "w"),
            start_new_session=True,
        )
        with open(os.path.join(a.outdir, f"{tag}.pid"), "w") as f:
            f.write(str(proc.pid))
        deadline = time.monotonic() + a.timeout
        url = url_for(a.ctrl, a.http_port)
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                sys.stderr.write(read(logfile)[-3000:])
                raise SystemExit(f"{tag} exited early (rc {proc.returncode})")
            try:
                if http(url + "/info", timeout=3).get("ready"):
                    log(f"{tag} ready at {url} (pid {proc.pid})")
                    emit({"pid": proc.pid, "url": url})
                    return 0
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1.0)
        proc.kill()
        raise SystemExit(f"{tag} not ready after {a.timeout}s")
    out_path = os.path.join(a.outdir, f"{tag}.out")
    with open(logfile, "w") as lf, open(out_path, "w") as outf:
        child = subprocess.Popen(
            cmd,
            env=env,
            stdout=outf,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )

        def pump() -> None:
            assert child.stderr is not None
            for line in child.stderr:
                lf.write(line)
                lf.flush()
                sys.stderr.write(line)
                sys.stderr.flush()

        t = threading.Thread(target=pump, daemon=True)
        t.start()
        try:
            child.wait(timeout=a.timeout)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
            raise SystemExit(f"{tag} timed out after {a.timeout}s") from None
        t.join(5)
    doc = last_json(a.json_out) or last_json(out_path)
    errors = check_result(doc, a.mode)
    if child.returncode != 0 and not errors:
        errors.append(f"bench_load exit status {child.returncode}")
    doc["perf_errors"] = errors
    emit(doc)
    for e in errors:
        log(f"ERROR {tag}: {e}")
    return 1 if errors else 0


def cmd_bench_stop(a: argparse.Namespace) -> int:
    pidfile = os.path.join(a.outdir, f"{a.tag}.pid")
    pid = to_int(read(pidfile), 0)
    try:
        http(url_for(a.ctrl, a.http_port) + "/stop", {}, timeout=10)
    except Exception as error:  # noqa: BLE001
        log(f"stop request failed: {error}")
    alive = True
    for _ in range(120):
        if not discover.pid_alive(pid):  # exited (a zombie counts as exited)
            alive = False
            break
        time.sleep(0.5)
    if alive and pid:
        os.kill(pid, signal.SIGKILL)
    doc = last_json(os.path.join(a.outdir, f"{a.tag}.out"))
    doc["perf_errors"] = check_result(doc, "serve") if doc else ["no serve result"]
    if alive:
        doc["perf_errors"].append("serve did not stop in 60s (killed)")
    emit(doc)
    return 1 if doc["perf_errors"] else 0


def cmd_mkdirs(a: argparse.Namespace) -> int:
    """Create the storage directories (only needed when the baselines, which discover them, are off)."""
    for d in a.storage.split():
        os.makedirs(d, exist_ok=True)
    emit({"ok": True})
    return 0


# ------------------------------------------------------------------------------------
def cmd_cleanup(a: argparse.Namespace) -> int:
    for pidfile in (
        sorted(os.path.join(a.outdir, f) for f in os.listdir(a.outdir))
        if os.path.isdir(a.outdir)
        else []
    ):
        if pidfile.endswith(".pid"):
            pid = to_int(read(pidfile), 0)
            if pid:
                try:
                    os.kill(pid, signal.SIGTERM)
                    for _ in range(20):
                        if not discover.pid_alive(pid):
                            break
                        time.sleep(0.1)
                    if discover.pid_alive(pid):
                        os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
    subprocess.run(["pkill", "-x", "ib_write_bw"], check=False)
    if a.remove:
        for d in a.storage.split():
            for name in a.remove.split(","):
                path = os.path.join(d, name)
                if os.path.exists(path):
                    log(f"removing {path}")
                    os.unlink(path)
    emit({"ok": True})
    return 0


def main() -> int:
    if (
        len(sys.argv) > 4 and sys.argv[1] == "_run_bench"
    ):  # bypass argparse: raw bench_load args
        ns = argparse.Namespace(pkg=sys.argv[2], script=sys.argv[3], rest=sys.argv[4:])
        if ns.rest[:1] == ["--"]:
            ns.rest = ns.rest[1:]
        return cmd_run_bench(ns)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("discover")
    s.add_argument("--storage", required=True, help="space separated storage dirs")
    s.set_defaults(fn=cmd_discover)

    s = sub.add_parser("fio")
    s.add_argument("--dirs", required=True, help="comma separated storage dirs")
    s.add_argument("--name", default=PREFIX + "-fio.bin")
    s.add_argument("--gib", type=int, default=8, help="file size per directory")
    s.add_argument("--secs", type=int, default=10)
    s.add_argument("--bs", default="8M")
    s.add_argument("--iodepth", type=int, default=16)
    s.add_argument("--keep", action="store_true")
    s.set_defaults(fn=cmd_fio)

    s = sub.add_parser("ib")
    s.add_argument("--role", choices=["server", "client"], required=True)
    s.add_argument("--tests", default="-", help="JSON file or - for stdin")
    s.set_defaults(fn=cmd_ib)

    s = sub.add_parser("bench")
    s.add_argument(
        "--mode", choices=["serve", "local", "remote", "mixed"], required=True
    )
    s.add_argument("--tag", default=None)
    s.add_argument("--name", required=True)
    s.add_argument("--outdir", required=True)
    s.add_argument("--pkg", required=True)
    s.add_argument("--script", required=True)
    s.add_argument("--ctrl", required=True, help="own control/listen address")
    s.add_argument("--http-port", type=int, default=18080)
    s.add_argument("--peer-url", default=None)
    s.add_argument("--disks", default="")
    s.add_argument("--disk-gib", type=int, default=64)
    s.add_argument("--objects", type=int, default=8192)
    s.add_argument("--object-size", default="8MiB")
    s.add_argument("--batch", type=int, default=64)
    s.add_argument("--inflight", type=int, default=16)
    s.add_argument("--duration", type=float, default=20.0)
    s.add_argument("--verify", type=int, default=1)
    s.add_argument("--hugepages", action="store_true")
    s.add_argument("--cpu-node", type=int, default=None)
    s.add_argument("--ucx-devs", default="")
    s.add_argument("--ucx-gid", default="")
    s.add_argument("--env", action="append", default=[])
    s.add_argument("--detach", action="store_true")
    s.add_argument("--timeout", type=float, default=1800.0)
    s.add_argument("extra", nargs="*", help="further bench_load.py options (after --)")
    s.set_defaults(fn=cmd_bench)

    s = sub.add_parser("bench-stop")
    s.add_argument("--tag", default="serve")
    s.add_argument("--outdir", required=True)
    s.add_argument("--ctrl", required=True)
    s.add_argument("--http-port", type=int, default=18080)
    s.set_defaults(fn=cmd_bench_stop)

    s = sub.add_parser("mkdirs")
    s.add_argument("--storage", required=True, help="space separated storage dirs")
    s.set_defaults(fn=cmd_mkdirs)

    s = sub.add_parser("cleanup")
    s.add_argument("--outdir", required=True)
    s.add_argument("--storage", default="")
    s.add_argument(
        "--remove", default="", help="comma separated file names in each storage dir"
    )
    s.set_defaults(fn=cmd_cleanup)

    args = p.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
