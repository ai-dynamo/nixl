# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests of benchmark/basic/plan.py (pairing plan, report) and node.py helpers."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
BASIC = os.path.join(HERE, "..")
COMMON = os.path.join(BASIC, "..", "common")
sys.path.insert(0, COMMON)
sys.path.insert(0, os.path.join(COMMON, "tests"))
sys.path.insert(0, BASIC)
import discover  # noqa: E402
import fake_hosts  # noqa: E402
import node  # noqa: E402

FIX = ""  # temp dir with the fake_hosts trees, made by setUpModule
GIB = 2**30


def setUpModule() -> None:
    global FIX
    tmp = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(tmp.cleanup)
    FIX = tmp.name
    fake_hosts.make_all(FIX)


def host_doc(name: str, numa: int) -> dict[str, Any]:
    root = os.path.join(FIX, name)
    return {
        "hostname": name,
        "kernel": "6.8.0",
        "cpus": 128,
        "mem_total_gib": 1024.0,
        "thp": "[always] madvise never",
        "rdma": discover.discover_rdma(
            root + "/sys/class/infiniband", root + "/proc/net/if_inet6"
        ),
        "storage": [
            {
                "dir": f"/mnt/nvme{i}",
                "exists": True,
                "writable": True,
                "free_bytes": 500 * GIB,
                "fstype": "xfs",
                "numa": numa,
            }
            for i in (0, 1, 2)
        ],
    }


def run_plan(
    *args: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    full = {k: v for k, v in os.environ.items() if not k.startswith("PERF_")}
    full.update(env or {})
    return subprocess.run(
        [sys.executable, os.path.join(BASIC, "plan.py"), *args],
        env=full,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=60,
    )


class Pair(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = self.tmp.name + "/out"
        for side, name, numa in (("A", "host_a", 1), ("B", "host_b", 0)):
            with open(f"{self.tmp.name}/{side}.json", "w") as f:
                json.dump(host_doc(name, numa), f)

    def pair(self, **env: str) -> subprocess.CompletedProcess[str]:
        env.setdefault("PERF_OBJECTS", "64")
        env.setdefault("PERF_DISK_GIB", "8")
        return run_plan(
            "pair",
            "--a",
            self.tmp.name + "/A.json",
            "--b",
            self.tmp.name + "/B.json",
            "--out",
            self.out,
            env=env,
        )

    def env_file(self) -> dict[str, str]:
        result = {}
        with open(self.out + "/plan.env") as f:
            for line in f:
                key, _, value = line.rstrip("\n").partition("=")
                result[key] = shlex.split(value)[0] if value else ""
        return result

    def test_ipv6_by_default(self) -> None:
        r = self.pair()
        self.assertEqual(r.returncode, 0, r.stderr)
        env = self.env_file()
        self.assertEqual(env["A_CTRL"], "2620:0:a::10")
        self.assertEqual(env["B_CTRL"], "2620:0:a::20")
        self.assertEqual(env["A_URL"], "http://[2620:0:a::10]:18080")
        self.assertEqual(env["A_UCX_DEVS"], "mlx5_0:1,mlx5_1:1")
        self.assertEqual(env["B_UCX_DEVS"], "mlx5_0:1,mlx5_1:1")
        self.assertEqual(env["A_UCX_GID"], "")  # GIDs differ per device: UCX default
        self.assertEqual(env["A_CPU_NODE"], "1")
        self.assertEqual(env["B_CPU_NODE"], "0")
        self.assertEqual(
            env["DISKS"],
            "/mnt/nvme0/nixl_ssd_pooling-perf.blk,/mnt/nvme1/nixl_ssd_pooling-perf.blk,"
            "/mnt/nvme2/nixl_ssd_pooling-perf.blk",
        )
        with open(self.out + "/ib_tests.json") as f:
            ib = json.load(f)
        self.assertEqual(
            [t["name"] for t in ib["tests"]][-1], "all 2 pairs concurrently"
        )
        with open(self.out + "/plan.json") as f:
            plan = json.load(f)
        self.assertEqual({p["family"] for p in plan["pairs"]}, {"ipv6"})

    def test_ipv4_and_ctrl_override(self) -> None:
        r = self.pair(PERF_ADDR_FAMILY="ipv4", PERF_CTRL_ADDR_B="10.9.9.9")
        self.assertEqual(r.returncode, 0, r.stderr)
        env = self.env_file()
        self.assertEqual(env["A_CTRL"], "10.1.0.10")
        self.assertEqual(env["B_CTRL"], "10.9.9.9")
        self.assertEqual(env["A_URL"], "http://10.1.0.10:18080")
        self.assertEqual(env["A_UCX_GID"], "")

    def test_explicit_pair(self) -> None:
        r = self.pair(PERF_PAIRS="mlx5_1:mlx5_0")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.env_file()["A_UCX_DEVS"], "mlx5_1:1")
        self.assertEqual(self.env_file()["B_UCX_DEVS"], "mlx5_0:1")
        self.assertEqual(self.env_file()["A_UCX_GID"], "5")  # one pair: its GID index
        self.assertEqual(self.env_file()["B_UCX_GID"], "3")

    def test_errors(self) -> None:
        for env in (
            {"PERF_ADDR_FAMILY": "ipx"},
            {"PERF_PAIRS": "mlx5_2:mlx5_0"},
            {"PERF_OBJECTS": "100000"},  # block files too small
            {"PERF_DISK_GIB": "600"},  # more than free
        ):
            r = self.pair(**env)
            self.assertEqual(r.returncode, 1, env)
            self.assertIn("ERROR", r.stderr)

    def test_no_common_family(self) -> None:
        with open(self.tmp.name + "/B.json", "w") as f:
            json.dump(host_doc("host_c", 0), f)
        r = self.pair(PERF_ADDR_FAMILY="ipv6")
        self.assertEqual(r.returncode, 1)
        self.assertIn("no RDMA device pair", r.stderr)
        r = self.pair(PERF_ADDR_FAMILY="auto")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.env_file()["B_CTRL"], "10.1.0.30")


def stream(name: str, gbps: float, p50: float, p99: float) -> dict[str, Any]:
    return {
        "name": name,
        "gbps": gbps,
        "objects_ok": 100,
        "objects_bad": 0,
        "served_by": {"A": 100},
        "lat_ms": {"p50": p50, "p99": p99, "max": p99, "mean": p50},
    }


class Report(unittest.TestCase):
    def test_render(self) -> None:
        with tempfile.TemporaryDirectory() as out:
            os.makedirs(out + "/raw")
            for side, name, numa in (("A", "host_a", 1), ("B", "host_b", 0)):
                with open(f"{out}/raw/discover_{side}.json", "w") as f:
                    json.dump(host_doc(name, numa), f)
            r = run_plan(
                "pair",
                "--a",
                out + "/raw/discover_A.json",
                "--b",
                out + "/raw/discover_B.json",
                "--out",
                out,
                env={"PERF_OBJECTS": "64", "PERF_DISK_GIB": "8"},
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            docs = {
                "fio_A": {"gbps": 20.0},
                "fio_B": {"gbps": 10.0},
                "ib": {
                    "tests": [
                        {
                            "name": "all 2 pairs concurrently",
                            "gbit": 160.0,
                            "gbps": 20.0,
                        }
                    ]
                },
                "nx_local": {
                    "total_gbps": 9.0,
                    "verified": 10,
                    "mismatches": 0,
                    "streams": [stream("local", 9.0, 40, 90)],
                },
                "nx_remote": {
                    "total_gbps": 15.0,
                    "verified": 10,
                    "mismatches": 0,
                    "streams": [stream("remote", 15.0, 50, 120)],
                },
                "nx_mixed": {
                    "total_gbps": 25.0,
                    "verified": 10,
                    "mismatches": 0,
                    "perf_errors": ["1 verify mismatches"],
                    "streams": [
                        stream("local", 10.0, 40, 90),
                        stream("remote", 15.0, 60, 150),
                    ],
                },
            }
            for name, doc in docs.items():
                with open(f"{out}/raw/{name}.json", "w") as f:
                    json.dump(doc, f)
            r = run_plan(
                "report",
                "--out",
                out,
                env={"PERF_STATUS": "passed", "HOST_A": "ha", "HOST_B": "hb"},
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            with open(out + "/perf-results.txt") as f:
                text = f.read()
        self.assertIn("status      : passed", text)
        self.assertIn("ipv6: A mlx5_0:1 gid 3 2620:0:a::10 (ens1f0, NUMA 1)", text)
        self.assertIn("fio seq read, all storage dirs  A: 20.00 GB/s", text)
        self.assertIn("network aggregate (A -> B): 20.00 GB/s", text)
        rows = {
            ln.split()[0]: ln
            for ln in text.splitlines()
            if ln.startswith("  ")
            and ln.split()[:1]
            and ln.split()[0] in ("local", "remote", "mixed")
        }
        self.assertIn("90%", rows["local"])  # 9 / B fio 10
        self.assertIn("40 / 90", rows["local"])
        self.assertIn("75%", rows["remote"])  # 15 / min(net 20, A fio 20)
        self.assertIn("83%", rows["mixed"])  # 25 / (10 + 20)
        self.assertIn("ERRORS: 1 verify mismatches", rows["mixed"])
        self.assertIn("60 / 150", rows["mixed"])  # worst-p99 stream

    def test_missing_data_renders(self) -> None:
        with tempfile.TemporaryDirectory() as out:
            r = run_plan("report", "--out", out, env={"PERF_STATUS": "FAILED (exit 1)"})
            self.assertEqual(r.returncode, 0, r.stderr)
            with open(out + "/perf-results.txt") as f:
                text = f.read()
        self.assertIn("status      : FAILED (exit 1)", text)
        self.assertIn("ib_write_bw: n/a", text)
        self.assertIn("local        n/a", text)


class NodeHelpers(unittest.TestCase):
    def test_check_result(self) -> None:
        ok = {
            "total_gbps": 1.0,
            "verified": 4,
            "mismatches": 0,
            "streams": [{"objects_bad": 0}],
        }
        self.assertEqual(node.check_result(ok, "local"), [])
        bad = {
            "total_gbps": 0,
            "verified": 0,
            "mismatches": 2,
            "streams": [{"objects_bad": 3}],
            "error": "x",
        }
        errors = node.check_result(bad, "local")
        self.assertEqual(len(errors), 5, errors)
        self.assertEqual(node.check_result({}, "serve"), [])

    def test_url_for(self) -> None:
        self.assertEqual(node.url_for("fd00::1", 18080), "http://[fd00::1]:18080")
        self.assertEqual(node.url_for("10.0.0.1", 1), "http://10.0.0.1:1")

    def test_bench_args(self) -> None:
        ns = argparse.Namespace(
            mode="remote",
            name="perf-b",
            objects=64,
            object_size="8MiB",
            disk_gib=8,
            disks="/s/a.blk",
            http_port=18080,
            ctrl="fd00::2",
            json_out="/o/remote.json",
            batch=64,
            inflight=16,
            duration=5.0,
            verify=1,
            hugepages=True,
            cpu_node=1,
            peer_url="http://[fd00::1]:18080",
            ucx_devs="mlx5_0:1",
            ucx_gid="3",
            env=["A=B"],
            extra=[],
        )
        args = node.bench_args(ns)
        self.assertEqual(args[0], "remote")
        self.assertNotIn("--disks", args)  # remote requesters are diskless
        for item in (
            "--hugepages",
            "--cpu-node",
            "UCX_NET_DEVICES=mlx5_0:1",
            "UCX_IB_GID_INDEX=3",
            "A=B",
            "http://[fd00::1]:18080",
        ):
            self.assertIn(item, args)


FAKE_SERVE = textwrap.dedent(
    """
    import http.server, json, os, sys
    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers()
            self.wfile.write(b"{}"); self.wfile.flush()
            os._exit(0)
        def log_message(self, *a): pass
    http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
    """
)


class BenchStopZombie(unittest.TestCase):
    """bench-stop must treat an exited but unreaped serve (zombie) as stopped."""

    def test_zombie_serve_counts_as_stopped(self) -> None:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with tempfile.TemporaryDirectory() as out:
            # This process is the "PID 1 that never reaps": it never wait()s for the child.
            child = subprocess.Popen([sys.executable, "-c", FAKE_SERVE, str(port)])
            try:
                with open(out + "/serve.pid", "w") as f:
                    f.write(str(child.pid))
                with open(out + "/serve.out", "w") as f:
                    f.write(json.dumps({"mode": "serve"}) + "\n")
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:  # wait for the listener
                    try:
                        socket.create_connection(("127.0.0.1", port), 0.2).close()
                        break
                    except OSError:
                        time.sleep(0.1)
                ns = argparse.Namespace(
                    tag="serve", outdir=out, ctrl="127.0.0.1", http_port=port
                )
                t0 = time.monotonic()
                self.assertEqual(node.cmd_bench_stop(ns), 0)
                self.assertLess(time.monotonic() - t0, 20)  # not the 60 s timeout
                os.kill(child.pid, 0)  # still in the process table: a zombie
                self.assertFalse(discover.pid_alive(child.pid))
            finally:
                child.kill()
                child.wait()


if __name__ == "__main__":
    unittest.main()
