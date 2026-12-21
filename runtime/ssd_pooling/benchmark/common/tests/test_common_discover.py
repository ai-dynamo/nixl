# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests of benchmark/common/discover.py on fake sysfs/proc trees (tests/fake_hosts.py)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import discover  # noqa: E402
import fake_hosts  # noqa: E402

FIX = ""  # temp dir with the trees of fake_hosts.HOSTS, made by setUpModule


def setUpModule() -> None:
    global FIX
    tmp = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(tmp.cleanup)
    FIX = tmp.name
    fake_hosts.make_all(FIX)


def host(name: str) -> dict[str, Any]:
    """The `host` document of a fake tree (as `discover.py host` would print it)."""
    root = os.path.join(FIX, name)
    return {
        "hostname": name,
        "rdma": discover.discover_rdma(
            root + "/sys/class/infiniband", root + "/proc/net/if_inet6"
        ),
    }


class ClassifyGid(unittest.TestCase):
    def test_kinds(self) -> None:
        z = "0000:0000:0000:0000:0000:0000:0000:0000"
        self.assertIsNone(discover.classify_gid(z))
        self.assertIsNone(discover.classify_gid("garbage"))
        self.assertEqual(
            discover.classify_gid("0000:0000:0000:0000:0000:ffff:0a02:000a"),
            {"kind": "ipv4", "addr": "10.2.0.10"},
        )
        ll = discover.classify_gid("fe80:0000:0000:0000:0000:0000:0000:0001")
        assert ll is not None
        self.assertEqual(ll["kind"], "linklocal")
        glob = discover.classify_gid("2620:0000:000a:0000:0000:0000:0000:0010")
        assert glob is not None
        self.assertEqual((glob["kind"], glob["addr"]), ("ipv6", "2620:0:a::10"))
        ula = discover.classify_gid("fd00:0001:0000:0000:0000:0000:0000:0010")
        assert ula is not None
        self.assertTrue(ula["ula"])


class Rdma(unittest.TestCase):
    def test_host_a(self) -> None:
        devs = {d["name"]: d for d in host("host_a")["rdma"]}
        self.assertEqual(list(devs), ["mlx5_0", "mlx5_1", "mlx5_2", "mlx5_3"])
        self.assertEqual(devs["mlx5_0"]["numa"], 1)
        p0 = devs["mlx5_0"]["ports"][0]
        self.assertTrue(p0["active"])
        self.assertEqual(p0["link_layer"], "Ethernet")
        kinds = sorted((g["index"], g["type"], g["kind"]) for g in p0["gids"])
        self.assertIn((3, "RoCE v2", "ipv6"), kinds)
        self.assertIn((5, "RoCE v2", "ipv4"), kinds)
        self.assertEqual({g["netdev"] for g in p0["gids"]}, {"ens1f0"})
        self.assertIn("ens1f0", p0["netdev_ipv6"])
        self.assertFalse(devs["mlx5_2"]["ports"][0]["active"])
        self.assertEqual(devs["mlx5_3"]["ports"][0]["link_layer"], "InfiniBand")
        self.assertEqual(devs["mlx5_3"]["ports"][0]["gids"], [])

    def test_missing_sysfs(self) -> None:
        self.assertEqual(discover.discover_rdma("/nonexistent", "/nonexistent"), [])

    def test_netdev_ipv6_scopes(self) -> None:
        v6 = discover.netdev_ipv6(FIX + "/host_a/proc/net/if_inet6")
        self.assertEqual(
            {a["scope"] for a in v6["ens1f0"]}, {"global", "link"}
        )  # lo is there too
        self.assertEqual(v6["lo"][0]["scope"], "host")


class Storage(unittest.TestCase):
    def test_mountinfo(self) -> None:
        mi = FIX + "/host_a/proc/self/mountinfo"
        self.assertEqual(
            discover.mountinfo_for("/mnt/nvme0", mi)["fstype"],
            "ext4",
        )
        # not a mount point of the table: the root file system
        self.assertEqual(discover.mountinfo_for("/", mi)["mount"], "/")

    def test_storage_missing_dir(self) -> None:
        r = discover.discover_storage(["/nonexistent-nixl_ssd_pooling-dir"])
        self.assertEqual(
            r, [{"dir": "/nonexistent-nixl_ssd_pooling-dir", "exists": False}]
        )

    def test_storage_real_dir(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            (entry,) = discover.discover_storage([d])
            self.assertTrue(entry["exists"])
            self.assertTrue(entry["writable"])
            self.assertGreater(entry["free_bytes"], 0)


class Pairing(unittest.TestCase):
    def setUp(self) -> None:
        self.a, self.b, self.c = host("host_a"), host("host_b"), host("host_c")

    def test_candidates_skip_down_and_infiniband(self) -> None:
        self.assertEqual(
            [c["dev"] for c in discover.candidates(self.a)], ["mlx5_0", "mlx5_1"]
        )

    def test_best_gid_prefers_global_over_ula(self) -> None:
        port = self.a["rdma"][1]["ports"][0]  # ULA fd00:1::10 has the lower GID index
        opts = discover.options_for(port)
        self.assertEqual(opts["ipv6"]["addr"], "2620:0:b::10")
        self.assertEqual(opts["ipv4"]["addr"], "10.2.0.10")

    def test_auto_pairs_by_subnet_ipv6(self) -> None:
        pairs = discover.pair_devices(self.a, self.b, "auto")
        got = [(p["a_dev"], p["b_dev"], p["family"]) for p in pairs]
        # host B lists its devices in the opposite order: pairing follows the /64
        self.assertEqual(
            got, [("mlx5_0", "mlx5_1", "ipv6"), ("mlx5_1", "mlx5_0", "ipv6")]
        )
        p = pairs[0]
        self.assertEqual((p["a_addr"], p["b_addr"]), ("2620:0:a::10", "2620:0:a::20"))
        self.assertEqual((p["a_gid"], p["b_gid"]), (3, 3))
        self.assertEqual((p["a_netdev"], p["b_netdev"]), ("ens1f0", "ens5f1"))
        self.assertEqual((p["a_numa"], p["b_numa"]), (1, 0))

    def test_ipv4_family(self) -> None:
        pairs = discover.pair_devices(self.a, self.b, "ipv4")
        self.assertEqual({p["family"] for p in pairs}, {"ipv4"})
        self.assertEqual(pairs[0]["a_addr"], "10.1.0.10")
        self.assertEqual(pairs[0]["b_addr"], "10.1.0.20")
        self.assertEqual(pairs[0]["a_gid"], 5)

    def test_auto_falls_back_to_ipv4(self) -> None:
        pairs = discover.pair_devices(self.a, self.c, "auto")
        self.assertEqual(
            [(p["a_dev"], p["family"]) for p in pairs], [("mlx5_0", "ipv4")]
        )
        self.assertEqual(pairs[0]["b_addr"], "10.1.0.30")

    def test_ipv6_without_common_gid_gives_no_pairs(self) -> None:
        self.assertEqual(discover.pair_devices(self.a, self.c, "ipv6"), [])

    def test_max_pairs(self) -> None:
        self.assertEqual(len(discover.pair_devices(self.a, self.b, "auto", "", 1)), 1)

    def test_explicit(self) -> None:
        (p,) = discover.pair_devices(self.a, self.b, "ipv4", "mlx5_1:mlx5_1")
        self.assertEqual((p["a_dev"], p["b_dev"]), ("mlx5_1", "mlx5_1"))
        self.assertEqual((p["a_addr"], p["b_addr"]), ("10.2.0.10", "10.1.0.20"))

    def test_explicit_errors(self) -> None:
        with self.assertRaises(discover.PairError):
            discover.pair_devices(self.a, self.b, "auto", "mlx5_2:mlx5_0")  # DOWN
        with self.assertRaises(discover.PairError):
            discover.pair_devices(self.a, self.c, "ipv6", "mlx5_0:mlx5_0")

    def test_subnet_and_bracket(self) -> None:
        self.assertEqual(discover.subnet("2620:0:a::10"), "2620:0:a::/64")
        self.assertEqual(discover.subnet("10.1.0.10"), "10.1.0.0/24")
        self.assertEqual(discover.bracket("2620:0:1::1"), "[2620:0:1::1]")
        self.assertEqual(discover.bracket("10.0.0.1"), "10.0.0.1")

    def test_cli(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            for name, doc in (("a", self.a), ("b", self.b)):
                with open(f"{d}/{name}.json", "w") as f:
                    json.dump(doc, f)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = discover.main(
                    [
                        "pair",
                        "--a",
                        d + "/a.json",
                        "--b",
                        d + "/b.json",
                        "--family",
                        "ipv4",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(len(json.loads(out.getvalue())), 2)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(
                    discover.main(
                        [
                            "pair",
                            "--a",
                            d + "/a.json",
                            "--b",
                            d + "/b.json",
                            "--pairs",
                            "x:y",
                        ]
                    ),
                    1,
                )


class PidAlive(unittest.TestCase):
    def test_running_exited_and_zombie(self) -> None:
        child = subprocess.Popen(["sleep", "30"])
        try:
            self.assertTrue(discover.pid_alive(child.pid))
            child.terminate()
            # Exited but not reaped (no wait()): a zombie, which os.kill(pid, 0) still
            # reports as existing. This is PID 1 of `docker run ... sleep infinity`.
            deadline = time.monotonic() + 10
            while discover.pid_alive(child.pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(discover.pid_alive(child.pid))
            os.kill(child.pid, 0)  # does not raise: the zombie is still there
            child.wait()
            self.assertFalse(discover.pid_alive(child.pid))
        finally:
            child.kill()
            child.wait()

    def test_invalid(self) -> None:
        self.assertFalse(discover.pid_alive(0))
        self.assertFalse(discover.pid_alive(-5))
        self.assertFalse(discover.pid_alive(2**22 + 12345))

    def test_state_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(d + "/7")
            for stat, alive in (
                ("7 (a b) c) S 1 7 7", True),
                ("7 (sleep) R 1", True),
                ("7 (x) Z 1", False),
                ("7 (x) X 1", False),
            ):
                with open(d + "/7/stat", "w") as f:
                    f.write(stat)
                self.assertEqual(discover.pid_alive(7, d), alive, stat)


if __name__ == "__main__":
    unittest.main()
