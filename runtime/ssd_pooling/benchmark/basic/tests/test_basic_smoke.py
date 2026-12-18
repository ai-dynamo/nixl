# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests of the helpers of benchmark/basic/smoke.py (the functional run is smoke.py itself)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
import smoke  # noqa: E402


class Helpers(unittest.TestCase):
    def test_probe_direct_io_matches_open(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            result = smoke.probe_direct_io(d)
            self.assertIsInstance(result, bool)
            self.assertEqual(os.listdir(d), [])  # the probe file is removed

    def test_probe_direct_io_missing_dir(self) -> None:
        self.assertFalse(smoke.probe_direct_io("/nonexistent-nixl_ssd_pooling-dir"))

    def test_verdict(self) -> None:
        good = {
            "total_gbps": 1.0,
            "verified": 5,
            "mismatches": 0,
            "streams": [{"objects_ok": 10, "objects_bad": 0}],
        }
        self.assertEqual(smoke.verdict(good, "remote"), [])
        no_objects = dict(good, streams=[{"objects_ok": 0, "objects_bad": 0}])
        self.assertIn("no object loaded", smoke.verdict(no_objects, "remote"))
        mismatch = dict(good, mismatches=1)
        self.assertTrue(smoke.verdict(mismatch, "local"))
        self.assertTrue(smoke.verdict({}, "local"))

    def test_load_doc(self) -> None:
        self.assertEqual(smoke.load_doc("/nonexistent.json"), {})
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            f.write("[1]")
            f.flush()
            self.assertEqual(smoke.load_doc(f.name), {})

    def test_bench_cmd(self) -> None:
        cmd = smoke.bench_cmd("remote", "n", 1234, "/o.json", ["--x"])
        self.assertEqual(cmd[2:4], ["remote", "--name"])
        self.assertIn("127.0.0.1", cmd)
        self.assertEqual(cmd[-1], "--x")


if __name__ == "__main__":
    unittest.main()
