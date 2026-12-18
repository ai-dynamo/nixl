# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""fanin_report (run loading, pass/fail rules, table) and the dry run of run_fanin.sh."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import fanin_report  # noqa: E402


def run_json(gbps: float | None = 10.0, **over: Any) -> Dict[str, Any]:
    run: Dict[str, Any] = {
        "gbps": gbps,
        "gbps_completion_span": 11.0,
        "batch_latency_ms": {"p50": 100.0, "p99": 200.0, "max": 250.0},
        "failed_objects": 0,
        "failed_outside_window": 0,
        "verify_mismatches": 0,
        "verified_per_owner": {"o1": 5, "o2": 7},
    }
    run.update(over)
    return run


class ReportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def write(self, name: str, run: Dict[str, Any] | str) -> None:
        text = run if isinstance(run, str) else json.dumps(run)
        (self.dir / name).write_text(text)

    def test_load_orders_by_n_and_repetition_and_skips_other_files(self) -> None:
        self.write("n2-rep2.json", run_json(2.0))
        self.write("n10-rep1.json", run_json(10.0))
        self.write("n2-rep1.json", run_json(1.0))
        self.write("n3-rep1.json", "")  # a run that printed nothing
        self.write("notes.json", "{}")
        runs = fanin_report.load_runs(self.dir)
        self.assertEqual(sorted(runs), [2, 10])
        self.assertEqual([r["gbps"] for r in runs[2]], [1.0, 2.0])

    def test_runs_subdirectory(self) -> None:
        (self.dir / "runs").mkdir()
        (self.dir / "runs" / "n1-rep1.json").write_text(json.dumps(run_json()))
        self.assertEqual(sorted(fanin_report.load_runs(self.dir)), [1])

    def test_problems(self) -> None:
        self.assertEqual(fanin_report.problems(run_json()), [])
        self.assertTrue(fanin_report.problems(run_json(None)))
        self.assertTrue(fanin_report.problems(run_json(failed_objects=1)))
        self.assertTrue(fanin_report.problems(run_json(failed_outside_window=2)))
        self.assertTrue(fanin_report.problems(run_json(verify_mismatches=1)))
        self.assertTrue(
            fanin_report.problems(run_json(verified_per_owner={"o1": 4, "o2": 0}))
        )

    def test_table_has_mean_min_max(self) -> None:
        self.write("n2-rep1.json", run_json(10.0))
        self.write("n2-rep2.json", run_json(12.0))
        table = fanin_report.table(fanin_report.load_runs(self.dir))
        row = [line for line in table.splitlines() if line.startswith("| 2 |")][0]
        self.assertIn("10.00, 12.00 | 11.00 | 10.00 | 12.00", row)
        self.assertIn("| 5 |", row)  # fewest verified objects of any owner

    def test_check_exit_code(self) -> None:
        script = str(HERE / "fanin_report.py")
        self.write("n2-rep1.json", run_json(verify_mismatches=3))
        bad = subprocess.run(
            [sys.executable, script, str(self.dir), "--check"], capture_output=True
        )
        self.assertEqual(bad.returncode, 1)
        self.assertIn(b"verify mismatches", bad.stderr)
        no_check = subprocess.run(
            [sys.executable, script, str(self.dir)], capture_output=True
        )
        self.assertEqual(no_check.returncode, 0)


class OrchestratorDryRunTest(unittest.TestCase):
    def dry_run(self, **env: str) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as out:
            full = dict(
                os.environ,
                FANIN_DRY_RUN="1",
                FANIN_OUT=out,
                FANIN_IMAGE="reg.example/default:1",
                **env,
            )
            return subprocess.run(
                ["bash", str(HERE / "run_fanin.sh")],
                env=full,
                capture_output=True,
                text=True,
            )

    def test_small_default_is_two_owners_and_prints_every_command(self) -> None:
        done = self.dry_run(
            FANIN_READER="rd",
            FANIN_OWNERS="ow1 ow2",
            FANIN_ENV="UCX_NET_DEVICES=mlx5_0:1",
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("NS=[2]", done.stderr + done.stdout)
        text = done.stderr
        self.assertIn("fanin_bw serve o1 ", text)
        self.assertIn("fanin_bw serve o2 ", text)
        self.assertNotIn("fanin_bw serve o3", text)
        self.assertIn("--owners o1,o2 ", text)
        self.assertIn("--objects 256 --size 4194304 --batch 16 --inflight 4", text)
        self.assertIn("UCX_NET_DEVICES=mlx5_0:1", text)
        self.assertIn("env -i ", text)

    def test_full_profile_workload(self) -> None:
        owners = " ".join(f"ow{i}" for i in range(1, 9))
        done = self.dry_run(
            FANIN_PROFILE="full", FANIN_READER="rd", FANIN_OWNERS=owners
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn(
            "--objects 2048 --size 33554432 --batch 64 --inflight 16", done.stderr
        )
        self.assertIn("--duration 20 --warmup 3", done.stderr)
        self.assertIn("--owners o1,o2,o3,o4,o5,o6,o7,o8 ", done.stderr)

    def test_owner_list_is_validated(self) -> None:
        missing = self.dry_run(FANIN_READER="rd")
        self.assertEqual(missing.returncode, 2)
        short = self.dry_run(FANIN_READER="rd", FANIN_OWNERS="ow1", FANIN_NS="1 2")
        self.assertEqual(short.returncode, 2)
        self.assertIn("needs 2 owners", short.stderr)


if __name__ == "__main__":
    unittest.main()
