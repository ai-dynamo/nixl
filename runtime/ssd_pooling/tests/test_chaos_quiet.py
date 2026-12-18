# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The chaos test's quiet windows and the failures a disturbance explains (no Agent needed)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import chaos_common as cc
import chaos_test
import test_chaos_ports


class UcxTimeTest(unittest.TestCase):
    def test_parse_seconds(self) -> None:
        self.assertEqual(cc.parse_seconds("250ms"), 0.25)
        self.assertEqual(cc.parse_seconds("1000000.00us"), 1.0)
        self.assertEqual(cc.parse_seconds("2"), 2.0)
        self.assertEqual(cc.parse_seconds("1.5s"), 1.5)
        self.assertIsNone(cc.parse_seconds("inf"))
        self.assertIsNone(cc.parse_seconds(""))

    def test_failure_time_of_rdma_defaults_and_overrides(self) -> None:
        rdma = {"UCX_TLS": "rc_mlx5,ud_mlx5,self,cuda_copy"}
        self.assertAlmostEqual(cc.ucx_failure_secs(rdma), 8 * 1.0 * 1.1)
        short = {**rdma, "UCX_RC_MLX5_TIMEOUT": "250ms"}
        self.assertAlmostEqual(cc.ucx_failure_secs(short), 8 * 0.25 * 1.1)
        dc = {"UCX_TLS": "dc_mlx5,self", "UCX_DC_MLX5_TIMEOUT": "500ms"}
        self.assertAlmostEqual(cc.ucx_failure_secs(dc), 8 * 0.5 * 1.1)

    def test_tcp_has_no_failure_time(self) -> None:
        self.assertEqual(cc.ucx_failure_secs({"UCX_TLS": "tcp,cuda_copy"}), 0.0)
        self.assertAlmostEqual(cc.ucx_failure_secs({}), 8.8)  # UCX may use RDMA
        self.assertEqual(
            cc.default_quiet_secs({"UCX_TLS": "tcp"}),
            cc.DISCOVERY_GRACE_SECS + cc.QUIET_MARGIN_SECS,
        )


class QuietWindowTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = str(Path(directory.name) / "quiet.bin")
        cc.QuietWindow.create(path)
        self.orchestrator = cc.QuietWindow(path, writable=True)
        self.worker = cc.QuietWindow(path, writable=False)
        self.addCleanup(self.orchestrator.close_file)
        self.addCleanup(self.worker.close_file)

    def test_no_window_judges_nothing(self) -> None:
        stamp = self.worker.stamp(1000)
        self.assertEqual(stamp, 0)
        self.assertFalse(self.worker.judged(stamp, 1000, 1500))

    def test_loads_before_the_window_starts_are_not_judged(self) -> None:
        self.orchestrator.open(since_ns=5000)
        self.assertEqual(self.worker.stamp(4999), 0)
        stamp = self.worker.stamp(5000)
        self.assertNotEqual(stamp, 0)
        self.assertTrue(self.worker.judged(stamp, 5000, 5100))
        self.assertTrue(self.worker.judged(stamp, 9000, 9100))

    def test_loads_after_the_window_closed_are_not_judged(self) -> None:
        self.orchestrator.open(since_ns=5000)
        early = self.worker.stamp(6000)
        self.orchestrator.close(until_ns=7000)
        self.assertTrue(
            self.worker.judged(early, 6000, 7500)
        )  # finished after the close
        self.assertEqual(self.worker.stamp(7000), 0)

    def test_a_load_that_finished_long_after_the_close_is_not_judged(self) -> None:
        self.orchestrator.open(since_ns=5000)
        stamp = self.worker.stamp(6000)
        self.orchestrator.close(until_ns=7000)
        drain = int(cc.QUIET_DRAIN_SECS * 1e9)
        self.assertTrue(self.worker.judged(stamp, 6000, 7000 + drain))
        self.assertFalse(self.worker.judged(stamp, 6000, 7001 + drain))

    def test_a_load_of_an_earlier_window_is_not_judged_in_the_next(self) -> None:
        self.orchestrator.open(since_ns=1000)
        old = self.worker.stamp(1500)
        self.orchestrator.close(until_ns=2000)
        self.orchestrator.open(since_ns=9000)
        self.assertFalse(self.worker.judged(old, 1500, 9500))


class CloseFailureTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.run_ = test_chaos_ports.chaos(Path(directory.name))
        self.addCleanup(test_chaos_ports.close, self.run_)
        self.run_.env["UCX_TLS"] = "tcp,cuda_copy"
        self.node = self.run_.nodes[0]
        self.node.term_at = 100.0

    def test_a_peer_disturbed_just_before_the_stop_explains_it(self) -> None:
        self.run_.disturbances.append((95.0, 1, "kill9"))
        self.assertTrue(self.run_.close_failure_explained(self.node))
        self.run_.disturbances.clear()
        self.run_.disturbances.append((95.0, 1, "freeze"))
        self.assertTrue(self.run_.close_failure_explained(self.node))

    def test_a_peer_disturbed_during_the_drain_explains_it(self) -> None:
        self.run_.disturbances.append(
            (100.0 + chaos_test.AGENT_DRAIN_SECS - 1, 1, "kill9")
        )
        self.assertTrue(self.run_.close_failure_explained(self.node))

    def test_a_peer_that_was_stopped_cleanly_does_not(self) -> None:
        self.run_.disturbances.append((99.0, 1, "term"))
        self.assertFalse(self.run_.close_failure_explained(self.node))

    def test_an_old_disturbance_or_the_node_itself_does_not(self) -> None:
        window = chaos_test.AGENT_DRAIN_SECS
        self.run_.disturbances.append((100.0 - window - 1, 1, "kill9"))
        self.run_.disturbances.append((99.0, self.node.index, "kill9"))
        self.assertFalse(self.run_.close_failure_explained(self.node))

    def test_over_rdma_the_window_includes_ucx_failure_time(self) -> None:
        self.run_.env["UCX_TLS"] = "rc_mlx5,ud_mlx5,self"
        failure = cc.ucx_failure_secs(self.run_.env)
        self.assertGreater(failure, 8.0)
        self.run_.disturbances.append(
            (100.0 - chaos_test.AGENT_DRAIN_SECS - failure + 1, 1, "kill9")
        )
        self.assertTrue(self.run_.close_failure_explained(self.node))

    def test_the_final_stop_is_never_explained(self) -> None:
        self.run_.disturbances.append((99.0, 1, "kill9"))
        self.run_.final_shutdown = True
        self.assertFalse(self.run_.close_failure_explained(self.node))


if __name__ == "__main__":
    unittest.main()
