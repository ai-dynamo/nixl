# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The chaos test's etcd survives ports that another process takes (no Agent needed)."""

from __future__ import annotations

import argparse
import http.server
import json
import os
import random
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import types
import unittest
import unittest.mock
from pathlib import Path
from typing import Any
from unittest.mock import patch

import chaos_common
import chaos_test


def chaos(workdir: Path) -> chaos_test.Chaos:
    args = argparse.Namespace(seed=0, procs=1, native=None)
    return chaos_test.Chaos(args, workdir)


def close(run: chaos_test.Chaos) -> None:
    run.teardown()
    run.generations.close()
    run.gen_file.close()
    run.incarnations.close()
    run.quiet.close_file()


class FreePortsTest(unittest.TestCase):
    def test_ports_are_distinct(self) -> None:
        # Not re-bound here: released ports may be taken by anyone, which is the point.
        ports = chaos_test.free_ports(16)
        self.assertEqual(len(set(ports)), 16)
        self.assertTrue(all(0 < port < 65536 for port in ports))


class ForeignEtcdTest(unittest.TestCase):
    """A healthy server on the port that is not our etcd is not taken for it."""

    def test_other_member_is_not_ours(self) -> None:
        class Handler(http.server.BaseHTTPRequestHandler):
            def reply(self, body: dict[str, Any]) -> None:
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # /health
                self.reply({"health": "true"})

            def do_POST(self) -> None:  # /v3/cluster/member/list; /odd: not an object
                length = int(self.headers.get("Content-Length", 0))
                self.rfile.read(length)
                if self.server.odd:  # type: ignore[attr-defined]
                    data = b'["not", "etcd"]'
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.reply(
                    {
                        "members": [
                            "junk",
                            {"peerURLs": None},
                            {"peerURLs": ["http://127.0.0.1:1"]},
                        ]
                    }
                )

            def log_message(self, *args: Any) -> None:
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.odd = False  # type: ignore[attr-defined]
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory(prefix="chaos-ports-") as tmp:
            run = chaos(Path(tmp))
            try:
                run.etcd_url = f"http://127.0.0.1:{server.server_address[1]}"
                self.assertFalse(run.etcd_answers("http://127.0.0.1:2"))
                self.assertTrue(run.etcd_answers("http://127.0.0.1:1"))
                server.odd = True  # type: ignore[attr-defined]
                self.assertFalse(run.etcd_answers("http://127.0.0.1:1"))
            finally:
                close(run)


class EtcdStartTest(unittest.TestCase):
    def setUp(self) -> None:
        binary = os.environ.get("NIXL_SSD_POOLING_ETCD_BINARY") or shutil.which("etcd")
        if binary is None:
            self.skipTest("etcd not installed")
        directory = tempfile.TemporaryDirectory(prefix="chaos-ports-")
        self.addCleanup(directory.cleanup)
        self.run_ = chaos(Path(directory.name))
        self.addCleanup(close, self.run_)

    def test_taken_client_port_is_retried_on_other_ports(self) -> None:
        # Someone else listens on the port that the first attempt picks.
        taken = socket.socket()
        self.addCleanup(taken.close)
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        taken_port = int(taken.getsockname()[1])
        picks = [[taken_port, chaos_test.free_ports(1)[0]]]
        real = chaos_test.free_ports

        def pick(count: int) -> list[int]:
            return picks.pop(0) if picks else real(count)

        with patch.object(chaos_test, "free_ports", side_effect=pick):
            self.run_.start_etcd()
        self.assertNotEqual(self.run_.etcd_url, f"http://127.0.0.1:{taken_port}")
        assert self.run_.etcd is not None
        self.assertIsNone(self.run_.etcd.poll())
        log = (self.run_.workdir / "logs" / "etcd.log").read_text(errors="replace")
        self.assertIn("address already in use", log)


class TcpStoreProviderTest(unittest.TestCase):
    def test_provider_arguments(self) -> None:
        with tempfile.TemporaryDirectory(prefix="chaos-ports-") as tmp:
            args = argparse.Namespace(seed=0, procs=1, native=None, provider="tcpstore")
            run = chaos_test.Chaos(args, Path(tmp))
            self.addCleanup(close, run)
            run.tcpstore_port = 4321
            self.assertEqual(
                run.provider_args(),
                [
                    "--provider",
                    "tcpstore",
                    "--tcpstore-port",
                    "4321",
                    "--namespace",
                    run.namespace,
                ],
            )
            self.assertTrue(run.namespace.startswith("chaos-"))
            other_dir = Path(tmp) / "other"
            other_dir.mkdir()
            other = chaos_test.Chaos(args, other_dir)
            self.addCleanup(close, other)
            self.assertNotEqual(run.namespace, other.namespace)  # unique per run
            run.provider = "etcd"
            run.etcd_url = "http://127.0.0.1:1"
            self.assertEqual(run.provider_args(), ["--etcd", "http://127.0.0.1:1"])

    def test_worker_config(self) -> None:
        import chaos_worker

        tcp = argparse.Namespace(
            provider="tcpstore", tcpstore_port=77, namespace="chaos-x", etcd=None
        )
        etcd = argparse.Namespace(provider="etcd", etcd="http://h:1")
        provider = chaos_worker.Worker.metadata_endpoint
        self.assertEqual(
            provider(types.SimpleNamespace(args=tcp)),  # type: ignore[arg-type]
            {
                "type": "tcpstore",
                "host": "127.0.0.1",
                "port": 77,
                "namespace": "chaos-x",
            },
        )
        self.assertEqual(
            provider(types.SimpleNamespace(args=etcd)),  # type: ignore[arg-type]
            {"type": "etcd", "hosts": ["http://h:1"]},
        )

    def test_server_starts_on_a_free_port_and_stops_with_teardown(self) -> None:
        python = os.environ.get("NIXL_SSD_POOLING_TCPSTORE_PYTHON", sys.executable)
        if subprocess.run([python, "-c", "import torch.distributed"]).returncode:
            self.skipTest("PyTorch not available in NIXL_SSD_POOLING_TCPSTORE_PYTHON")
        with tempfile.TemporaryDirectory(prefix="chaos-ports-") as tmp:
            args = argparse.Namespace(seed=0, procs=1, native=None, provider="tcpstore")
            run = chaos_test.Chaos(args, Path(tmp))
            self.addCleanup(close, run)
            run.start_metadata_server()
            assert run.tcpstore is not None
            self.assertIsNone(run.tcpstore.poll())
            with socket.create_connection(("127.0.0.1", run.tcpstore_port), timeout=5):
                pass
            server = run.tcpstore
            run.teardown()
            self.assertIsNotNone(server.poll())
            self.assertIsNone(run.tcpstore)


class DeadOwnerScenarioTest(unittest.TestCase):
    def test_incarnations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "inc.bin")
            chaos_common.Incarnations.create(path, 3)
            writer = chaos_common.Incarnations(path, 3, writable=True)
            reader = chaos_common.Incarnations(path, 3, writable=False)
            self.addCleanup(writer.close)
            self.addCleanup(reader.close)
            self.assertEqual(reader.get(1), (0, 0))
            self.assertIsNone(reader.settled(1, 0, 0.0))  # never lost anything
            writer.lose(1)
            self.assertIsNone(reader.settled(1, 0, 0.0))  # lost, but not back yet
            writer.ready(1)
            self.assertIsNone(reader.settled(1, 0, 3600.0))  # not back long enough
            settled = reader.settled(1, 0, 0.0)
            assert settled is not None
            self.assertEqual(settled[0], 1)
            self.assertIsNone(reader.settled(1, 1, 0.0))  # stored after the loss
            self.assertFalse(
                reader.recently_restarted(60.0)
            )  # lost == 1: the first start
            writer.lose(1)
            self.assertFalse(reader.recently_restarted(60.0))  # not ready
            writer.ready(1)
            self.assertTrue(reader.recently_restarted(60.0))
            writer.leave(1)
            self.assertEqual(reader.get(1)[1], 0)

    def test_data_lost_rule_is_relaxed_for_disturbed_owners(self) -> None:
        second = 10**9
        grace = chaos_common.DISCOVERY_GRACE_SECS
        up = 100 * second
        # Down, frozen or starting (up_since 0): a miss is legitimate.
        self.assertFalse(chaos_common.discoverable(0, 1000 * second))
        # Back up, but lookup submitted inside the grace window: legitimate.
        self.assertFalse(chaos_common.discoverable(up, up + int(grace * second) - 1))
        # Undisturbed for the grace period: a miss means lost data.
        self.assertTrue(chaos_common.discoverable(up, up + int(grace * second)))
        self.assertTrue(chaos_common.discoverable(up, up + 1000 * second))
        self.assertFalse(chaos_common.discoverable(up, up + 2 * second, grace=3.0))
        self.assertTrue(chaos_common.discoverable(up, up + 3 * second, grace=3.0))

    def test_worker_still_expected_fires_only_when_undisturbed(self) -> None:
        import chaos_worker

        class Fake:
            name = "n0"
            names = ["n0", "n1"]
            generation = {"n1": 5}

        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "inc.bin")
            chaos_common.Incarnations.create(path, 2)
            writer = chaos_common.Incarnations(path, 2, writable=True)
            fake = Fake()
            fake.incarnations = chaos_common.Incarnations(path, 2, writable=False)  # type: ignore[attr-defined]
            self.addCleanup(writer.close)
            self.addCleanup(fake.incarnations.close)  # type: ignore[attr-defined]
            item = chaos_worker.Item(b"k", 0, 8)
            item.entry = ("n1", 5)
            item.hints = ["n1"]
            expected = chaos_worker.Worker.still_expected
            writer.ready(1)
            writer.ready(0)  # the looking node itself, up for long
            writer.memory[8:16] = struct.pack("<Q", 1)
            item.submitted_ns = writer.get(1)[1] + 1  # just after it came up
            self.assertFalse(expected(fake, item))  # type: ignore[arg-type]
            item.submitted_ns = writer.get(1)[1] + int(
                (chaos_common.DISCOVERY_GRACE_SECS + 1) * 1e9
            )
            self.assertTrue(expected(fake, item))  # type: ignore[arg-type]
            item.submitted_ns = writer.get(1)[1] + int(
                (chaos_common.DISCOVERY_GRACE_SECS + 1) * 1e9
            )
            writer.ready(0)  # the looker itself was just restarted
            item.submitted_ns = writer.get(0)[1] + 1
            self.assertFalse(expected(fake, item))  # type: ignore[arg-type]
            writer.memory[8:16] = struct.pack("<Q", 1)
            fake.generation = {"n1": 6}  # disturbed since the store
            self.assertFalse(expected(fake, item))  # type: ignore[arg-type]
            fake.generation = {"n1": 5}
            writer.leave(1)  # down now
            self.assertFalse(expected(fake, item))  # type: ignore[arg-type]

    def test_probes_need_three_nodes_and_a_probability(self) -> None:
        args = argparse.Namespace(seed=0, procs=2, native=None, dead_owner_prob=0.5)
        with tempfile.TemporaryDirectory() as tmp:
            run = chaos_test.Chaos(args, Path(tmp))
            self.addCleanup(close, run)
            self.assertFalse(run.dead_owner_probes())
            run.args.procs = 3
            self.assertTrue(run.dead_owner_probes())
            run.args.dead_owner_prob = 0.0
            self.assertFalse(run.dead_owner_probes())

    def test_default_off_keeps_the_schedule(self) -> None:
        # Without the option no extra random draw is made, so seeds keep their schedule.
        args = argparse.Namespace(
            seed=7, procs=4, native=None, freeze=False, max_downtime=6.0
        )
        with tempfile.TemporaryDirectory() as tmp:
            run = chaos_test.Chaos(args, Path(tmp))
            self.addCleanup(close, run)
            reference = random.Random(7)
            reference.choices(["kill9", "term", "freeze"], weights=[60, 20, 0])
            reference.uniform(0.5, 6.0)
            node = run.nodes[0]
            node.proc = unittest.mock.Mock()
            node.index = 0
            run.hurt(node)
            self.assertEqual(run.rng.random(), reference.random())
            self.assertEqual(run.events["stale_kill"], 0)


if __name__ == "__main__":
    unittest.main()
