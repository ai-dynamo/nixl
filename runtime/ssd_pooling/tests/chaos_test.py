# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chaos test: N Agent processes with ETCD or TCPStore discovery, randomly killed and restarted.

Every node (chaos_worker.py) owns a direct-I/O disk file and continuously stores to
random nodes by location hint, loads random keys and verifies every byte against a
stable key -> value mapping. This orchestrator

  * starts the metadata server (ETCD, or a PyTorch TCPStore with --provider tcpstore)
    and the nodes,
  * kills nodes (SIGKILL, graceful SIGTERM, or freezes them with SIGSTOP), and brings
    them back either on their previous disk image or on an empty disk,
  * fails the run (exit status 1) when a node reports corruption, lost data, a
    truncated read, a leak, a failed recovery, when a node crashes unexpectedly,
    or when a node stops completing transfers for --stall-secs (deadlock), and
  * pauses the chaos at the end (and with --breather-every in between): everything
    restarted, once the cluster was undisturbed for a while every load from a healthy
    owner must succeed and every node must be fully functional again, then all nodes
    shut down cleanly.

See docs/chaos_test.md. Run (needs a NIXL wheel built with NIXL SSD Pooling installed for the
interpreter, and etcd, or PyTorch for --provider tcpstore):

    python tests/chaos_test.py \
        --duration 120 --procs 16
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import random
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import chaos_common as cc
import with_tcpstore

HERE = Path(__file__).resolve().parent
STARTUP_TIMEOUT = 90.0
SHUTDOWN_TIMEOUT = 30.0
# etcd binds ports chosen by the kernel a moment before; another process may take one in
# between. Such a start fails at once and is retried on other ports.
ETCD_START_ATTEMPTS = 5
# A node's counters are not judged right after it (re)started or thawed.
GRACE_SECS = 6.0
# After a quiet window, loads that were submitted in it finish within the load timeout
# (3 s in the workers); only then may the chaos go on.
QUIET_DRAIN_SECS = cc.QUIET_DRAIN_SECS
# Judged loads a quiet window must contain at least, or it proved nothing.
MIN_QUIET_LOADS = 10
# The Agent's close waits this long for its tasks (the larger of the workers' load and store
# timeouts, 6 s, plus 5 s); a task that waits for a killed peer's transfer may outlast it.
AGENT_DRAIN_SECS = 11.0
# For our own loopback etcd: an http_proxy must not see these requests.
LOCAL_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def free_ports(count: int) -> list[int]:
    """`count` distinct loopback ports that were free just now (no fixed ports: several
    runs may share the network of one host). All are held until all are chosen, so
    the kernel cannot hand out one twice."""
    socks = [socket.socket() for _ in range(count)]
    try:
        for sock in socks:
            sock.bind(("127.0.0.1", 0))
        return [int(sock.getsockname()[1]) for sock in socks]
    finally:
        for sock in socks:
            sock.close()


class Node:
    def __init__(self, index: int, disk: Path, logdir: Path) -> None:
        self.index = index
        self.name = cc.node_name(index)
        self.disk = disk
        self.logdir = logdir
        self.proc: subprocess.Popen[str] | None = None
        self.state = "down"  # down starting up frozen stopping
        self.incarnation = -1
        self.ready = threading.Event()
        self.counters: dict[str, int] = {}
        self.past: dict[str, int] = {}  # counters of earlier incarnations
        self.ready_at = 0.0
        self.last_progress = 0.0
        self.last_success = 0.0
        self.last_hb = 0.0
        self.deadline = 0.0  # state specific: startup / shutdown / thaw time
        self.restart_at = 0.0
        self.fresh_restart = False  # the next restart is on an empty disk
        self.term_at = 0.0  # when it was sent SIGTERM
        self.expect_exit = False
        self.recovered = 0
        self.exit_event: dict[str, Any] | None = None
        self.log_path = logdir / f"{self.name}.log"

    @property
    def total(self) -> dict[str, int]:
        keys = set(self.past) | set(self.counters)
        return {k: self.past.get(k, 0) + self.counters.get(k, 0) for k in keys}

    def successes(self) -> int:
        c = self.counters
        return c.get("store_ok", 0) + c.get("load_hit", 0) + c.get("exists_ok", 0)


class Chaos:
    def __init__(self, args: argparse.Namespace, workdir: Path) -> None:
        self.args = args
        self.workdir = workdir
        self.rng = random.Random(args.seed)
        self.failures: list[str] = []
        self.lock = threading.Lock()
        logdir = workdir / "logs"
        logdir.mkdir()
        self.nodes = [
            Node(i, workdir / f"disk-{i:02d}.bin", logdir) for i in range(args.procs)
        ]
        self.env = dict(os.environ)
        self.env.setdefault("UCX_TLS", "tcp,cuda_copy")
        self.provider = getattr(args, "provider", "etcd")
        if self.provider == "etcd":
            self.env["NIXL_ETCD_NAMESPACE"] = f"/nixl/chaos-{uuid.uuid4()}"
        self.namespace = f"chaos-{uuid.uuid4()}"  # TCPStore job namespace
        self.env["PYTHONUNBUFFERED"] = "1"
        self.env["PYTHONPATH"] = os.pathsep.join(
            [str(HERE), self.env.get("PYTHONPATH", "")]
        )
        # One counter per node, shared with the workers: bumped around every kill/freeze/restart.
        self.gen_path = workdir / "generations.bin"
        self.gen_path.write_bytes(bytes(8 * args.procs))
        self.gen_file = self.gen_path.open("r+b")
        self.generations = mmap.mmap(self.gen_file.fileno(), 8 * args.procs)
        # Which nodes lost their data and are back (cc.Incarnations): workers look up keys
        # whose ETCD records are stale.
        self.quiet_secs: float = getattr(
            args, "quiet_secs", None
        ) or cc.default_quiet_secs(self.env)
        self.quiet_path = workdir / "quiet.bin"
        cc.QuietWindow.create(str(self.quiet_path))
        self.quiet = cc.QuietWindow(str(self.quiet_path), writable=True)
        self.inc_path = workdir / "incarnations.bin"
        cc.Incarnations.create(str(self.inc_path), args.procs)
        self.incarnations = cc.Incarnations(
            str(self.inc_path), args.procs, writable=True
        )
        self.etcd: subprocess.Popen[bytes] | None = None
        self.etcd_url = ""
        self.tcpstore: subprocess.Popen[str] | None = None
        self.tcpstore_port = 0
        # (time, node index, how) of every disturbance, and whether the final stop of all nodes
        # began.
        self.disturbances: list[tuple[float, int, str]] = []
        self.final_shutdown = False
        self.events = {
            "close_failed_explained": 0,
            "kill9": 0,
            "term": 0,
            "freeze": 0,
            "stale_kill": 0,
            "restart_keep": 0,
            "restart_fresh": 0,
        }

    # ------------------------------------------------------------ bookkeeping
    def fail(self, kind: str, detail: str) -> None:
        with self.lock:
            self.failures.append(f"{kind}: {detail}")
        log(f"ERROR {kind}: {detail}")

    def tail(self, node: Node, lines: int = 25) -> str:
        try:
            return "".join(
                node.log_path.read_text(errors="replace").splitlines(True)[-lines:]
            )
        except OSError:
            return ""

    # --------------------------------------------------------------- tcpstore
    def start_tcpstore(self) -> None:
        """A PyTorch TCPStore in its own process (the Agents do not import PyTorch), on a
        port the server picks itself. NIXL_SSD_POOLING_TCPSTORE_PYTHON names the interpreter that
        has PyTorch (default: this one). It is never restarted during the run."""
        try:
            self.tcpstore, self.tcpstore_port = with_tcpstore.start_server("libuv")
        except RuntimeError as error:
            log(f"TCPStore server unavailable ({error}); skipping")
            sys.exit(77)
        except TimeoutError as error:
            log(f"TCPStore server did not start: {error}")
            sys.exit(1)
        log(f"TCPStore on 127.0.0.1:{self.tcpstore_port}, namespace {self.namespace}")

    def start_metadata_server(self) -> None:
        if self.provider == "tcpstore":
            self.start_tcpstore()
        else:
            self.start_etcd()

    def provider_args(self) -> list[str]:
        if self.provider == "tcpstore":
            return [
                "--provider",
                "tcpstore",
                "--tcpstore-port",
                str(self.tcpstore_port),
                "--namespace",
                self.namespace,
            ]
        return ["--etcd", self.etcd_url]

    # ------------------------------------------------------------------ etcd
    def start_etcd(self) -> None:
        binary = os.environ.get("NIXL_SSD_POOLING_ETCD_BINARY") or shutil.which("etcd")
        if binary is None:
            log("etcd not installed; skipping")
            sys.exit(77)
        for attempt in range(1, ETCD_START_ATTEMPTS + 1):
            if self.try_start_etcd(binary):
                return
            log(
                f"etcd did not start on {self.etcd_url} (attempt {attempt}); other ports"
            )
        raise RuntimeError(
            f"etcd did not become healthy in {ETCD_START_ATTEMPTS} attempts; "
            f"see {self.workdir / 'logs' / 'etcd.log'}"
        )

    def try_start_etcd(self, binary: str) -> bool:
        """Start etcd on two fresh free ports; False if it exits or is not healthy in 15 s."""
        client, peer = free_ports(2)
        self.etcd_url = f"http://127.0.0.1:{client}"
        peer_url = f"http://127.0.0.1:{peer}"
        data_dir = self.workdir / "etcd"
        shutil.rmtree(data_dir, ignore_errors=True)  # of a failed attempt
        # Appended: the log keeps the reason of a failed attempt. etcd has its own descriptor.
        with (self.workdir / "logs" / "etcd.log").open("a") as etcd_log:
            self.etcd = subprocess.Popen(
                [
                    binary,
                    "--name",
                    "chaos",
                    "--data-dir",
                    str(data_dir),
                    "--listen-client-urls",
                    self.etcd_url,
                    "--advertise-client-urls",
                    self.etcd_url,
                    "--listen-peer-urls",
                    peer_url,
                    "--initial-advertise-peer-urls",
                    peer_url,
                    "--initial-cluster",
                    f"chaos={peer_url}",
                ],
                stdout=etcd_log,
                stderr=subprocess.STDOUT,
            )
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            # A port taken in the meantime makes etcd exit at once. Before that, someone else's
            # etcd on the port could answer: only ours lists our (unique) peer URL.
            if self.etcd.poll() is not None:
                break
            if self.etcd_answers(peer_url) and self.etcd.poll() is None:
                return True
            time.sleep(0.1)
        if self.etcd.poll() is None:
            self.etcd.kill()
        self.etcd.wait()
        self.etcd = None
        return False

    def etcd_answers(self, peer_url: str) -> bool:
        """Whether the etcd at etcd_url is healthy and is the member with `peer_url`."""
        try:
            with LOCAL_HTTP.open(self.etcd_url + "/health", timeout=0.3) as response:
                if response.status != 200:
                    return False
            request = urllib.request.Request(
                self.etcd_url + "/v3/cluster/member/list", data=b"{}", method="POST"
            )
            with LOCAL_HTTP.open(request, timeout=0.3) as response:
                reply = json.load(response)
        except (OSError, ValueError):  # URLError, timeouts, resets while etcd starts
            return False
        # Whatever else answers on the port may send any JSON at all.
        members = reply.get("members") if isinstance(reply, dict) else None
        return isinstance(members, list) and any(
            isinstance(member, dict) and peer_url in (member.get("peerURLs") or [])
            for member in members
        )

    # ----------------------------------------------------------------- nodes
    def reader(self, node: Node, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                continue  # stray output
            self.on_event(node, proc, event)

    def on_event(
        self, node: Node, proc: subprocess.Popen[str], event: dict[str, Any]
    ) -> None:
        kind = event.get("ev")
        now = time.monotonic()
        if proc is not node.proc:
            return
        if kind == "hb":
            counters = event["c"]
            if counters["completed"] > node.counters.get("completed", -1):
                node.last_progress = now
            successes = (
                counters["store_ok"] + counters["load_hit"] + counters["exists_ok"]
            )
            if successes > node.successes():
                node.last_success = now
            node.counters = counters
            node.last_hb = now
        elif kind == "ready":
            node.recovered = event.get("recovered", 0)
            node.ready.set()
        elif kind == "fatal":
            self.fail(f"FATAL[{event['kind']}]", f"{event['node']}: {event['detail']}")
        elif kind == "exit":
            node.exit_event = event

    def spawn(self, node: Node, fresh: bool) -> None:
        # Stores accepted by the dying incarnation (between the bump before the kill and its
        # death) are not expected to survive on the new one.
        self.bump(node)
        if fresh:
            self.incarnations.lose(node.index)
        else:
            self.incarnations.leave(node.index)
        if fresh:
            node.disk.unlink(missing_ok=True)
            Path(str(node.disk) + ".keys").unlink(missing_ok=True)
            Path(str(node.disk) + ".floor").unlink(missing_ok=True)
        self.events["restart_fresh" if fresh else "restart_keep"] += (
            node.incarnation >= 0
        )
        node.past = node.total
        node.counters = {}
        node.incarnation += 1
        node.ready.clear()
        node.exit_event = None
        node.expect_exit = False
        command = [
            sys.executable,
            str(HERE / "chaos_worker.py"),
            "--name",
            node.name,
            "--nodes",
            str(self.args.procs),
            "--disk",
            str(node.disk),
            "--disk-bytes",
            str(self.args.disk_bytes),
            *self.provider_args(),
            "--seed",
            str(self.args.seed),
            "--incarnation",
            str(node.incarnation),
            "--keys",
            str(self.args.keys),
            "--gen-file",
            str(self.gen_path),
            "--outstanding",
            str(self.args.outstanding),
            "--stall-secs",
            str(self.args.stall_secs),
            "--direct-receive" if self.args.direct_receive else "--no-direct-receive",
        ]
        command += ["--incarnations-file", str(self.inc_path)]
        command += ["--quiet-file", str(self.quiet_path)]
        if self.dead_owner_probes():
            command.append("--dead-owner-probes")
        logfile = node.log_path.open("a")
        logfile.write(f"\n===== incarnation {node.incarnation} fresh={fresh} =====\n")
        logfile.flush()
        node.proc = subprocess.Popen(
            command,
            env=self.env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=logfile,
            text=True,
            bufsize=1,
        )
        logfile.close()
        node.state = "starting"
        node.deadline = time.monotonic() + STARTUP_TIMEOUT
        threading.Thread(
            target=self.reader, args=(node, node.proc), daemon=True
        ).start()

    def dead_owner_probes(self) -> bool:
        """Whether the dead-owner scenario (--dead-owner-prob) is on; it needs 3 nodes."""
        return getattr(self.args, "dead_owner_prob", 0.0) > 0 and self.args.procs >= 3

    def bump(self, node: Node) -> None:
        """Tell all workers that expectations about node no longer hold."""
        (value,) = struct.unpack_from("<Q", self.generations, 8 * node.index)
        struct.pack_into("<Q", self.generations, 8 * node.index, value + 1)

    def mark_up(self, node: Node) -> None:
        now = time.monotonic()
        restarted = node.state == "starting"
        node.state = "up"
        self.incarnations.ready(node.index)
        node.ready_at = node.last_progress = node.last_success = node.last_hb = now
        if restarted and node.incarnation > 0 and node.recovered:
            log(f"ready   {node.name} recovered {node.recovered} keys from its disk")
        self.bump(node)

    def count(self, state: str) -> int:
        return sum(1 for n in self.nodes if n.state == state)

    # ------------------------------------------------------------------ chaos
    def announce_down(self, node: Node) -> None:
        self.bump(node)  # before the node really goes away
        self.incarnations.leave(node.index)  # "disturbed": not ready until mark_up

    def hurt(self, node: Node) -> None:
        assert node.proc is not None
        how = self.rng.choices(
            ["kill9", "term", "freeze"], weights=[60, 20, 20 if self.args.freeze else 0]
        )[0]
        self.events[how] += 1
        down_for = self.rng.uniform(0.5, self.args.max_downtime)
        if self.dead_owner_probes() and self.rng.random() < self.args.dead_owner_prob:
            # A hard kill: member record, keyloc and diskid entries stay in ETCD, and the
            # restart on an empty disk loses the keys (a previous image would recover a
            # snapshot), so lookups meet stale owners.
            if how != "kill9":
                self.events[how] -= 1
                how = "kill9"
                self.events[how] += 1
            self.events["stale_kill"] += 1
            node.fresh_restart = True
        log(
            f"{how:7s} {node.name} (incarnation {node.incarnation}) for ~{down_for:.1f}s"
        )
        self.announce_down(node)
        self.disturbances.append((time.monotonic(), node.index, how))
        node.restart_at = time.monotonic() + down_for
        if how == "freeze":
            node.proc.send_signal(signal.SIGSTOP)
            node.state = "frozen"
            return
        node.expect_exit = True
        if how == "kill9":
            node.proc.kill()
            node.proc.wait()
            # Not `lose`: a restart on the previous image recovers a snapshot, so the keys
            # are only gone when the disk is deleted (spawn).
            node.state = "down"
        else:
            node.proc.terminate()
            node.term_at = time.monotonic()
            node.state = "stopping"
            node.deadline = time.monotonic() + SHUTDOWN_TIMEOUT

    def close_failure_explained(self, node: Node) -> bool:
        """Was another node killed or frozen shortly before (or while) `node` was told to stop?
        Its close may then fail: a task waits for a transfer to the dead peer, which UCX gives
        up on only after `ucx_failure_secs`, longer than the close's drain limit, and the Agent
        keeps the buffers until the process exits. A peer that was stopped with SIGTERM closed
        its connections; not at the final stop of all nodes either.
        """
        if self.final_shutdown:
            return False
        window = AGENT_DRAIN_SECS + cc.ucx_failure_secs(self.env)
        return any(
            index != node.index
            and how in ("kill9", "freeze")
            and node.term_at - window <= at <= node.term_at + AGENT_DRAIN_SECS
            for at, index, how in self.disturbances
        )

    def chaos_step(self, now: float, next_event: float) -> float:
        if now < next_event or self.args.chaos_interval <= 0:
            return next_event
        up = [n for n in self.nodes if n.state == "up"]
        burst = self.rng.choice([1, 1, 1, 1, 2, 3])
        budget = max(0, len(up) - self.args.min_alive)
        for node in self.rng.sample(up, min(burst, budget)):
            self.hurt(node)
        return now + self.rng.expovariate(1.0 / self.args.chaos_interval)

    def revive(self, node: Node, now: float) -> None:
        if node.state == "frozen":
            assert node.proc is not None
            node.proc.send_signal(signal.SIGCONT)
            self.mark_up(node)
            log(f"thawed  {node.name}")
        elif node.state == "down":
            roll = self.rng.random() < 0.5  # always drawn: a seed keeps its schedule
            fresh = node.fresh_restart or roll
            node.fresh_restart = False
            log(
                f"restart {node.name} on {'an empty disk' if fresh else 'its previous disk image'}"
            )
            self.spawn(node, fresh)

    # ------------------------------------------------------------- watchdogs
    def check_nodes(self, now: float) -> None:
        stall = self.args.stall_secs
        for node in self.nodes:
            proc = node.proc
            if proc is None:
                continue
            code = proc.poll()
            if node.state == "starting":
                if code is not None:
                    self.fail(
                        "STARTUP_FAILED",
                        f"{node.name} exited with {code}\n{self.tail(node)}",
                    )
                    node.state = "down"
                elif node.ready.is_set():
                    self.mark_up(node)
                elif now > node.deadline:
                    self.fail(
                        "STARTUP_TIMEOUT",
                        f"{node.name} not ready after {STARTUP_TIMEOUT}s\n{self.tail(node)}",
                    )
                    proc.kill()
                    node.state = "down"
            elif node.state == "stopping":
                if code is not None:
                    error = (node.exit_event or {}).get("close_error")
                    if error and code == 0:
                        if self.close_failure_explained(node):
                            self.events["close_failed_explained"] += 1
                            log(
                                f"close of {node.name} failed after a disturbance of a peer"
                            )
                        else:
                            self.fail(
                                "CLOSE_FAILED",
                                f"{node.name} could not close: {error}\n{self.tail(node)}",
                            )
                    elif code != 0 or node.exit_event is None:
                        self.fail(
                            "UNCLEAN_SHUTDOWN",
                            f"{node.name} exit code {code}\n{self.tail(node)}",
                        )
                    node.state = "down"
                elif now > node.deadline:
                    self.fail(
                        "SHUTDOWN_HANG",
                        f"{node.name} did not stop {SHUTDOWN_TIMEOUT}s after SIGTERM\n{self.tail(node)}",
                    )
                    proc.kill()
                    node.state = "down"
            elif (
                node.state in ("up", "frozen")
                and code is not None
                and not node.expect_exit
            ):
                self.fail(
                    "UNEXPECTED_EXIT",
                    f"{node.name} died with {code}\n{self.tail(node)}",
                )
                node.state = "down"
            elif node.state == "up" and now - node.ready_at > GRACE_SECS:
                self.check_progress(node, now, stall)

    def check_progress(self, node: Node, now: float, stall: float) -> None:
        silent = now - node.last_hb
        idle = now - node.last_progress
        if silent > stall or idle > stall:
            assert node.proc is not None
            node.proc.send_signal(
                signal.SIGUSR1
            )  # outstanding batches + stacks into its log
            node.proc.send_signal(
                signal.SIGUSR2
            )  # stacks, also if stuck in native code
            time.sleep(0.5)
            what = "no heartbeat" if silent > stall else "no transfer completed"
            self.fail(
                "STALL",
                f"{node.name}: {what} for {max(silent, idle):.1f}s\n{self.tail(node, 60)}",
            )
            node.last_progress = node.last_hb = now
        elif now - node.last_success > 3 * stall:
            self.fail(
                "NO_SUCCESS",
                f"{node.name}: no transfer succeeded for {now - node.last_success:.1f}s",
            )
            node.last_success = now

    # ----------------------------------------------------------------- phases
    def report(self) -> None:
        total: dict[str, int] = {}
        for node in self.nodes:
            for key, value in node.total.items():
                total[key] = total.get(key, 0) + value
        states = {
            s: self.count(s) for s in ("up", "starting", "frozen", "stopping", "down")
        }
        log(
            f"nodes {states} completed={total.get('completed', 0)} store_ok={total.get('store_ok', 0)} "
            f"load_hit={total.get('load_hit', 0)} verified={total.get('verified_bytes', 0) >> 20}MiB "
            f"load_miss={total.get('load_miss', 0)} load_err={total.get('load_err', 0)} "
            f"strict ok/err={total.get('strict_ok', 0)}/{total.get('strict_err', 0)}"
        )

    def run_until(self, end: float, chaos: bool) -> None:
        next_event = time.monotonic() + 2.0
        next_report = time.monotonic() + self.args.report_secs
        while time.monotonic() < end and not self.failures:
            now = time.monotonic()
            self.check_nodes(now)
            tcpstore = getattr(self, "tcpstore", None)
            if self.provider == "tcpstore" and tcpstore and tcpstore.poll() is not None:
                self.failures.append("TCPStore server died")
                break
            if chaos:
                next_event = self.chaos_step(now, next_event)
            for node in self.nodes:
                if node.state in ("down", "frozen") and now >= node.restart_at:
                    self.revive(node, now)
            if now >= next_report:
                self.report()
                next_report = now + self.args.report_secs
            time.sleep(0.1)

    def wait_all_up(self) -> None:
        deadline = time.monotonic() + STARTUP_TIMEOUT + 10
        while time.monotonic() < deadline and not self.failures:
            self.check_nodes(time.monotonic())
            if all(n.state == "up" for n in self.nodes):
                return
            for node in self.nodes:
                if node.state in ("down", "frozen"):
                    node.restart_at = 0
                    self.revive(node, time.monotonic())
            time.sleep(0.1)
        if not self.failures:
            self.fail(
                "NOT_ALL_UP",
                str([(n.name, n.state) for n in self.nodes if n.state != "up"]),
            )

    def quiet_phase(self, label: str, measure_secs: float) -> None:
        """Stop the chaos, bring every node back and require that the cluster serves again.

        Once nothing was disturbed for `quiet_secs` (the peers rediscovered the restarted
        nodes and UCX gave up on the dead connections), every load from a healthy owner
        submitted during the next `measure_secs` has to succeed (`QUIET_ERROR`, judged by
        the workers, cc.QuietWindow) and every node has to store and load again
        (`NOT_HEALED`). A load that was in flight when the chaos paused is not judged. What
        an always-killing disturber breaks is not expected to work, only that the system
        works again once it stops.
        """
        log(
            f"{label}: no more chaos; loads must succeed after {self.quiet_secs:.0f}s of quiet"
        )
        self.wait_all_up()
        if self.failures:
            return
        start = time.monotonic()
        self.quiet.open(time.monotonic_ns() + int(self.quiet_secs * 1e9))
        self.run_until(start + self.quiet_secs, chaos=False)
        before = {n.name: dict(n.counters) for n in self.nodes}
        self.run_until(start + self.quiet_secs + measure_secs, chaos=False)
        self.quiet.close(time.monotonic_ns())
        self.run_until(time.monotonic() + QUIET_DRAIN_SECS, chaos=False)
        if self.failures:
            return
        judged = 0
        for node in self.nodes:
            gained = {
                k: node.counters.get(k, 0) - before[node.name].get(k, 0)
                for k in ("store_ok", "load_hit", "completed", "quiet_ok")
            }
            judged += gained["quiet_ok"]
            if gained["store_ok"] == 0 or gained["load_hit"] == 0:
                self.fail(
                    "NOT_HEALED",
                    f"{node.name} did not store and load again after the chaos: {gained}",
                )
        if not self.failures and judged < MIN_QUIET_LOADS:
            self.fail(
                "NO_COVERAGE",
                f"{label}: only {judged} loads were judged in {measure_secs:.0f}s of quiet",
            )
        if not self.failures:
            log(
                f"{label}: {judged} loads submitted after {self.quiet_secs:.0f}s of quiet "
                "all succeeded"
            )

    def chaos_phase(self) -> None:
        """`--duration` seconds of chaos, with a quiet phase every `--breather-every` seconds."""
        remaining = self.args.duration
        every = getattr(self.args, "breather_every", 0.0)
        while remaining > 0 and not self.failures:
            span = min(every, remaining) if every > 0 else remaining
            self.run_until(time.monotonic() + span, chaos=True)
            remaining -= span
            if every > 0 and remaining > 0 and not self.failures:
                self.quiet_phase("breather", self.args.quiet_measure_secs)

    def heal_phase(self) -> None:
        self.quiet_phase("heal phase", self.args.heal_secs)

    def shutdown_nodes(self) -> None:
        log("stopping all nodes (SIGTERM, clean close)")
        self.final_shutdown = True
        # A closing node retires its ETCD records: lookups of its keys are misses from now on.
        for node in self.nodes:
            if node.state in ("up", "starting"):
                self.announce_down(node)
        for node in self.nodes:
            if node.proc is not None and node.state in ("up", "starting"):
                node.expect_exit = True
                node.proc.terminate()
                node.state = "stopping"
                node.deadline = time.monotonic() + SHUTDOWN_TIMEOUT
        deadline = time.monotonic() + SHUTDOWN_TIMEOUT + 5
        while (
            any(n.state == "stopping" for n in self.nodes)
            and time.monotonic() < deadline
        ):
            self.check_nodes(time.monotonic())
            time.sleep(0.1)

    def final_checks(self) -> None:
        total: dict[str, int] = {}
        for node in self.nodes:
            for key, value in node.total.items():
                total[key] = total.get(key, 0) + value
        strict = total.get("strict_ok", 0) + total.get("strict_err", 0)
        rate = total.get("strict_err", 0) / strict if strict else 0.0
        log(f"summary: {json.dumps(total, sort_keys=True)}")
        log(f"chaos events: {self.events}; strict error rate {rate:.4f} of {strict}")
        if strict == 0:
            self.fail(
                "NO_COVERAGE", "no load of a key with a durability expectation ran"
            )
        elif rate > self.args.max_strict_error_rate:
            self.fail(
                "STRICT_ERRORS",
                f"{rate:.2%} of loads from healthy owners failed with ERROR "
                f"(sanity limit {self.args.max_strict_error_rate:.2%}; the quiet windows "
                "judge them exactly)",
            )
        local = total.get("local_store_ok", 0) + total.get("local_store_err", 0)
        local_rate = total.get("local_store_err", 0) / local if local else 0.0
        log(f"stores to the own disk failed: {local_rate:.4%} of {local}")
        if local_rate > self.args.max_local_store_error_rate:
            self.fail(
                "LOCAL_STORES_FAILING",
                f"{local_rate:.2%} of stores to the node's own disk failed "
                f"(limit {self.args.max_local_store_error_rate:.2%})",
            )
        self.check_dead_owner(total)
        if total.get("load_hit", 0) == 0 or total.get("store_ok", 0) == 0:
            self.fail("NO_COVERAGE", "no store or no load ever succeeded")

    def check_dead_owner(self, total: dict[str, int]) -> None:
        """Verdict of the dead-owner scenario (workers already failed on wrong answers)."""
        if not self.dead_owner_probes():
            return
        ok = total.get("pair_dead_ok", 0) + total.get("solo_dead_ok", 0)
        err = total.get("pair_dead_err", 0) + total.get("solo_dead_err", 0)
        rate = err / (ok + err) if ok + err else 0.0
        log(
            f"dead owners: {self.events['stale_kill']} stale kills; lookups after the owner's "
            f"restart: keys with a live owner ok/err {total.get('pair_dead_ok', 0)}/"
            f"{total.get('pair_dead_err', 0)}, keys without one not found/err "
            f"{total.get('solo_dead_ok', 0)}/{total.get('solo_dead_err', 0)}; "
            f"error rate {rate:.4f}"
        )
        if self.events["stale_kill"] >= 2 and ok + err < 20:
            self.fail(
                "NO_COVERAGE",
                f"{self.events['stale_kill']} stale kills but only {ok + err} lookups judged "
                "after an owner's restart",
            )
        elif rate > self.args.max_dead_owner_error_rate:
            self.fail(
                "DEAD_OWNER_ERRORS",
                f"{rate:.2%} of lookups of keys with a live owner or no owner at all failed "
                f"with ERROR because of a stale owner "
                f"(limit {self.args.max_dead_owner_error_rate:.2%})",
            )

    def teardown(self) -> None:
        for node in self.nodes:
            if node.proc is not None and node.proc.poll() is None:
                if node.state == "frozen":
                    node.proc.send_signal(signal.SIGCONT)
                node.proc.kill()
                node.proc.wait()
        if self.etcd is not None:
            self.etcd.terminate()
            self.etcd.wait()
        if self.tcpstore is not None:
            with_tcpstore.stop_server(self.tcpstore)
            self.tcpstore = None

    def run(self) -> int:
        args = self.args
        log(
            f"seed {args.seed}; {args.procs} nodes, {args.keys} keys of {cc.MIN_SIZE >> 10}-{cc.MAX_SIZE >> 10} KiB "
            f"(<= {args.keys * cc.MAX_SIZE >> 20} MiB per {args.disk_bytes >> 20} MiB disk); "
            f"{args.duration}s of chaos; work dir {self.workdir}"
        )
        try:
            self.start_metadata_server()
            for node in self.nodes:
                self.spawn(node, fresh=True)
            deadline = time.monotonic() + STARTUP_TIMEOUT
            while not all(n.state == "up" for n in self.nodes) and not self.failures:
                self.check_nodes(time.monotonic())
                if time.monotonic() > deadline:
                    self.fail("STARTUP_TIMEOUT", "not all nodes became ready")
                time.sleep(0.1)
            log("all nodes up; chaos starts")
            if not self.failures:
                self.chaos_phase()
            if not self.failures:
                self.heal_phase()
            if not self.failures:
                self.report()
                self.shutdown_nodes()
            if not self.failures:
                self.final_checks()
        finally:
            self.teardown()
        if self.failures:
            log(
                f"FAILED with {len(self.failures)} error(s); logs in {self.workdir / 'logs'}"
            )
            for failure in self.failures[:10]:
                print("  - " + failure.replace("\n", "\n    "), flush=True)
            return 1
        log("PASSED")
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--procs", type=int, default=16)
    parser.add_argument(
        "--provider",
        choices=["etcd", "tcpstore"],
        default=os.environ.get("CHAOS_PROVIDER") or "etcd",
        help="metadata service and server: etcd (default) or a PyTorch TCPStore "
        "(interpreter with PyTorch: NIXL_SSD_POOLING_TCPSTORE_PYTHON); env CHAOS_PROVIDER",
    )
    parser.add_argument(
        "--duration", type=float, default=120.0, help="seconds of chaos"
    )
    parser.add_argument(
        "--heal-secs",
        type=float,
        default=15.0,
        help="seconds of verification after the chaos",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="random seed (default: random, printed)"
    )
    parser.add_argument("--disk-bytes", type=int, default=1 << 30)
    parser.add_argument(
        "--keys",
        type=int,
        default=0,
        help="key space (default: largest that always fits one disk)",
    )
    parser.add_argument(
        "--outstanding", type=int, default=6, help="concurrent batches per node"
    )
    parser.add_argument(
        "--stall-secs",
        type=float,
        default=20.0,
        help="no completed transfer for this long is an ERROR",
    )
    parser.add_argument(
        "--chaos-interval",
        type=float,
        default=3.0,
        help="mean seconds between kill events; 0 disables the chaos",
    )
    parser.add_argument("--max-downtime", type=float, default=6.0)
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="also freeze nodes with SIGSTOP (see docs/chaos_test.md: UCX aborts a thawed process)",
    )
    parser.add_argument(
        "--min-alive",
        type=int,
        default=0,
        help="never hurt a node below this many up (default: half)",
    )
    parser.add_argument(
        "--dead-owner-prob",
        type=float,
        default=0.0,
        help="probability that a hurt node is SIGKILLed (its ETCD records stay behind) and "
        "that the others look up keys it held before the restart; 0 disables the probes",
    )
    parser.add_argument(
        "--max-dead-owner-error-rate",
        type=float,
        default=0.25,
        help="sanity limit of the share of lookups during a stale kill that may fail with "
        "ERROR (they may while the chaos runs; wrong answers are judged exactly)",
    )
    parser.add_argument(
        "--max-strict-error-rate",
        type=float,
        default=0.25,
        help="sanity limit of the share of loads from healthy owners that fail while the "
        "chaos runs (they may fail then: the quiet windows are what is judged exactly)",
    )
    parser.add_argument(
        "--quiet-secs",
        type=float,
        default=None,
        help="undisturbed time before loads are judged (default: discovery grace + UCX "
        "failure time of the transports in UCX_TLS + margin)",
    )
    parser.add_argument(
        "--quiet-measure-secs",
        type=float,
        default=10.0,
        help="seconds of judged loads in each breather",
    )
    parser.add_argument(
        "--breather-every",
        type=float,
        default=0.0,
        help="stop the chaos for a quiet phase after this many seconds of chaos (0: only "
        "the heal phase at the end is judged)",
    )
    parser.add_argument(
        "--max-local-store-error-rate",
        type=float,
        default=0.02,
        help="stores to the own disk may fail with BUSY when another writer holds the identity",
    )
    parser.add_argument("--report-secs", type=float, default=5.0)
    parser.add_argument(
        "--direct-receive",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Agent direct_receive (loads straight into caller memory); see docs/chaos_test.md",
    )
    parser.add_argument(
        "--workdir", help="directory for disks and logs (default: a temporary one)"
    )
    parser.add_argument(
        "--keep", action="store_true", help="keep the work dir after a passing run"
    )
    args = parser.parse_args()
    if args.seed is None:
        args.seed = random.SystemRandom().randrange(1 << 32)
    if args.procs < 2:
        parser.error("--procs must be at least 2")
    if not 0.0 <= args.dead_owner_prob <= 1.0:
        parser.error("--dead-owner-prob must be 0..1")
    if args.dead_owner_prob > 0 and args.procs < 3:
        parser.error("--dead-owner-prob needs --procs of at least 3")
    capacity = cc.max_keys(args.disk_bytes)
    args.keys = args.keys or capacity
    if not 0 < args.keys <= capacity:
        parser.error(
            f"--keys must be 1..{capacity}: all keys must fit one {args.disk_bytes}-byte disk"
        )
    args.min_alive = args.min_alive or args.procs // 2
    workdir = Path(args.workdir or tempfile.mkdtemp(prefix="nixl_ssd_pooling-chaos-"))
    workdir.mkdir(parents=True, exist_ok=True)
    need = args.procs * args.disk_bytes * 5 // 4
    free = shutil.disk_usage(workdir).free
    if free < need:
        parser.error(
            f"{workdir} has {free >> 30} GiB free, {need >> 30} GiB needed for {args.procs} disks"
        )
    chaos = Chaos(args, workdir)

    # A timeout or cancel of the caller sends SIGTERM: unwind through run()'s finally, which stops the
    # nodes and etcd, instead of leaving them running.
    # One-shot: a second SIGTERM must not interrupt the teardown.
    def on_sigterm(*_: object) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        sys.exit(128 + signal.SIGTERM)

    signal.signal(signal.SIGTERM, on_sigterm)
    status = chaos.run()
    if status == 0 and not args.keep and not args.workdir:
        shutil.rmtree(workdir, ignore_errors=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
