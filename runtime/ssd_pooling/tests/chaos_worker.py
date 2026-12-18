# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One node of the chaos test (started by chaos_test.py, not meant to be run by hand).

The process owns one Agent with a direct-I/O disk file, discovers its peers through
ETCD, and keeps a few batches outstanding: stores of random keys onto a random node
(by location hint), loads of random keys (some stored by this process earlier, many
never stored by it) and presence checks. Every loaded value is verified against the
stable key -> value mapping of chaos_common. Violations are reported on stdout as a
``fatal`` event and end the process with exit code 3.

Protocol with the orchestrator (one JSON object per line):
  stdout: ready, hb (1 Hz heartbeat with cumulative counters), fatal, exit
  --gen-file: shared memory with one counter per node, bumped by the orchestrator just
          before a node is killed or frozen and when it is back; every durability expectation
          about a node is dropped when its counter changes (read at the time of judging, so a
          frozen process cannot judge with stale knowledge)
  SIGTERM: stop submitting, drain, check for leaks, close CLEAN, remember the local keys
          next to the disk (``<disk>.keys``) and exit 0.
"""

from __future__ import annotations

import argparse
import ctypes
import faulthandler
import json
import mmap
import os
import random
import signal
import struct
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any, NoReturn

import chaos_common as cc

from nixl.ssd_pooling import (
    Agent,
    EtcdEndpoint,
    ObjectDescriptor,
    ObjectResult,
    TcpStoreEndpoint,
    TransferHandle,
)

SLOT = cc.MAX_SIZE
SLOTS = 32
OBJECTS_PER_BATCH = 4
OP_CANCEL_PROBABILITY = 0.02
WRONG_LENGTH_PROBABILITY = 0.04
# Client deadline per batch; the Agent's own request timeouts are far shorter.
OP_DEADLINE_SECS = 15.0
# After cancel() the batch must reach a terminal state within this time.
DRAIN_DEADLINE_SECS = 10.0

# Dead-owner scenario (--dead-owner-probes, docs/chaos_test.md).
PROBE_LIMIT = 160  # probe keys per incarnation
PROBE_STORE_PROBABILITY = 0.12
PROBE_LOAD_PROBABILITY = 0.03  # raised to ...AFTER_RESTART after a node lost its data
PROBE_LOAD_AFTER_RESTART_PROBABILITY = 0.35
PROBE_EXISTS_PROBABILITY = 0.25  # of the probe lookups
RESTART_GRACE_SECS = 1.0  # a restarted owner counts as replaced this long after "ready"
RECENT_RESTART_SECS = 25.0

OUT_LOCK = threading.Lock()
# The Rust logs of the Agent go to the node's log (CHAOS_LOG_LEVEL=warn|info|debug|trace).
LOG_LEVEL: Any = os.environ.get("CHAOS_LOG_LEVEL", "off")


def emit(event: dict[str, Any]) -> None:
    line = json.dumps(event, separators=(",", ":"))
    with OUT_LOCK:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


class Generations:
    """Read-only view of the orchestrator's per-node counters (see chaos_test.py)."""

    def __init__(self, path: str, names: list[str]) -> None:
        self.index = {name: i for i, name in enumerate(names)}
        with open(path, "rb") as handle:
            self.memory = mmap.mmap(
                handle.fileno(), 8 * len(names), prot=mmap.PROT_READ
            )

    def __getitem__(self, name: str) -> int:
        return int(struct.unpack_from("<Q", self.memory, 8 * self.index[name])[0])

    def __repr__(self) -> str:
        return str({name: self[name] for name in self.index})


class Probe:
    """A key of the dead-owner scenario: stored only on `targets` (1 or 2 nodes)."""

    __slots__ = ("key", "targets", "failed", "owners")

    def __init__(self, key: bytes, targets: list[str]) -> None:
        self.key = key
        self.targets = targets
        self.failed = False
        # owner -> (its generation, its `lost` counter) at the store's submit
        self.owners: dict[str, tuple[int, int]] = {}


class Item:
    """One object of a batch."""

    __slots__ = (
        "key",
        "slot",
        "size",
        "target",
        "hints",
        "entry",
        "wrong_len",
        "probe",
        "dead",
        "submitted_ns",
        "quiet",
    )

    def __init__(self, key: bytes, slot: int, size: int) -> None:
        self.key = key
        self.slot = slot
        self.size = size
        self.target: str | None = None  # store destination
        self.hints: list[str] | None = None
        # (owner, owner generation) of an earlier successful store when it is still
        # expected to be readable; None if nothing is expected.
        self.entry: tuple[str, int] | None = None
        self.wrong_len = False
        self.probe: Probe | None = None
        self.submitted_ns = time.monotonic_ns()
        self.quiet = 0  # cc.QuietWindow epoch the load was submitted in; 0: outside any
        # Probe lookup: owner -> (generation, lost, up_since) of the probe's owners at submit.
        self.dead: dict[str, tuple[int, int, int]] = {}


class Op:
    __slots__ = ("kind", "handle", "items", "t0", "forgiven0", "cancelled_at")

    def __init__(
        self,
        kind: str,
        handle: TransferHandle,
        items: list[Item],
        t0: float,
        forgiven0: float,
    ) -> None:
        self.kind = kind
        self.handle = handle
        self.items = items
        self.t0 = t0
        self.forgiven0 = forgiven0
        self.cancelled_at: float | None = None


class Worker:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.name: str = args.name
        self.names = [cc.node_name(i) for i in range(args.nodes)]
        self.rng = random.Random(f"{args.seed}/{args.name}/{args.incarnation}")
        self.disk = Path(args.disk)
        self.keys_file = Path(args.disk + ".keys")
        # Keys the last incarnation recovered or the last clean close wrote: what a restart after
        # an unclean exit must still find (cc.check_recovery). Removed when a key is removed.
        self.floor_file = Path(args.disk + ".floor")
        self.stopping = False
        self.last_loop = time.monotonic()
        # Time the process was stopped or starved (SIGSTOP); not held against deadlines.
        self.forgiven = 0.0
        self.counters: dict[str, int] = {
            name: 0
            for name in (
                "completed",
                "store_ok",
                "store_err",
                "load_hit",
                "load_miss",
                "load_err",
                "exists_ok",
                "exists_miss",
                "exists_err",
                "strict_ok",
                "strict_err",
                "quiet_ok",
                "soft_hit",
                "soft_miss",
                "cancelled",
                "wrong_len_rejected",
                "verified_bytes",
                "local_store_ok",
                "local_store_err",
                "probe_stored",
                "probe_store_raced",
                "probe_lookups",
                "pair_dead_ok",
                "pair_dead_err",
                "solo_dead_ok",
                "solo_dead_err",
            )
        }
        # Peer generations: bumped by the orchestrator around every kill, freeze and restart.
        self.generation = Generations(args.gen_file, self.names)
        # Keys this process stored successfully: key -> (owner, owner generation at submit).
        self.stored_keys: list[bytes] = []
        self.stored_index: dict[bytes, tuple[str, int]] = {}
        self.store_inflight: set[bytes] = set()
        self.ops: list[Op] = []
        # Recent finished batches, to explain a failure (who else touched this key or buffer).
        self.history: deque[str] = deque(maxlen=300)
        self.free_slots = list(range(SLOTS))
        self.local_keys: set[bytes] = set()
        self.removed_events = 0  # REMOVED reports (undone stores, evictions)
        self.expected_recovered: set[bytes] = set()
        self.incarnations: cc.Incarnations | None = None
        if args.incarnations_file:
            self.incarnations = cc.Incarnations(
                args.incarnations_file, len(self.names), writable=False
            )
        self.quiet: cc.QuietWindow | None = None
        if args.quiet_file:
            self.quiet = cc.QuietWindow(args.quiet_file, writable=False)
        self.probes: list[Probe] = []  # stored on all their targets
        self.probes_started = 0
        self.probe_followups: list[Probe] = []  # pairs with the second store to submit

    # ------------------------------------------------------------------ setup
    batch_context = ""

    def fatal(self, kind: str, detail: str) -> NoReturn:
        detail = f"{detail} [{self.batch_context}]" if self.batch_context else detail
        emit({"ev": "fatal", "node": self.name, "kind": kind, "detail": detail})
        faulthandler.dump_traceback(all_threads=True)
        sys.stderr.flush()
        os._exit(3)

    def on_key_change(self, events: list[dict[str, Any]]) -> None:
        """Track the keys this node holds: STORED adds a key, REMOVED drops it again.

        REMOVED comes from eviction, delete, and from a store whose announcement failed (the
        value is taken off the disk again, but the callback saw its STORED report first).
        A key set that only grows would expect keys that a restart can no longer replay.
        """
        for event in events:
            if event["namespace"] != cc.NAMESPACE:
                continue
            if event["kind"] == "REMOVED":
                self.local_keys.discard(event["key"])
                self.removed_events += 1
                if event["key"] in self.floor:
                    # A later snapshot need not hold it: no longer required after a restart.
                    self.floor.discard(event["key"])
                    self.write_keys(self.floor_file, self.floor)
            else:
                self.local_keys.add(event["key"])

    def metadata_endpoint(self) -> EtcdEndpoint | TcpStoreEndpoint:
        args = self.args
        if args.provider == "tcpstore":
            return {
                "type": "tcpstore",
                "host": "127.0.0.1",
                "port": args.tcpstore_port,
                "namespace": args.namespace,
            }
        return {"type": "etcd", "hosts": [args.etcd]}

    def start(self) -> None:
        args = self.args
        self.expected_recovered = set()
        self.floor: set[bytes] = set()
        if not self.disk.exists():
            self.recovery_mode = "fresh"
        elif self.keys_file.exists():
            self.recovery_mode = "clean"
            self.expected_recovered = self.read_keys(self.keys_file)
        else:
            self.recovery_mode = "unclean"
            if self.floor_file.exists():
                self.floor = self.read_keys(self.floor_file)
        self.pool = mmap.mmap(-1, SLOT * SLOTS)  # page aligned, as direct I/O needs
        self.base = ctypes.addressof(ctypes.c_char.from_buffer(self.pool))
        self.agent = Agent(
            {
                "name": self.name,
                "peer_discovery_method": self.metadata_endpoint(),
                "key_lookup_method": self.metadata_endpoint(),
                "key_change_callback": self.on_key_change,  # type: ignore[typeddict-item]
                "replay_existing_keys": True,
                "direct_io": True,
                "direct_receive": args.direct_receive,
                "log_level": LOG_LEVEL,
                "log_target": "stderr",
                "staging_slots": 16,
                "staging_slot_bytes": 2 * SLOT,
                "max_inflight": 64,
                "load_timeout_ms": 3000,
                "store_timeout_ms": 6000,
                "disks": [
                    {
                        "path": str(self.disk),
                        "capacity_bytes": args.disk_bytes,
                        "unit_bytes": cc.UNIT_BYTES,
                        "create": True,
                    }
                ],
            }
        )
        # A clean close writes the keys again; the next restart after an unclean exit recovers
        # a committed snapshot instead (docs/g3_compressed_snapshot_protocol.md).
        self.keys_file.unlink(missing_ok=True)
        self.agent.register_memory([(self.base, SLOT * SLOTS, 0)])
        self.check_recovered(self.wait_for_replay())
        emit(
            {
                "ev": "ready",
                "node": self.name,
                "recovered": len(self.local_keys),
            }
        )
        threading.Thread(target=self.heartbeat, daemon=True).start()
        signal.signal(signal.SIGTERM, self.on_sigterm)
        signal.signal(signal.SIGUSR1, self.dump_state)
        faulthandler.register(
            signal.SIGUSR2, all_threads=True
        )  # works while stuck in native code

    def wait_for_replay(self) -> set[bytes]:
        """Wait until the Agent accepts operations; returns the keys reported until then.

        The Agent serves peers only after the callback processed every replayed key, so
        everything reported before the last refused call is a replayed key. Peers may
        store here as soon as the replay is over, and those stores are reported too;
        they are not part of the recovery.
        """
        deadline = time.monotonic() + 120
        while True:
            replayed = set(self.local_keys)
            try:
                handle = self.agent.batch_exists(
                    [{"key": b"probe", "namespace": cc.NAMESPACE}]
                )
                break
            except RuntimeError:  # startup replay still running
                if time.monotonic() > deadline:
                    self.fatal(
                        "REPLAY_STUCK", "startup key replay did not finish in 120 s"
                    )
                time.sleep(0.001)
        while self.agent.poll(handle) == "IN_PROG":
            time.sleep(0.001)
        self.agent.release(handle)
        return replayed

    @staticmethod
    def read_keys(path: Path) -> set[bytes]:
        return {line.encode() for line in path.read_text().split() if line}

    def write_keys(self, path: Path, keys: set[bytes]) -> None:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text("".join(key.decode() + "\n" for key in sorted(keys)))
        os.replace(tmp, path)

    def check_recovered(self, replayed: set[bytes]) -> None:
        """Judge the recovered keys (cc.check_recovery): after a clean close exactly the keys
        it had, after a deleted disk none, after an unclean exit (the Agent recovers the last
        committed snapshot) at least those of the last recovery or clean close.

        `replayed` holds the keys reported before the Agent accepted operations. Keys that
        peers stored right after the replay may be reported too, hence the superset on
        the other side.
        """
        got = set(self.local_keys)
        problem = cc.check_recovery(
            self.recovery_mode,
            replayed,
            got,
            self.expected_recovered,
            self.floor,
            self.args.keys,
        )
        if problem is not None:
            self.fatal("RECOVERY_MISMATCH", f"{self.recovery_mode}: {problem}")
        # What this recovery found is the floor of the next unclean restart; keys removed
        # since (on_key_change) are no longer in it.
        self.floor = (replayed | self.floor) & got
        self.write_keys(self.floor_file, self.floor)

    def dump_state(self, _signum: int, _frame: Any) -> None:
        """SIGUSR1 (sent by the orchestrator on a stall): outstanding batches and stacks."""
        now = time.monotonic()
        lines = [f"== state of {self.name} at {now:.2f}: stats {self.agent.stats()}"]
        for op in self.ops:
            lines.append(
                f"  {op.kind} {op.handle} age {now - op.t0:.1f}s cancelled={op.cancelled_at is not None} "
                + ", ".join(
                    f"{i.key.decode()[-7:]}->{i.target or i.hints}" for i in op.items
                )
            )
        print("\n".join(lines), file=sys.stderr, flush=True)
        faulthandler.dump_traceback(all_threads=True)

    def on_sigterm(self, _signum: int, _frame: Any) -> None:
        self.stopping = True

    def heartbeat(self) -> None:
        last = time.monotonic()
        while True:
            time.sleep(1.0)
            now = time.monotonic()
            if (
                now - last > 3.0
            ):  # stopped (SIGSTOP) or starved: do not blame the main loop
                self.forgiven += now - last - 1.0
                self.last_loop += now - last - 1.0
            last = now
            stuck = now - self.last_loop
            if stuck > self.args.stall_secs:
                self.fatal(
                    "DEADLOCK",
                    f"main loop made no progress for {stuck:.1f} s "
                    f"({len(self.ops)} batches outstanding)",
                )
            emit(
                {
                    "ev": "hb",
                    "node": self.name,
                    "c": dict(self.counters),
                    "inflight": len(self.ops),
                    "local_keys": len(self.local_keys),
                }
            )

    # ------------------------------------------------------------------ ops
    def pick_target(self) -> str:
        return self.name if self.rng.random() < 0.15 else self.rng.choice(self.names)

    def fresh_keys(self, count: int, avoid: set[bytes]) -> list[bytes]:
        keys: list[bytes] = []
        while len(keys) < count:
            key = cc.key_bytes(self.rng.randrange(self.args.keys))
            if key not in avoid and key not in keys:
                keys.append(key)
        return keys

    def new_items(self, keys: list[bytes], with_buffers: bool) -> list[Item]:
        items = []
        for key in keys:
            slot = self.free_slots.pop() if with_buffers else -1
            items.append(Item(key, slot, cc.value_size(key)))
        return items

    def descriptors(self, items: list[Item], hints_of: str) -> list[ObjectDescriptor]:
        result: list[ObjectDescriptor] = []
        for item in items:
            hints = [item.target] if hints_of == "store" and item.target else item.hints
            descriptor: ObjectDescriptor = {"key": item.key, "namespace": cc.NAMESPACE}
            if item.slot >= 0:
                descriptor["buffer"] = (self.base + item.slot * SLOT, item.size, 0)
            if hints:
                descriptor["location_hints"] = hints
            result.append(descriptor)
        return result

    def add_op(self, kind: str, handle: TransferHandle, items: list[Item]) -> None:
        self.ops.append(Op(kind, handle, items, time.monotonic(), self.forgiven))

    def submit_store(self) -> None:
        count = self.rng.randint(1, OBJECTS_PER_BATCH)
        items = self.new_items(self.fresh_keys(count, self.store_inflight), True)
        for item in items:
            item.target = self.pick_target()
            offset = item.slot * SLOT
            self.pool[offset : offset + item.size] = cc.value_bytes(item.key)
            item.entry = (item.target, self.generation[item.target])
            self.store_inflight.add(item.key)
        self.add_op(
            "store", self.agent.batch_store(self.descriptors(items, "store")), items
        )

    def choose_load_keys(self, count: int) -> list[bytes]:
        keys: list[bytes] = []
        while len(keys) < count:
            if self.stored_keys and self.rng.random() < 0.5:
                key = self.rng.choice(
                    self.stored_keys
                )  # stored earlier by this process
            else:
                key = cc.key_bytes(
                    self.rng.randrange(self.args.keys)
                )  # likely never stored by it
            if key not in keys:
                keys.append(key)
        return keys

    def plan_hints(self, item: Item) -> None:
        entry = self.stored_index.get(item.key)
        if entry is not None:
            owner, generation = entry
            item.entry = (owner, generation)
            roll = self.rng.random()
            if roll < 0.5:
                item.hints = [owner]
            elif roll < 0.75:
                item.hints = None
            else:
                item.hints = [self.rng.choice(self.names)]
        else:
            item.hints = (
                None if self.rng.random() < 0.4 else [self.rng.choice(self.names)]
            )

    def submit_load(self) -> None:
        count = self.rng.randint(1, OBJECTS_PER_BATCH)
        items: list[Item] = []
        for key in self.choose_load_keys(count):
            item = Item(key, self.free_slots.pop(), cc.value_size(key))
            self.plan_hints(item)
            local = item.entry is not None and self.still_expected(item)
            if (
                item.entry
                and local
                and item.entry[0] == self.name
                and self.rng.random() < WRONG_LENGTH_PROBABILITY
            ):
                item.wrong_len = (
                    True  # a length that differs from the stored one must not succeed
                )
                sizes = [
                    s
                    for s in range(cc.MIN_SIZE, cc.MAX_SIZE + 1, cc.BLOCK)
                    if s != item.size
                ]
                item.size = self.rng.choice(sizes)
            offset = item.slot * SLOT
            self.pool[offset : offset + item.size] = b"\xa5" * item.size
            if self.quiet is not None:
                item.quiet = self.quiet.stamp(item.submitted_ns)
            items.append(item)
        if any(item.wrong_len for item in items):
            # A length that cannot match rejects the whole local part of the batch
            # (InvalidArgument): the other items fail with it. Not judged.
            for item in items:
                item.quiet = 0
        handle = self.agent.batch_load(self.descriptors(items, "load"))
        self.add_op("load", handle, items)
        if self.rng.random() < OP_CANCEL_PROBABILITY:
            self.agent.cancel(handle)
            self.counters["cancelled"] += 1
            for item in items:
                item.quiet = 0  # cancelled on purpose: not judged

    def submit_exists(self) -> None:
        items = self.new_items(
            self.choose_load_keys(self.rng.randint(1, OBJECTS_PER_BATCH)), False
        )
        for item in items:
            self.plan_hints(item)
        self.add_op(
            "exists", self.agent.batch_exists(self.descriptors(items, "exists")), items
        )

    # ------------------------------------------------- dead-owner scenario
    def submit_probe_store(self) -> None:
        """Store a fresh key on one other node ("solo") or on two other nodes ("pair").

        No node but its targets ever holds it, so once a target is dead and its ETCD records
        are stale: a solo key has no live owner (lookups must say "not found"), a pair key has
        one (lookups must find it despite the other, dead, owner).
        """
        others = [n for n in self.names if n != self.name]
        pair = self.rng.random() < 0.5
        targets = self.rng.sample(others, 2 if pair else 1)
        # At most 24 bytes: the value header names key and size in 32 bytes.
        index = self.names.index(self.name)
        key = f"cd-{index:02d}-{self.args.incarnation:04d}-{self.probes_started:05d}".encode()
        assert len(key) <= 24
        self.probes_started += 1
        self.submit_probe_next(Probe(key, targets))

    def submit_probe_next(self, probe: Probe) -> None:
        """Store the key on the next target. One at a time: the Agent refuses a second
        concurrent store of an identity."""
        target = probe.targets[len(probe.owners)]
        item = Item(probe.key, self.free_slots.pop(), cc.value_size(probe.key))
        item.probe = probe
        item.target = target
        offset = item.slot * SLOT
        self.pool[offset : offset + item.size] = cc.value_bytes(probe.key)
        item.entry = (target, self.generation[target])
        assert self.incarnations is not None
        item.dead[target] = (
            item.entry[1],
            *self.incarnations.get(self.names.index(target)),
        )
        self.add_op(
            "store",
            self.agent.batch_store(self.descriptors([item], "store")),
            [item],
        )

    def submit_probe_lookup(self) -> None:
        assert self.incarnations is not None
        exists = self.rng.random() < PROBE_EXISTS_PROBABILITY
        count = min(self.rng.randint(1, OBJECTS_PER_BATCH), len(self.probes))
        items = []
        for probe in self.rng.sample(self.probes, count):
            item = Item(probe.key, -1 if exists else self.free_slots.pop(), 0)
            item.size = cc.value_size(probe.key)
            item.probe = probe
            for owner in probe.targets:  # no location hints: an ETCD lookup
                item.dead[owner] = (
                    self.generation[owner],
                    *self.incarnations.get(self.names.index(owner)),
                )
            if item.slot >= 0:
                offset = item.slot * SLOT
                self.pool[offset : offset + item.size] = b"\xa5" * item.size
            items.append(item)
        descriptors = self.descriptors(items, "exists" if exists else "load")
        self.counters["probe_lookups"] += 1
        if exists:
            self.add_op("exists", self.agent.batch_exists(descriptors), items)
        else:
            self.add_op("load", self.agent.batch_load(descriptors), items)

    def finish_probe_store(self, item: Item, result: ObjectResult) -> None:
        probe = item.probe
        assert probe is not None and item.entry is not None
        self.check_owner(item, result, "store")
        if result["status"] == "SUCCESS":
            if result["owner"] != item.target:
                self.fatal(
                    "BAD_OWNER",
                    f"store {item.key!r} hinted {item.target} landed on {result['owner']}",
                )
            _, lost, _ = item.dead[item.entry[0]]
            assert self.incarnations is not None
            if self.incarnations.get(self.names.index(item.entry[0]))[0] != lost:
                # The target lost data between submission and completion (killed or
                # restarted on an empty disk): the store may have been served by a later
                # incarnation, which legitimately holds the key. Not a probe.
                probe.failed = True
                self.counters["probe_store_raced"] += 1
                return
            probe.owners[item.entry[0]] = (item.entry[1], lost)
        else:
            probe.failed = True
            if result["status"] != "ERROR":
                self.fatal(
                    "STORE_FAILED", f"store of {item.key!r} to {item.target}: {result}"
                )
        if probe.failed:
            return
        if len(probe.owners) < len(probe.targets):
            self.probe_followups.append(probe)
        else:
            self.probes.append(probe)
            self.counters["probe_stored"] += 1

    def finish_probe_lookup(self, item: Item, result: ObjectResult, kind: str) -> None:
        """Judge a lookup without hints of a probe key (see submit_probe_store)."""
        assert self.incarnations is not None and item.probe is not None
        incarnations = self.incarnations
        probe = item.probe
        status = result["status"]
        if status == "SUCCESS" and kind == "load":
            offset = item.slot * SLOT
            got = bytes(self.pool[offset : offset + item.size])
            want = cc.value_bytes(item.key)
            if got != want:
                self.fatal("CORRUPT", cc.describe_mismatch(item.key, got, want))
        counters = self.counters

        def replaced(owner: str) -> bool:
            """The owner lost the key in a restart that was over (for the grace time) when
            the lookup was submitted, and was still the same incarnation when it completed.
            """
            _, lost, up_since = item.dead[owner]
            # Loads are exact. `exists` is best effort: a fast path answered from the
            # metadata provider, which may still name the previous incarnation until the
            # new one is discovered (DISCOVERY_GRACE_SECS).
            grace = RESTART_GRACE_SECS if kind == "load" else cc.DISCOVERY_GRACE_SECS
            return (
                lost > probe.owners[owner][1]
                and up_since != 0
                and incarnations.get(self.names.index(owner)) == (lost, up_since)
                and (up_since + grace * 1e9) <= item.submitted_ns
            )

        def kept(owner: str) -> bool:
            """The owner was not disturbed since the store and has been back up for the
            discovery grace period when the lookup was submitted."""
            _, up_since = incarnations.get(self.names.index(owner))
            _, own_up_since = incarnations.get(self.names.index(self.name))
            return (
                cc.discoverable(own_up_since, item.submitted_ns)
                and item.dead[owner][0]
                == probe.owners[owner][0]
                == self.generation[owner]
                and cc.discoverable(up_since, item.submitted_ns)
            )

        if len(probe.targets) == 1:
            if not replaced(probe.targets[0]):
                return
            if status == "SUCCESS":
                self.fatal(
                    "DEAD_OWNER_HIT",
                    f"{item.key!r} was only stored on {probe.targets[0]}, which lost it in a "
                    f"restart, yet a {kind} succeeded with owner {result['owner']!r}",
                )
            counters["solo_dead_ok" if status == "NOT_FOUND" else "solo_dead_err"] += 1
            return
        live = [o for o in probe.targets if kept(o)]
        if not live:
            return
        if status == "NOT_FOUND":
            self.fatal(
                "DATA_LOST",
                f"{item.key!r} is stored on {probe.targets} ({live} never down since) but a "
                f"{kind} without hints found nothing; generations {self.generation}",
            )
        if any(replaced(o) for o in probe.targets if o not in live):
            counters["pair_dead_ok" if status == "SUCCESS" else "pair_dead_err"] += 1

    def submit_random(self) -> None:
        if (
            self.args.dead_owner_probes
            and self.incarnations is not None
            and len(self.names) >= 3
        ):
            roll = self.rng.random()
            if self.probes_started < PROBE_LIMIT and roll < PROBE_STORE_PROBABILITY:
                return self.submit_probe_store()
            load_p = (
                PROBE_LOAD_AFTER_RESTART_PROBABILITY
                if self.incarnations.recently_restarted(RECENT_RESTART_SECS)
                else PROBE_LOAD_PROBABILITY
            )
            if self.probes and self.rng.random() < load_p:
                return self.submit_probe_lookup()
        roll = self.rng.random()
        if roll < 0.40:
            self.submit_store()
        elif roll < 0.92:
            self.submit_load()
        else:
            self.submit_exists()

    # ------------------------------------------------------------- completion
    def still_expected(self, item: Item) -> bool:
        """Is the item guaranteed readable: stored OK on an owner that was never down since
        and has been back up long enough for its peers to rediscover it."""
        if item.entry is None:
            return False
        owner, generation = item.entry
        if self.generation[owner] != generation:
            return False
        # Hints scope the lookup (docs/remote_load.md): the own disk is consulted without
        # hints or when hinted, a remote owner only if it is hinted.
        hints = item.hints or []
        if not (owner in hints or (owner == self.name and not hints)):
            return False
        if owner == self.name or self.incarnations is None:
            return True
        # Likewise a lookup by a node that was itself just (re)started: it may not have
        # discovered its peers yet.
        _, own_up_since = self.incarnations.get(self.names.index(self.name))
        if not cc.discoverable(own_up_since, item.submitted_ns):
            return False
        # A remote owner that was disturbed (killed, stopped, frozen) is a miss, not an error,
        # while it is down and until peers rediscovered it (cc.DISCOVERY_GRACE_SECS).
        _, up_since = self.incarnations.get(self.names.index(owner))
        return cc.discoverable(up_since, item.submitted_ns)

    def finish(self, op: Op, status: str) -> None:
        results = self.agent.get_results(op.handle)
        self.agent.release(op.handle)
        self.ops.remove(op)
        objects = results["objects"]
        if len(objects) != len(op.items):
            self.fatal(
                "BAD_RESULT",
                f"{op.kind}: {len(objects)} results for {len(op.items)} objects",
            )
        counters = self.counters
        counters["completed"] += 1
        # Context for failure reports: the whole batch, not just the offending object.
        self.history.append(
            f"[{op.t0:.2f}..{time.monotonic():.2f}{' cancelled' if op.cancelled_at else ''}] "
            + f"{op.kind} {op.handle} slots={[i.slot for i in op.items]} "
            + ", ".join(
                f"{i.key.decode()[-7:]}->{i.target or i.hints}:{r['status']}"
                for i, (_, r) in zip(op.items, objects)
            )
        )
        self.batch_context = f"{op.kind} batch status {status}: " + ", ".join(
            f"{i.key.decode()}->{i.target or i.hints}:{r['status']}"
            for i, (_, r) in zip(op.items, objects)
        )
        for item, (identity, result) in zip(op.items, objects):
            if identity != (cc.NAMESPACE, item.key):
                self.fatal(
                    "BAD_RESULT",
                    f"result identity {identity!r} does not match {item.key!r}",
                )
            if item.probe is not None:
                if op.kind == "store":
                    self.finish_probe_store(item, result)
                else:
                    self.finish_probe_lookup(item, result, op.kind)
            elif op.kind == "store":
                self.finish_store(item, result)
            elif op.kind == "load":
                self.finish_load(item, result)
            else:
                self.finish_exists(item, result)
            if item.slot >= 0:
                self.free_slots.append(item.slot)
        self.batch_context = ""

    def check_owner(self, item: Item, result: ObjectResult, what: str) -> None:
        owner = result["owner"]
        if result["status"] == "SUCCESS":
            if owner not in self.names:
                self.fatal(
                    "BAD_OWNER", f"{what} {item.key!r}: owner {owner!r} is not a node"
                )
        elif owner is not None:
            self.fatal(
                "BAD_OWNER",
                f"{what} {item.key!r}: {result['status']} with owner {owner!r}",
            )

    def finish_store(self, item: Item, result: ObjectResult) -> None:
        self.store_inflight.discard(item.key)
        self.check_owner(item, result, "store")
        status = result["status"]
        if status == "SUCCESS":
            self.counters["store_ok"] += 1
            if result["owner"] != item.target:
                self.fatal(
                    "BAD_OWNER",
                    f"store {item.key!r} hinted {item.target} landed on {result['owner']}",
                )
            assert item.entry is not None
            if item.key not in self.stored_index:
                self.stored_keys.append(item.key)
            self.stored_index[item.key] = item.entry
            if item.target == self.name:
                self.counters["local_store_ok"] += 1
        else:
            self.counters["store_err"] += 1
            if item.target == self.name:
                # Another writer of the same identity (a peer's store served here) makes local
                # G3 answer BUSY -> ERROR (docs/store.md); judged by rate at the end.
                self.counters["local_store_err"] += 1
            if status != "ERROR":
                self.fatal(
                    "STORE_FAILED", f"store of {item.key!r} to {item.target}: {result}"
                )

    def finish_load(self, item: Item, result: ObjectResult) -> None:
        self.check_owner(item, result, "load")
        status = result["status"]
        counters = self.counters
        expected = self.still_expected(item)
        if item.wrong_len:
            if status == "SUCCESS":
                self.fatal(
                    "TRUNCATED_READ",
                    f"load of {item.key!r} with length {item.size} instead of "
                    f"{cc.value_size(item.key)} succeeded",
                )
            counters["wrong_len_rejected"] += 1
            return
        if status == "SUCCESS":
            offset = item.slot * SLOT
            got = bytes(self.pool[offset : offset + item.size])
            want = cc.value_bytes(item.key)
            if got != want:
                foreign = got[:17].decode("ascii", "replace")
                related = [
                    h
                    for h in self.history
                    if foreign[-7:] in h
                    or f"slots=[{item.slot}" in h
                    or f" {item.slot}," in h
                    or f", {item.slot}]" in h
                ][-12:]
                self.fatal(
                    "CORRUPT",
                    cc.describe_mismatch(item.key, got, want)
                    + f" now={time.monotonic():.2f} slot={item.slot} related batches: {related}",
                )
            counters["load_hit"] += 1
            counters["verified_bytes"] += item.size
        elif status == "NOT_FOUND":
            counters["load_miss"] += 1
        else:
            counters["load_err"] += 1
        if expected:
            if status == "SUCCESS":
                counters["strict_ok"] += 1
            elif status == "NOT_FOUND":
                owner = item.entry[0] if item.entry else "?"
                self.fatal(
                    "DATA_LOST",
                    f"{item.key!r} was stored on {owner} (never down since) but "
                    f"load with hints {item.hints} found nothing; generations {self.generation}",
                )
            else:
                counters["strict_err"] += 1
                if counters["strict_err"] <= 30:
                    print(
                        f"strict load error: {self.batch_context} entry={item.entry} "
                        f"hints={item.hints} t={time.monotonic():.2f}",
                        file=sys.stderr,
                        flush=True,
                    )
            self.judge_quiet(item, status)
        elif item.entry is not None:
            counters["soft_hit" if status == "SUCCESS" else "soft_miss"] += 1

    def judge_quiet(self, item: Item, status: str) -> None:
        """A load from a healthy owner submitted after the cluster was undisturbed for the quiet
        period (cc.QuietWindow) must succeed: whatever the chaos before left behind has to be
        gone by now. A cancelled load was cancelled by the test, not by a failure."""
        if (
            self.quiet is None
            or status == "CANCELLED"
            or not self.quiet.judged(item.quiet, item.submitted_ns, time.monotonic_ns())
        ):
            return
        if status == "SUCCESS":
            self.counters["quiet_ok"] += 1
            return
        epoch, since, _ = self.quiet.get()
        self.fatal(
            "QUIET_ERROR",
            f"load of {item.key!r} from {item.entry} (hints {item.hints}) answered {status} "
            f"{(item.submitted_ns - since) / 1e9:.1f} s after the quiet window {epoch} began "
            f"(the cluster was undisturbed for the quiet period before); "
            f"generations {self.generation}",
        )

    def finish_exists(self, item: Item, result: ObjectResult) -> None:
        self.check_owner(item, result, "exists")
        status = result["status"]
        if status == "SUCCESS":
            self.counters["exists_ok"] += 1
        elif status == "NOT_FOUND":
            self.counters["exists_miss"] += 1
            if self.still_expected(item):
                self.fatal(
                    "DATA_LOST",
                    f"exists({item.key!r}) NOT_FOUND although stored on {item.entry}",
                )
        else:
            self.counters["exists_err"] += 1

    # ------------------------------------------------------------------ main
    def check_deadlines(self, now: float) -> None:
        for op in self.ops:
            age = now - op.t0 - (self.forgiven - op.forgiven0)
            if op.cancelled_at is None:
                if age > OP_DEADLINE_SECS:
                    for item in op.items:
                        item.quiet = 0  # cancelled by the worker: not judged
                    self.agent.cancel(op.handle)
                    op.cancelled_at = now
                    op.forgiven0 = self.forgiven
                    op.t0 = now
            elif age > DRAIN_DEADLINE_SECS:
                self.fatal(
                    "DEADLOCK",
                    f"{op.kind} batch of {len(op.items)} not terminal "
                    f"{age:.1f} s after cancel (keys {[i.key for i in op.items]})",
                )

    def run(self) -> None:
        while not (self.stopping and not self.ops):
            now = time.monotonic()
            self.last_loop = now
            progressed = False
            for op in list(self.ops):
                status = self.agent.poll(op.handle)
                if status != "IN_PROG":
                    self.finish(op, status)
                    progressed = True
            self.check_deadlines(now)
            if not self.stopping:
                while self.probe_followups and len(self.free_slots) >= 1:
                    self.submit_probe_next(self.probe_followups.pop())
                    progressed = True
                while (
                    len(self.ops) < self.args.outstanding
                    and len(self.free_slots) >= OBJECTS_PER_BATCH
                ):
                    self.submit_random()
                    progressed = True
            if not progressed:
                time.sleep(0.0005)
        self.shutdown()

    def shutdown(self) -> None:
        stats = self.agent.stats()
        if stats["retained_handles"] != 0 or stats["in_progress_batches"] != 0:
            self.fatal("LEAK", f"handles remain after draining: {stats}")
        try:
            self.agent.close("CLEAN")
        except RuntimeError as error:
            # The close could not drain or retire everything (a peer died while a transfer to it
            # was in flight); the Agent keeps the affected buffers valid until the process
            # ends. The disk is not known to be closed: no key files. The orchestrator
            # judges whether a disturbance explains it.
            emit(
                {
                    "ev": "exit",
                    "node": self.name,
                    "clean": False,
                    "close_error": str(error),
                    "stats": stats,
                }
            )
            os._exit(0)
        self.write_keys(self.keys_file, self.local_keys)
        self.write_keys(self.floor_file, self.local_keys)
        emit(
            {
                "ev": "exit",
                "node": self.name,
                "clean": True,
                "local_keys": len(self.local_keys),
                "removed_events": self.removed_events,
                "stats": stats,
            }
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--disk", required=True)
    parser.add_argument("--disk-bytes", type=int, default=1 << 30)
    parser.add_argument("--provider", choices=["etcd", "tcpstore"], default="etcd")
    parser.add_argument("--etcd", help="etcd URL (--provider etcd)")
    parser.add_argument("--tcpstore-port", type=int, help="TCPStore port on 127.0.0.1")
    parser.add_argument("--namespace", help="TCPStore job namespace")
    parser.add_argument("--gen-file", required=True)
    parser.add_argument("--seed", default="0")
    parser.add_argument("--incarnation", type=int, default=0)
    parser.add_argument("--keys", type=int, required=True)
    parser.add_argument("--outstanding", type=int, default=6)
    parser.add_argument("--stall-secs", type=float, default=20.0)
    parser.add_argument(
        "--direct-receive",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Agent direct_receive (loads straight into caller memory); see docs/chaos_test.md",
    )
    parser.add_argument(
        "--dead-owner-probes",
        action="store_true",
        help="look up keys of restarted nodes (needs --incarnations-file)",
    )
    parser.add_argument(
        "--incarnations-file", help="cc.Incarnations file of the orchestrator"
    )
    parser.add_argument(
        "--quiet-file", help="cc.QuietWindow file of the orchestrator (QUIET_ERROR)"
    )
    args = parser.parse_args()
    if args.provider == "etcd" and not args.etcd:
        parser.error("--provider etcd needs --etcd")
    if args.provider == "tcpstore" and not (args.tcpstore_port and args.namespace):
        parser.error("--provider tcpstore needs --tcpstore-port and --namespace")
    worker = Worker(args)
    try:
        worker.start()
        worker.run()
    except SystemExit:
        raise
    except BaseException:
        emit(
            {
                "ev": "fatal",
                "node": args.name,
                "kind": "EXCEPTION",
                "detail": traceback.format_exc(),
            }
        )
        os._exit(3)
    return 0


if __name__ == "__main__":
    sys.exit(main())
