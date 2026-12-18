# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared definitions of the chaos test: key space and the stable key -> value mapping.

Every process derives a key's size and bytes from the key alone (plus the fixed
VALUE_SEED), so all processes agree on the content of every key without talking
to each other, and any reader can verify any value it loads.
"""

from __future__ import annotations

import hashlib
import mmap
import random
import re
import struct
import time
from collections.abc import Mapping

NAMESPACE = "chaos"
VALUE_SEED = "nixl_ssd_pooling-chaos-v1"
BLOCK = 4096
# Direct I/O needs sizes that are multiples of the disk's unit_bytes (= BLOCK).
# Sizes are 4 KiB .. 32 KiB in 4 KiB steps.
MIN_SIZE = BLOCK
MAX_SIZE = 8 * BLOCK
HEADER_BYTES = 32

# Disk geometry (docs/g3_disk_format.md): a 4096-byte header, a 576-byte record
# per data unit, then the units. With one 4 KiB unit per block a 1 GiB disk holds
# ~230k units, i.e. at least 28k worst-case (32 KiB) values. The key space is
# kept below that, so that a node on which *every* key ends up stored never has
# to refuse a store for lack of space.
UNIT_BYTES = BLOCK
RECORD_BYTES = 576


def disk_unit_capacity(disk_bytes: int) -> int:
    """Number of allocation units a disk of disk_bytes holds (docs/g3_disk_format.md)."""
    units = disk_bytes // (UNIT_BYTES + RECORD_BYTES)
    while units > 0:
        records = (units * RECORD_BYTES + BLOCK - 1) // BLOCK * BLOCK
        data_offset = (BLOCK + records + UNIT_BYTES - 1) // UNIT_BYTES * UNIT_BYTES
        if data_offset + units * UNIT_BYTES <= disk_bytes:
            return units
        units -= 1
    return 0


def max_keys(disk_bytes: int) -> int:
    """Largest key space guaranteed to fit on one disk even when all values are 32 KiB."""
    return disk_unit_capacity(disk_bytes) // (MAX_SIZE // UNIT_BYTES)


_PROBE_KEY = re.compile(rb"cd-\d+-\d+-\d+")


def valid_key(key: bytes, keys: int) -> bool:
    """Is `key` one of the `keys` keys of the key space (key_bytes(0..keys-1)) or a probe key of
    the dead-owner scenario (`cd-<node>-<incarnation>-<n>`)?"""
    prefix = b"chaos-key-"
    digits = key[len(prefix) :]
    if key.startswith(prefix):
        return len(digits) == 7 and digits.isdigit() and int(digits) < keys
    return _PROBE_KEY.fullmatch(key) is not None


def check_recovery(
    mode: str,
    replayed: set[bytes],
    got: set[bytes],
    expected: set[bytes],
    floor: set[bytes],
    keys: int,
) -> str | None:
    """Judge the keys a restarted node recovered; None if they are acceptable.

    `replayed` are the keys reported before the Agent accepted operations, `got` all keys
    reported when the check runs (peers may already have stored more). Disk images are
    compared by how the previous incarnation ended:

    - "fresh": the disk was deleted; nothing may be recovered (`expected` is empty).
    - "clean": the previous incarnation closed CLEAN; it recovers exactly `expected`
      (`replayed <= expected <= got`).
    - "unclean": it was killed (or its close failed). The disk recovers the last committed
      snapshot, which the node cannot predict: some set of keys it ever held. Every
      snapshot holds at least the keys of the earlier one when nothing was removed, so
      `floor` (the keys of the last clean close or of the last recovery) must still be
      there, and nothing outside the key space may appear. Whether a recovered key holds
      its value is checked by the loads.
    """
    if mode == "unclean":
        missing = sorted(floor - got)[:5]
        foreign = sorted(k for k in replayed if not valid_key(k, keys))[:5]
        if missing or foreign:
            return (
                f"restart after an unclean exit: {len(floor)} keys were recovered "
                f"before, got {len(got)}; missing {missing} outside the key space "
                f"{foreign}"
            )
        return None
    if not replayed <= expected <= got:
        missing = sorted(expected - got)[:5]
        extra = sorted(replayed - expected)[:5]
        return (
            f"expected {len(expected)} replayed keys, got {len(got)}; "
            f"missing {missing} unexpected {extra}"
        )
    return None


def node_name(index: int) -> str:
    return f"chaos-{index:02d}"


def key_bytes(key_id: int) -> bytes:
    return f"chaos-key-{key_id:07d}".encode("ascii")


def value_size(key: bytes) -> int:
    digest = hashlib.blake2b(key, digest_size=4, person=b"size").digest()
    return MIN_SIZE + BLOCK * (int.from_bytes(digest, "little") % (MAX_SIZE // BLOCK))


def value_bytes(key: bytes) -> bytes:
    """The one valid value of key: a self-describing header plus seeded random bytes."""
    size = value_size(key)
    header = f"{key.decode()}:{size}:".encode().ljust(HEADER_BYTES, b"\0")
    body = random.Random(f"{VALUE_SEED}/{key.decode()}").randbytes(size - HEADER_BYTES)
    return header + body


def describe_mismatch(key: bytes, got: bytes, want: bytes) -> str:
    """Human readable first difference between a loaded and the expected value."""
    index = next(
        (i for i, (a, b) in enumerate(zip(got, want)) if a != b),
        min(len(got), len(want)),
    )
    bad = sum(1 for a, b in zip(got, want) if a != b)
    return (
        f"key={key.decode()} size={len(want)} first_diff_at={index} differing_bytes={bad} "
        f"got_header={got[:HEADER_BYTES]!r} want_header={want[:HEADER_BYTES]!r}"
    )


# After a node is (re)started, thawed or otherwise disturbed, its peers need a while to see it
# again: ETCD heartbeat/member records and peer discovery are polled, and a lookup that meets
# no live owner answers NOT_FOUND (a dead or unknown owner is a miss, not an error). Lookups
# submitted less than this long after the owner became ready may therefore miss keys the
# owner still holds. Chosen well above the discovery period (a few seconds).
DISCOVERY_GRACE_SECS = 8.0


def discoverable(
    up_since_ns: int, submitted_ns: int, grace: float | None = None
) -> bool:
    """May a lookup submitted at `submitted_ns` be required to find a key of a node that
    became ready at `up_since_ns` (0 = not ready: down, frozen, starting)? The caller has
    already checked that the node was not disturbed between the store and the lookup.
    This is the relaxed DATA_LOST rule: a miss is a failure only for an owner that has been
    undisturbed and up for the grace period."""
    seconds = DISCOVERY_GRACE_SECS if grace is None else grace
    return bool(up_since_ns) and up_since_ns + seconds * 1e9 <= submitted_ns


class Incarnations:
    """Which nodes lost their data and when they are back (shared memory, 16 bytes per node).

    Per node: `lost`, a counter the orchestrator bumps whenever the node's data is gone for
    good (restart on an empty disk; after SIGKILL a restart on the previous image recovers
    the last committed snapshot, so the data may survive),
    and `up_since`, the time.monotonic() nanoseconds at which the current incarnation became
    ready (0 while it is not). A key stored when `lost` had a value is gone once `lost` is
    larger, but its ETCD records (keyloc, diskid-lookup, member) stay behind and now belong
    to a retired or replaced incarnation.
    """

    SLOT = 16

    def __init__(self, path: str, count: int, writable: bool) -> None:
        self.count = count
        self.file = open(path, "r+b" if writable else "rb")
        self.memory = mmap.mmap(
            self.file.fileno(),
            self.SLOT * count,
            prot=mmap.PROT_READ | (mmap.PROT_WRITE if writable else 0),
        )

    @staticmethod
    def create(path: str, count: int) -> None:
        with open(path, "wb") as handle:
            handle.write(bytes(Incarnations.SLOT * count))

    def get(self, index: int) -> tuple[int, int]:
        """(lost, up_since)."""
        lost, up_since = struct.unpack_from("<QQ", self.memory, self.SLOT * index)
        return int(lost), int(up_since)

    def lose(self, index: int) -> None:
        """The node's data is gone (and the node is not ready)."""
        lost, _ = self.get(index)
        struct.pack_into("<QQ", self.memory, self.SLOT * index, lost + 1, 0)

    def leave(self, index: int) -> None:
        """The node is not ready (starting, stopping)."""
        lost, _ = self.get(index)
        struct.pack_into("<QQ", self.memory, self.SLOT * index, lost, 0)

    def ready(self, index: int) -> None:
        lost, _ = self.get(index)
        struct.pack_into(
            "<QQ", self.memory, self.SLOT * index, lost, time.monotonic_ns()
        )

    def settled(
        self, index: int, lost_at_store: int, seconds: float
    ) -> tuple[int, int] | None:
        """(lost, up_since) if the node lost the data stored at `lost_at_store` and its
        replacement has been ready for `seconds`; None otherwise."""
        lost, up_since = self.get(index)
        if (
            lost > lost_at_store
            and up_since
            and time.monotonic_ns() - up_since >= seconds * 1e9
        ):
            return lost, up_since
        return None

    def recently_restarted(self, seconds: float) -> bool:
        now = time.monotonic_ns()
        for index in range(self.count):
            lost, up_since = self.get(index)
            if lost > 1 and up_since and now - up_since < seconds * 1e9:
                return True
        return False

    def close(self) -> None:
        self.memory.close()
        self.file.close()


_SECONDS = re.compile(r"([0-9]*\.?[0-9]+)\s*(us|ms|s|m)?")
_UNITS = {"us": 1e-6, "ms": 1e-3, "s": 1.0, "m": 60.0, None: 1.0}


def parse_seconds(text: str) -> float | None:
    """A UCX time value (`1s`, `250ms`, `1000000.00us`, bare seconds); None if it is not one."""
    match = _SECONDS.fullmatch(text.strip())
    return float(match.group(1)) * _UNITS[match.group(2)] if match else None


def ucx_failure_secs(env: Mapping[str, str]) -> float:
    """How long UCX takes to fail a transfer to a dead peer over RDMA: the retries of the
    reliable connection, (`*_RETRY_COUNT` + 1) times `*_TIMEOUT` (UCX rounds the InfiniBand
    timeout up, so a tenth more). 0 over TCP; an unset UCX_TLS may use RDMA."""
    tls = env.get("UCX_TLS", "")
    longest = 0.0
    for prefix, name in (("RC_MLX5", "rc"), ("DC_MLX5", "dc")):
        if tls and name not in tls:
            continue
        timeout = parse_seconds(env.get(f"UCX_{prefix}_TIMEOUT", "")) or 1.0
        retries = env.get(f"UCX_{prefix}_RETRY_COUNT", "7")
        retries = retries if retries.isdigit() else "7"
        longest = max(longest, (int(retries) + 1) * timeout * 1.1)
    return longest


# Margin on top of the discovery grace and UCX's failure time for restarted peers.
QUIET_MARGIN_SECS = 2.0
# After a quiet window closed, loads submitted in it finish within this long (the load timeout
# is 3 s); the chaos resumes only then, and later completions are not judged.
QUIET_DRAIN_SECS = 6.0


def default_quiet_secs(env: Mapping[str, str]) -> float:
    """How long the cluster must have been undisturbed before every load from a healthy owner
    has to succeed: the peers rediscover a restarted node (DISCOVERY_GRACE_SECS) and UCX has
    dropped its connections to the dead incarnations (ucx_failure_secs)."""
    return DISCOVERY_GRACE_SECS + ucx_failure_secs(env) + QUIET_MARGIN_SECS


class QuietWindow:
    """A time window without disturbance, shared by the orchestrator and the workers (24 bytes).

    The orchestrator `open`s a window with the time (time.monotonic_ns) from which loads count,
    which lies one quiet period after the last disturbance, and `close`s it when it stops
    judging. A worker `stamp`s a load at its submission and asks `judged` when the load
    finished: it counts if it was submitted inside one and the same window. The window is not
    closed before the loads submitted last had their time to finish, so no disturbance
    can fall in between.
    """

    SIZE = 24

    def __init__(self, path: str, writable: bool) -> None:
        self.file = open(path, "r+b" if writable else "rb")
        self.memory = mmap.mmap(
            self.file.fileno(),
            self.SIZE,
            prot=mmap.PROT_READ | (mmap.PROT_WRITE if writable else 0),
        )

    @staticmethod
    def create(path: str) -> None:
        with open(path, "wb") as handle:
            handle.write(bytes(QuietWindow.SIZE))

    def get(self) -> tuple[int, int, int]:
        """(epoch, since_ns, until_ns); since 0: no window, until 0: not closed yet."""
        epoch, since, until = struct.unpack_from("<QQQ", self.memory, 0)
        return int(epoch), int(since), int(until)

    def open(self, since_ns: int) -> None:
        epoch, _, _ = self.get()
        struct.pack_into("<QQQ", self.memory, 0, epoch + 1, since_ns, 0)

    def close(self, until_ns: int) -> None:
        epoch, since, _ = self.get()
        struct.pack_into("<QQQ", self.memory, 0, epoch, since, until_ns)

    def stamp(self, submitted_ns: int) -> int:
        """The epoch of the window a load submitted at `submitted_ns` falls in, else 0."""
        epoch, since, until = self.get()
        inside = (
            since != 0
            and submitted_ns >= since
            and (until == 0 or submitted_ns < until)
        )
        return epoch if inside else 0

    def judged(self, stamp: int, submitted_ns: int, finished_ns: int) -> bool:
        """Does a load with this `stamp` count, now that it finished at `finished_ns`? Not when
        it finished after the window closed and had its drain time: the chaos is back then.
        """
        epoch, since, until = self.get()
        return bool(
            stamp
            and stamp == epoch
            and since != 0
            and submitted_ns >= since
            and (until == 0 or submitted_ns < until)
            and (until == 0 or finished_ns <= until + int(QUIET_DRAIN_SECS * 1e9))
        )

    def close_file(self) -> None:
        self.memory.close()
        self.file.close()
