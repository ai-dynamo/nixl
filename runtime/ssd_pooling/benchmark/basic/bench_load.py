#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load-bandwidth benchmark for NIXL SSD Pooling (public Python API only).

Modes
  serve   store --num-objects objects on the local disks, then stay alive serving peers.
  local   store (unless already present) and load the Agent's own keys from its disks.
  remote  diskless requester: load the keys owned by --peer-url's Agent (needs `serve`/`mixed` there).
  mixed   store own keys, then load a mix of own keys (local disks) and the peer's keys (remote);
          --mixed-style batch: every batch holds --remote-ratio remote objects;
          --mixed-style streams: one all-local and one all-remote stream run concurrently
          (each with --inflight batches). Run `mixed` on both hosts to get symmetric traffic.

Hosts find each other over a tiny HTTP control channel (--http-port): GET /info returns the
Agent endpoint including UCX transfer metadata, POST /peer registers a requester at the
owner, POST /fadvise drops the owner's page cache for its block files.

The last stdout line is one JSON object with the results; everything else goes to stderr.
Environment knobs (UCX_*, NIXL_*) are inherited, or set with repeated --env KEY=VAL.

Examples (two hosts A and B; see benchmark/basic/README.md)
  A$ bench_load.py serve  --num-objects 256 --object-size 8MiB
  A$ bench_load.py local  --num-objects 256 --object-size 8MiB --duration 20
  B$ bench_load.py remote --peer-url http://A:18080 --inflight 8 --duration 20 --owner-fadvise
  A$ bench_load.py mixed  --peer-url http://B:18080 --remote-ratio 0.5 --duration 20  # and B$ likewise

Notes
  O_DIRECT: disks are opened with O_DIRECT by default (--no-direct-io for buffered I/O), so
    local numbers measure the devices; buffered runs may be served from the page cache and
    the JSON then reports mincore residency (page_cache_*).
  fadvise: the local block files' page cache is dropped (posix_fadvise DONTNEED) before
    measuring unless --no-fadvise; --owner-fadvise also asks the peer to do so (POST /fadvise).
  Staging knobs (--staging-slots, --staging-slot-bytes) are set on the *owner* Agent: they
    bound its concurrent disk->NIC staging and the largest object it can serve.
  UCX: pick transports/devices with --env, e.g. --env UCX_TLS=rc_x,sm
    --env UCX_NET_DEVICES=mlx5_0:1 (UCX_LOG_FILE defaults to stderr).
  ARP flux: if several RoCE ports of a host share one subnet, Linux answers ARP on any port
    and traffic can pile onto one NIC. Use static neighbour entries (`ip neigh replace`) or
    arp_ignore/arp_announce sysctls to pin each peer address to its port.
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import importlib
import json
import mmap
import os
import random
import signal
import socket
import sys
import threading
import time
import urllib.parse
import urllib.request
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

BLOCK = 4096
SENTINEL = 0xA5
GB = 1e9
DEFAULT_DISKS = ",".join(f"/mnt/nvme{i}/nixl.ssd_pooling.blk" for i in (0, 1, 2))


def log(*args: Any) -> None:
    print(time.strftime("%H:%M:%S"), *args, file=sys.stderr, flush=True)


def parse_config_value(text: str) -> Any:
    """Agent config value from the command line: bool, int, float, else str."""
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    for conv in (int, float):
        try:
            return conv(text)
        except ValueError:
            pass
    return text


def parse_config_items(items: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--config expects KEY=VALUE, got {item!r}")
        out[key] = parse_config_value(value)
    return out


def parse_size(text: str) -> int:
    units = {"k": 1 << 10, "m": 1 << 20, "g": 1 << 30, "t": 1 << 40}
    t = text.strip().lower().replace("ib", "").replace("b", "")
    if t and t[-1] in units:
        return int(float(t[:-1]) * units[t[-1]])
    return int(t)


def align_up(value: int, align: int = BLOCK) -> int:
    return (value + align - 1) // align * align


# ---------------------------------------------------------------------------------------
# page cache helpers
# ---------------------------------------------------------------------------------------
_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_long,
]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]


def resident_bytes(path: str, limit: int) -> int:
    """Bytes of the first `limit` bytes of the file that are in the page cache (mincore)."""
    fd = os.open(path, os.O_RDONLY)
    try:
        length = min(os.fstat(fd).st_size, limit)
        length = align_up(length)
        if length == 0:
            return 0
        addr = _libc.mmap(None, length, 1, 1, fd, 0)  # PROT_READ, MAP_SHARED
        if addr in (None, ctypes.c_void_p(-1).value):
            return -1
        try:
            pages = length // BLOCK
            vec = ctypes.create_string_buffer(pages)
            if _libc.mincore(addr, length, vec) != 0:
                return -1
            raw = vec.raw
            return (len(raw) - raw.count(b"\x00")) * BLOCK
        finally:
            _libc.munmap(addr, length)
    finally:
        os.close(fd)


def drop_page_cache(paths: list[str], limit: int, do_drop: bool) -> dict[str, Any]:
    """posix_fadvise(DONTNEED) the block files; report resident bytes before/after."""
    report: dict[str, Any] = {"dropped": do_drop, "files": {}}
    for path in paths:
        if not os.path.exists(path):
            continue
        before = resident_bytes(path, limit)
        if do_drop:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.fsync(fd)  # DONTNEED does not drop dirty pages
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        after = resident_bytes(path, limit) if do_drop else before
        report["files"][path] = {"resident_before": before, "resident_after": after}
    report["resident_after_total"] = sum(
        f["resident_after"] for f in report["files"].values()
    )
    return report


# ---------------------------------------------------------------------------------------
# deterministic object content
# ---------------------------------------------------------------------------------------
class Content:
    """Object bytes are a slice of a seeded random base plus a 32-byte per-key header."""

    def __init__(self, seed: int, object_size: int) -> None:
        self.seed = seed
        self.size = object_size
        self.span_blocks = max(1, (8 << 20) // BLOCK)
        self.base = bytearray(random.Random(seed).randbytes(object_size + (8 << 20)))
        self.anchor = ctypes.c_char.from_buffer(self.base)
        self.base_address = ctypes.addressof(self.anchor)

    def _off(self, owner: str, idx: int) -> int:
        return ((idx * 7 + zlib.crc32(owner.encode())) % self.span_blocks) * BLOCK

    def header(self, owner: str, idx: int) -> bytes:
        return (
            b"NXSSDPOOL1"
            + idx.to_bytes(8, "little")
            + zlib.crc32(owner.encode()).to_bytes(8, "little")
            + bytes(8)
        )[:32]

    def fill(self, address: int, owner: str, idx: int) -> None:
        off = self._off(owner, idx)
        ctypes.memmove(address, self.base_address + off, self.size)
        ctypes.memmove(address, self.header(owner, idx), 32)

    def check(self, view: memoryview, owner: str, idx: int) -> bool:
        off = self._off(owner, idx)
        return bytes(view[:32]) == self.header(owner, idx) and bytes(
            view[32 : self.size]
        ) == bytes(self.base[off + 32 : off + self.size])


# ---------------------------------------------------------------------------------------
# control channel
# ---------------------------------------------------------------------------------------
def http_json(
    url: str, body: dict[str, Any] | None = None, timeout: float = 10.0
) -> dict[str, Any]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    # Control traffic goes straight to the peer, never through an HTTP proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as response:
        result: dict[str, Any] = json.loads(response.read())
        return result


def endpoint_to_json(info: dict[str, Any]) -> dict[str, Any]:
    transfer = info.get("transfer")
    return {
        "name": info["name"],
        "incarnation": info["incarnation"],
        "transfer": (
            None
            if transfer is None
            else {
                "backend": transfer["backend"],
                "metadata_b64": base64.b64encode(transfer["metadata"]).decode(),
            }
        ),
    }


def endpoint_from_json(doc: dict[str, Any]) -> dict[str, Any]:
    endpoint: dict[str, Any] = {}
    if doc.get("transfer"):
        endpoint["transfer"] = {
            "backend": doc["transfer"]["backend"],
            "metadata": base64.b64decode(doc["transfer"]["metadata_b64"]),
        }
    return endpoint


class Context:
    """State shared with the HTTP control thread."""

    def __init__(
        self, args: argparse.Namespace, agent: Any, disk_paths: list[str]
    ) -> None:
        self.args = args
        self.agent = agent
        self.disk_paths = disk_paths
        self.ready = False
        self.armed = False
        self.done = False
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.peers: dict[str, str] = {}  # name -> incarnation
        self.resid_limit = 1 << 40

    def info_doc(self) -> dict[str, Any]:
        doc = endpoint_to_json(self.agent.info())
        a = self.args
        doc.update(
            namespace=a.prefix,
            num_objects=a.num_objects if a.mode != "remote" else 0,
            object_size=a.object_size,
            seed=a.seed,
            ready=self.ready,
            armed=self.armed,
            done=self.done,
        )
        return doc

    def add_peer(self, doc: dict[str, Any]) -> None:
        with self.lock:
            name = doc["name"]
            endpoint: Any = endpoint_from_json(doc)
            if self.peers.get(name) == doc["incarnation"]:
                return
            if name in self.peers:
                self.agent.update_peer(name, endpoint)
            else:
                self.agent.add_peer(name, endpoint)
            self.peers[name] = doc["incarnation"]

    def drop_cache(self) -> dict[str, Any]:
        return drop_page_cache(
            self.disk_paths, self.resid_limit, not self.args.no_fadvise
        )


def make_handler(ctx: Context) -> type:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def _reply(self, doc: Any, code: int = 200) -> None:
            raw = json.dumps(doc).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            try:
                if self.path.startswith("/info"):
                    self._reply(ctx.info_doc())
                elif self.path.startswith("/stats"):
                    self._reply({"stats": ctx.agent.stats()})
                else:
                    self._reply({"error": "unknown"}, 404)
            except Exception as error:  # noqa: BLE001
                self._reply({"error": repr(error)}, 500)

        def do_POST(self) -> None:  # noqa: N802
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                if self.path.startswith("/peer"):
                    ctx.add_peer(body)
                    self._reply({"ok": True})
                elif self.path.startswith("/fadvise"):
                    self._reply(ctx.drop_cache())
                elif self.path.startswith("/stop"):
                    ctx.stop.set()
                    self._reply({"ok": True})
                else:
                    self._reply({"error": "unknown"}, 404)
            except Exception as error:  # noqa: BLE001
                self._reply({"error": repr(error)}, 500)

    return Handler


def is_ipv6(host: str) -> bool:
    try:
        socket.inet_pton(socket.AF_INET6, host.split("%")[0])
    except (OSError, ValueError):
        return False
    return True


def peer_host(peer_url: str) -> str:
    """Host of `http://host:port` or `http://[ipv6]:port` (without brackets)."""
    return urllib.parse.urlsplit(peer_url).hostname or ""


class ControlServer(ThreadingHTTPServer):
    """HTTP control server; address_family follows the bind address (IPv6 is dual-stack)."""

    def __init__(self, host: str, port: int, handler: type) -> None:
        self.address_family = socket.AF_INET6 if is_ipv6(host) else socket.AF_INET
        super().__init__((host, port), handler, bind_and_activate=False)
        if self.address_family == socket.AF_INET6:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        self.server_bind()
        self.server_activate()


def control_wildcard(control_host: str | None, peer_url: str | None) -> str:
    """Wildcard the HTTP server binds: IPv6 (dual-stack) if the control host or peer is."""
    host = control_host or (peer_host(peer_url) if peer_url else "")
    return "::" if is_ipv6(host) else "0.0.0.0"


# ---------------------------------------------------------------------------------------
# streams and batches
# ---------------------------------------------------------------------------------------
class KeySource:
    """Endless shuffled walk over one owner's keys."""

    def __init__(
        self, owner: str, count: int, rng: random.Random, sequential: bool
    ) -> None:
        self.owner, self.count, self.rng, self.sequential = (
            owner,
            count,
            rng,
            sequential,
        )
        self.order: list[int] = []
        self.pos = 0

    def take(self, n: int) -> list[int]:
        chosen: list[int] = []
        seen: set[int] = set()
        while len(chosen) < n:
            if self.pos >= len(self.order):
                self.order = list(range(self.count))
                if not self.sequential:
                    self.rng.shuffle(self.order)
                self.pos = 0
            idx = self.order[self.pos]
            self.pos += 1
            if idx not in seen:
                seen.add(idx)
                chosen.append(idx)
        return chosen


class Stream:
    def __init__(
        self, name: str, remote_fraction: float, inflight: int, batch: int
    ) -> None:
        self.name = name
        self.remote_fraction = remote_fraction
        self.inflight = inflight
        self.batch = batch
        self.latencies: list[float] = []
        self.seen = 0
        self.t_first: float | None = None
        self.objects_ok = 0
        self.objects_bad = 0
        self.batches = 0
        self.owners: dict[str, int] = {}
        self.bad_status: dict[str, int] = {}
        self.bytes_ok = 0
        self.first_done: float | None = None
        self.last_done: float | None = None


class Slot:
    def __init__(self, stream: Stream, base: int) -> None:
        self.stream = stream
        self.base = base
        self.handle: int | None = None
        self.t0 = 0.0
        self.keys: list[tuple[str, int]] = []
        # --scatter: per object, its slot (in strides) within the slot's 2x region.
        self.spos: list[int] | None = None


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def lat_stats_us(values: list[float]) -> dict[str, float]:
    nan = float("nan")
    return {
        "min": min(values, default=nan) * 1e6,
        "p50": percentile(values, 0.50) * 1e6,
        "p90": percentile(values, 0.90) * 1e6,
        "p99": percentile(values, 0.99) * 1e6,
        "p99.9": percentile(values, 0.999) * 1e6,
        "max": max(values, default=nan) * 1e6,
        "mean": (sum(values) / len(values) * 1e6) if values else nan,
        "n": float(len(values)),
    }


# ---------------------------------------------------------------------------------------
# main pieces
# ---------------------------------------------------------------------------------------
def key_bytes(owner: str, idx: int) -> bytes:
    return f"{owner}/{idx:09d}".encode()


def wait_terminal(agent: Any, handle: int, timeout: float) -> str:
    deadline = time.monotonic() + timeout
    while True:
        status = agent.poll(handle)
        if status != "IN_PROG":
            return str(status)
        if time.monotonic() > deadline:
            raise TimeoutError(f"handle {handle} still IN_PROG after {timeout}s")
        time.sleep(0.0002)


def store_objects(
    agent: Any, args: argparse.Namespace, content: Content, base: int, stride: int
) -> float:
    """Store keys 0..num_objects-1 owned by this Agent; returns seconds."""
    t0 = time.perf_counter()
    inflight = args.store_inflight
    batch = args.store_batch
    pending: list[tuple[int, int]] = []  # (handle, slot)
    free = list(range(inflight))
    next_idx = 0
    done = 0
    while done < args.num_objects:
        while free and next_idx < args.num_objects:
            slot = free.pop()
            n = min(batch, args.num_objects - next_idx)
            descs = []
            for j in range(n):
                addr = base + (slot * batch + j) * stride
                content.fill(addr, args.name, next_idx + j)
                descs.append(
                    {
                        "key": key_bytes(args.name, next_idx + j),
                        "namespace": args.prefix,
                        "buffer": (addr, args.object_size, 0),
                        "location_hints": [args.name],
                    }
                )
            pending.append((agent.batch_store(descs), slot))
            next_idx += n
        still = []
        for handle, slot in pending:
            status = agent.poll(handle)
            if status == "IN_PROG":
                still.append((handle, slot))
                continue
            res = agent.get_results(handle)
            bad = [o for o in res["objects"] if o[1]["status"] != "SUCCESS"]
            if status != "SUCCESS" or bad:
                raise RuntimeError(f"store failed: {status} {bad[:3]}")
            done += len(res["objects"])
            agent.release(handle)
            free.append(slot)
        pending = still
        if pending:
            time.sleep(0.0005)
    return time.perf_counter() - t0


def already_stored(agent: Any, args: argparse.Namespace) -> bool:
    idxs = sorted({0, args.num_objects - 1, args.num_objects // 2})
    descs = [
        {
            "key": key_bytes(args.name, i),
            "namespace": args.prefix,
            "location_hints": [args.name],
        }
        for i in idxs
    ]
    h = agent.batch_exists(descs)
    st = wait_terminal(agent, h, 60)
    res = agent.get_results(h)
    agent.release(h)
    return st == "SUCCESS" and all(o[1]["status"] == "SUCCESS" for o in res["objects"])


def build_streams(args: argparse.Namespace) -> list[Stream]:
    if args.mode == "local":
        return [Stream("local", 0.0, args.inflight, args.batch)]
    if args.mode == "remote":
        return [Stream("remote", 1.0, args.inflight, args.batch)]
    if args.mixed_style == "streams":
        return [
            Stream("local", 0.0, args.inflight, args.batch),
            Stream("remote", 1.0, args.inflight, args.batch),
        ]
    return [
        Stream(
            f"mixed{args.remote_ratio:g}", args.remote_ratio, args.inflight, args.batch
        )
    ]


def run_loads(
    agent: Any,
    args: argparse.Namespace,
    streams: list[Stream],
    content: Content,
    base: int,
    stride: int,
    peer: dict[str, Any] | None,
) -> dict[str, Any]:
    rng = random.Random(args.seed + 1)
    local_src = KeySource(args.name, args.num_objects, rng, args.sequential)
    remote_src = None
    peer_content = content
    if peer:
        remote_src = KeySource(peer["name"], peer["num_objects"], rng, args.sequential)
        if peer["seed"] != args.seed or peer["object_size"] != args.object_size:
            peer_content = Content(peer["seed"], peer["object_size"])
    slots: list[Slot] = []
    off = 0
    for stream in streams:
        for _ in range(stream.inflight):
            slots.append(Slot(stream, base + off))
            off += stream.batch * stride * (2 if args.scatter else 1)

    start = time.perf_counter()
    warmup = args.warmup if args.warmup is not None else (1.0 if args.duration else 0.0)
    t_measure = start + warmup
    t_stop = start + warmup + args.duration if args.duration else None
    stop_submit = False
    submitted = {s.name: 0 for s in streams}
    verified = 0
    mismatches = 0
    vrng = random.Random(args.seed + 2)
    scatter_rng = random.Random(args.seed + 3)
    end = start

    def submit(slot: Slot) -> None:
        st = slot.stream
        n_remote = int(round(st.batch * st.remote_fraction)) if remote_src else 0
        n_local = st.batch - n_remote
        keys: list[tuple[str, int]] = []
        descs = []
        pos = 0
        if n_local:
            for idx in local_src.take(n_local):
                keys.append((args.name, idx))
        if n_remote:
            assert peer and remote_src
            for idx in remote_src.take(n_remote):
                keys.append((peer["name"], idx))
        if args.scatter:
            # Shuffled, every second slot: no two objects are adjacent in memory, so a
            # transfer cannot coalesce them into one descriptor.
            slot.spos = [2 * x for x in scatter_rng.sample(range(len(keys)), len(keys))]
        else:
            slot.spos = None
        for owner, idx in keys:
            hint = args.name if owner == args.name else owner
            ns = args.prefix if owner == args.name else peer["namespace"]  # type: ignore[index]
            descs.append(
                {
                    "key": key_bytes(owner, idx),
                    "namespace": ns,
                    "buffer": (
                        slot.base + (slot.spos[pos] if slot.spos else pos) * stride,
                        args.object_size,
                        0,
                    ),
                    "location_hints": [hint],
                }
            )
            pos += 1
        slot.keys = keys
        slot.t0 = time.perf_counter()
        slot.handle = agent.batch_load(descs)
        submitted[st.name] += 1

    def complete(slot: Slot, now: float) -> None:
        nonlocal verified, mismatches
        st = slot.stream
        assert slot.handle is not None
        res = agent.get_results(slot.handle)
        objs = res["objects"]
        ok = 0
        for i, (_, r) in enumerate(objs):
            if r["status"] == "SUCCESS":
                ok += 1
                st.owners[r["owner"] or "?"] = st.owners.get(r["owner"] or "?", 0) + 1
            else:
                st.bad_status[r["status"]] = st.bad_status.get(r["status"], 0) + 1
        if args.verify and ok:
            view = memoryview(
                (
                    ctypes.c_char * (len(objs) * stride * (2 if args.scatter else 1))
                ).from_address(slot.base)
            ).cast("B")
            for i in vrng.sample(range(len(objs)), min(args.verify, len(objs))):
                if objs[i][1]["status"] != "SUCCESS":
                    continue
                owner, idx = slot.keys[i]
                place = slot.spos[i] if slot.spos else i
                c = content if owner == args.name else peer_content
                verified += 1
                if not c.check(
                    view[place * stride : place * stride + args.object_size], owner, idx
                ):
                    mismatches += 1
                    log(f"MISMATCH key {owner}/{idx}")
        agent.release(slot.handle)
        slot.handle = None
        st.seen += 1
        if (
            now >= t_measure
            and (t_stop is None or now <= t_stop)
            and st.seen > args.warmup_iters
        ):
            if st.t_first is None:
                st.t_first = slot.t0
            st.latencies.append(now - slot.t0)
            st.objects_ok += ok
            st.objects_bad += len(objs) - ok
            st.bytes_ok += ok * args.object_size
            st.batches += 1
            if st.first_done is None:
                st.first_done = now
            st.last_done = now

    limit = args.iters + args.warmup_iters if args.iters else 1 << 60
    busy = 0
    while True:
        now = time.perf_counter()
        if t_stop is not None and now >= t_stop:
            stop_submit = True
        for slot in slots:
            if (
                not stop_submit
                and slot.handle is None
                and submitted[slot.stream.name] < limit
            ):
                submit(slot)
        busy = 0
        progressed = False
        for slot in slots:
            if slot.handle is None:
                continue
            busy += 1
            status = agent.poll(slot.handle)
            if status != "IN_PROG":
                now = time.perf_counter()
                complete(slot, now)
                end = now
                progressed = True
            elif time.perf_counter() - slot.t0 > args.batch_timeout:
                raise TimeoutError(
                    f"batch of stream {slot.stream.name} IN_PROG for > {args.batch_timeout}s"
                )
        if (
            stop_submit or all(submitted[s.name] >= limit for s in streams)
        ) and busy == 0:
            break
        if not progressed and args.poll_sleep > 0:
            time.sleep(args.poll_sleep)

    if args.lat_out:
        with open(args.lat_out, "w") as f:
            f.write("stream,index,lat_us\n")
            for s in streams:
                for i, v in enumerate(s.latencies):
                    f.write(f"{s.name},{i},{v * 1e6:.3f}\n")
    out_streams = []
    total_bytes = 0
    for s in streams:
        total_bytes += s.bytes_ok
    # --duration: completions inside [t_measure, t_stop] over that window (steady state);
    # --iters: everything from the first submit to the last completion.
    t_begin = min((s.t_first for s in streams if s.t_first is not None), default=start)
    window = max(1e-9, (t_stop - t_measure) if t_stop is not None else (end - t_begin))
    for s in streams:
        out_streams.append(
            {
                "name": s.name,
                "remote_fraction": s.remote_fraction,
                "batches": s.batches,
                "objects_ok": s.objects_ok,
                "objects_bad": s.objects_bad,
                "bytes": s.bytes_ok,
                "gbps": s.bytes_ok / window / GB,
                "lat_ms": {
                    "p50": percentile(s.latencies, 0.50) * 1e3,
                    "p90": percentile(s.latencies, 0.90) * 1e3,
                    "p99": percentile(s.latencies, 0.99) * 1e3,
                    "max": max(s.latencies, default=float("nan")) * 1e3,
                    "mean": (
                        (sum(s.latencies) / len(s.latencies) * 1e3)
                        if s.latencies
                        else float("nan")
                    ),
                },
                "lat_us": lat_stats_us(s.latencies),
                "served_by": s.owners,
                "bad_status": s.bad_status,
            }
        )
    return {
        "window_s": window,
        "total_bytes": total_bytes,
        "total_gbps": total_bytes / window / GB,
        "streams": out_streams,
        "verified": verified,
        "mismatches": mismatches,
        "wall_s": end - start,
    }


def wait_peer_ready(url: str, key: str, timeout: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: Exception | None = None
    while time.monotonic() < deadline:
        try:
            doc = http_json(url.rstrip("/") + "/info", timeout=5)
            if doc.get(key) and doc.get("transfer"):
                return doc
        except Exception as error:  # noqa: BLE001
            last = error
        time.sleep(0.5)
    raise TimeoutError(f"peer {url} not {key} after {timeout}s ({last})")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("mode", choices=["serve", "local", "remote", "mixed"])
    g = p.add_argument_group("identity / keys")
    g.add_argument(
        "--name",
        default=None,
        help="Agent name (default nxs-<hostname>); part of every key",
    )
    g.add_argument("--prefix", default="bench", help="key namespace [A-Za-z0-9,.:_-]*")
    g.add_argument(
        "--num-objects",
        type=int,
        default=4096,
        help="objects stored per owner (8 MiB each -> 32 GiB)",
    )
    g.add_argument("--object-size", default="8MiB")
    g.add_argument("--seed", type=int, default=1)
    g.add_argument(
        "--sequential",
        action="store_true",
        help="walk keys in storage order instead of shuffled",
    )
    g = p.add_argument_group("load shape")
    g.add_argument(
        "--batch", type=int, default=64, help="objects per batch_load (positive)"
    )
    g.add_argument(
        "--inflight",
        type=int,
        default=8,
        help="concurrent outstanding batches (per stream)",
    )
    g.add_argument(
        "--duration", type=float, default=None, help="measured seconds (after warm-up)"
    )
    g.add_argument(
        "--iters",
        type=int,
        default=None,
        help="batches per stream (alternative to --duration)",
    )
    g.add_argument(
        "--warmup",
        type=float,
        default=None,
        help="seconds ignored (default 1 with --duration)",
    )
    g.add_argument(
        "--remote-ratio",
        type=float,
        default=0.5,
        help="mixed/batch: remote fraction of each batch",
    )
    g.add_argument("--mixed-style", choices=["batch", "streams"], default="batch")
    g.add_argument(
        "--verify", type=int, default=0, help="objects per batch compared byte-for-byte"
    )
    g.add_argument("--batch-timeout", type=float, default=120.0)
    g.add_argument(
        "--poll-sleep",
        type=float,
        default=0.0001,
        help="seconds slept between polls when nothing completed (0 = spin)",
    )
    g.add_argument(
        "--warmup-iters",
        type=int,
        default=0,
        help="--iters: first N batches per stream excluded from the statistics",
    )
    g.add_argument(
        "--lat-out",
        default=None,
        help="write the measured per-batch latencies (us) as CSV: stream,index,lat_us",
    )
    g = p.add_argument_group("storage")
    g.add_argument(
        "--disks",
        default=None,
        help=f"comma list (default {DEFAULT_DISKS}; none for remote)",
    )
    g.add_argument(
        "--disk-size",
        default="200GiB",
        help="capacity per block file (created+fallocated if missing)",
    )
    g.add_argument(
        "--unit-bytes", default="1MiB", help="G3 allocation unit (default agent: 64KiB)"
    )
    g.add_argument("--direct-io", dest="direct_io", action="store_true", default=True)
    g.add_argument(
        "--no-direct-io",
        dest="direct_io",
        action="store_false",
        help="buffered I/O: page cache!",
    )
    g.add_argument("--store", choices=["auto", "yes", "no"], default="auto")
    g.add_argument("--store-batch", type=int, default=64)
    g.add_argument("--store-inflight", type=int, default=4)
    g.add_argument(
        "--no-fadvise",
        action="store_true",
        help="do not drop the page cache of the block files",
    )
    g.add_argument("--close-mode", choices=["CLEAN", "DISCARD"], default="CLEAN")
    g = p.add_argument_group("agent knobs")
    g.add_argument("--staging-slots", type=int, default=None)
    g.add_argument("--staging-slot-bytes", default=None)
    g.add_argument(
        "--io-backend",
        choices=["aio", "uring"],
        default=None,
        help="disk I/O backend of the Agent (default: the Agent's, aio)",
    )
    g.add_argument("--no-direct-receive", action="store_true")
    g.add_argument("--load-timeout-ms", type=int, default=None)
    g.add_argument(
        "--max-inflight", type=int, default=None, help="agent handle capacity"
    )
    g.add_argument(
        "--config",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="set any agent config key (repeatable; value parsed as int/float/bool/"
        "str), e.g. --config net_poll_interval_us=0; overrides the options above",
    )
    g.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="set env var (e.g. UCX_TLS=rc_x) before the Agent starts",
    )
    g.add_argument(
        "--cpu-node", type=int, default=None, help="pin to the CPUs of this NUMA node"
    )
    g.add_argument("--cpus", default=None, help="explicit CPU list, e.g. 0-31")
    g.add_argument(
        "--scatter",
        action="store_true",
        help="place each batch's objects at shuffled, non-adjacent slots (no coalescing)",
    )
    g.add_argument(
        "--hugepages",
        action="store_true",
        help="back the registered caller region with transparent huge pages",
    )
    g = p.add_argument_group("network / control")
    g.add_argument(
        "--control-host",
        default=None,
        help="own control address; its family (IPv4 or IPv6, default: the family of "
        "--peer-url) selects the wildcard the HTTP server binds",
    )
    g.add_argument("--http-port", type=int, default=18080)
    g.add_argument(
        "--peer-url",
        default=None,
        help="http://host:http-port of the other benchmark process "
        "(IPv6: http://[addr]:port)",
    )
    g.add_argument("--peer-timeout", type=float, default=600.0)
    g.add_argument(
        "--serve-seconds",
        type=float,
        default=None,
        help="serve mode: exit after N seconds",
    )
    g.add_argument("--json-out", default=None)
    g.add_argument(
        "--owner-fadvise",
        action="store_true",
        help="remote: ask the owner to drop its page cache first",
    )
    args = p.parse_args()
    if args.name is None:
        args.name = "nxs-" + socket.gethostname()
    args.object_size = parse_size(args.object_size)
    args.disk_size = parse_size(args.disk_size)
    args.unit_bytes = parse_size(args.unit_bytes)
    if args.staging_slot_bytes is not None:
        args.staging_slot_bytes = parse_size(args.staging_slot_bytes)
    if args.mode in ("remote", "mixed") and not args.peer_url:
        p.error(f"{args.mode} needs --peer-url")
    if args.mode in ("local", "remote", "mixed") and not (args.duration or args.iters):
        args.duration = 10.0
    if args.batch < 1:
        p.error("--batch must be positive")
    return args


def main() -> int:
    args = parse_args()
    for item in args.env:
        k, _, v = item.partition("=")
        os.environ[k] = v
    # UCX logs to stdout by default; keep stdout for the final JSON line.
    os.environ.setdefault("UCX_LOG_FILE", "stderr")
    if args.cpu_node is not None:
        with open(f"/sys/devices/system/node/node{args.cpu_node}/cpulist") as f:
            args.cpus = f.read().strip()
    if args.cpus:
        cpus: set[int] = set()
        for part in args.cpus.split(","):
            lo, _, hi = part.partition("-")
            cpus.update(range(int(lo), int(hi or lo) + 1))
        os.sched_setaffinity(0, cpus)

    # Imported late: UCX/NIXL read their environment when the module loads.
    nixl_ssd_pooling: Any = importlib.import_module("nixl.ssd_pooling")

    stride = align_up(args.object_size)
    has_disks = args.mode != "remote" or args.disks is not None
    disk_paths = (
        [d for d in (args.disks or DEFAULT_DISKS).split(",") if d] if has_disks else []
    )
    if args.mode == "remote" and args.disks is None:
        disk_paths = []

    config: dict[str, Any] = {
        "name": args.name,
        "direct_io": args.direct_io,
        "load_timeout_ms": args.load_timeout_ms if args.load_timeout_ms else 120000,
        "store_timeout_ms": 600000,
    }
    for key, value in (
        ("staging_slots", args.staging_slots),
        ("staging_slot_bytes", args.staging_slot_bytes),
        ("max_inflight", args.max_inflight),
    ):
        if value is not None:
            config[key] = value
    if args.io_backend:
        config["io_backend"] = args.io_backend
    if args.no_direct_receive:
        config["direct_receive"] = False
    extra_config = parse_config_items(args.config)
    if "disks" in extra_config:
        raise SystemExit("--config cannot set disks (use --disks)")
    config.update(extra_config)
    config["disks"] = [
        {
            "path": p,
            "create": True,
            "capacity_bytes": args.disk_size,
            "unit_bytes": args.unit_bytes,
        }
        for p in disk_paths
    ]
    slot_bytes = args.staging_slot_bytes or 33554432
    if args.object_size > slot_bytes:
        raise SystemExit("--object-size exceeds --staging-slot-bytes (default 32MiB)")

    streams = build_streams(args)
    load_slots = (
        sum(s.inflight * s.batch for s in streams) if args.mode != "serve" else 0
    )
    store_slots = (
        args.store_inflight * args.store_batch
        if disk_paths and args.mode != "remote"
        else 0
    )
    region_bytes = max(load_slots * (2 if args.scatter else 1), store_slots, 1) * stride
    huge = 2 << 20
    flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
    if args.hugepages:
        # 2 MiB aligned + MADV_HUGEPAGE before the first touch (no MAP_POPULATE, it would
        # fault 4K pages first).
        region = mmap.mmap(-1, region_bytes + huge, flags=flags)
        anchor = ctypes.c_char.from_buffer(region)
        raw = ctypes.addressof(anchor)
        skip = (-raw) % huge
        region.madvise(mmap.MADV_HUGEPAGE, skip, region_bytes)
        base = raw + skip
    else:
        region = mmap.mmap(
            -1, region_bytes, flags=flags | getattr(mmap, "MAP_POPULATE", 0)
        )
        anchor = ctypes.c_char.from_buffer(region)
        base = ctypes.addressof(anchor)
    ctypes.memset(base, SENTINEL, region_bytes)

    log(
        f"creating Agent {args.name} disks={disk_paths} direct_io={args.direct_io} region={region_bytes / 2**30:.2f} GiB"
    )
    t0 = time.perf_counter()
    agent = nixl_ssd_pooling.Agent(config)
    t_agent = time.perf_counter() - t0
    agent.register_memory([(base, region_bytes, 0)])
    log(f"agent up in {t_agent:.1f}s, registered {region_bytes / 2**30:.2f} GiB")

    ctx = Context(args, agent, disk_paths)
    per_disk = (args.num_objects * align_up(args.object_size, args.unit_bytes)) // max(
        1, len(disk_paths) or 1
    )
    ctx.resid_limit = min(args.disk_size, int(per_disk * 1.5) + (1 << 30))
    httpd = None
    if args.mode != "local":
        # Bind the wildcard of the control address family (IPv6 wildcard is dual-stack).
        wildcard = control_wildcard(args.control_host, args.peer_url)
        httpd = ControlServer(wildcard, args.http_port, make_handler(ctx))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        log(f"control HTTP on :{args.http_port}")
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: ctx.stop.set())

    content = Content(args.seed, args.object_size)
    result: dict[str, Any] = {
        "mode": args.mode,
        "host": socket.gethostname(),
        "name": args.name,
        "object_size": args.object_size,
        "batch": args.batch,
        "inflight": args.inflight,
        "direct_io": args.direct_io,
        "disks": disk_paths,
        "unit_bytes": args.unit_bytes,
        "staging_slots": args.staging_slots or 8,
        "staging_slot_bytes": slot_bytes,
        "direct_receive": not args.no_direct_receive,
        "scatter": args.scatter,
        "objects_per_remote_request": min(65535, slot_bytes // stride),
        "env": {k: v for k, v in os.environ.items() if k.startswith(("UCX_", "NIXL_"))},
        "config": extra_config,
        "num_objects": args.num_objects,
        "cpus": args.cpus,
    }
    rc = 0
    try:
        # ---- store -------------------------------------------------------------------
        if disk_paths and args.mode != "remote":
            do_store = args.store == "yes" or (
                args.store == "auto" and not already_stored(agent, args)
            )
            if do_store:
                secs = store_objects(agent, args, content, base, stride)
                gb = args.num_objects * args.object_size / GB
                log(
                    f"stored {args.num_objects} objects ({gb:.1f} GB) in {secs:.1f}s = {gb / secs:.2f} GB/s"
                )
                result["store"] = {"seconds": secs, "gbps": gb / secs}
            else:
                log("keys already present on disk; store skipped")
                result["store"] = {"skipped": True}
            ctypes.memset(base, SENTINEL, region_bytes)
            cache = ctx.drop_cache()
            result["page_cache_local"] = cache
            log(
                f"page cache: dropped={cache['dropped']} resident_after={cache['resident_after_total'] / 2**30:.2f} GiB"
            )
        result["page_cache_note"] = (
            "O_DIRECT reads bypass the page cache"
            if args.direct_io
            else "BUFFERED I/O: reads may be served from the page cache; see page_cache_*.resident_after"
        )
        ctx.ready = True
        if args.mode == "serve":
            ctx.armed = True
            log("serving; Ctrl-C/SIGTERM or POST /stop to exit")
            ctx.stop.wait(args.serve_seconds)
            result["stats"] = agent.stats()
            print(json.dumps(result), flush=True)
            return 0

        # ---- peer --------------------------------------------------------------------
        peer = None
        if args.peer_url:
            log(f"waiting for peer {args.peer_url}")
            peer = wait_peer_ready(args.peer_url, "ready", args.peer_timeout)
            ctx.add_peer(peer)
            http_json(args.peer_url.rstrip("/") + "/peer", ctx.info_doc())
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                st = agent.get_peers().get(peer["name"], {}).get("state")
                if st == "connected":
                    break
                time.sleep(0.2)
            else:
                log(f"WARNING: peer state {st}")
            ctx.armed = True
            if args.mode == "mixed":
                wait_peer_ready(args.peer_url, "armed", args.peer_timeout)
            result["peer"] = {k: peer[k] for k in ("name", "num_objects")}
            if args.owner_fadvise and not args.no_fadvise:
                result["page_cache_owner"] = http_json(
                    args.peer_url.rstrip("/") + "/fadvise", {}, timeout=600
                )
        ctx.armed = True
        if peer and not peer.get("num_objects"):
            raise SystemExit("peer owns no objects")

        # ---- load --------------------------------------------------------------------
        log(
            f"loading: streams={[s.name for s in streams]} batch={args.batch} inflight={args.inflight}"
        )
        run = run_loads(agent, args, streams, content, base, stride, peer)
        result.update(run)
        result["stats"] = agent.stats()
        if peer and args.peer_url:
            try:
                result["owner_stats"] = http_json(args.peer_url.rstrip("/") + "/stats")[
                    "stats"
                ]
            except Exception:  # noqa: BLE001
                pass
        bad = sum(s["objects_bad"] for s in run["streams"])
        if bad or run["mismatches"]:
            rc = 1
        log(
            f"TOTAL {run['total_gbps']:.2f} GB/s  "
            + "  ".join(
                f"{s['name']}={s['gbps']:.2f}GB/s p50={s['lat_ms']['p50']:.1f}ms p99={s['lat_ms']['p99']:.1f}ms"
                for s in run["streams"]
            )
        )
        if args.mode == "mixed":
            # keep serving until the peer also finished its load
            if args.peer_url:
                time.sleep(2.0)
    except BaseException as error:  # noqa: BLE001
        result["error"] = repr(error)
        rc = 2
        import traceback

        traceback.print_exc()
    finally:
        result["exit_code"] = rc
        line = json.dumps(result)
        if args.json_out:
            with open(args.json_out, "w") as f:
                f.write(line + "\n")
        ctx.done = True
        if args.mode == "mixed" and rc == 0 and args.peer_url:
            # the peer may still load from us: keep serving until it reports done (or timeout)
            deadline = time.monotonic() + (
                args.serve_seconds if args.serve_seconds is not None else 120
            )
            while time.monotonic() < deadline and not ctx.stop.is_set():
                try:
                    if http_json(args.peer_url.rstrip("/") + "/info", timeout=3).get(
                        "done"
                    ):
                        break
                except Exception:  # noqa: BLE001
                    break  # peer gone
                time.sleep(0.5)
        print(line, flush=True)
        try:
            agent.close(args.close_mode)
        except Exception as error:  # noqa: BLE001
            log("close failed:", error)
        if httpd:
            httpd.shutdown()
    return rc


if __name__ == "__main__":
    sys.exit(main())
