#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Planning and reporting for the two-host performance benchmark (control-host side).

  plan.py pair   --a discover_A.json --b discover_B.json --out DIR
      Pair (benchmark/common/discover.py) the RDMA devices of host A (owner, writes) and host B (requester), choose GIDs and
      addresses (PERF_ADDR_FAMILY=auto|ipv6|ipv4), the control addresses, UCX devices, NUMA
      pinning and the block files. Writes DIR/plan.json, DIR/plan.env (shell) and DIR/ib_tests.json.
  plan.py report --out DIR
      Render DIR/perf-results.txt from DIR/plan.json and DIR/raw/*.json.

Configuration comes from PERF_* environment variables (see benchmark/basic/README.md). Stdlib only,
runs with any python3 >= 3.8 (the control host needs no venv).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from typing import Any, Dict, List, NoReturn, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import discover  # noqa: E402

GIB = 2**30


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default) or default


def load(path: str) -> Any:
    with open(path) as f:
        return json.load(f)


def fail(msg: str) -> NoReturn:
    print(f"plan: ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


# ------------------------------------------------------------------------------------
# pairing (benchmark/common/discover.py) and plan
# ------------------------------------------------------------------------------------
def host_plan(
    side: str, disc: Dict[str, Any], pairs: List[Dict[str, Any]], storage: List[str]
) -> Dict[str, Any]:
    devs = sorted({f"{p[side + '_dev']}:{p[side + '_port']}" for p in pairs})
    gids = {p[side + "_gid"] for p in pairs}
    numas = [s["numa"] for s in disc["storage"] if s.get("numa", -1) >= 0]
    cpu_node = max(set(numas), key=numas.count) if numas else None
    return {
        "hostname": disc["hostname"],
        "ucx_devs": ",".join(devs),
        "ucx_gid": str(gids.pop()) if len(gids) == 1 else "",
        "cpu_node": cpu_node,
        "nic_numa": sorted({p[side + "_numa"] for p in pairs}),
        "nvme_numa": sorted(set(numas)),
    }


def cmd_pair(a: argparse.Namespace) -> int:
    da, db = load(a.a), load(a.b)
    want = env("PERF_ADDR_FAMILY", "auto").lower()
    if want not in ("auto", "ipv6", "ipv4"):
        fail("PERF_ADDR_FAMILY must be auto, ipv6 or ipv4")
    storage = env("PERF_STORAGE", "/mnt/nvme0 /mnt/nvme1 /mnt/nvme2").split()
    disk_gib = int(env("PERF_DISK_GIB", "64"))
    fio_gib = int(env("PERF_FIO_GIB", "8"))
    objects = int(env("PERF_OBJECTS", "8192"))
    obj_bytes = (
        8 * 2**20
    )  # PERF_OBJECT_SIZE is fixed at 8 MiB (the baselines use 8 MiB I/O)

    # storage checks
    for side, disc in (("A", da), ("B", db)):
        for s in disc["storage"]:
            if not s["exists"] or not s.get("writable"):
                fail(
                    f"host {side} ({disc['hostname']}): storage dir {s['dir']} missing or not writable"
                )
            need = (disk_gib + fio_gib + 1) * GIB
            if s["free_bytes"] < need:
                fail(
                    f"host {side}: {s['dir']} has {s['free_bytes'] / GIB:.0f} GiB free, "
                    f"needs {need / GIB:.0f} GiB (PERF_DISK_GIB={disk_gib} + PERF_FIO_GIB={fio_gib})"
                )
    per_disk = objects * obj_bytes / max(1, len(storage))
    if per_disk * 1.1 > disk_gib * GIB:
        fail(
            f"PERF_OBJECTS={objects} x 8 MiB over {len(storage)} dirs needs "
            f"{per_disk / GIB:.1f} GiB per block file, PERF_DISK_GIB={disk_gib} is too small"
        )

    try:
        pairs = discover.pair_devices(
            da,
            db,
            want,
            env("PERF_PAIRS"),  # "mlx5_2:mlx5_0,mlx5_3:mlx5_1"
            int(env("PERF_MAX_PAIRS", "8")),
        )
    except discover.PairError as error:
        fail(f"PERF_PAIRS {error}")
    if not pairs:
        fail(
            f"no RDMA device pair with a common RoCE v2 GID for PERF_ADDR_FAMILY={want} "
            "(need an ACTIVE Ethernet port with a global IPv6 or IPv4-mapped GID on both hosts)"
        )
    plan: Dict[str, Any] = {
        "family_request": want,
        "pairs": pairs,
        "A": host_plan("a", da, pairs, storage),
        "B": host_plan("b", db, pairs, storage),
        "storage": storage,
    }
    plan["A"]["ctrl"] = env("PERF_CTRL_ADDR_A") or pairs[0]["a_addr"]
    plan["B"]["ctrl"] = env("PERF_CTRL_ADDR_B") or pairs[0]["b_addr"]
    block = env("PERF_BLOCK_NAME", env("PERF_PREFIX", "nixl_ssd_pooling-perf") + ".blk")
    fio_name = env(
        "PERF_FIO_NAME", env("PERF_PREFIX", "nixl_ssd_pooling-perf") + "-fio.bin"
    )
    plan["block_name"], plan["fio_name"] = block, fio_name
    plan["disks"] = ",".join(f"{d.rstrip('/')}/{block}" for d in storage)

    ib_secs = int(env("PERF_IB_SECS", "10"))
    tests = [{"name": f"{p['a_dev']} -> {p['b_dev']}", "pairs": [p]} for p in pairs]
    if len(pairs) > 1:
        tests.append({"name": f"all {len(pairs)} pairs concurrently", "pairs": pairs})
    ib_cfg = {
        "secs": ib_secs,
        "size": int(env("PERF_IB_SIZE", "1048576")),
        "qps": int(env("PERF_IB_QPS", "4")),
        "port_base": int(env("PERF_IB_PORT_BASE", "18500")),
        "tests": tests,
    }
    out = a.out
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "plan.json"), "w") as f:
        json.dump(plan, f, indent=1)
    with open(os.path.join(out, "ib_tests.json"), "w") as f:
        json.dump(ib_cfg, f)
    with open(os.path.join(out, "plan.env"), "w") as f:
        for side in ("A", "B"):
            h = plan[side]
            f.write(f"{side}_CTRL={shlex.quote(h['ctrl'])}\n")
            f.write(f"{side}_UCX_DEVS={shlex.quote(h['ucx_devs'])}\n")
            f.write(f"{side}_UCX_GID={shlex.quote(h['ucx_gid'])}\n")
            f.write(
                f"{side}_CPU_NODE={shlex.quote('' if h['cpu_node'] is None else str(h['cpu_node']))}\n"
            )
        f.write(f"DISKS={shlex.quote(plan['disks'])}\n")
        f.write(f"BLOCK_NAME={shlex.quote(block)}\n")
        f.write(f"FIO_NAME={shlex.quote(fio_name)}\n")
        f.write(
            f"A_URL={shlex.quote('http://' + discover.bracket(plan['A']['ctrl']) + ':' + env('PERF_HTTP_PORT', '18080'))}\n"
        )
    print(
        f"plan: {len(pairs)} pair(s), family "
        + ",".join(sorted({p["family"] for p in pairs}))
        + f"; ctrl A={plan['A']['ctrl']} B={plan['B']['ctrl']}; cpu node A={plan['A']['cpu_node']} B={plan['B']['cpu_node']}",
        file=sys.stderr,
    )
    for p in pairs:
        print(
            f"plan:   {p['a_dev']}:{p['a_port']} gid {p['a_gid']} {p['a_addr']} ({p['a_netdev']}) -> "
            f"{p['b_dev']}:{p['b_port']} gid {p['b_gid']} {p['b_addr']} ({p['b_netdev']})",
            file=sys.stderr,
        )
    return 0


# ------------------------------------------------------------------------------------
# report
# ------------------------------------------------------------------------------------
def maybe(path: str) -> Optional[Dict[str, Any]]:
    try:
        return load(path)  # type: ignore[no-any-return]
    except (OSError, ValueError):
        return None


def pct(value: Optional[float], base: Optional[float]) -> str:
    if value is None or not base:
        return "n/a"
    return f"{100.0 * value / base:.0f}%"


def lat(doc: Dict[str, Any]) -> str:
    streams = doc.get("streams") or []
    if not streams:
        return "n/a"
    s = (
        streams[0]
        if len(streams) == 1
        else max(streams, key=lambda x: x["lat_ms"]["p99"])
    )
    return f"{s['lat_ms']['p50']:.0f} / {s['lat_ms']['p99']:.0f}"


def cmd_report(a: argparse.Namespace) -> int:
    raw = os.path.join(a.out, "raw")
    plan = maybe(os.path.join(a.out, "plan.json"))
    da, db = maybe(raw + "/discover_A.json"), maybe(raw + "/discover_B.json")
    fio_a, fio_b = maybe(raw + "/fio_A.json"), maybe(raw + "/fio_B.json")
    ib = maybe(raw + "/ib.json")
    nx = {m: maybe(f"{raw}/nx_{m}.json") for m in ("local", "remote", "mixed")}
    status = env("PERF_STATUS", "unknown")
    lines: List[str] = []
    w = lines.append
    w("nixl_ssd_pooling two-host load benchmark")
    w("=" * 33)
    w(f"status      : {status}")
    w(f"date        : {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    w(f"commit      : {env('PERF_COMMIT', 'unknown')}")
    w(
        f"image       : {env('PERF_IMAGE', 'unknown')}  (exec mode: {env('PERF_EXEC', 'docker')})"
    )
    for tag, host, d in (
        ("A (owner)", env("HOST_A"), da),
        ("B (requester)", env("HOST_B"), db),
    ):
        if d:
            w(
                f"host {tag:<14}: {host} = {d['hostname']}, {d['cpus']} CPUs, {d['mem_total_gib']} GiB, "
                f"kernel {d['kernel']}, THP {d['thp']}"
            )
    if plan:
        w("")
        w("Devices / addresses (RoCE v2, direction A -> B)")
        for p in plan["pairs"]:
            w(
                f"  {p['family']}: A {p['a_dev']}:{p['a_port']} gid {p['a_gid']} {p['a_addr']} ({p['a_netdev']}, NUMA {p['a_numa']})"
                f"  ->  B {p['b_dev']}:{p['b_port']} gid {p['b_gid']} {p['b_addr']} ({p['b_netdev']}, NUMA {p['b_numa']})"
            )
        w(
            f"  control path: A {plan['A']['ctrl']}  B {plan['B']['ctrl']}  (HTTP port {env('PERF_HTTP_PORT', '18080')})"
        )
        w(
            f"  storage: {' '.join(plan['storage'])}; NVMe NUMA node A {plan['A']['nvme_numa']} B {plan['B']['nvme_numa']}; "
            f"threads pinned to node A {plan['A']['cpu_node']} / B {plan['B']['cpu_node']}"
        )
        w(
            f"  UCX_NET_DEVICES A {plan['A']['ucx_devs']}  B {plan['B']['ucx_devs']}; UCX_IB_GID_INDEX A '{plan['A']['ucx_gid']}' B '{plan['B']['ucx_gid']}'"
        )
    w("")
    w("Parameters")
    w(
        f"  objects {env('PERF_OBJECTS', '8192')} x {env('PERF_OBJECT_SIZE', '8MiB')} per owner, "
        f"block files {env('PERF_DISK_GIB', '64')} GiB each, "
        f"{'O_DIRECT' if env('PERF_DIRECT_IO', '1') == '1' else 'buffered I/O'}, batch {env('PERF_BATCH', '64')}, "
        f"inflight {env('PERF_INFLIGHT', '16')}, requester --hugepages={env('PERF_HUGEPAGES', '1')}, verify 1 object/batch"
    )
    w(
        f"  runs {env('PERF_DURATION', '20')} s (steady window, +1 s warm-up); fio {env('PERF_FIO_SECS', '10')} s 8 MiB libaio iodepth 16 "
        f"seq read; ib_write_bw {env('PERF_IB_SECS', '10')} s, {int(env('PERF_IB_SIZE', '1048576')) // 1024} KiB, {env('PERF_IB_QPS', '4')} QPs"
    )
    w("  GB/s = 1e9 bytes/s; Gb/s = 1e9 bits/s")
    w("")
    w("Baselines")
    fa = fio_a["gbps"] if fio_a else None
    fb = fio_b["gbps"] if fio_b else None
    w(
        f"  fio seq read, all storage dirs  A: {fa:.2f} GB/s"
        if fa is not None
        else "  fio A: n/a"
    )
    w(
        f"  fio seq read, all storage dirs  B: {fb:.2f} GB/s"
        if fb is not None
        else "  fio B: n/a"
    )
    net: Optional[float] = None
    if ib:
        for t in ib["tests"]:
            w(f"  ib_write_bw {t['name']}: {t['gbit']:.2f} Gb/s = {t['gbps']:.2f} GB/s")
        net = ib["tests"][-1]["gbps"]
        w(f"  network aggregate (A -> B): {net:.2f} GB/s")
    else:
        w("  ib_write_bw: n/a")
    w("")
    w(
        "nixl_ssd_pooling (bench_load.py, B = requester, A = dedicated owner for remote/mixed)"
    )
    w(f"  {'mode':<8}{'GB/s':>8}  {'% of baseline':<14}{'p50/p99 ms':<14}baseline")
    remote_base = min(net, fa) if net is not None and fa is not None else None
    mixed_base = (
        fb + remote_base if fb is not None and remote_base is not None else None
    )
    rows = (
        ("local", fb, "B fio"),
        ("remote", remote_base, "min(network, A fio)"),
        ("mixed", mixed_base, "B fio + min(network, A fio)"),
    )
    for mode, base, desc in rows:
        doc = nx[mode]
        if not doc:
            w(f"  {mode:<8}{'n/a':>8}")
            continue
        errs = doc.get("perf_errors") or []
        base_txt = f"{base:.2f} GB/s: {desc}" if base else desc
        w(
            f"  {mode:<8}{doc.get('total_gbps', 0):>8.2f}  {pct(doc.get('total_gbps'), base):<14}{lat(doc):<14}{base_txt}"
            + (f"   ERRORS: {'; '.join(errs)}" if errs else "")
        )
        for s in doc.get("streams", []):
            w(
                f"      stream {s['name']}: {s['gbps']:.2f} GB/s, objects ok {s['objects_ok']} bad {s['objects_bad']}, "
                f"served_by {s.get('served_by')}"
            )
        w(
            f"      verified {doc.get('verified')} objects, mismatches {doc.get('mismatches')}"
        )
    w("")
    w("Notes")
    if env("PERF_BASELINES", "1") != "1":
        w(
            "  functional run without RDMA discovery and fio / ib_write_bw baselines (PERF_BASELINES=0):"
        )
        w("  the numbers say nothing about the hardware.")
    w(
        "  % columns are relative to the hardware baselines above; low numbers do not fail the run,"
    )
    w("  infrastructure errors, failed objects and verify mismatches do.")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(a.out, "perf-results.txt"), "w") as f:
        f.write(text)
    print(text)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("pair")
    s.add_argument("--a", required=True)
    s.add_argument("--b", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_pair)
    s = sub.add_parser("report")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_report)
    args = p.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
